#!/usr/bin/env python3
"""Dice of predicted masks against the ccrcc/whuh gold standard.

This is the only number that decides whether a self-training round helped
(分割自训练方法论.md: 进步与否只信人工金标准).  Everything else -- confidence,
pathology-size agreement -- is only a filter for what goes back into training.

    python code/eval_ext.py --pred data/ext_nnunet/dev/pred_seed \
                            --split results/ext_dev.csv \
                            --out results/eval_dev_seed.csv

Per case: dice, HD95 (mm), predicted volume, GT volume, whether each side is
empty.  Per cohort: n, mean, median with IQR, p10, failure rates (Dice < 0.5
and <= 0.1), empty predictions, median HD95 and the median predicted/true
volume ratio.

Median and IQR are reported next to the mean because this cohort's Dice is
dragged by a handful of catastrophes -- on dev 200, 16 cases at Dice <= 0.1 cost
0.06 of mean Dice.  A mean +- sd hides both facts.

Reported per cohort because ccrcc and whuh are different scanners, and an
average over both can hide one getting worse while the other improves.

HD95 is the 95th percentile of the symmetric surface distances, computed on the
bbox of the union of both masks (a whole-CT distance transform is ~1 GB and
buys nothing).
"""

import argparse
import csv
import json
import os
import statistics as st

import nibabel as nib
import numpy as np
from scipy import ndimage


def load_mask(p):
    img = nib.load(p)
    return np.asanyarray(img.dataobj) > 0, img.header.get_zooms()[:3]


def dice(a, b):
    sa, sb = int(a.sum()), int(b.sum())
    if sa + sb == 0:
        return float("nan")  # no tumour on either side: undefined, not 1.0
    return 2.0 * int(np.logical_and(a, b).sum()) / (sa + sb)


def _surface(m, conn=1):
    st = ndimage.generate_binary_structure(3, conn)
    return m & ~ndimage.binary_erosion(m, st, border_value=0)


def hd95(a, b, zooms, margin=20.0):
    """Symmetric 95th-percentile surface distance in mm; NaN if either is empty."""
    if not a.any() or not b.any():
        return float("nan")
    pad = [int(round(margin / z)) for z in zooms]
    hi_, lo_ = [], []
    for arr in (a, b):
        idx = np.where(arr)
        lo_.append([idx[i].min() for i in range(3)])
        hi_.append([idx[i].max() for i in range(3)])
    lo = np.maximum(np.minimum.reduce(lo_) - pad, 0)
    hi = np.minimum(np.maximum.reduce(hi_) + pad + 1, a.shape)
    sl = tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))
    a, b = a[sl], b[sl]
    sa, sb = _surface(a), _surface(b)
    if not sa.any() or not sb.any():
        return float("nan")
    da = ndimage.distance_transform_edt(~sa, sampling=zooms)
    db = ndimage.distance_transform_edt(~sb, sampling=zooms)
    return float(max(np.percentile(db[sa], 95), np.percentile(da[sb], 95)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--split", required=True, help="results/ext_dev.csv or ext_test.csv")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rows, missing = [], []
    with open(a.split, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            p = os.path.join(a.pred, r["case"] + ".nii.gz")
            if not os.path.isfile(p):
                missing.append(r["case"])
                continue
            gt, zooms = load_mask(os.path.join("data/export_merlin_voco", r["mask_path"]))
            pr, _ = load_mask(p)
            if pr.shape != gt.shape:
                raise SystemExit(f"{r['case']}: shape {pr.shape} != gt {gt.shape}")
            zoom = float(np.prod(zooms))
            h = hd95(pr, gt, zooms)
            rows.append(dict(case=r["case"], cohort=r["cohort"],
                             dice=round(float(dice(pr, gt)), 4),
                             hd95=round(h, 3) if h == h else "",
                             pred_ml=round(int(pr.sum()) * zoom / 1000.0, 1),
                             gt_ml=round(int(gt.sum()) * zoom / 1000.0, 1),
                             pred_empty=int(pr.sum() == 0), gt_empty=int(gt.sum() == 0)))

    if missing:
        print(f"WARNING {len(missing)} cases had no prediction, e.g. {missing[:5]}")
    if not rows:
        raise SystemExit("no predictions matched the split")

    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def summarise(sub):
        ds = [r["dice"] for r in sub if r["dice"] == r["dice"]]
        hs = [r["hd95"] for r in sub if r["hd95"] != ""]
        ratios = [r["pred_ml"] / r["gt_ml"] for r in sub
                  if r["gt_ml"] > 0 and r["pred_ml"] > 0]
        return dict(
            n=len(sub),
            dice_mean=round(st.mean(ds), 4),
            dice_median=round(st.median(ds), 4),
            dice_q25=round(float(np.percentile(ds, 25)), 4),
            dice_q75=round(float(np.percentile(ds, 75)), 4),
            dice_p10=round(float(np.percentile(ds, 10)), 4),
            dice_lt_0_5=sum(d < 0.5 for d in ds),
            dice_le_0_1=sum(d <= 0.1 for d in ds),
            empty=sum(r["pred_empty"] for r in sub),
            hd95_median=round(st.median(hs), 2) if hs else None,
            vol_ratio_median=round(st.median(ratios), 3) if ratios else None)

    summary = {}
    hdr = (f"{'cohort':8s} {'n':>4s} {'mean':>6s} {'median':>6s} {'IQR':>13s} "
           f"{'p10':>6s} {'<0.5':>5s} {'<=0.1':>6s} {'empty':>5s} "
           f"{'HD95':>6s} {'vol rat':>7s}")
    print(hdr)
    for cohort in sorted({r["cohort"] for r in rows}) + ["all"]:
        sub = rows if cohort == "all" else [r for r in rows if r["cohort"] == cohort]
        s = summarise(sub)
        summary[cohort] = s
        iqr = f"{s['dice_q25']:.3f}-{s['dice_q75']:.3f}"
        print(f"{cohort:8s} {s['n']:4d} {s['dice_mean']:6.3f} {s['dice_median']:6.3f} "
              f"{iqr:>13s} {s['dice_p10']:6.3f} {s['dice_lt_0_5']:5d} "
              f"{s['dice_le_0_1']:6d} {s['empty']:5d} "
              f"{s['hd95_median'] if s['hd95_median'] is not None else float('nan'):6.1f} "
              f"{s['vol_ratio_median'] if s['vol_ratio_median'] is not None else float('nan'):7.2f}")

    # where the loss actually is: the smallest true tumours hold most failures
    ds = np.array([r["dice"] for r in rows], dtype=float)
    gt = np.array([r["gt_ml"] for r in rows], dtype=float)
    if len(ds) >= 8:
        q = np.quantile(gt, [0.25, 0.5, 0.75])
        bins = np.digitize(gt, q)
        print("\n  by true-volume quartile (mL range / n / mean Dice / Dice<=0.1)")
        edges = [0] + list(q) + [np.inf]
        for k in range(4):
            m = bins == k
            if not m.any():
                continue
            hi_s = f"{edges[k+1]:.1f}" if np.isfinite(edges[k+1]) else "inf"
            print(f"    Q{k+1} {edges[k]:7.1f}-{hi_s:>7s}  n={int(m.sum()):3d}  "
                  f"mean={ds[m].mean():.3f}  fail={int((ds[m] <= 0.1).sum())}")
    print(f"  -> {a.out}")

    with open(a.out.replace(".csv", "_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
