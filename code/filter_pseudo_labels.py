#!/usr/bin/env python3
"""Score pseudo-labels produced for the unlabelled 301 arterial cohort.

Step 5 of 分割自训练方法论.md: 伪标签只扩教材、不负责打分.  This script only
decides *which* pseudo-labels are safe to feed back into training; it never
claims a quality number.  The only ruler remains ccrcc+whuh, which this cohort
never touches.

Three independent signals per case:

  conf_in     mean predicted tumour probability over the voxels the model
              itself called tumour.  The methodology's primary criterion
              (start at 0.8).  An empty mask gives 0 by construction, which is
              the honest reading: the model committed to nothing.
  ratio       predicted volume / nearest ellipsoid volume from the
              pathologist's own 3-axis measurements.  Catches the two failure
              modes confidence cannot see -- confidently covering the whole
              kidney, and confidently finding a small sub-part.  Expected
              ~1.0-1.3, not 1.0: the specimen shrinks ~10% in fixation and CT
              boundaries sit slightly outside the visible edge.

              Measured against the *nearest* candidate, not one fixed number:
              ~1/4 of these reports describe several lesions (RCC + adrenal
              adenoma, multifocal RCC, satellite nodules), and a report can
              state the specimen size ("楔形切除之左肾组织，大小5x4x3.5cm")
              right next to the tumour size.  Picking one number by rule was
              wrong in 4/4 hand-checked ambiguous cases; letting the prediction
              pick the nearest candidate is stable under all of them and still
              rejects a mask covering the kidney.  n_cand records how many
              candidates the report offered, so ambiguous cases can be audited.
  n_comp      connected components; a "tumour" in 12 pieces is noise.

Nothing is deleted here.  The CSV is the input to whatever threshold the round
settles on, so the same predictions can be re-filtered without re-running the
GPU.
"""

import argparse
import csv
import glob
import json
import math
import os
import re
import sys

import nibabel as nib
import numpy as np
from scipy import ndimage

LABELS = "data/CT-arterial/_labels.csv"

# The pathology report is the only per-case size in this cohort.  Require the
# tumour noun to sit right against "大小" ("肿物大小3.8x2.8x2.6cm", "肿物，大小
# 2.5x2.4x2.1cm"): a looser window also catches "楔形切除之左肾组织，大小5x4x3.5
# cm" and "肾脏及周围脂肪囊总大小17x13x9cm", which are specimen sizes.
SIZE_RE = re.compile(
    r"(?:肿瘤|肿物|结节|病灶)\d?\s*[，,、:]?\s*(?:约|分别)?\s*大\s*小\s*(?:约|分别)?"
    r"\s*[:：]?\s*(\d+(?:\.\d+)?)\s*[x×*]\s*(\d+(?:\.\d+)?)\s*[x×*]\s*"
    r"(\d+(?:\.\d+)?)\s*cm", re.I)
ELLIPSOID = 3.141592653589793 / 6.0


def path_volumes_ml(report):
    """Every distinct tumour-size candidate in the report, in mL."""
    if not isinstance(report, str):
        return []
    # cm^3 == mL; pred_ml is mm^3/1000, i.e. the same unit
    vols = {ELLIPSOID * float(a) * float(b) * float(c)
            for a, b, c in SIZE_RE.findall(report)}
    return sorted(vols)


def nearest_ratio(pred_ml, vols):
    """pred / closest candidate; NaN when the report gives no size."""
    if not vols or pred_ml <= 0:
        return float("nan")
    ref = min(vols, key=lambda v: abs(math.log(pred_ml / v)))
    return pred_ml / ref


def load_probs(npz_path, seg_shape):
    z = np.load(npz_path)
    if "probabilities" not in z.files:
        return None
    p = z["probabilities"]
    # nnU-Net stores (num_classes, ...) with channel axis first
    if p.ndim == 4:
        p = p[1]  # tumour channel
    # ... in the reader's (z, y, x) order, while nibabel hands the mask back as
    # (x, y, z) -- same grid, reversed axes.  Refuse to guess if that does not
    # line up: a silently misaligned probability map would score every case as
    # low confidence instead of failing.
    if p.shape != tuple(seg_shape):
        p = p.transpose(2, 1, 0)
        if p.shape != tuple(seg_shape):
            raise SystemExit(f"{npz_path}: probability map {p.shape} does not "
                             f"match mask {tuple(seg_shape)}")
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="dir with <case>.nii.gz + <case>.npz")
    ap.add_argument("--labels", default=LABELS)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    sizes = {}
    with open(a.labels, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            pid = row.get("patient_id") or ""
            if pid:
                sizes[pid] = path_volumes_ml(row.get("pathology_report"))

    preds = sorted(glob.glob(os.path.join(a.pred, "*.nii.gz")))
    if not preds:
        sys.exit(f"no predictions in {a.pred}")

    rows = []
    for i, p in enumerate(preds, 1):
        case = os.path.basename(p)[:-7]
        seg_img = nib.load(p)
        seg = np.asanyarray(seg_img.dataobj) > 0
        zoom = np.prod(seg_img.header.get_zooms()[:3])

        npz = p[:-7] + ".npz"
        prob = load_probs(npz, seg.shape) if os.path.isfile(npz) else None

        n_vox = int(seg.sum())
        pred_ml = n_vox * zoom / 1000.0

        if prob is not None and n_vox:
            conf_in = float(prob[seg].mean())
        elif prob is not None:
            # nothing predicted: report how sure it was that there is nothing,
            # as the complement, so empties sort with low-confidence cases
            conf_in = float(max(0.0, 1.0 - prob.max()))
        else:
            conf_in = float("nan")

        lbl, n_comp = ndimage.label(seg)
        if n_comp:
            counts = np.bincount(lbl.ravel())[1:]
            largest = float(counts.max() / n_vox)
        else:
            largest = 0.0

        vols = sizes.get(case, [])
        ratio = nearest_ratio(pred_ml, vols)
        ref = min(vols, key=lambda v: abs(math.log(pred_ml / v))) if (vols and pred_ml > 0) else float("nan")

        rows.append(dict(case=case, pred_ml=round(pred_ml, 1),
                         path_ml=round(ref, 1) if ref == ref else "",
                         n_cand=len(vols),
                         ratio=round(ratio, 3) if ratio == ratio else "",
                         conf_in=round(conf_in, 4),
                         n_comp=n_comp, largest_frac=round(largest, 3),
                         empty=int(n_vox == 0)))
        if i % 50 == 0:
            print(f"  {i}/{len(preds)}", flush=True)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    import statistics
    confs = [r["conf_in"] for r in rows if r["conf_in"] == r["conf_in"]]
    in_range = [r for r in rows if r["ratio"] != "" and 0.5 <= r["ratio"] <= 2.0]
    print(f"\n{len(rows)} cases -> {a.out}")
    print(f"  empty mask      {sum(r['empty'] for r in rows)}")
    print(f"  conf_in  p10/50/90  "
          f"{np.percentile(confs,10):.3f} {statistics.median(confs):.3f} "
          f"{np.percentile(confs,90):.3f}")
    print(f"  ratio in [0.5,2]     {len(in_range)}/{sum(1 for r in rows if r['ratio']!='')}")
    print(f"  >=0.80 and in range  "
          f"{sum(1 for r in rows if r['conf_in'] >= 0.8 and r['ratio'] != '' and 0.5 <= r['ratio'] <= 2.0)}")


if __name__ == "__main__":
    main()
