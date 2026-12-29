#!/usr/bin/env python3
"""Build a self-training round: the public seed set plus accepted 301 pseudo-labels.

分割自训练方法论.md §5-6: the seed model labels the unlabelled cohort, the
high-confidence labels go back into training, the ruler (dev 200) says whether
that helped.  This script only assembles the training set; it never scores.

Selection is deliberately conservative and reversible: every case's scores stay
in the manifest whether or not it was taken, so a round can be rebuilt at a
different threshold without re-running inference.

The validation folds stay exactly as in Dataset007 (41 KiTS21 cases, fold 0).
Pseudo-labelled cases are never validated against -- their "gold standard" is
the model that made them, and scoring against that would always look good.

Usage:
  python code/build_nnunet_selftrain.py --scores results/pseudo_v1_scores.csv \
      --dataset Dataset008_STv1 [--min-conf 0.8] [--ratio-lo 0.5 --ratio-hi 2.0]
"""

import argparse
import csv
import json
import os
import sys
from collections import Counter

import nibabel as nib
import numpy as np
import pandas as pd

ccrcc = "/data0/yangzi/ccrcc"
SRC = ccrcc + "/data/export_merlin_voco"
RAW = ccrcc + "/nnunet/raw"
PRE = ccrcc + "/nnunet/preprocessed"
# The labelled half of every round is the previous round's dataset, not a fixed
# one: round 2 builds on the 278-case seed (KiTS21 + the 74 CMP), so hardcoding
# Dataset007 here would silently drop those 74 cases from training.
DEFAULT_BASE = "Dataset007_KiTS21ccRCC"
CT301 = ccrcc + "/data/CT-arterial"
# pseudo masks live in the nnU-Net staging tree, not next to the raw CTs
PSEUDO_DIR = ccrcc + "/data/CT-arterial_nnunet/pseudo_v1"
PSEUDO_PREFIX = "ct301_"


def link(src, dst):
    if os.path.islink(dst) or os.path.exists(dst):
        os.remove(dst)
    os.symlink(os.path.abspath(src), dst)


def decide(r, min_conf, lo, hi, max_comp, min_largest):
    """Why a pseudo-label is accepted or rejected.  First failing rule wins."""
    if int(r["empty"]):
        return "reject: empty mask"
    conf = float(r["conf_in"])
    if conf < min_conf:
        return f"reject: conf {conf:.3f} < {min_conf}"
    if int(r["n_comp"]) > max_comp:
        return f"reject: {r['n_comp']} components"
    if float(r["largest_frac"]) < min_largest:
        return f"reject: largest {r['largest_frac']} < {min_largest}"
    if r["ratio"] != "":
        ratio = float(r["ratio"])
        if not (lo <= ratio <= hi):
            return f"reject: volume ratio {ratio:.2f} outside [{lo},{hi}]"
    return "accept"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scores", required=True)
    p.add_argument("--dataset", required=True)
    # defaults are the rule adopted after looking at the round-1 score
    # distribution; others have to pass flags explicitly to deviate
    p.add_argument("--min-conf", type=float, default=0.9)
    p.add_argument("--ratio-lo", type=float, default=0.3)
    p.add_argument("--ratio-hi", type=float, default=8.0)
    p.add_argument("--max-comp", type=int, default=100)
    p.add_argument("--min-largest", type=float, default=0.7)
    p.add_argument("--base-dataset", default=DEFAULT_BASE,
                   help="labelled half: its images, labels and fold split are reused")
    p.add_argument("--no-ratio-when-missing", action="store_true", default=True,
                   help="cases whose report has no size are decided by confidence alone")
    p.add_argument("--use-decision", action="store_true",
                   help="honour a precomputed 'decision' column (size-aware rule "
                        "from code/calibrate_selection.py) instead of thresholds")
    a = p.parse_args()

    out = os.path.join(RAW, a.dataset)
    img_dir, lbl_dir = os.path.join(out, "imagesTr"), os.path.join(out, "labelsTr")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)

    # --- labelled cases, same links and same IDs as the base dataset ----------
    base_raw = os.path.join(RAW, a.base_dataset)
    if not os.path.isdir(base_raw):
        sys.exit(f"base dataset not found: {base_raw}")
    seed_ids = []
    for f in sorted(os.listdir(os.path.join(base_raw, "imagesTr"))):
        cid = f[:-len("_0000.nii.gz")]
        link(os.path.realpath(os.path.join(base_raw, "imagesTr", f)),
             os.path.join(img_dir, f))
        link(os.path.realpath(os.path.join(base_raw, "labelsTr", cid + ".nii.gz")),
             os.path.join(lbl_dir, cid + ".nii.gz"))
        seed_ids.append(cid)

    # --- pseudo-labelled 301 ---------------------------------------------------
    scores = list(csv.DictReader(open(a.scores, encoding="utf-8-sig")))
    if not scores:
        sys.exit(f"no rows in {a.scores}")

    if a.use_decision and "decision" not in scores[0]:
        sys.exit(f"--use-decision given but {a.scores} has no decision column")

    accepted, rejected, seen = [], Counter(), []
    for r in scores:
        why = (r["decision"] if a.use_decision
               else decide(r, a.min_conf, a.ratio_lo, a.ratio_hi, a.max_comp, a.min_largest))
        seen.append(dict(r, decision=why))
        if why != "accept":
            rejected[why.split(":")[0] + ": " + why.split(":")[1].split()[0]] += 1
            continue
        cid = PSEUDO_PREFIX + r["case"]
        img = os.path.join(CT301, r["case"] + ".nii.gz")
        msk = os.path.join(PSEUDO_DIR, r["case"] + ".nii.gz")
        if not (os.path.isfile(img) and os.path.isfile(msk)):
            sys.exit(f"missing image or pseudo mask for {r['case']}")
        # same geometry as the input CT, binary, non-empty -- nnU-Net would
        # otherwise train on a silently empty label
        hi_, hm_ = nib.load(img), nib.load(msk)
        if hi_.shape != hm_.shape or not np.allclose(hi_.affine, hm_.affine):
            sys.exit(f"{r['case']}: pseudo mask geometry does not match its image")
        m = np.asanyarray(hm_.dataobj)
        if not set(np.unique(m).tolist()) <= {0, 1}:
            sys.exit(f"{r['case']}: pseudo mask is not binary")
        link(img, os.path.join(img_dir, cid + "_0000.nii.gz"))
        link(msk, os.path.join(lbl_dir, cid + ".nii.gz"))
        accepted.append(cid)

    dup = [k for k, v in Counter(accepted + seed_ids).items() if v > 1]
    if dup:
        sys.exit(f"duplicate ids: {dup[:5]}")

    all_ids = seed_ids + accepted
    ds = {
        "channel_names": {"0": "CT"},
        "labels": {"background": 0, "tumor": 1},
        "numTraining": len(all_ids),
        "file_ending": ".nii.gz",
        "name": a.dataset,
        "description": (f"Self-training round {a.dataset}: {len(seed_ids)} public "
                        f"KiTS21 + {len(accepted)} high-confidence 301 pseudo-labels "
                        f"(conf>={a.min_conf}, ratio {a.ratio_lo}-{a.ratio_hi})."),
    }
    with open(os.path.join(out, "dataset.json"), "w") as f:
        json.dump(ds, f, indent=2)

    # validation folds: unchanged KiTS21 folds, pseudo cases only ever in train
    with open(os.path.join(PRE, a.base_dataset, "splits_final.json")) as f:
        seed_splits = json.load(f)
    splits = [{"train": sorted(set(s["train"]) | set(accepted)), "val": s["val"]}
              for s in seed_splits]
    os.makedirs(os.path.join(PRE, a.dataset), exist_ok=True)
    with open(os.path.join(PRE, a.dataset, "splits_final.json"), "w") as f:
        json.dump(splits, f, indent=2)

    # every decision, kept for the write-up and for rebuilding at another cutoff
    man = os.path.join(ccrcc, "results", f"{a.dataset}_manifest.csv")
    with open(man, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(seen[0]))
        w.writeheader()
        w.writerows(seen)

    print(f"{a.dataset}: {len(seed_ids)} public + {len(accepted)} pseudo = {len(all_ids)}")
    print(f"  accepted {len(accepted)}, rejected {len(scores) - len(accepted)}")
    for k, v in rejected.most_common():
        print(f"    {k:40s} {v}")
    print(f"  fold0: train {len(splits[0]['train'])}  val {len(splits[0]['val'])}")
    print(f"  manifest -> {man}")


if __name__ == "__main__":
    main()
