"""
Download ONLY the part of CSI-Bench this project needs (not the full ~78 GB).

What it downloads (MotionSourceRecognition task only):
  1. metadata/sample_metadata.csv and splits/*.json   (small)
  2. a balanced subset of .h5 recordings for Human, Pet and Fan
     (IRobot optional), keeping the official train/val/test split.

Setup (once):
  pip install kagglehub pandas
  Kaggle account -> Settings -> API -> "Create New Token" -> save kaggle.json to
  ~/.kaggle/kaggle.json   (Windows: C:\\Users\\<you>\\.kaggle\\kaggle.json)

Run:
  python download_csibench_msr.py --per-class 150 --out data/csi_bench_msr
  python download_csibench_msr.py --per-class 20  --out data/csi_bench_msr   # quick test first
"""
import argparse
import json
import os
import random
import shutil

import kagglehub
import pandas as pd

DATASET = "guozhenjennzhu/csi-bench"
TASK = "MotionSourceRecognition"
# The task folder may sit at different depths inside the Kaggle dataset; try these.
PREFIX_CANDIDATES = [TASK, f"CSI-Bench/{TASK}", f"csi-bench/{TASK}", f"CSI_Bench/{TASK}"]
SPLITS = ["train_id", "val_id", "test_id", "test_easy", "test_medium", "test_hard"]
SPLIT_SHARE = {"train_id": 0.70, "val_id": 0.15, "test_id": 0.15}


def fetch(kaggle_path, dest):
    """Download one file from the Kaggle dataset and copy it to dest."""
    cached = kagglehub.dataset_download(DATASET, path=kaggle_path)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    shutil.copy(cached, dest)
    return dest


def find_prefix(out):
    for p in PREFIX_CANDIDATES:
        try:
            fetch(f"{p}/metadata/sample_metadata.csv", os.path.join(out, "metadata", "sample_metadata.csv"))
            print("Found task folder in the dataset at:", p)
            return p
        except Exception as e:
            print(f"  not at '{p}' ({type(e).__name__})")
    raise SystemExit(
        "Couldn't find MotionSourceRecognition/metadata/sample_metadata.csv.\n"
        "Open the dataset's Data tab on Kaggle, note the folder path, and add it to PREFIX_CANDIDATES.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=150, help="recordings per class (all splits together)")
    ap.add_argument("--classes", default="Human,Pet,Fan", help="add IRobot if you want it")
    ap.add_argument("--out", default="data/csi_bench_msr")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed)
    out = args.out

    prefix = find_prefix(out)
    for s in SPLITS:
        try:
            fetch(f"{prefix}/splits/{s}.json", os.path.join(out, "splits", f"{s}.json"))
        except Exception:
            print(f"  (split {s} not found, skipping)")

    meta = pd.read_csv(os.path.join(out, "metadata", "sample_metadata.csv"))
    id_col = "id" if "id" in meta.columns else "sample_id"
    print("\nMetadata columns:", list(meta.columns))
    print("Recordings per label in the full task:\n", meta["label"].value_counts().to_string(), "\n")

    wanted = [c.strip() for c in args.classes.split(",")]
    chosen = []
    for split, share in SPLIT_SHARE.items():
        path = os.path.join(out, "splits", f"{split}.json")
        if not os.path.exists(path):
            continue
        ids = set(json.load(open(path)))
        part = meta[meta[id_col].isin(ids)]
        n = max(1, round(args.per_class * share))
        for c in wanted:
            rows = part[part["label"] == c]
            pick = rows.sample(n=min(n, len(rows)), random_state=args.seed)
            chosen.append(pick.assign(split=split.replace("_id", "")))
    chosen = pd.concat(chosen, ignore_index=True)
    chosen.to_csv(os.path.join(out, "metadata", "subset_metadata.csv"), index=False)
    print("Subset to download:\n", chosen.groupby(["label", "split"]).size().unstack(fill_value=0), "\n")

    ok, failed, total_bytes = 0, [], 0
    for i, row in chosen.iterrows():
        rel = row["file_path"].lstrip("./")
        dest = os.path.join(out, rel)
        if os.path.exists(dest):
            ok += 1
            continue
        try:
            fetch(f"{prefix}/{rel}", dest)
            ok += 1
            total_bytes += os.path.getsize(dest)
        except Exception as e:
            failed.append((rel, str(e)[:120]))
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(chosen)} files, {total_bytes / 1e6:.0f} MB so far")

    print(f"\nDone: {ok} files ok, {len(failed)} failed, {total_bytes / 1e6:.0f} MB downloaded into {out}")
    for f in failed[:10]:
        print("  failed:", f)
    print("Note: kagglehub also keeps a cache copy (~/.cache/kagglehub). Delete it afterwards to free space.")


if __name__ == "__main__":
    main()
