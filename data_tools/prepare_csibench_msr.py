"""
Turn the downloaded CSI-Bench subset into one compact training file.

Input : the folder written by download_csibench_msr.py
Output: csibench_msr.npz with
          X      float16 (n, time, features)   per-recording normalised amplitude
          y      int     (n,)                  label index
          labels list of label names
          split  str     (n,)                  train / val / test
          plus any of user, env, device, difficulty found in the metadata
        and a printed summary (class counts, shapes, and what the pet is, if stated).

Run:
  python prepare_csibench_msr.py --src data/csi_bench_msr --out data/csibench_msr.npz
"""
import argparse
import os

import h5py
import numpy as np
import pandas as pd

LABELS = ["Fan", "Human", "IRobot", "Pet"]   # 4-class mapping used in the CSI-Bench paper


def load_amp(path, max_t, max_f):
    with h5py.File(path, "r") as f:
        key = next((k for k in ("CSI_amps", "csi", "CSI") if k in f), None)
        if key is None:
            raise KeyError(f"no CSI key in {path}: {list(f.keys())}")
        a = np.asarray(f[key], dtype=np.float32)
    a = a.reshape(a.shape[0], -1) if a.ndim == 3 else a          # (time, features)
    a = (a - a.mean()) / max(a.std(), 1e-8)                      # same normalisation as CSI-Bench
    out = np.zeros((max_t, max_f), np.float32)                   # pad / clip like CSI-Bench (500 x 232)
    t, f = min(a.shape[0], max_t), min(a.shape[1], max_f)
    out[:t, :f] = a[:t, :f]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/csi_bench_msr")
    ap.add_argument("--out", default="data/csibench_msr.npz")
    ap.add_argument("--time", type=int, default=500)
    ap.add_argument("--features", type=int, default=232)
    args = ap.parse_args()

    meta = pd.read_csv(os.path.join(args.src, "metadata", "subset_metadata.csv"))
    X, keep = [], []
    for i, row in meta.iterrows():
        path = os.path.join(args.src, row["file_path"].lstrip("./"))
        if not os.path.exists(path):
            continue
        try:
            X.append(load_amp(path, args.time, args.features))
            keep.append(i)
        except Exception as e:
            print("skip", path, e)
    meta = meta.loc[keep].reset_index(drop=True)
    X = np.stack(X).astype(np.float16)
    y = meta["label"].map({l: i for i, l in enumerate(LABELS)}).to_numpy()

    extra = {c: meta[c].astype(str).to_numpy() for c in ("user", "env", "device", "difficulty") if c in meta}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out, X=X, y=y, labels=np.array(LABELS), split=meta["split"].to_numpy(), **extra)

    print(f"Saved {args.out}: X {X.shape} ({os.path.getsize(args.out) / 1e6:.0f} MB)")
    print(meta.groupby(["label", "split"]).size().unstack(fill_value=0))
    pet = meta[meta["label"] == "Pet"]
    hints = [c for c in meta.columns if any(k in c.lower() for k in ("pet", "animal", "species", "user", "act", "note"))]
    if len(pet) and hints:
        print("\nWhat is the pet? Columns that may say:")
        print(pet[hints].drop_duplicates().head(10).to_string(index=False))


if __name__ == "__main__":
    main()
