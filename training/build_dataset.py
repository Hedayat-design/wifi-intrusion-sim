"""
Build step 1: raw datasets -> common windowed format in data/processed/windows/.

Run from the repo root:
    python training/build_dataset.py                      # every dataset found in data/raw
    python training/build_dataset.py --datasets wicount   # just one

Writes, per dataset, data/processed/windows/<dataset>.npz with
    X         float16 (n, 200, F)  CSI amplitude windows at 100 Hz, Hampel-filtered, NOT normalised
                                   (call preprocess.normalise_windows before a neural network)
    presence  int8  (n,)   0/1, -1 = not labelled in this dataset (masked in the loss)
    count     int8  (n,)   0..3, -1 = not labelled
    motion    int8  (n,)   index into MOTIONS, -1 = not labelled
    source    int8  (n,)   CSI-Bench motion source (Fan/Human/IRobot/Pet), -1 = not labelled
    activity  int8  (n,)   Wallhack class 0/1/2, -1 elsewhere
    split     str   (n,)   train / val / test
    rec       str   (n,)   recording id
    t0        float32 (n,) window start, seconds from the start of the recording
    meta      JSON string: label maps, features, kept subcarriers, preprocessing settings
and data/processed/manifest.json: every recording, its split (or time ranges) and window counts.
That manifest is what step 2 uses to fill data/replay/ from TEST data only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from datasets import (CSIBENCH_SOURCES, LISTERS, MOTIONS, UNKNOWN, assign_splits,  # noqa: E402
                      load_amp, time_ranges)
from preprocess import make_windows, to_uniform  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((Path(__file__).resolve().parent / "config.json").read_text())
LABEL_KEYS = ("presence", "count", "motion", "source", "activity")


def rel(p: Path) -> str:
    """Repo-relative path with forward slashes, so the manifest works on any OS."""
    p = p.resolve()
    return p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else str(p)


def build_esp32(name: str) -> dict:
    pp, sp = CFG["preprocess"], CFG["split"]
    raw = ROOT / CFG["raw_dir"]
    recs = LISTERS[name](raw)
    if not recs:
        print(f"[{name}] no files under {raw}, skipped")
        return {}
    splits = assign_splits(recs, sp)

    t_start = time.time()
    loaded = []
    for i, r in enumerate(recs):
        t, amp = load_amp(r)
        loaded.append((r, t, amp))
        if (i + 1) % 200 == 0:
            print(f"[{name}] read {i + 1}/{len(recs)} files")

    # drop subcarriers that are zero in every packet of the whole dataset (CLAUDE.md section 4)
    keep = np.zeros(loaded[0][2].shape[1], bool)
    for _, _, amp in loaded:
        keep |= (amp > 0).any(axis=0)
    kept = np.where(keep)[0].tolist()

    win, hop, hz = pp["window"], pp["hop"], pp["target_hz"]
    X, lab, split_col, rec_col, t0_col = [], {k: [] for k in LABEL_KEYS}, [], [], []
    manifest_recs, native_rates = [], []
    for r, t, amp in loaded:
        amp = amp[:, keep]
        native_rates.append((len(t) - 1) / max(t[-1], 1e-9))
        s = splits[r.rec_id]
        ranges = time_ranges(float(t[-1]), sp["val_frac"], sp["test_frac"], sp["time_split_gap_s"]) \
            if s == "time" else None
        counts = {"train": 0, "val": 0, "test": 0}
        for grid, y in to_uniform(t, amp, pp):
            W, starts = make_windows(y, win, hop)
            for w, st in zip(W, starts):
                t0 = float(grid[st])
                if ranges is None:
                    ws = s
                else:
                    ws = next((k for k, (lo, hi) in ranges.items() if t0 >= lo and t0 + win / hz <= hi), None)
                    if ws is None:
                        continue                     # window falls in a gap between parts
                X.append(w.astype(np.float16))
                for k in LABEL_KEYS:
                    lab[k].append(r.labels[k])
                split_col.append(ws)
                rec_col.append(r.rec_id)
                t0_col.append(t0)
                counts[ws] += 1
        manifest_recs.append({
            "rec_id": r.rec_id, "path": rel(r.path), "group": r.group, "labels": r.labels, "info": r.info,
            "split": s, "time_ranges_s": ranges, "duration_s": round(float(t[-1]), 2),
            "packets": int(len(t)), "windows": counts,
        })

    out_dir = ROOT / CFG["processed_dir"] / "windows"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "dataset": name, "features": len(kept), "kept_subcarriers": kept,
        "native_hz_median": round(float(np.median(native_rates)), 1),
        "preprocess": pp, "split": sp, "motions": MOTIONS, "csibench_sources": CSIBENCH_SOURCES,
        "unknown_label": UNKNOWN,
    }
    np.savez_compressed(
        out_dir / f"{name}.npz",
        X=np.stack(X), **{k: np.asarray(v, np.int8) for k, v in lab.items()},
        split=np.asarray(split_col), rec=np.asarray(rec_col), t0=np.asarray(t0_col, np.float32),
        meta=json.dumps(meta))
    print(f"[{name}] {len(X)} windows x {win} x {len(kept)} features in {time.time() - t_start:.0f} s")
    return {"meta": meta, "file": rel(out_dir / f"{name}.npz"), "recordings": manifest_recs,
            "windows": summarise(lab, split_col)}


def build_csibench() -> dict:
    """Window the CSI-Bench subset npz (from data_tools/prepare_csibench_msr.py) into the common format."""
    cb = CFG["csibench"]
    src = ROOT / cb["npz"]
    if not src.exists():
        print(f"[csibench] {rel(src)} not found, skipped "
              "(see data_tools/GET_DATASETS.md)")
        return {}
    d = np.load(src, allow_pickle=False)
    labels = [str(x) for x in d["labels"]]
    if labels != CSIBENCH_SOURCES:
        raise SystemExit(f"[csibench] unexpected label list {labels}")
    X, lab, split_col, rec_col, t0_col = [], {k: [] for k in LABEL_KEYS}, [], [], []
    manifest_recs = []
    for i in range(len(d["X"])):
        x = d["X"][i].astype(np.float32)
        valid = np.where(np.abs(x).sum(axis=1) > 0)[0]
        n_valid = int(valid[-1]) + 1 if len(valid) else 0      # drop the zero padding at the end
        W, starts = make_windows(x[:n_valid], cb["window"], cb["hop"])
        s = str(d["split"][i])
        rec_id = f"csibench/{i}"
        for w, st in zip(W, starts):
            X.append(w.astype(np.float16))
            # Only the motion source is labelled. Whether a person is also in the room during
            # Fan / Pet / IRobot recordings is not stated, so presence and count stay masked.
            for k, v in dict(presence=UNKNOWN, count=UNKNOWN, motion=UNKNOWN,
                             source=int(d["y"][i]), activity=UNKNOWN).items():
                lab[k].append(v)
            split_col.append(s)
            rec_col.append(rec_id)
            t0_col.append(float(st))                           # in samples: the native rate is not given
        manifest_recs.append({"rec_id": rec_id, "split": s, "labels": {"source": int(d["y"][i])},
                              "valid_steps": n_valid, "windows": len(W)})
    if not X:
        print("[csibench] no windows (recordings shorter than one window?)")
        return {}
    out_dir = ROOT / CFG["processed_dir"] / "windows"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"dataset": "csibench", "features": int(d["X"].shape[2]), "csibench_sources": CSIBENCH_SOURCES,
            "motions": MOTIONS, "unknown_label": UNKNOWN, "window": cb["window"], "hop": cb["hop"],
            "note": "commercial WiFi, not ESP32; normalised per recording by prepare_csibench_msr.py; "
                    "not resampled (t0 is in samples)"}
    np.savez_compressed(out_dir / "csibench.npz", X=np.stack(X),
                        **{k: np.asarray(v, np.int8) for k, v in lab.items()},
                        split=np.asarray(split_col), rec=np.asarray(rec_col),
                        t0=np.asarray(t0_col, np.float32), meta=json.dumps(meta))
    print(f"[csibench] {len(X)} windows x {cb['window']} x {meta['features']} features")
    return {"meta": meta, "file": rel(out_dir / "csibench.npz"), "recordings": manifest_recs,
            "windows": summarise(lab, split_col)}


def summarise(lab: dict, split_col: list) -> dict:
    """Window counts per split and per labelled value, for the manifest and the report."""
    split_arr = np.asarray(split_col)
    out = {}
    for s in ("train", "val", "test"):
        m = split_arr == s
        out[s] = {"total": int(m.sum())}
        for k in LABEL_KEYS:
            v = np.asarray(lab[k])[m]
            v = v[v != UNKNOWN]
            if len(v):
                vals, cnt = np.unique(v, return_counts=True)
                out[s][k] = {str(int(a)): int(b) for a, b in zip(vals, cnt)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--datasets", nargs="+", default=["wicount", "wifall", "wallhack", "csibench"],
                    choices=["wicount", "wifall", "wallhack", "csibench"])
    args = ap.parse_args()

    man_path = ROOT / CFG["processed_dir"] / "manifest.json"
    manifest = json.loads(man_path.read_text()) if man_path.exists() else {}
    for name in args.datasets:
        res = build_csibench() if name == "csibench" else build_esp32(name)
        if res:
            manifest[name] = res
    man_path.parent.mkdir(parents=True, exist_ok=True)
    man_path.write_text(json.dumps(manifest, indent=1))
    print("manifest:", rel(man_path))
    for name, res in manifest.items():
        w = res["windows"]
        print(f"  {name:9s} train {w['train']['total']:6d}  val {w['val']['total']:5d}  test {w['test']['total']:5d}")


if __name__ == "__main__":
    main()
