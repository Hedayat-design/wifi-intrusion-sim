"""Loading the processed windows for the neural models (shared by train_cnn.py and evaluate_cnn.py)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from model import HEADS, domain_key
from preprocess import normalise_windows

LABELS = list(HEADS)       # presence, count, motion, source


def load_all(windows_dir: Path, cfg: dict) -> dict:
    """Every <dataset>.npz in windows_dir -> dict with normalised X, original labels and training labels
    (training labels have cfg['mask_labels'] applied: those are held out and only evaluated)."""
    data = {}
    for p in sorted(windows_dir.glob("*.npz")):
        d = np.load(p, allow_pickle=False)
        name = json.loads(str(d["meta"]))["dataset"]
        X = normalise_windows(d["X"], cfg["normalisation"]).astype(np.float32)
        labels = {h: d[h].astype(np.int64) for h in LABELS}
        # labels the dataset does not state but the team decided to assume (e.g. WiFall: one person per clip).
        # Stored data keep -1; the assumption is applied here and marked "(assumed label)" in every table.
        assumed = {h: v for h, v in cfg.get("assume_labels", {}).get(name, {}).items() if not h.startswith("_")}
        for h, v in assumed.items():
            labels[h] = np.where(labels[h] >= 0, labels[h], v).astype(np.int64)
        train_labels = {h: v.copy() for h, v in labels.items()}
        for h in cfg["mask_labels"].get(name, []):
            train_labels[h][:] = -1
        data[name] = {"X": X, "labels": labels, "train_labels": train_labels, "split": d["split"],
                      "rec": d["rec"].astype(str), "domain": domain_key(name, X.shape[2], cfg["adapter_by"]),
                      "assumed": sorted(assumed)}
    return data


def heads_in_use(data: dict) -> list[str]:
    """Heads that have at least one training label."""
    return [h for h in LABELS
            if any((d["train_labels"][h][d["split"] == "train"] >= 0).any() for d in data.values())]
