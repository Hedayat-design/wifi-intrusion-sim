"""
Sanity checks for data/processed/windows/*.npz (run after build_dataset.py).

    python training/check_processed.py

Checks: shapes and dtypes, no NaN / inf, label values in range, and NO LEAKAGE: a recording is in
exactly one split, except time-split recordings, whose windows in different splits must not overlap
in time. Also runs small self-tests of the preprocessing functions. Exits with an error on failure.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess import hampel, make_windows, normalise_windows, unwrap_timestamps_us  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((Path(__file__).resolve().parent / "config.json").read_text())
problems: list[str] = []


def check(cond: bool, msg: str) -> None:
    if not cond:
        problems.append(msg)


def self_tests() -> None:
    t = unwrap_timestamps_us(np.array([2**31 - 5000, -2**31 + 5000]))      # signed 32-bit wrap
    check(abs(t[1] - 0.01) < 1e-9, f"timestamp unwrap: got {t}")
    t = unwrap_timestamps_us(np.array([2**32 - 5000, 5000]))                # unsigned wrap
    check(abs(t[1] - 0.01) < 1e-9, f"timestamp unwrap (unsigned): got {t}")
    x = np.ones((50, 2), np.float32)
    x[20, 0] = 100.0
    y = hampel(x, 5, 3.0)
    check(y[20, 0] == 1.0 and y[20, 1] == 1.0, "hampel did not remove a spike")
    W, s = make_windows(np.zeros((450, 3)), 200, 100)
    check(W.shape == (3, 200, 3) and s.tolist() == [0, 100, 200], f"make_windows: {W.shape} {s}")
    n = normalise_windows(np.random.default_rng(0).normal(5, 3, (4, 200, 6)))
    check(np.allclose(n.mean(axis=(1, 2)), 0, atol=1e-4) and np.allclose(n.std(axis=(1, 2)), 1, atol=1e-3),
          "normalise_windows")


def check_file(path: Path) -> None:
    d = np.load(path, allow_pickle=False)
    meta = json.loads(str(d["meta"]))
    name = meta["dataset"]
    X = d["X"]
    n = len(X)
    print(f"{name:9s} X {X.shape} {X.dtype}, amplitude range {float(X.min()):.1f}..{float(X.max()):.1f}")
    check(X.ndim == 3 and X.shape[2] == meta["features"], f"{name}: bad X shape {X.shape}")
    check(bool(np.isfinite(X).all()), f"{name}: NaN or inf in X")
    for k in ("presence", "count", "motion", "source", "activity", "split", "rec", "t0"):
        check(len(d[k]) == n, f"{name}: {k} has {len(d[k])} rows, X has {n}")
    for k, hi in (("presence", 1), ("count", 3), ("motion", len(meta["motions"]) - 1),
                  ("source", len(meta["csibench_sources"]) - 1), ("activity", 2)):
        v = d[k]
        check(bool(((v == -1) | ((v >= 0) & (v <= hi))).all()), f"{name}: {k} out of range")
    check(set(np.unique(d["split"])) <= {"train", "val", "test"}, f"{name}: bad split values")

    # leakage: recordings in more than one split must have non-overlapping windows in time
    win_s = CFG["preprocess"]["window"] / CFG["preprocess"]["target_hz"]
    for rec in np.unique(d["rec"]):
        m = d["rec"] == rec
        splits = np.unique(d["split"][m])
        if len(splits) == 1:
            continue
        spans = {s: (d["t0"][m & (d["split"] == s)].min(), d["t0"][m & (d["split"] == s)].max() + win_s)
                 for s in splits}
        order = sorted(spans.items(), key=lambda kv: kv[1][0])
        for (s1, (_, e1)), (s2, (b2, _)) in zip(order, order[1:]):
            check(b2 >= e1, f"{name}: {rec} windows of {s1} and {s2} overlap in time")
    groups_per_split = {s: len(np.unique(d["rec"][d["split"] == s])) for s in ("train", "val", "test")}
    print(f"          recordings per split: {groups_per_split}")


def main() -> None:
    self_tests()
    files = sorted((ROOT / CFG["processed_dir"] / "windows").glob("*.npz"))
    if not files:
        sys.exit("no processed files; run python training/build_dataset.py first")
    for f in files:
        check_file(f)
    if problems:
        print("\nFAILED:")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
