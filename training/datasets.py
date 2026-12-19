"""
Dataset loaders: raw CSV files -> recordings with labels, plus the train/val/test split rules.

Each dataset is described as a list of Recording objects (no CSI loaded yet). load_amp() reads one
recording's CSI amplitude and timestamps. assign_splits() decides, per recording, which split it
belongs to, or, for classes that have only one recording, which time ranges go to which split.

Splits follow CLAUDE.md section 2: by recording / person / room, never by random window.
The split for a recording is also what step 2 (replay folders) uses to pick TEST data only.
"""
from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from preprocess import unwrap_timestamps_us

csv.field_size_limit(10 ** 8)

MOTIONS = ["walking", "standing", "sitting", "fall", "jump"]          # motion head classes
WIFALL_ACTIONS = {"walk": "walking", "stand": "standing", "sit": "sitting", "fall": "fall", "jump": "jump"}
CSIBENCH_SOURCES = ["Fan", "Human", "IRobot", "Pet"]                  # CSI-Bench 4-class label map
WALLHACK_LLTF = list(range(6, 32)) + list(range(33, 59))              # 52 L-LTF subcarriers of 128
UNKNOWN = -1                                                         # label not available -> masked


@dataclass
class Recording:
    dataset: str
    rec_id: str                    # unique within the project, e.g. "wallhack/NLOS/BQ/w3"
    path: Path
    group: str                     # split unit: recording, person or room
    labels: dict                   # presence / count / motion / source / activity (UNKNOWN if not given)
    info: dict = field(default_factory=dict)


# ---------------------------------------------------------------- listing recordings
def list_wicount(raw: Path) -> list[Recording]:
    recs = []
    for f in sorted((raw / "wicount" / "data").glob("*/*.csv")):
        n = int(f.parent.name)
        recs.append(Recording("wicount", f"wicount/{n}/{f.stem}", f, group=f.stem,
                              labels=dict(presence=int(n > 0), count=n, motion=UNKNOWN,
                                          source=UNKNOWN, activity=UNKNOWN),
                              info=dict(count_class=n)))
    return recs


def list_wifall(raw: Path) -> list[Recording]:
    recs = []
    for f in sorted((raw / "wifall" / "WiFall").glob("ID*/*/*.csv")):
        action = f.parent.name.lower()               # folder "Jump" is capitalised in the release
        person = f.parent.parent.name
        recs.append(Recording("wifall", f"wifall/{person}/{action}/{f.stem}", f, group=person,
                              # a person performs every clip, so presence = 1 is certain;
                              # the number of people in the room is not stated, so count is masked
                              labels=dict(presence=1, count=UNKNOWN,
                                          motion=MOTIONS.index(WIFALL_ACTIONS[action]),
                                          source=UNKNOWN, activity=UNKNOWN),
                              info=dict(person=person, action=action)))
    return recs


def list_wallhack(raw: Path) -> list[Recording]:
    recs = []
    for scen in ("LOS", "NLOS"):
        for ant in ("BQ", "PIFA"):
            for f in sorted((raw / "wallhack1.8k" / scen / ant).glob("*.csv")):
                kind = f.stem.rstrip("0123456789")         # b, w, ww
                idx = int(f.stem[len(kind):])
                activity = {"b": 0, "w": 1, "ww": 2}[kind]
                # BQ and PIFA files with the same name record the same session with two antenna
                # systems, and NLOS index = room, so the split unit is the index, shared by both.
                group = "b1" if kind == "b" else f"idx{idx}"
                recs.append(Recording("wallhack", f"wallhack/{scen}/{ant}/{f.stem}", f, group=group,
                                      labels=dict(presence=int(activity > 0),
                                                  # b1 = nobody (count 0, certain). The readme does not
                                                  # state how many people walk, so count is masked there.
                                                  count=0 if activity == 0 else UNKNOWN,
                                                  motion=UNKNOWN, source=UNKNOWN, activity=activity),
                                      info=dict(scenario=scen, antenna=ant, kind=kind, index=idx,
                                                room=idx if scen == "NLOS" and kind != "b" else None)))
    return recs


LISTERS = {"wicount": list_wicount, "wifall": list_wifall, "wallhack": list_wallhack}


# ---------------------------------------------------------------- reading CSI
def load_amp(rec: Recording) -> tuple[np.ndarray, np.ndarray]:
    """Return (t_seconds, amplitude (T, F)) for one ESP32 recording. Rows of the wrong length are skipped."""
    expect = 256 if rec.dataset == "wallhack" else 104
    ts, rows = [], []
    with open(rec.path, newline="") as f:
        for r in csv.DictReader(f):
            try:
                v = json.loads(r["data"])
                t = int(r["local_timestamp"])
            except (ValueError, KeyError, TypeError):
                continue
            if len(v) != expect:
                continue
            ts.append(t)
            rows.append(v)
    a = np.asarray(rows, dtype=np.float32).reshape(len(rows), -1, 2)
    if rec.dataset == "wallhack":
        a = a[:, WALLHACK_LLTF]
    amp = np.hypot(a[..., 0], a[..., 1])
    return unwrap_timestamps_us(np.asarray(ts)), amp


# ---------------------------------------------------------------- splits
def split_groups(groups: list[str], seed: int, val_frac: float, test_frac: float,
                 force_train: list[str] | None = None) -> dict[str, str]:
    """Shuffle groups with a fixed seed; at least one group each in val and test when n >= 3.

    force_train: groups that always go to train (e.g. a person with far more clips than the rest).
    Val / test sizes are still computed from the total number of groups.
    """
    forced = sorted(set(groups) & set(force_train or []))
    g = sorted(set(groups) - set(forced))
    random.Random(seed).shuffle(g)
    n = len(g) + len(forced)
    if n < 3:
        raise ValueError(f"need >= 3 groups for a group split, got {g + forced}")
    n_test = max(1, round(test_frac * n))
    n_val = max(1, round(val_frac * n))
    left = len(g) - n_test - n_val
    if left < 0 or (left == 0 and not forced):
        raise ValueError(f"not enough groups left for train: {g}")
    out = {x: "train" for x in forced}
    out.update({x: "test" for x in g[:n_test]})
    out.update({x: "val" for x in g[n_test:n_test + n_val]})
    out.update({x: "train" for x in g[n_test + n_val:]})
    return out


def time_ranges(duration_s: float, val_frac: float, test_frac: float, gap_s: float) -> dict[str, list[float]]:
    """Time split inside one recording: train | gap | val | gap | test (seconds from start)."""
    t_val = duration_s * (1 - val_frac - test_frac)
    t_test = duration_s * (1 - test_frac)
    return {"train": [0.0, t_val - gap_s / 2],
            "val": [t_val + gap_s / 2, t_test - gap_s / 2],
            "test": [t_test + gap_s / 2, duration_s]}


def assign_splits(recs: list[Recording], cfg: dict) -> dict[str, str]:
    """rec_id -> 'train' | 'val' | 'test' | 'time'. 'time' means: split by time inside the recording."""
    seed, vf, tf = cfg["seed"], cfg["val_frac"], cfg["test_frac"]
    out: dict[str, str] = {}
    ds = recs[0].dataset
    if ds == "wicount":
        # Counts with >= 3 recordings: split by recording, separately per count so every split has
        # every count. Counts with fewer recordings (0 and 3 have one each): time split.
        by_count: dict[int, list[Recording]] = {}
        for r in recs:
            by_count.setdefault(r.labels["count"], []).append(r)
        for n, rs in by_count.items():
            if len(rs) < 3:
                out.update({r.rec_id: "time" for r in rs})
            else:
                m = split_groups([r.group for r in rs], seed + n, vf, tf)
                out.update({r.rec_id: m[r.group] for r in rs})
    elif ds == "wifall":
        m = split_groups([r.group for r in recs], seed, vf, tf,            # by person
                         force_train=cfg.get("wifall_force_train", []))
        out.update({r.rec_id: m[r.group] for r in recs})
    elif ds == "wallhack":
        idx_groups = [r.group for r in recs if r.group != "b1"]
        m = split_groups(idx_groups, seed, vf, tf)                       # by recording index / room
        for r in recs:
            out[r.rec_id] = "time" if r.group == "b1" else m[r.group]
    else:
        raise ValueError(ds)
    return out
