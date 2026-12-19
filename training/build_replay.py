"""
Build step 2: fill data/replay/<scene>/ with TEST-split recordings for the scenario engine.

Run from the repo root (after build_dataset.py, which writes the split manifest this script reads):
    python training/build_replay.py

Each replay CSV is what a virtual ESP32 would send: one packet per row, one raw CSI amplitude per
subcarrier (52 columns, header row sc0..sc51), resampled to exactly 100 Hz so that the engine,
which streams at 100 rows per second, plays it back in real time. No Hampel filter or normalisation:
the inference service does its own preprocessing, exactly as it would on live data.

Only TEST data is used (CLAUDE.md section 2). For recordings that were split by time, only the test
time range is written. data/replay/manifest.json records where every file came from.

Scenes that no ESP32 dataset covers (0p_fan, 0p_cat, 1p_walking_cat) are left empty on purpose:
the engine then falls back to 0p / 1p_walking and its status shows which file is playing.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from datasets import LISTERS, load_amp  # noqa: E402
from preprocess import resample, split_at_gaps  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((Path(__file__).resolve().parent / "config.json").read_text())
SIM_CFG = json.loads((ROOT / "simulation" / "config.json").read_text())
HZ = SIM_CFG["csi"]["rate_hz"]
REPLAY = ROOT / SIM_CFG["csi"]["replay_dir"]

WALLHACK_WALKERS = CFG["cnn"]["assume_labels"]["wallhack"]["count"]   # team assumption, see config note
WIFALL_SCENE = {"walking": "1p_walking", "standing": "1p_standing", "sitting": "1p_sitting", "fall": "1p_fall"}


def scene_for(rec: dict) -> tuple[str | None, str]:
    """Scene folder for one recording, plus a note on what the ground truth rests on."""
    ds = rec["rec_id"].split("/")[0]
    info, lab = rec["info"], rec["labels"]
    if ds == "wicount":
        n = lab["count"]
        if n == 0:
            return "0p", "WiCount folder 0: empty room"
        return f"{n}p_walking", (f"WiCount folder {n}: {n} people. The dataset does not state what they were "
                                 "doing; placed in the walking scene because that is the scene for this count")
    if ds == "wifall":
        scene = WIFALL_SCENE.get({"walk": "walking", "stand": "standing", "sit": "sitting",
                                  "fall": "fall"}.get(info["action"], ""))
        return scene, f"WiFall {info['person']} action '{info['action']}' (one person performing the action)"
    if ds == "wallhack":
        if info["kind"] == "b":
            return "0p", f"Wallhack {info['scenario']}/{info['antenna']} b1: no presence"
        if info["kind"] == "w":
            n = WALLHACK_WALKERS
            return f"{n}p_walking", (f"Wallhack {info['scenario']}/{info['antenna']} w{info['index']}: walking. "
                                     f"Number of walkers not stated in the dataset or paper; the team states {n} "
                                     "(training/config.json cnn.assume_labels)")
        return None, "walking + arm-waving has no matching scene"
    return None, ""


def amp_100hz(t: np.ndarray, amp: np.ndarray, lo: float = 0.0, hi: float = float("inf")) -> np.ndarray:
    """Raw amplitude resampled to the engine rate, restricted to [lo, hi] seconds, gaps > max_gap dropped."""
    parts = []
    for a, b in split_at_gaps(t, CFG["preprocess"]["max_gap_s"]):
        g, y = resample(t[a:b], amp[a:b], HZ)
        keep = (g >= lo) & (g <= hi)
        if keep.any():
            parts.append(y[keep])
    return np.concatenate(parts) if parts else np.empty((0, amp.shape[1]), np.float32)


def write_csv(path: Path, x: np.ndarray) -> None:
    header = ",".join(f"sc{i}" for i in range(x.shape[1]))
    np.savetxt(path, x, delimiter=",", fmt="%.3f", header=header, comments="")


def main() -> None:
    man_path = ROOT / CFG["processed_dir"] / "manifest.json"
    if not man_path.exists():
        sys.exit("data/processed/manifest.json not found: run python training/build_dataset.py first")
    manifest = json.loads(man_path.read_text())

    # start clean, but keep the folder's .gitkeep
    for p in REPLAY.iterdir() if REPLAY.exists() else []:
        if p.is_dir():
            shutil.rmtree(p)
        elif p.name != ".gitkeep":
            p.unlink()
    REPLAY.mkdir(parents=True, exist_ok=True)

    raw = ROOT / CFG["raw_dir"]
    files_out = []
    wifall_groups: dict[tuple[str, str], list] = {}
    for ds in ("wicount", "wifall", "wallhack"):
        if ds not in manifest:
            print(f"[{ds}] not in the processed manifest, skipped")
            continue
        recs = {r.rec_id: r for r in LISTERS[ds](raw)}
        kept = manifest[ds]["meta"]["kept_subcarriers"]
        for m in manifest[ds]["recordings"]:
            # TEST data only: a whole test recording, or the test time range of a time-split one
            if m["split"] == "test":
                lo, hi = 0.0, float("inf")
            elif m["split"] == "time":
                lo, hi = m["time_ranges_s"]["test"]
            else:
                continue
            scene, note = scene_for(m)
            if scene is None:
                continue
            t, amp = load_amp(recs[m["rec_id"]])
            x = amp_100hz(t, amp[:, kept], lo, hi)
            if not len(x):
                continue
            src = {"rec_id": m["rec_id"], "raw_file": m["path"], "split": m["split"],
                   "test_range_s": None if m["split"] == "test" else [round(lo, 2), round(hi, 2)]}
            if ds == "wifall":
                # ~3 s clips: join one person's clips of one action end to end into a single file
                wifall_groups.setdefault((scene, m["info"]["person"]), []).append((x, src, note))
                continue
            name = m["rec_id"].replace("/", "__") + ".csv"
            files_out.append((scene, name, x, [src], note))

    for (scene, person), items in sorted(wifall_groups.items()):
        x = np.concatenate([i[0] for i in items])
        files_out.append((scene, f"wifall__{person}__{scene}.csv", x, [i[1] for i in items],
                          items[0][2].split(" action")[0] + f" '{scene.split('_', 1)[1]}': {len(items)} clips "
                          "of ~3 s joined end to end"))

    entries = []
    for scene, name, x, sources, note in files_out:
        d = REPLAY / scene
        d.mkdir(exist_ok=True)
        write_csv(d / name, x)
        entries.append({"scene": scene, "file": f"{scene}/{name}", "seconds": round(len(x) / HZ, 1),
                        "subcarriers": int(x.shape[1]), "truth_note": note, "sources": sources})

    scenes = sorted({e["scene"] for e in entries})
    summary = {s: {"files": sum(e["scene"] == s for e in entries),
                   "seconds": round(sum(e["seconds"] for e in entries if e["scene"] == s), 1)} for s in scenes}
    missing = [s for s in ("0p", "1p_walking", "2p_walking", "3p_walking", "1p_sitting", "1p_standing",
                           "1p_fall", "0p_fan", "0p_cat", "1p_walking_cat") if s not in summary]
    (REPLAY / "manifest.json").write_text(json.dumps({
        "note": "TEST split only. Raw CSI amplitude at 100 Hz, no filtering. Built by training/build_replay.py.",
        "rate_hz": HZ, "scenes": summary,
        "no_real_recording": {s: "no ESP32 recording exists for this scene; the engine falls back "
                                 "(drops _fan, then _cat) or streams flagged synthetic data" for s in missing},
        "files": entries}, indent=1))

    print(f"{'scene':16s} files  seconds")
    for s, v in summary.items():
        print(f"{s:16s} {v['files']:5d}  {v['seconds']:7.1f}")
    print("no real recording:", ", ".join(missing))
    print("manifest:", (REPLAY / "manifest.json").relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
