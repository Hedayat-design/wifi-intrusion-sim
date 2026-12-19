"""
Run the scenario engine and the inference pipeline together in simulated time, without MQTT.

    python inference/simulate_offline.py                          # every preset, 3 episodes x 30 s
    python inference/simulate_offline.py --presets fan cat pcat --episodes 5
    python inference/simulate_offline.py --use ld2410c ld2450     # radar only (ablation)

Uses the engine's own scene logic, radar simulators and replay files (TEST data only), so it measures
what the live system would do. Prints a table per preset; --json writes every decision for step 8.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "simulation"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import scenario_engine as eng  # noqa: E402
from pipeline import Pipeline  # noqa: E402

eng.CFG["csi"]["replay_dir"] = str(ROOT / eng.CFG["csi"]["replay_dir"])   # run from any folder
SCENES = list(eng.PRESETS) + ["walk1:standing", "walk1:fall"]


def episode(pipe: Pipeline, scene: str, seconds: float, warmup: float, rng: random.Random) -> list[dict]:
    preset, _, motion = scene.partition(":")
    room = eng.Room()
    with room.lock:
        room.apply_preset(preset)
        if motion:
            room.motion = motion
    path = eng.find_recording(room)
    data = eng.load_csv(path) if path else None
    offset = rng.randrange(len(data)) if data is not None else 0     # start somewhere in the recording
    rate = eng.CFG["csi"]["rate_hz"]
    radar_every = int(rate / eng.CFG["radar_rate_hz"])
    decide_every = int(rate * pipe.cfg["inference"]["decision_period_s"])
    out = []
    for i in range(int(seconds * rate)):
        t = i / rate
        if data is not None:
            amp, src = data[(offset + i) % len(data)], "replay"
        else:
            amp, src = np.random.normal(20, 1, eng.CFG["csi"]["synthetic_subcarriers"]), "synthetic"
        pipe.on_csi({"ts": t, "amp": amp.tolist(), "source": src})
        if i % radar_every == 0:
            room.step(1 / eng.CFG["radar_rate_hz"])
            pipe.on_ld2410c({**eng.ld2410c_frame(room), "ts": t})
            pipe.on_ld2450({**eng.ld2450_frame(room), "ts": t})
        if i % decide_every == decide_every - 1 and t >= warmup:
            r = pipe.decide(now=t)
            truth = room.truth()
            out.append({"scene": scene, "t": round(t, 2), "csi_file": Path(path).name if path else None,
                        "truth": {k: truth[k] for k in ("presence", "people", "motion", "cat", "fan")},
                        "result": r})
    return out


def summarise(rows: list[dict]) -> dict:
    tp = np.array([r["truth"]["presence"] for r in rows])
    rp = np.array([r["result"]["presence"] for r in rows])
    ri = np.array([r["result"]["intrusion"] for r in rows])
    tc = np.array([r["truth"]["people"] for r in rows])
    rc = np.array([r["result"]["person_count"] for r in rows])
    pres = [r for r in rows if r["truth"]["presence"] and r["result"]["presence"]]
    motion_ok = [r["result"]["motion"] == r["truth"]["motion"] for r in pres]
    return {"n": len(rows), "presence_acc": float((tp == rp).mean()), "count_acc": float((tc == rc).mean()),
            "intrusion_rate": float(ri.mean()), "motion_acc": float(np.mean(motion_ok)) if motion_ok else None,
            "mean_conf": float(np.mean([r["result"]["confidence"] for r in rows])),
            "files": sorted({r["csi_file"] or "SYNTHETIC" for r in rows})}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--presets", nargs="+", default=SCENES)
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--warmup", type=float, default=3.0)
    ap.add_argument("--use", nargs="+", default=["wifi", "ld2410c", "ld2450"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", help="write every decision to this file")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)
    cfg = eng.CFG
    use = {k: k in args.use for k in ("wifi", "ld2410c", "ld2450")}
    all_rows = []
    models = Pipeline(cfg, use).models                     # load the two models once
    print(f"inputs used: {[k for k, v in use.items() if v]}")
    print(f"{'scene':16s} {'n':>4s} {'presence':>9s} {'count':>7s} {'intrusion':>10s} {'motion':>7s} {'conf':>5s}  csi files")
    for scene in args.presets:
        rows = []
        for _ in range(args.episodes):
            pipe = Pipeline(cfg, use, models)              # fresh buffers and fusion state per episode
            rows += episode(pipe, scene, args.seconds, args.warmup, rng)
        s = summarise(rows)
        all_rows += rows
        mot = "–" if s["motion_acc"] is None else f"{100 * s['motion_acc']:.0f}%"
        print(f"{scene:16s} {s['n']:4d} {100 * s['presence_acc']:8.0f}% {100 * s['count_acc']:6.0f}% "
              f"{100 * s['intrusion_rate']:9.0f}% {mot:>7s} {s['mean_conf']:5.2f}  {', '.join(s['files'])[:70]}")
    if args.json:
        Path(args.json).write_text(json.dumps(all_rows))
        print("decisions written to", args.json)


if __name__ == "__main__":
    main()
