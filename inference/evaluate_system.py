"""
Build step 8: system-level evaluation for the results chapter (CLAUDE.md section 8).

Runs the scenario engine (scenes, radar simulators, TEST-split replay CSI) and the full inference pipeline
in simulated time, with no broker, and scores every 1 s decision against the ground truth:

  1. Ablation: WiFi only / radar only / WiFi + LD2410C / WiFi + LD2450 / all three
     (weights of the inputs used are rescaled to sum to 1).
  2. False alarms in the empty, fan and cat scenes: WiFi only vs fused.
  3. Radar noise sweep: radar error rates scaled x0 .. x3 around the assumed values in config radar_model.
  4. Time to alarm and latency per decision.

    python inference/evaluate_system.py                 # full run (about 15-25 min on a laptop CPU)
    python inference/evaluate_system.py --quick         # 1 episode per scene, for a smoke test

Writes reports/system_eval.json and reports/tables/system_eval.md (generated, do not edit by hand).
Every episode uses the same seed in every configuration, so configurations see identical scenes.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import simulate_offline as so  # noqa: E402  (sets up the engine import and replay path)
from pipeline import ROOT, Pipeline  # noqa: E402

eng = so.eng
EMPTY_SCENES = ["empty", "fan", "cat"]
ABLATION = [("WiFi only", ["wifi"]), ("Radar only (LD2410C + LD2450)", ["ld2410c", "ld2450"]),
            ("WiFi + LD2410C", ["wifi", "ld2410c"]), ("WiFi + LD2450", ["wifi", "ld2450"]),
            ("All three (fused)", ["wifi", "ld2410c", "ld2450"])]
NOISE_LEVELS = [0.0, 0.5, 1.0, 2.0, 3.0]
BASE_RM = copy.deepcopy(eng.RM)


def set_radar_noise(k: float) -> None:
    """k = 1: assumed config values. Miss rates (1 - p_detect), cat / fan trigger rates and position noise are
    multiplied by k (clipped to [0, 1])."""
    for radar, m in BASE_RM.items():
        if radar.startswith("_"):
            continue
        for key, v in m.items():
            if key.startswith("p_detect") or key.startswith("p_track"):
                if "cat" in key:
                    eng.RM[radar][key] = float(np.clip(v * k, 0, 1))
                else:
                    eng.RM[radar][key] = float(np.clip(1 - (1 - v) * k, 0, 1))
            elif key.startswith("p_false"):
                eng.RM[radar][key] = float(np.clip(v * k, 0, 1))
            elif key.endswith("noise_m"):
                eng.RM[radar][key] = v * k


def run_config(models, use: list[str], scenes: list[str], episodes: int, seconds: float) -> list[dict]:
    rows = []
    for si, scene in enumerate(scenes):
        for ep in range(episodes):
            seed = 1000 + 100 * si + ep
            random.seed(seed)
            np.random.seed(seed)
            pipe = Pipeline(eng.CFG, {k: k in use for k in ("wifi", "ld2410c", "ld2450")}, models)
            for r in so.episode(pipe, scene, seconds, 0.0, random.Random(seed)):
                r["episode"] = ep
                rows.append(r)
    return rows


def metrics(rows: list[dict], warmup: float) -> dict:
    """Scores decisions after the warm-up (the model needs 2 s of CSI) plus time to alarm per episode."""
    scored = [r for r in rows if r["t"] >= warmup]
    occ = [r for r in scored if r["truth"]["presence"]]
    emp = [r for r in scored if not r["truth"]["presence"]]
    both = [r for r in occ if r["result"]["presence"] and r["truth"]["motion"]]
    out = {
        "decisions": len(scored),
        "presence_acc": _mean([r["result"]["presence"] == r["truth"]["presence"] for r in scored]),
        "count_acc": _mean([r["result"]["person_count"] == r["truth"]["people"] for r in scored]),
        "detection_rate": _mean([r["result"]["intrusion"] for r in occ]),
        "false_alarm_rate": _mean([r["result"]["intrusion"] for r in emp]),
        # motion comes only from WiFi: None (not 0%) when no decision has a motion at all
        "motion_acc": (_mean([r["result"]["motion"] == r["truth"]["motion"] for r in both])
                       if any(r["result"]["motion"] for r in both) else None),
        "n_occupied": len(occ), "n_empty": len(emp), "n_motion": len(both),
    }
    tta = []
    for key in {(r["scene"], r["episode"]) for r in rows if r["truth"]["presence"]}:
        ep = sorted((r for r in rows if (r["scene"], r["episode"]) == key), key=lambda r: r["t"])
        first = next((r["t"] for r in ep if r["result"]["intrusion"]), None)
        tta.append(first)
    hit = [t for t in tta if t is not None]
    out["time_to_alarm_s_median"] = float(np.median(hit)) if hit else None
    out["episodes_never_alarmed"] = sum(t is None for t in tta)
    return out


def _mean(v):
    return float(np.mean(v)) if len(v) else None


def latency(models) -> dict:
    """Wall-clock time of one full decision (buffers + both models + fusion), CPU."""
    random.seed(0)
    pipe = Pipeline(eng.CFG, None, models)
    room = eng.Room()
    room.apply_preset("walk1")
    data = eng.load_csv(eng.find_recording(room))
    for i in range(300):
        pipe.on_csi({"ts": i / 100, "amp": data[i % len(data)].tolist(), "source": "replay"})
        if i % 10 == 0:
            pipe.on_ld2410c({**eng.ld2410c_frame(room), "ts": i / 100})
            pipe.on_ld2450({**eng.ld2450_frame(room), "ts": i / 100})
    times, model_ms = [], []
    for _ in range(50):
        t0 = time.perf_counter()
        r = pipe.decide(now=3.0)
        times.append((time.perf_counter() - t0) * 1000)
        model_ms.append(r["model_ms"])
    return {"decision_ms_median": float(np.median(times)), "models_ms_median": float(np.median(model_ms)),
            "decision_period_ms": 1000 * eng.CFG["inference"]["decision_period_s"]}


def pct(v) -> str:
    return "–" if v is None else f"{100 * v:.1f}%"


def write_tables(res: dict) -> None:
    a = res["settings"]
    L = ["# System evaluation (simulated scenes, TEST-split CSI)", "",
         f"Generated by `inference/evaluate_system.py` on {res['generated']}. Do not edit by hand.",
         f"{a['episodes']} episodes × {a['seconds']:.0f} s per scene, one decision per second, the first "
         f"{a['warmup_s']:.0f} s of each episode not scored (the model needs 2 s of CSI). Scenes: "
         + ", ".join(f"`{s}`" for s in a["scenes"]) + ".",
         "Detection rate = share of occupied-scene decisions with an intrusion alarm; false-alarm rate = share of "
         "empty / fan / cat decisions with an alarm. Count and presence accuracy are over all scored decisions.", "",
         "## 1. Ablation (radar error rates as assumed in config)", "",
         "| Inputs | Presence acc | Count acc | Detection rate | False-alarm rate | Motion acc | Median time to alarm | Episodes never alarmed |",
         "|---|---|---|---|---|---|---|---|"]
    for name, m in res["ablation"].items():
        if "wifi" not in dict(ABLATION).get(name, ["wifi"]):
            m = {**m, "motion_acc": None}   # radars give no motion type (runs before this fix stored 0)
        tta = m["time_to_alarm_s_median"]
        tta = "–" if tta is None else f"{tta:.0f} s"
        L.append(f"| {name} | {pct(m['presence_acc'])} | {pct(m['count_acc'])} | {pct(m['detection_rate'])} | "
                 f"{pct(m['false_alarm_rate'])} | {pct(m['motion_acc'])} | {tta} | {m['episodes_never_alarmed']} |")
    L += ["", "## 2. False alarms in the false-trigger scenes", "",
          "| Scene | " + " | ".join(n for n, _ in ABLATION) + " |", "|---" * (len(ABLATION) + 1) + "|"]
    for sc in EMPTY_SCENES:
        L.append(f"| `{sc}` | " + " | ".join(pct(res["per_scene"][n][sc]["false_alarm_rate"]) for n, _ in ABLATION) + " |")
    L += ["", "WiFi in the fan and cat scenes is real empty-room ESP32 CSI: no ESP32 recording with a fan or a cat "
          "exists, so only the simulated radars see them. These rows therefore test the radar side and fusion, "
          "not WiFi robustness to fans or pets.", "",
          "## 3. Per scene, all three inputs", "",
          "| Scene | Presence acc | Count acc | Alarm rate | Motion acc |", "|---|---|---|---|---|"]
    for sc, m in res["per_scene"]["All three (fused)"].items():
        alarm = m["false_alarm_rate"] if sc in EMPTY_SCENES else m["detection_rate"]
        L.append(f"| `{sc}` | {pct(m['presence_acc'])} | {pct(m['count_acc'])} | {pct(alarm)} | {pct(m['motion_acc'])} |")
    L += ["", "## 4. Radar noise sweep", "",
          "Radar miss rates, cat / fan trigger rates and position noise multiplied by the factor (×1 = assumed "
          "config values, ×0 = perfect radars).", "",
          "| Radar error × | Fused: detection | Fused: false alarms | Fused: count acc | Radar only: detection | Radar only: false alarms | Radar only: count acc |",
          "|---|---|---|---|---|---|---|"]
    for k, m in res["noise_sweep"].items():
        f, r = m["fused"], m["radar_only"]
        L.append(f"| {k} | {pct(f['detection_rate'])} | {pct(f['false_alarm_rate'])} | {pct(f['count_acc'])} | "
                 f"{pct(r['detection_rate'])} | {pct(r['false_alarm_rate'])} | {pct(r['count_acc'])} |")
    lat = res["latency"]
    L += ["", "## 5. Latency", "",
          f"One full decision (CSI buffer, resampling, Hampel, Random Forest, CNN-BiLSTM, fusion): "
          f"{lat['decision_ms_median']:.0f} ms median on CPU, of which models {lat['models_ms_median']:.0f} ms; "
          f"a decision is made every {lat['decision_period_ms']:.0f} ms.", "",
          "## Caveats (state these with the numbers)", "",
          "- With two inputs the weights are rescaled (e.g. WiFi 0.57 + LD2450 0.43), so neither input alone reaches "
          "the 0.6 threshold and both must agree; with only the two radars (0.5 each) the same holds. This is why "
          "WiFi + LD2450 and radar only detect less: the simulated LD2450 often loses a still person.",
          ("- Count rule: the LD2450 override may not lower the count to 0 while confidence is above the threshold "
           "(`fusion.count_override_can_zero = false`, team decision Dec 17 2026). With the original rule, the LD2450 "
           "losing a still person turned count 1 into 0 and 'count 0 ⇒ presence false' cancelled the alarm "
           "(evaluation before the change: fused detection 93.0%)."
           if not res["settings"]["fusion"].get("count_override_can_zero", True) else
           "- Fused misses of still people: the LD2450 count override (stable 3 windows, within ±1) can lower a WiFi "
           "count of 1 to 0 when the LD2450 loses a still person, and then 'count 0 ⇒ presence false' clears the "
           "alarm even when confidence is above 0.6 (`fusion.count_override_can_zero = true`, the original rule)."),
          "- Radars are simulators with ASSUMED error rates (`simulation/config.json → radar_model`), so every radar "
          "and fused number depends on those assumptions; section 4 shows how much.",
          "- Ground-truth people counts for Wallhack walking (3) and WiFall (1) are team assumptions "
          "(`training/config.json → cnn.assume_labels`).",
          "- Scenes reuse a few test recordings (e.g. `still` = two WiFall people), and windows overlap, so the "
          "decisions are not independent samples. Model-level test results are in `model_comparison.md`.",
          "- The system reports motion only as walking / standing / sitting / fall (`inference.motion_classes`)."]
    p = ROOT / "reports" / "tables" / "system_eval.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--warmup", type=float, default=3.0)
    ap.add_argument("--quick", action="store_true", help="1 episode of 15 s per scene, two noise levels")
    ap.add_argument("--tables-only", action="store_true", help="rewrite the .md table from reports/system_eval.json")
    args = ap.parse_args()
    if args.tables_only:
        write_tables(json.loads((ROOT / "reports" / "system_eval.json").read_text()))
        print("wrote reports/tables/system_eval.md")
        return
    if args.quick:
        args.episodes, args.seconds = 1, 15
    scenes = so.SCENES
    t0 = time.time()
    models = Pipeline(eng.CFG).models
    res = {"generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
           "settings": {"episodes": args.episodes, "seconds": args.seconds, "warmup_s": args.warmup,
                        "scenes": scenes, "radar_model": BASE_RM, "fusion": eng.CFG["fusion"],
                        "models": models.versions},
           "ablation": {}, "per_scene": {}, "noise_sweep": {}}

    set_radar_noise(1.0)
    for name, use in ABLATION:
        rows = run_config(models, use, scenes, args.episodes, args.seconds)
        res["ablation"][name] = metrics(rows, args.warmup)
        res["per_scene"][name] = {sc: metrics([r for r in rows if r["scene"] == sc], args.warmup) for sc in scenes}
        m = res["ablation"][name]
        print(f"{name:32s} presence {pct(m['presence_acc'])}  count {pct(m['count_acc'])}  detection "
              f"{pct(m['detection_rate'])}  false alarms {pct(m['false_alarm_rate'])}  ({time.time() - t0:.0f} s)",
              flush=True)

    for k in ([0.0, 3.0] if args.quick else NOISE_LEVELS):
        set_radar_noise(k)
        res["noise_sweep"][f"×{k:g}"] = {
            "fused": metrics(run_config(models, ["wifi", "ld2410c", "ld2450"], scenes, args.episodes, args.seconds), args.warmup),
            "radar_only": metrics(run_config(models, ["ld2410c", "ld2450"], scenes, args.episodes, args.seconds), args.warmup)}
        f = res["noise_sweep"][f"×{k:g}"]["fused"]
        print(f"radar error ×{k:g}: fused detection {pct(f['detection_rate'])} false alarms "
              f"{pct(f['false_alarm_rate'])}  ({time.time() - t0:.0f} s)", flush=True)
    set_radar_noise(1.0)

    res["latency"] = latency(models)
    res["runtime_s"] = round(time.time() - t0)
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "system_eval.json").write_text(json.dumps(res, indent=1))
    write_tables(res)
    print(f"wrote reports/system_eval.json and reports/tables/system_eval.md ({res['runtime_s']} s)")


if __name__ == "__main__":
    main()
