"""
Evaluate a trained CNN-BiLSTM on the VAL and TEST splits (runs automatically after train_cnn.py).

    python training/evaluate_cnn.py                       # models/cnn_bilstm.pt
    python training/evaluate_cnn.py --model models/x.pt

For every head and every dataset that has that label: accuracy, macro-F1 (+ false-alarm and miss rate
for presence). Labels held out from training (cnn.mask_labels) are evaluated too and marked
"(held out)": that is the unseen-dataset check. Writes reports/cnn_bilstm.json,
reports/tables/cnn_bilstm.md and appends to reports/results_log.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cnn_data import load_all  # noqa: E402
from datasets import CSIBENCH_SOURCES, MOTIONS  # noqa: E402
from metrics import evaluate, log_results  # noqa: E402
from model import HEADS, load  # noqa: E402
from preprocess import normalise_windows  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((Path(__file__).resolve().parent / "config.json").read_text())
CLASS_NAMES = {"presence": ["empty", "present"], "count": ["0", "1", "2", "3"],
               "motion": MOTIONS, "source": CSIBENCH_SOURCES}


@torch.no_grad()
def predict(model, X: np.ndarray, domain: str, bs: int = 256) -> dict[str, np.ndarray]:
    outs: dict[str, list] = {h: [] for h in model.head_names}
    for s in range(0, len(X), bs):
        o = model(torch.from_numpy(X[s:s + bs]), domain)
        for h, v in o.items():
            outs[h].append(v.argmax(1).numpy())
    return {h: np.concatenate(v) if v else np.empty(0, int) for h, v in outs.items()}


def run(model_path: Path, processed_dir: Path, report: bool = True) -> dict:
    """report=False (experiments): only return the results, write nothing to reports/ or the results log."""
    model, ck = load(model_path)
    C = ck["cnn_config"]
    data = load_all(processed_dir / "windows", C)
    run_id = ck["run_id"]
    CLASS_NAMES["motion"] = ck["motions"]
    CLASS_NAMES["source"] = ck["csibench_sources"]

    preds = {n: predict(model, d["X"], d["domain"]) for n, d in data.items() if d["domain"] in model.domains}
    results, log_rows = {}, []
    for h in model.head_names:
        results[h] = {"trained_on": [n for n, d in data.items()
                                     if (d["train_labels"][h][d["split"] == "train"] >= 0).any()], "eval": {}}
        eval_sets = {}
        for n, d in data.items():
            if n not in preds or not (d["labels"][h] >= 0).any():
                continue
            held_out = n not in results[h]["trained_on"]
            eval_sets[n + (" (held out)" if held_out else "") + (" (assumed label)" if h in d["assumed"] else "")] = [(n, None)]
        trained = [n for n in results[h]["trained_on"] if n in preds]
        if len(trained) > 1:
            eval_sets["all trained datasets"] = [(n, None) for n in trained]
        if h == "presence" and "wallhack" in trained:
            eval_sets["wallhack LOS"] = [("wallhack", "/LOS/")]
            eval_sets["wallhack NLOS (through wall)"] = [("wallhack", "/NLOS/")]
        for es, parts in eval_sets.items():
            for split in ("val", "test"):
                yt, yp = [], []
                for n, rec_filter in parts:
                    d = data[n]
                    m = (d["split"] == split) & (d["labels"][h] >= 0)
                    if rec_filter:
                        m &= np.char.find(d["rec"], rec_filter) >= 0
                    yt.append(d["labels"][h][m])
                    yp.append(preds[n][h][m])
                yt, yp = np.concatenate(yt), np.concatenate(yp)
                if not len(yt):
                    continue
                met = evaluate(yt, yp, h, HEADS[h])
                results[h]["eval"][f"{es} | {split}"] = met
                log_rows.append({"task": h, "eval_set": es, "split": split, "metrics": met})

    # latency per window: normalisation + forward pass of one window, CPU
    any_set = next(iter(data.values()))
    raw = np.load(processed_dir / "windows" / f"{next(iter(data))}.npz")["X"][: C["latency_repeats"]]
    times = []
    with torch.no_grad():
        for w in raw:
            t0 = time.perf_counter()
            x = normalise_windows(w, C["normalisation"])
            model(torch.from_numpy(x[None]), any_set["domain"])
            times.append((time.perf_counter() - t0) * 1000)
    latency = float(np.median(times))
    for r in log_rows:
        r["latency_ms"] = latency
        r["notes"] = f"best epoch {ck['best_epoch']}"

    out = {"run_id": run_id, "model_file": str(model_path.name), "best_epoch": ck["best_epoch"],
           "n_params": ck["n_params"], "train_minutes": ck.get("train_minutes"),
           "epochs_run": ck.get("epochs_run"), "median_epoch_s": ck.get("median_epoch_s"),
           "latency_ms_median": latency,
           "torch_threads": torch.get_num_threads(), "config": C, **results}
    if not report:
        return out
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "cnn_bilstm.json").write_text(json.dumps(out, indent=1))
    log_results(run_id, "cnn_bilstm", log_rows)
    write_tables(out)
    print(f"latency per window: {latency:.1f} ms median ({torch.get_num_threads()} threads)")
    print("wrote reports/cnn_bilstm.json, reports/tables/cnn_bilstm.md, reports/results_log.csv")
    return out


def pct(v) -> str:
    return "–" if v is None else f"{100 * v:.1f}%"


def write_tables(out: dict) -> None:
    L = ["# CNN-BiLSTM multi-task model", "",
         f"Generated by `training/evaluate_cnn.py`, run `{out['run_id']}`. Do not edit by hand.",
         f"{out['n_params'] / 1e6:.2f} M parameters, best epoch {out['best_epoch']} of "
         f"{out.get('epochs_run') or '?'} (early stopping), "
         + (f"about {out['median_epoch_s']:.0f} s per epoch on CPU. " if out.get("median_epoch_s")
            else f"{out['train_minutes']} min wall clock (includes any time the PC slept). ")
         + f"Latency per window (normalise + forward, CPU, "
         f"{out['torch_threads']} threads): {out['latency_ms_median']:.1f} ms median.",
         "Windows: 2 s, 50% overlap. \"(held out)\" = this dataset's labels for this head were not used in training."]
    for h in ("presence", "count", "motion", "source"):
        if h not in out:
            continue
        L += ["", f"## {h.capitalize()}", "", f"Trained on: {', '.join(out[h]['trained_on'])}.", ""]
        L += ["| Eval set | Split | n | Accuracy | Macro-F1 | False-alarm rate | Miss rate | Recall per class (" +
              " / ".join(CLASS_NAMES[h]) + ") |", "|---|---|---|---|---|---|---|---|"]
        for key, m in out[h]["eval"].items():
            es, split = key.split(" | ")
            cm = np.array(m["confusion"])
            sup = cm.sum(axis=1)
            rec = " / ".join(pct(cm[i, i] / sup[i]) if sup[i] else "–" for i in range(len(sup)))
            L.append(f"| {es} | {split} | {m['n']} | {pct(m['accuracy'])} | {pct(m['macro_f1'])} | "
                     f"{pct(m.get('false_alarm_rate'))} | {pct(m.get('miss_rate'))} | {rec} |")
        for key, m in out[h]["eval"].items():
            if key.endswith("| test") and h != "presence" and "all trained" not in key:
                names = CLASS_NAMES[h]
                L += ["", f"Confusion matrix, {key} (rows = true, columns = predicted):", "",
                      "| true \\ pred | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
                L += [f"| {names[i]} | " + " | ".join(str(v) for v in row) + " |"
                      for i, row in enumerate(m["confusion"]) if sum(row)]
    L += ["", "## Caveats (state these with the numbers)", "",
          "- Empty-room windows (WiCount 0, Wallhack `b1`) and WiCount 3 people each come from a single recording, "
          "split by time with a 4 s gap, so their val/test windows share a recording with training windows: "
          "false-alarm rate and count 0 / 3 recall are likely optimistic.",
          "- WiCount count 1 and 2 have one val and one test recording each.",
          "- Held-out rows test data whose labels the model never trained on (different room / people).",
          "- \"(assumed label)\" rows use a label the dataset does not state; the team assumed it "
          "(cnn.assume_labels in training/config.json, e.g. WiFall: one person per clip)."]
    aug = out["config"].get("augment", {})
    if aug.get("enabled"):
        L.append("- Trained with data augmentation (" + ", ".join(f"{k} {v}" for k, v in aug.items()
                                                                 if k not in ("enabled",) and not k.startswith("_")) + ").")
    p = ROOT / "reports" / "tables" / "cnn_bilstm.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "cnn_bilstm.pt"))
    ap.add_argument("--processed-dir", default=str(ROOT / CFG["processed_dir"]))
    a = ap.parse_args()
    run(Path(a.model), Path(a.processed_dir))
