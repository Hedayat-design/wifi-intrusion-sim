"""
Metrics and the results log (CLAUDE.md section 8). Every model's evaluation goes through here, so the
report tables are generated from reports/results_log.csv by scripts, never typed by hand.
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "reports" / "results_log.csv"
LOG_FIELDS = ["run_id", "time", "model", "task", "eval_set", "split", "n", "accuracy", "macro_f1",
              "false_alarm_rate", "miss_rate", "latency_ms", "classes_present", "notes"]


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, task: str, n_classes: int) -> dict:
    """accuracy, macro-F1 (over classes present in y_true), confusion matrix; for presence also
    false-alarm rate (empty windows called present) and miss rate (present windows called empty)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = list(range(n_classes))
    present = sorted(set(y_true.tolist()))
    out = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)) if len(y_true) else None,
        "macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0))
        if len(y_true) else None,
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "support": {str(c): int((y_true == c).sum()) for c in labels},
        "classes_present": present,
    }
    if task == "presence":
        neg, pos = y_true == 0, y_true == 1
        out["false_alarm_rate"] = float((y_pred[neg] == 1).mean()) if neg.any() else None
        out["miss_rate"] = float((y_pred[pos] == 0).mean()) if pos.any() else None
    return out


def new_run_id(model: str) -> str:
    return f"{model}-{time.strftime('%Y%m%d-%H%M%S')}"


def log_results(run_id: str, model: str, rows: list[dict]) -> None:
    """Append one CSV row per (task, eval_set, split) to reports/results_log.csv."""
    LOG.parent.mkdir(parents=True, exist_ok=True)
    new = not LOG.exists()
    with open(LOG, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        for r in rows:
            m = r["metrics"]
            w.writerow({
                "run_id": run_id, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "model": model,
                "task": r["task"], "eval_set": r["eval_set"], "split": r["split"], "n": m["n"],
                "accuracy": _fmt(m.get("accuracy")), "macro_f1": _fmt(m.get("macro_f1")),
                "false_alarm_rate": _fmt(m.get("false_alarm_rate")), "miss_rate": _fmt(m.get("miss_rate")),
                "latency_ms": _fmt(r.get("latency_ms")), "classes_present": json.dumps(m["classes_present"]),
                "notes": r.get("notes", ""),
            })


def _fmt(v) -> str:
    return "" if v is None else f"{v:.4f}"
