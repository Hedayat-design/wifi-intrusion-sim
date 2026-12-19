"""
Build step 3: Random Forest baseline (PCA + STFT features) for presence and people count.

Run from the repo root (after build_dataset.py):
    python training/train_rf.py

Trains on the TRAIN split, reports VAL and TEST (no tuning on test). Writes:
    models/rf_baseline.joblib        featurizer + both forests + settings (used by inference later)
    reports/rf_baseline.json         every metric, confusion matrices, feature importances
    reports/tables/rf_baseline.md    the results tables for the report (generated, not hand-typed)
    reports/results_log.csv          one appended row per (task, eval set, split)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import Featurizer  # noqa: E402
from metrics import evaluate, log_results, new_run_id  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((Path(__file__).resolve().parent / "config.json").read_text())
RF = CFG["rf"]
ESP32 = ("wicount", "wifall", "wallhack")


def load(name: str) -> dict | None:
    p = ROOT / CFG["processed_dir"] / "windows" / f"{name}.npz"
    if not p.exists():
        return None
    d = np.load(p, allow_pickle=False)
    return {k: d[k] for k in ("X", "presence", "count", "split", "rec")}


def make_forest() -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=RF["n_estimators"], min_samples_leaf=RF["min_samples_leaf"],
                                  max_features=RF["max_features"], class_weight=RF["class_weight"],
                                  random_state=RF["seed"], n_jobs=-1)


def main() -> None:
    data = {n: d for n in ESP32 if (d := load(n)) is not None}
    if not data:
        sys.exit("no processed data: run python training/build_dataset.py first")
    run_id = new_run_id("rf")
    t_start = time.time()

    # PCA basis from TRAIN windows only
    fz = Featurizer(RF).fit(np.concatenate([d["X"][d["split"] == "train"] for d in data.values()]))
    for d in data.values():
        d["F"] = fz.transform(d["X"])
    names = fz.feature_names()
    print(f"features: {len(names)} per window, PCA explained variance {np.round(fz.explained_, 3).tolist()}")

    def subset(names_: list[str], label: str, split: str):
        Xs, ys = [], []
        for n in names_:
            d = data[n]
            m = (d["split"] == split) & (d[label] >= 0)
            Xs.append(d["F"][m])
            ys.append(d[label][m])
        return np.concatenate(Xs), np.concatenate(ys)

    results, log_rows, models = {}, [], {}
    for task, ds_list, n_cls in (("presence", RF["presence_datasets"], 2), ("count", RF["count_datasets"], 4)):
        ds_list = [n for n in ds_list if n in data]
        Xtr, ytr = subset(ds_list, task, "train")
        clf = make_forest().fit(Xtr, ytr)
        models[task] = clf
        print(f"[{task}] trained on {len(ytr)} windows from {ds_list}, classes {np.bincount(ytr).tolist()}")

        # evaluation sets: each training dataset, all of them together, and unseen-dataset checks
        eval_sets = {n: [(n, None)] for n in ds_list}
        if len(ds_list) > 1:
            eval_sets["all"] = [(n, None) for n in ds_list]
        if task == "presence":
            if "wallhack" in ds_list:
                eval_sets["wallhack LOS"] = [("wallhack", "/LOS/")]
                eval_sets["wallhack NLOS (through wall)"] = [("wallhack", "/NLOS/")]
            if "wifall" in data and "wifall" not in ds_list:
                eval_sets["wifall (dataset not trained on)"] = [("wifall", None)]
        results[task] = {"trained_on": ds_list, "train_class_counts": np.bincount(ytr).tolist(), "eval": {}}
        for es, parts in eval_sets.items():
            for split in ("val", "test"):
                Xs, ys = [], []
                for n, rec_filter in parts:
                    d = data[n]
                    m = (d["split"] == split) & (d[task] >= 0)
                    if rec_filter:
                        m &= np.char.find(d["rec"].astype(str), rec_filter) >= 0
                    Xs.append(d["F"][m])
                    ys.append(d[task][m])
                X_, y_ = np.concatenate(Xs), np.concatenate(ys)
                if not len(y_):
                    continue
                met = evaluate(y_, clf.predict(X_), task, n_cls)
                results[task]["eval"][f"{es} | {split}"] = met
                log_rows.append({"task": task, "eval_set": es, "split": split, "metrics": met})
        imp = sorted(zip(names, clf.feature_importances_), key=lambda kv: -kv[1])[:12]
        results[task]["top_features"] = [[k, round(float(v), 4)] for k, v in imp]

    # latency per window: features + both forests, one window at a time (as the live service runs).
    # Single-threaded prediction: for one window, spreading 300 trees over threads costs more than it saves.
    for clf in models.values():
        clf.n_jobs = 1
    some = next(iter(data.values()))["X"][: RF["latency_repeats"]]
    times = []
    for w in some:
        t0 = time.perf_counter()
        f = fz.transform(w)
        models["presence"].predict_proba(f)
        models["count"].predict_proba(f)
        times.append((time.perf_counter() - t0) * 1000)
    latency = float(np.median(times))
    print(f"latency per window (features + both forests, 1 window): median {latency:.1f} ms")
    for r in log_rows:
        r["latency_ms"] = latency

    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump({"featurizer": fz, "presence": models["presence"], "count": models["count"],
                 "feature_names": names, "config": RF, "run_id": run_id,
                 "preprocess": CFG["preprocess"]}, ROOT / "models" / "rf_baseline.joblib")
    out = {"run_id": run_id, "config": RF, "pca_explained": fz.explained_, "latency_ms_median": latency,
           "train_seconds": round(time.time() - t_start, 1), **results}
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "rf_baseline.json").write_text(json.dumps(out, indent=1))
    log_results(run_id, "rf", log_rows)
    write_tables(out)
    print("wrote models/rf_baseline.joblib, reports/rf_baseline.json, reports/tables/rf_baseline.md, "
          "reports/results_log.csv")


def pct(v) -> str:
    return "–" if v is None else f"{100 * v:.1f}%"


def write_tables(out: dict) -> None:
    L = [f"# Random Forest baseline (PCA + STFT features)",
         "",
         f"Generated by `training/train_rf.py`, run `{out['run_id']}`. Do not edit by hand.",
         f"Windows: 2 s, 50% overlap (neighbouring windows share data, so n counts overlapping windows).",
         f"Latency per window (features + both forests, CPU, one window at a time): "
         f"{out['latency_ms_median']:.1f} ms median.",
         "",
         "## Presence",
         "",
         f"Trained on: {', '.join(out['presence']['trained_on'])} (train split). "
         "False-alarm rate = empty-room windows called 'present'. Miss rate = occupied windows called 'empty'.",
         "",
         "| Eval set | Split | n | Accuracy | Macro-F1 | False-alarm rate | Miss rate |",
         "|---|---|---|---|---|---|---|"]
    for key, m in out["presence"]["eval"].items():
        es, split = key.split(" | ")
        L.append(f"| {es} | {split} | {m['n']} | {pct(m['accuracy'])} | {pct(m['macro_f1'])} | "
                 f"{pct(m.get('false_alarm_rate'))} | {pct(m.get('miss_rate'))} |")
    L += ["",
          "## People count (0–3)",
          "",
          f"Trained on: {', '.join(out['count']['trained_on'])} (train split).",
          "",
          "| Eval set | Split | n | Accuracy | Macro-F1 | Windows per class (0/1/2/3) | Recall per class (0/1/2/3) |",
          "|---|---|---|---|---|---|---|"]
    for key, m in out["count"]["eval"].items():
        es, split = key.split(" | ")
        cm = np.array(m["confusion"])
        sup = cm.sum(axis=1)
        rec = [pct(cm[i, i] / sup[i]) if sup[i] else "–" for i in range(len(sup))]
        L.append(f"| {es} | {split} | {m['n']} | {pct(m['accuracy'])} | {pct(m['macro_f1'])} | "
                 f"{' / '.join(str(int(s)) for s in sup)} | {' / '.join(rec)} |")
    test = {k: v for k, v in out["count"]["eval"].items() if k.endswith("| test")}
    for key, m in test.items():
        L += ["", f"Count confusion matrix, {key} (rows = true count, columns = predicted):", "",
              "| true \\ pred | 0 | 1 | 2 | 3 |", "|---|---|---|---|---|"]
        L += [f"| {i} | " + " | ".join(str(v) for v in row) + " |" for i, row in enumerate(m["confusion"])]
    L += ["", "## Caveats (state these with the numbers)", "",
          "- Empty-room windows (WiCount 0, Wallhack `b1`) and WiCount 3 people each come from a single recording, "
          "split by time with a 4 s gap. Their val/test windows are from the same recording as their training "
          "windows, so false-alarm rate and the recall for count 0 and 3 are likely optimistic.",
          "- WiCount count 1 and 2 have one val and one test recording each, so their numbers reflect one "
          "recording, not many sessions.",
          "- WiFall was not used to train presence; its rows test unseen people in a different room "
          "(all windows contain a person, so only the miss rate applies)."]
    L += ["", "## Most important features", ""]
    for task in ("presence", "count"):
        L.append(f"- {task}: " + ", ".join(f"{k} ({v:.3f})" for k, v in out[task]["top_features"][:6]))
    path = ROOT / "reports" / "tables" / "rf_baseline.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
