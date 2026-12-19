"""
Build step 4: train the multi-task CNN-BiLSTM (model.py), then evaluate it (evaluate_cnn.py).

Run from the repo root (after build_dataset.py):
    python training/train_cnn.py                 # full training, then evaluation
    python training/train_cnn.py --epochs 1      # quick smoke test

Adam 1e-3, weight decay 1e-4, batch 64, early stopping on validation loss (patience 10), fixed seeds.
Each batch comes from one input domain (adapter). Datasets within a domain are sampled equally often
(cnn.balance_datasets), and each head's loss uses inverse-frequency class weights (cnn.class_weights).

Writes models/cnn_bilstm.pt, reports/cnn_bilstm_history.csv and reports/figures/cnn_bilstm_training.png.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cnn_data import heads_in_use, load_all  # noqa: E402
from datasets import CSIBENCH_SOURCES, MOTIONS  # noqa: E402
from metrics import new_run_id  # noqa: E402
from model import HEADS, CNNBiLSTM, masked_loss, save  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((Path(__file__).resolve().parent / "config.json").read_text())
C = CFG["cnn"]


def seed_everything(s: int) -> None:
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def epoch_batches(data: dict, split: str, rng: np.random.Generator, train: bool) -> list[tuple[str, list]]:
    """List of (domain, [(dataset, index_array)]) batches. Training: balanced resampling per domain."""
    bs = C["batch_size"]
    by_domain: dict[str, list[str]] = {}
    for name, d in data.items():
        by_domain.setdefault(d["domain"], []).append(name)
    batches = []
    for dom, names in by_domain.items():
        idx = [(n, np.where(data[n]["split"] == split)[0]) for n in names]
        idx = [(n, i) for n, i in idx if len(i)]
        if not idx:
            continue
        total = sum(len(i) for _, i in idx)
        if train and C["balance_datasets"] and len(idx) > 1:
            per = total // len(idx)                          # same number of windows from every dataset
            picks = [(n, rng.choice(i, per, replace=len(i) < per)) for n, i in idx]
        else:
            picks = [(n, rng.permutation(i) if train else i) for n, i in idx]
        flat = [(n, j) for n, arr in picks for j in arr]
        if train:
            order = rng.permutation(len(flat))
            flat = [flat[k] for k in order]
        for s in range(0, len(flat), bs):
            chunk = flat[s:s + bs]
            if train and len(chunk) < 2:
                continue                                       # BatchNorm needs > 1 sample
            groups: dict[str, list] = {}
            for n, j in chunk:
                groups.setdefault(n, []).append(j)
            batches.append((dom, [(n, np.array(js)) for n, js in groups.items()]))
    if train:
        rng.shuffle(batches)
    return batches


def augment(X: np.ndarray, a: dict, rng: np.random.Generator) -> np.ndarray:
    """Training-only augmentation of normalised windows (n, time, subcarriers). Meant to make the model
    less tied to one room / receiver: per-subcarrier gain, noise, time shift, dropped subcarriers, time mask."""
    X = X.copy()
    n, t, f = X.shape
    if a.get("gain_std"):
        X *= rng.normal(1.0, a["gain_std"], (n, 1, f)).astype(np.float32)
    if a.get("noise_std"):
        X += rng.normal(0.0, a["noise_std"], X.shape).astype(np.float32)
    if a.get("max_shift"):
        for k, s in enumerate(rng.integers(-a["max_shift"], a["max_shift"] + 1, n)):
            X[k] = np.roll(X[k], int(s), axis=0)
    if a.get("subcarrier_dropout"):
        X *= (rng.random((n, 1, f)) >= a["subcarrier_dropout"]).astype(np.float32)
    if a.get("time_mask"):
        for k in range(n):
            w = int(rng.integers(0, a["time_mask"] + 1))
            s = int(rng.integers(0, t - w + 1))
            X[k, s:s + w] = 0.0
    return X


AUG_RNG = np.random.default_rng(C["seed"] + 1)


def to_tensors(data: dict, parts: list, heads: list[str], train: bool = False):
    X = np.concatenate([data[n]["X"][i] for n, i in parts])
    if train and C.get("augment", {}).get("enabled"):
        X = augment(X, C["augment"], AUG_RNG)
    X = torch.from_numpy(X)
    y = {h: torch.from_numpy(np.concatenate([data[n]["train_labels"][h][i] for n, i in parts])) for h in heads}
    return X, y


def class_weights(data: dict, heads: list[str]) -> dict:
    """Inverse-frequency weights per head, counting each dataset as it is sampled (balanced)."""
    out = {}
    if not C["class_weights"]:
        return out
    # how often each training window is drawn per epoch (matches epoch_batches)
    n_train = {n: int((d["split"] == "train").sum()) for n, d in data.items()}
    dom_sets: dict[str, list[str]] = {}
    for n, d in data.items():
        if n_train[n]:
            dom_sets.setdefault(d["domain"], []).append(n)
    draw = {}
    for names in dom_sets.values():
        per = sum(n_train[n] for n in names) // len(names)
        for n in names:
            draw[n] = per / n_train[n] if C["balance_datasets"] and len(names) > 1 else 1.0
    for h in heads:
        counts = np.zeros(HEADS[h])
        for n, d in data.items():
            y = d["train_labels"][h][d["split"] == "train"]
            y = y[y >= 0]
            if len(y):
                counts += np.bincount(y, minlength=HEADS[h]) * draw[n]
        w = np.where(counts > 0, counts.sum() / np.maximum(counts, 1e-9), 0.0)
        w = w / w[counts > 0].mean()
        out[h] = torch.tensor(w, dtype=torch.float32)
    return out


def run_epoch(model, data, heads, batches, cw, opt=None) -> tuple[float, dict]:
    train = opt is not None
    model.train(train)
    tot, n, parts_sum = 0.0, 0, {}
    with torch.set_grad_enabled(train):
        for dom, parts in batches:
            X, y = to_tensors(data, parts, heads, train)
            out = model(X, dom)
            loss, parts_ = masked_loss(out, y, C["head_weights"], cw)
            if not torch.is_tensor(loss):
                continue
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
            tot += float(loss.detach()) * len(X)
            n += len(X)
            for k, v in parts_.items():
                parts_sum[k] = parts_sum.get(k, 0.0) + v * len(X)
    return tot / max(n, 1), {k: v / max(n, 1) for k, v in parts_sum.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=C["max_epochs"])
    ap.add_argument("--processed-dir", default=str(ROOT / CFG["processed_dir"]))
    ap.add_argument("--out", default=str(ROOT / "models" / "cnn_bilstm.pt"))
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=JSON",
                    help="override a cnn config value for this run, e.g. --set augment.enabled=false")
    ap.add_argument("--exp-dir", help="experiment run: model, history and results go here; nothing is "
                                      "written to reports/ or the results log")
    args = ap.parse_args()
    for s in args.set:
        key, val = s.split("=", 1)
        *path, last = key.split(".")
        node = C
        for p in path:
            node = node.setdefault(p, {})
        node[last] = json.loads(val)
    exp = Path(args.exp_dir) if args.exp_dir else None
    if exp:
        exp.mkdir(parents=True, exist_ok=True)
        args.out = str(exp / "model.pt")
        AUG_RNG.bit_generator.state = np.random.default_rng(C["seed"] + 1).bit_generator.state

    seed_everything(C["seed"])
    rng = np.random.default_rng(C["seed"])
    data = load_all(Path(args.processed_dir) / "windows", C)
    if not data:
        sys.exit("no processed data: run python training/build_dataset.py first")
    heads = heads_in_use(data)
    domains = {d["domain"]: d["X"].shape[2] for d in data.values()}
    model = CNNBiLSTM(domains, heads, C)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"datasets {list(data)} | domains {domains} | heads {heads} | {n_params / 1e6:.2f} M parameters")
    cw = class_weights(data, heads)
    print("class weights:", {h: [round(float(x), 2) for x in w] for h, w in cw.items()})

    opt = torch.optim.Adam(model.parameters(), lr=C["lr"], weight_decay=C["weight_decay"])
    val_batches = epoch_batches(data, "val", rng, train=False)
    run_id = new_run_id("cnn_bilstm")
    hist_path = (exp / "history.csv") if exp else ROOT / "reports" / "cnn_bilstm_history.csv"
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    history, best, best_state, wait = [], float("inf"), None, 0
    t_start = time.time()
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_parts = run_epoch(model, data, heads, epoch_batches(data, "train", rng, True), cw, opt)
        va_loss, va_parts = run_epoch(model, data, heads, val_batches, cw)
        history.append({"epoch": ep, "seconds": round(time.time() - t0, 1),
                        "train_loss": round(tr_loss, 5), "val_loss": round(va_loss, 5),
                        **{f"val_{k}": round(v, 5) for k, v in va_parts.items()}})
        mark = ""
        if va_loss < best - 1e-4:
            best, wait, mark = va_loss, 0, " *"
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_epoch = ep
        else:
            wait += 1
        print(f"epoch {ep:3d}  train {tr_loss:.4f}  val {va_loss:.4f}  "
              f"({', '.join(f'{k} {v:.3f}' for k, v in va_parts.items())})  {time.time() - t0:.0f}s{mark}")
        if wait >= C["patience"]:
            print(f"early stop: no val improvement for {C['patience']} epochs")
            break
    model.load_state_dict(best_state)
    train_minutes = (time.time() - t_start) / 60

    with open(hist_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for h in history for k in h}, key=lambda k: (k != "epoch", k)))
        w.writeheader()
        w.writerows(history)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save(out, model, {
        "cnn_config": C, "preprocess": CFG["preprocess"], "run_id": run_id, "best_epoch": best_epoch,
        "best_val_loss": best, "dataset_domains": {n: d["domain"] for n, d in data.items()},
        "motions": MOTIONS, "csibench_sources": CSIBENCH_SOURCES, "n_params": n_params,
        "train_minutes": round(train_minutes, 1),       # wall clock: includes any time the PC slept
        "epochs_run": len(history),
        "median_epoch_s": float(np.median([h["seconds"] for h in history])),
    })
    print(f"saved {out} (best epoch {best_epoch}, val loss {best:.4f}, {train_minutes:.1f} min)")
    if exp:
        import evaluate_cnn
        res = evaluate_cnn.run(out, Path(args.processed_dir), report=False)
        (exp / "eval.json").write_text(json.dumps(res, indent=1))
        print(f"experiment results: {exp / 'eval.json'}")
        return
    plot_history(history)
    if not args.no_eval:
        import evaluate_cnn
        evaluate_cnn.run(out, Path(args.processed_dir))


def plot_history(history: list[dict]) -> None:
    """Training curve for the report (graphs belong in reports/, never in the simulation view)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(figsize=(6, 3.5), constrained_layout=True)
    ax.plot(ep, [h["train_loss"] for h in history], label="train", color="#2f6fb5")
    ax.plot(ep, [h["val_loss"] for h in history], label="validation", color="#d1495b")
    ax.set_xlabel("epoch")
    ax.set_ylabel("masked multi-task loss")
    ax.set_title("CNN-BiLSTM training")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    p = ROOT / "reports" / "figures" / "cnn_bilstm_training.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=130)


if __name__ == "__main__":
    main()
