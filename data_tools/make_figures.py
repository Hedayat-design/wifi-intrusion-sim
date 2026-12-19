"""
Make the real-data figures for the slides (graphs go in reports/, never in the simulation view).

Needs data/raw/wicount, data/raw/wifall and data/raw/wallhack1.8k (see GET_DATASETS.md).
Run from the repo root:  python data_tools/make_figures.py
Writes: reports/figures/csi_heatmaps_real.png, class_distribution.png, wallhack_presence_real.png
"""
import csv
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

csv.field_size_limit(10**8)
RAW = "data/raw"
OUT = "reports/figures"
LLTF = list(range(6, 32)) + list(range(33, 59))   # Wallhack: 52 L-LTF subcarriers


def amp_52(path, max_rows=None):
    """WiCount / WiFall: 104 ints -> 52 complex -> amplitude, drop all-zero subcarriers."""
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            v = json.loads(r["data"])
            if len(v) != 104:
                continue
            a = np.array(v, float).reshape(52, 2)
            rows.append(np.hypot(a[:, 0], a[:, 1]))
            if max_rows and len(rows) >= max_rows:
                break
    a = np.array(rows)
    return a[:, a.mean(0) > 1e-6]


def amp_wallhack(path, start=3000, n=1200):
    rows = []
    with open(path, newline="") as f:
        for i, r in enumerate(csv.DictReader(f)):
            if i < start:
                continue
            v = np.array(json.loads(r["data"]), float).reshape(-1, 2)[LLTF]
            rows.append(np.hypot(v[:, 0], v[:, 1]))
            if len(rows) >= n:
                break
    return np.array(rows)


def heat(ax, a, rate, title):
    ax.imshow(a.T, aspect="auto", origin="lower", cmap="viridis", extent=[0, len(a) / rate, 0, a.shape[1]])
    ax.set_title(title)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("subcarrier")


def main():
    os.makedirs(OUT, exist_ok=True)

    fig, axs = plt.subplots(2, 4, figsize=(16, 6.5), constrained_layout=True)
    for ax, c in zip(axs[0], "0123"):
        f = sorted(glob.glob(f"{RAW}/wicount/data/{c}/*.csv"))[0]
        heat(ax, amp_52(f, 1000), 87, f"WiCount: {c} {'person' if c == '1' else 'people'}")
    for ax, act in zip(axs[1], ["stand", "sit", "walk", "fall"]):
        f = sorted(glob.glob(f"{RAW}/wifall/WiFall/ID0/{act}/*.csv"))[0]
        heat(ax, amp_52(f), 87, f"WiFall: {act} (person ID0)")
    fig.suptitle("Real ESP32-S3 CSI amplitude (|H| per subcarrier over time)", fontsize=14)
    fig.savefig(f"{OUT}/csi_heatmaps_real.png", dpi=130)

    counts = {c: len(glob.glob(f"{RAW}/wicount/data/{c}/*.csv")) for c in "0123"}   # 1 file = 1 minute
    acts = {}
    for f in glob.glob(f"{RAW}/wifall/WiFall/ID*/*/*.csv"):
        a = f.replace("\\", "/").split("/")[-2].lower()
        acts[a] = acts.get(a, 0) + 1
    fig, axs = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    axs[0].bar(list(counts), list(counts.values()), color="#2f6fb5")
    axs[0].set_title("WiCount: minutes of recording per people count")
    axs[0].set_xlabel("people in room")
    axs[0].set_ylabel("minutes")
    acts = dict(sorted(acts.items(), key=lambda kv: -kv[1]))
    axs[1].bar(list(acts), list(acts.values()), color="#1D9E75")
    axs[1].set_title("WiFall: number of ~3 s clips per action (10 people)")
    axs[1].set_ylabel("clips")
    for ax, vals in ((axs[0], counts.values()), (axs[1], acts.values())):
        for i, v in enumerate(vals):
            ax.text(i, v, str(v), ha="center", va="bottom")
    fig.savefig(f"{OUT}/class_distribution.png", dpi=130)

    fig, axs = plt.subplots(2, 3, figsize=(15, 6.5), constrained_layout=True)
    for row, sc in enumerate(["LOS", "NLOS"]):
        for col, (fn, name) in enumerate([("b1", "no one present"), ("w1", "walking"), ("ww1", "walking + arm-waving")]):
            where = "line of sight" if sc == "LOS" else "through wall"
            heat(axs[row, col], amp_wallhack(f"{RAW}/wallhack1.8k/{sc}/BQ/{fn}.csv"), 98, f"Wallhack1.8k {where}: {name}")
    fig.suptitle("Real ESP32-S3 CSI amplitude: empty room vs a person, in view and through a wall", fontsize=14)
    fig.savefig(f"{OUT}/wallhack_presence_real.png", dpi=130)
    print("Figures written to", OUT)


if __name__ == "__main__":
    main()
