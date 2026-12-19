# Getting the datasets

Put everything under `data/raw/`. Never commit it to git.

| Dataset | Where | Put it in |
|---|---|---|
| WiCount | `git clone https://github.com/RS2002/CSI-BERT2` → unzip `WiCount/WiCount.zip` | `data/raw/wicount/data/{0,1,2,3}/*.csv` |
| WiFall | `git clone https://github.com/RS2002/KNN-MMD` → unzip `WiFall/WiFall.zip` | `data/raw/wifall/WiFall/ID*/<action>/*.csv` |
| Wallhack1.8k | Zenodo record 8188999 → `wallhack1.8k.zip` (135 MB) | `data/raw/wallhack1.8k/{LOS,NLOS}/{BQ,PIFA}/*.csv` |
| CSI-Bench (subset only) | Kaggle `guozhenjennzhu/csi-bench`. Do NOT download the full 78 GB. Run `python data_tools/download_csibench_msr.py --per-class 150 --out data/raw/csi_bench_msr`, then `python data_tools/prepare_csibench_msr.py --src data/raw/csi_bench_msr --out data/processed/csibench_msr.npz` | `data/raw/csi_bench_msr/` |

Not used: TU Wien DP_LOS / DP_NLOS / DA_LOS (Zenodo 8021099). They contain spectrogram images only.
Wallhack1.8k is from the same lab and has the raw CSI.
