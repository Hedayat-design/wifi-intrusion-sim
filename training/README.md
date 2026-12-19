# Training

## Setup (once, PowerShell, from the repo root)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r training\requirements.txt
```

## Step 1: build the windowed datasets

Needs the raw datasets in `data/raw/` (see `data_tools/GET_DATASETS.md`).

```powershell
.\.venv\Scripts\python.exe training\build_dataset.py
.\.venv\Scripts\python.exe training\check_processed.py
```

`build_dataset.py` writes `data/processed/windows/<dataset>.npz` and `data/processed/manifest.json`.
On a normal PC it takes about 3 minutes. `check_processed.py` checks shapes and label ranges, and checks
that no recording leaks across splits.

### What is in each `.npz`

| Key | Shape | Meaning |
|---|---|---|
| `X` | (n, 200, F) float16 | CSI amplitude, Hampel-filtered, resampled to 100 Hz, 2 s windows, 50% overlap. **Not normalised**: call `preprocess.normalise_windows()` before a neural network |
| `presence`, `count`, `motion` | (n,) int8 | labels; **-1 = not labelled in this dataset** (masked in the loss) |
| `source` | (n,) int8 | CSI-Bench motion source: 0 Fan, 1 Human, 2 IRobot, 3 Pet |
| `activity` | (n,) int8 | Wallhack class: 0 empty, 1 walking, 2 walking + waving |
| `split` | (n,) str | train / val / test |
| `rec`, `t0` | (n,) | recording id, window start in seconds |
| `meta` | JSON string | label maps, kept subcarriers, preprocessing settings |

Motion classes: `walking, standing, sitting, fall, jump` (indices 0–4).

### Which labels each dataset gives

| Dataset | presence | count | motion | Why |
|---|---|---|---|---|
| WiCount | yes | 0–3 | – | folder = number of people |
| WiFall | 1 | – | yes | a person performs every clip; the number of people in the room is not stated |
| Wallhack1.8k | yes | 0 for `b1` only | – | `b1` is the empty room; the readme doesn't say how many people walk in `w`/`ww` |
| CSI-Bench | – | – | – | only the motion source (`source`) is labelled |

### Splits (70/15/15, never by random window)

| Dataset | Split unit | Result (seed 42) |
|---|---|---|
| WiCount 1 and 2 people | recording, separately per count | 1p: 5/1/1 recordings, 2p: 4/1/1 |
| WiCount 0 and 3 people | **time split inside the single recording**, 4 s gap between parts | each: about 40 s / 5 s / 7 s |
| WiFall | person. ID2 has 640 of the 928 clips, so it is always in train (`wifall_force_train`) | train ID0,1,2,3,6,9 · val ID5,8 · test ID4,7 |
| Wallhack `w`/`ww` | recording index (= room in NLOS); BQ and PIFA of the same index stay together | train 1,3,5 · val 2 · test 4 |
| Wallhack `b1` | time split inside each 10-minute recording, 4 s gap | about 423 s / 87 s / 89 s |
| CSI-Bench | the official split written by `prepare_csibench_msr.py` | – |

All settings are in `training/config.json`. The manifest lists every recording with its split (or time
ranges). Step 2 uses it to fill `data/replay/` from TEST data only.

## Step 2: fill the replay folders (TEST data only)

```powershell
.\.venv\Scripts\python.exe training\build_replay.py
```

Reads `data/processed/manifest.json` and writes `data/replay/<scene>/*.csv` plus
`data/replay/manifest.json`. Files are raw amplitude (52 columns) resampled to exactly 100 Hz, so the
engine plays them in real time. No filtering: inference preprocesses the stream itself.

| Scene | Source (test split) | Seconds | Ground-truth basis |
|---|---|---|---|
| `0p` | WiCount 0 (test time range), Wallhack `b1` ×4 (test time range) | 364 | empty room, certain |
| `1p_walking` | WiCount 1 (1 recording), WiFall walk (ID4, ID7) | 84 | WiCount: what the person did is not stated |
| `2p_walking` | WiCount 2 (1 recording) | 60 | 2 people; activity not stated |
| `3p_walking` | WiCount 3 (test time range), Wallhack `w4` ×4 | 519 | WiCount: 3 people, activity not stated. Wallhack: 3 walkers is a team assumption (not stated in the dataset or paper; `cnn.assume_labels.wallhack.count`) |
| `1p_sitting`, `1p_standing`, `1p_fall` | WiFall sit / stand / fall (ID4, ID7), ~3 s clips joined end to end | 24 / 24 / 96 | one person doing the action |
| `0p_fan`, `0p_cat`, `1p_walking_cat` | none: no ESP32 recording exists | – | engine falls back to `0p` / `1p_walking` |

Not used: Wallhack `ww` (walking + arm-waving, no matching scene) and WiFall jump (not a simulator motion).

## Step 3: Random Forest baseline (presence + count)

```powershell
.\.venv\Scripts\python.exe training\train_rf.py
```

About a minute on CPU. Features (`features.py`): per window, remove each subcarrier's mean, project onto
5 principal components fitted on TRAIN windows, STFT power in 1–2 / 2–4 / 4–8 / 8–16 / 16–50 Hz bands
per component, plus simple variation statistics of the raw window (37 features).

- Presence forest: trained on WiCount + Wallhack (both have empty-room windows). WiFall only has
  windows with a person in them, so it is held out as an unseen-people / unseen-room check.
- Count forest: trained on WiCount only (the only dataset with 1–3 people).
- Settings in `config.json` → `rf`. No tuning on the test split.

Outputs: `models/rf_baseline.joblib` (featurizer + both forests; load it with `training/` on
`sys.path`, because the featurizer class lives in `features.py`), `reports/rf_baseline.json`,
`reports/tables/rf_baseline.md` (the report table, with its caveats), and rows appended to
`reports/results_log.csv`.

## Step 4: CNN-BiLSTM multi-task model

PyTorch (CPU build) is needed once:

```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Keep the project in a short folder (e.g. `C:\Users\<you>\wifi-intrusion-sim`): from a very deep folder,
Windows can't load PyTorch's DLLs ("The filename or extension is too long").

```powershell
.\.venv\Scripts\python.exe training\train_cnn.py              # train, then evaluate
.\.venv\Scripts\python.exe training\train_cnn.py --epochs 1   # quick smoke test
.\.venv\Scripts\python.exe training\evaluate_cnn.py           # re-evaluate the saved model
.\.venv\Scripts\python.exe training\make_tables.py            # RF vs CNN-BiLSTM comparison table
```

- Model (`model.py`): adapter N→64 → 3 Conv1D blocks (64/128/128) → 2-layer BiLSTM (128 per direction)
  → mean pool → heads presence (2), count (4), motion (5), plus source (4) when CSI-Bench is present.
  0.83 M parameters.
- Adapter per input format (`cnn.adapter_by = "feature_space"`): one for all 52-subcarrier ESP32 data,
  one for CSI-Bench (232). A live ESP32 then needs no dataset id. `"dataset"` gives one per dataset.
- Masked loss: each head learns only from windows labelled for it. `cnn.mask_labels` holds out WiFall
  presence (a one-class shortcut); it is evaluated as a "(held out)" row.
- Assumed labels (`cnn.assume_labels`, team decision, Dec 2026): WiFall = 1 person per clip, Wallhack
  walking / walking + waving = 3 people. Neither dataset states these; change the numbers there if the
  team learns otherwise (then rerun `build_replay.py` and `train_cnn.py`). Tables mark them "(assumed label)".
- `cnn.augment` (gain, noise, shift, subcarrier dropout, time mask) exists but is off: it made validation worse.
- Datasets are sampled equally often per epoch; class weights are inverse frequency.
- Input: windows normalised per window (`preprocess.normalise_windows`), as CLAUDE.md section 5 says.
- Experiments: `train_cnn.py --exp-dir <folder> --set key=json` trains a variant and writes its model and
  results only to that folder (nothing in `reports/` or the log). Compare variants on the validation split.
- Versions: v1 (count from WiCount only) is kept as `models/cnn_bilstm_v1_wicount_only.pt`; v2 (assumed
  labels) is `models/cnn_bilstm.pt`. `make_tables.py` shows both.

Outputs: `models/cnn_bilstm.pt`, `reports/cnn_bilstm_history.csv`, `reports/figures/cnn_bilstm_training.png`,
`reports/cnn_bilstm.json`, `reports/tables/cnn_bilstm.md`, rows in `reports/results_log.csv`, and
`reports/tables/model_comparison.md` (from `make_tables.py`).

## Files

| File | What it does |
|---|---|
| `model.py` | CNN-BiLSTM, masked multi-task loss, save / load (inference uses `load`) |
| `cnn_data.py` | loads windows for the network, applies the label masks |
| `train_cnn.py` | step 4: training with early stopping |
| `evaluate_cnn.py` | step 4: evaluation, tables, results log |
| `make_tables.py` | model comparison table from the results log |
| `features.py` | PCA + STFT features for the Random Forest (saved inside the model file) |
| `metrics.py` | accuracy, macro-F1, false-alarm / miss rate, the CSV results log |
| `train_rf.py` | step 3: trains and evaluates the Random Forests, writes the tables |
| `build_replay.py` | step 2: TEST recordings → `data/replay/<scene>/` |
| `preprocess.py` | timestamp unwrap, Hampel filter, resampling, windowing, normalisation (shared with inference) |
| `datasets.py` | lists recordings with labels, reads CSI amplitude, split rules |
| `build_dataset.py` | runs everything and writes `data/processed/` |
| `check_processed.py` | sanity and leakage checks |
