# Multi-parameter Human Intrusion Detection
### Camera-free sensing with WiFi CSI + 24 GHz mmWave radar, fused into one decision every second

**Live demo: [wifi.smile-fintech.com](https://wifi.smile-fintech.com)** (no login; one shared simulation for all visitors)

B.Tech CSE minor project, **University of Science and Technology Meghalaya**, 2026.
Team: **Meghna Chowdhury, Suryansh Tiwari, Hedayat Ullah, Sansuma Baro**. Guide: **Mr. Abdul Kayam Ali**.

---

## Table of contents

1. [What this project is](#1-what-this-project-is)
2. [Why camera-free, and why fuse two kinds of sensor](#2-why-camera-free-and-why-fuse-two-kinds-of-sensor)
3. [Honesty rules: what is real and what is simulated](#3-honesty-rules-what-is-real-and-what-is-simulated)
4. [System architecture](#4-system-architecture)
5. [Datasets](#5-datasets)
6. [Signal processing pipeline](#6-signal-processing-pipeline)
7. [Models](#7-models)
8. [Sensor fusion and decision rules](#8-sensor-fusion-and-decision-rules)
9. [Results (measured)](#9-results-measured)
10. [The live dashboard and 3D demos](#10-the-live-dashboard-and-3d-demos)
11. [Getting started](#11-getting-started)
12. [Rebuilding the data and retraining](#12-rebuilding-the-data-and-retraining)
13. [Evaluation scripts](#13-evaluation-scripts)
14. [Deployment (public website)](#14-deployment-public-website)
15. [Repository layout](#15-repository-layout)
16. [Limitations and known issues](#16-limitations-and-known-issues)
17. [Datasets and licences](#17-datasets-and-licences)
18. [Acknowledgements](#18-acknowledgements)

---

## 1. What this project is

A **human intrusion detector that uses no camera**. It listens to how a person disturbs radio signals in a room
and answers, once per second:

| # | Output | Required? |
|---|---|---|
| 1 | **Presence**: is a human in the room? (yes / no) | Required |
| 2 | **People count**: 0, 1, 2 or 3 | Required |
| 3 | **Motion type**: walking, standing, sitting or fall | Optional ("if possible") |
| 4 | **Confidence** (0â€“1) and an **intrusion** flag | Required |

It combines three sensors:

| Sensor | What it measures | In this project |
|---|---|---|
| **ESP32 WiFi CSI** (Channel State Information) | How the WiFi signal between a router and an ESP32 changes on 52 subcarriers, about 100 times a second. Bodies absorb and reflect the signal, so people show up as patterns in the CSI. | **Real recordings** from public ESP32 datasets, replayed in real time by a virtual ESP32 node |
| **HLK-LD2410C** 24 GHz mmWave radar | Presence (moving / still) and distance of the nearest target | Software simulator that emits LD2410C-format frames |
| **HLK-LD2450** 24 GHz mmWave radar | Up to 3 targets with x / y position and speed | Software simulator that emits LD2450-format frames |

A machine-learning pipeline (Random Forest + CNN-BiLSTM) turns the WiFi CSI into a presence probability, a
people count and a motion class. A rule-based fusion stage combines this with both radars into the final
decision, which a web dashboard shows live next to the ground truth in a 3D scene.

It also has to reject the usual **false triggers**: a **fan** running in an empty room, a **cat** (the pet), and
a **person together with the cat**.

**The whole system runs as a simulation**: there is no physical hardware. Because every part talks over
MQTT in the same message format a real device would use, a real ESP32 can later publish to the same topic
("live" source) with **no code changes**.

## 2. Why camera-free, and why fuse two kinds of sensor

- **Privacy.** Cameras record faces. WiFi CSI and radar only record signal disturbances, so they can watch
  bedrooms, bathrooms, hostels or offices where cameras are unacceptable.
- **Works in the dark and through obstacles.** Radio passes through smoke, darkness and (partly) walls. One of
  our datasets (Wallhack1.8k) has recordings through a wall.
- **Cheap hardware.** An ESP32 board costs a few hundred rupees; the HLK radars are similarly cheap.
- **Each sensor has blind spots, so we fuse them.**
  - WiFi CSI sees the whole room and can estimate how many people there are, but it gives no position and
    is sensitive to the room it was trained in.
  - The LD2410C is very reliable for "someone is here" but cannot count.
  - The LD2450 tracks positions and counts targets but loses still people and can be fooled by a pet or a fan.
  - Combining them with weighted voting and a few stability rules gives fewer misses and fewer false alarms
    than any one of them alone (see [Results](#9-results-measured)).

## 3. Honesty rules: what is real and what is simulated

These rules were set by the team and are enforced in the code and on the page.

| Part | Real or simulated |
|---|---|
| WiFi CSI streamed in the demo | **Real** ESP32 recordings from public datasets, **test split only** (the models never saw them in training) |
| Radar frames | **Simulated** from the scene's ground truth. Their error rates (miss rates, cat / fan trigger rates, position noise) are **assumptions** in `simulation/config.json â†’ radar_model` |
| Fan / cat in the WiFi data | **No ESP32 recording with a fan or a cat exists.** Those scenes replay real empty-room / one-person CSI, so only the simulated radars "see" the fan or cat |
| A scene with no matching real recording | The engine streams clearly **flagged synthetic** CSI and the dashboard shows a **red warning** |
| Numbers in result tables | Only **measured** numbers, generated by scripts from logged runs, never typed by hand |
| Rescue scene (collapsed building) | **Visual setting only.** The WiFi data is from ordinary rooms, not through rubble. Green markers are the system's decision, not the ground truth. The drone is scenery and never changes a detection |

Data splits are **by recording session / person, never by random window** (overlapping windows would leak
test data into training). WiCount counts 0 and 3 each have a single recording, so they use a time split with a
gap between train and test; their numbers are marked as optimistic.

## 4. System architecture

```mermaid
flowchart LR
    subgraph Browser
        D[Dashboard<br/>3D scene Â· table Â· event log]
    end
    subgraph Simulation
        E[scenario_engine.py<br/>virtual ESP32 + radar simulators]
        C[controller.py<br/>old control panel]
    end
    B[(MQTT broker<br/>mosquitto / amqtt)]
    I[inference/service.py<br/>RF + CNN-BiLSTM + fusion]
    R[(data/replay<br/>real test-split CSI)]

    D -- HTTP /api/cmd --> S[dashboard/server.py<br/>FastAPI + SSE]
    S -- sim/control --> B
    C -- sim/control --> B
    B -- sim/control --> E
    R --> E
    E -- sensors/esp32/csi<br/>sensors/ld2410c<br/>sensors/ld2450<br/>sim/truth Â· sim/status --> B
    B -- sensors/* --> I
    I -- detect/result --> B
    B -- everything --> S
    S -- Server-Sent Events, 10/s --> D
```

Four processes, all talking over MQTT:

| Process | File | Role |
|---|---|---|
| Broker | mosquitto (Docker) or `amqtt` (pure Python, no install) | Message bus on port 1883 |
| Scenario engine | `simulation/scenario_engine.py` | Holds the scene (people, motion, cat, fan), replays real CSI at ~100 packets/s, simulates both radars at 10 Hz, publishes ground truth |
| Inference service | `inference/service.py` (+ `pipeline.py`) | Buffers sensor data, runs both models and the fusion once per second, publishes `detect/result` |
| Dashboard | `dashboard/server.py` + `dashboard/static/` | FastAPI on port 8000: live 3D view, controls, results tables |

### MQTT topics and messages

```text
sim/control        {"cmd":"preset","name":"pcat"}  (presets, add/remove person, motion, cat, fan, source, pause...)
sensors/esp32/csi  {"ts":..., "node":"esp32-virtual-01", "source":"replay|upload|synthetic", "amp":[...52 values]}
sensors/ld2410c    {"ts":..., "presence":0|1, "moving":0|1, "still":0|1, "distance_cm":int}
sensors/ld2450     {"ts":..., "targets":[{"x_mm":int, "y_mm":int, "speed_cms":int}, ...]}   (max 3)
sim/truth          {"ts":..., "people":n, "presence":bool, "motion":str|null, "cat":bool, "fan":bool,
                    "positions_m":[[x,y],...], "cat_position_m":[x,y]|null, "preset":str}
detect/result      {"timestamp":iso, "presence":bool, "person_count":int, "motion":str|null,
                    "confidence":float, "intrusion":bool,
                    "sources":{"wifi":float, "ld2410c":0|1, "ld2450_targets":int}, ...}
```

The engine accepts three CSI sources: **replay** (real recordings, default), **upload** (a CSV you upload from
the page) and **live** (the engine sends nothing; a real ESP32 publishes on `sensors/esp32/csi`).
Full command list: [simulation/README.md](simulation/README.md).

## 5. Datasets

All four datasets are public. None of them is included in this repository (see
[Datasets and licences](#17-datasets-and-licences)); [data_tools/GET_DATASETS.md](data_tools/GET_DATASETS.md)
says where to download each one.

| Dataset | Used for | Content | Format facts (verified on the real files) |
|---|---|---|---|
| **WiCount** | People count 0â€“3, presence | 18 CSV recordings of 60 s; folders `0..3` = number of people (0 â†’ 1 file, 1 â†’ 7, 2 â†’ 6, 3 â†’ 1) | ESP32-S3, ~87 Hz, 52 subcarriers |
| **WiFall** | Motion type, unseen-people check | 928 clips of ~3 s in `ID0..ID9/<action>/`: fall 464, walk 118, jump 116, sit 116, stand 114 | ~84 Hz, 52 subcarriers; person ID2 has 640 of the 928 clips |
| **Wallhack1.8k** | Presence, line-of-sight **and through-wall** | `{LOS,NLOS}/{BQ,PIFA}/`: `b1` â‰ˆ 10 min empty, `w1..w5` â‰ˆ 2 min walking, `ww1..ww5` â‰ˆ 2 min walking + waving | ~98 Hz, 128 subcarriers (we keep the 52 L-LTF ones to match the others) |
| **CSI-Bench** (motion-source subset) | Human vs pet vs fan (vs robot) | HDF5, `CSI_amps` padded to 500 Ã— 232 | Commercial WiFi, **not ESP32**; only the small MotionSourceRecognition subset is downloaded |

Team assumptions (configurable, marked "(assumed label)" in tables): WiFall = 1 person per clip (implied by
the dataset, not stated); Wallhack walking / walking + waving = 3 people (team statement; not in the dataset
record).

## 6. Signal processing pipeline

```text
raw CSI packets (52 complex subcarriers)
  â†’ amplitude only (ESP32 phase is unreliable)          â†’ drop all-zero subcarriers
  â†’ Hampel filter (removes spikes)                      â†’ resample to 100 Hz (packet rates differ: 84â€“98 Hz)
  â†’ 2-second windows (200 steps), 50% overlap           â†’ stored UN-normalised in data/processed/
  â†’ per-window z-score normalisation at use time        â†’ model
```

Windows are stored **un-normalised** on purpose: normalising before windowing removes the absolute signal
variance, which is the main presence cue for the Random Forest. Training, evaluation and the live inference
service all call the same function, `training/preprocess.py: normalise_windows()`.

## 7. Models

| # | Model | Role in the live system | Status |
|---|---|---|---|
| 1 | **Random Forest** on PCA + STFT band-energy features | **WiFi presence probability** (more robust through walls) | Done |
| 2 | **CNN-BiLSTM multi-task** (main model) | **People count** and **motion** | Done (v2 in use) |
| â€“ | SVM / kNN, 1D-CNN, small Transformer, Stage-B fusion LSTM | Optional comparison rows | Not done |

**CNN-BiLSTM architecture** (`training/model.py`, 0.81 M parameters, ~5 ms per window on CPU):

```text
input (200 Ã— N subcarriers)
 â†’ linear adapter N â†’ 64   (one adapter per input format: 52-subcarrier ESP32, or 232-feature CSI-Bench)
 â†’ 3 Ã— Conv1D blocks (64 / 128 / 128 channels)
 â†’ 2 Ã— BiLSTM layers (128 units per direction)
 â†’ mean pool over time
 â†’ heads: presence (2) Â· count (4) Â· motion (5)
```

Training: masked multi-task loss (each sample only trains the heads its dataset has labels for), Adam lr 1e-3,
weight decay 1e-4, batch 64, early stopping (patience 10), fixed seeds, 70 / 15 / 15 split by session.
Every run is logged to `reports/results_log.csv`; the results tables are generated from that log.

Included trained models (`models/`):

| File | What |
|---|---|
| `rf_baseline.joblib` | Random Forest (presence + count). Needs **scikit-learn 1.10.0** exactly (pickle) |
| `cnn_bilstm.pt` | CNN-BiLSTM **v2**, used live: count trained on WiCount + assumed WiFall = 1 and Wallhack walking = 3 |
| `cnn_bilstm_v1_wicount_only.pt` | CNN-BiLSTM v1 (count trained on WiCount only), kept for comparison |

## 8. Sensor fusion and decision rules

All weights and thresholds live in `simulation/config.json â†’ fusion` / `inference`, not in code.

- **Confidence** = 0.4 Ã— WiFi presence probability + 0.3 Ã— LD2410C presence + 0.3 Ã— (LD2450 has â‰¥ 1 target)
- **Presence** when confidence â‰¥ 0.6. **Intrusion** when that holds for **2 consecutive windows**.
- **Count** = the CNN's WiFi count, replaced by the LD2450 target count only if that count has been
  **stable for 3 windows** and differs by **at most 1** (stops a flickering cat track from adding a person).
  The override may **not** lower the count to 0 while confidence is above the threshold (team decision:
  otherwise the LD2450 losing a still person cancelled a real alarm).
- **Consistency**: count 0 â‡’ presence false; motion is only shown when presence is true; the system reports
  only walking / standing / sitting / fall.
- **Missing input**: if WiFi is missing (synthetic CSI, live mode without an ESP32), the remaining weights are
  rescaled to sum to 1 and the result's `note` says why. An input silent for 3 s is ignored.

## 9. Results (measured)

All numbers below are copied from the generated tables in [`reports/tables/`](reports/tables/). They are
measured on the **test split** (model level) or on **simulated scenes replaying test-split CSI** (system
level). Read the caveats in each table file before quoting them.

### 9.1 Model comparison (test split)

Cells: accuracy / macro-F1. FAR = false-alarm rate.

| Task / eval set | n | Random Forest | CNN-BiLSTM v1 | CNN-BiLSTM v2 (live) |
|---|---|---|---|---|
| Presence: WiCount | 126 | 100.0% / 100.0% | 100.0% / 100.0% | 100.0% / 100.0% |
| Presence: Wallhack1.8k | 1369 | 99.7% / 99.6% Â· FAR 0.6% Â· miss 0.2% | 92.1% / 90.5% Â· miss 10.4% | 99.8% / 99.7% Â· miss 0.1% |
| Presence: Wallhack **through wall** | 687 | 99.4% / 99.2% Â· miss 0.4% | 85.3% / 83.2% Â· miss 19.3% | 99.6% / 99.4% Â· miss 0.2% |
| Presence: WiFall (unseen people and room) | 86 | 90.7% / 95.1% | 95.3% / 97.6% | 95.3% / 97.6% |
| **Count 0â€“3: WiCount** | 126 | 63.5% / 73.9% | 82.5% / 77.3% | **93.7% / 86.6%** |
| Count: WiFall (assumed 1 person) | 86 | â€“ | â€“ | 65.1% / 78.9% |
| Motion (5 classes): WiFall | 86 | â€“ | 38.4% / 26.5% | 31.4% / 30.3% |
| Latency per window (CPU) | | 71.7 ms | 5.3 ms | 5.6 ms |

A shuffled-label control gives chance-level results for both model types, so the pipeline does not leak.
Full tables: [model_comparison.md](reports/tables/model_comparison.md),
[rf_baseline.md](reports/tables/rf_baseline.md), [cnn_bilstm.md](reports/tables/cnn_bilstm.md).

### 9.2 Whole-system evaluation (sensor ablation)

5 episodes Ã— 30 s per scene, one decision per second, 10 scenes (empty, 1â€“3 people, still person, fan, cat,
person + cat, standing, fall). Same random seeds for every configuration.

| Inputs | Presence acc | Count acc | Detection rate | False-alarm rate | Median time to alarm |
|---|---|---|---|---|---|
| WiFi only | 96.5% | 83.8% | 90.5% | 0.0% | 3 s |
| Radar only (LD2410C + LD2450) | 88.7% | 87.4% | 73.7% | 0.0% | 2 s |
| WiFi + LD2410C | 99.9% | 85.9% | 99.6% | 0.0% | 3 s |
| WiFi + LD2450 | 88.7% | 85.6% | 73.7% | 0.0% | 2 s |
| **All three (fused)** | **98.1%** | **92.2%** | **94.8%** | **0.0%** | **2 s** |

Fan, cat and empty scenes: 0.0% false alarms in every configuration (but see the fan / cat caveat in
[section 3](#3-honesty-rules-what-is-real-and-what-is-simulated)).

**Radar noise sweep** (radar error rates Ã— factor; Ã—1 = assumed config values):

| Radar error Ã— | Ã—0 | Ã—0.5 | Ã—1 | Ã—2 | Ã—3 |
|---|---|---|---|---|---|
| Fused detection | 100.0% | 99.8% | 94.8% | 87.8% | 84.8% |
| Radar-only detection | 100.0% | 97.9% | 73.7% | 56.6% | 55.0% |
| Fused false alarms | 0.0% | 0.0% | 0.0% | 0.0% | 1.2% |

Fusion keeps detection high even when the radars get much worse. **Latency**: one full decision (buffering,
resampling, Hampel, both models, fusion) takes about **68 ms** on a laptop CPU; a decision is made every 1000 ms.
Full table: [system_eval.md](reports/tables/system_eval.md).

### 9.3 Figures from the real data

| | |
|---|---|
| ![CSI heatmaps from the real datasets](reports/figures/csi_heatmaps_real.png) | ![Wallhack presence signal](reports/figures/wallhack_presence_real.png) |
| ![Class distribution](reports/figures/class_distribution.png) | ![CNN-BiLSTM training curve](reports/figures/cnn_bilstm_training.png) |

Graphs belong in the report and slides only; the live simulation view deliberately has **no charts**.

## 10. The live dashboard and 3D demos

The dashboard (http://localhost:8000, or the [live site](https://wifi.smile-fintech.com)) has two tabs:

- **Live simulation**: status banner, a 3D scene, scenario controls, a **ground truth vs system output** table,
  how the fusion reached its decision, sensor inputs, live agreement counters and an event log (filter, CSV
  export).
- **Model results**: the measured test-split tables (tables only).

Every value on the page comes from the running system. The page generates no sensor data itself.

A **Simulation type** selector switches between two 3D scenes, both rebuilt in the browser with three.js from
the team's Blender files (no Blender needed):

| Demo | Scene | What you control |
|---|---|---|
| **Rescue demo** (default, `?sim=rescue`) | A collapsed college block with trapped people (always lying **fallen**), a pet (fox model standing in for the cat), machinery (the fan), a rescuer carrying the router and ESP32, and a rescue drone | Arrow keys move the rescuer or drone, `F` launches / lands the drone, `C` switches control, `+` / `âˆ’` add or remove a trapped person |
| **House intrusion demo** (`?sim=house`) | A house whose monitored room is the engine's 5 Ã— 4 m room at true size; walls facing the camera turn see-through | `1`â€“`8` presets, `â†‘` / `â†“` people, `M` motion, `C` cat, `F` fan, `Space` pause, `A` auto-play |

Colours: white figures = ground truth, yellow / purple = radar targets, blue link and waves = CSI packets
arriving, **green = the system's decision**. The rescuer and drone are scenery: the backend has no drone and the
rescuer carries no sensor. If WebGL is not available, the page falls back to a 2D top-down room.
Details: [dashboard/README.md](dashboard/README.md).

## 11. Getting started

Requirements: **Windows** (the team's PCs; Linux / macOS work through Docker), **Python 3.11 or 3.12**, about
2 GB of disk for the virtual environment. Keep the project in a **short path** such as
`C:\Users\<you>\wifi-intrusion-sim`: from very deep folders PyTorch's DLLs fail to load (Windows path limit).

```powershell
git clone https://github.com/Hedayat-design/wifi-intrusion-sim.git
```

```powershell
cd wifi-intrusion-sim
```

### Option A: without Docker (tested)

```powershell
.\setup.cmd
```

```powershell
.\start.cmd
```

```powershell
.\stop.cmd
```

- `setup.cmd` (once per PC) creates `.venv` and installs `requirements-local.txt` plus PyTorch CPU
  (about 1 GB download).
- `start.cmd` starts the MQTT broker (`amqtt`, pure Python), the scenario engine, the inference service and the
  dashboard, then opens http://localhost:8000. Logs go to `logs\`.
- `.\start.cmd -Lan` makes it reachable from other PCs on the same network; `.\start.cmd -BrokerHost <ip>` uses
  a broker on another PC.
- The `.venv` folder belongs to the PC it was made on: run `setup.cmd` on each PC instead of copying it.

### Option B: Docker Desktop

```powershell
docker compose up -d --build
```

Dashboard at http://localhost:8000, old control panel at http://localhost:8001. Stop with `docker compose down`.
(The inference and dashboard containers were written on a PC without Docker and are untested; Option A is tested.)

### After a fresh clone: real CSI for the demo

The trained models are in the repository, so the system starts straight away. The **replay recordings are not**
(dataset licences), so until you build them the engine streams **flagged synthetic CSI** and the page shows the
red warning. To get real CSI in the demo, download the datasets and build the replay folders
([next section](#12-rebuilding-the-data-and-retraining)): only steps 1â€“3 are needed, no retraining.

## 12. Rebuilding the data and retraining

Run everything from the repository root in PowerShell, after `setup.cmd`.

1. **Download the datasets** into `data/raw/` as described in
   [data_tools/GET_DATASETS.md](data_tools/GET_DATASETS.md).
2. **Build the windowed dataset** (`data/processed/windows/*.npz` + `manifest.json`) and check it:
   ```powershell
   .\.venv\Scripts\python.exe training\build_dataset.py
   ```
   ```powershell
   .\.venv\Scripts\python.exe training\check_processed.py
   ```
3. **Fill the replay folders** from the **test split only** (`data/replay/<scene>/*.csv`):
   ```powershell
   .\.venv\Scripts\python.exe training\build_replay.py
   ```
4. **Train the Random Forest** (writes `models/rf_baseline.joblib` and `reports/tables/rf_baseline.md`):
   ```powershell
   .\.venv\Scripts\python.exe training\train_rf.py
   ```
5. **Train and evaluate the CNN-BiLSTM** (~30 s per epoch on CPU; also runs on free Colab / Kaggle GPUs):
   ```powershell
   .\.venv\Scripts\python.exe training\train_cnn.py
   ```
   ```powershell
   .\.venv\Scripts\python.exe training\make_tables.py
   ```

`data_tools/make_figures.py` regenerates the slide figures from `data/raw/`. More detail:
[training/README.md](training/README.md).

## 13. Evaluation scripts

```powershell
.\.venv\Scripts\python.exe inference\evaluate_system.py
```

Runs the scenario engine and the inference pipeline together in simulated time (no broker needed) and writes
`reports/system_eval.json` and `reports/tables/system_eval.md`: sensor ablation, fan / cat false alarms
(WiFi-only vs fused), radar noise sweep, time to alarm and latency. For a quick offline check of a few scenes:

```powershell
.\.venv\Scripts\python.exe inference\simulate_offline.py --presets fan cat pcat --episodes 5
```

## 14. Deployment (public website)

The live site runs on a small Ubuntu VPS with CyberPanel / OpenLiteSpeed in front of Docker:

- `docker-compose.server.yml`: public mode (`PUBLIC_MODE=1`): the dashboard binds 127.0.0.1 behind the
  reverse proxy, the broker has no public port, requests are rate-limited, uploads are capped and the
  "live ESP32" source is disabled. One simulation is shared by all visitors.
- `deploy/make_package.ps1`: packs code + models + reports + replay data (~22 MB) and uploads it over SSH.
- `deploy/litespeed/vhost-proxy.conf`: the OpenLiteSpeed proxy context.
- Alternative for a dedicated VM without CyberPanel: `docker-compose.caddy.yml`, `deploy/caddy/Caddyfile`,
  `deploy/setup_vm.sh`.

Step-by-step guide: [deploy/README.md](deploy/README.md). Security hardening done for the public version: the
dashboard rebuilds every engine command from known fields (no arbitrary file paths reach the engine), uploads
get server-chosen names and are only streamed from the upload folder, and the CSV reader survives binary or
malformed files.

## 15. Repository layout

```text
wifi-intrusion-sim/
â”œâ”€â”€ simulation/        scenario engine (virtual ESP32 + radar simulators), old control panel, config.json
â”œâ”€â”€ inference/         pipeline.py (models + fusion), service.py (MQTT), offline simulation, system evaluation
â”œâ”€â”€ training/          dataset loaders, preprocessing, RF + CNN-BiLSTM training and evaluation, table generator
â”œâ”€â”€ dashboard/         FastAPI server + static page (three.js 3D scenes); team's Blender sources and original page
â”œâ”€â”€ data_tools/        dataset download / preparation scripts, figure generator, GET_DATASETS.md
â”œâ”€â”€ models/            trained models (RF, CNN-BiLSTM v1 and v2)
â”œâ”€â”€ reports/           results_log.csv, run JSONs, generated tables/ and figures/
â”œâ”€â”€ data/              raw/, processed/, replay/, uploads/  (empty in git: build them locally)
â”œâ”€â”€ deploy/            public-website packaging and proxy configs
â”œâ”€â”€ docker/            app.Dockerfile for inference + dashboard
â”œâ”€â”€ scripts/           setup / start / stop PowerShell scripts behind the .cmd files
â”œâ”€â”€ docker-compose*.yml
â”œâ”€â”€ setup.cmd Â· start.cmd Â· stop.cmd
â”œâ”€â”€ requirements-local.txt
â””â”€â”€ CLAUDE.md          the team's design decisions and project rules (read before changing anything)
```

## 16. Limitations and known issues

- **Radars are simulated** with assumed error rates, so every radar and fused number depends on those
  assumptions (the noise sweep shows how much).
- **No fan or cat ESP32 data exists**, so WiFi-side fan / cat false-alarm rates cannot be measured on ESP32
  data. CSI-Bench has fan and pet recordings, but from commercial WiFi with 232 features, not ESP32.
- **Motion recognition is weak** (31â€“38% accuracy on unseen WiFall people): small classes and unseen people.
  Published CSI-Bench results show cross-environment activity recognition is hard in general (36â€“39%).
- **Count on unfamiliar rooms**: count accuracy is high on WiCount (93.7%) but relies partly on assumed labels
  for WiFall and Wallhack.
- **Thin test data** for some scenes (`1p_sitting`, `1p_standing`: 24 s each). Empty-room and 3-person numbers
  come from single recordings split by time, so they are optimistic.
- **Rescue demo**: 2â€“3 fallen people have no real recording, so those scenes use flagged synthetic CSI and the
  decision rests on the radars.
- The Docker setup for inference + dashboard is untested on a PC with Docker; the no-Docker path is tested.
- On a 1 GB VPS the engine reaches only ~50â€“60 CSI packets/s instead of 100 (still enough for decisions).

## 17. Datasets and licences

The datasets are **not redistributed** here. Please cite them if you use this work.

| Dataset | Source | Licence |
|---|---|---|
| WiCount | [github.com/RS2002/CSI-BERT2](https://github.com/RS2002/CSI-BERT2) | No licence stated |
| WiFall | [github.com/RS2002/KNN-MMD](https://github.com/RS2002/KNN-MMD) | No licence stated |
| Wallhack1.8k | [Zenodo record 8188999](https://zenodo.org/records/8188999), paper arXiv:2401.01388 | CC BY 4.0; the record page also says non-commercial research use only |
| CSI-Bench | Kaggle `guozhenjennzhu/csi-bench` | Data CC BY-NC-ND 4.0 (code MIT) |

Third-party code included: **three.js 0.187.0** (MIT licence, `dashboard/static/vendor/three/LICENSE`).

**The project's own code is released under the [MIT License](LICENSE)** (Â© 2026 Meghna Chowdhury, Suryansh Tiwari,
Hedayat Ullah, Sansuma Baro). The MIT licence covers only the code written for this project. It does not change the
licences of the datasets above, which are not included here and keep their own terms (two of them are
non-commercial only), or of three.js (MIT, its own notice).

## 18. Acknowledgements

- Our guide, **Mr. Abdul Kayam Ali**, and the Department of CSE, University of Science and Technology Meghalaya.
- The authors of WiCount, WiFall, Wallhack1.8k and CSI-Bench for publishing their data.
- The three.js project.
