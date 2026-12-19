# CLAUDE.md: Multi-parameter human intrusion detection (simulation)

B.Tech CSE minor project, University of Science and Technology Meghalaya, 2026.
Team: Meghna Chowdhury, Suryansh Tiwari, Hedayat Ullah, Sansuma Baro. Guide: Mr. Abdul Kayam Ali.

Read this file before changing anything. It records decisions already made with the team.
If a request conflicts with it, point out the conflict and ask before going ahead.

## 1. What the system is

A camera-free intrusion detector that uses **WiFi CSI** (from an ESP32) **plus two 24 GHz mmWave
radars** (HLK-LD2410C, HLK-LD2450), fused into one confidence-scored decision every second.

**The whole system runs as a simulation.** There is no physical hardware:
- WiFi CSI = **real recordings from public ESP32 datasets, replayed in real time** by a virtual ESP32 node.
- Radars = **software simulators** that generate LD2410C / LD2450-format frames from the scene's ground truth,
  with error rates set in `simulation/config.json` (`radar_model`). These rates are ASSUMPTIONS and must be
  listed as such in the report.
- A real ESP32 can later publish to the same MQTT topic ("live" source) with no code changes.

### Outputs (in priority order)
1. **Presence** of a human (yes / no). Required.
2. **People count** 0–3. Required.
3. **Motion type** (walking, standing, sitting, fall; jump exists in WiFall). Optional, "if possible".
4. **Confidence** 0–1 and an **intrusion** flag.

Dropped from earlier plans (do not re-add without asking): zone/distance output, PIR (HC-SR501),
ultrasonic (HC-SR04), Telegram alerts, buzzer/relay, physical hardware.

### False-trigger scenarios that must be handled
Fan running (empty room), **cat** (the pet is a cat), person + cat.

## 2. Hard rules

- **Honesty:** never present synthetic data or made-up numbers as real results. Only measured numbers go in
  tables. If no real recording matches a scene, the engine streams flagged synthetic data and the panel shows
  a red warning. Keep that behaviour.
- **No training data in the demo:** replay folders are filled from the TEST split only.
- **Splits:** by recording session / person, never by random window (overlapping windows leak).
  WiCount counts 0 and 3 have a single recording each, so those use a time split inside the recording with a
  gap between train and test. State this in the report.
- **Simulation view: no graphs.** The live simulation shows the 3D **rescue scene** (team's Blender file
  `WiFi_Rescue_Sim`, confirmed by the user Dec 17 2026: a collapsed college block with router, ESP32, both radars,
  trapped people, the pet/cat, fan / machinery, all driven by the backend), a ground-truth vs system-output table, a
  status banner, and an event log. No charts, heatmaps, or plots in the simulation view. Graphs belong in the report /
  slides only. The rescue setting is visual only: the page must keep saying that the WiFi data is real room
  recordings, not through rubble, and that green markers are the system's decision, not ground truth.
  The team's house scene (`WiFi_Intrusion_Sim`) is kept as a second demo: a **"Simulation type"** selector on the page
  switches between "Rescue demo" (default) and "House intrusion demo" (user request, Dec 17 2026). The rescue drone
  (user request) is scenery only: the backend has no drone, so the page must say it never changes a detection.
  In the rescue demo all trapped people lie **fallen** (engine motion locked to `fall`) and only the rescuer and the
  drone move, under the user's keyboard control (user request, Dec 17 2026; details in section 12).
- **Runs on localhost, portable:** Docker Compose, no hard-coded paths or machine names, `MQTT_HOST` env var
  to point at a broker on another machine. Not on the Lenovo LOQ. Must move between PCs by copying the folder.
  **Exception (user decision, Dec 17 2026): also hosted fully public** (no login) at https://wifi.smile-fintech.com on
  the user's Ubuntu VPS with CyberPanel: `docker-compose.server.yml` + `deploy/` (guide `deploy/README.md`). There the
  dashboard binds 127.0.0.1 behind OpenLiteSpeed, the broker has no public port, and `PUBLIC_MODE=1` adds rate limits,
  an upload cap and no "live ESP32" source. One simulation is shared by all visitors. Keep the localhost setup working.
  The user was told about the dataset terms (Wallhack non-commercial research only); the page footer credits the data.
- Licences: cite every dataset. WiCount/WiFall: no licence stated. Wallhack1.8k: CC BY 4.0, page also says
  non-commercial research only. CSI-Bench: data CC BY-NC-ND 4.0 per README (code MIT).

## 3. Architecture

```
control panel (browser) ─HTTP─> simulation/controller.py ─MQTT sim/control─> simulation/scenario_engine.py
                                                                              │ publishes
     sensors/esp32/csi   sensors/ld2410c   sensors/ld2450   sim/truth   sim/status
                                                                              ▼
                            inference/ (model + fusion) ──> detect/result ──> live view + dashboard
```

### MQTT topics and messages
```
sim/control        {"cmd":"preset","name":"pcat"} etc. (see simulation/README.md)
sensors/esp32/csi  {"ts":..., "node":"esp32-virtual-01", "source":"replay|upload|synthetic", "amp":[...]}
sensors/ld2410c    {"ts":..., "presence":0|1, "moving":0|1, "still":0|1, "distance_cm":int}
sensors/ld2450     {"ts":..., "targets":[{"x_mm":int, "y_mm":int, "speed_cms":int}, ...]}   (max 3)
sim/truth          {"ts":..., "people":n, "presence":bool, "motion":str|null, "cat":bool, "fan":bool,
                    "positions_m":[[x,y],...], "cat_position_m":[x,y]|null, "preset":str}
detect/result      {"timestamp":iso, "presence":bool, "person_count":int, "motion":str|null,
                    "confidence":float, "intrusion":bool,
                    "sources":{"wifi":float, "ld2410c":0|1, "ld2450_targets":int}}
```

## 4. Datasets (all checked)

See `data_tools/GET_DATASETS.md` for where to get them. Raw data lives in `data/raw/` (git-ignored).

| Dataset | Content | Format facts |
|---|---|---|
| WiCount | people count 0–3 | 18 CSVs of 60 s, folders `0..3` = count. 0 → 1 file, 1 → 7, 2 → 6, 3 → 1. ~87 Hz. ESP32-S3 |
| WiFall | motion | 928 clips of ~3 s, `ID0..ID9/<action>/*.csv`; fall 464, walk 118, jump 116, sit 116, stand 114. ~85 Hz. Split by person. Balance classes |
| Wallhack1.8k | presence, LOS and through-wall | `{LOS,NLOS}/{BQ,PIFA}/`: `b1.csv` ≈ 10 min empty (class 0), `w1..w5` ≈ 2 min walking (1), `ww1..ww5` ≈ 2 min walking + waving (2). ~98 Hz. NLOS w1..w5 = rooms 1–5 |
| CSI-Bench (subset) | human vs pet vs fan (vs robot) | MotionSourceRecognition only, via `data_tools/`. HDF5, key `CSI_amps`, padded to 500 × 232. Commercial WiFi devices, NOT ESP32. Label map Fan 0, Human 1, IRobot 2, Pet 3 (the shipped label_mapping.json may be binary, so ignore it) |

CSI parsing:
- WiCount / WiFall: column `data` = 104 ints = 52 complex values (pairs). Amplitude = |pair|. Drop all-zero subcarriers.
- Wallhack: `data` = 256 ints = 128 complex values. Use the 52 L-LTF subcarriers, complex indices 6–31 and 33–58,
  to match WiCount/WiFall.
- Published CSI-Bench benchmark (RESULTS.md, test_id): motion-source 4-class accuracy 98.4–99.6% (ResNet-18 best
  99.57%). Cross-environment activity recognition only 36–39%. Cite these as THEIR numbers.

## 5. Preprocessing (common)

Amplitude only (ESP32 phase is unreliable) → Hampel filter → resample to 100 Hz → 2 s windows (200 steps),
50% overlap → per-window normalisation. Per-dataset linear adapter maps N features → 64.

Decided with the team (Dec 2026): windows are stored **un-normalised** in `data/processed/`, and normalisation is
applied per window at use time with `training/preprocess.py: normalise_windows()` (default `window_zscore`).
Reason: normalising before windowing removes the absolute signal variance, the main presence cue for the
Random Forest. The neural network and the inference service must call the same function.

## 6. Models

| # | Model | Status |
|---|---|---|
| 1 | Random Forest on PCA + STFT features (presence, count) | Required, first |
| 2 | SVM, kNN baselines | Optional |
| 3 | **Main: CNN-BiLSTM multi-task**: adapter (N→64) → 3 Conv1D blocks (64/128/128) → 2 BiLSTM layers (128 per direction) → mean pool → heads: presence (2), count (4), motion (optional) | Required |
| 4 | 1D-CNN only, small Transformer (comparison rows) | Optional |
| 5 | Stage B fusion LSTM over the last 5 windows | Optional, trained after #3 is frozen |

Masked loss: each sample only trains the heads its dataset has labels for.
Training: Adam 1e-3, weight decay 1e-4, batch 64, early stopping patience 10, fixed seeds, 70/15/15 split by session.
Training runs on the team's PC (CPU is acceptable, ~0.8 M params) or on free Colab/Kaggle GPUs. Save models to `models/`.
Log every run (MLflow or a CSV results log) so the results tables are generated by scripts, not typed by hand.

## 7. Fusion and decision rules

- **Stage A:** confidence = 0.4 × WiFi presence prob + 0.3 × LD2410C presence + 0.3 × (LD2450 has ≥1 target).
- **Intrusion** when confidence ≥ 0.6 for **2 consecutive windows**.
- **Count:** WiFi count, overridden by the LD2450 target count only if that count has been **stable for 3 windows**
  and differs by at most 1 (stops a flickering cat track from adding a person). The override may **not** lower the
  count to 0 while confidence is above the threshold (team decision, Dec 17 2026, `fusion.count_override_can_zero =
  false`): otherwise the LD2450 losing a still person cancelled a real alarm via the count-0 rule.
- Consistency: count 0 ⇒ presence false; motion only shown when presence is true.
- All weights and thresholds live in config, not code.

## 8. Evaluation (what the results chapter needs)

Accuracy, macro-F1, false-alarm rate, latency per window, count accuracy.
Ablation: WiFi only / radar only / WiFi + LD2410C / WiFi + LD2450 / all three.
Robustness: radar noise sweep, unseen room / person (cross-dataset), fan and cat false-alarm rates (WiFi-only vs fused).

## 9. Repository layout

```
simulation/     scenario engine, control panel (done, tested)
data_tools/     dataset download / preparation scripts
training/       loaders, preprocessing, model training, evaluation (TODO)
inference/      MQTT service: model + fusion → detect/result (TODO)
dashboard/      FastAPI dashboard (port 8000): live simulation view (no graphs), scenario controls,
                model results tables; team's original page in dashboard/legacy/
models/         trained model files (git-ignored)
reports/figures real-data figures for slides (graphs belong here, not in the simulation)
data/           raw/, processed/, replay/<scene>/*.csv, uploads/ (git-ignored)
```

## 10. Build order

1. Data loaders for WiCount, WiFall, Wallhack1.8k (+ CSI-Bench npz) → common windowed format in `data/processed/`.
2. Fill `data/replay/<scene>/` from the TEST split (scene names in simulation/README.md).
3. Random Forest baseline → first real presence + count numbers.
4. CNN-BiLSTM multi-task training + evaluation scripts.
5. `inference/` service (subscribe sensors/*, run model + Stage A fusion, publish detect/result).
6. Live simulation view (room + table + banner + event log, no graphs) and wiring the team's dashboard.
7. Add inference + dashboard to docker-compose; one-command start.
8. Evaluation scripts: ablation, false alarms, robustness → tables in `reports/`.
9. Optional: SVM/kNN, Transformer, Stage B fusion, motion head.

## 11. Conventions

Python 3.11, type hints where useful, config in JSON, no hard-coded absolute paths.
Every script runnable from the repo root. Keep the README up to date when adding a service.
The team's PC runs **Windows**: use `pathlib` / `os.path` (never hand-built "/" paths), no bash-only
scripts, give PowerShell commands in docs. Two ways to run the system: Docker Desktop (`docker compose up`) or,
without Docker, `setup.cmd` once per PC then `start.cmd` / `stop.cmd`. Keep both working.

## 12. Things already done in earlier work (do not redo)

- Dataset formats above were verified on the real WiCount, WiFall and Wallhack1.8k files.
- `simulation/` was tested end to end with a local MQTT broker: CSI ≈ 100 msgs/s, radars 10 Hz,
  upload and live modes, scene fallback (drops `_fan`, then `_cat`), unknown commands rejected,
  engine/controller reconnect if started before the broker.
- `data_tools/download_csibench_msr.py` + `prepare_csibench_msr.py` were tested against a mock of the CSI-Bench
  folder layout (Kaggle itself was not reachable during testing). If the task folder isn't found, add its path to
  `PREFIX_CANDIDATES`.
- `data_tools/make_figures.py` regenerates the three slide figures from `data/raw/`.
- Build step 1 (data loaders) is done: `training/build_dataset.py` → `data/processed/windows/*.npz` +
  `data/processed/manifest.json`, checked by `training/check_processed.py`. Details in `training/README.md`.
  Facts found while building it:
  - WiFall person **ID2 has 640 of the 928 clips** (the others have 32 each). ID2 is always in train.
  - WiFall's jump folder is `Jump` (capital J). Loaders lowercase action names.
  - Measured median packet rates: WiCount 87.0 Hz, WiFall 84.1 Hz, Wallhack 97.9 Hz. `local_timestamp` is a
    32-bit µs counter that wraps (Wallhack prints it signed). Max packet gap 150 ms.
  - Wallhack's own `spectrograms/*Labels.csv` split is by random spectrogram (mixes recordings), so it is not used.
  - Windows are stored un-normalised. Normalisation is per window at use time (see section 5).
  - Labels not stated by a dataset are -1 (masked) in `data/processed/`: WiFall count, Wallhack count for w/ww,
    all of CSI-Bench except the motion source. Team assumptions (Dec 2026) are applied at load time from
    `training/config.json → cnn.assume_labels` and marked "(assumed label)" in tables: **WiFall = 1 person per
    clip** (implied by the dataset, not stated), **Wallhack walking / walking + waving = 3 people** (stated by the
    team; not in the Zenodo record or paper arXiv 2401.01388). Both are configurable.
- Build step 2 (replay folders) is done: `training/build_replay.py` → `data/replay/<scene>/*.csv` +
  `data/replay/manifest.json`, TEST split only (checked: replay files reproduce the stored test windows).
  - No ESP32 recording has a fan or a cat, so `0p_fan`, `0p_cat`, `1p_walking_cat` are empty and the engine falls
    back to real `0p` / `1p_walking` CSI. WiFi-side fan / cat false-alarm rates therefore can't be measured on
    ESP32 data; only the radar side sees the fan / cat. The report must say this. (CSI-Bench has fan / pet but is
    commercial WiFi with 232 features, not ESP32.)
  - WiCount people's activity is not stated; WiCount 1/2/3 go into the `Np_walking` scenes (the only scenes for
    those counts). Wallhack `w4` goes into `3p_walking` (team: 3 walkers; it was `1p_walking` before Dec 17 2026).
  - Thin test data: `1p_sitting` / `1p_standing` 24 s each. `3p_walking` is now 519 s, mostly Wallhack.
- Build step 3 (Random Forest baseline) is done: `training/train_rf.py` → `models/rf_baseline.joblib`,
  `reports/tables/rf_baseline.md` (generated), `reports/results_log.csv` (shared CSV log, `training/metrics.py`).
  Presence trained on WiCount + Wallhack; WiFall held out as an unseen-people check. Count trained on WiCount.
  First measured numbers (test): presence 99.7% / false alarms 0.6%; count 63.5% accuracy; mostly 1 vs 2 people
  confused. A shuffled-label control gives chance level (macro-F1 0.49), so there's no pipeline leak. Empty-room and
  3-people windows are time-split from single recordings, so their numbers are optimistic (stated in the table).
  Prediction must run with `n_jobs=1` (72 ms per window; 162 ms with all threads).
- Build step 4 (CNN-BiLSTM) is done: `training/model.py`, `train_cnn.py`, `evaluate_cnn.py`, `make_tables.py` →
  `models/cnn_bilstm.pt`, `reports/tables/cnn_bilstm.md`, `reports/tables/model_comparison.md`.
  0.81 M parameters, best epoch 9 of 19, ~30 s per epoch on CPU, 5.3 ms per window.
  - Adapter is keyed by input format (`cnn.adapter_by = "feature_space"`: one for 52-subcarrier ESP32 data, one for
    CSI-Bench), not per dataset, so a live ESP32 needs no dataset id. Pending team confirmation.
  - Test results vs RF: count 82.5% (RF 63.5%); presence on Wallhack 92.1% (RF 99.7%), through-wall test room
    only 85.3% / 19.3% misses (RF 99.4%); WiFall unseen people 95.3% (RF 90.7%); motion 38.4% / macro-F1 26.5%
    (weak: unseen people, small classes). Shuffled-label control: chance level, so no leak.
- Build step 5 (inference) is done: `inference/pipeline.py` (no MQTT), `service.py` (MQTT), `simulate_offline.py`
  (engine + pipeline in simulated time, no broker). Decided with the team: **RF gives WiFi presence, CNN gives count
  and motion.** Fusion settings are in `simulation/config.json` → `fusion` / `inference`.
  - Tested live (pure-Python test broker, engine, controller, service): all presets, pause (service waits),
    live mode (radar-only with rescaled weights). No Docker or mosquitto on this PC yet.
  - Was a known weakness with CNN v1: on WiFall scenes the CNN said 2 people where there is 1 (offline count: sitting
    43%, standing 52%, fall 30%). Fixed in v2 (below): sitting 89%, standing 93%, fall 80%.
  - The system reports only walking / standing / sitting / fall (`inference.motion_classes`); the CNN's "jump" is
    excluded. Found in the v2 replay check (multi-person windows came out as "jump"); report that it was found there.
  - Fan / cat scenes play empty-room CSI (no fan / cat ESP32 data), so their 0% intrusion is radar + empty WiFi.
- CNN v2 (Dec 17 2026, `cnn_bilstm-20261217-003209`, now `models/cnn_bilstm.pt`; v1 kept as
  `models/cnn_bilstm_v1_wicount_only.pt`): count also trained on the assumed WiFall = 1 and Wallhack walking = 3 labels
  (team decision), Wallhack count no longer masked. Chosen by the team; on VALIDATION the e1 variant (WiFall = 1 only)
  scored better on WiCount count and motion, but taught the count head "unfamiliar room = 1 person". Augmentation was
  tried and made validation worse (off). Test results v2 vs v1: count WiCount 93.7% vs 82.5%; through-wall presence
  99.6% vs 85.3% (miss 0.2% vs 19.3%); WiFall count (assumed 1) 65.1% (v1 about 17%); motion 31.4% acc / 30.3% F1
  vs 38.4% / 26.5%. `make_tables.py` shows v1 and v2 side by side. Experiment runs live outside `reports/` (not logged).
- Build step 6 (dashboard) is done: `dashboard/server.py` (FastAPI + MQTT, SSE stream, port 8000) and `dashboard/static/`.
  The team's page was a single HTML file with its own in-browser random simulation and 4 graphs (no FastAPI or
  Chart.js). Decided with the team (Dec 2026): **real system data only** (the random simulation was removed; the
  original is kept in `dashboard/legacy/`) and **no graphs in the simulation**. A "Model results" tab shows the
  measured tables only. Room device positions: `simulation/config.json` → `room.layout_m` (display only).
  - Blender scenes integrated (Dec 17 2026). The team sent two Blender files; after switching once, the user confirmed
    **`WiFi_Rescue_Sim` is the main one**. Then (same day) the user sent the two latest `WiFi_Intrusion_Sim` versions
    and asked to keep the house as a second demo with a simulation-type choice, and to add the rescue drone.
    Now: the page's **"Simulation type"** selector (`?sim=rescue|house`, remembered in the browser) picks the scene;
    the default is `simulation/config.json → room.scene_3d` (`"rescue"`). Files: `dashboard/static/rescue3d.js`,
    `house3d.js`; `app.js` holds each scene's page wording (`SCENES`). Both are rebuilt in three.js from the team's
    `build_scene.py` (no Blender needed); `room.js` stays as the no-WebGL fallback.
    Rescue mapping: trapped people = engine people 0–3, pet = cat (**fox model**), fan / machinery = fan; the
    5 × 4 m room is drawn over the pile at 2.6× scale. **All trapped people are fallen** (user decision Dec 17 2026,
    option "backend motion = fall"): the rescue page sends engine command `lock_motion` `"fall"` (house page unlocks
    with `null`; engine status shows `motion_lock`), so the motion control offers only Fall. 1 fallen person = real
    WiFall `1p_fall` CSI; 2–3 fallen = no real data, so flagged synthetic CSI + red warning (accepted by the user).
    **Only the rescuer and the drone move**, driven by the user: arrow keys move the one in control (camera-relative,
    Shift faster), `C` switches rescuer ↔ drone (drone must be flying), `F` launches / lands the drone (control
    follows), a click on the pile sends the controlled one; in this demo `+`/`−` add/remove people, cat / fan by
    button, `M` off. The router and ESP32 tripods were removed: the rescuer (outside the collapse) carries the router
    (left hand) and ESP32 (right hand), and the link / waves move with them (user request; display only, the page says
    the recordings used fixed devices). A manual scene choice stops auto-play (it used to override the user's preset).
    Drone: ported model, hovers 6 m up, plumb line + footprint ring, View → follow chases the one
    in control; labelled "visual only: no drone data in this system". Not used from the rescue file: breathing detection, 7 m
    range, the drone's own "detected by drone" readings (models not trained on them / not in the backend).
    House scene = the team's latest version (`WiFi_Intrusion_Sim` of Dec 16 11:18): dark theme, white mannequins,
    whole-house view first, walls facing the camera fade see-through and inner walls turn glass-like, room at true
    size, link ripple from `csi.activity` (std / mean of the received CSI amplitude over the last second, computed in
    `dashboard/server.py`: about 0.045 empty room, 0.08–0.3 with people). Not used from it: "Next room people" (`T`,
    made-up through-wall readings; the engine has no such scene), demo rules, WASD steering, jump. Originals in
    `dashboard/blender_source/`. Full screen has its own control bar; embedded browsers that block full screen get a
    fill-the-window mode.
- Build step 7 (one-command start) is done (Dec 17 2026). Decided with the user: **an option without Docker** as well,
  because the system may move to PCs without Docker. `setup.cmd` / `start.cmd` / `stop.cmd` (→ `scripts/*.ps1`):
  `.venv` + `requirements-local.txt` (versions pinned; scikit-learn must match the RF pickle) + `amqtt` as a
  pure-Python broker. Tested on this PC (start, scene change through the dashboard, stop). `docker-compose.yml` now
  also has inference + dashboard (`docker/app.Dockerfile`, repo layout kept, models/data/reports mounted); written
  without Docker on this PC, so untested.
- Build step 8 (system evaluation) is done: `inference/evaluate_system.py` → `reports/system_eval.json`,
  `reports/tables/system_eval.md` (ablation, fan / cat false alarms WiFi-only vs fused, radar noise sweep ×0–×3,
  time to alarm, latency). Engine + pipeline in simulated time, same seeds for every configuration. Ablation rescales
  the weights of the inputs used to sum to 1 (`Fusion.decide(renormalise=True)`).
  Results (5 × 30 s per scene, after the count-rule fix): fused detection 94.8% (was 93.0%), false alarms 0.0%, count
  92.2%; WiFi only 90.5% / 0.0%; WiFi + LD2410C 99.6%; radar only 73.7%; decision 57 ms. Radar error ×2 → fused
  detection 87.8% (was 64.2%). Remaining fused misses: WiFi prob low + LD2450 lost the person (confidence < 0.6).
  - Found by this evaluation: the LD2450 override lowered count 1 → 0 when the LD2450 lost a still person, and count 0
    then cleared presence at confidence ≥ 0.6. Fixed with the user's approval (section 7, `count_override_can_zero`).
    Results before the fix are kept in `reports/system_eval_before_count_rule.json`.
  - The project moved to `C:\Users\surya\wifi-intrusion-sim`: from a very deep folder, PyTorch's DLLs fail to load
    (Windows path limit). Keep the project in a short path.
- Public hosting prepared (Dec 17 2026, not yet deployed): `docker-compose.server.yml`, `deploy/make_package.ps1`
  (packs code + models + reports + data/replay, ~22 MB, uploads over SSH with `-SshTarget user@host`),
  `deploy/litespeed/` (CyberPanel vHost proxy + rewrite rules), `deploy/README.md`. Security fixes found while
  preparing it, active in all modes: the dashboard rebuilds every command from known fields (before, `/api/cmd`
  forwarded any dict, so `{"cmd":"source","file":<any path>}` made the engine stream any CSV-readable file); the
  engine streams upload files only from `csi.upload_dir`; uploads get server-chosen names; the engine's CSV reader
  survives binary / uneven files. Engine env `AUTOPLAY=1` starts auto-play. Pages: a manual scene choice stops
  auto-play; only a visible rescue page re-applies the fall lock (two visitors on different demos no longer fight).
  Tested without Docker (public-mode checks on an isolated stack); Docker + CyberPanel proxy untested.
  - Deployment attempt (Dec 17 2026): both user VPSs are Oracle E2.1.Micro (1 GB) with other sites, and the user's rule
    is that those sites must not be affected. Docker images built fine on the 2nd VPS; the full system then made it
    thrash (another site on it slowed to 8–13 s per request), so it was stopped (images kept, no CyberPanel site created there;
    1st VPS untouched). Needs a bigger machine (e.g. Oracle Always-Free Ampere A1) or a lighter build. Engine change
    from this: recently used recordings are cached in memory (`load_csv_cached`), so scene changes don't stall the
    stream. Server caps per container are in `docker-compose.server.yml`.
  - **Deployed (Dec 17 2026), user's informed choice:** the user was told the full version slows the other site
    on that server and chose "full version there now" on the 2nd VPS (address and site names in the git-ignored
    `CLAUDE.local.md`) over a light numpy build or an ARM VM. Live at
    https://wifi.smile-fintech.com (Cloudflare → CyberPanel/OpenLiteSpeed `context /` proxy → dashboard 127.0.0.1:8000;
    the CyberPanel site and its Let's Encrypt cert already existed there). Checked end to end in a browser (scene
    command → 1 fallen person detected, real WiFall CSI). Found there: the `.htaccess` `[P]` rewrite proxy of OLS 1.9.0
    answered 503 to every request with an `Origin` header (all browser POSTs), so `deploy/litespeed/vhost-proxy.conf`
    now uses a proxy context; the rewrite file was removed. On that small server the engine only reaches ~50–60 CSI
    packets/s instead of 100 (CPU throttled), still enough for decisions.
  - Also prepared, not used: `docker-compose.caddy.yml` + `deploy/caddy/Caddyfile` + `deploy/setup_vm.sh` for a
    dedicated VM without CyberPanel (e.g. Oracle Ampere A1; all pinned packages have ARM64 wheels).
