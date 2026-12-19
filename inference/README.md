# Inference service

Subscribes to `sensors/esp32/csi`, `sensors/ld2410c` and `sensors/ld2450`, decides once per second and
publishes on `detect/result`. The control panel shows it next to the ground truth.

```
CSI packets (last 2 s) ─> resample 100 Hz ─> Hampel ─┬─> Random Forest ─> WiFi presence probability ─┐
                                                     └─> CNN-BiLSTM   ─> people count, motion          ├─> Stage A fusion ─> detect/result
LD2410C frames (last 1 s) ─> present if ≥ 50% of frames ──────────────────────────────────────────────┤
LD2450 frames (last 1 s)  ─> median target count ─────────────────────────────────────────────────────┘
```

Model choice (decided with the team): Random Forest for WiFi presence (better through walls),
CNN-BiLSTM for count and motion (better count). See `reports/tables/model_comparison.md`.

## Run (PowerShell, from the repo root)

Broker and scenario engine must be running (see `simulation/README.md`), then:

```powershell
.\.venv\Scripts\python.exe inference\service.py
```

`MQTT_HOST` / `MQTT_PORT` point it at a broker on another machine. `CONFIG_PATH` overrides the config
file (default `simulation/config.json`, shared with the engine and controller). Loading PyTorch takes
about 20 s; it then prints one line per decision.

## Decision rules (config `fusion`, CLAUDE.md section 7)

- confidence = 0.4 × WiFi presence probability + 0.3 × LD2410C + 0.3 × (LD2450 has ≥ 1 target)
- presence when confidence ≥ 0.6; intrusion after 2 consecutive presence windows
- count = CNN count, replaced by the LD2450 count when that has been the same for 3 windows and differs
  by at most 1
- count 0 ⇒ presence false; no presence ⇒ count 0 and no motion
- If WiFi is missing (synthetic CSI, live mode without an ESP32, wrong subcarrier count), the radar
  weights are rescaled to sum to 1 and `note` says why. An input silent for 3 s is ignored
  (e.g. engine paused).

`detect/result` carries the fields in CLAUDE.md plus `count_source`, `wifi_count`, `csi_source`, `note`
and `model_ms`.

## Offline check without a broker

```powershell
.\.venv\Scripts\python.exe inference\simulate_offline.py
.\.venv\Scripts\python.exe inference\simulate_offline.py --presets fan cat pcat --episodes 5
.\.venv\Scripts\python.exe inference\simulate_offline.py --use ld2410c ld2450   # radar only
```

Runs the engine's scenes, radar simulators and replay files through the same pipeline in simulated
time and scores every decision against the ground truth. `--json` saves every decision (used by the
step 8 evaluation).

## Files

| File | What it does |
|---|---|
| `pipeline.py` | buffers, both models, Stage A fusion, the result message (no MQTT) |
| `service.py` | MQTT wrapper: subscribe, decide every second, publish |
| `simulate_offline.py` | engine + pipeline in simulated time, scored against the truth |
| `requirements.txt` | Python packages (scikit-learn pinned: the RF model file is a pickle) |
