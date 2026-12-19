# Simulation controller

Control panel and scenario engine for the simulated WiFi + radar intrusion-detection testbed.

```
Control panel (browser) ──HTTP──> controller.py ──MQTT sim/control──> scenario_engine.py
                                                                         │
            sensors/esp32/csi · sensors/ld2410c · sensors/ld2450 · sim/truth
                                                                         ▼
                                     your inference service ──> detect/result ──> dashboard + panel
```

## Run it on any PC (recommended: Docker)

```bash
docker compose up -d --build      # starts broker + engine + controller
# open http://localhost:8001
docker compose down               # stop
```

Install Docker Desktop (Windows / macOS) or Docker Engine (Linux) first. Nothing else is needed.

### Moving to another device

1. Copy this whole folder (USB drive, or `git clone` from your GitHub repo). It includes `data/` and,
   later, `models/`.
2. On the new PC, run `docker compose up -d --build`.

There are no hard-coded paths or machine names. Everything is in `config.json`, and the broker
address can be overridden with the `MQTT_HOST` environment variable.

### Without Docker

macOS or Linux, with Python 3.10+ and mosquitto installed: `./start_without_docker.sh`

Manually (any OS, three terminals):

```bash
mosquitto -c mosquitto/mosquitto.conf
python scenario_engine.py
uvicorn controller:app --host 0.0.0.0 --port 8001
```

### Splitting across two machines (optional)

Run the broker on PC A. On PC B, set `MQTT_HOST=<PC A's IP address>` before starting the engine
or controller. Both PCs must be on the same network (a phone hotspot works if campus WiFi blocks
device-to-device traffic).

Your inference service subscribes to the three `sensors/...` topics and publishes its decision on
`detect/result`. The panel shows it next to the ground truth.

## Three ways to feed data in

| Source | What streams | Use it for |
|---|---|---|
| Replay (default) | Real CSI recordings from `data/replay/<scene>/*.csv`, picked to match the scene | Normal demo and evaluation |
| Upload | A CSV you upload from the panel | Testing a specific recording |
| Live | Nothing from the engine. A real ESP32 publishes to `sensors/esp32/csi` | Hardware later, with no code changes |

Radars are always simulated. Their error rates are in `config.json` → `radar_model`. They're
assumptions, so list them in the report.

## Preparing replay recordings

Put test-split recordings (never training data) in folders named after the scene:

```
data/replay/0p/                 empty room
data/replay/1p_walking/
data/replay/2p_walking/
data/replay/3p_walking/
data/replay/1p_sitting/
data/replay/0p_fan/
data/replay/0p_cat/
data/replay/1p_walking_cat/
```

Each CSV: one packet per row, one CSI amplitude per subcarrier. A header row is skipped.
If no folder matches, the engine drops `_fan`, then `_cat`. If there is still nothing, it streams
clearly-flagged synthetic noise, and the panel shows a red warning.

The folders are filled automatically from the TEST split by `training/build_replay.py`
(see `training/README.md`). `data/replay/manifest.json` records the source of every file.
There is no ESP32 recording with a fan or a cat, so `0p_fan`, `0p_cat` and `1p_walking_cat` stay
empty: those scenes play real empty-room / one-person CSI, and only the simulated radars see the
fan or cat. Say so in the report when quoting fan / cat false-alarm rates.

## Commands (JSON on `sim/control`)

| Command | Example |
|---|---|
| Preset | `{"cmd":"preset","name":"pcat"}` (empty, walk1, two, three, still, fan, cat, pcat) |
| People | `{"cmd":"add_person"}`, `{"cmd":"remove_person"}` (max 3) |
| Motion | `{"cmd":"set_motion","motion":"sitting"}` (walking, standing, sitting, fall) |
| Motion lock | `{"cmd":"lock_motion","motion":"fall"}`: every preset, auto-play step and added person uses this motion, other `set_motion` values are ignored; `{"cmd":"lock_motion","motion":null}` unlocks. The dashboard's rescue demo locks to fall (trapped people), the house demo unlocks. Shown as `motion_lock` in `sim/status` |
| Cat / fan | `{"cmd":"cat","on":true}`, `{"cmd":"fan","on":false}` |
| Source | `{"cmd":"source","mode":"replay"}` (replay, upload, live) |
| Playback | `pause`, `resume`, `{"cmd":"speed","value":2}`, `{"cmd":"autoplay","on":true}`, `clear` |

## Message formats

```json
sensors/esp32/csi  {"ts":..., "node":"esp32-virtual-01", "source":"replay", "amp":[...]}
sensors/ld2410c    {"ts":..., "presence":1, "moving":1, "still":0, "distance_cm":182}
sensors/ld2450     {"ts":..., "targets":[{"x_mm":-420, "y_mm":1650, "speed_cms":45}]}
sim/truth          {"ts":..., "people":1, "presence":true, "motion":"walking", "cat":true, "fan":false, ...}
detect/result      {"presence":true, "person_count":1, "motion":"walking", "confidence":0.91, ...}
```
