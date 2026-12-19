# Dashboard: live 3D simulation + scenario controls

Every value on the page comes from the running system: the scenario engine (ground truth, replayed ESP32
CSI), the two radar simulators and the inference service. The page generates no sensor data itself.
The simulation view has no graphs (CLAUDE.md section 2).

| Tab | Shows |
|---|---|
| Live simulation | status banner, **3D scene** (see below), scenario control table, ground truth vs system output, how the fusion reached its decision, sensor inputs, live agreement counters, event log (filter, CSV export) |
| Model results | the measured TEST-split tables from `reports/tables/` (tables only) |

## Simulation type (which 3D demo)

Both team Blender scenes are rebuilt in the browser with three.js, so no Blender is needed on any PC. The
**Simulation type** buttons above the 3D view switch between them (the page reloads; the backend and the
control table are the same for both). The choice is remembered in the browser and can also be given in the
address, e.g. http://localhost:8000/?sim=house. Without a choice, `simulation/config.json` → `room.scene_3d`
is the default.

| Button / `?sim=` | Scene | File |
|---|---|---|
| Rescue demo / `rescue` (default) | `WiFi_Rescue_Sim`: collapsed college block, rescuer, drone, trapped people | `static/rescue3d.js` |
| House intrusion demo / `house` | `WiFi_Intrusion_Sim` (latest version): house whose monitored room is the engine's room at true size | `static/house3d.js` |

The page wording (preset names, toolbar, legend, caption, help) for each scene is in `app.js` → `SCENES`.

## The rescue scene (default)

Ported from `blender_source/wifi_rescue_sim/src/build_scene.py`. The intro shows the standing building, the
collapse, then the camera flies to the site and x-ray turns on.

| In the scene | Comes from |
|---|---|
| Trapped people (white mannequins), always lying fallen: number, positions | `sim/truth` (ground truth); motion locked to `fall` |
| Pet (the team's fox model, cat-sized, orange ring) | `sim/truth` cat |
| Fan / machinery (spins, dust) | `sim/truth` fan |
| Yellow markers | LD2450 targets |
| Purple arc | LD2410C distance |
| Blue link, packets and waves | ESP32 CSI packets arriving; router (left hand) and ESP32 (right hand) are carried by the rescuer, display only (in the recordings both stood fixed in a room) |
| Green ring, pins and "PERSON DETECTED" label | `detect/result`: the models + fusion decision only |
| Rescuer and rescue drone | nothing: scenery you drive with the keyboard (below) |

**Trapped people are always fallen** (user decision, Dec 17 2026): after the collapse nobody walks, stands or
sits. The rescue page sends `{"cmd":"lock_motion","motion":"fall"}` to the engine (the house page sends
`"motion": null` to unlock), so the backend scene, the ground-truth table and the 3D view agree. The Motion
control then offers only Fall and `M` does nothing. WiFi data: 1 fallen person plays the real WiFall fall
recordings (`1p_fall`, test split). For 2 or 3 fallen people no real recording exists, so the engine sends
flagged synthetic CSI and the page shows the red "synthetic CSI" warning (the decision then rests on the
radars). If the running engine is older than the page (no `motion_lock` in its status), the page shows a toast
asking for a restart and meanwhile sends `set_motion fall` itself whenever people are not fallen.

Choosing a scene by hand (preset, people +/−, motion, cat, fan, clear) stops auto-play first, in both demos;
otherwise auto-play's next step replaced the choice a few seconds later.

**Rescuer and drone** (only these two move): the arrow keys move whichever one you control, relative to the
camera (`Shift` = faster). `F` launches the drone (control passes to it) or lands it beside the rescuer
(control passes back). `C` switches control rescuer ↔ drone; it needs the drone in the air. A click on the pile
sends the controlled one there. The drone hovers 6 m above the rubble with a dashed plumb line and footprint
ring; View → follow chases whichever you control. **Neither is a sensor**: this system has no drone data and the
rescuer carries no sensor, so they never change a detection (their labels say so). In this demo `+` / `−` add
or remove a trapped person; pet and fan use the buttons.

Honesty notes shown on the page: the WiFi data is real ESP32 recordings from ordinary rooms (test split), not
through rubble; the engine's 5 × 4 m room is drawn over the pile at 2.6× scale; WiFi gives no position, so
without an LD2450 target the system pin sits at the pile centre. Not used from the Blender file: breathing
detection, 7 m range, the drone's own readings (the models were not trained on them; the backend has no drone).

Toolbar: View (site → follow → top → low → outside, `V`), X-ray (`G`), Drone (`F`), Control: rescuer / drone
(`C`), Waves (`W`), Replay collapse (`I`), Full screen (`Enter`).

## The house scene (House intrusion demo)

Ported from the team's latest version (`blender_source/wifi_intrusion_sim/source_scripts/`, Dec 16 11:18): dark
theme, white faceless mannequins. The intro starts outside, flies in while the roof lifts, and shows the whole
house; 2.5 s later the walls facing the camera turn see-through and the inner walls glass-like (a light outline
keeps the monitored room's shape). What moves comes from the backend:

| In the scene | Comes from |
|---|---|
| People (white mannequins): number, positions, pose (walking / standing / sitting, on the sofa if close / fallen) | `sim/truth` (ground truth) |
| Cat (the team's cat model: walks, sits, tail) | `sim/truth` cat |
| Fan (spins and oscillates) | `sim/truth` fan |
| Purple boxes | LD2450 tracks |
| Teal arc, teal coverage pulse | LD2410C distance / detection |
| Blue link between router and ESP32 | ripples with `csi.activity`: the measured variation of the received CSI over the last second |
| Blue waves, echoes, dashed reflection paths | illustration only: drawn while CSI arrives, echoes at ground-truth bodies |
| Floor colour (amber confirming, red intrusion), green markers, SYSTEM label | `detect/result`: the models + fusion decision only |

WiFi gives no position, so without an LD2450 track the green marker sits at the room centre. Not used from the
Blender file: its demo rules (made-up WiFi / radar probabilities), dragging or steering people (WASD), jump,
"Next room people" (`T`: made-up through-wall readings; the engine has no such scene).
The radars are drawn side by side at the centre of the near wall, where the engine models them.

Toolbar: View (whole house → room → top → front → follow, `V`), Roof on (`E` or `G`), Waves (`W`), Replay intro
(`I`), Full screen (`Enter`).

## Controls (both scenes)

Mouse orbit (left drag), pan (right drag), zoom (wheel). In full screen a control bar, the status, the ground
truth vs system table and the latest events are drawn over the scene. Where the browser blocks real full screen
(embedded browsers), the view fills the window instead.

Keyboard (house demo): `1`–`8` presets, `↑`/`↓` add or remove a person, `M` motion, `C` cat, `F` fan, `X` clear,
`Space` pause, `A` auto-play, `Enter` full screen, `V` camera, `G` / `E` x-ray or roof on,
`W` waves, `I` replay the intro, `?` help.
Rescue demo differences: arrow keys move the rescuer / drone, `C` switches control, `F` drone take off / land,
`+` / `−` add or remove a trapped person, `M` is off (motion locked to fall); cat and fan via the buttons.

If WebGL is not available, the page falls back to the 2D top-down room (`static/room.js`).

## Run (PowerShell, from the repo root)

Easiest: `.\start.cmd` (starts everything). Or, with the broker, engine and inference service running:

```powershell
.\.venv\Scripts\python.exe -m uvicorn --app-dir dashboard server:app --port 8000
```

Open http://localhost:8000. Environment variables: `MQTT_HOST` / `MQTT_PORT` (broker), `CONFIG_PATH`
(default `simulation/config.json`), `DATA_DIR` (uploads go to `DATA_DIR/uploads`), `REPORTS_DIR`.

## How it works

`server.py` subscribes to all topics, keeps the latest message of each, derives the event log and the
live agreement counters, and pushes a snapshot to the browser 10 times a second (Server-Sent Events,
`/api/stream`). Buttons call `/api/cmd`, which publishes on `sim/control`.

The agreement counters compare each decision with the ground truth at that moment. They skip the first
3 s after each scene change (the model looks at the last 2 s), and windows overlap, so they are a demo
check, not test results. Test results are on the Model results tab.

## Files

| File | What it does |
|---|---|
| `server.py` | FastAPI + MQTT: state, event log, counters, SSE stream, commands, CSV upload, results tables |
| `static/index.html`, `app.css`, `app.js` | the page |
| `static/rescue3d.js`, `static/models/animals/` | 3D rescue scene (default) and the fox model used as the cat (`new Rescue3D(div, config)`, `update`, `setLayer`, `cycleView`, `toggleXray`, `toggleDrone`, `switchControl`, `setMoveKeys`, `toggleWaves`, `replayIntro`) |
| `static/house3d.js` | 3D house scene (`new House3D(div, config)`, same interface with `toggleHouse` instead of `toggleXray`) |
| `static/room.js` | 2D top-down room, used only when WebGL is not available |
| `static/vendor/three/` | three.js 0.187.0 (MIT licence, from the npm registry, checksum verified); only the files used |
| `blender_source/` | the team's Blender files: `wifi_rescue_sim/` + `animals/` (rescue scene) and `wifi_intrusion_sim/` (house scene); reference only |
| `legacy/unified_wifi_radar_human_presence_dashboard.html` | the team's original page (in-browser random simulation), kept for reference only |

Device positions are in `simulation/config.json` → `room.layout_m`. Radar positions match the engine;
router / ESP32 positions are illustrative.
