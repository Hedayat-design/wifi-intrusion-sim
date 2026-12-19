# WiFi Intrusion Simulation: Key Guide

Interactive 3D simulation of the project **"Multi-parameter human intrusion detection using WiFi CSI + mmWave radar"**.
All numbers on screen are **DEMO DATA: not real results.** They come from the demo rules in `LIVE_VIEW_SPEC.md` (section 8).

## How to open it (any Windows PC with Blender 4.2 or newer)

1. Copy the whole `wifi_intrusion_sim` folder to the PC.
2. Double-click **`START_SIMULATION.bat`**. It finds Blender and opens the file with its script allowed to run.
   - Or open `WiFi_Intrusion_Sim.blend` yourself. If Blender says *"Automatic execution of Python scripts is disabled"*,
     click **Allow Execution**.
   - If nothing starts, go to the **Scripting** tab, choose `wifi_sim_runtime.py` and press **Run Script**.
3. The simulation starts on its own. The camera begins outside the house and flies into the monitored room.
4. **Keep the mouse over the 3D view** while using the keys.

## Keyboard

| Key | What it does |
|---|---|
| **P** | Start / stop the simulation |
| **I** | Replay the intro (outside the house, then into the room) |
| **E** | Toggle house view (roof on) / room view |
| **V** | Camera: whole house → room → top-down → front → follow |
| **Enter** | Skip the intro |
| **1** | Preset: empty room |
| **2** | Preset: 1 person walking |
| **3** | Preset: 2 people |
| **4** | Preset: 3 people |
| **5** | Preset: person sitting still |
| **6** | Preset: fan only |
| **7** | Preset: cat only |
| **8** | Preset: person + cat |
| **+ / -** | Add / remove a person (0 to 3) |
| **Tab** | Switch who you control: Auto â†’ Person 1 â†’ Person 2 â†’ Person 3 â†’ Cat |
| **W A S D** or arrows | Move the person or cat you control (relative to the camera) |
| **Shift** (hold) | Run |
| **G** | Walk (the person wanders by themselves) |
| **H** | Stand still |
| **B** | Sit (on the sofa or armchair if one is close, otherwise on the floor) |
| **J** | Jump |
| **X** | Fall |
| **C** | Cat on / off |
| **F** | Fan on / off |
| **Space** | Pause / resume |
| **, / .** | Slower / faster (0.5Ã—, 1Ã—, 2Ã—) |
| **O** | Auto-play demo (runs every scenario with captions) |
| **R** | Reset (empty room, counters back to zero) |
| **Q** | Show / hide the WiFi waves |
| **T** | People working in the next room (WiFi senses them through the wall) |
| **K** | Show / hide the key guide on screen |
| **Esc** | Stop the simulation |

Motion keys (G H B J X) change **the person you control**. When control is **Auto**, they change **everyone**.

## Mouse

| Mouse | What it does |
|---|---|
| **Left-drag** a person or the cat | Pick them up and move them |
| **Left-click** a person or the cat | Show their true position and state |
| **Right-drag** | Orbit the camera |
| **Wheel** | Zoom |
| **Middle-drag** | Blender's normal orbit |

## Button panel

Press **N** to show or hide the side panel, tab **WiFi Sim**. It has a button for every key above: start/stop,
intro, house view, camera, the 8 presets, people +/-, walk/stand/sit/jump/fall, **Cat ON/OFF**, **Fan ON/OFF**,
who you control (Auto, P1, P2, P3, Cat), pause, speed, auto-play, reset, waves and key guide.

## The cat

- When you control a person (Tab to P1, P2 or P3), **the cat walks around that person**.
- With control on Auto, the cat darts around the room and sometimes circles the nearest person.
- Tab to **Cat** to drive the cat yourself with W A S D.
- To show "person sitting, cat moving": Tab to a person, press **B** (sit) and switch the cat on with **C**.

## Walls

About 2.5 seconds after the camera arrives in the room, the walls facing the camera turn see-through, and the far
walls stay solid. Inner walls between rooms turn glass-like, so every room of the house can be seen. When you orbit
(right-drag), the see-through side follows the camera. Press **V** for a close room view, **E** for the roof back on.

## Next room (through-wall WiFi)

Press **T** (or the **Next room people** button). Two people appear working at desks in the room next door, behind the
shared wall, which turns half see-through so you can see them. WiFi waves pass through the wall: blue echo rings and
dashed rays (router â†’ person â†’ ESP32) reach them, and the readout shows "Next room (through wall): WiFi p, ~2 people".
The mmWave radars stop at the wall, so the people next door are not counted as intruders in the monitored room.

## What is on screen

- **Room**: Wi-Fi router (AP) and ESP32 CSI receiver (blue), LD2410C radar (teal cone) and LD2450 radar (purple cone)
  on the near wall, pedestal fan, people (coral mannequins, no faces) and the cat (amber).
- **WiFi**: blue waves from the router, echo rings where they hit a body, the routerâ†’ESP32 link that ripples
  more as motion grows, and dashed multipath rays (router â†’ body â†’ ESP32).
- **LD2450**: purple track boxes at each detected target (the cat's box flickers). **LD2410C**: distance arc.
- **Status banner**: Room clear (green) / Confirming presence (amber) / INTRUSION (red). The floor is tinted the same way.
- **Ground truth vs system output**: presence, people count, motion, confidence, with OK / X per row and running counters.
- **Sensor inputs**: WiFi probability and count, LD2410C detect + distance, LD2450 tracks, noise sources ignored (fan, cat)
  and the live fusion line `0.4 Ã— WiFi + 0.3 Ã— LD2410C + 0.3 Ã— (LD2450 â‰¥ 1)`.
- **Event log**: scenario changes, intrusion started / cleared, count changes, "Ignored: â€¦" messages.

## Detection rules used (demo)

- Confidence = 0.4 Ã— WiFi presence probability + 0.3 Ã— LD2410C + 0.3 Ã— (LD2450 has at least one track).
- Presence when confidence â‰¥ 0.6. **Intrusion** after 2 windows (seconds) in a row.
- Count = WiFi count. It is replaced by the LD2450 track count only when that count has been the same for 3 windows,
  is within 1 of the WiFi count, and is at least 1. Count 0 means presence is false.
- WiFi undercounts 3 people as 2. A fan fools WiFi but the radars see nobody, so there is no alarm.

These rates are assumptions for the demo. They are not measured results.

