# Wi-Fi Rescue Radar: Key Guide

Interactive 3D simulation: a college building collapses, people are trapped under the rubble, and a rescuer
with a **Wi-Fi sensing device** finds the people who are still alive (they move or breathe) through the concrete.
All numbers on screen are **DEMO DATA: not real results.** Range (7 m) and timings are assumptions.

## How to open it (any Windows PC with Blender 4.4 or newer)

1. Unzip and copy the whole `wifi_rescue_sim` folder to the PC.
2. Double-click **`START_SIMULATION.bat`**. It finds Blender and opens the file with its script allowed to run.
   - Or open `WiFi_Rescue_Sim.blend` yourself. If Blender says *"Automatic execution of Python scripts is disabled"*,
     click **Allow Execution**.
   - If nothing starts, go to the **Scripting** tab, choose `wifi_rescue_runtime.py` and press **Run Script**.
3. It starts by itself: outside view of the standing college block, the earthquake and collapse, then the camera
   flies down to the rubble. While the camera flies down, the rubble on the camera's side fades to see-through (x-ray).
4. **Keep the mouse over the 3D view** while using the keys.

## Keyboard

| Key | What it does |
|---|---|
| **P** | Start / stop the simulation |
| **I** | Replay the intro (standing building → collapse → rubble) |
| **Enter** | Skip the intro |
| **E** | Outside view (whole campus) / back to the rubble |
| **V** | Camera: whole site → follow rescuer → top-down → low side view |
| **W A S D** or arrows | Walk the rescuer (relative to the camera). He climbs over the rubble |
| **Shift** (hold) | Run |
| **Left-click** | Walk the rescuer to that spot |
| **1** | Scenario: 3 trapped (one moving, one breathing only, one with no life signs) |
| **2** | Scenario: 1 person, breathing only |
| **3** | Scenario: nobody trapped |
| **4** | Scenario: 2 alive |
| **5** | Scenario: no life signs only |
| **6** | Scenario: debris shifting (noise test) |
| **Tab** | Pick a spot (victim 1 → 2 → 3) |
| **L** | Change who is at that spot: moving → breathing only → no life signs → nobody |
| **Z** | Drone: launch / land. It rises 6 m and scans the pile with Wi-Fi from above (lands beside the rescuer) |
| **C** | Switch what W A S D moves: rescuer ↔ drone (left-click also sends the one you control) |
| **F** | Rescue: dig out the confirmed survivor near you (within 3 m) and carry them to the safe zone |
| **T** | Drop a piece of debris near the rescuer (noise) |
| **Y** | Rubble keeps settling on / off (a debris burst every 5 s) |
| **X** | X-ray: see-through rubble on / off |
| **Q** | Show / hide the Wi-Fi waves |
| **O** | Auto demo: the rescuer scans the pile, stands still at each spot, confirms and rescues by himself |
| **Space** | Pause / resume |
| **, / .** | Slower / faster (0.5×, 1×, 2×) |
| **R** | Reset (same scenario, rescuer back at the start) |
| **K** | Show / hide the key guide on screen |
| **Esc** | Stop the simulation |

## Mouse

| Mouse | What it does |
|---|---|
| **Left-click** on the rubble | Walk there. Clicking on a trapped person (x-ray on) also shows who is really there |
| **Right-drag** | Orbit the camera |
| **Wheel** | Zoom |

## Button panel

Press **N** to show or hide the side panel, tab **Rescue Sim**. It has a button for everything above, plus a row per
spot (**Moving / Breathing / No life / Empty**) so you can set each trapped person directly.

## The drone

- Press **Z** to launch. WASD now flies the drone (Shift = faster); press **C** to walk the rescuer again while the
  drone keeps hovering where you left it, then **C** again to fly it.
- From 6 m up it covers about **8 m around** the spot below it (dashed ring on the pile).
- Like the hand-held device, it reads breathing only while it **hovers still**. The panel shows "hovering 6 m (good)".
- Whichever sensor (rescuer or drone) has the stronger signal on a person does the reading; the log says "by drone"
  when the drone confirmed someone. Rescue (F) is still done by the rescuer on foot.

## How the device decides (demo rules)

- The device senses up to **7 m** through rubble. Signal strength falls with distance.
- **Moving person**: motion is seen at once. Confirmed alive after a few seconds in range.
- **Breathing only**: the rescuer must **stand still**. After 3 still seconds it reads the breathing rhythm
  (about 14 to 18 breaths a minute) and then confirms. Walking resets the reading ("hold still").
- **No life signs**: no motion and no breathing, so the device filters it out like the rubble itself. It never says
  "alive" there. The table shows "no life signs" once that spot has been scanned.
- **Debris falling**: one strong motion burst with no breathing rhythm, so it is **ignored** (no false alarm).
- Status: **Scanning** (blue) → **Possible life sign** (amber ring on the pile) → **LIVING PERSON CONFIRMED**
  (green pin with the estimated position, ± error that shrinks as you get closer).

## What is on screen

- **Left**: status banner, device readout (signal through rubble, motion energy, breathing rate, rescuer still or
  moving, noise ignored), **ground truth vs device** table with OK / X per spot, counts of people confirmed and
  rescued, false alarms, and an event log.
- **3D**: blue Wi-Fi waves from the device, a dashed 7 m range ring on the pile, dashed beams to each body in range,
  green echo rings from living bodies (grey from a body with no life signs, sand-coloured from debris), amber and
  green location rings with pins, the safe zone with stretchers and an ambulance.
- White faceless mannequins are the trapped people; the rescuer wears a blue helmet and vest.

These rates are assumptions for the demo. They are not measured results.
