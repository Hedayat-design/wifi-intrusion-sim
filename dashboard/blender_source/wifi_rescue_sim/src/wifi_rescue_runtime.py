# Wi-Fi Rescue Radar - interactive Blender simulation runtime
# A college block collapses; a rescuer walks over the rubble with a Wi-Fi sensing device
# that finds people who are still alive (motion and breathing) under the debris.
# DEMO / SIMULATED data only. This text block is registered on file load. If Blender blocked it,
# click "Allow Execution" (or open the Scripting tab and press Run Script).

bl_info = {
    "name": "WiFi Rescue Sim (runtime)",
    "author": "Project team",
    "version": (1, 0, 0),
    "blender": (4, 2, 0),
    "category": "3D View",
}

import bpy
import blf
import gpu
import json
import math
import random
import os
from gpu_extras.batch import batch_for_shader
from mathutils import Vector, Euler
from bpy_extras import view3d_utils

# ---------------------------------------------------------------------------
# CONFIG: demo assumptions. NOT measured results.
# ---------------------------------------------------------------------------
CFG = {
    "range": 7.0,              # metres the device can sense through rubble
    "drone_range": 10.0,       # drone sensor reach (it hovers 6 m up, so it covers about 8 m around)
    "drone_alt": 6.0,
    "breath_windows": 3,       # still seconds needed to read a breathing rhythm
    "possible": 0.35,          # confidence for "possible life sign"
    "confirm": 0.80,           # confidence for "living person confirmed"
    "confirm_windows": 2,
}

SITE = Vector((0.0, -0.3, 0.0))
SAFE = (11.5, -6.6)
STRETCHERS = [(SAFE[0] - 0.2 + i * 0.95, SAFE[1] - 0.2) for i in range(3)]
START = (-10.5, -7.5)
WALK_AREA = (-12.0, 12.5, -9.0, 8.0)
VICTIM_DEF = [
    {"id": "V1", "pos": (-4.4, -0.2), "yaw": 0.35, "bpm": 18},
    {"id": "V2", "pos": (1.6, 2.6), "yaw": 1.75, "bpm": 14},
    {"id": "V3", "pos": (4.6, -0.6), "yaw": -0.55, "bpm": 16},
]
LIFE = ["moving", "breathing", "none", "absent"]
LIFE_NAME = {"moving": "alive, moving", "breathing": "alive, breathing only", "none": "no life signs",
             "absent": "not there"}

PRESETS = [
    ("three", "3 trapped (mixed)"), ("one_breath", "1 person, breathing only"), ("empty", "Nobody trapped"),
    ("two_alive", "2 alive"), ("no_life", "No life signs only"), ("debris", "Debris shifting (noise)"),
]
PRESET_NAME = dict(PRESETS)
PRESET_STATES = {
    "three": ["moving", "breathing", "none"],
    "one_breath": ["absent", "breathing", "absent"],
    "empty": ["absent", "absent", "absent"],
    "two_alive": ["moving", "breathing", "absent"],
    "no_life": ["absent", "absent", "none"],
    "debris": ["absent", "absent", "absent"],
}
CAPTIONS = {
    "three": "Three people trapped: one moving, one only breathing, one with no life signs.",
    "one_breath": "One person who can't move: stand still near them so the device reads their breathing.",
    "empty": "Nobody under the rubble: the device should stay calm (no false alarm).",
    "two_alive": "Two survivors: walk the pile and confirm both, then rescue them with F.",
    "no_life": "No life signs: Wi-Fi sees no motion and no breathing, so it never says 'alive'.",
    "debris": "Rubble keeps settling: single motion bursts with no breathing rhythm are ignored.",
    "custom": "Custom scene: you changed who is trapped.",
}
# auto demo: rescuer patrol points (x, y, seconds to stand still)
PATROL = [(-9.0, -6.5, 0), (-6.4, -4.6, 0), (-4.8, -2.4, 6), (-1.6, -0.6, 0), (0.6, 0.6, 7),
          (3.0, -0.4, 0), (4.0, -2.6, 6), (7.5, -4.5, 0), (9.5, -6.2, 2)]

VIEWS = {
    "site": {"loc": (2.2, -2.4, 0.6), "dist": 27.0, "yaw": 20.0, "tilt": 55.0},
    "top": {"loc": (0.5, -0.5, 0.0), "dist": 24.0, "yaw": 0.0, "tilt": 0.0},
    "follow": {"loc": (0.0, 0.0, 0.8), "dist": 11.5, "yaw": 24.0, "tilt": 56.0},
    "low": {"loc": (0.0, 0.0, 0.8), "dist": 14.0, "yaw": -30.0, "tilt": 72.0},
    "exterior": {"loc": (0.0, 0.0, 3.0), "dist": 44.0, "yaw": -34.0, "tilt": 66.0},
}
VIEW_ORDER = ["site", "follow", "top", "low"]
VIEW_NAME = {"site": "whole site", "follow": "follow rescuer", "top": "top-down", "low": "low side view"}

COL = {
    "wifi": (0.216, 0.541, 0.867), "person": (0.93, 0.95, 0.98), "rescuer": (0.18, 0.50, 0.84),
    "green": (0.20, 0.72, 0.38), "amber": (0.92, 0.62, 0.12), "red": (0.86, 0.20, 0.18),
    "grey": (0.55, 0.58, 0.63), "debris": (0.80, 0.70, 0.55),
}


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
class Victim:
    def __init__(self, i, d):
        self.idx = i
        self.vid = d["id"]
        self.x, self.y = d["pos"]
        self.yaw = d["yaw"]
        self.bpm = d["bpm"]
        self.life = "absent"
        self.phase = random.random() * 6.0
        self.pose = {}
        self.rescue_t = -1.0       # >= 0 while being carried out
        self.rescued = False
        self.slot = 0
        self.reset_det()

    def reset_det(self):
        self.conf = 0.0
        self.breath_acc = 0.0
        self.streak = 0
        self.confirmed = False
        self.possible = False
        self.seen = False
        self.dmin = 99.0
        self.err_dir = random.uniform(0, 2 * math.pi)
        self.bpm_read = 0
        self.motion = 0.0
        self.scanned = 0           # seconds this spot was in range while the rescuer stood still

    def center(self):
        a = self.yaw
        return Vector((self.x + math.sin(a) * 0.9, self.y - math.cos(a) * 0.9, 0.2))

    def alive(self):
        return self.life in ("moving", "breathing")

    def present(self):
        return self.life != "absent"


class Rescuer:
    def __init__(self):
        self.x, self.y = START
        self.z = 0.0
        self.yaw = math.radians(-40)
        self.speed = 0.0
        self.phase = 0.0
        self.pose = {}
        self.target = None
        self.still_t = 0.0


class Drone:
    def __init__(self):
        self.x, self.y = START[0] + 0.6, START[1] - 0.4
        self.z = 0.0
        self.yaw = 0.0
        self.flying = False
        self.speed = 0.0
        self.still_t = 0.0
        self.target = None
        self.spin = 0.0


class SimState:
    def __init__(self):
        self.running = False
        self.victims = [Victim(i, d) for i, d in enumerate(VICTIM_DEF)]
        self.rs = Rescuer()
        self.drone = Drone()
        self.ctrl = "rescuer"      # who WASD moves: "rescuer" or "drone"
        self.paused = False
        self.speed = 1.0
        self.t = 0.0
        self.win_acc = 0.0
        self.preset = "three"
        self.sel = 0
        self.keys = set()
        self.run_key = False
        self.autoplay = False
        self.ap_i = 0
        self.ap_wait = 0.0
        self.show_keys = False
        self.show_waves = True
        self.xray = True
        self.view = "site"
        self.interior = False
        self.tween = None
        self.intro_t = -1.0
        self.collapse_t = 99.0     # seconds since the collapse started (big = already collapsed)
        self.cut_k = 0.0           # 1 = outside (campus visible), 0 = at the rubble
        self.wall_k = 0.0
        self.inside_t = 0.0
        self.shake = 0.0
        self.orbit = None
        self.tooltip = None
        self.waves = []
        self.wave_acc = 0.0
        self.echoes = []
        self.debris_events = []
        self.debris_auto = False
        self.debris_acc = 0.0
        self.reset_detection()

    def reset_detection(self):
        self.det = None
        self.log = []
        self.false_alarms = 0
        self.rescued_n = 0
        for v in self.victims:
            v.reset_det()


S = SimState()
OBJ = {}
HMAP = {}


def ob(name):
    o = OBJ.get(name)
    if o is None or o.name not in bpy.data.objects:
        o = bpy.data.objects.get(name)
        OBJ[name] = o
    return o


def log(msg):
    m, s = divmod(int(S.t), 60)
    S.log.insert(0, "%02d:%02d  %s" % (m, s, msg))
    del S.log[12:]


def clamp(v, a, b):
    return a if v < a else b if v > b else v


def lerp(a, b, k):
    return a + (b - a) * k


def ease(k):
    k = clamp(k, 0.0, 1.0)
    return k * k * (3 - 2 * k)


def gauss(mu, sd):
    return random.gauss(mu, sd)


def load_hmap():
    if HMAP.get("h"):
        return
    t = bpy.data.texts.get("rescue_heightmap.json")
    if t is None:
        return
    try:
        HMAP.update(json.loads(t.as_string()))
    except Exception as e:
        print("Rescue sim: height map not readable", e)


def ground_h(x, y):
    """Height of the rubble surface at x, y (0 before the collapse)."""
    if S.collapse_t < 3.0 or not HMAP.get("h"):
        return 0.0
    fx = (x - HMAP["x0"]) / HMAP["step"]
    fy = (y - HMAP["y0"]) / HMAP["step"]
    nx, ny = HMAP["nx"], HMAP["ny"]
    i0 = int(clamp(math.floor(fx), 0, nx - 2))
    j0 = int(clamp(math.floor(fy), 0, ny - 2))
    tx, ty = clamp(fx - i0, 0, 1), clamp(fy - j0, 0, 1)
    h = HMAP["h"]
    a = h[j0 * nx + i0]
    b = h[j0 * nx + i0 + 1]
    c = h[(j0 + 1) * nx + i0]
    d = h[(j0 + 1) * nx + i0 + 1]
    return lerp(lerp(a, b, tx), lerp(c, d, tx), ty)


# ---------------------------------------------------------------------------
# Commands (keyboard and panel buttons)
# ---------------------------------------------------------------------------
def apply_preset(name, from_user=True):
    S.preset = name
    for v, st in zip(S.victims, PRESET_STATES[name]):
        v.life = st
        v.rescued = False
        v.rescue_t = -1.0
        v.reset_det()
    S.debris_auto = name == "debris"
    S.rescued_n = 0
    if from_user and S.autoplay:
        S.autoplay = False
    log("Scenario: " + PRESET_NAME[name])


def custom():
    if S.preset != "custom":
        S.preset = "custom"
    if S.autoplay:
        S.autoplay = False


def reset_rescuer():
    S.rs.x, S.rs.y = START
    S.rs.target = None
    S.rs.yaw = math.radians(-40)


def cmd(c):
    if c.startswith("preset:"):
        apply_preset(c.split(":")[1])
    elif c == "select":
        S.sel = (S.sel + 1) % len(S.victims)
        log("Selected victim %d" % (S.sel + 1))
    elif c.startswith("select:"):
        S.sel = int(c.split(":")[1])
    elif c == "life":
        v = S.victims[S.sel]
        v.life = LIFE[(LIFE.index(v.life) + 1) % len(LIFE)]
        v.rescued, v.rescue_t = False, -1.0
        v.reset_det()
        custom()
        log("Victim %d is now: %s" % (v.idx + 1, LIFE_NAME[v.life]))
    elif c.startswith("life:"):
        _, i, st = c.split(":")
        v = S.victims[int(i)]
        v.life = st
        v.rescued, v.rescue_t = False, -1.0
        v.reset_det()
        S.sel = int(i)
        custom()
        log("Victim %d is now: %s" % (v.idx + 1, LIFE_NAME[v.life]))
    elif c == "debris":
        drop_debris()
    elif c == "debris_auto":
        S.debris_auto = not S.debris_auto
        log("Settling rubble: " + ("on" if S.debris_auto else "off"))
    elif c == "rescue":
        rescue_nearest()
    elif c == "drone":
        D = S.drone
        D.flying = not D.flying
        D.target = None
        S.ctrl = "drone" if D.flying else "rescuer"
        log("Drone launched: Wi-Fi scan from above (WASD flies it, C = back to rescuer)" if D.flying
            else "Drone landing next to the rescuer")
    elif c == "control":
        if S.drone.flying:
            S.ctrl = "rescuer" if S.ctrl == "drone" else "drone"
            S.keys.clear()
            log("WASD now moves the " + S.ctrl)
        else:
            log("Launch the drone first (Z)")
    elif c == "xray":
        S.xray = not S.xray
    elif c == "waves":
        S.show_waves = not S.show_waves
    elif c == "keys":
        S.show_keys = not S.show_keys
    elif c == "pause":
        S.paused = not S.paused
    elif c == "slower":
        S.speed = {2.0: 1.0, 1.0: 0.5, 0.5: 0.5}.get(S.speed, 1.0)
    elif c == "faster":
        S.speed = {0.5: 1.0, 1.0: 2.0, 2.0: 2.0}.get(S.speed, 1.0)
    elif c.startswith("speed:"):
        S.speed = float(c.split(":")[1])
    elif c == "autoplay":
        S.autoplay = not S.autoplay
        if S.autoplay:
            S.ctrl = "rescuer"
            if S.collapse_t < 6.0 or S.cut_k > 0.5:
                skip_intro()
            S.ap_i, S.ap_wait = 0, 0.0
            reset_rescuer()
            if not any(v.alive() and not v.rescued for v in S.victims):
                apply_preset("three", from_user=False)
            log("Auto demo started")
        else:
            S.rs.target = None
            log("Auto demo stopped")
    elif c == "reset":
        S.autoplay = False
        S.t = 0.0
        S.reset_detection()
        apply_preset(S.preset if S.preset in PRESET_STATES else "three", from_user=False)
        reset_rescuer()
        S.drone.flying, S.ctrl = False, "rescuer"
        log("Reset")
    elif c == "intro":
        start_intro()
    elif c == "skipintro":
        skip_intro()
    elif c == "exterior":
        if S.cut_k > 0.5 or (S.tween and S.tween.get("cut1", 0) > 0.5):
            S.view = "site"
            start_tween(VIEWS["site"], 2.5, cut=0.0)
        else:
            start_tween(VIEWS["exterior"], 2.5, cut=1.0)
    elif c == "view":
        i = VIEW_ORDER.index(S.view) if S.view in VIEW_ORDER else -1
        S.view = VIEW_ORDER[(i + 1) % len(VIEW_ORDER)]
        dst = dict(VIEWS[S.view])
        if S.view in ("follow", "low"):
            dst["loc"] = follow_pos()
        start_tween(dst, 1.2, cut=0.0)
        log("Camera: " + VIEW_NAME[S.view])
    elif c.startswith("viewto:"):
        S.view = c.split(":")[1]
        dst = dict(VIEWS[S.view])
        if S.view in ("follow", "low"):
            dst["loc"] = follow_pos()
        start_tween(dst, 1.2, cut=0.0)


def drop_debris(x=None, y=None):
    if x is None:
        # somewhere near the rescuer, on the pile
        a = random.uniform(0, 2 * math.pi)
        r = random.uniform(1.5, 4.5)
        x = clamp(S.rs.x + math.cos(a) * r, -7.5, 7.5)
        y = clamp(S.rs.y + math.sin(a) * r, -4.8, 4.8)
    S.debris_events.append({"x": x, "y": y, "t": 0.0, "z0": ground_h(x, y) + 2.6, "reported": False,
                            "n": len(S.debris_events) % 4})
    S.debris_events = S.debris_events[-4:]


def rescue_nearest():
    best, bd = None, 3.2
    for v in S.victims:
        if v.present() and not v.rescued and v.rescue_t < 0:
            d = math.hypot(v.center().x - S.rs.x, v.center().y - S.rs.y)
            if d < bd:
                best, bd = v, d
    if best is None:
        log("Rescue: nobody within 3 m. Walk closer.")
        return False
    if not best.confirmed:
        log("Rescue: no life confirmed here yet. Scan first.")
        return False
    best.rescue_t = 0.0
    best.slot = S.rescued_n % 3
    S.rescued_n += 1
    log("Digging out victim %d (alive)" % (best.idx + 1))
    return True


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
def device_pos():
    r = S.rs
    return Vector((r.x - math.sin(r.yaw) * 0.42, r.y + math.cos(r.yaw) * 0.42, r.z + 1.15))


def view_axes():
    rv3d = RUNTIME.get("rv3d")
    if rv3d is None:
        return Vector((0, 1, 0)), Vector((1, 0, 0))
    q = rv3d.view_rotation
    fwd = q @ Vector((0, 0, -1))
    fwd.z = 0
    if fwd.length < 1e-3:
        fwd = q @ Vector((0, 1, 0))
        fwd.z = 0
    fwd.normalize()
    right = Vector((fwd.y, -fwd.x, 0))
    return fwd, right


def key_vector():
    k = S.keys
    f = (1 if ({"W", "UP_ARROW"} & k) else 0) - (1 if ({"S", "DOWN_ARROW"} & k) else 0)
    r = (1 if ({"D", "RIGHT_ARROW"} & k) else 0) - (1 if ({"A", "LEFT_ARROW"} & k) else 0)
    if f == 0 and r == 0:
        return None
    fwd, right = view_axes()
    v = fwd * f + right * r
    v.normalize()
    return v


def turn(a, b, k):
    d = (b - a + math.pi) % (2 * math.pi) - math.pi
    return a + d * min(1.0, k)


def follow_pos():
    if S.ctrl == "drone" and S.drone.flying:
        return (S.drone.x, S.drone.y, S.drone.z - 2.0)
    return (S.rs.x, S.rs.y, S.rs.z + 0.8)


def drone_pos():
    return Vector((S.drone.x, S.drone.y, S.drone.z))


def drone_still():
    D = S.drone
    return D.flying and D.speed < 0.1 and D.still_t > 0.8 and D.z > ground_h(D.x, D.y) + CFG["drone_alt"] - 0.5


def step_drone(dt):
    D = S.drone
    r = S.rs
    if not D.flying:
        # parked beside the rescuer (flies back there when landing)
        k = min(1.0, dt * 2.0)
        D.x = lerp(D.x, r.x + 0.6, k)
        D.y = lerp(D.y, r.y - 0.4, k)
        D.z = lerp(D.z, ground_h(D.x, D.y), k)
        D.speed, D.still_t = 0.0, 0.0
        return
    kv = key_vector() if S.ctrl == "drone" else None
    moved = False
    if kv is not None:
        D.target = None
        spd = 6.0 if S.run_key else 3.5
        D.x = clamp(D.x + kv.x * spd * dt, WALK_AREA[0] - 3, WALK_AREA[1] + 3)
        D.y = clamp(D.y + kv.y * spd * dt, WALK_AREA[2] - 3, WALK_AREA[3] + 3)
        D.yaw = turn(D.yaw, math.atan2(-kv.x, kv.y), dt * 6)
        D.speed, moved = spd, True
    elif D.target is not None:
        dx, dy = D.target[0] - D.x, D.target[1] - D.y
        d = math.hypot(dx, dy)
        if d < 0.1:
            D.target = None
        else:
            st = min(d, 3.5 * dt)
            D.x += dx / d * st
            D.y += dy / d * st
            D.yaw = turn(D.yaw, math.atan2(-dx, dy), dt * 6)
            D.speed, moved = 3.5, True
    if moved:
        D.still_t = 0.0
    else:
        D.speed = 0.0
        D.still_t += dt
    D.z = lerp(D.z, ground_h(D.x, D.y) + CFG["drone_alt"], min(1.0, dt * 1.5))


def step_rescuer(dt):
    r = S.rs
    kv = key_vector() if S.ctrl == "rescuer" else None
    moved = False
    if kv is not None:
        if S.autoplay:
            S.autoplay = False
            log("Auto demo stopped (you took control)")
        r.target = None
        slope = 1.0 / (1.0 + 2.0 * abs(ground_h(r.x + kv.x * 0.3, r.y + kv.y * 0.3) - r.z))
        spd = (2.6 if S.run_key else 1.4) * max(0.45, slope)
        r.x = clamp(r.x + kv.x * spd * dt, WALK_AREA[0], WALK_AREA[1])
        r.y = clamp(r.y + kv.y * spd * dt, WALK_AREA[2], WALK_AREA[3])
        r.yaw = turn(r.yaw, math.atan2(-kv.x, kv.y), dt * 10)
        r.speed = spd
        moved = True
    elif r.target is not None:
        dx, dy = r.target[0] - r.x, r.target[1] - r.y
        d = math.hypot(dx, dy)
        if d < 0.08:
            r.target = None
            r.speed = 0.0
        else:
            spd = 1.3
            st = min(d, spd * dt)
            r.x += dx / d * st
            r.y += dy / d * st
            r.yaw = turn(r.yaw, math.atan2(-dx, dy), dt * 6)
            r.speed = spd
            moved = True
    if not moved:
        r.speed = 0.0
        r.still_t += dt
    else:
        r.still_t = 0.0
    r.z = lerp(r.z, ground_h(r.x, r.y), min(1.0, dt * 8))


def step_autoplay(dt):
    if not S.autoplay:
        return
    r = S.rs
    if S.ap_i >= len(PATROL):
        # rescue whatever was confirmed, then stop
        pend = [v for v in S.victims if v.confirmed and not v.rescued and v.rescue_t < 0]
        if pend:
            v = pend[0]
            c = v.center()
            if math.hypot(c.x - r.x, c.y - r.y) > 2.0:
                if r.target is None:
                    r.target = (c.x - 1.2, c.y - 1.2)
            else:
                r.target = None
                rescue_nearest()
            return
        if not any(v.rescue_t >= 0 and not v.rescued for v in S.victims):
            S.autoplay = False
            r.target = (START[0] + 2, START[1] + 1)
            log("Auto demo finished")
        return
    px, py, wait = PATROL[S.ap_i]
    if r.target is None and math.hypot(px - r.x, py - r.y) > 0.1:
        r.target = (px, py)
    if r.target is None:
        S.ap_wait += dt
        # stand still longer while something is still being confirmed nearby
        busy = any(v.possible and not v.confirmed for v in S.victims)
        if S.ap_wait >= wait and not (busy and S.ap_wait < wait + 6):
            S.ap_i += 1
            S.ap_wait = 0.0


def step_debris(dt):
    if S.debris_auto and S.interior:
        S.debris_acc += dt
        if S.debris_acc > 5.0:
            S.debris_acc = 0.0
            drop_debris()
    for e in S.debris_events:
        e["t"] += dt
    S.debris_events = [e for e in S.debris_events if e["t"] < 4.0]


def step_rescues(dt):
    for v in S.victims:
        if v.rescue_t >= 0 and not v.rescued:
            v.rescue_t += dt
            if v.rescue_t >= 5.0:
                v.rescued = True
                log("Victim %d rescued alive -> safe zone" % (v.idx + 1))


def run_window():
    """One detection window (1 s): what the Wi-Fi device reports."""
    dev = device_pos()
    r = S.rs
    still = r.speed < 0.1 and r.still_t > 0.5
    rng = CFG["range"]
    best_sig = 0.0
    motion_e = 0.0
    breath_read = None
    reading = 0.0
    nearest = None
    events = []
    sensors = [(dev, still, rng, "")]
    if S.drone.flying:
        sensors.append((drone_pos(), drone_still(), CFG["drone_range"], " by drone"))
    any_still = any(sn[1] for sn in sensors)
    for v in S.victims:
        if not v.present() or v.rescued or v.rescue_t >= 0:
            continue
        # the sensor with the strongest signal on this person does the reading
        best = None
        for spos, sstill, srng, sby in sensors:
            dd = (v.center() - spos).length
            sn = clamp(1.0 - dd / srng, 0.0, 1.0)
            if best is None or sn > best[1]:
                best = (dd, sn, sstill, sby)
        d, snr, still, by = best
        best_sig = max(best_sig, snr)
        if snr <= 0.03:
            if not v.confirmed:
                v.conf = max(0.0, v.conf - 0.04)
                v.streak = 0
            continue
        if still:
            v.scanned += 1
        if v.life == "moving":
            v.motion = 0.45 + 0.5 * snr + gauss(0, 0.04)
            motion_e = max(motion_e, v.motion)
            v.conf = min(1.0, v.conf + 0.18 + 0.32 * snr)
            v.seen = True
        elif v.life == "breathing":
            v.motion = 0.05 * snr
            if still and snr > 0.12:
                v.breath_acc += 1
                reading = max(reading, v.breath_acc / CFG["breath_windows"])
                if v.breath_acc >= CFG["breath_windows"]:
                    v.bpm_read = int(round(v.bpm + gauss(0, 0.8)))
                    breath_read = (v.idx, v.bpm_read)
                    v.conf = min(1.0, v.conf + 0.22 + 0.28 * snr)
                    v.seen = True
                elif v.breath_acc >= 1:
                    v.conf = min(CFG["possible"] + 0.05, v.conf + 0.15)
            else:
                v.breath_acc = max(0.0, v.breath_acc - 1.0)
        else:
            # no motion, no breathing: static reflections are filtered out like the rubble itself
            v.motion = 0.0
        if v.seen:
            v.dmin = min(v.dmin, d)
        v.possible = v.conf >= CFG["possible"]
        if v.conf >= CFG["confirm"]:
            v.streak += 1
        else:
            v.streak = 0
        if not v.confirmed and v.streak >= CFG["confirm_windows"]:
            v.confirmed = True
            how = "moving" if v.life == "moving" else "breathing %d/min" % v.bpm_read
            events.append("LIVING PERSON CONFIRMED (%s)%s, %.1f m away" % (how, by, d))
            if not v.alive():
                S.false_alarms += 1
        if v.possible and (nearest is None or d < nearest[1]):
            nearest = (v, d)
    # debris bursts: strong but single, no rhythm -> ignored
    ignored = []
    for e in S.debris_events:
        if e["t"] < 1.6:
            d = min((Vector((e["x"], e["y"], 1.0)) - sp).length for sp, _, _, _ in sensors)
            if d < rng:
                motion_e = max(motion_e, 0.6 * (1 - d / rng) + 0.3)
                if not e["reported"] and e["t"] > 0.8:
                    e["reported"] = True
                    ignored.append("debris shift")
                    log("Ignored: debris shifted (one burst, no breathing rhythm)")
    for ev in events:
        log(ev)
    conf_any = [v for v in S.victims if v.confirmed and not v.rescued and v.rescue_t < 0]
    poss = [v for v in S.victims if v.possible and not v.confirmed]
    S.det = {"signal": best_sig, "motion": clamp(motion_e, 0, 1), "breath": breath_read, "reading": reading,
             "still": any_still, "rescuer_still": sensors[0][1], "nearest": nearest, "confirmed": conf_any, "possible": poss, "ignored": ignored,
             "found": sum(1 for v in S.victims if v.confirmed),
             "alive_truth": sum(1 for v in S.victims if v.alive())}


def sim_step(dt):
    S.t += dt
    if 0.0 <= S.collapse_t < 50:
        S.collapse_t += dt
    if S.interior and S.tween is None:
        step_autoplay(dt)
        step_rescuer(dt)
        step_drone(dt)
    step_debris(dt)
    step_rescues(dt)
    S.win_acc += dt
    if S.win_acc >= 1.0:
        S.win_acc -= 1.0
        if S.interior:
            run_window()


# ---------------------------------------------------------------------------
# Visual update (objects)
# ---------------------------------------------------------------------------
def set_hidden(root_name, hidden):
    root = ob(root_name)
    if root is None or root.hide_viewport == hidden:
        return
    stack = [root]
    while stack:
        o = stack.pop()
        o.hide_viewport = hidden
        o.hide_render = hidden
        stack.extend(o.children)


def set_alpha(name, a, col=None):
    o = ob(name)
    if o is None:
        return
    c = col if col is not None else o.color[:3]
    o.color = (c[0], c[1], c[2], a)


ROT_JOINTS = [("spine", "_spine"), ("neck", "_neck"), ("shL", "_shL"), ("shR", "_shR"),
              ("elL", "_elL"), ("elR", "_elR"), ("hipL", "_hipL"), ("hipR", "_hipR"),
              ("knL", "_knL"), ("knR", "_knR")]


def apply_pose(pid, P):
    pel = ob(pid + "_pelvis")
    if pel:
        pel.location.z = P["pz"]
    for key, suffix in ROT_JOINTS:
        o = ob(pid + suffix)
        if o is not None:
            o.rotation_euler.x = P[key]
    ny = ob(pid + "_neck")
    if ny is not None:
        ny.rotation_euler.y = P.get("neck_y", 0.0)


def victim_pose(v, tnow):
    P = {"pz": 0.95, "spine": 0.0, "neck": 0.0, "neck_y": 0.0, "shL": 0.12, "shR": 0.12, "elL": 0.25,
         "elR": 0.25, "hipL": 0.0, "hipR": 0.0, "knL": -0.08, "knR": -0.25}
    if v.rescued:
        return P
    if v.life == "moving":
        s = math.sin(tnow * 2.4 + v.phase)
        P.update(shR=1.6 + 0.6 * s, elR=0.6 + 0.4 * math.sin(tnow * 4.8), shL=0.3 + 0.15 * s,
                 neck_y=0.35 * math.sin(tnow * 0.9 + v.phase), knL=-0.4 - 0.3 * max(0, s), hipL=0.3 + 0.2 * max(0, s))
    elif v.life == "breathing":
        P.update(neck_y=0.25)
    else:
        P.update(neck_y=0.55, shL=0.05, shR=0.4, elR=0.1)
    return P


def update_victim_obj(v, dt, tnow):
    pid = v.vid
    show = v.present() and S.collapse_t > 2.2
    set_hidden(pid + "_root", not show)
    if not show:
        return
    root = ob(pid + "_root")
    if v.rescue_t >= 0 or v.rescued:
        # dug out and carried to a stretcher
        k = 1.0 if v.rescued else v.rescue_t
        sx, sy = STRETCHERS[v.slot]
        up = ease(k / 1.4)
        mv = ease((k - 1.4) / 3.2)
        gz = ground_h(v.x, v.y) + 0.35
        x = lerp(v.x, sx, mv)
        y = lerp(v.y, sy + 0.9, mv)
        z = lerp(0.13, gz, up) if mv <= 0 else lerp(gz, 0.62, mv) + 0.6 * math.sin(math.pi * mv)
        root.location = (x, y, z)
        root.rotation_euler = (math.pi / 2, 0.0, lerp(v.yaw, 0.0, mv))
    else:
        root.location = (v.x, v.y, 0.13)
        root.rotation_euler = (math.pi / 2, 0.0, v.yaw)
    tgt = victim_pose(v, tnow)
    k = min(1.0, dt * 6)
    for key, val in tgt.items():
        v.pose[key] = lerp(v.pose.get(key, val), val, k)
    apply_pose(pid, v.pose)
    torso = ob(pid + "_torsoM")
    if torso:
        b = 0.0
        if v.life in ("moving", "breathing") or v.rescued:
            b = math.sin(tnow * 2 * math.pi * v.bpm / 60.0)
        torso.scale = (1.0 + 0.05 * b, 1.0 + 0.09 * b, 1.0)


def rescuer_pose(r, tnow):
    P = {"pz": 0.95, "spine": 0.05, "neck": 0.15, "neck_y": 0.0, "shL": 0.05, "shR": 1.05, "elL": 0.12,
         "elR": 0.55, "hipL": 0.0, "hipR": 0.0, "knL": -0.03, "knR": -0.03}
    if r.speed > 0.15:
        s, co = math.sin(r.phase), math.cos(r.phase)
        a = 0.5 if r.speed < 2 else 0.75
        P.update(pz=0.93 + 0.025 * abs(co), spine=0.0, hipL=a * s, hipR=-a * s,
                 knL=-0.15 - 0.85 * max(0.0, co), knR=-0.15 - 0.85 * max(0.0, -co),
                 shL=-0.45 * s, shR=1.0 + 0.05 * s, elL=0.35)
    else:
        P.update(spine=0.05 + 0.015 * math.sin(tnow * 1.7), neck_y=0.25 * math.sin(tnow * 0.6))
    return P


def update_rescuer_obj(dt, tnow):
    r = S.rs
    show = S.collapse_t > 4.5
    set_hidden("RS_root", not show)
    if not show:
        return
    if r.speed > 0.15:
        r.phase += dt * r.speed * 5.4
    tgt = rescuer_pose(r, tnow)
    k = min(1.0, dt * 12)
    for key, val in tgt.items():
        r.pose[key] = lerp(r.pose.get(key, val), val, k)
    root = ob("RS_root")
    root.location = (r.x, r.y, r.z)
    root.rotation_euler = (0.0, 0.0, r.yaw)
    apply_pose("RS", r.pose)


def update_drone_obj(dt, tnow):
    D = S.drone
    show = S.collapse_t > 4.5
    set_hidden("DRONE_root", not show)
    if not show:
        return
    root = ob("DRONE_root")
    bob = 0.06 * math.sin(tnow * 2.2) if D.flying else 0.0
    root.location = (D.x, D.y, D.z + bob)
    tilt = 0.18 if D.speed > 0.1 else 0.0
    root.rotation_euler = (lerp(root.rotation_euler.x, -tilt, min(1, dt * 4)), 0.0, D.yaw)
    air = D.z > ground_h(D.x, D.y) + 0.15
    D.spin += dt * (45.0 if (D.flying or air) else 0.0)
    for i in range(4):
        ro = ob("DRONE_rotor_%d" % i)
        if ro:
            ro.rotation_euler.z = D.spin * (1 if i % 2 else -1)


def piece_k(o):
    t = S.collapse_t - o.get("delay", 0.0)
    return clamp(t / 1.5, 0.0, 1.0)


def update_collapse(dt):
    if S.collapse_t > 4.5 and RUNTIME.get("collapse_done"):
        return
    done = S.collapse_t > 4.5
    for o in RUNTIME.get("pieces") or []:
        k = piece_k(o)
        kf = k * k              # falls with gravity
        il, cl = o["i_loc"], o["c_loc"]
        ir, cr = o["i_rot"], o["c_rot"]
        isc, csc = o["i_scl"], o["c_scl"]
        o.location = (lerp(il[0], cl[0], ease(k)), lerp(il[1], cl[1], ease(k)), lerp(il[2], cl[2], kf))
        o.rotation_euler = (lerp(ir[0], cr[0], ease(k)), lerp(ir[1], cr[1], ease(k)), lerp(ir[2], cr[2], ease(k)))
        ks = ease(clamp(k * 1.6, 0, 1)) if o.get("kind") == "debris" else ease(k)
        o.scale = (lerp(isc[0], csc[0], ks), lerp(isc[1], csc[1], ks), lerp(isc[2], csc[2], ks))
    RUNTIME["collapse_done"] = done


def set_intact():
    S.collapse_t = -1.0
    RUNTIME["collapse_done"] = False
    update_collapse(0.0)


def update_dust(dt):
    t = S.collapse_t
    for i in range(14):
        o = ob("DUST_%d" % i)
        if o is None:
            continue
        k = (t - 0.2 - i * 0.08) / 3.5
        if 0.0 < k < 1.0:
            a = (i * 2.399)
            r0 = 3.0 + (i % 5) * 1.2
            o.hide_viewport = False
            o.location = (math.cos(a) * r0 * (0.6 + 0.6 * k), math.sin(a) * r0 * 0.6 * (0.6 + 0.6 * k),
                          0.8 + 2.5 * k + (i % 3) * 0.5)
            s = 1.5 + 3.5 * ease(k) + (i % 4) * 0.4
            o.scale = (s, s, s * 0.7)
            set_alpha(o.name, 0.55 * (1 - k) ** 1.5)
        elif not o.hide_viewport:
            o.hide_viewport = True
    S.shake = max(0.0, S.shake - dt * 1.5)


def update_waves(dt, tnow):
    if not S.show_waves or not S.interior or S.collapse_t < 4.5:
        for i in range(6):
            o = ob("WAVE_%d" % i)
            if o and not o.hide_viewport:
                o.hide_viewport = True
        for i in range(8):
            o = ob("ECHO_%d" % i)
            if o and not o.hide_viewport:
                o.hide_viewport = True
        S.waves, S.echoes = [], []
        return
    S.wave_acc += dt
    if S.wave_acc > 0.8:
        S.wave_acc = 0.0
        S.wave_n = getattr(S, "wave_n", 0) + 1
        fromdrone = S.drone.flying and S.wave_n % 2 == 0
        S.waves.append({"t": 0.0, "hit": set(), "o": (drone_pos() if fromdrone else device_pos()).copy(),
                        "rng": CFG["drone_range"] if fromdrone else CFG["range"]})
        S.waves = S.waves[-6:]
    life = 3.0
    rng = CFG["range"]
    refl = []
    for v in S.victims:
        if v.present() and not v.rescued and v.rescue_t < 0:
            c = v.center()
            kind = "alive" if v.alive() else "static"
            refl.append((v.vid, c, kind))
    for e in S.debris_events:
        if e["t"] < 1.2:
            refl.append(("deb%d" % e["n"], Vector((e["x"], e["y"], ground_h(e["x"], e["y"]) + 0.3)), "debris"))
    for w in S.waves:
        w["t"] += dt
        r = w["rng"] * w["t"] / life
        for key, c, kind in refl:
            d = (c - w["o"]).length
            if key not in w["hit"] and abs(d - r) < 0.25:
                w["hit"].add(key)
                S.echoes.append({"p": c.copy(), "t": 0.0, "kind": kind})
    S.waves = [w for w in S.waves if w["t"] < life]
    S.echoes = [e for e in S.echoes if e["t"] < 1.0][-8:]
    for i in range(6):
        o = ob("WAVE_%d" % i)
        if o is None:
            continue
        if i < len(S.waves):
            w = S.waves[i]
            r = max(0.05, w["rng"] * w["t"] / life)
            o.hide_viewport = False
            o.location = w["o"]
            o.scale = (r, r, r)
            set_alpha(o.name, 0.40 * (1.0 - w["t"] / life) ** 1.3)
        elif not o.hide_viewport:
            o.hide_viewport = True
    for i in range(8):
        o = ob("ECHO_%d" % i)
        if o is None:
            continue
        if i < len(S.echoes):
            e = S.echoes[i]
            e["t"] += dt
            big = {"alive": 1.0, "static": 0.45, "debris": 0.7}[e["kind"]]
            col = {"alive": (0.45, 1.0, 0.65), "static": (0.55, 0.62, 0.72), "debris": (1.0, 0.8, 0.5)}[e["kind"]]
            r = 0.2 + 1.0 * big * e["t"]
            o.hide_viewport = False
            o.location = e["p"]
            o.scale = (r, r, r)
            set_alpha(o.name, 0.9 * (1.0 - e["t"]), col)
        elif not o.hide_viewport:
            o.hide_viewport = True


def set_coll_hidden(name, hidden):
    try:
        lc = bpy.context.view_layer.layer_collection.children[name]
    except Exception:
        return
    if lc.hide_viewport != hidden:
        lc.hide_viewport = hidden


def camera_pos():
    rv3d = RUNTIME.get("rv3d")
    if rv3d is None:
        return None
    return rv3d.view_matrix.inverted().translation


def update_site(dt):
    """Campus hides at the rubble; 2.5 s after arriving, the rubble on the camera's side turns see-through."""
    set_coll_hidden("Exterior", S.cut_k < 0.5)
    if S.interior and S.tween is None and S.collapse_t > 4.5:
        S.inside_t += dt
    elif not S.interior:
        S.inside_t = 0.0
    # fade in gradually while the camera is still flying down (starts as soon as the zoom-in begins)
    target = 1.0 if (S.xray and S.collapse_t > 4.5 and S.cut_k < 0.97) else 0.0
    S.wall_k = clamp(S.wall_k + (dt / 2.0 if target > S.wall_k else -dt / 0.6), 0.0, 1.0)
    cam = camera_pos()
    k = min(1.0, dt * 5)
    if cam is not None:
        cv = Vector((cam.x - SITE.x, cam.y - SITE.y))
        if cv.length > 1e-3:
            cv.normalize()
    for o in RUNTIME.get("pieces") or []:
        a = 1.0
        if cam is not None and S.wall_k > 0:
            p = Vector((o.location.x - SITE.x, o.location.y - SITE.y))
            side = p.dot(cv) if cv.length > 0 else 0.0
            # camera side: almost clear. far side: still see-through enough to show who is under it
            near = clamp(0.5 + side / 6.0, 0.0, 1.0)
            kind = o.get("kind")
            lo = 0.07 if kind != "debris" else 0.15
            hi = 0.30 if kind != "debris" else 0.42
            a = lerp(1.0, lerp(hi, lo, near), S.wall_k)
        cur = o.color[3]
        na = lerp(cur, a, k)
        if abs(na - cur) > 1e-3:
            o.color = (o.color[0], o.color[1], o.color[2], na)


# ---------------------------------------------------------------------------
# Camera (viewport) control
# ---------------------------------------------------------------------------
def view_state():
    rv3d = RUNTIME.get("rv3d")
    if rv3d is None:
        return None
    e = rv3d.view_rotation.to_euler("XYZ")
    return {"loc": tuple(rv3d.view_location), "dist": rv3d.view_distance,
            "yaw": math.degrees(e.z), "tilt": math.degrees(e.x)}


def apply_view(v):
    rv3d = RUNTIME.get("rv3d")
    if rv3d is None:
        return
    rv3d.view_perspective = "PERSP"
    loc = v["loc"]
    if S.shake > 0:
        s = S.shake * 0.25
        loc = (loc[0] + random.uniform(-s, s), loc[1] + random.uniform(-s, s), loc[2] + random.uniform(-s, s))
    rv3d.view_location = loc
    rv3d.view_distance = v["dist"]
    rv3d.view_rotation = Euler((math.radians(v["tilt"]), 0.0, math.radians(v["yaw"])), "XYZ").to_quaternion()


def start_tween(dst, dur, cut=None, delay=0.0):
    src = view_state()
    if src is None:
        return
    dy = (dst["yaw"] - src["yaw"] + 180) % 360 - 180
    S.tween = {"src": src, "dst": dict(dst, yaw=src["yaw"] + dy), "t": -delay, "dur": dur,
               "cut0": S.cut_k, "cut1": S.cut_k if cut is None else cut}


def start_intro():
    """Outside view of the standing block -> collapse -> fly down to the rubble."""
    set_intact()
    S.cut_k = 1.0
    S.wall_k, S.inside_t = 0.0, 0.0
    S.interior = False
    S.autoplay = False
    S.reset_detection()
    apply_preset(S.preset if S.preset in PRESET_STATES else "three", from_user=False)
    reset_rescuer()
    S.rs.z = 0.0
    S.view = "site"
    S.tween = None
    apply_view(dict(VIEWS["exterior"], yaw=-48.0, dist=46.0))
    S.intro_t = 0.0
    RUNTIME["intro_phase"] = 0


def skip_intro():
    S.intro_t = -1.0
    S.tween = None
    S.collapse_t = 60.0
    RUNTIME["collapse_done"] = False
    update_collapse(0.0)
    S.cut_k = 0.0
    S.interior = True
    S.inside_t = 3.0
    S.view = "site"
    apply_view(VIEWS["site"])


INTRO_COLLAPSE_AT = 3.2
INTRO_FLY_AT = 9.0


def step_camera(rdt):
    if S.intro_t >= 0:
        S.intro_t += rdt
        ph = RUNTIME.get("intro_phase", 0)
        if ph == 0 and S.intro_t >= INTRO_COLLAPSE_AT:
            RUNTIME["intro_phase"] = 1
            S.collapse_t = 0.0
            S.shake = 1.0
        if ph <= 1 and S.intro_t >= INTRO_FLY_AT:
            RUNTIME["intro_phase"] = 2
            start_tween(VIEWS["site"], 4.5, cut=0.0)
        if RUNTIME.get("intro_phase", 0) < 2 and S.tween is None:
            v = view_state()
            if v:
                v["yaw"] += rdt * 5.0
                v["dist"] -= rdt * 0.9
                apply_view(v)
        if S.intro_t > INTRO_FLY_AT + 7.5:
            S.intro_t = -1.0
    tw = S.tween
    if tw:
        tw["t"] += rdt
        if tw["t"] >= 0:
            k = ease(tw["t"] / tw["dur"])
            a, b = tw["src"], tw["dst"]
            v = {"loc": tuple(lerp(a["loc"][i], b["loc"][i], k) for i in range(3)),
                 "dist": lerp(a["dist"], b["dist"], k), "yaw": lerp(a["yaw"], b["yaw"], k),
                 "tilt": lerp(a["tilt"], b["tilt"], k)}
            if S.view in ("follow", "low"):
                e = follow_pos()
                v["loc"] = tuple(lerp(v["loc"][i], e[i], k) for i in range(3))
            apply_view(v)
            kc = ease(clamp((tw["t"] / tw["dur"] - 0.2) / 0.6, 0, 1))
            S.cut_k = lerp(tw["cut0"], tw["cut1"], kc)
            if tw["t"] >= tw["dur"]:
                S.tween = None
    else:
        if S.view in ("follow", "low") and S.cut_k < 0.5:
            rv3d = RUNTIME.get("rv3d")
            if rv3d:
                cur = rv3d.view_location
                e = follow_pos()
                kk = min(1.0, rdt * 4)
                rv3d.view_location = (lerp(cur.x, e[0], kk), lerp(cur.y, e[1], kk), lerp(cur.z, e[2], kk))
        if S.shake > 0 and S.tween is None:
            v = view_state()
            if v:
                apply_view(v)
    S.interior = S.cut_k < 0.5


# ---------------------------------------------------------------------------
# Drawing: 3D overlays
# ---------------------------------------------------------------------------
RUNTIME = {"handles": [], "rv3d": None, "region": None, "area": None, "window": None}


def _poly(lines, width, region):
    if not lines:
        return
    pos, col = [], []
    for a, b, c in lines:
        pos += [a, b]
        col += [c, c]
    sh = gpu.shader.from_builtin("POLYLINE_SMOOTH_COLOR")
    batch = batch_for_shader(sh, "LINES", {"pos": pos, "color": col})
    sh.bind()
    sh.uniform_float("viewportSize", (region.width, region.height))
    sh.uniform_float("lineWidth", width)
    batch.draw(sh)


def ground_circle(cx, cy, r, n=64, lift=0.06):
    pts = []
    for i in range(n + 1):
        a = 2 * math.pi * i / n
        x, y = cx + math.cos(a) * r, cy + math.sin(a) * r
        pts.append((x, y, ground_h(x, y) + lift))
    return pts


def strip(pts, c, dash=False):
    out = []
    for i in range(len(pts) - 1):
        if dash and i % 2:
            continue
        out.append((pts[i], pts[i + 1], c))
    return out


def est_pos(v):
    c = v.center()
    err = 0.25 + 0.12 * min(v.dmin, 8.0)
    return c.x + math.cos(v.err_dir) * err * 0.6, c.y + math.sin(v.err_dir) * err * 0.6, err


def draw_3d():
    if not S.running or not S.interior or S.collapse_t < 4.5:
        return
    region = bpy.context.region
    tnow = S.t
    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("NONE")
    wide, mid, thin = [], [], []
    wc = COL["wifi"]
    r = S.rs
    dev = device_pos()
    # sensing range on the pile
    if S.show_waves:
        pulse = 0.35 + 0.15 * math.sin(tnow * 2.0)
        mid += strip(ground_circle(r.x, r.y, CFG["range"], 96), (wc[0], wc[1], wc[2], pulse), dash=True)
    # drone: plumb line and its sensing footprint on the pile
    D = S.drone
    if D.flying and S.show_waves:
        gz = ground_h(D.x, D.y)
        for k in range(12):
            if k % 2 == 0:
                thin.append(((D.x, D.y, lerp(D.z, gz, k / 12)), (D.x, D.y, lerp(D.z, gz, (k + 1) / 12)),
                             (wc[0], wc[1], wc[2], 0.6)))
        foot = math.sqrt(max(0.0, CFG["drone_range"] ** 2 - CFG["drone_alt"] ** 2))
        mid += strip(ground_circle(D.x, D.y, foot, 96), (0.55, 0.8, 1.0, 0.45 + 0.15 * math.sin(tnow * 2.4)), dash=True)
        dp = drone_pos()
        for v in S.victims:
            if v.present() and not v.rescued and v.rescue_t < 0 and v.alive():
                c = v.center()
                if (c - dp).length < CFG["drone_range"]:
                    for k in range(18):
                        if k % 2 == 0:
                            thin.append((tuple(dp.lerp(c, k / 18)), tuple(dp.lerp(c, (k + 1) / 18)),
                                         (0.55, 0.85, 1.0, 0.7)))
    # beams through the rubble to every reflection the device is reading
    for v in S.victims:
        if not v.present() or v.rescued or v.rescue_t >= 0:
            continue
        c = v.center()
        d = (c - dev).length
        if d > CFG["range"]:
            continue
        if v.alive():
            a = 0.55 + 0.35 * math.sin(tnow * 4 + v.idx)
            col = (0.55, 0.85, 1.0, a)
        else:
            col = (0.6, 0.65, 0.72, 0.35)
        segs = 18
        for k in range(segs):
            if k % 2 == 0:
                thin.append((tuple(dev.lerp(c, k / segs)), tuple(dev.lerp(c, (k + 1) / segs)), col))
    # location estimate rings: amber = possible, green = confirmed
    for v in S.victims:
        if not v.present() or v.rescued or v.rescue_t >= 0:
            continue
        if not (v.possible or v.confirmed):
            continue
        ex, ey, err = est_pos(v)
        col = COL["green"] if v.confirmed else COL["amber"]
        p = 0.75 + 0.25 * math.sin(tnow * (4 if v.confirmed else 7))
        wide += strip(ground_circle(ex, ey, err * (1.0 + 0.08 * math.sin(tnow * 3)), 48, 0.1),
                      (col[0], col[1], col[2], p))
        gz = ground_h(ex, ey)
        top = gz + 2.4
        wide.append(((ex, ey, gz + 0.1), (ex, ey, top), (col[0], col[1], col[2], 0.9)))
    # falling debris lines
    for e in S.debris_events:
        if e["t"] < 1.0:
            gz = ground_h(e["x"], e["y"])
            z = lerp(e["z0"], gz + 0.2, e["t"] ** 2)
            dc = COL["debris"]
            mid.append(((e["x"], e["y"], z + 0.35), (e["x"], e["y"], z), (dc[0], dc[1], dc[2], 0.9)))
        elif e["t"] < 2.5:
            dc = COL["debris"]
            k = (e["t"] - 1.0) / 1.5
            mid += strip(ground_circle(e["x"], e["y"], 0.3 + 1.2 * k, 24, 0.1), (dc[0], dc[1], dc[2], 0.8 * (1 - k)))
    # walk-to target
    if r.target is not None and not S.autoplay:
        mid += strip(ground_circle(r.target[0], r.target[1], 0.35, 24, 0.08), (1.0, 0.88, 0.35, 0.9))
    _poly(thin, 1.6, region)
    _poly(mid, 2.4, region)
    _poly(wide, 3.6, region)
    gpu.state.depth_test_set("NONE")
    gpu.state.blend_set("NONE")


# ---------------------------------------------------------------------------
# Drawing: HUD (2D)
# ---------------------------------------------------------------------------
def rrect(x, y, w, h, r, col):
    r = min(r, w / 2, h / 2)
    pts = [(x + w / 2, y + h / 2)]
    corners = [(x + w - r, y + r, -90), (x + w - r, y + h - r, 0), (x + r, y + h - r, 90), (x + r, y + r, 180)]
    for cx, cy, a0 in corners:
        for i in range(5):
            a = math.radians(a0 + 90 * i / 4)
            pts.append((cx + math.cos(a) * r, cy + math.sin(a) * r))
    pts.append(pts[1])
    idx = [(0, i, i + 1) for i in range(1, len(pts) - 1)]
    gpu.state.blend_set("ALPHA")
    sh = gpu.shader.from_builtin("UNIFORM_COLOR")
    batch = batch_for_shader(sh, "TRIS", {"pos": pts}, indices=idx)
    sh.bind()
    sh.uniform_float("color", col)
    batch.draw(sh)


def txt(x, y, s, size, col=(1, 1, 1, 1), font=0):
    blf.size(font, size)
    blf.color(font, *col)
    blf.position(font, x, y, 0)
    blf.draw(font, s)


def tw_(s, size, font=0):
    blf.size(font, size)
    return blf.dimensions(font, s)[0]


PANEL = (0.07, 0.08, 0.10, 0.86)
WHITE = (1, 1, 1, 1)
DIM = (0.72, 0.75, 0.80, 1)
GOLD = (1.0, 0.88, 0.35, 1)


def proj(p):
    region = bpy.context.region
    rv3d = bpy.context.region_data
    return view3d_utils.location_3d_to_region_2d(region, rv3d, p)


def label3d(p, s, col, F, size=12):
    v = proj(Vector(p))
    if v is None:
        return
    size = size * F
    w = tw_(s, size) + 12 * F
    rrect(v.x - w / 2, v.y + 6 * F, w, size + 8 * F, 6 * F, (0.07, 0.08, 0.1, 0.82))
    rrect(v.x - w / 2, v.y + 6 * F, 4 * F, size + 8 * F, 2 * F, (col[0], col[1], col[2], 1))
    txt(v.x - w / 2 + 8 * F, v.y + 11 * F, s, size, WHITE)


def bar(x, y, w, k, col, F):
    rrect(x, y, w, 6 * F, 3 * F, (0.22, 0.24, 0.29, 1))
    rrect(x, y, max(5 * F, w * clamp(k, 0, 1)), 6 * F, 3 * F, (col[0], col[1], col[2], 1))


def device_label(v):
    if v.rescued:
        return "rescued"
    if v.rescue_t >= 0:
        return "digging out"
    if v.confirmed:
        return "ALIVE (confirmed)"
    if v.possible:
        return "possible life"
    if v.life == "none" and v.scanned >= 4:
        return "no life signs"
    return "not detected"


def device_ok(v):
    lab = device_label(v)
    if v.rescued or v.rescue_t >= 0:
        return True
    if v.alive():
        return lab.startswith("ALIVE") or lab == "possible life" or lab == "not detected"
    return not lab.startswith("ALIVE")


def draw_hud():
    region = bpy.context.region
    area = bpy.context.area
    W, H = region.width, region.height
    F = clamp(H / 1000.0, 0.72, 1.6)
    top_off, right_off = 0, 0
    for rg in area.regions:
        if rg.width <= 1 or rg.height <= 1:
            continue
        if rg.type in ("HEADER", "TOOL_HEADER") and rg.y >= region.y + region.height / 2:
            top_off = max(top_off, region.y + region.height - rg.y)
        if rg.type == "UI" and rg.x > region.x + region.width / 2 and rg.x < region.x + region.width:
            right_off = max(right_off, region.x + region.width - rg.x)
    H = H - top_off
    W = W - right_off
    gpu.state.blend_set("ALPHA")

    if not S.running:
        msg = "Press P (mouse over this view) or click Start in the Rescue Sim tab (N panel)"
        w = tw_(msg, 16 * F) + 40 * F
        rrect(W / 2 - w / 2, 40 * F, w, 44 * F, 10 * F, PANEL)
        txt(W / 2 - w / 2 + 20 * F, 55 * F, msg, 16 * F, WHITE)
        gpu.state.blend_set("NONE")
        return

    # header bar
    hh = 46 * F
    rrect(10 * F, H - hh - 10 * F, W - 20 * F, hh, 10 * F, PANEL)
    title = "Wi-Fi Rescue Radar"
    txt(26 * F, H - hh + 6 * F, title, 19 * F, WHITE)
    tx = 26 * F + tw_(title, 19 * F) + 14 * F
    txt(tx, H - hh + 7 * F, "finding living people under a collapsed building  |  live 3D simulation", 13 * F, DIM)
    badge = "DEMO DATA: not real results"
    bw = tw_(badge, 13 * F) + 20 * F
    bx = W - 20 * F - bw
    rrect(bx, H - hh - 2 * F, bw, hh - 16 * F, 8 * F, (0.92, 0.62, 0.12, 1))
    txt(bx + 10 * F, H - hh + 7 * F, badge, 13 * F, (0.1, 0.07, 0.0, 1))
    m, s = divmod(int(S.t), 60)
    info = "Scenario: %s   |   t %02d:%02d   |   %gx%s" % (
        PRESET_NAME.get(S.preset, "Custom"), m, s, S.speed, "   |   PAUSED" if S.paused else "")
    iw = tw_(info, 13 * F)
    txt(bx - iw - 20 * F, H - hh + 7 * F, info, 13 * F, WHITE)

    if S.interior and S.collapse_t > 4.5:
        draw_side(W, H, F, hh)

    # intro title cards
    if S.intro_t >= 0:
        t = S.intro_t
        cards = [(0.3, 3.0, "Block A, government college. Classes are running.",
                  "Wi-Fi signals pass through walls and reflect off people."),
                 (3.6, 8.6, "Earthquake. The building collapses.",
                  "People are trapped under the rubble. Where are the survivors?"),
                 (9.4, 15.5, "A rescuer walks in with a Wi-Fi sensing device.",
                  "It feels motion and breathing through concrete: no camera needed.")]
        for t0, t1, a1, a2 in cards:
            a = clamp(min((t - t0) / 0.6, (t1 - t) / 0.6), 0, 1)
            if a > 0:
                w = max(tw_(a1, 28 * F), tw_(a2, 15 * F)) + 60 * F
                rrect(W / 2 - w / 2, H * 0.66, w, 92 * F, 14 * F, (0.07, 0.08, 0.10, 0.82 * a))
                txt(W / 2 - tw_(a1, 28 * F) / 2, H * 0.66 + 50 * F, a1, 28 * F, (1, 1, 1, a))
                txt(W / 2 - tw_(a2, 15 * F) / 2, H * 0.66 + 18 * F, a2, 15 * F, (0.8, 0.88, 1.0, a))
        hint = "Enter = skip intro"
        txt(W - tw_(hint, 12 * F) - 24 * F, 24 * F, hint, 12 * F, DIM)

    if S.show_keys:
        draw_key_guide(W, H, F)
    gpu.state.blend_set("NONE")


def draw_side(W, H, F, hh):
    d = S.det
    x0, cw = 14 * F, 400 * F
    y = H - hh - 22 * F
    # status banner
    bh = 60 * F
    y -= bh
    if d is None:
        bc, t1, t2, icon = (0.3, 0.33, 0.38, 0.95), "Device starting...", "first reading in 1 s", "..."
    elif d["confirmed"]:
        pul = 0.85 + 0.15 * math.sin(S.t * 3)
        g = COL["green"]
        bc = (g[0] * pul, g[1] * pul, g[2] * pul, 0.97)
        n = len(d["confirmed"])
        v = d["confirmed"][0]
        t1 = "LIVING PERSON CONFIRMED" + ("  x%d" % n if n > 1 else "")
        t2 = "%s  |  press F near them to rescue" % ("moving" if v.life == "moving" else "breathing %d / min" % v.bpm_read)
        icon = "+"
    elif d["possible"]:
        bc, icon = (0.86, 0.58, 0.08, 0.96), "?"
        t1 = "Possible life sign..."
        t2 = "hold still: reading breathing" if not d["still"] else "reading breathing rhythm %d%%" % (d["reading"] * 100)
    elif d["signal"] > 0:
        bc, icon = (0.13, 0.36, 0.62, 0.96), "~"
        t1 = "Scanning through rubble"
        t2 = "no motion or breathing in range yet"
    else:
        bc, icon = (0.25, 0.28, 0.33, 0.96), "~"
        t1 = "Scanning"
        t2 = "walk onto the pile: range %.0f m" % CFG["range"]
    rrect(x0, y, cw, bh, 10 * F, bc)
    rrect(x0 + 10 * F, y + 13 * F, 34 * F, 34 * F, 17 * F, (1, 1, 1, 0.22))
    txt(x0 + 27 * F - tw_(icon, 16 * F) / 2, y + 23 * F, icon, 16 * F, WHITE)
    txt(x0 + 54 * F, y + 33 * F, t1, 16 * F, WHITE)
    txt(x0 + 54 * F, y + 13 * F, t2, 11.5 * F, (1, 1, 1, 0.88))

    # device readout
    sh = 172 * F
    y -= sh + 10 * F
    rrect(x0, y, cw, sh, 10 * F, PANEL)
    yy = y + sh - 22 * F
    txt(x0 + 12 * F, yy, "WI-FI SENSING DEVICE (this second)", 11.5 * F, DIM)
    if d:
        yy -= 24 * F
        txt(x0 + 14 * F, yy, "Signal through rubble", 13 * F, WHITE)
        txt(x0 + 230 * F, yy, "%d%%" % (d["signal"] * 100), 13 * F, WHITE)
        bar(x0 + 280 * F, yy + 3 * F, cw - 300 * F, d["signal"], COL["wifi"], F)
        yy -= 22 * F
        txt(x0 + 14 * F, yy, "Motion energy", 13 * F, WHITE)
        txt(x0 + 230 * F, yy, "%.2f" % d["motion"], 13 * F, WHITE)
        bar(x0 + 280 * F, yy + 3 * F, cw - 300 * F, d["motion"], COL["amber"] if d["ignored"] else COL["green"], F)
        yy -= 22 * F
        txt(x0 + 14 * F, yy, "Breathing", 13 * F, WHITE)
        if d["breath"]:
            bs = "%d / min  (victim %d)" % (d["breath"][1], d["breath"][0] + 1)
        elif d["reading"] > 0:
            bs = "reading... %d%%" % (d["reading"] * 100)
        else:
            bs = "-"
        txt(x0 + 230 * F, yy, bs, 13 * F, WHITE)
        yy -= 22 * F
        txt(x0 + 14 * F, yy, "Rescuer", 13 * F, WHITE)
        rst = d.get("rescuer_still", d["still"])
        txt(x0 + 230 * F, yy, "still (good)" if rst else "moving: stand still", 13 * F, WHITE if rst else GOLD)
        yy -= 22 * F
        txt(x0 + 14 * F, yy, "Drone", 13 * F, WHITE)
        D = S.drone
        dst = "landed (Z = launch)" if not D.flying else ("hovering 6 m (good)" if drone_still() else "flying: hover to read")
        txt(x0 + 230 * F, yy, dst, 13 * F, DIM if not D.flying else (WHITE if drone_still() else GOLD))
        yy -= 22 * F
        ign = ", ".join(d["ignored"]) if d["ignored"] else "none"
        txt(x0 + 14 * F, yy, "Noise ignored", 13 * F, WHITE)
        txt(x0 + 230 * F, yy, ign, 13 * F, (1.0, 0.85, 0.5, 1) if d["ignored"] else DIM)

    # truth vs device table
    rows = S.victims
    th = (52 + 24 * len(rows) + 46) * F
    y -= th + 10 * F
    rrect(x0, y, cw, th, 10 * F, PANEL)
    yy = y + th - 22 * F
    txt(x0 + 12 * F, yy, "GROUND TRUTH  vs  DEVICE", 11.5 * F, DIM)
    c1, c2, c3 = x0 + 12 * F, x0 + 60 * F, x0 + 220 * F
    yy -= 20 * F
    txt(c1, yy, "spot", 11 * F, DIM)
    txt(c2, yy, "who is really there", 11 * F, DIM)
    txt(c3, yy, "device says", 11 * F, DIM)
    for v in rows:
        yy -= 24 * F
        sel = (S.sel == v.idx)
        if sel:
            rrect(x0 + 6 * F, yy - 6 * F, cw - 12 * F, 22 * F, 5 * F, (0.2, 0.24, 0.32, 1))
        txt(c1, yy, "%d" % (v.idx + 1), 13 * F, GOLD if sel else WHITE)
        txt(c2, yy, LIFE_NAME[v.life], 12 * F, WHITE)
        lab = device_label(v)
        lc = WHITE
        if lab.startswith("ALIVE") or lab == "rescued":
            lc = (0.45, 0.95, 0.6, 1)
        elif lab == "possible life":
            lc = (1.0, 0.8, 0.35, 1)
        txt(c3, yy, lab, 12 * F, lc)
        if v.present():
            ok = device_ok(v)
            done = lab != "not detected" or not v.alive()
            mk = ("OK" if ok else "X") if done else ".."
            mc = (0.35, 0.85, 0.45, 1) if (ok and done) else ((1.0, 0.4, 0.35, 1) if not ok else (0.5, 0.55, 0.62, 1))
            rrect(x0 + cw - 44 * F, yy - 4 * F, 32 * F, 18 * F, 5 * F, (mc[0] * 0.8, mc[1] * 0.8, mc[2] * 0.8, 1))
            txt(x0 + cw - 28 * F - tw_(mk, 11 * F) / 2, yy, mk, 11 * F, (0.05, 0.05, 0.05, 1))
    found = sum(1 for v in S.victims if v.confirmed)
    alive = sum(1 for v in S.victims if v.alive())
    txt(c1, y + 26 * F, "Living people confirmed: %d of %d   |   rescued: %d" % (
        found, alive, sum(1 for v in S.victims if v.rescued)), 12.5 * F, WHITE)
    txt(c1, y + 9 * F, "False alarms: %d   |   Tab / L = pick a spot and change who is there" % S.false_alarms,
        11 * F, DIM)

    # event log
    lh = (34 + 16 * 7) * F
    y -= lh + 10 * F
    if y > 60 * F:
        rrect(x0, y, cw, lh, 10 * F, PANEL)
        yy = y + lh - 22 * F
        txt(x0 + 12 * F, yy, "EVENT LOG (newest first)", 11.5 * F, DIM)
        for line in S.log[:7]:
            yy -= 16 * F
            c = WHITE
            if "CONFIRMED" in line or "rescued" in line:
                c = (0.5, 1.0, 0.62, 1)
            elif "Ignored" in line:
                c = (1.0, 0.85, 0.5, 1)
            txt(x0 + 12 * F, yy, line[:62], 11 * F, c)

    # caption + honesty note
    cap = CAPTIONS.get(S.preset, "")
    if S.autoplay:
        cap = "AUTO DEMO: the rescuer scans the pile, stands still near each spot, then digs out survivors."
    cx = x0 + cw + (W - (x0 + cw)) / 2
    if cap and S.intro_t < 0:
        w = tw_(cap, 15 * F) + 36 * F
        rrect(cx - w / 2, 46 * F, w, 34 * F, 17 * F, PANEL)
        txt(cx - w / 2 + 18 * F, 57 * F, cap, 15 * F, WHITE)
    note = "Illustration of Wi-Fi sensing for search and rescue. Ranges and timings are assumptions, not measured."
    txt(cx - tw_(note, 11 * F) / 2, 22 * F, note, 11 * F, (1, 1, 1, 0.85))

    # top-right hint
    hint = "WASD move %s   |   Z drone   |   C switch   |   F rescue   |   X x-ray %s   |   K keys" % (
        S.ctrl, "on" if S.xray else "off")
    w = tw_(hint, 13 * F) + 28 * F
    rrect(W - w - 14 * F, H - hh - 52 * F, w, 32 * F, 10 * F, PANEL)
    txt(W - w, H - hh - 42 * F, hint, 13 * F, GOLD)

    # legend
    leg = [("Trapped person (white)", COL["person"]), ("Rescuer + Wi-Fi device", COL["rescuer"]),
           ("Wi-Fi waves / range", COL["wifi"]), ("Echo from a living body", (0.45, 1.0, 0.65)),
           ("Possible life (amber ring)", COL["amber"]), ("Confirmed alive (green pin)", COL["green"]),
           ("Debris noise", COL["debris"])]
    lw, lh2 = 240 * F, (14 + 19 * len(leg)) * F
    lx, ly = W - lw - 14 * F, H - hh - 72 * F - lh2
    rrect(lx, ly, lw, lh2, 10 * F, PANEL)
    yy = ly + lh2 - 22 * F
    for name, c in leg:
        rrect(lx + 12 * F, yy + 1 * F, 11 * F, 11 * F, 3 * F, tuple(c[:3]) + (1,))
        txt(lx + 30 * F, yy, name, 12 * F, WHITE)
        yy -= 19 * F

    # 3D labels
    r = S.rs
    if S.collapse_t > 4.5:
        label3d((r.x, r.y, r.z + 2.15), ("YOU > " if S.ctrl == "rescuer" else "") + "Rescuer + Wi-Fi device",
                COL["rescuer"], F)
        if S.drone.flying:
            label3d((S.drone.x, S.drone.y, S.drone.z + 0.5),
                    ("YOU > " if S.ctrl == "drone" else "") + "Drone: Wi-Fi scan from above", COL["rescuer"], F)
    for v in S.victims:
        if not v.present():
            continue
        if v.rescued:
            sx, sy = STRETCHERS[v.slot]
            label3d((sx, sy, 1.2 + 0.45 * v.slot), "Victim %d: rescued alive" % (v.idx + 1), COL["green"], F, 11)
            continue
        if v.rescue_t >= 0:
            continue
        c = v.center()
        if S.xray and S.wall_k > 0.5:
            label3d((c.x, c.y, 0.55), "%d  %s" % (v.idx + 1, LIFE_NAME[v.life]), COL["person"], F, 11)
        if v.possible or v.confirmed:
            ex, ey, err = est_pos(v)
            z = ground_h(ex, ey) + 2.5
            if v.confirmed:
                how = "moving" if v.life == "moving" else "breathing %d/min" % v.bpm_read
                label3d((ex, ey, z), "ALIVE  %s  (+/- %.1f m)" % (how, err), COL["green"], F, 13)
            else:
                label3d((ex, ey, z), "possible life sign", COL["amber"], F, 12)
    sx, sy = SAFE
    label3d((sx - 1.4, sy, 0.3), "Safe zone", COL["wifi"], F, 11)
    if S.tooltip and S.t - S.tooltip[1] < 3.0:
        v = S.victims[S.tooltip[0]]
        p = proj(v.center())
        if p:
            s = "victim %d  |  %s  |  device: %s" % (v.idx + 1, LIFE_NAME[v.life], device_label(v))
            w = tw_(s, 12 * F) + 16 * F
            rrect(p.x + 14 * F, p.y - 28 * F, w, 22 * F, 6 * F, (1, 1, 1, 0.92))
            txt(p.x + 22 * F, p.y - 22 * F, s, 12 * F, (0.1, 0.1, 0.12, 1))


KEY_GUIDE = [
    ("P", "start / stop the simulation"), ("I", "replay the intro (standing building > collapse > rubble)"),
    ("Enter", "skip the intro"), ("E", "outside view (whole campus) / back to the rubble"),
    ("V", "camera: whole site / follow rescuer / top-down / low side"),
    ("W A S D / arrows", "walk the rescuer (Shift = run)"), ("Left-click", "walk the rescuer to that spot"),
    ("1 - 6", "scenarios: 3 trapped, 1 breathing, nobody, 2 alive, no life, debris"),
    ("Tab", "pick a spot (victim 1 > 2 > 3)"), ("L", "change who is at that spot: moving > breathing > no life > nobody"),
    ("Z", "drone: launch / land (it scans from 6 m above)"), ("C", "WASD moves: rescuer <> drone"),
    ("F", "rescue: dig out the confirmed survivor near you"), ("T", "drop debris (noise test)"),
    ("Y", "rubble keeps settling on / off"), ("X", "x-ray: see-through rubble on / off"),
    ("Q", "show / hide the Wi-Fi waves"), ("O", "auto demo (rescuer scans and rescues by itself)"),
    ("Space", "pause / resume"), (",  /  .", "slower / faster"), ("R", "reset"), ("K", "show / hide this guide"),
    ("Right-drag / Wheel", "orbit / zoom the camera"), ("N", "button panel (Rescue Sim tab)"), ("Esc", "stop"),
]


def draw_key_guide(W, H, F):
    rowh = 21 * F
    w, h = 700 * F, (60 + rowh / F * len(KEY_GUIDE)) * F
    x, y = W / 2 - w / 2, H / 2 - h / 2
    rrect(x, y, w, h, 14 * F, (0.05, 0.06, 0.08, 0.95))
    txt(x + 20 * F, y + h - 34 * F, "KEY GUIDE  (mouse over the 3D view)", 17 * F, WHITE)
    yy = y + h - 62 * F
    for k, v in KEY_GUIDE:
        rrect(x + 20 * F, yy - 5 * F, 170 * F, 18 * F, 5 * F, (0.22, 0.24, 0.29, 1))
        txt(x + 28 * F, yy, k, 12.5 * F, GOLD)
        txt(x + 205 * F, yy, v, 12.5 * F, WHITE)
        yy -= rowh


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------
def find_view3d(context):
    area = context.area if (context.area and context.area.type == "VIEW_3D") else None
    win = context.window
    if area is None:
        for w in context.window_manager.windows:
            for a in w.screen.areas:
                if a.type == "VIEW_3D":
                    area, win = a, w
                    break
            if area:
                break
    if area is None:
        return None, None, None
    region = next((r for r in area.regions if r.type == "WINDOW"), None)
    return win, area, region


def setup_view(area):
    sp = area.spaces.active
    sp.shading.type = "RENDERED"
    ov = sp.overlay
    for attr in ("show_floor", "show_axis_x", "show_axis_y", "show_cursor", "show_extras",
                 "show_outline_selected", "show_relationship_lines", "show_object_origins", "show_text",
                 "show_stats", "show_bones"):
        try:
            setattr(ov, attr, False)
        except Exception:
            pass
    sp.show_region_toolbar = False
    sp.show_region_ui = True
    sp.lens = 35
    sp.clip_end = 500
    sp.show_gizmo = False
    for r in area.regions:
        if r.type == "UI":
            try:
                r.active_panel_category = "Rescue Sim"
            except Exception:
                pass
    try:
        for o in bpy.context.selected_objects:
            o.select_set(False)
    except Exception:
        pass


class RESCUESIM_OT_run(bpy.types.Operator):
    bl_idname = "rescuesim.run"
    bl_label = "Start / Stop Rescue Simulation"
    bl_description = "Start (or stop) the interactive rescue simulation in this 3D view"

    _timer = None

    def invoke(self, context, event):
        if S.running:
            S.running = False
            return {"FINISHED"}
        win, area, region = find_view3d(context)
        if area is None:
            self.report({"ERROR"}, "Open a 3D Viewport first")
            return {"CANCELLED"}
        if bpy.data.objects.get("RS_root") is None:
            self.report({"ERROR"}, "Open WiFi_Rescue_Sim.blend first")
            return {"CANCELLED"}
        RUNTIME.update(window=win, area=area, region=region, rv3d=area.spaces.active.region_3d)
        setup_view(area)
        add_draw_handlers()
        OBJ.clear()
        load_hmap()
        RUNTIME["pieces"] = [o for o in bpy.data.objects if o.name.startswith("RB_")]
        S.running = True
        S.keys.clear()
        if S.det is None and S.t == 0.0:
            start_intro()
        self._last = None
        self._ticks = 0
        self._timer = context.window_manager.event_timer_add(1 / 30, window=win)
        context.window_manager.modal_handler_add(self)
        area.tag_redraw()
        return {"RUNNING_MODAL"}

    def finish(self, context):
        if self._timer:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None
        S.running = False
        S.keys.clear()
        try:
            RUNTIME.get("area").tag_redraw()
        except Exception:
            pass

    def in_view(self, event):
        region = RUNTIME.get("region")
        area = RUNTIME.get("area")
        if region is None:
            return False
        mx, my = event.mouse_x, event.mouse_y
        if not (region.x <= mx < region.x + region.width and region.y <= my < region.y + region.height):
            return False
        for r in area.regions:
            if r.type in ("UI", "HEADER", "TOOL_HEADER", "TOOLS") and r.width > 1 and r.height > 1:
                if r.x <= mx < r.x + r.width and r.y <= my < r.y + r.height:
                    return False
        return True

    def floor_point(self, event):
        region = RUNTIME["region"]
        rv3d = RUNTIME["rv3d"]
        co = (event.mouse_x - region.x, event.mouse_y - region.y)
        o = view3d_utils.region_2d_to_origin_3d(region, rv3d, co)
        v = view3d_utils.region_2d_to_vector_3d(region, rv3d, co)
        if abs(v.z) < 1e-6:
            return None
        # march along the ray until it goes under the rubble surface
        t = 0.0
        last = None
        for _ in range(400):
            p = o + v * t
            if p.z <= ground_h(p.x, p.y):
                return p.x, p.y
            last = p
            t += 0.15
        if last is None:
            return None
        t = -o.z / v.z
        p = o + v * t
        return p.x, p.y

    def modal(self, context, event):
        if not S.running:
            self.finish(context)
            return {"FINISHED"}
        et, ev = event.type, event.value
        if et == "TIMER":
            import time
            if self._ticks < 60:
                self._ticks += 1
                for r in RUNTIME["area"].regions:
                    if r.type == "UI" and getattr(r, "active_panel_category", "Rescue Sim") != "Rescue Sim":
                        try:
                            r.active_panel_category = "Rescue Sim"
                        except Exception:
                            pass
            now = time.perf_counter()
            rdt = 1 / 30 if self._last is None else min(0.1, now - self._last)
            self._last = now
            step_camera(rdt)
            if not S.paused:
                sim_step(rdt * S.speed)
            tnow = S.t
            dt = 0.0 if S.paused else rdt * S.speed
            update_collapse(dt)
            update_dust(rdt)
            for v in S.victims:
                update_victim_obj(v, dt, tnow)
            update_rescuer_obj(dt, tnow)
            update_drone_obj(dt, tnow)
            update_waves(dt, tnow)
            update_site(rdt)
            try:
                RUNTIME["area"].tag_redraw()
            except Exception:
                S.running = False
            return {"PASS_THROUGH"}

        inside = self.in_view(event)
        move_keys = {"W", "A", "S", "D", "UP_ARROW", "DOWN_ARROW", "LEFT_ARROW", "RIGHT_ARROW"}
        if et in move_keys:
            if ev == "PRESS" and inside:
                S.keys.add(et)
                return {"RUNNING_MODAL"}
            if ev == "RELEASE":
                S.keys.discard(et)
                return {"RUNNING_MODAL"} if inside else {"PASS_THROUGH"}
        if et in ("LEFT_SHIFT", "RIGHT_SHIFT"):
            S.run_key = ev == "PRESS"
            return {"PASS_THROUGH"}

        if et == "LEFTMOUSE":
            if ev == "PRESS" and inside and S.interior and S.collapse_t > 4.5:
                fp = self.floor_point(event)
                if fp:
                    # click on a victim (x-ray on): show what is really there
                    for v in S.victims:
                        if v.present() and not v.rescued and S.xray:
                            c = v.center()
                            if math.hypot(c.x - fp[0], c.y - fp[1]) < 0.7:
                                S.tooltip = (v.idx, S.t)
                                S.sel = v.idx
                    if S.ctrl == "drone" and S.drone.flying:
                        S.drone.target = (fp[0], fp[1])
                    else:
                        S.rs.target = (clamp(fp[0], WALK_AREA[0], WALK_AREA[1]), clamp(fp[1], WALK_AREA[2], WALK_AREA[3]))
                    if S.autoplay:
                        S.autoplay = False
                        log("Auto demo stopped (you took control)")
                    return {"RUNNING_MODAL"}
            return {"PASS_THROUGH"}
        if et == "RIGHTMOUSE":
            if ev == "PRESS" and inside:
                S.orbit = (event.mouse_x, event.mouse_y)
                S.tween = None
                if S.intro_t >= 0:
                    S.intro_t = -1.0
                    skip_intro()
                return {"RUNNING_MODAL"}
            if ev == "RELEASE" and S.orbit is not None:
                S.orbit = None
                return {"RUNNING_MODAL"}
            return {"PASS_THROUGH"}
        if et == "MOUSEMOVE":
            if S.orbit is not None:
                dx = event.mouse_x - S.orbit[0]
                dy = event.mouse_y - S.orbit[1]
                S.orbit = (event.mouse_x, event.mouse_y)
                v = view_state()
                if v:
                    v["yaw"] -= dx * 0.3
                    v["tilt"] = clamp(v["tilt"] - dy * 0.3, 0.0, 88.0)
                    apply_view(v)
                return {"RUNNING_MODAL"}
            return {"PASS_THROUGH"}

        if ev != "PRESS" or not inside:
            return {"PASS_THROUGH"}
        if event.ctrl or event.alt or event.oskey:
            return {"PASS_THROUGH"}

        nums = {"ONE": 0, "TWO": 1, "THREE": 2, "FOUR": 3, "FIVE": 4, "SIX": 5}
        mapping = {
            "P": "stop", "ESC": "stop", "I": "intro", "E": "exterior", "V": "view", "TAB": "select",
            "L": "life", "F": "rescue", "T": "debris", "Y": "debris_auto", "X": "xray", "Q": "waves",
            "SPACE": "pause", "COMMA": "slower", "PERIOD": "faster", "O": "autoplay", "R": "reset",
            "K": "keys", "Z": "drone", "C": "control", "RET": "skipintro", "NUMPAD_ENTER": "skipintro",
        }
        if et in nums:
            if S.intro_t >= 0:
                skip_intro()
            apply_preset(PRESETS[nums[et]][0])
            return {"RUNNING_MODAL"}
        c = mapping.get(et)
        if c is None:
            return {"PASS_THROUGH"}
        if c == "stop":
            self.finish(context)
            return {"FINISHED"}
        cmd(c)
        return {"RUNNING_MODAL"}


class RESCUESIM_OT_cmd(bpy.types.Operator):
    bl_idname = "rescuesim.cmd"
    bl_label = "Rescue Sim command"
    bl_description = "Change the simulation"
    c: bpy.props.StringProperty()

    def invoke(self, context, event):
        if not S.running:
            bpy.ops.rescuesim.run("INVOKE_DEFAULT")
        cmd(self.c)
        return {"FINISHED"}

    def execute(self, context):
        cmd(self.c)
        return {"FINISHED"}


def _btn(layout, text, c, depress=False, icon="NONE"):
    op = layout.operator("rescuesim.cmd", text=text, depress=depress, icon=icon)
    op.c = c


class RESCUESIM_PT_panel(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Rescue Sim"
    bl_label = "Wi-Fi Rescue Simulation"

    def draw(self, context):
        L = self.layout
        r = L.row()
        r.scale_y = 1.5
        r.operator("rescuesim.run", text=("Stop simulation (P)" if S.running else "Start simulation (P)"),
                   icon=("PAUSE" if S.running else "PLAY"), depress=S.running)
        r = L.row(align=True)
        _btn(r, "Intro (I)", "intro")
        _btn(r, "Skip (Enter)", "skipintro")
        _btn(r, "Outside (E)", "exterior")
        r = L.row(align=True)
        for k in VIEW_ORDER:
            _btn(r, {"site": "Site", "follow": "Follow", "top": "Top", "low": "Low"}[k], "viewto:" + k,
                 depress=S.view == k)

        L.label(text="Scenarios (keys 1-6)")
        g = L.grid_flow(columns=2, align=True)
        for i, (k, nm) in enumerate(PRESETS):
            _btn(g, "%d  %s" % (i + 1, nm), "preset:" + k, depress=(S.preset == k))

        L.label(text="Who is trapped at each spot (Tab, L)")
        for v in S.victims:
            r = L.row(align=True)
            r.label(text="Spot %d" % (v.idx + 1))
            for st, nm in (("moving", "Moving"), ("breathing", "Breathing"), ("none", "No life"), ("absent", "Empty")):
                _btn(r, nm, "life:%d:%s" % (v.idx, st), depress=v.life == st)

        L.label(text="Rescuer")
        r = L.row(align=True)
        r.scale_y = 1.2
        _btn(r, "Rescue nearest (F)", "rescue")
        _btn(r, "Auto demo (O)", "autoplay", depress=S.autoplay)
        L.label(text="Drone")
        r = L.row(align=True)
        r.scale_y = 1.2
        _btn(r, "Land drone (Z)" if S.drone.flying else "Launch drone (Z)", "drone", depress=S.drone.flying)
        _btn(r, "WASD: %s (C)" % S.ctrl.title(), "control", depress=S.ctrl == "drone")

        L.label(text="Noise")
        r = L.row(align=True)
        _btn(r, "Drop debris (T)", "debris")
        _btn(r, "Settling ON (Y)" if S.debris_auto else "Settling OFF (Y)", "debris_auto", depress=S.debris_auto)

        L.label(text="View and playback")
        r = L.row(align=True)
        _btn(r, "X-ray (X)", "xray", depress=S.xray)
        _btn(r, "Waves (Q)", "waves", depress=S.show_waves)
        _btn(r, "Keys (K)", "keys", depress=S.show_keys)
        r = L.row(align=True)
        _btn(r, "Resume" if S.paused else "Pause", "pause", depress=S.paused)
        for sp in (0.5, 1.0, 2.0):
            _btn(r, "%gx" % sp, "speed:%g" % sp, depress=S.speed == sp)
        _btn(L, "Reset (R)", "reset")
        L.separator()
        col = L.column(align=True)
        col.scale_y = 0.8
        col.label(text="DEMO DATA: not real results", icon="ERROR")
        col.label(text="Keys work with the mouse over the 3D view.")


CLASSES = (RESCUESIM_OT_run, RESCUESIM_OT_cmd, RESCUESIM_PT_panel)
KEYMAPS = []


def add_draw_handlers():
    if RUNTIME["handles"]:
        return
    ns = bpy.app.driver_namespace
    old = ns.get("rescuesim_handles")
    if old:
        for h in old:
            try:
                bpy.types.SpaceView3D.draw_handler_remove(h, "WINDOW")
            except Exception:
                pass
    RUNTIME["handles"] = [
        bpy.types.SpaceView3D.draw_handler_add(draw_3d, (), "WINDOW", "POST_VIEW"),
        bpy.types.SpaceView3D.draw_handler_add(draw_hud, (), "WINDOW", "POST_PIXEL"),
    ]
    ns["rescuesim_handles"] = list(RUNTIME["handles"])


def remove_draw_handlers():
    for h in RUNTIME["handles"]:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(h, "WINDOW")
        except Exception:
            pass
    RUNTIME["handles"] = []


_AUTO = {"step": 0}


def auto_start():
    """On file open: full-screen the 3D view, show the Rescue Sim tab, start with the intro."""
    try:
        ctx = bpy.context
        win, area, region = find_view3d(ctx)
        if area is None:
            return None
        if _AUTO["step"] == 0:
            _AUTO["step"] = 1
            if len(win.screen.areas) != 1:
                with ctx.temp_override(window=win, area=area, region=region):
                    bpy.ops.screen.screen_full_area(use_hide_panels=False)
                return 0.6
        for r in area.regions:
            if r.type == "UI":
                try:
                    r.active_panel_category = "Rescue Sim"
                except Exception:
                    pass
        with ctx.temp_override(window=win, area=area, region=region):
            if not S.running:
                bpy.ops.rescuesim.run("INVOKE_DEFAULT")
    except Exception as e:
        print("Rescue Sim auto start failed:", e)
    return None


def register():
    old = bpy.app.driver_namespace.get("rescuesim_state")
    if old is not None and old is not S:
        old.running = False
    bpy.app.driver_namespace["rescuesim_state"] = S
    bpy.app.driver_namespace["rescuesim_cmd"] = cmd
    for c in CLASSES:
        try:
            bpy.utils.unregister_class(getattr(bpy.types, c.__name__))
        except Exception:
            pass
        bpy.utils.register_class(c)
    add_draw_handlers()
    wm = bpy.context.window_manager
    kc = wm.keyconfigs.addon if wm else None
    if kc:
        km = kc.keymaps.new(name="3D View", space_type="VIEW_3D")
        kmi = km.keymap_items.new("rescuesim.run", "P", "PRESS")
        KEYMAPS.append((km, kmi))
    if not bpy.app.background:
        bpy.app.timers.register(auto_start, first_interval=1.0)


def unregister():
    S.running = False
    for km, kmi in KEYMAPS:
        try:
            km.keymap_items.remove(kmi)
        except Exception:
            pass
    KEYMAPS.clear()
    remove_draw_handlers()
    for c in reversed(CLASSES):
        try:
            bpy.utils.unregister_class(c)
        except Exception:
            pass


register()  # RESCUESIM_AUTOREGISTER
