# WiFi CSI + mmWave Intrusion Detection - interactive Blender simulation runtime
# B.Tech CSE minor project (USTM, 2026). DEMO / SIMULATED data only.
# This text block is registered on file load. If Blender blocked it, click
# "Allow Execution" (or open the Scripting tab and press Run Script).

bl_info = {
    "name": "WiFi Intrusion Sim (runtime)",
    "author": "Project team",
    "version": (1, 0, 0),
    "blender": (4, 2, 0),
    "category": "3D View",
}

import bpy
import blf
import gpu
import math
import random
import os
from gpu_extras.batch import batch_for_shader
from mathutils import Vector, Euler
from bpy_extras import view3d_utils

# ---------------------------------------------------------------------------
# CONFIG: demo-mode assumptions (LIVE_VIEW_SPEC.md section 8). NOT real results.
# ---------------------------------------------------------------------------
CFG = {
    "wifi_walk": (0.86, 0.05), "wifi_still": (0.34, 0.05), "wifi_fan": (0.82, 0.05),
    "wifi_cat_moving": (0.35, 0.55), "wifi_cat_rest": (0.08, 0.20), "wifi_empty": (0.07, 0.05),
    "ld2410_moving": 0.95, "ld2410_still": 0.90, "ld2410_cat": 0.40, "ld2410_fan": 0.02,
    "ld2450_moving": 0.92, "ld2450_still": 0.60, "ld2450_cat": 0.25, "ld2450_noise_m": 0.10,
    "w_wifi": 0.4, "w_ld2410": 0.3, "w_ld2450": 0.3,
    "threshold": 0.6, "confirm_windows": 2, "count_stable_windows": 3,
}

ROUTER = Vector((0.30, 2.00, 0.90))
ESP32 = Vector((4.70, 2.00, 0.86))
LD2410 = Vector((1.75, 0.07, 0.90))
LD2450 = Vector((3.25, 0.07, 0.90))
FAN_XY = (4.45, 3.45)
WALK = (0.6, 4.3, 0.6, 2.95)          # auto-walk area (xmin, xmax, ymin, ymax)
CTRL = (0.3, 4.7, 0.35, 3.15)         # controllable area
SEATS = [
    {"pos": (1.95, 3.52), "yaw": math.pi},
    {"pos": (2.85, 3.52), "yaw": math.pi},
    {"pos": (0.72, 3.12), "yaw": -2.0},
]

NEIGHBORS = [("N1", -1.2, 1.0), ("N2", -1.2, 2.7)]
CAP_NEXT = "Next room: WiFi passes through the wall and senses 2 people working. Radars stop at the wall."

PRESETS = [
    ("empty", "Empty room"), ("walk1", "1 walking"), ("two", "2 people"), ("three", "3 people"),
    ("still", "Sitting still"), ("fan", "Fan only"), ("cat", "Cat only"), ("pcat", "Person + cat"),
]
PRESET_NAME = dict(PRESETS)
CAPTIONS = {
    "empty": "Empty room: WiFi is calm, both radars see nobody. No alarm.",
    "walk1": "One person walking: WiFi and both radars agree. Intrusion.",
    "two": "Two people: WiFi count 2, LD2450 tracks 2. Count 2.",
    "three": "Three people: WiFi undercounts (2), stable LD2450 tracks correct it to 3.",
    "still": "Person sitting still: WiFi drops, the radars still see them. Alarm.",
    "fan": "A fan is running: WiFi is fooled, radars see nobody. No alarm.",
    "cat": "Cat only: small, flickering radar hits. Count stays 0. No alarm.",
    "pcat": "Person + cat: the cat's flickering track is ignored. Count stays 1.",
    "custom": "Custom scene: you are driving the simulation.",
}
AUTOPLAY = [("empty", 8), ("walk1", 12), ("fan", 10), ("cat", 12), ("two", 12),
            ("pcat", 12), ("still", 12), ("three", 12), ("empty", 8)]

VIEWS = {
    "house": {"loc": (0.4, 3.3, 0.3), "dist": 14.5, "yaw": 24.0, "tilt": 55.0},
    "room": {"loc": (2.35, 1.8, 0.55), "dist": 7.4, "yaw": 24.0, "tilt": 54.0},
    "top": {"loc": (2.4, 2.0, 0.0), "dist": 7.0, "yaw": 0.0, "tilt": 0.0},
    "front": {"loc": (2.5, 2.2, 0.8), "dist": 7.0, "yaw": 0.0, "tilt": 70.0},
    "wide": {"loc": (0.55, 1.9, 0.5), "dist": 10.4, "yaw": 22.0, "tilt": 54.0},
    "follow": {"loc": (2.5, 2.0, 0.6), "dist": 5.5, "yaw": 26.0, "tilt": 58.0},
    "exterior": {"loc": (0.25, 3.5, 1.2), "dist": 30.0, "yaw": -32.0, "tilt": 66.0},
}
VIEW_ORDER = ["house", "room", "top", "front", "follow"]

COL = {
    "wifi": (0.216, 0.541, 0.867), "ld2410": (0.114, 0.620, 0.459), "ld2450": (0.498, 0.467, 0.867),
    "person": (0.93, 0.95, 0.98), "cat": (0.729, 0.459, 0.090), "fan": (0.53, 0.53, 0.53),
    "green": (0.20, 0.66, 0.33), "amber": (0.90, 0.62, 0.10), "red": (0.86, 0.20, 0.18),
}


# ---------------------------------------------------------------------------
# Entities
# ---------------------------------------------------------------------------
class Person:
    def __init__(self, idx):
        self.idx = idx
        self.pid = "P%d" % (idx + 1)
        self.active = False
        self.x, self.y, self.yaw = 1.0 + idx, 1.5, 0.0
        self.motion = "walking"          # walking / standing / sitting / jumping / fall
        self.target = None
        self.phase = random.random() * 6.28
        self.speed = 0.0
        self.seat = None
        self.seated = False
        self.fall_t = 0.0
        self.jump_t = 0.0
        self.trail = []
        self.pose = {}
        self.wander = True               # controlled person: auto-wander until WASD is used


class Cat:
    def __init__(self):
        self.active = False
        self.x, self.y, self.yaw = 3.5, 1.2, 0.0
        self.target = None
        self.rest = 0.0
        self.speed = 0.0
        self.phase = 0.0
        self.orbit_a = 0.0
        self.mode = "dart"
        self.mode_t = 0.0


class SimState:
    def __init__(self):
        self.running = False
        self.persons = [Person(i) for i in range(3)]
        self.cat = Cat()
        self.fan = False
        self.fan_speed = 0.0
        self.fan_osc = 0.0
        self.paused = False
        self.speed = 1.0
        self.t = 0.0
        self.win_acc = 0.0
        self.preset = "walk1"
        self.control = -1               # -1 auto, 0..2 person, 3 cat
        self.keys = set()
        self.run_key = False
        self.autoplay = False
        self.ap_i = 0
        self.ap_t = 0.0
        self.show_keys = False
        self.show_waves = True
        self.view = "room"
        self.interior = False
        self.tween = None
        self.intro_t = -1.0
        self.roof_k = 1.0
        self.cut_k = 1.0
        self.wall_k = 0.0
        self.neighbors = False
        self.tw = None
        self.inside_t = 0.0
        self.drag = None
        self.orbit = None
        self.tooltip = None
        self.waves = []
        self.wave_acc = 0.0
        self.echoes = []
        self.link_amp = 0.0
        self.tracks_vis = []
        self.radar_pulse = 0.0
        self.reset_detection()

    def reset_detection(self):
        self.det = None
        self.streak = 0
        self.track_hist = []
        self.last_count = 0
        self.last_intrusion = False
        self.correct = 0
        self.total = 0
        self.false_alarms = 0
        self.log = []
        self.ignored_t = {}


S = SimState()
OBJ = {}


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


def rand_point(area=WALK):
    return (random.uniform(area[0], area[1]), random.uniform(area[2], area[3]))


# ---------------------------------------------------------------------------
# Scene commands (presets, toggles)
# ---------------------------------------------------------------------------
def set_people(n, motion="walking"):
    for i, p in enumerate(S.persons):
        was = p.active
        p.active = i < n
        if p.active and not was:
            p.x, p.y = rand_point()
            p.target = None
            p.trail = []
        p.motion = motion
        p.seat, p.seated = None, False
        p.fall_t = p.jump_t = 0.0
        p.wander = True
    if S.control in (0, 1, 2) and not S.persons[S.control].active:
        S.control = -1


def apply_preset(name, from_user=True):
    S.preset = name
    S.fan = name == "fan"
    S.cat.active = name in ("cat", "pcat")
    n = {"empty": 0, "walk1": 1, "two": 2, "three": 3, "still": 1, "fan": 0, "cat": 0, "pcat": 1}[name]
    set_people(n, "sitting" if name == "still" else "walking")
    if S.cat.active:
        S.cat.x, S.cat.y = rand_point()
    if S.control == 3 and not S.cat.active:
        S.control = -1
    if from_user and S.autoplay:
        S.autoplay = False
    log("Scenario changed: " + PRESET_NAME[name])


def custom():
    if S.preset != "custom":
        S.preset = "custom"
        log("Scenario changed: custom")
    if S.autoplay:
        S.autoplay = False


def people_count():
    return sum(1 for p in S.persons if p.active)


def cmd(c):
    """All controls go through here (keyboard and panel buttons)."""
    if c.startswith("preset:"):
        apply_preset(c.split(":")[1])
    elif c == "add":
        for p in S.persons:
            if not p.active:
                p.active = True
                p.x, p.y = rand_point()
                p.motion, p.seat, p.seated, p.trail = "walking", None, False, []
                p.wander = True
                custom()
                break
    elif c == "remove":
        for p in reversed(S.persons):
            if p.active:
                p.active = False
                if p.seat is not None:
                    p.seat = None
                if S.control == p.idx:
                    S.control = -1
                custom()
                break
    elif c.startswith("motion:"):
        m = c.split(":")[1]
        targets = [S.persons[S.control]] if S.control in (0, 1, 2) else [p for p in S.persons if p.active]
        for p in targets:
            p.motion = m
            p.seat, p.seated = None, False
            p.fall_t = p.jump_t = 0.0
            p.target = None
            p.wander = (m == "walking")
        if targets:
            custom()
    elif c == "cat":
        S.cat.active = not S.cat.active
        if S.cat.active:
            S.cat.x, S.cat.y = rand_point()
        elif S.control == 3:
            S.control = -1
        custom()
    elif c == "fan":
        S.fan = not S.fan
        custom()
    elif c == "pause":
        S.paused = not S.paused
    elif c == "slower":
        S.speed = {2.0: 1.0, 1.0: 0.5, 0.5: 0.5}[S.speed]
    elif c == "faster":
        S.speed = {0.5: 1.0, 1.0: 2.0, 2.0: 2.0}[S.speed]
    elif c.startswith("speed:"):
        S.speed = float(c.split(":")[1])
    elif c == "autoplay":
        S.autoplay = not S.autoplay
        if S.autoplay:
            S.ap_i, S.ap_t = 0, 0.0
            apply_preset(AUTOPLAY[0][0], from_user=False)
            log("Auto-play started")
    elif c == "reset":
        S.autoplay = False
        S.neighbors = False
        S.tw = None
        S.paused = False
        apply_preset("empty", from_user=False)
        S.reset_detection()
        S.t = 0.0
        S.control = -1
        log("Reset")
    elif c == "control":
        order = [-1] + [p.idx for p in S.persons if p.active] + ([3] if S.cat.active else [])
        i = order.index(S.control) if S.control in order else 0
        S.control = order[(i + 1) % len(order)]
        if S.control in (0, 1, 2):
            S.persons[S.control].wander = False
    elif c.startswith("control:"):
        v = int(c.split(":")[1])
        if v == -1 or (v == 3 and S.cat.active) or (0 <= v <= 2 and S.persons[v].active):
            S.control = v
            if 0 <= v <= 2:
                S.persons[v].wander = False
    elif c == "neighbors":
        S.neighbors = not S.neighbors
        S.tw = None
        if S.neighbors:
            log("Next room: 2 people working (behind the wall)")
            S.view = "wide"
            start_tween(VIEWS["wide"], 1.4, roof=0.0, cut=0.0)
        else:
            log("Next room: empty")
            S.view = "room"
            start_tween(VIEWS["room"], 1.2, roof=0.0, cut=0.0)
    elif c == "keys":
        S.show_keys = not S.show_keys
    elif c == "waves":
        S.show_waves = not S.show_waves
    elif c == "view":
        i = VIEW_ORDER.index(S.view) if S.view in VIEW_ORDER else -1
        S.view = VIEW_ORDER[(i + 1) % len(VIEW_ORDER)]
        start_tween(VIEWS[S.view], 1.2, roof=0.0, cut=0.0)
    elif c.startswith("view:"):
        S.view = c.split(":")[1]
        start_tween(VIEWS[S.view], 1.2, roof=0.0, cut=0.0)
    elif c == "exterior":
        if S.interior:
            S.view = "exterior"
            start_tween(VIEWS["exterior"], 2.5, roof=1.0, cut=1.0)
        else:
            S.view = "house"
            start_tween(VIEWS["house"], 3.0, roof=0.0, cut=0.0)
    elif c == "intro":
        start_intro()


# ---------------------------------------------------------------------------
# Detection: one window per simulated second (Stage A fusion, spec section 8)
# ---------------------------------------------------------------------------
def person_moving(p):
    if p.motion == "jumping":
        return True
    if p.motion == "fall":
        return p.fall_t < 1.5
    return p.speed > 0.2


def person_motion_label(p):
    if p.motion == "fall":
        return "fall"
    if p.motion == "jumping":
        return "jumping"
    if p.speed > 0.2:
        return "walking"
    if p.seated or p.motion == "sitting":
        return "sitting"
    return "standing"


SHORT = {"walking": "walk", "standing": "stand", "sitting": "sit", "jumping": "jump", "fall": "fall"}


def truth():
    act = [p for p in S.persons if p.active]
    labels = []
    for p in act:
        lab = person_motion_label(p)
        if len(act) > 1:
            lab = SHORT[lab]
        if lab not in labels:
            labels.append(lab)
    return {"people": len(act), "presence": len(act) > 0,
            "motion": "+".join(labels) if labels else None,
            "cat": S.cat.active, "fan": S.fan}


def gauss(mu_sd):
    return clamp(random.gauss(mu_sd[0], mu_sd[1]), 0.0, 1.0)


def run_window():
    act = [p for p in S.persons if p.active]
    n = len(act)
    any_moving = any(person_moving(p) for p in act)
    cat_on = S.cat.active
    cat_moving = cat_on and S.cat.speed > 0.2

    # 1. WiFi presence probability and WiFi count
    if n > 0:
        wifi = gauss(CFG["wifi_walk"] if any_moving else CFG["wifi_still"])
    elif S.fan:
        wifi = gauss(CFG["wifi_fan"])
        if cat_on:
            wifi = max(wifi, random.uniform(*CFG["wifi_cat_moving"]) if cat_moving else 0)
    elif cat_on:
        wifi = random.uniform(*(CFG["wifi_cat_moving"] if cat_moving else CFG["wifi_cat_rest"]))
    else:
        wifi = gauss(CFG["wifi_empty"])
    wifi_count = 2 if n == 3 else n
    if n == 0:
        wifi_count = 1 if S.fan else 0

    # 2. LD2410C
    hits = []
    for p in act:
        if random.random() < (CFG["ld2410_moving"] if person_moving(p) else CFG["ld2410_still"]):
            hits.append((p.x, p.y))
    if cat_moving and random.random() < CFG["ld2410_cat"]:
        hits.append((S.cat.x, S.cat.y))
    if S.fan and random.random() < CFG["ld2410_fan"]:
        hits.append(FAN_XY)
    ld2410 = 1 if hits else 0
    dist_cm = 0
    if hits:
        dist_cm = int(min(math.hypot(h[0] - LD2410.x, h[1] - 0.0) for h in hits) * 100)

    # 3. LD2450 tracks (max 3)
    tracks = []
    for p in act:
        if random.random() < (CFG["ld2450_moving"] if person_moving(p) else CFG["ld2450_still"]):
            tracks.append(("p", p.x, p.y))
    if cat_moving and random.random() < CFG["ld2450_cat"]:
        tracks.append(("c", S.cat.x, S.cat.y))
    tracks = tracks[:3]
    sd = CFG["ld2450_noise_m"]
    tracks = [(k, x + random.gauss(0, sd), y + random.gauss(0, sd)) for k, x, y in tracks]
    n_tracks = len(tracks)
    cat_tracks = sum(1 for t in tracks if t[0] == "c")

    # 4. Fusion
    conf = CFG["w_wifi"] * wifi + CFG["w_ld2410"] * ld2410 + CFG["w_ld2450"] * (1 if n_tracks >= 1 else 0)

    # 5. Count with LD2450 override when stable for 3 windows and within 1
    S.track_hist.append(n_tracks)
    S.track_hist = S.track_hist[-CFG["count_stable_windows"]:]
    count = wifi_count
    if (len(S.track_hist) == CFG["count_stable_windows"] and len(set(S.track_hist)) == 1
            and abs(n_tracks - wifi_count) <= 1 and n_tracks >= 1):
        count = n_tracks
    above = conf >= CFG["threshold"]
    presence = above and count > 0
    if not presence:
        count = 0
    S.streak = S.streak + 1 if presence else 0
    intrusion = S.streak >= CFG["confirm_windows"]
    tr = truth()
    motion = tr["motion"] if presence else None

    # ground truth vs output, counters, events
    ok = (presence == tr["presence"]) and (not presence or count == tr["people"])
    S.total += 1
    S.correct += 1 if ok else 0
    if intrusion and not S.last_intrusion:
        log("Intrusion started: %d %s, %d%% confidence" % (count, "person" if count == 1 else "people", conf * 100))
        if tr["people"] == 0:
            S.false_alarms += 1
    if not intrusion and S.last_intrusion:
        log("Intrusion cleared")
    if count != S.last_count:
        log("Count changed: %d -> %d" % (S.last_count, count))
    S.last_count = count
    S.last_intrusion = intrusion

    def ignored(key, msg):
        if S.t - S.ignored_t.get(key, -99) > 6:
            S.ignored_t[key] = S.t
            log("Ignored: " + msg)

    ignored_src = []
    if wifi >= 0.6 and ld2410 == 0 and n_tracks == 0:
        ignored("fan", "WiFi high but radars see nobody")
    if S.fan:
        ignored_src.append("fan")
    if cat_on and n == 0 and (ld2410 or n_tracks) and not presence:
        ignored("cat", "pet-like signal")
    if cat_on:
        ignored_src.append("cat")
    if n > 0 and n_tracks > wifi_count and count != n_tracks:
        ignored("track", "unstable extra LD2450 track")

    if S.neighbors:
        S.tw = {"p": gauss((0.74, 0.06)), "count": 2}
    else:
        S.tw = None
    S.det = {"presence": presence, "person_count": count, "motion": motion, "confidence": conf,
             "intrusion": intrusion, "above": above, "wifi": wifi, "wifi_count": wifi_count,
             "ld2410": ld2410, "dist_cm": dist_cm, "tracks": n_tracks, "cat_tracks": cat_tracks,
             "truth": tr, "ok": ok, "ignored": ignored_src}
    now = S.t
    for k, x, y in tracks:
        S.tracks_vis.append([x, y, now, k])
    if ld2410:
        S.radar_pulse = 1.0


# ---------------------------------------------------------------------------
# Simulation step
# ---------------------------------------------------------------------------
def free_seat(p):
    used = {q.seat for q in S.persons if q.active and q is not p and q.seat is not None}
    best, bd = None, 1e9
    for i, s in enumerate(SEATS):
        if i in used:
            continue
        d = math.hypot(s["pos"][0] - p.x, s["pos"][1] - p.y)
        if d < bd:
            best, bd = i, d
    return best


def move_towards(e, tx, ty, spd, dt):
    dx, dy = tx - e.x, ty - e.y
    d = math.hypot(dx, dy)
    if d < 1e-4:
        e.speed = 0.0
        return True
    step = min(d, spd * dt)
    e.x += dx / d * step
    e.y += dy / d * step
    e.speed = spd if d > 0.05 else 0.0
    want = math.atan2(-dx, dy)
    e.yaw = turn(e.yaw, want, dt * 8)
    return d <= spd * dt + 0.02


def turn(a, b, k):
    d = (b - a + math.pi) % (2 * math.pi) - math.pi
    return a + d * min(1.0, k)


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


def step_person(p, dt):
    controlled = S.control == p.idx
    kv = key_vector() if controlled else None
    if S.drag is not None and S.drag == p.idx:
        p.speed = 0.0
        return
    if kv is not None:
        p.wander = False
        if p.motion in ("fall", "sitting", "standing"):
            p.motion = "walking"
            p.seat, p.seated, p.fall_t = None, False, 0.0
        spd = 2.4 if S.run_key else 1.3
        p.x = clamp(p.x + kv.x * spd * dt, CTRL[0], CTRL[1])
        p.y = clamp(p.y + kv.y * spd * dt, CTRL[2], CTRL[3])
        p.yaw = turn(p.yaw, math.atan2(-kv.x, kv.y), dt * 10)
        p.speed = spd
        if p.motion == "walking":
            custom() if S.preset != "custom" and controlled else None
        return
    if p.motion == "fall":
        p.fall_t += dt
        p.speed = 0.0
        return
    if p.motion == "jumping":
        p.jump_t += dt
        p.speed = 0.0
        return
    if p.motion == "standing":
        p.speed = 0.0
        return
    if p.motion == "sitting":
        if controlled and not p.wander:
            # controlled: sit on the nearest seat if close, else sit on the floor
            if p.seat is None:
                s = free_seat(p)
                if s is not None and math.hypot(SEATS[s]["pos"][0] - p.x, SEATS[s]["pos"][1] - p.y) < 1.0:
                    p.seat = s
                    p.x, p.y = SEATS[s]["pos"]
                    p.yaw = SEATS[s]["yaw"]
                    p.seated = True
            p.speed = 0.0
            return
        if p.seat is None:
            p.seat = free_seat(p)
        if p.seat is None:
            p.speed = 0.0
            return
        sx, sy = SEATS[p.seat]["pos"]
        if not p.seated:
            if move_towards(p, sx, sy, 1.0, dt):
                p.seated = True
                p.speed = 0.0
        else:
            p.x, p.y = sx, sy
            p.yaw = turn(p.yaw, SEATS[p.seat]["yaw"], dt * 4)
            p.speed = 0.0
        return
    # walking
    if controlled and not p.wander:
        p.speed = 0.0
        return
    if p.target is None:
        p.target = rand_point()
    if move_towards(p, p.target[0], p.target[1], 1.0, dt):
        p.target = rand_point()


def separate():
    act = [p for p in S.persons if p.active and not p.seated and p.motion != "fall"]
    for i in range(len(act)):
        for j in range(i + 1, len(act)):
            a, b = act[i], act[j]
            dx, dy = b.x - a.x, b.y - a.y
            d = math.hypot(dx, dy)
            if 1e-4 < d < 0.55:
                push = (0.55 - d) * 0.5
                ux, uy = dx / d, dy / d
                if S.control != a.idx:
                    a.x -= ux * push
                    a.y -= uy * push
                if S.control != b.idx:
                    b.x += ux * push
                    b.y += uy * push


def step_cat(dt):
    c = S.cat
    if not c.active:
        return
    if S.drag == 3:
        c.speed = 0.0
        return
    if S.control == 3:
        kv = key_vector()
        if kv is None:
            c.speed = 0.0
            return
        spd = 2.6 if S.run_key else 1.6
        c.x = clamp(c.x + kv.x * spd * dt, CTRL[0], CTRL[1])
        c.y = clamp(c.y + kv.y * spd * dt, CTRL[2], CTRL[3])
        c.yaw = turn(c.yaw, math.atan2(-kv.x, kv.y), dt * 10)
        c.speed = spd
        return
    # the cat moves around the person you control (or a person nearby)
    host = None
    if S.control in (0, 1, 2) and S.persons[S.control].active:
        host = S.persons[S.control]
    else:
        act = [p for p in S.persons if p.active]
        if act:
            c.mode_t -= dt
            if c.mode_t <= 0:
                c.mode = random.choice(["dart", "orbit", "orbit"])
                c.mode_t = random.uniform(5, 10)
            if c.mode == "orbit":
                host = min(act, key=lambda p: math.hypot(p.x - c.x, p.y - c.y))
    if c.rest > 0:
        c.rest -= dt
        c.speed = 0.0
        return
    if host is not None:
        c.orbit_a += dt * 1.6
        r = 0.75
        tx = clamp(host.x + math.cos(c.orbit_a) * r, CTRL[0], CTRL[1])
        ty = clamp(host.y + math.sin(c.orbit_a) * r, CTRL[2], CTRL[3])
        move_towards(c, tx, ty, 2.0, dt)
        if random.random() < dt * 0.12:
            c.rest = random.uniform(1.0, 2.5)
        return
    if c.target is None:
        c.target = rand_point((0.4, 4.6, 0.4, 3.1))
    if move_towards(c, c.target[0], c.target[1], 2.0, dt):
        c.target = None
        c.rest = random.uniform(1.0, 4.0)


def step_autoplay(dt):
    if not S.autoplay:
        return
    S.ap_t += dt
    if S.ap_t >= AUTOPLAY[S.ap_i][1]:
        S.ap_t = 0.0
        S.ap_i += 1
        if S.ap_i >= len(AUTOPLAY):
            S.autoplay = False
            log("Auto-play finished")
            return
        apply_preset(AUTOPLAY[S.ap_i][0], from_user=False)


def sim_step(dt):
    S.t += dt
    step_autoplay(dt)
    for p in S.persons:
        if p.active:
            step_person(p, dt)
    separate()
    step_cat(dt)
    for p in S.persons:
        if p.active:
            p.trail.append((p.x, p.y, S.t))
            while p.trail and S.t - p.trail[0][2] > 2.0:
                p.trail.pop(0)
    S.win_acc += dt
    if S.win_acc >= 1.0:
        S.win_acc -= 1.0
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


def pose_target(p, tnow):
    P = {"pz": 0.95, "rz": 0.0, "rx": 0.0, "spine": 0.0, "neck": 0.0,
         "shL": 0.05, "shR": 0.05, "elL": 0.12, "elR": 0.12,
         "hipL": 0.0, "hipR": 0.0, "knL": -0.02, "knR": -0.02}
    if p.motion == "fall":
        f = ease(p.fall_t / 0.9)
        P.update(rx=-math.pi / 2 * f, rz=0.12 * f, shL=2.7 * f, shR=2.5 * f, elL=0.2, elR=0.3,
                 knL=-0.4 * f, knR=-0.2 * f, neck=0.3 * f)
        return P
    if p.motion == "jumping":
        t = p.jump_t % 1.0
        c, h = 0.0, 0.0
        if t < 0.2:
            c = t / 0.2
        elif t < 0.3:
            c = 1 - (t - 0.2) / 0.1
        elif t < 0.75:
            h = 0.42 * math.sin(math.pi * (t - 0.3) / 0.45)
        elif t < 0.88:
            c = (t - 0.75) / 0.13
        else:
            c = 1 - (t - 0.88) / 0.12
        air = 1.0 if 0.3 <= t < 0.75 else 0.0
        P.update(pz=0.95 - 0.25 * c, rz=h, hipL=0.7 * c, hipR=0.7 * c, knL=-1.4 * c, knR=-1.4 * c,
                 spine=-0.25 * c, shL=-0.6 * c + 2.7 * air, shR=-0.6 * c + 2.7 * air)
        return P
    if p.speed > 0.15:
        s, co = math.sin(p.phase), math.cos(p.phase)
        a = 0.5 if p.speed < 2 else 0.75
        P.update(pz=0.93 + 0.025 * abs(co), spine=-0.06 - (0.1 if p.speed > 2 else 0),
                 hipL=a * s, hipR=-a * s,
                 knL=-0.15 - 0.85 * max(0.0, co), knR=-0.15 - 0.85 * max(0.0, -co),
                 shL=-0.45 * s, shR=0.45 * s, elL=0.35, elR=0.35)
        return P
    breath = 0.02 * math.sin(tnow * 1.7 + p.idx)
    if p.seated:
        P.update(pz=0.50, hipL=1.5, hipR=1.5, knL=-1.5, knR=-1.5, spine=0.08 + breath,
                 shL=0.35, shR=0.35, elL=0.9, elR=0.9)
        return P
    if p.motion == "sitting":
        P.update(pz=0.20, hipL=2.2, hipR=2.2, knL=-2.5, knR=-2.5, spine=-0.05 + breath,
                 shL=0.6, shR=0.6, elL=0.7, elR=0.7)
        return P
    P.update(spine=breath, shL=0.05 + breath, shR=0.05 + breath)
    return P


ROT_JOINTS = [("spine", "_spine"), ("neck", "_neck"), ("shL", "_shL"), ("shR", "_shR"),
              ("elL", "_elL"), ("elR", "_elR"), ("hipL", "_hipL"), ("hipR", "_hipR"),
              ("knL", "_knL"), ("knR", "_knR")]


def update_person_obj(p, dt, tnow):
    set_hidden(p.pid + "_root", not p.active)
    if not p.active:
        return
    if p.speed > 0.15:
        p.phase += dt * p.speed * 5.4
    tgt = pose_target(p, tnow)
    k = 1.0 if (p.motion in ("fall", "jumping")) else min(1.0, dt * 12)
    for key, v in tgt.items():
        cur = p.pose.get(key, v)
        p.pose[key] = lerp(cur, v, k)
    P = p.pose
    root = ob(p.pid + "_root")
    root.location = (p.x, p.y, P["rz"])
    root.rotation_euler = (P["rx"], 0.0, p.yaw)
    pel = ob(p.pid + "_pelvis")
    pel.location.z = P["pz"]
    for key, suffix in ROT_JOINTS:
        o = ob(p.pid + suffix)
        if o is not None:
            o.rotation_euler.x = P[key]


def update_neighbors(tnow):
    vis = S.neighbors and S.interior
    set_coll_hidden("NextRoom", not vis)
    if not vis:
        return
    for j, (pid, x, y) in enumerate(NEIGHBORS):
        P = {"_pelvis": None}
        typing = math.sin(tnow * 9 + j * 1.7)
        root = ob(pid + "_root")
        if root is None:
            continue
        pel = ob(pid + "_pelvis")
        pel.location.z = 0.50
        vals = {"_spine": -0.12 + 0.015 * math.sin(tnow * 1.5 + j), "_neck": 0.15 + 0.05 * math.sin(tnow * 0.7 + j),
                "_hipL": 1.5, "_hipR": 1.5, "_knL": -1.5, "_knR": -1.5,
                "_shL": 0.95 + 0.04 * typing, "_shR": 0.95 - 0.04 * typing,
                "_elL": 0.85 + 0.12 * typing, "_elR": 0.85 - 0.12 * typing}
        for suf, v in vals.items():
            o = ob(pid + suf)
            if o is not None:
                o.rotation_euler.x = v


def update_cat_obj(dt, tnow):
    c = S.cat
    set_hidden("CAT_root", not c.active)
    if not c.active:
        return
    root = ob("CAT_root")
    root.location = (c.x, c.y, 0.0)
    root.rotation_euler = (0.0, 0.0, c.yaw)
    moving = c.speed > 0.15
    if moving:
        c.phase += dt * c.speed * 9.0
    s = math.sin(c.phase) if moving else 0.0
    for name, sgn in (("CAT_legFL", 1), ("CAT_legBR", 1), ("CAT_legFR", -1), ("CAT_legBL", -1)):
        o = ob(name)
        if o:
            o.rotation_euler.x = 0.6 * s * sgn
    rig = ob("CAT_rig")
    if rig:
        sit = 0.0 if moving else 1.0
        rig.rotation_euler.x = lerp(rig.rotation_euler.x, 0.32 * sit, min(1, dt * 6))
        rig.location.z = lerp(rig.location.z, -0.04 * sit, min(1, dt * 6))
    tail = ob("CAT_tail")
    if tail:
        tail.rotation_euler.y = 0.35 * math.sin(tnow * (5 if moving else 1.5))


def update_fan_obj(dt, tnow):
    target = 22.0 if S.fan else 0.0
    S.fan_speed = lerp(S.fan_speed, target, min(1.0, dt * (1.2 if S.fan else 0.5)))
    rot = ob("FAN_rotor")
    if rot:
        rot.rotation_euler.y += S.fan_speed * dt
    head = ob("FAN_head")
    if head and S.fan:
        S.fan_osc += dt * 0.6
        head.rotation_euler.z = 0.45 * math.sin(S.fan_osc)


def set_alpha(name, a, col=None):
    o = ob(name)
    if o is None:
        return
    c = col if col is not None else o.color[:3]
    o.color = (c[0], c[1], c[2], a)


def update_waves(dt, tnow):
    if not S.show_waves or not S.interior:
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
    if S.wave_acc > 0.75:
        S.wave_acc = 0.0
        S.waves.append({"t": 0.0, "hit": set()})
        S.waves = S.waves[-6:]
    life = 2.8
    reflectors = [("p%d" % p.idx, p.x, p.y, 1.15, 1.0) for p in S.persons if p.active]
    if S.cat.active:
        reflectors.append(("cat", S.cat.x, S.cat.y, 0.25, 0.5))
    if S.neighbors:
        for pid, x, y in NEIGHBORS:
            reflectors.append((pid, x, y, 1.0, 0.9))
    if S.fan:
        reflectors.append(("fan", FAN_XY[0], FAN_XY[1], 1.1, 0.6))
    for w in S.waves:
        w["t"] += dt
        r = 3.4 * w["t"] / life
        for key, x, y, z, size in reflectors:
            d = (Vector((x, y, z)) - ROUTER).length
            if key not in w["hit"] and abs(d - r) < 0.18:
                w["hit"].add(key)
                S.echoes.append({"x": x, "y": y, "z": z, "t": 0.0, "size": size})
    S.waves = [w for w in S.waves if w["t"] < life]
    S.echoes = [e for e in S.echoes if e["t"] < 0.9][-8:]
    for i in range(6):
        o = ob("WAVE_%d" % i)
        if o is None:
            continue
        if i < len(S.waves):
            w = S.waves[i]
            r = max(0.05, 3.4 * w["t"] / life)
            o.hide_viewport = False
            o.location = ROUTER
            o.scale = (r, r, r)
            set_alpha(o.name, 0.42 * (1.0 - w["t"] / life) ** 1.3)
        elif not o.hide_viewport:
            o.hide_viewport = True
    for i in range(8):
        o = ob("ECHO_%d" % i)
        if o is None:
            continue
        if i < len(S.echoes):
            e = S.echoes[i]
            e["t"] += dt
            r = 0.15 + 0.9 * e["size"] * e["t"] / 0.9
            o.hide_viewport = False
            o.location = (e["x"], e["y"], e["z"])
            o.scale = (r, r, r)
            set_alpha(o.name, 0.85 * (1.0 - e["t"] / 0.9))
        elif not o.hide_viewport:
            o.hide_viewport = True


def update_room_fx(dt, tnow):
    d = S.det
    col, a = (1, 1, 1), 0.0
    if d is not None:
        if d["intrusion"]:
            col, a = COL["red"], 0.20 + 0.05 * math.sin(tnow * 3.0)
        elif d["above"]:
            col, a = COL["amber"], 0.18
    o = ob("ROOM_TINT")
    if o:
        c = o.color
        k = min(1.0, dt * 4)
        o.color = (lerp(c[0], col[0], k), lerp(c[1], col[1], k), lerp(c[2], col[2], k), lerp(c[3], a, k))
        o.hide_viewport = not S.interior
    S.radar_pulse = max(0.0, S.radar_pulse - dt * 1.2)
    detect = d is not None and d["ld2410"]
    set_alpha("CONE_LD2410C", 0.10 + (0.16 * S.radar_pulse if detect else 0.0))
    set_alpha("CONE_LD2450", 0.10 + 0.04 * (d["tracks"] if d else 0))
    for nm in ("CONE_LD2410C", "CONE_LD2450"):
        o = ob(nm)
        if o:
            o.hide_viewport = not S.interior
    # LEDs blink
    led = ob("ROUTER_LED")
    if led:
        led.color = (0.3, 0.7, 1.0, 1.0) if (int(tnow * 6) % 3) else (0.05, 0.15, 0.3, 1.0)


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


def update_house(dt):
    roof = ob("ROOF")
    if roof:
        roof.location.z = 3.5 * (1.0 - S.roof_k)
        set_alpha("ROOF", clamp(S.roof_k * 1.6 - 0.3, 0.0, 1.0))
        roof.hide_viewport = S.roof_k < 0.02
        for ch in roof.children:
            ch.hide_viewport = roof.hide_viewport
            ch.color = roof.color
    # inside: only the monitored room stays, the rest of the house and garden go away
    outside_hidden = S.cut_k < 0.5
    set_coll_hidden("House", False)
    set_coll_hidden("Exterior", outside_hidden)
    for o in RUNTIME.get("wins") or []:
        if o.hide_viewport != outside_hidden:
            o.hide_viewport = outside_hidden
    # 2.5 s after arriving inside, the walls on the camera's side turn see-through
    if S.interior and S.tween is None:
        S.inside_t += dt
    elif not S.interior:
        S.inside_t = 0.0
    target_k = 1.0 if (S.interior and S.inside_t > 2.5) else 0.0
    S.wall_k = clamp(S.wall_k + (dt / 1.0 if target_k > S.wall_k else -dt / 0.6), 0.0, 1.0)
    cam = camera_pos()
    k = min(1.0, dt * 6)
    for o in RUNTIME.get("rwalls") or []:
        a = 1.0
        if cam is not None and S.wall_k > 0:
            x, y = o.location.x, o.location.y
            horiz = o.dimensions.x >= o.dimensions.y
            outer = (abs(y) < 0.1 or abs(y - 7.0) < 0.1) if horiz else (abs(x + 4.5) < 0.1 or abs(x - 5.0) < 0.1)
            if outer:
                # outside walls facing the camera become see-through
                if horiz:
                    nx, ny = 0.0, (1.0 if y > 3.5 else -1.0)
                else:
                    nx, ny = (1.0 if x > 0.25 else -1.0), 0.0
                vx, vy = cam.x - x, cam.y - y
                ln = math.hypot(vx, vy) or 1.0
                if (nx * vx + ny * vy) / ln > -0.2:
                    a = lerp(1.0, 0.08, S.wall_k)
            else:
                # inside walls turn glass-like so every room can be seen
                a = lerp(1.0, 0.3, S.wall_k)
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
    rv3d.view_location = v["loc"]
    rv3d.view_distance = v["dist"]
    rv3d.view_rotation = Euler((math.radians(v["tilt"]), 0.0, math.radians(v["yaw"])), "XYZ").to_quaternion()


def start_tween(dst, dur, roof=None, cut=None, delay=0.0):
    src = view_state()
    if src is None:
        return
    dy = (dst["yaw"] - src["yaw"] + 180) % 360 - 180
    S.tween = {"src": src, "dst": dict(dst, yaw=src["yaw"] + dy), "t": -delay, "dur": dur,
               "roof0": S.roof_k, "roof1": S.roof_k if roof is None else roof,
               "cut0": S.cut_k, "cut1": S.cut_k if cut is None else cut}


def start_intro():
    S.roof_k, S.cut_k = 1.0, 1.0
    S.wall_k, S.inside_t = 0.0, 0.0
    S.interior = False
    apply_view(dict(VIEWS["exterior"], yaw=-48.0, dist=34.0))
    S.view = "house"
    start_tween(VIEWS["house"], 5.5, roof=0.0, cut=0.0, delay=2.2)
    S.intro_t = 0.0


def step_camera(rdt):
    if S.intro_t >= 0:
        S.intro_t += rdt
        if S.tween and S.tween["t"] < 0:
            # slow drift around the house before diving in
            rv3d = RUNTIME.get("rv3d")
            if rv3d:
                v = view_state()
                v["yaw"] += rdt * 6.0
                v["dist"] -= rdt * 1.5
                apply_view(v)
                S.tween["src"] = view_state()
        if S.intro_t > 9.5:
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
            if S.view == "follow":
                e = follow_target()
                if e:
                    v["loc"] = tuple(lerp(v["loc"][i], e[i], k) for i in range(3))
            apply_view(v)
            kr = ease(clamp((tw["t"] / tw["dur"] - 0.0) / 0.55, 0, 1))
            kc = ease(clamp((tw["t"] / tw["dur"] - 0.25) / 0.5, 0, 1))
            S.roof_k = lerp(tw["roof0"], tw["roof1"], kr)
            S.cut_k = lerp(tw["cut0"], tw["cut1"], kc)
            if tw["t"] >= tw["dur"]:
                S.tween = None
    elif S.view == "follow":
        e = follow_target()
        rv3d = RUNTIME.get("rv3d")
        if e and rv3d:
            cur = rv3d.view_location
            k = min(1.0, rdt * 4)
            rv3d.view_location = (lerp(cur.x, e[0], k), lerp(cur.y, e[1], k), lerp(cur.z, e[2], k))
    S.interior = S.cut_k < 0.5


def follow_target():
    if S.control in (0, 1, 2):
        p = S.persons[S.control]
        return (p.x, p.y, 0.8)
    if S.control == 3:
        return (S.cat.x, S.cat.y, 0.3)
    act = [p for p in S.persons if p.active]
    if act:
        return (act[0].x, act[0].y, 0.8)
    return (2.5, 2.0, 0.6)


# ---------------------------------------------------------------------------
# Drawing: 3D overlays (link ripple, multipath rays, tracks, arcs)
# ---------------------------------------------------------------------------
RUNTIME = {"handles": [], "rv3d": None, "region": None, "area": None, "window": None, "mono": 0}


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


def circle_pts(cx, cy, z, r, a0=0.0, a1=2 * math.pi, n=40):
    return [(cx + math.cos(a0 + (a1 - a0) * i / n) * r, cy + math.sin(a0 + (a1 - a0) * i / n) * r, z)
            for i in range(n + 1)]


def strip(pts, c):
    return [(pts[i], pts[i + 1], c) for i in range(len(pts) - 1)]


def draw_3d():
    if not S.running or not S.interior:
        return
    region = bpy.context.region
    tnow = S.t
    gpu.state.blend_set("ALPHA")
    wide, mid, thin = [], [], []
    wc = COL["wifi"]

    # WiFi line-of-sight link: ripples with motion in the room
    act = [p for p in S.persons if p.active]
    amp = 0.004
    if act:
        amp = 0.13 if any(person_moving(p) for p in act) else 0.035
    elif S.fan:
        amp = 0.07
    elif S.cat.active:
        amp = 0.045 if S.cat.speed > 0.2 else 0.012
    S.link_amp = lerp(S.link_amp, amp, 0.08)
    n = 70
    pts = []
    for i in range(n + 1):
        s = i / n
        p = ROUTER.lerp(ESP32, s)
        z = S.link_amp * math.sin(2 * math.pi * (s * 6 - tnow * 1.6)) * math.sin(math.pi * s)
        y = 0.6 * S.link_amp * math.sin(2 * math.pi * (s * 4 + tnow * 1.1)) * math.sin(math.pi * s)
        pts.append((p.x, p.y + y, p.z + z))
    for i in range(n):
        if (i // 3) % 2 == 0:
            wide.append((pts[i], pts[i + 1], (wc[0], wc[1], wc[2], 0.95)))

    # multipath rays: router -> body -> ESP32 (what CSI "sees")
    refl = [(p.x, p.y, 1.15 if not p.seated else 0.8) for p in act]
    if S.cat.active:
        refl.append((S.cat.x, S.cat.y, 0.25))
    if S.fan:
        refl.append((FAN_XY[0], FAN_XY[1], 1.1))
    for i, (x, y, z) in enumerate(refl):
        a = 0.25 + 0.25 * (0.5 + 0.5 * math.sin(tnow * 3 + i))
        c = (0.55, 0.78, 1.0, a)
        q = Vector((x, y, z))
        for A, B in ((ROUTER, q), (q, ESP32)):
            segs = 14
            for k in range(segs):
                if k % 2 == 0:
                    thin.append((tuple(A.lerp(B, k / segs)), tuple(A.lerp(B, (k + 1) / segs)), c))

    # through-wall rays and rings for the next room
    if S.neighbors:
        for i, (pid, x, y) in enumerate(NEIGHBORS):
            a = 0.35 + 0.3 * (0.5 + 0.5 * math.sin(tnow * 3 + i * 2))
            c = (0.45, 0.72, 1.0, a)
            q = Vector((x + 0.1, y, 1.0))
            for A, B in ((ROUTER, q), (q, ESP32)):
                segs = 18
                for k in range(segs):
                    if k % 2 == 0:
                        thin.append((tuple(A.lerp(B, k / segs)), tuple(A.lerp(B, (k + 1) / segs)), c))
            pul = 0.5 + 0.5 * math.sin(tnow * 2.5 + i)
            mid += strip(circle_pts(x, y, 0.04, 0.5 + 0.06 * pul, n=48), (0.35, 0.65, 1.0, 0.85))

    # LD2410C distance arc
    d = S.det
    if d and d["ld2410"] and d["dist_cm"] > 0:
        r = d["dist_cm"] / 100.0
        c = COL["ld2410"]
        arc = circle_pts(LD2410.x, 0.0, 0.03, r, math.radians(30), math.radians(150), 40)
        arc = [(x, clamp(y, 0, 4), z) for x, y, z in arc]
        mid += strip(arc, (c[0], c[1], c[2], 0.9))

    # LD2450 track boxes (fade 0.5 s after a target disappears)
    S.tracks_vis = [t for t in S.tracks_vis if tnow - t[2] < 1.5]
    newest = {}
    for t in S.tracks_vis:
        newest.setdefault(round(t[2], 2), []).append(t)
    pc = COL["ld2450"]
    for t in S.tracks_vis:
        age = tnow - t[2]
        a = 1.0 if age < 1.0 else max(0.0, 1.0 - (age - 1.0) / 0.5)
        if a <= 0:
            continue
        x, y, kind = t[0], t[1], t[3]
        hgt = 1.85 if kind == "p" else 0.45
        h = 0.3 if kind == "p" else 0.22
        c = (pc[0], pc[1], pc[2], a * 0.95)
        corners = [(x - h, y - h), (x + h, y - h), (x + h, y + h), (x - h, y + h)]
        for zz in (0.02, hgt):
            for i in range(4):
                a1, b1 = corners[i], corners[(i + 1) % 4]
                mid.append(((a1[0], a1[1], zz), (b1[0], b1[1], zz), c))
        for cx, cy in corners:
            mid.append(((cx, cy, 0.02), (cx, cy, hgt), (pc[0], pc[1], pc[2], a * 0.5)))

    # controlled character ring
    tgt = None
    if S.control in (0, 1, 2) and S.persons[S.control].active:
        p = S.persons[S.control]
        tgt, rr = (p.x, p.y), 0.42
    elif S.control == 3 and S.cat.active:
        tgt, rr = (S.cat.x, S.cat.y), 0.3
    if tgt:
        pul = 0.5 + 0.5 * math.sin(tnow * 4)
        mid += strip(circle_pts(tgt[0], tgt[1], 0.025, rr + 0.04 * pul, n=48), (1.0, 0.85, 0.2, 0.95))

    # glass-room outline (so see-through walls still show the room shape)
    ec = (0.75, 0.86, 1.0, 0.25 + 0.45 * S.wall_k)
    rect = [(0.0, 0.0), (5.0, 0.0), (5.0, 4.0), (0.0, 4.0)]
    for i in range(4):
        a1, b1 = rect[i], rect[(i + 1) % 4]
        thin.append(((a1[0], a1[1], 2.6), (b1[0], b1[1], 2.6), ec))
        thin.append(((a1[0], a1[1], 0.03), (a1[0], a1[1], 2.6), ec))

    # trails
    pcol = COL["person"]
    for p in act:
        tr = p.trail
        for i in range(len(tr) - 1):
            a = 1.0 - (tnow - tr[i][2]) / 2.0
            thin.append(((tr[i][0], tr[i][1], 0.02), (tr[i + 1][0], tr[i + 1][1], 0.02),
                         (pcol[0], pcol[1], pcol[2], 0.7 * max(0.0, a))))

    _poly(thin, 1.6, region)
    _poly(mid, 2.6, region)
    _poly(wide, 3.6, region)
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


PANEL = (0.07, 0.08, 0.10, 0.84)
WHITE = (1, 1, 1, 1)
DIM = (0.72, 0.75, 0.80, 1)


def proj(p):
    region = bpy.context.region
    rv3d = bpy.context.region_data
    return view3d_utils.location_3d_to_region_2d(region, rv3d, p)


def label3d(p, s, col, F):
    v = proj(Vector(p))
    if v is None:
        return
    size = 12 * F
    w = tw_(s, size) + 12 * F
    rrect(v.x - w / 2, v.y + 6 * F, w, 20 * F, 6 * F, (0.07, 0.08, 0.1, 0.78))
    rrect(v.x - w / 2, v.y + 6 * F, 4 * F, 20 * F, 2 * F, (col[0], col[1], col[2], 1))
    txt(v.x - w / 2 + 8 * F, v.y + 12 * F, s, size, WHITE)


def draw_hud():
    region = bpy.context.region
    area = bpy.context.area
    W, H = region.width, region.height
    F = clamp(H / 1000.0, 0.72, 1.6)
    top_off, right_off = 0, 0
    for r in area.regions:
        if r.width <= 1 or r.height <= 1:
            continue
        if r.type in ("HEADER", "TOOL_HEADER") and r.y >= region.y + region.height / 2:
            top_off = max(top_off, region.y + region.height - r.y)
        if r.type == "UI" and r.x > region.x + region.width / 2 and r.x < region.x + region.width:
            right_off = max(right_off, region.x + region.width - r.x)
    H = H - top_off
    W = W - right_off
    gpu.state.blend_set("ALPHA")
    mono = RUNTIME.get("mono", 0)

    if not S.running:
        msg = "Press P (mouse over this view) or click Start in the WiFi Sim tab (N panel)"
        w = tw_(msg, 16 * F) + 40 * F
        rrect(W / 2 - w / 2, 40 * F, w, 44 * F, 10 * F, PANEL)
        txt(W / 2 - w / 2 + 20 * F, 55 * F, msg, 16 * F, WHITE)
        gpu.state.blend_set("NONE")
        return

    # header bar
    hh = 46 * F
    rrect(10 * F, H - hh - 10 * F, W - 20 * F, hh, 10 * F, PANEL)
    txt(26 * F, H - hh + 6 * F, "Wi-Fi Sensing Intrusion Detector", 19 * F, WHITE)
    tx = 26 * F + tw_("Wi-Fi Sensing Intrusion Detector", 19 * F) + 14 * F
    txt(tx, H - hh + 7 * F, "WiFi CSI + LD2410C + LD2450  |  live 3D simulation", 13 * F, DIM)
    badge = "DEMO DATA: not real results"
    bw = tw_(badge, 13 * F) + 20 * F
    bx = W - 20 * F - bw
    rrect(bx, H - hh - 2 * F, bw, hh - 16 * F, 8 * F, (0.92, 0.62, 0.12, 1))
    txt(bx + 10 * F, H - hh + 7 * F, badge, 13 * F, (0.1, 0.07, 0.0, 1))
    m, s = divmod(int(S.t), 60)
    info = "%s   |   t %02d:%02d   |   %sx%s" % (
        "Scenario: " + (PRESET_NAME.get(S.preset, "Custom")), m, s,
        ("%g" % S.speed), "   |   PAUSED" if S.paused else "")
    iw = tw_(info, 13 * F)
    txt(bx - iw - 20 * F, H - hh + 7 * F, info, 13 * F, WHITE)

    # left column
    x0, cw = 14 * F, 380 * F
    y = H - hh - 22 * F
    d = S.det
    # status banner
    bh = 58 * F
    y -= bh
    if d is None:
        bc, t1, t2 = (0.3, 0.33, 0.38, 0.95), "Starting...", "first window in 1 s"
    elif d["intrusion"]:
        pul = 0.85 + 0.15 * math.sin(S.t * 3)
        bc = (COL["red"][0] * pul, COL["red"][1], COL["red"][2], 0.96)
        n = d["person_count"]
        t1 = "INTRUSION  |  %d %s  |  %d%% confidence" % (n, "person" if n == 1 else "people", d["confidence"] * 100)
        t2 = "Human presence confirmed for 2+ windows"
    elif d["above"]:
        bc, t1, t2 = (0.86, 0.58, 0.08, 0.96), "Confirming presence...", "confidence %.2f >= 0.6, waiting for 2 windows" % d["confidence"]
    else:
        bc, t1, t2 = (0.16, 0.58, 0.30, 0.96), "Room clear", "%s  |  confidence %.2f" % (PRESET_NAME.get(S.preset, "Custom"), d["confidence"])
    rrect(x0, y, cw, bh, 10 * F, bc)
    icon = "!" if (d and d["intrusion"]) else ("..." if (d and d["above"]) else "OK")
    rrect(x0 + 10 * F, y + 12 * F, 34 * F, 34 * F, 17 * F, (1, 1, 1, 0.22))
    txt(x0 + 27 * F - tw_(icon, 15 * F) / 2, y + 23 * F, icon, 15 * F, WHITE)
    txt(x0 + 54 * F, y + 32 * F, t1, 15 * F, WHITE)
    txt(x0 + 54 * F, y + 13 * F, t2, 11.5 * F, (1, 1, 1, 0.85))

    # truth vs output table
    rows = []
    tr = d["truth"] if d else truth()
    if d:
        def yn(b):
            return "yes" if b else "no"
        rows = [
            ("Human present", yn(tr["presence"]), yn(d["presence"]), tr["presence"] == d["presence"]),
            ("People count", str(tr["people"]), str(d["person_count"]), tr["people"] == d["person_count"]),
            ("Motion", tr["motion"] or "-", d["motion"] or "-",
             (tr["motion"] or "-") == (d["motion"] or "-")),
            ("Confidence", "high" if tr["presence"] else "low", "%.2f" % d["confidence"],
             (d["confidence"] >= 0.6) == tr["presence"]),
        ]
    th = (28 + 24 * 4 + 64) * F
    y -= th + 10 * F
    rrect(x0, y, cw, th, 10 * F, PANEL)
    yy = y + th - 22 * F
    txt(x0 + 12 * F, yy, "GROUND TRUTH  vs  SYSTEM OUTPUT", 11.5 * F, DIM)
    yy -= 6 * F
    c1, c2, c3 = x0 + 12 * F, x0 + 150 * F, x0 + 255 * F
    yy -= 20 * F
    txt(c2, yy, "truth", 11 * F, DIM)
    txt(c3, yy, "system", 11 * F, DIM)
    for name, a, b, ok in rows:
        yy -= 22 * F
        txt(c1, yy, name, 13 * F, WHITE)
        txt(c2, yy, a, (13 if len(a) <= 10 else 10.5) * F, WHITE)
        txt(c3, yy, b, (13 if len(b) <= 10 else 10.5) * F, WHITE)
        mk = "OK" if ok else "X"
        mc = (0.35, 0.85, 0.45, 1) if ok else (1.0, 0.4, 0.35, 1)
        rrect(x0 + cw - 44 * F, yy - 4 * F, 32 * F, 18 * F, 5 * F, (mc[0] * 0.8, mc[1] * 0.8, mc[2] * 0.8, 1))
        txt(x0 + cw - 28 * F - tw_(mk, 11 * F) / 2, yy, mk, 11 * F, (0.05, 0.05, 0.05, 1))
    pct = (100.0 * S.correct / S.total) if S.total else 0.0
    txt(c1, y + 22 * F, "Correct decisions: %d / %d (%.0f%%)" % (S.correct, S.total, pct), 12 * F, WHITE)
    txt(c1, y + 6 * F, "False alarms: %d" % S.false_alarms, 12 * F, WHITE)

    # sensor inputs
    sh = (168 + (22 if S.neighbors else 0)) * F
    y -= sh + 10 * F
    rrect(x0, y, cw, sh, 10 * F, PANEL)
    yy = y + sh - 22 * F
    txt(x0 + 12 * F, yy, "SENSOR INPUTS (this second)", 11.5 * F, DIM)
    if d:
        yy -= 24 * F
        rrect(x0 + 12 * F, yy + 2 * F, 8 * F, 8 * F, 4 * F, COL["wifi"] + (1,))
        txt(x0 + 26 * F, yy, "WiFi CSI model   p = %.2f    count = %d" % (d["wifi"], d["wifi_count"]), 13 * F, WHITE)
        yy -= 10 * F
        rrect(x0 + 26 * F, yy, cw - 40 * F, 5 * F, 2 * F, (0.22, 0.24, 0.29, 1))
        rrect(x0 + 26 * F, yy, max(4 * F, (cw - 40 * F) * d["wifi"]), 5 * F, 2 * F, COL["wifi"] + (1,))
        yy -= 20 * F
        rrect(x0 + 12 * F, yy + 2 * F, 8 * F, 8 * F, 4 * F, COL["ld2410"] + (1,))
        t = "LD2410C radar    " + (("detect   %d cm" % d["dist_cm"]) if d["ld2410"] else "none")
        txt(x0 + 26 * F, yy, t, 13 * F, WHITE)
        yy -= 22 * F
        rrect(x0 + 12 * F, yy + 2 * F, 8 * F, 8 * F, 4 * F, COL["ld2450"] + (1,))
        t = "LD2450 radar     %d track%s" % (d["tracks"], "" if d["tracks"] == 1 else "s")
        if d["cat_tracks"]:
            t += "  (incl. cat)"
        txt(x0 + 26 * F, yy, t, 13 * F, WHITE)
        yy -= 22 * F
        ign = ", ".join(d["ignored"]) if d["ignored"] else "none"
        txt(x0 + 26 * F, yy, "Noise sources ignored:  " + ign, 12 * F, (1.0, 0.85, 0.5, 1) if d["ignored"] else DIM)
        if S.neighbors and S.tw:
            yy -= 22 * F
            txt(x0 + 26 * F, yy, "Next room (through wall): WiFi p = %.2f, ~%d people" % (S.tw["p"], S.tw["count"]),
                12 * F, (0.55, 0.8, 1.0, 1))
        yy -= 26 * F
        fl = "0.4 x %.2f + 0.3 x %d + 0.3 x %d = %.2f" % (d["wifi"], d["ld2410"], 1 if d["tracks"] else 0, d["confidence"])
        rrect(x0 + 10 * F, yy - 6 * F, cw - 20 * F, 22 * F, 6 * F, (0.19, 0.21, 0.26, 1))
        txt(x0 + 16 * F, yy, fl, 12.5 * F, (0.75, 0.9, 1.0, 1))

    # event log
    lh = (34 + 16 * 8) * F
    y -= lh + 10 * F
    if y > 70 * F:
        rrect(x0, y, cw, lh, 10 * F, PANEL)
        yy = y + lh - 22 * F
        txt(x0 + 12 * F, yy, "EVENT LOG (newest first)", 11.5 * F, DIM)
        for line in S.log[:8]:
            yy -= 16 * F
            c = WHITE
            if "Intrusion started" in line:
                c = (1.0, 0.55, 0.5, 1)
            elif "Ignored" in line:
                c = (1.0, 0.85, 0.5, 1)
            txt(x0 + 12 * F, yy, line[:56], 11 * F, c)

    # caption + honesty note (bottom centre)
    cap = CAPTIONS.get(S.preset, "")
    if S.neighbors and not S.autoplay:
        cap = CAP_NEXT
    if S.autoplay:
        cap = "AUTO-PLAY %d/%d:  %s" % (S.ap_i + 1, len(AUTOPLAY), CAPTIONS.get(AUTOPLAY[S.ap_i][0], ""))
    cx = x0 + cw + (W - (x0 + cw)) / 2
    if cap and S.interior:
        w = tw_(cap, 15 * F) + 36 * F
        rrect(cx - w / 2, 46 * F, w, 34 * F, 17 * F, PANEL)
        txt(cx - w / 2 + 18 * F, 57 * F, cap, 15 * F, WHITE)
    note = "Room view illustrates the scenario. Detection runs on replayed real ESP32 CSI and simulated radar."
    txt(cx - tw_(note, 11 * F) / 2, 22 * F, note, 11 * F, (1, 1, 1, 0.85))

    # top-right: control hint
    ctl = {-1: "Auto (nobody)", 0: "Person 1", 1: "Person 2", 2: "Person 3", 3: "Cat"}[S.control]
    hint = "Controlling: %s   |   Tab switch   |   WASD move   |   K key guide" % ctl
    w = tw_(hint, 13 * F) + 28 * F
    rrect(W - w - 14 * F, H - hh - 52 * F, w, 32 * F, 10 * F, PANEL)
    txt(W - w - 14 * F + 14 * F, H - hh - 42 * F, hint, 13 * F, (1.0, 0.88, 0.35, 1) if S.control != -1 else WHITE)

    # legend (bottom right)
    leg = [("Person", COL["person"]), ("Cat", COL["cat"]), ("WiFi waves / link", COL["wifi"]),
           ("LD2410C cone", COL["ld2410"]), ("LD2450 cone + track box", COL["ld2450"]), ("Fan", COL["fan"])]
    lw, lh2 = 210 * F, (14 + 19 * len(leg)) * F
    lx, ly = W - lw - 14 * F, 96 * F
    rrect(lx, ly, lw, lh2, 10 * F, PANEL)
    yy = ly + lh2 - 22 * F
    for name, c in leg:
        rrect(lx + 12 * F, yy + 1 * F, 11 * F, 11 * F, 3 * F, c + (1,))
        txt(lx + 30 * F, yy, name, 12 * F, WHITE)
        yy -= 19 * F

    # 3D labels
    if S.interior:
        label3d((ROUTER.x, ROUTER.y, ROUTER.z + 0.25), "Wi-Fi router (AP)", COL["wifi"], F)
        label3d((ESP32.x, ESP32.y, ESP32.z + 0.2), "ESP32 CSI receiver", COL["wifi"], F)
        label3d((LD2410.x, LD2410.y, LD2410.z + 0.2), "LD2410C", COL["ld2410"], F)
        label3d((LD2450.x, LD2450.y, LD2450.z + 0.2), "LD2450", COL["ld2450"], F)
        if S.fan:
            label3d((FAN_XY[0], FAN_XY[1], 1.55), "fan (on)", COL["fan"], F)
        for p in S.persons:
            if p.active:
                z = 2.05 if not p.seated else 1.5
                if p.motion == "fall":
                    z = 0.5
                lab = "P%d %s" % (p.idx + 1, person_motion_label(p))
                if S.control == p.idx:
                    lab = "YOU > " + lab
                label3d((p.x, p.y, z), lab, COL["person"], F)
        if S.neighbors:
            for pid, x, y in NEIGHBORS:
                label3d((x, y, 1.75), "%s working | seen through wall" % pid, COL["wifi"], F)
        if S.cat.active:
            label3d((S.cat.x, S.cat.y, 0.55), ("YOU > cat" if S.control == 3 else "cat"), COL["cat"], F)
    # tooltip
    if S.tooltip and S.t - S.tooltip[1] < 3.0:
        kind = S.tooltip[0]
        if kind == 3:
            e, nm, st = S.cat, "cat", ("moving" if S.cat.speed > 0.2 else "resting")
        else:
            e = S.persons[kind]
            nm, st = "person %d" % (kind + 1), person_motion_label(e)
        v = proj(Vector((e.x, e.y, 0.0)))
        if v:
            s = "%s  |  %s  |  (%.1f, %.1f) m" % (nm, st, e.x, e.y)
            w = tw_(s, 12 * F) + 16 * F
            rrect(v.x + 14 * F, v.y - 28 * F, w, 22 * F, 6 * F, (1, 1, 1, 0.92))
            txt(v.x + 22 * F, v.y - 22 * F, s, 12 * F, (0.1, 0.1, 0.12, 1))

    # intro title card
    if S.intro_t >= 0:
        a = clamp(min(S.intro_t / 0.8, (8.0 - S.intro_t) / 1.0), 0, 1)
        if a > 0:
            t1 = "Wi-Fi can sense people. No cameras."
            t2 = "Multi-parameter human intrusion detection  |  WiFi CSI + mmWave radar"
            w = max(tw_(t1, 30 * F), tw_(t2, 15 * F)) + 60 * F
            rrect(W / 2 - w / 2, H * 0.62, w, 96 * F, 14 * F, (0.07, 0.08, 0.10, 0.80 * a))
            txt(W / 2 - tw_(t1, 30 * F) / 2, H * 0.62 + 52 * F, t1, 30 * F, (1, 1, 1, a))
            txt(W / 2 - tw_(t2, 15 * F) / 2, H * 0.62 + 20 * F, t2, 15 * F, (0.8, 0.88, 1.0, a))

    if S.show_keys:
        draw_key_guide(W, H, F)
    gpu.state.blend_set("NONE")


KEY_GUIDE = [
    ("P", "start / stop the simulation"), ("I", "replay the intro (outside -> into the room)"),
    ("E", "toggle house view (roof on) / room view"), ("V", "camera: room / top-down / front / follow"),
    ("1 - 8", "presets: empty, 1 walking, 2 people, 3 people, sitting, fan, cat, person+cat"),
    ("+  /  -", "add / remove a person (0-3)"), ("Tab", "switch control: auto > P1 > P2 > P3 > cat"),
    ("W A S D / arrows", "move the person or cat you control (Shift = run)"),
    ("G H B J X", "walk (wander) / stand / sit / jump / fall"),
    ("C   /   F", "cat on/off   /   fan on/off"), ("Space", "pause / resume"),
    (",  /  .", "slower / faster (0.5x, 1x, 2x)"), ("O", "auto-play demo"), ("R", "reset"),
    ("Q", "show / hide WiFi waves"), ("T", "people working in the next room (through-wall WiFi)"), ("K", "show / hide this key guide"),
    ("Left-drag", "pick up and move a person or the cat"), ("Right-drag", "orbit the camera"),
    ("Wheel", "zoom"), ("N", "button panel (WiFi Sim tab)"), ("Esc", "stop the simulation"),
]


def draw_key_guide(W, H, F):
    rowh = 22 * F
    w, h = 640 * F, (60 + rowh / F * len(KEY_GUIDE)) * F
    x, y = W / 2 - w / 2, H / 2 - h / 2
    rrect(x, y, w, h, 14 * F, (0.05, 0.06, 0.08, 0.94))
    txt(x + 20 * F, y + h - 34 * F, "KEY GUIDE  (mouse over the 3D view)", 17 * F, WHITE)
    yy = y + h - 64 * F
    for k, v in KEY_GUIDE:
        rrect(x + 20 * F, yy - 5 * F, 150 * F, 19 * F, 5 * F, (0.22, 0.24, 0.29, 1))
        txt(x + 28 * F, yy, k, 13 * F, (1.0, 0.88, 0.35, 1))
        txt(x + 186 * F, yy, v, 13 * F, WHITE)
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
    sp.overlay.show_floor = False
    sp.overlay.show_axis_x = False
    sp.overlay.show_axis_y = False
    sp.overlay.show_cursor = False
    sp.overlay.show_extras = False
    sp.overlay.show_outline_selected = False
    sp.overlay.show_relationship_lines = False
    sp.overlay.show_object_origins = False
    sp.overlay.show_text = False
    sp.overlay.show_stats = False
    try:
        sp.overlay.show_bones = False
    except Exception:
        pass
    sp.show_region_toolbar = False
    sp.show_region_ui = True
    sp.lens = 35
    sp.clip_end = 400
    sp.show_gizmo = False
    for r in area.regions:
        if r.type == "UI":
            try:
                r.active_panel_category = "WiFi Sim"
            except Exception:
                pass
    try:
        for o in bpy.context.selected_objects:
            o.select_set(False)
    except Exception:
        pass


class WIFISIM_OT_run(bpy.types.Operator):
    bl_idname = "wifisim.run"
    bl_label = "Start / Stop WiFi Simulation"
    bl_description = "Start (or stop) the interactive simulation in this 3D view"

    _timer = None

    def invoke(self, context, event):
        if S.running:
            S.running = False
            return {"FINISHED"}
        win, area, region = find_view3d(context)
        if area is None:
            self.report({"ERROR"}, "Open a 3D Viewport first")
            return {"CANCELLED"}
        if bpy.data.objects.get("P1_root") is None:
            self.report({"ERROR"}, "Open WiFi_Intrusion_Sim.blend first")
            return {"CANCELLED"}
        RUNTIME.update(window=win, area=area, region=region, rv3d=area.spaces.active.region_3d)
        setup_view(area)
        add_draw_handlers()
        OBJ.clear()
        RUNTIME["rwalls"] = [o for o in bpy.data.objects if o.name.startswith(("RWALL_", "WALL_"))]
        RUNTIME["wins"] = [o for o in bpy.data.objects if o.name.startswith("WIN_")]
        S.running = True
        S.keys.clear()
        if S.det is None and S.t == 0.0:
            apply_preset("walk1", from_user=False)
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
        area = RUNTIME.get("area")
        try:
            area.tag_redraw()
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
        t = -o.z / v.z
        if t < 0:
            return None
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
                    if r.type == "UI" and getattr(r, "active_panel_category", "WiFi Sim") != "WiFi Sim":
                        try:
                            r.active_panel_category = "WiFi Sim"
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
            for p in S.persons:
                update_person_obj(p, dt, tnow)
            update_cat_obj(dt, tnow)
            update_neighbors(tnow)
            update_fan_obj(dt, tnow)
            update_waves(dt, tnow)
            update_room_fx(rdt, tnow)
            update_house(rdt)
            try:
                RUNTIME["area"].tag_redraw()
            except Exception:
                S.running = False
            return {"PASS_THROUGH"}

        inside = self.in_view(event)
        # movement keys are tracked even on release outside the view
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

        # mouse: drag entities, right-drag orbit
        if et == "LEFTMOUSE":
            if ev == "PRESS" and inside and S.interior:
                fp = self.floor_point(event)
                if fp:
                    best, bd = None, 0.5
                    for p in S.persons:
                        if p.active:
                            d = math.hypot(p.x - fp[0], p.y - fp[1])
                            if d < bd:
                                best, bd = p.idx, d
                    if S.cat.active:
                        d = math.hypot(S.cat.x - fp[0], S.cat.y - fp[1])
                        if d < min(bd, 0.4):
                            best = 3
                    if best is not None:
                        S.drag = best
                        S.tooltip = (best, S.t)
                        return {"RUNNING_MODAL"}
            if ev == "RELEASE" and S.drag is not None:
                S.drag = None
                custom()
                return {"RUNNING_MODAL"}
            return {"PASS_THROUGH"}
        if et == "RIGHTMOUSE":
            if ev == "PRESS" and inside:
                S.orbit = (event.mouse_x, event.mouse_y)
                S.tween = None
                S.intro_t = -1.0
                return {"RUNNING_MODAL"}
            if ev == "RELEASE" and S.orbit is not None:
                S.orbit = None
                return {"RUNNING_MODAL"}
            return {"PASS_THROUGH"}
        if et == "MOUSEMOVE":
            if S.drag is not None:
                fp = self.floor_point(event)
                if fp:
                    e = S.cat if S.drag == 3 else S.persons[S.drag]
                    e.x = clamp(fp[0], CTRL[0], CTRL[1])
                    e.y = clamp(fp[1], CTRL[2], CTRL[3])
                    if S.drag != 3:
                        e.seat, e.seated = None, False
                        if e.motion == "sitting":
                            e.motion = "standing"
                        e.target = None
                    S.tooltip = (S.drag, S.t)
                return {"RUNNING_MODAL"}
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

        nums = {"ONE": 0, "TWO": 1, "THREE": 2, "FOUR": 3, "FIVE": 4, "SIX": 5, "SEVEN": 6, "EIGHT": 7}
        mapping = {
            "P": "stop", "ESC": "stop", "I": "intro", "E": "exterior", "V": "view",
            "EQUAL": "add", "NUMPAD_PLUS": "add", "MINUS": "remove", "NUMPAD_MINUS": "remove",
            "TAB": "control", "G": "motion:walking", "H": "motion:standing", "B": "motion:sitting",
            "J": "motion:jumping", "X": "motion:fall", "C": "cat", "F": "fan", "SPACE": "pause",
            "COMMA": "slower", "PERIOD": "faster", "O": "autoplay", "R": "reset", "Q": "waves",
            "K": "keys", "RET": "skipintro", "T": "neighbors",
        }
        if et in nums:
            apply_preset(PRESETS[nums[et]][0])
            return {"RUNNING_MODAL"}
        c = mapping.get(et)
        if c is None:
            return {"PASS_THROUGH"}
        if c == "stop":
            self.finish(context)
            return {"FINISHED"}
        if c == "skipintro":
            if S.intro_t >= 0 or S.tween:
                S.intro_t = -1.0
                S.tween = None
                S.roof_k, S.cut_k = 0.0, 0.0
                apply_view(VIEWS["house"])
                S.view = "house"
            return {"RUNNING_MODAL"}
        cmd(c)
        return {"RUNNING_MODAL"}


class WIFISIM_OT_cmd(bpy.types.Operator):
    bl_idname = "wifisim.cmd"
    bl_label = "WiFi Sim command"
    bl_description = "Change the simulation"
    c: bpy.props.StringProperty()

    def invoke(self, context, event):
        if not S.running:
            bpy.ops.wifisim.run("INVOKE_DEFAULT")
        cmd(self.c)
        return {"FINISHED"}

    def execute(self, context):
        cmd(self.c)
        return {"FINISHED"}


def _btn(layout, text, c, depress=False, icon="NONE"):
    op = layout.operator("wifisim.cmd", text=text, depress=depress, icon=icon)
    op.c = c


class WIFISIM_PT_panel(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "WiFi Sim"
    bl_label = "WiFi Intrusion Simulation"

    def draw(self, context):
        L = self.layout
        r = L.row()
        r.scale_y = 1.5
        r.operator("wifisim.run", text=("Stop simulation (P)" if S.running else "Start simulation (P)"),
                   icon=("PAUSE" if S.running else "PLAY"), depress=S.running)
        r = L.row(align=True)
        _btn(r, "Intro (I)", "intro")
        _btn(r, "House (E)", "exterior")
        _btn(r, "Camera (V)", "view")

        L.label(text="Presets (keys 1-8)")
        g = L.grid_flow(columns=2, align=True)
        for i, (k, nm) in enumerate(PRESETS):
            _btn(g, "%d  %s" % (i + 1, nm), "preset:" + k, depress=(S.preset == k))

        L.label(text="People: %d  (+ / -)" % people_count())
        r = L.row(align=True)
        _btn(r, "- Remove", "remove")
        _btn(r, "+ Add", "add")

        L.label(text="Motion (G H B J X)")
        r = L.row(align=True)
        for nm, m in (("Walk", "walking"), ("Stand", "standing"), ("Sit", "sitting")):
            _btn(r, nm, "motion:" + m)
        r = L.row(align=True)
        _btn(r, "Jump", "motion:jumping")
        _btn(r, "Fall", "motion:fall")

        L.label(text="Noise sources")
        r = L.row(align=True)
        r.scale_y = 1.2
        _btn(r, "Cat ON (C)" if S.cat.active else "Cat OFF (C)", "cat", depress=S.cat.active)
        _btn(r, "Fan ON (F)" if S.fan else "Fan OFF (F)", "fan", depress=S.fan)
        r = L.row()
        r.scale_y = 1.2
        _btn(r, "Next room people ON (T)" if S.neighbors else "Next room people OFF (T)", "neighbors", depress=S.neighbors)

        L.label(text="Control with WASD (Tab)")
        r = L.row(align=True)
        _btn(r, "Auto", "control:-1", depress=S.control == -1)
        for i in range(3):
            _btn(r, "P%d" % (i + 1), "control:%d" % i, depress=S.control == i)
        _btn(r, "Cat", "control:3", depress=S.control == 3)

        L.label(text="Playback")
        r = L.row(align=True)
        _btn(r, "Resume" if S.paused else "Pause", "pause", depress=S.paused)
        for sp in (0.5, 1.0, 2.0):
            _btn(r, "%gx" % sp, "speed:%g" % sp, depress=S.speed == sp)
        r = L.row(align=True)
        _btn(r, "Auto-play (O)", "autoplay", depress=S.autoplay)
        _btn(r, "Reset (R)", "reset")
        r = L.row(align=True)
        _btn(r, "WiFi waves (Q)", "waves", depress=S.show_waves)
        _btn(r, "Key guide (K)", "keys", depress=S.show_keys)
        L.separator()
        col = L.column(align=True)
        col.scale_y = 0.8
        col.label(text="DEMO DATA: not real results", icon="ERROR")
        col.label(text="Keys work with the mouse over the 3D view.")


CLASSES = (WIFISIM_OT_run, WIFISIM_OT_cmd, WIFISIM_PT_panel)
KEYMAPS = []


def add_draw_handlers():
    if RUNTIME["handles"]:
        return
    ns = bpy.app.driver_namespace
    old = getattr(bpy.types.SpaceView3D, "_wifisim_handles", None) or ns.get("wifisim_handles")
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
    ns["wifisim_handles"] = list(RUNTIME["handles"])
    bpy.types.SpaceView3D._wifisim_handles = list(RUNTIME["handles"])
    try:
        p = os.path.join(bpy.utils.system_resource("DATAFILES"), "fonts")
        for nm in ("DejaVuSansMono.woff2", "DejaVuSansMono.ttf", "bmonofont-i18n.ttf.gz"):
            fp = os.path.join(p, nm)
            if os.path.exists(fp):
                fid = blf.load(fp)
                if fid != -1:
                    RUNTIME["mono"] = fid
                    break
    except Exception:
        pass


def remove_draw_handlers():
    for h in RUNTIME["handles"]:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(h, "WINDOW")
        except Exception:
            pass
    RUNTIME["handles"] = []


_AUTO = {"step": 0}


def auto_start():
    """On file open: full-screen the 3D view, show the WiFi Sim tab, start with the intro."""
    try:
        ctx = bpy.context
        win, area, region = find_view3d(ctx)
        if area is None:
            return None
        if _AUTO["step"] == 0:
            _AUTO["step"] = 1
            big = len(win.screen.areas) == 1
            if not big:
                with ctx.temp_override(window=win, area=area, region=region):
                    bpy.ops.screen.screen_full_area(use_hide_panels=False)
                return 0.6
        for r in area.regions:
            if r.type == "UI":
                try:
                    r.active_panel_category = "WiFi Sim"
                except Exception:
                    pass
        with ctx.temp_override(window=win, area=area, region=region):
            if not S.running:
                bpy.ops.wifisim.run("INVOKE_DEFAULT")
    except Exception as e:
        print("WiFi Sim auto start failed:", e)
    return None


def register():
    for old in (getattr(bpy.types.SpaceView3D, "_wifisim_state", None), bpy.app.driver_namespace.get("wifisim_state")):
        if old is not None and old is not S:
            old.running = False
    bpy.types.SpaceView3D._wifisim_state = S
    bpy.app.driver_namespace["wifisim_state"] = S
    bpy.app.driver_namespace["wifisim_cmd"] = cmd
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
        kmi = km.keymap_items.new("wifisim.run", "P", "PRESS")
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


register()  # WIFISIM_AUTOREGISTER
