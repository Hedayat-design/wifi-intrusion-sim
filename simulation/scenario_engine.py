"""
Scenario engine: the "virtual room".

Listens for commands from the controller (MQTT topic sim/control) and
publishes live sensor streams exactly as real devices would:
  sensors/esp32/csi   CSI amplitude rows (replayed real recordings)
  sensors/ld2410c     simulated LD2410C presence frames
  sensors/ld2450      simulated LD2450 target frames
  sim/truth           ground truth (for the dashboard and evaluation only)
  sim/status          engine state (for the controller panel)

Run:  python scenario_engine.py
"""
import csv
import functools
import glob
import json
import math
import os
import random
import threading
import time

import numpy as np
import paho.mqtt.client as mqtt

CFG = json.load(open(os.path.join(os.path.dirname(__file__), "config.json")))
T = CFG["topics"]
W, D = CFG["room"]["width_m"], CFG["room"]["depth_m"]
RM = CFG["radar_model"]
MOTIONS = ["walking", "standing", "sitting", "fall"]

PRESETS = {
    "empty": dict(people=0, motion="walking", cat=False, fan=False),
    "walk1": dict(people=1, motion="walking", cat=False, fan=False),
    "two":   dict(people=2, motion="walking", cat=False, fan=False),
    "three": dict(people=3, motion="walking", cat=False, fan=False),
    "still": dict(people=1, motion="sitting", cat=False, fan=False),
    "fan":   dict(people=0, motion="walking", cat=False, fan=True),
    "cat":   dict(people=0, motion="walking", cat=True, fan=False),
    "pcat":  dict(people=1, motion="walking", cat=True, fan=False),
}


def rnd_point(margin=0.4):
    return [random.uniform(margin, W - margin), random.uniform(margin, D - margin)]


class Room:
    """Ground-truth state of the virtual room. All changes go through the lock."""

    def __init__(self):
        self.lock = threading.Lock()
        self.people = []          # dicts: pos, target
        self.motion = "walking"
        self.cat = None           # dict: pos, target, wait
        self.fan = False
        self.source = "replay"    # replay | upload | live
        self.upload_file = None
        self.paused = False
        self.speed = 1.0
        # AUTOPLAY=1 starts with auto-play on (hosted demo: the first visitor sees scenes changing)
        self.autoplay = os.environ.get("AUTOPLAY", "0").strip().lower() in ("1", "true", "yes")
        self.preset = "empty"
        self.csi_file = None
        self.csi_synthetic = False
        self.motion_lock = None   # e.g. "fall" for the dashboard's rescue demo: every scene uses this motion

    # ---- commands -------------------------------------------------------
    def apply_preset(self, name):
        p = PRESETS[name]
        self.people = [self._new_person() for _ in range(p["people"])]
        self.motion = self.motion_lock or p["motion"]
        self.cat = self._new_cat() if p["cat"] else None
        self.fan = p["fan"]
        self.preset = name

    def _new_person(self):
        return {"pos": rnd_point(), "target": rnd_point()}

    def _new_cat(self):
        return {"pos": rnd_point(0.2), "target": rnd_point(0.2), "wait": 0}

    def handle(self, msg):
        cmd = msg.get("cmd")
        with self.lock:
            if cmd == "preset" and msg.get("name") in PRESETS:
                self.apply_preset(msg["name"])
            elif cmd == "add_person" and len(self.people) < 3:
                self.people.append(self._new_person()); self.preset = "custom"
            elif cmd == "remove_person" and self.people:
                self.people.pop(); self.preset = "custom"
            elif cmd == "set_motion" and msg.get("motion") in MOTIONS:
                if self.motion_lock and msg["motion"] != self.motion_lock:
                    print("motion is locked to", self.motion_lock, "- ignored:", msg)
                    return
                self.motion = msg["motion"]; self.preset = "custom"
            elif cmd == "lock_motion" and (msg.get("motion") in MOTIONS or msg.get("motion") is None):
                self.motion_lock = msg.get("motion")
                if self.motion_lock:
                    self.motion = self.motion_lock
            elif cmd == "cat":
                self.cat = self._new_cat() if msg.get("on") else None; self.preset = "custom"
            elif cmd == "fan":
                self.fan = bool(msg.get("on")); self.preset = "custom"
            elif cmd == "source" and msg.get("mode") in ("replay", "upload", "live"):
                if msg.get("file") and not in_upload_dir(msg["file"]):   # only files in csi.upload_dir may be streamed
                    print("upload file outside", CFG["csi"]["upload_dir"], "- ignored:", msg)
                    return
                self.source = msg["mode"]
                if msg.get("file"):
                    self.upload_file = msg["file"]
            elif cmd == "pause":
                self.paused = True
            elif cmd == "resume":
                self.paused = False
            elif cmd == "speed":
                self.speed = max(0.25, min(4.0, float(msg.get("value", 1.0))))
            elif cmd == "autoplay":
                self.autoplay = bool(msg.get("on"))
            elif cmd == "clear":
                self.apply_preset("empty")
            else:
                print("unknown command:", msg)
                return
        print("command:", msg)

    # ---- motion of people and cat (10 Hz) -------------------------------
    def step(self, dt):
        with self.lock:
            moving = self.motion in ("walking",)
            for p in self.people:
                if not moving:
                    continue
                self._walk(p, 1.0 * dt)
            if self.cat:
                c = self.cat
                if c["wait"] > 0:
                    c["wait"] -= dt
                else:
                    if self._walk(c, 2.0 * dt, margin=0.2) and random.random() < 0.5:
                        c["wait"] = random.uniform(1.0, 4.0)   # cat sits for a while

    def _walk(self, ent, dist, margin=0.4):
        """Move toward target. Returns True when the target is reached."""
        (x, y), (tx, ty) = ent["pos"], ent["target"]
        d = math.hypot(tx - x, ty - y)
        if d < 0.1:
            ent["target"] = rnd_point(margin)
            return True
        ent["pos"] = [x + (tx - x) / d * dist, y + (ty - y) / d * dist]
        return False

    def csi_bucket(self):
        """Folder name of real recordings that match the current scene."""
        n = len(self.people)
        if n == 0:
            base = "0p"
        else:
            base = f"{n}p_{self.motion}"
        return base + ("_cat" if self.cat else "") + ("_fan" if self.fan else "")

    def truth(self):
        with self.lock:
            return {
                "ts": time.time(),
                "people": len(self.people),
                "presence": len(self.people) > 0,
                "motion": self.motion if self.people else None,
                "cat": self.cat is not None,
                "fan": self.fan,
                "positions_m": [[round(v, 2) for v in p["pos"]] for p in self.people],
                "cat_position_m": [round(v, 2) for v in self.cat["pos"]] if self.cat else None,
                "preset": self.preset,
            }


# ---- radar simulators -----------------------------------------------------
def ld2410c_frame(room):
    m = RM["ld2410c"]
    with room.lock:
        people, motion, cat, fan = list(room.people), room.motion, room.cat, room.fan
    hits = []
    for p in people:
        prob = m["p_detect_moving_person"] if motion == "walking" else m["p_detect_still_person"]
        if random.random() < prob:
            hits.append(p["pos"])
    if cat and cat["wait"] <= 0 and random.random() < m["p_detect_cat"]:
        hits.append(cat["pos"])
    if fan and random.random() < m["p_false_trigger_fan"]:
        hits.append([W - 0.5, D - 0.5])
    radar = (W / 2, 0.0)
    dists = [math.hypot(h[0] - radar[0], h[1] - radar[1]) for h in hits]
    dists = [d for d in dists if d <= m["range_m"]]
    present = bool(dists)
    return {
        "ts": time.time(),
        "presence": int(present),
        "moving": int(present and motion == "walking"),
        "still": int(present and motion != "walking"),
        "distance_cm": int((min(dists) + random.gauss(0, m["distance_noise_m"])) * 100) if present else 0,
    }


def ld2450_frame(room):
    m = RM["ld2450"]
    with room.lock:
        people, motion, cat = list(room.people), room.motion, room.cat
    targets = []
    for p in people:
        prob = m["p_track_moving_person"] if motion == "walking" else m["p_track_still_person"]
        if random.random() < prob:
            targets.append(p["pos"])
    if cat and cat["wait"] <= 0 and random.random() < m["p_track_cat"]:
        targets.append(cat["pos"])
    targets = targets[: m["max_targets"]]
    out = []
    for x, y in targets:
        n = m["position_noise_m"]
        out.append({
            "x_mm": int((x - W / 2 + random.gauss(0, n)) * 1000),   # radar at centre of near wall
            "y_mm": int((y + random.gauss(0, n)) * 1000),
            "speed_cms": int(random.uniform(20, 80)) if motion == "walking" else 0,
        })
    return {"ts": time.time(), "targets": out}


# ---- CSI streaming ---------------------------------------------------------
def in_upload_dir(path):
    """True only for a .csv file inside csi.upload_dir (stops a sim/control message from streaming any file)."""
    d = CFG["csi"]["upload_dir"]   # relative to the working folder (dashboard) or to this file (controller.py)
    bases = {os.path.normcase(os.path.realpath(b)) for b in (d, os.path.join(os.path.dirname(os.path.abspath(__file__)), d))}
    real = os.path.normcase(os.path.realpath(str(path)))
    for base in bases:
        try:
            if real.endswith(".csv") and os.path.commonpath([base, real]) == base:
                return True
        except ValueError:   # different drives (Windows)
            pass
    return False


def find_recording(room):
    """Pick a real recording matching the scene; fall back step by step."""
    if room.source == "upload" and room.upload_file and in_upload_dir(room.upload_file) and os.path.exists(room.upload_file):
        return room.upload_file
    bucket = room.csi_bucket()
    candidates = [bucket,
                  bucket.replace("_fan", ""),
                  bucket.replace("_cat", "").replace("_fan", "")]
    for c in candidates:
        files = glob.glob(os.path.join(CFG["csi"]["replay_dir"], c, "*.csv"))
        if files:
            return random.choice(files)
    return None


def load_csv(path, max_cols=512):
    """Numeric rows of a CSV. Bad files (binary, uneven rows, too wide) give None instead of stopping the stream."""
    rows = []
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for r in csv.reader(f):
                if not r or len(r) > max_cols:
                    continue
                try:
                    rows.append([float(v) for v in r])
                except ValueError:
                    continue   # skip header / bad lines
    except (OSError, csv.Error) as e:
        print("could not read", path, "-", e)
        return None
    if not rows:
        return None
    width = max(set(map(len, rows)), key=[len(r) for r in rows].count)   # keep rows of the most common width
    rows = [r for r in rows if len(r) == width]
    data = np.array(rows, dtype=np.float32)
    return data if np.isfinite(data).all() else np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)


@functools.lru_cache(maxsize=6)
def load_csv_cached(path, mtime):
    """Recently used recordings stay in memory (a few MB each): re-parsing a CSV on every scene change stalled the
    100 Hz stream for seconds on a small server. mtime is part of the key, so a changed file is read again."""
    return load_csv(path)


def csi_loop(room, client):
    rate = CFG["csi"]["rate_hz"]
    current_key, data, i = None, None, 0
    while True:
        if room.paused or room.source == "live":
            # live: a real ESP32 publishes to the same topic; engine stays quiet
            time.sleep(0.1)
            continue
        key = (room.source, room.upload_file, room.csi_bucket())
        if key != current_key:
            path = find_recording(room)
            data = load_csv_cached(path, os.path.getmtime(path)) if path else None
            room.csi_file, room.csi_synthetic = path, data is None
            current_key, i = key, 0
        if data is not None:
            amp = data[i % len(data)]
            i += 1
        else:
            # No matching real recording: clearly-flagged synthetic placeholder
            amp = np.random.normal(20, 1, CFG["csi"]["synthetic_subcarriers"]).astype(np.float32)
        client.publish(T["csi"], json.dumps({
            "ts": time.time(), "node": "esp32-virtual-01",
            "source": "synthetic" if data is None else room.source,
            "amp": [round(float(v), 3) for v in amp],
        }))
        time.sleep(1.0 / (rate * room.speed))


def autoplay_loop(room):
    while True:
        if not room.autoplay:
            time.sleep(0.2)
            continue
        for name, secs in CFG["autoplay"]:
            if not room.autoplay:
                break
            with room.lock:
                room.apply_preset(name)
            print("autoplay ->", name)
            end = time.time() + secs
            while time.time() < end and room.autoplay:
                time.sleep(0.1)


def main():
    room = Room()
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="scenario-engine")

    def on_connect(c, u, flags, rc, props=None):
        c.subscribe(T["control"])
        print("engine connected, listening on", T["control"])

    def on_message(c, u, msg):
        try:
            room.handle(json.loads(msg.payload))
        except Exception as e:
            print("bad command:", e)

    client.on_connect, client.on_message = on_connect, on_message
    MQTT_HOST = os.environ.get("MQTT_HOST", CFG["mqtt"]["host"])
    MQTT_PORT = int(os.environ.get("MQTT_PORT", CFG["mqtt"]["port"]))
    client.connect_async(MQTT_HOST, MQTT_PORT)  # retries until the broker is up
    client.loop_start()
    print("connecting to MQTT broker at %s:%s" % (MQTT_HOST, MQTT_PORT))

    threading.Thread(target=csi_loop, args=(room, client), daemon=True).start()
    threading.Thread(target=autoplay_loop, args=(room,), daemon=True).start()

    dt = 1.0 / CFG["radar_rate_hz"]
    last_status = 0.0
    while True:
        if not room.paused:
            room.step(dt * room.speed)
            client.publish(T["ld2410c"], json.dumps(ld2410c_frame(room)))
            client.publish(T["ld2450"], json.dumps(ld2450_frame(room)))
        if time.time() - last_status >= 1.0:
            last_status = time.time()
            truth = room.truth()
            client.publish(T["truth"], json.dumps(truth))
            client.publish(T["status"], json.dumps({
                **truth,
                "source": room.source, "paused": room.paused, "speed": room.speed,
                "autoplay": room.autoplay, "motion_lock": room.motion_lock,
                "csi_file": os.path.basename(room.csi_file) if room.csi_file else None,
                "csi_synthetic": room.csi_synthetic,
                "csi_bucket": room.csi_bucket(),
            }), retain=True)
        time.sleep(dt)


if __name__ == "__main__":
    main()
