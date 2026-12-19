"""
Dashboard server: live simulation view and scene controls.

Subscribes to every topic of the system, keeps the latest message of each, derives an event log and
live agreement counters (system output vs ground truth), and pushes a snapshot to the browser about
10 times a second (Server-Sent Events). Scene buttons publish on sim/control, like the simulation's
own control panel. Nothing here generates sensor data: every value shown comes from the scenario
engine, the radar simulators or the inference service.

Run from the repo root (PowerShell):
    .\\.venv\\Scripts\\python.exe -m uvicorn --app-dir dashboard server:app --port 8000
then open http://localhost:8000

Environment: MQTT_HOST / MQTT_PORT (broker), CONFIG_PATH (default simulation/config.json),
DATA_DIR (default data/, uploads go to DATA_DIR/uploads), REPORTS_DIR (default reports/).
Public hosting (deploy/README.md): PUBLIC_MODE=1 adds per-visitor rate limits, blocks the "live" CSI source
(no ESP32 can reach the private broker), and caps uploads (UPLOAD_MAX_MB, default 5) and open live streams
(MAX_STREAMS, default 100). Every command is rebuilt from known fields in all modes.
"""
from __future__ import annotations

import asyncio
import json
import os
import threading
import time
import uuid
from collections import deque
from pathlib import Path

import paho.mqtt.client as mqtt
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CONFIG_PATH = Path(os.environ.get("CONFIG_PATH", ROOT / "simulation" / "config.json"))
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "data"))
REPORTS_DIR = Path(os.environ.get("REPORTS_DIR", ROOT / "reports"))
CFG = json.loads(CONFIG_PATH.read_text())
T = CFG["topics"]

STALE_S = 3.0              # a service silent for this long is shown as offline
SETTLE_S = 3.0             # windows this soon after a scene change are not counted (the model sees the last 2 s)
PUSH_S = 0.1               # browser update period
ALLOWED = {"preset", "add_person", "remove_person", "set_motion", "cat", "fan",
           "source", "pause", "resume", "speed", "autoplay", "clear", "lock_motion"}
# must match simulation/scenario_engine.py PRESETS / MOTIONS
PRESETS = [
    {"name": "empty", "label": "Empty room", "hint": "0 people"},
    {"name": "walk1", "label": "1 person walking", "hint": "1 walking"},
    {"name": "two", "label": "2 people", "hint": "2 walking"},
    {"name": "three", "label": "3 people", "hint": "3 walking"},
    {"name": "still", "label": "Sitting still", "hint": "1 sitting"},
    {"name": "fan", "label": "Fan only", "hint": "false-trigger test"},
    {"name": "cat", "label": "Cat only", "hint": "false-trigger test"},
    {"name": "pcat", "label": "Person + cat", "hint": "1 walking + cat"},
]
MOTIONS = ["walking", "standing", "sitting", "fall"]
LABEL = {p["name"]: p["label"] for p in PRESETS}

PUBLIC = os.environ.get("PUBLIC_MODE", "0").strip().lower() in ("1", "true", "yes")
UPLOAD_MAX = int(float(os.environ.get("UPLOAD_MAX_MB", "5")) * 1024 * 1024)
UPLOAD_KEEP = 20           # oldest uploads beyond this are deleted
MAX_STREAMS = int(os.environ.get("MAX_STREAMS", "100"))
RATE = {"cmd": (4, 1.0), "upload": (2, 60.0), "reset": (2, 10.0)}   # per visitor: max events per window (s)
RATE_ALL = (30, 1.0)       # all visitors together, commands per second


class RateLimiter:
    """Sliding-window limits per visitor and in total (public mode only)."""

    def __init__(self):
        self.hits: dict[tuple, deque] = {}
        self.lock = threading.Lock()

    def allow(self, key: tuple, n: int, window: float) -> bool:
        now = time.time()
        with self.lock:
            q = self.hits.setdefault(key, deque())
            while q and now - q[0] > window:
                q.popleft()
            if len(q) >= n:
                return False
            q.append(now)
            if len(self.hits) > 5000:   # forget idle visitors
                for k in [k for k, v in self.hits.items() if not v or now - v[-1] > 300]:
                    del self.hits[k]
            return True


limiter = RateLimiter()


def visitor(request: Request) -> str:
    # behind the CyberPanel / OpenLiteSpeed proxy the visitor's address is the LAST X-Forwarded-For entry (added by
    # the proxy; earlier entries come from the visitor and can be faked). The app port is bound to 127.0.0.1 only.
    # Behind Cloudflare the last entry is a Cloudflare edge (shared by many visitors), so Cloudflare's own header wins.
    cf = request.headers.get("cf-connecting-ip", "").strip()
    if cf:
        return cf
    fwd = request.headers.get("x-forwarded-for", "")
    return fwd.split(",")[-1].strip() or (request.client.host if request.client else "?")


def limit(request: Request, kind: str) -> None:
    if not PUBLIC:
        return
    n, window = RATE[kind]
    if not limiter.allow((kind, visitor(request)), n, window) or (
            kind == "cmd" and not limiter.allow(("cmd-all",), *RATE_ALL)):
        raise HTTPException(429, "Too many requests: wait a moment and try again.")


def clean_cmd(c: dict) -> dict:
    """Rebuild a command from known fields only, so nothing else reaches the engine (e.g. a file path)."""
    name = c.get("cmd") if isinstance(c, dict) else None
    if name not in ALLOWED:
        raise HTTPException(400, f"Unknown command: {name}")
    out: dict = {"cmd": name}
    if name == "preset":
        if c.get("name") not in LABEL:
            raise HTTPException(400, "Unknown preset")
        out["name"] = c["name"]
    elif name == "set_motion":
        if c.get("motion") not in MOTIONS:
            raise HTTPException(400, "Unknown motion")
        out["motion"] = c["motion"]
    elif name == "lock_motion":
        if c.get("motion") is not None and c.get("motion") not in MOTIONS:
            raise HTTPException(400, "Unknown motion")
        out["motion"] = c.get("motion")
    elif name in ("cat", "fan", "autoplay"):
        out["on"] = bool(c.get("on"))
    elif name == "speed":
        try:
            out["value"] = max(0.25, min(4.0, float(c.get("value", 1.0))))
        except (TypeError, ValueError):
            raise HTTPException(400, "Speed must be a number")
    elif name == "source":
        mode = c.get("mode")
        if mode not in ("replay", "upload", "live"):
            raise HTTPException(400, "Unknown CSI source")
        if mode == "live" and PUBLIC:
            raise HTTPException(403, "Live ESP32 input is off on the public server (the broker is private).")
        out["mode"] = mode   # no file: a new upload file is set only by /api/upload
    return out
KEYS = ("status", "truth", "result", "ld2410c", "ld2450")


def describe_scene(s: dict) -> str:
    n = s.get("people", 0)
    parts = ["empty room" if n == 0 else f"{n} {'person' if n == 1 else 'people'} {s.get('motion') or ''}".strip()]
    if s.get("cat"):
        parts.append("cat")
    if s.get("fan"):
        parts.append("fan on")
    return ", ".join(parts)


class Hub:
    """Latest messages, event log and live counters. All access under self.lock."""

    def __init__(self):
        self.lock = threading.Lock()
        self.latest = {k: None for k in KEYS}
        self.rx = {k: 0.0 for k in (*KEYS, "csi")}
        self.csi_times: deque = deque()
        self.csi_info = {"source": None, "subcarriers": None, "node": None}
        self.csi_amps: deque = deque(maxlen=100)   # last ~1 s of amplitude vectors (for csi.activity)
        self.events: deque = deque(maxlen=500)
        self.event_id = 0
        self.mqtt_connected = False
        self.alive = {"engine": False, "inference": False, "csi": False}
        self.prev_status: dict | None = None
        self.prev_result: dict | None = None
        self.scene_changed_at = 0.0
        self.mismatch_streak = 0
        self.reset_stats()

    # ---------------------------------------------------------------- helpers
    def event(self, level: str, cat: str, msg: str) -> None:
        self.event_id += 1
        self.events.append({"id": self.event_id, "ts": time.time(), "level": level, "cat": cat, "msg": msg})

    def reset_stats(self) -> None:
        self.stats = {"since": time.time(), "n": 0, "presence_ok": 0, "count_ok": 0, "motion_n": 0,
                      "motion_ok": 0, "empty_n": 0, "false_alarms": 0, "present_n": 0, "missed": 0}

    # ---------------------------------------------------------------- messages
    def on_status(self, s: dict) -> None:
        p = self.prev_status
        scene = (s.get("people"), s.get("motion") if s.get("people") else None, s.get("cat"), s.get("fan"))
        if p is None:
            self.event("info", "scene", f"Scene: {describe_scene(s)}")
            self.scene_changed_at = time.time()
        else:
            old = (p.get("people"), p.get("motion") if p.get("people") else None, p.get("cat"), p.get("fan"))
            if scene != old:
                name = LABEL.get(s.get("preset"))
                self.event("info", "scene", f"Scene: {describe_scene(s)}" + (f" (preset '{name}')" if name else ""))
                self.scene_changed_at = time.time()
            if s.get("source") != p.get("source"):
                self.event("info", "system", f"CSI source: {s.get('source')}")
            if s.get("paused") != p.get("paused"):
                self.event("info", "system", "Simulation paused" if s.get("paused") else "Simulation resumed")
            if s.get("autoplay") != p.get("autoplay"):
                self.event("info", "system", "Auto-play on" if s.get("autoplay") else "Auto-play off")
            if s.get("speed") != p.get("speed"):
                self.event("info", "system", f"Speed {s.get('speed')}x")
            if s.get("csi_file") != p.get("csi_file") and s.get("csi_file"):
                self.event("info", "system", f"CSI recording: {s.get('csi_file')}")
        if s.get("csi_synthetic") and not (p or {}).get("csi_synthetic"):
            self.event("warn", "system", f"No real recording for '{s.get('csi_bucket')}': CSI is SYNTHETIC and the "
                                         "WiFi model ignores it")
        self.prev_status = s

    def on_result(self, r: dict) -> None:
        p = self.prev_result or {}
        truth = self.latest["truth"]
        truth_ok = truth is not None and time.time() - self.rx["truth"] < STALE_S
        n, conf = r.get("person_count"), r.get("confidence", 0)
        if r.get("intrusion") and not p.get("intrusion"):
            extra = " - ground truth is EMPTY (false alarm)" if truth_ok and not truth.get("presence") else ""
            self.event("alert", "detection", f"INTRUSION: {n} {'person' if n == 1 else 'people'}, "
                                             f"confidence {conf:.2f}{extra}")
        elif p.get("intrusion") and not r.get("intrusion"):
            self.event("ok", "detection", "Intrusion cleared, room clear")
        elif r.get("presence") and not p.get("presence"):
            self.event("warn", "detection", f"Presence detected (confidence {conf:.2f}), confirming...")
        elif p.get("presence") and not r.get("presence"):
            self.event("ok", "detection", "Presence ended before confirmation")
        if r.get("presence") and p.get("presence"):
            if n != p.get("person_count"):
                src = "LD2450 override" if r.get("count_source") == "ld2450" else "CNN"
                self.event("info", "detection", f"Count {p.get('person_count')} -> {n} ({src})")
            if r.get("motion") != p.get("motion") and r.get("motion"):
                self.event("info", "detection", f"Motion: {r.get('motion')}")
        if r.get("note") and r.get("note") != p.get("note"):
            self.event("warn", "system", f"WiFi not used: {r['note']}")

        # live agreement with ground truth (skip the first seconds after a scene change)
        if truth_ok and time.time() - self.scene_changed_at >= SETTLE_S:
            st = self.stats
            st["n"] += 1
            st["presence_ok"] += r.get("presence") == truth.get("presence")
            st["count_ok"] += r.get("person_count") == truth.get("people")
            if truth.get("presence") and r.get("presence") and truth.get("motion"):
                st["motion_n"] += 1
                st["motion_ok"] += r.get("motion") == truth.get("motion")
            if truth.get("presence"):
                st["present_n"] += 1
                st["missed"] += not r.get("presence")
            else:
                st["empty_n"] += 1
                st["false_alarms"] += bool(r.get("intrusion"))
            if r.get("presence") != truth.get("presence"):
                self.mismatch_streak += 1
                if self.mismatch_streak == 3:
                    self.event("warn", "check", "System and ground truth disagree for 3 s: system says "
                               f"{'present' if r.get('presence') else 'empty'}, truth is "
                               f"{'present' if truth.get('presence') else 'empty'}")
            else:
                self.mismatch_streak = 0
        self.prev_result = r

    def on_csi(self, d: dict, now: float) -> None:
        self.csi_times.append(now)
        while self.csi_times and now - self.csi_times[0] > 1.0:
            self.csi_times.popleft()
        amp = d.get("amp") or []
        self.csi_info = {"source": d.get("source"), "subcarriers": len(amp), "node": d.get("node")}
        if amp:
            self.csi_amps.append([float(a) for a in amp])

    def csi_activity(self) -> float | None:
        """How much the received CSI amplitude varies over the last ~1 s (mean over subcarriers of std / mean).
        Measured from the packets actually received; the 3D view draws the router-ESP32 link ripple from it."""
        rows = list(self.csi_amps)
        if len(rows) < 20:
            return None
        n = min(len(r) for r in rows)
        total, used = 0.0, 0
        for k in range(n):
            col = [r[k] for r in rows]
            m = sum(col) / len(col)
            if m <= 1e-9:
                continue
            total += (sum((v - m) ** 2 for v in col) / len(col)) ** 0.5 / m
            used += 1
        return round(total / used, 4) if used else None

    # ---------------------------------------------------------------- liveness
    def check_alive(self) -> None:
        now = time.time()
        while self.csi_times and now - self.csi_times[0] > 1.0:
            self.csi_times.popleft()
        names = {"engine": "Scenario engine", "inference": "Inference service", "csi": "CSI stream"}
        for k, key in (("engine", "status"), ("inference", "result"), ("csi", "csi")):
            up = self.rx[key] > 0 and now - self.rx[key] < STALE_S
            if up != self.alive[k]:
                if up:
                    self.event("ok", "system", f"{names[k]} online")
                else:
                    self.event("warn" if k != "csi" else "info", "system",
                               f"{names[k]} stopped sending" + (" (paused or live mode without an ESP32?)"
                                                                if k == "csi" else ""))
                self.alive[k] = up

    def snapshot(self, after_event: int = 0) -> dict:
        now = time.time()
        return {
            "server_time": now,
            "mqtt_connected": self.mqtt_connected,
            **{k: self.latest[k] for k in KEYS},
            "age_s": {k: (round(now - v, 2) if v else None) for k, v in self.rx.items()},
            "alive": dict(self.alive),
            "csi": {**self.csi_info, "rate_hz": len(self.csi_times),
                    "activity": self.csi_activity() if self.csi_times else None},
            "stats": dict(self.stats),
            "settle_s": SETTLE_S,
            "events": [e for e in self.events if e["id"] > after_event],
            "event_id": self.event_id,
        }


hub = Hub()


# ------------------------------------------------------------------------- MQTT
def on_connect(c, u, flags, rc, props=None):
    for key in (*KEYS, "csi"):
        c.subscribe(T[key])
    with hub.lock:
        hub.mqtt_connected = True
        hub.event("ok", "system", "Connected to MQTT broker")


def on_disconnect(c, u, flags, rc, props=None):
    with hub.lock:
        if hub.mqtt_connected:
            hub.event("warn", "system", "Lost connection to MQTT broker, retrying")
        hub.mqtt_connected = False


TOPIC_KEY = {T[k]: k for k in (*KEYS, "csi")}


def on_message(c, u, msg):
    key = TOPIC_KEY.get(msg.topic)
    if key is None:
        return
    try:
        data = json.loads(msg.payload)
    except ValueError:
        return
    now = time.time()
    with hub.lock:
        hub.rx[key] = now
        if key == "csi":
            hub.on_csi(data, now)
            return
        hub.latest[key] = data
        if key == "status":
            hub.on_status(data)
        elif key == "result":
            hub.on_result(data)


client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"dashboard-{os.getpid()}")
client.on_connect, client.on_disconnect, client.on_message = on_connect, on_disconnect, on_message
MQTT_HOST = os.environ.get("MQTT_HOST", CFG["mqtt"]["host"])
MQTT_PORT = int(os.environ.get("MQTT_PORT", CFG["mqtt"]["port"]))
client.connect_async(MQTT_HOST, MQTT_PORT)        # retries until the broker is up
client.loop_start()


def liveness_loop():
    while True:
        time.sleep(1.0)
        with hub.lock:
            hub.check_alive()


threading.Thread(target=liveness_loop, daemon=True).start()

# ------------------------------------------------------------------------- HTTP
app = FastAPI(title="Intrusion detection dashboard")
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


@app.get("/")
def index():
    return FileResponse(HERE / "static" / "index.html")


@app.get("/api/config")
def config():
    inf = CFG.get("inference", {})
    return {
        "room": CFG["room"], "radar_model": CFG["radar_model"], "fusion": CFG.get("fusion", {}),
        "inference": {k: inf.get(k) for k in ("decision_period_s", "window_s", "expected_subcarriers")},
        "presets": PRESETS, "motions": MOTIONS, "stale_s": STALE_S, "topics": T,
        "mqtt": {"host": "private", "port": None} if PUBLIC else {"host": MQTT_HOST, "port": MQTT_PORT},
        "public": PUBLIC,
    }


@app.get("/api/state")
def state():
    with hub.lock:
        return hub.snapshot(max(0, hub.event_id - 200))


streams = {"open": 0}


@app.get("/api/stream")
async def stream(request: Request):
    if streams["open"] >= MAX_STREAMS:
        raise HTTPException(503, "Too many viewers right now: try again in a minute.")

    async def gen():
        streams["open"] += 1
        try:
            with hub.lock:
                last = max(0, hub.event_id - 200)
            while not await request.is_disconnected():
                with hub.lock:
                    snap = hub.snapshot(last)
                last = snap["event_id"]
                yield f"data: {json.dumps(snap)}\n\n"
                await asyncio.sleep(PUSH_S)
        finally:
            streams["open"] -= 1
    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/cmd")
def send_cmd(cmd: dict, request: Request):
    clean = clean_cmd(cmd)
    limit(request, "cmd")
    if not hub.mqtt_connected:
        raise HTTPException(503, "Not connected to the MQTT broker" + ("" if PUBLIC else f" at {MQTT_HOST}:{MQTT_PORT}"))
    client.publish(T["control"], json.dumps(clean))
    return {"sent": clean}


@app.post("/api/upload")
def upload(request: Request, file: UploadFile = File(...)):
    limit(request, "upload")
    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(400, "Upload a .csv file of CSI amplitudes (one packet per row).")
    body = file.file.read(UPLOAD_MAX + 1)
    if len(body) > UPLOAD_MAX:
        raise HTTPException(413, f"File too large (limit {UPLOAD_MAX // (1024 * 1024)} MB).")
    folder = DATA_DIR / "uploads"
    folder.mkdir(parents=True, exist_ok=True)
    # own file name (never the visitor's), so an upload can't overwrite another file or escape the folder
    stem = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in Path(file.filename).stem)[:40] or "upload"
    path = folder / f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}-{stem}.csv"
    path.write_bytes(body)
    old = sorted(folder.glob("*.csv"), key=lambda p: p.stat().st_mtime)[:-UPLOAD_KEEP]
    for p in old:
        try:
            p.unlink()
        except OSError:
            pass
    client.publish(T["control"], json.dumps({"cmd": "source", "mode": "upload", "file": str(path)}))
    with hub.lock:
        hub.event("info", "system", f"Uploaded {path.name}, CSI source switched to upload")
    return {"saved": path.name}


@app.post("/api/stats/reset")
def reset_stats(request: Request):
    limit(request, "reset")
    with hub.lock:
        hub.reset_stats()
        hub.event("info", "check", "Agreement counters reset")
    return {"ok": True}


@app.get("/api/results")
def results():
    """Measured test-split results, generated by training/make_tables.py (tables only, no graphs)."""
    out = {}
    for name in ("model_comparison", "system_eval", "rf_baseline", "cnn_bilstm"):
        f = REPORTS_DIR / "tables" / f"{name}.md"
        if f.exists():
            out[name] = {"markdown": f.read_text(encoding="utf-8"), "modified": f.stat().st_mtime}
    return {"available": bool(out), "tables": out}
