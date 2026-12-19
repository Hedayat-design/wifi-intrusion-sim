"""
Controller: web control panel for the simulation.

Serves the panel at http://localhost:8001 and turns button clicks into
MQTT commands on sim/control. It also caches the latest engine status,
ground truth and detection result so the panel can show them.

Run:  uvicorn controller:app --port 8001
"""
import json
import os
import shutil
import threading
import time

import paho.mqtt.client as mqtt
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

BASE = os.path.dirname(os.path.abspath(__file__))
CFG = json.load(open(os.path.join(BASE, "config.json")))
T = CFG["topics"]
UPLOAD_DIR = os.path.join(BASE, CFG["csi"]["upload_dir"])
os.makedirs(UPLOAD_DIR, exist_ok=True)

ALLOWED = {"preset", "add_person", "remove_person", "set_motion", "cat", "fan",
           "source", "pause", "resume", "speed", "autoplay", "clear", "lock_motion"}

latest = {"status": None, "truth": None, "result": None, "updated": None}
lock = threading.Lock()

client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="sim-controller")


def on_connect(c, u, flags, rc, props=None):
    for key in ("status", "truth", "result"):
        c.subscribe(T[key])


def on_message(c, u, msg):
    key = {T["status"]: "status", T["truth"]: "truth", T["result"]: "result"}.get(msg.topic)
    if not key:
        return
    try:
        with lock:
            latest[key] = json.loads(msg.payload)
            latest["updated"] = time.time()
    except ValueError:
        pass


client.on_connect, client.on_message = on_connect, on_message
MQTT_HOST = os.environ.get("MQTT_HOST", CFG["mqtt"]["host"])
MQTT_PORT = int(os.environ.get("MQTT_PORT", CFG["mqtt"]["port"]))
client.connect_async(MQTT_HOST, MQTT_PORT)  # retries until the broker is up
client.loop_start()

app = FastAPI(title="Simulation controller")


@app.get("/")
def panel():
    return FileResponse(os.path.join(BASE, "static", "control_panel.html"))


@app.post("/api/cmd")
def send_cmd(cmd: dict):
    if cmd.get("cmd") not in ALLOWED:
        raise HTTPException(400, f"Unknown command: {cmd.get('cmd')}")
    client.publish(T["control"], json.dumps(cmd))
    return {"sent": cmd}


@app.post("/api/upload")
def upload(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(400, "Upload a .csv file of CSI amplitudes (one packet per row).")
    name = os.path.basename(file.filename)
    path = os.path.join(UPLOAD_DIR, name)
    with open(path, "wb") as out:
        shutil.copyfileobj(file.file, out)
    client.publish(T["control"], json.dumps({"cmd": "source", "mode": "upload", "file": path}))
    return {"saved": name}


@app.get("/api/state")
def state():
    with lock:
        return dict(latest)
