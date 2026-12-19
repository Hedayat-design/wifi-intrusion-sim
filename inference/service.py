"""
Inference service: subscribes to the sensor topics, runs the models + Stage A fusion once per second and
publishes the decision on detect/result (CLAUDE.md sections 3 and 7).

Run from the repo root (broker and scenario engine running):
    python inference/service.py
Environment: MQTT_HOST / MQTT_PORT override the broker address; CONFIG_PATH overrides the config file
(default simulation/config.json, the same file the engine and controller read).
"""
from __future__ import annotations

import json
import os
import signal
import threading
import time
from pathlib import Path

import paho.mqtt.client as mqtt

from pipeline import ROOT, Pipeline

CONFIG_PATH = Path(os.environ.get("CONFIG_PATH", ROOT / "simulation" / "config.json"))
CFG = json.loads(CONFIG_PATH.read_text())
T = CFG["topics"]
STALE_S = 3.0          # an input that sent nothing for this long is treated as absent


def main() -> None:
    pipe = Pipeline(CFG)
    lock = threading.Lock()
    last_rx = {"wifi": 0.0, "ld2410c": 0.0, "ld2450": 0.0}
    handlers = {T["csi"]: ("wifi", pipe.on_csi), T["ld2410c"]: ("ld2410c", pipe.on_ld2410c),
                T["ld2450"]: ("ld2450", pipe.on_ld2450)}

    def on_connect(c, u, flags, rc, props=None):
        for topic in handlers:
            c.subscribe(topic)
        print("inference connected, listening on", ", ".join(handlers), flush=True)

    def on_message(c, u, msg):
        key, fn = handlers.get(msg.topic, (None, None))
        if fn is None:
            return
        try:
            data = json.loads(msg.payload)
        except ValueError:
            return
        with lock:
            fn(data)
            last_rx[key] = time.time()

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="inference")
    client.on_connect, client.on_message = on_connect, on_message
    host = os.environ.get("MQTT_HOST", CFG["mqtt"]["host"])
    port = int(os.environ.get("MQTT_PORT", CFG["mqtt"]["port"]))
    client.connect_async(host, port)                    # retries until the broker is up
    client.loop_start()
    print(f"connecting to MQTT broker at {host}:{port}; models rf={pipe.models.versions['rf']} "
          f"cnn={pipe.models.versions['cnn']}", flush=True)

    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *a: stop.set())
    signal.signal(signal.SIGTERM, lambda *a: stop.set())
    period = CFG["inference"]["decision_period_s"]
    next_t = time.time() + period
    waiting_printed = False
    while not stop.is_set():
        stop.wait(max(0.0, next_t - time.time()))
        next_t += period
        now = time.time()
        live = {k: now - v < STALE_S for k, v in last_rx.items()}
        if not any(live.values()):
            if not waiting_printed:
                print("waiting for sensor data...", flush=True)
                waiting_printed = True
            continue
        waiting_printed = False
        with lock:
            result = pipe.decide(now, live)
        client.publish(T["result"], json.dumps(result))
        print(f"{time.strftime('%H:%M:%S', time.localtime(now))}  presence={int(result['presence'])} count={result['person_count']} "
              f"motion={result['motion'] or '-':8s} conf={result['confidence']:.2f} "
              f"intrusion={int(result['intrusion'])}  wifi={result['sources']['wifi']} "
              f"ld2410c={result['sources']['ld2410c']} ld2450={result['sources']['ld2450_targets']}"
              + (f"  [{result['note']}]" if result["note"] else ""), flush=True)
    client.loop_stop()
    client.disconnect()


if __name__ == "__main__":
    main()
