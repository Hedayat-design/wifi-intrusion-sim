"""
Inference pipeline without MQTT: buffers -> models -> Stage A fusion -> detect/result message.

service.py wraps this with MQTT; simulate_offline.py drives it from the scenario engine without a broker.
Every second (config inference.decision_period_s) decide() looks at:
  - the last 2 s of CSI packets, resampled to 100 Hz and Hampel-filtered exactly as in training
      Random Forest  -> WiFi presence probability
      CNN-BiLSTM     -> people count (0-3) and motion
  - the radar frames of the last second
      LD2410C -> present if >= ld2410c_min_fraction of frames say presence
      LD2450  -> median number of targets
and applies CLAUDE.md section 7 (weights and thresholds from config "fusion").
"""
from __future__ import annotations

import sys
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "training"
if str(TRAINING) not in sys.path:
    sys.path.insert(0, str(TRAINING))      # preprocess / features / model (the RF file pickles features.Featurizer)

from preprocess import hampel, normalise_windows  # noqa: E402


# ------------------------------------------------------------------------------ models
class WifiModels:
    """Random Forest for presence probability, CNN-BiLSTM for count and motion."""

    def __init__(self, rf_path: Path, cnn_path: Path, motion_classes: list[str] | None = None):
        import joblib
        import torch
        from model import load as load_cnn

        self.torch = torch
        b = joblib.load(rf_path)
        self.fz, self.rf = b["featurizer"], b["presence"]
        self.rf.n_jobs = 1                                  # one window at a time: threads only cost time
        self.pp = b["preprocess"]
        self.cnn, ck = load_cnn(cnn_path)
        self.norm = ck["cnn_config"]["normalisation"]
        self.motions = ck["motions"]
        self.motion_classes = motion_classes
        # the ESP32 domain: whatever domain the 52-subcarrier datasets were mapped to in training
        self.domain = next(iter(v for k, v in ck["dataset_domains"].items() if k != "csibench"))
        self.n_features = self.cnn.domains[self.domain]
        self.versions = {"rf": b.get("run_id"), "cnn": ck.get("run_id")}

    def predict(self, window: np.ndarray) -> dict:
        """window: (200, 52) raw amplitude at 100 Hz, already Hampel-filtered."""
        t0 = time.perf_counter()
        p_present = float(self.rf.predict_proba(self.fz.transform(window))[0, list(self.rf.classes_).index(1)])
        x = normalise_windows(window, self.norm)[None].astype(np.float32)
        with self.torch.no_grad():
            out = self.cnn(self.torch.from_numpy(x), self.domain)
        count_p = self.torch.softmax(out["count"], 1)[0].numpy()
        res = {"wifi_presence_prob": p_present, "wifi_count": int(count_p.argmax()),
               "wifi_count_probs": [round(float(v), 3) for v in count_p]}
        if "motion" in out:
            logits = out["motion"][0].clone()
            for k, name in enumerate(self.motions):          # only motions the system reports (config)
                if self.motion_classes and name not in self.motion_classes:
                    logits[k] = float("-inf")
            res["motion"] = self.motions[int(logits.argmax())]
        res["model_ms"] = (time.perf_counter() - t0) * 1000
        return res


# ------------------------------------------------------------------------------ buffers
class CSIBuffer:
    """Recent CSI packets. Times are the packets' own 'ts', so sender and receiver clocks need not agree."""

    def __init__(self, cfg_inf: dict, pp: dict):
        self.cfg, self.pp = cfg_inf, pp
        self.buf: deque = deque()
        self.last_source = None

    def add(self, ts: float, amp: list, source: str | None) -> None:
        self.buf.append((float(ts), np.asarray(amp, np.float32)))
        self.last_source = source
        while self.buf and self.buf[-1][0] - self.buf[0][0] > 3 * self.cfg["window_s"]:
            self.buf.popleft()

    def window(self) -> tuple[np.ndarray | None, str]:
        """Last window_s seconds resampled to target_hz, or (None, reason)."""
        if not self.buf:
            return None, "no CSI received"
        if self.cfg["ignore_synthetic_csi"] and self.last_source == "synthetic":
            return None, "CSI is synthetic (no real recording for this scene): WiFi not used"
        t_end = self.buf[-1][0]
        pts = [(t, a) for t, a in self.buf if t >= t_end - self.cfg["window_s"] - 0.5]   # margin for Hampel
        n_feat = self.cfg["expected_subcarriers"]
        pts = [(t, a) for t, a in pts if a.shape == (n_feat,)]
        recent = [t for t, _ in pts if t >= t_end - self.cfg["window_s"]]
        if len(recent) < self.cfg["min_packets_per_window"]:
            return None, f"too few CSI packets with {n_feat} subcarriers in the last {self.cfg['window_s']:g} s"
        t = np.array([p[0] for p in pts])
        a = np.stack([p[1] for p in pts])
        order = np.argsort(t, kind="stable")
        t, a = t[order], a[order]
        keep = np.concatenate([[True], np.diff(t) > 0])          # drop duplicate timestamps
        t, a = t[keep], a[keep]
        hz, n = self.pp["target_hz"], self.pp["window"]
        grid = t_end - np.arange(int((t_end - t[0]) * hz) + 1)[::-1] / hz    # 100 Hz grid ending at t_end
        if len(grid) < n:
            return None, "not enough CSI history yet"
        res = np.stack([np.interp(grid, t, a[:, j]) for j in range(a.shape[1])], axis=1).astype(np.float32)
        res = hampel(res, self.pp["hampel_half_window"], self.pp["hampel_sigmas"])   # margin absorbs edge effects
        return res[-n:], "ok"


class RadarBuffer:
    def __init__(self, window_s: float):
        self.window_s = window_s
        self.buf: deque = deque()

    def add(self, frame: dict) -> None:
        self.buf.append(frame)
        while self.buf and self.buf[-1]["ts"] - self.buf[0]["ts"] > 5 * self.window_s:
            self.buf.popleft()

    def recent(self) -> list[dict]:
        if not self.buf:
            return []
        t_end = self.buf[-1]["ts"]
        return [f for f in self.buf if f["ts"] > t_end - self.window_s]


# ------------------------------------------------------------------------------ fusion
class Fusion:
    """Stage A fusion + decision rules (CLAUDE.md section 7). Keeps the state that spans windows."""

    def __init__(self, cfg: dict):
        self.c = cfg
        self.streak = 0                     # consecutive windows with presence
        self.ld2450_hist: deque = deque(maxlen=cfg["count_override_stable_windows"])

    def decide(self, wifi: dict | None, ld2410c: int | None, ld2450_targets: int | None,
               renormalise: bool = False) -> dict:
        """renormalise=True: weights of the inputs present are rescaled to sum to 1 (ablation runs, where a
        sensor is switched off on purpose)."""
        c = self.c
        terms = []
        if wifi is not None:
            terms.append((c["w_wifi"], wifi["wifi_presence_prob"]))
        if ld2410c is not None:
            terms.append((c["w_ld2410c"], float(ld2410c)))
        if ld2450_targets is not None:
            terms.append((c["w_ld2450"], float(ld2450_targets >= 1)))
        if not terms:
            conf = 0.0
        elif renormalise or (wifi is None and c["renormalise_if_wifi_missing"]):
            conf = sum(w * v for w, v in terms) / sum(w for w, _ in terms)
        else:
            conf = sum(w * v for w, v in terms)
        presence = conf >= c["presence_threshold"]

        # count: WiFi count, overridden by LD2450 when its count is stable and within max_diff
        if ld2450_targets is not None:
            self.ld2450_hist.append(ld2450_targets)
        stable = (len(self.ld2450_hist) == self.ld2450_hist.maxlen and len(set(self.ld2450_hist)) == 1)
        count = wifi["wifi_count"] if wifi is not None else None
        count_source = "wifi"
        if stable:
            ld = self.ld2450_hist[-1]
            # LD2450 losing a still person must not cancel a detection: with presence above the threshold the
            # override may not lower the count to 0 (team decision, Dec 17 2026; config count_override_can_zero)
            blocked = presence and ld == 0 and not c.get("count_override_can_zero", True)
            if not blocked and (count is None or abs(ld - count) <= c["count_override_max_diff"]):
                if ld != count:
                    count_source = "ld2450"
                count = ld
        if count is None:
            count, count_source = (ld2450_targets or 0), "ld2450"

        # consistency rules
        if presence and count == 0 and c["count_zero_clears_presence"]:
            presence = False
        if not presence:
            count = 0
        motion = wifi.get("motion") if (presence and wifi is not None) else None
        self.streak = self.streak + 1 if presence else 0
        intrusion = self.streak >= c["intrusion_consecutive"]
        return {"presence": bool(presence), "person_count": int(count), "motion": motion,
                "confidence": round(float(conf), 3), "intrusion": bool(intrusion),
                "count_source": count_source}


def radar_summary(ld2410c_frames: list[dict], ld2450_frames: list[dict], min_fraction: float):
    a = None
    if ld2410c_frames:
        a = int(np.mean([f.get("presence", 0) for f in ld2410c_frames]) >= min_fraction)
    b = None
    if ld2450_frames:
        b = int(np.median([len(f.get("targets", [])) for f in ld2450_frames]))
    return a, b


class Pipeline:
    """Everything the service needs: feed messages in, call decide() once per decision period."""

    def __init__(self, cfg: dict, use: dict | None = None, models: WifiModels | None = None):
        """use: which inputs take part, e.g. {"wifi": True, "ld2410c": True, "ld2450": True} (ablation).
        models: pass already-loaded models to reuse them across pipelines."""
        self.cfg = cfg
        inf = cfg["inference"]
        self.models = models or WifiModels(ROOT / inf["rf_model"], ROOT / inf["cnn_model"], inf.get("motion_classes"))
        self.csi = CSIBuffer(inf, self.models.pp)
        self.ld2410c = RadarBuffer(cfg["fusion"]["radar_window_s"])
        self.ld2450 = RadarBuffer(cfg["fusion"]["radar_window_s"])
        self.fusion = Fusion(cfg["fusion"])
        self.use = {"wifi": True, "ld2410c": True, "ld2450": True, **(use or {})}
        self.last_note = ""

    def on_csi(self, msg: dict) -> None:
        self.csi.add(msg["ts"], msg["amp"], msg.get("source"))

    def on_ld2410c(self, msg: dict) -> None:
        self.ld2410c.add(msg)

    def on_ld2450(self, msg: dict) -> None:
        self.ld2450.add(msg)

    def decide(self, now: float | None = None, live: dict | None = None) -> dict:
        """live: inputs that are currently arriving (the service marks silent ones False)."""
        on = {k: self.use[k] and (live or {}).get(k, True) for k in self.use}
        wifi = None
        if on["wifi"]:
            win, self.last_note = self.csi.window()
            if win is not None:
                wifi = self.models.predict(win)
        elif self.use["wifi"]:
            self.last_note = "no CSI packets in the last few seconds"
        a, b = radar_summary(self.ld2410c.recent() if on["ld2410c"] else [],
                             self.ld2450.recent() if on["ld2450"] else [],
                             self.cfg["fusion"]["ld2410c_min_fraction"])
        r = self.fusion.decide(wifi, a, b, renormalise=not all(self.use.values()))
        ts = time.time() if now is None else now
        return {
            "timestamp": datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="milliseconds"),
            **{k: r[k] for k in ("presence", "person_count", "motion", "confidence", "intrusion")},
            "sources": {"wifi": None if wifi is None else round(wifi["wifi_presence_prob"], 3),
                        "ld2410c": a, "ld2450_targets": b},
            "count_source": r["count_source"],
            "wifi_count": None if wifi is None else wifi["wifi_count"],
            "csi_source": self.csi.last_source,
            "note": "" if wifi is not None or not self.use["wifi"] else self.last_note,
            "model_ms": None if wifi is None else round(wifi["model_ms"], 1),
        }
