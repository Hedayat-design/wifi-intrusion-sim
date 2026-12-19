"""
Common CSI preprocessing (CLAUDE.md section 5), shared by training, replay preparation and inference.

  amplitude -> Hampel filter -> resample to 100 Hz -> 2 s windows (200 steps), 50% overlap
  -> per-window normalisation (applied when windows are used, not when they are stored)

Windows are stored WITHOUT normalisation so that feature-based models (Random Forest) can still
use absolute signal variance, which is a strong presence cue. Call normalise_windows() before
feeding windows to a neural network; the inference service must call the same function.
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

US_WRAP = 2 ** 32   # ESP32 local_timestamp is a 32-bit microsecond counter


def unwrap_timestamps_us(ts: np.ndarray) -> np.ndarray:
    """ESP32 local_timestamp (us, 32-bit, may be printed signed and may wrap) -> seconds from 0."""
    ts = np.asarray(ts, dtype=np.int64)
    d = np.diff(ts) % US_WRAP            # a wrap (or signed overflow) becomes a small positive step
    return np.concatenate([[0], np.cumsum(d)]).astype(np.float64) / 1e6


def hampel(x: np.ndarray, half_window: int = 5, n_sigmas: float = 3.0) -> np.ndarray:
    """Hampel outlier filter along time (axis 0), independently per subcarrier. x: (T, F)."""
    x = np.asarray(x, dtype=np.float32)
    if len(x) < 2 * half_window + 1:
        return x.copy()
    padded = np.pad(x, ((half_window, half_window), (0, 0)), mode="edge")
    out = x.copy()
    step = 20000                         # chunk over time to bound memory on 10-minute recordings
    for s in range(0, len(x), step):
        e = min(len(x), s + step)
        win = sliding_window_view(padded[s:e + 2 * half_window], 2 * half_window + 1, axis=0)  # (n, F, W)
        med = np.median(win, axis=-1)
        mad = np.median(np.abs(win - med[..., None]), axis=-1)
        bad = np.abs(x[s:e] - med) > n_sigmas * 1.4826 * mad
        out[s:e][bad] = med[bad]
    return out


def split_at_gaps(t: np.ndarray, max_gap_s: float) -> list[tuple[int, int]]:
    """Index ranges [start, end) of runs without a packet gap longer than max_gap_s."""
    cuts = np.where(np.diff(t) > max_gap_s)[0] + 1
    bounds = [0, *cuts.tolist(), len(t)]
    return [(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b - a > 1]


def resample(t: np.ndarray, x: np.ndarray, hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Linear interpolation of x (T, F), sampled at times t (s), onto a uniform grid at `hz`."""
    grid = np.arange(t[0], t[-1], 1.0 / hz)
    out = np.empty((len(grid), x.shape[1]), dtype=np.float32)
    for j in range(x.shape[1]):
        out[:, j] = np.interp(grid, t, x[:, j])
    return grid, out


def to_uniform(t: np.ndarray, amp: np.ndarray, cfg: dict) -> list[tuple[np.ndarray, np.ndarray]]:
    """Hampel + resample one recording. Returns a list of gap-free (grid_times_s, amp_100hz) segments."""
    amp = hampel(amp, cfg["hampel_half_window"], cfg["hampel_sigmas"])
    segs = []
    for a, b in split_at_gaps(t, cfg["max_gap_s"]):
        g, y = resample(t[a:b], amp[a:b], cfg["target_hz"])
        if len(g) >= cfg["window"]:
            segs.append((g, y))
    return segs


def make_windows(x: np.ndarray, window: int, hop: int) -> tuple[np.ndarray, np.ndarray]:
    """Cut (T, F) into (n, window, F) windows. Returns windows and their start indices."""
    if len(x) < window:
        return np.empty((0, window, x.shape[1]), np.float32), np.empty(0, int)
    starts = np.arange(0, len(x) - window + 1, hop)
    return np.stack([x[s:s + window] for s in starts]), starts


def normalise_windows(X: np.ndarray, mode: str = "window_zscore") -> np.ndarray:
    """Per-sample normalisation. X: (n, T, F) or (T, F).

    window_zscore      : one mean / std per window (keeps the subcarrier profile and relative motion)
    subcarrier_zscore  : mean / std per subcarrier within each window
    """
    X = np.asarray(X, dtype=np.float32)
    single = X.ndim == 2
    if single:
        X = X[None]
    if mode == "window_zscore":
        mu = X.mean(axis=(1, 2), keepdims=True)
        sd = X.std(axis=(1, 2), keepdims=True)
    elif mode == "subcarrier_zscore":
        mu = X.mean(axis=1, keepdims=True)
        sd = X.std(axis=1, keepdims=True)
    else:
        raise ValueError(f"unknown normalisation mode: {mode}")
    X = (X - mu) / np.maximum(sd, 1e-6)
    return X[0] if single else X
