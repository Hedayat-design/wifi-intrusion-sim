"""
Hand-made features for the Random Forest baseline (CLAUDE.md section 6, model 1): PCA + STFT.

Per window (200 steps x 52 subcarriers, raw Hampel-filtered amplitude, NOT normalised):
  1. remove each subcarrier's mean inside the window (keeps only the variation over time)
  2. project onto the first K principal components, fitted on TRAINING windows only
  3. STFT of each PC time series -> mean power in frequency bands (motion speed signature)
  4. plus simple variation statistics of the raw window (how much the channel moves at all)

The same Featurizer object is saved with the model so inference computes identical features.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import stft


class Featurizer:
    def __init__(self, cfg: dict, fs: float = 100.0):
        self.k = cfg["pca_components"]
        self.nperseg = cfg["stft_nperseg"]
        self.noverlap = cfg["stft_noverlap"]
        self.bands = [tuple(b) for b in cfg["bands_hz"]]
        self.fit_rows = cfg["pca_fit_rows"]
        self.seed = cfg.get("seed", 42)
        self.fs = fs
        self.components_: np.ndarray | None = None      # (F, K)

    # ------------------------------------------------------------------ fitting
    def fit(self, X: np.ndarray) -> "Featurizer":
        """X: (n, T, F) training windows. PCA on window-centred rows (subsampled to bound memory)."""
        rng = np.random.default_rng(self.seed)
        n, T, F = X.shape
        per_win = max(1, self.fit_rows // n)
        rows = []
        for i in range(n):
            w = X[i].astype(np.float32)
            w = w - w.mean(axis=0)
            rows.append(w[rng.choice(T, size=min(per_win, T), replace=False)])
        R = np.concatenate(rows)
        cov = R.T @ R / len(R)
        vals, vecs = np.linalg.eigh(cov)
        order = np.argsort(vals)[::-1][: self.k]
        self.components_ = vecs[:, order].astype(np.float32)
        self.explained_ = (vals[order] / vals.sum()).tolist()
        return self

    # ------------------------------------------------------------------ features
    def feature_names(self) -> list[str]:
        names = []
        for p in range(self.k):
            names.append(f"pc{p + 1}_std")
            names += [f"pc{p + 1}_band_{lo:g}-{hi:g}Hz" for lo, hi in self.bands]
        names += ["sc_std_mean", "sc_std_median", "sc_std_max", "cv_mean", "absdiff_rel",
                  "eig1_ratio", "eig2_ratio"]
        return names

    def transform(self, X: np.ndarray, batch: int = 512) -> np.ndarray:
        """X: (n, T, F) or (T, F) -> (n, n_features) float32."""
        if self.components_ is None:
            raise RuntimeError("Featurizer is not fitted")
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 2:
            X = X[None]
        return np.concatenate([self._transform(X[i:i + batch]) for i in range(0, len(X), batch)])

    def _transform(self, X: np.ndarray) -> np.ndarray:
        mean = X.mean(axis=1, keepdims=True)                 # (n, 1, F)
        Xc = X - mean
        pcs = Xc @ self.components_                          # (n, T, K)

        f, _, Z = stft(np.transpose(pcs, (0, 2, 1)), fs=self.fs, nperseg=self.nperseg,
                       noverlap=self.noverlap, axis=-1, boundary=None, padded=False)
        power = (np.abs(Z) ** 2).mean(axis=-1)               # (n, K, freqs)
        feats = []
        pc_std = pcs.std(axis=1)                             # (n, K)
        for p in range(self.k):
            feats.append(pc_std[:, p:p + 1])
            for lo, hi in self.bands:
                sel = (f >= lo) & (f < hi)
                feats.append(np.log10(power[:, p, sel].mean(axis=-1, keepdims=True) + 1e-8))

        sd = X.std(axis=1)                                   # (n, F) temporal std per subcarrier
        mu = np.maximum(mean[:, 0, :], 1e-6)
        absdiff = np.abs(np.diff(X, axis=1)).mean(axis=(1, 2)) / mu.mean(axis=1)
        sv = np.linalg.svd(Xc, compute_uv=False) ** 2        # (n, min(T, F)) window-local eigenvalues
        tot = np.maximum(sv.sum(axis=1), 1e-8)
        feats += [sd.mean(axis=1, keepdims=True), np.median(sd, axis=1, keepdims=True),
                  sd.max(axis=1, keepdims=True), (sd / mu).mean(axis=1, keepdims=True),
                  absdiff[:, None], (sv[:, 0] / tot)[:, None], (sv[:, 1] / tot)[:, None]]
        return np.concatenate(feats, axis=1).astype(np.float32)
