"""Pure-NumPy Macenko (2009) H&E stain normalizer."""

from __future__ import annotations

import numpy as np


class MacenkoNormalizer:
    """Normalize H&E histology patches to a standard optical-density reference."""

    def __init__(self, Io: float = 240.0, alpha: float = 1.0, beta: float = 0.15) -> None:
        self.Io = Io
        self.alpha = alpha
        self.beta = beta
        self.HERef = np.array([[0.5626, 0.2159], [0.7201, 0.8012], [0.4062, 0.5581]])
        self.maxCRef = np.array([1.9705, 1.0308])

    def __call__(self, img_np: np.ndarray) -> np.ndarray:
        h, w, _ = img_np.shape
        img = img_np.reshape((-1, 3)).astype(np.float32)
        od = -np.log((img + 1.0) / self.Io)
        od_hat = od[~np.any(od < self.beta, axis=1)]
        if len(od_hat) < 50:
            return img_np

        _, eigvecs = np.linalg.eigh(np.cov(od_hat.T))
        t_hat = od_hat @ eigvecs[:, 1:3]
        phi = np.arctan2(t_hat[:, 1], t_hat[:, 0])
        min_phi = np.percentile(phi, self.alpha)
        max_phi = np.percentile(phi, 100 - self.alpha)

        v_min = eigvecs[:, 1:3] @ np.array([np.cos(min_phi), np.sin(min_phi)])
        v_max = eigvecs[:, 1:3] @ np.array([np.cos(max_phi), np.sin(max_phi)])
        he = np.array([v_min, v_max]).T if v_min[0] > v_max[0] else np.array([v_max, v_min]).T

        conc, _, _, _ = np.linalg.lstsq(he, od.T, rcond=None)
        p99 = np.percentile(conc, 99, axis=1)
        max_c = np.where(p99 < 1e-5, 1.0, p99)
        inorm = self.Io * np.exp(-self.HERef @ (conc * (self.maxCRef / max_c)[:, None]))
        return np.clip(inorm.T, 0, 255).astype(np.uint8).reshape(h, w, 3)
