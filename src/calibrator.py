# -*- coding: utf-8 -*-
"""Diagrama B (Componente 2d): Calibrador por umbral (Platt scaling) + monotonía estricta PAVA."""

from typing import Dict, List

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def enforce_decreasing_monotonicity_pava(probs: np.ndarray) -> np.ndarray:
    """Aplica PAVA (Pool Adjacent Violators) por fila para forzar p1 >= p2 >= p3 >= p4 >= p5."""
    out = np.empty_like(probs, dtype=np.float64)
    for row_idx in range(probs.shape[0]):
        y = np.asarray(probs[row_idx], dtype=np.float64)
        # PAVA no creciente: equivalente a PAVA creciente sobre -y
        blocks: List[List[float]] = []  # [sum_val, count]
        for val in -y:
            blocks.append([float(val), 1])
            while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
                b2 = blocks.pop()
                blocks[-1][0] += b2[0]
                blocks[-1][1] += b2[1]
        reconstructed = []
        for s_val, cnt in blocks:
            reconstructed.extend([-(s_val / cnt)] * cnt)
        out[row_idx] = np.clip(np.asarray(reconstructed, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    return out


class ThresholdPlattCalibrator:
    """Ajusta escala (temperatura inversa a_k) y sesgo c_k por umbral usando solo validación."""

    def __init__(self, l2_reg: float = 0.05):
        self.l2_reg = l2_reg
        self.scales_ = np.ones(5, dtype=np.float64)
        self.biases_ = np.zeros(5, dtype=np.float64)
        self.is_fitted_ = False

    def fit(self, val_logits: np.ndarray, val_soft_targets: np.ndarray) -> "ThresholdPlattCalibrator":
        """Optimiza (a_k, c_k) por umbral minimizando BCE con regularización L2 en validación."""
        self.scales_ = np.ones(5, dtype=np.float64)
        self.biases_ = np.zeros(5, dtype=np.float64)

        for k in range(5):
            z = val_logits[:, k].astype(np.float64)
            d = val_soft_targets[:, k].astype(np.float64)

            def objective(params: np.ndarray) -> float:
                a, c = params[0], params[1]
                adj = a * z + c
                # Estabilidad numérica para log(1 + exp(adj))
                bce = np.mean(np.logaddexp(0.0, adj) - d * adj)
                reg = self.l2_reg * ((a - 1.0) ** 2 + c ** 2)
                return float(bce + reg)

            res = minimize(
                objective,
                x0=np.array([1.0, 0.0], dtype=np.float64),
                bounds=[(0.1, 5.0), (-5.0, 5.0)],
                method="L-BFGS-B",
            )
            self.scales_[k] = float(res.x[0])
            self.biases_[k] = float(res.x[1])

        self.is_fitted_ = True
        return self

    def transform(self, logits: np.ndarray) -> np.ndarray:
        """Aplica calibración por umbral y fuerza monotonía p1 >= p2 >= p3 >= p4 >= p5."""
        if logits.shape[0] == 0:
            return np.zeros((0, 5), dtype=np.float64)
        scaled = logits.astype(np.float64) * self.scales_[None, :] + self.biases_[None, :]
        raw_probs = expit(scaled)
        return enforce_decreasing_monotonicity_pava(raw_probs)

    def get_params_dict(self) -> Dict:
        return {
            "method": "Per-threshold Platt scaling (a_k * z_k + c_k) + PAVA monotonicity",
            "l2_reg": self.l2_reg,
            "scales_a_k": [round(float(x), 4) for x in self.scales_],
            "biases_c_k": [round(float(x), 4) for x in self.biases_],
        }
