# -*- coding: utf-8 -*-
"""Diagrama B (Componente 2e): Decodificador ordinal (distribución 0..5, mediana, E[Y|X], C±1 y U_ord)."""

from typing import Dict

import numpy as np


def decode_ordinal_probabilities(p_cum: np.ndarray) -> Dict[str, np.ndarray]:
    """Reconstruye distribución de 6 clases y métricas de decisión/incertidumbre desde p1..p5 monótonas.

    Supuesto de implementación para U_ord (no especificado explícitamente en el informe):
    U_ord(X) = (1/5) * suma_{j=0..5} pi_j * |j - nota_final|, en rango [0, 1].
    """
    n = p_cum.shape[0]
    if n == 0:
        return {
            "class_probs": np.zeros((0, 6), dtype=np.float64),
            "nota_final": np.zeros(0, dtype=int),
            "expected_score": np.zeros(0, dtype=np.float64),
            "c_pm1": np.zeros(0, dtype=np.float64),
            "u_ord": np.zeros(0, dtype=np.float64),
        }

    p = np.asarray(p_cum, dtype=np.float64)
    pi = np.zeros((n, 6), dtype=np.float64)
    pi[:, 0] = 1.0 - p[:, 0]
    for k in range(1, 5):
        pi[:, k] = p[:, k - 1] - p[:, k]
    pi[:, 5] = p[:, 4]

    # Seguridad numérica por punto flotante
    pi = np.clip(pi, 0.0, 1.0)
    row_sums = np.clip(pi.sum(axis=1, keepdims=True), 1e-12, None)
    pi = pi / row_sums

    # Mediana predictiva: primera nota cuya probabilidad acumulada <= j alcanza 0.5
    cdf = np.cumsum(pi, axis=1)
    nota_final = np.argmax(cdf >= 0.5 - 1e-9, axis=1).astype(int)

    # Valor esperado E[Y|X] = sum_{k=1..5} p_k = sum_{j=0..5} j * pi_j
    classes = np.arange(6, dtype=np.float64)[None, :]
    expected_score = np.sum(pi * classes, axis=1)

    # Probabilidad acumulada dentro de ±1 punto de la nota mediana predicha
    dist = np.abs(classes - nota_final[:, None])
    c_pm1 = np.sum(pi * (dist <= 1.0), axis=1)

    # Desviación absoluta esperada normalizada respecto a la mediana: U_ord in [0, 1]
    u_ord = np.sum(pi * dist, axis=1) / 5.0

    return {
        "class_probs": pi,
        "nota_final": nota_final,
        "expected_score": expected_score,
        "c_pm1": c_pm1,
        "u_ord": u_ord,
    }
