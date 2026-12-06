# -*- coding: utf-8 -*-
"""Métricas ordinales, de clasificación, calibración, triaje HITL y criterios de éxito."""

from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, mean_absolute_error


def _expected_calibration_error(y_bin: np.ndarray, p_pred: np.ndarray, n_bins: int = 5) -> float:
    """ECE en n_bins uniformes sobre [0, 1] para un umbral binario."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_bin)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (p_pred >= bins[i]) & (p_pred <= bins[i + 1])
        else:
            mask = (p_pred >= bins[i]) & (p_pred < bins[i + 1])
        cnt = int(mask.sum())
        if cnt > 0:
            acc_bin = float(y_bin[mask].mean())
            conf_bin = float(p_pred[mask].mean())
            ece += (cnt / n) * abs(acc_bin - conf_bin)
    return float(ece)


def evaluate_predictions(
    y_pred: np.ndarray,
    p_cum: np.ndarray,
    u_ord: np.ndarray,
    score1: np.ndarray,
    score2: np.ndarray,
    target_score: np.ndarray,
    soft_targets: np.ndarray,
    tau_u: float,
    batch_250_seconds: Optional[float] = None,
) -> Dict:
    """Calcula todas las métricas requeridas por el diseño experimental."""
    y_pred = np.asarray(y_pred, dtype=int)
    s1 = np.asarray(score1, dtype=int)
    s2 = np.asarray(score2, dtype=int)
    y_true = np.asarray(target_score, dtype=int)
    p_cum = np.asarray(p_cum, dtype=np.float64)
    u_ord = np.asarray(u_ord, dtype=np.float64)
    soft_targets = np.asarray(soft_targets, dtype=np.float64)

    qwk_s1 = float(cohen_kappa_score(s1, y_pred, labels=list(range(6)), weights="quadratic"))
    qwk_s2 = float(cohen_kappa_score(s2, y_pred, labels=list(range(6)), weights="quadratic"))
    qwk_avg = 0.5 * (qwk_s1 + qwk_s2)
    qwk_target = float(cohen_kappa_score(y_true, y_pred, labels=list(range(6)), weights="quadratic"))

    mae_target = float(mean_absolute_error(y_true, y_pred))
    mae_s1 = float(mean_absolute_error(s1, y_pred))
    mae_s2 = float(mean_absolute_error(s2, y_pred))

    abs_err = np.abs(y_pred - y_true)
    non_exact_mask = y_pred != y_true
    n_errors = int(non_exact_mask.sum())
    if n_errors > 0:
        pct_errors_within_1 = float((abs_err[non_exact_mask] == 1).mean() * 100.0)
    else:
        pct_errors_within_1 = 100.0
    pct_all_within_1 = float((abs_err <= 1).mean() * 100.0)

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=list(range(6)), average="macro", zero_division=0))
    f1_per_cls = f1_score(y_true, y_pred, labels=list(range(6)), average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(6)))

    # Probabilidades acumulativas verdaderas contra Target_Score y contra soft_targets
    thresholds = np.arange(1, 6)
    hard_cum = (y_true[:, None] >= thresholds[None, :]).astype(np.float64)
    rps_target = float(np.mean((p_cum - hard_cum) ** 2))
    rps_soft = float(np.mean((p_cum - soft_targets) ** 2))

    brier_hard = {}
    brier_soft = {}
    ece_hard = {}
    for k in range(5):
        brier_hard[f"p>={k+1}"] = round(float(np.mean((p_cum[:, k] - hard_cum[:, k]) ** 2)), 4)
        brier_soft[f"p>={k+1}"] = round(float(np.mean((p_cum[:, k] - soft_targets[:, k]) ** 2)), 4)
        ece_hard[f"p>={k+1}"] = round(_expected_calibration_error(hard_cum[:, k], p_cum[:, k], n_bins=5), 4)

    # Triaje HITL
    rev_mask = u_ord > tau_u
    auto_mask = ~rev_mask
    mae_auto = float(abs_err[auto_mask].mean()) if auto_mask.any() else None
    mae_rev = float(abs_err[rev_mask].mean()) if rev_mask.any() else None

    intervals = [(0.0, 0.15), (0.15, 0.25), (0.25, 0.35), (0.35, 1.01)]
    mae_by_interval: List[Dict] = []
    for lo, hi in intervals:
        if lo == 0.0:
            m = (u_ord >= lo) & (u_ord <= hi)
            label = f"[{lo:.2f}, {hi:.2f}]"
        else:
            m = (u_ord > lo) & (u_ord <= hi)
            label = f"({lo:.2f}, {min(hi, 1.0):.2f}]"
        cnt = int(m.sum())
        mae_by_interval.append(
            {
                "interval": label,
                "count": cnt,
                "mae": round(float(abs_err[m].mean()), 4) if cnt > 0 else None,
            }
        )

    # Criterios de éxito del informe
    sprag_baseline_acc = 56.11
    target_acc = round(sprag_baseline_acc * 1.10, 2)  # 61.72%
    criteria = {
        "superacion_linea_base_acc_>=61.72%": "cumplido" if (acc * 100.0) >= target_acc else "no_cumplido",
        "acuerdo_ordinal_qwk_promedio_>=0.75": "cumplido" if qwk_avg >= 0.75 else "no_cumplido",
        "error_marginal_mae_<0.50": "cumplido" if mae_target < 0.50 else "no_cumplido",
        "errores_no_exactos_en_+-1_>=80%": "cumplido" if pct_errors_within_1 >= 80.0 else "no_cumplido",
        "equilibrio_macro_f1_>=0.50": "cumplido" if macro_f1 >= 0.50 else "no_cumplido",
        "triaje_incertidumbre_mae_rev>mae_auto": (
            "cumplido" if (mae_rev is not None and mae_auto is not None and mae_rev > mae_auto) else "no_cumplido"
        ),
        "eficiencia_250_respuestas_<180s": (
            "no_evaluable"
            if batch_250_seconds is None
            else ("cumplido" if batch_250_seconds < 180.0 else "no_cumplido")
        ),
    }

    return {
        "n_samples": int(len(y_true)),
        "qwk_score1": round(qwk_s1, 4),
        "qwk_score2": round(qwk_s2, 4),
        "qwk_avg": round(qwk_avg, 4),
        "qwk_target": round(qwk_target, 4),
        "mae_target": round(mae_target, 4),
        "mae_score1": round(mae_s1, 4),
        "mae_score2": round(mae_s2, 4),
        "accuracy_pct": round(acc * 100.0, 2),
        "macro_f1": round(macro_f1, 4),
        "f1_per_class": {str(i): round(float(f1_per_cls[i]), 4) for i in range(6)},
        "n_non_exact_errors": n_errors,
        "pct_errors_within_1": round(pct_errors_within_1, 2),
        "pct_all_within_1": round(pct_all_within_1, 2),
        "rps_target": round(rps_target, 4),
        "rps_soft": round(rps_soft, 4),
        "brier_per_threshold_hard": brier_hard,
        "brier_per_threshold_soft": brier_soft,
        "ece_per_threshold_hard": ece_hard,
        "hitl_triage": {
            "tau_u": round(float(tau_u), 4),
            "n_reviewed": int(rev_mask.sum()),
            "n_auto": int(auto_mask.sum()),
            "review_rate_pct": round(float(rev_mask.mean() * 100.0), 2),
            "mae_auto": round(mae_auto, 4) if mae_auto is not None else None,
            "mae_reviewed": round(mae_rev, 4) if mae_rev is not None else None,
            "mae_by_uord_interval": mae_by_interval,
        },
        "batch_250_seconds": round(float(batch_250_seconds), 4) if batch_250_seconds is not None else None,
        "success_criteria_status": criteria,
        "confusion_matrix": cm.tolist(),
    }
