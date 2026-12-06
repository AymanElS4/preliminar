# -*- coding: utf-8 -*-
"""Diagrama B (Componente 3): Compuerta Human-in-the-Loop (HITL) y calibración de tau_U."""

from typing import Dict, List

import numpy as np


def select_tau_u_on_validation(
    val_u_ord: np.ndarray,
    val_y_pred: np.ndarray,
    val_y_true: np.ndarray,
    tau_min: float = 0.15,
    tau_max: float = 0.35,
    step: float = 0.01,
    min_review_rate: float = 0.08,
    max_review_rate: float = 0.40,
) -> Dict:
    """Selecciona tau_U en [0.15, 0.35] usando solo validación.

    Criterio explícito: maximizar la separación (MAE_derivadas - MAE_auto) manteniendo
    la tasa de derivación dentro de [8%, 40%] para equilibrar carga docente y reducción de error.
    """
    candidates = np.round(np.arange(tau_min, tau_max + 1e-9, step), 4)
    abs_err = np.abs(val_y_pred - val_y_true).astype(np.float64)

    grid_records: List[Dict] = []
    feasible: List[Dict] = []

    for tau in candidates:
        rev_mask = val_u_ord > tau
        rev_rate = float(rev_mask.mean())
        auto_mask = ~rev_mask
        mae_rev = float(abs_err[rev_mask].mean()) if rev_mask.any() else None
        mae_auto = float(abs_err[auto_mask].mean()) if auto_mask.any() else None
        separation = (mae_rev - mae_auto) if (mae_rev is not None and mae_auto is not None) else -999.0

        rec = {
            "tau_u": float(tau),
            "review_rate": round(rev_rate, 4),
            "n_reviewed": int(rev_mask.sum()),
            "n_auto": int(auto_mask.sum()),
            "mae_auto": round(mae_auto, 4) if mae_auto is not None else None,
            "mae_reviewed": round(mae_rev, 4) if mae_rev is not None else None,
            "mae_separation": round(separation, 4) if separation > -900 else None,
        }
        grid_records.append(rec)
        if min_review_rate <= rev_rate <= max_review_rate and mae_rev is not None and mae_auto is not None:
            feasible.append(rec)

    if feasible:
        # Prioriza mayor separación positiva (casos dudosos concentran mayor error)
        best = max(feasible, key=lambda r: (r["mae_separation"], -abs(r["review_rate"] - 0.25)))
        criterion_note = "Maximizó (MAE_derivadas - MAE_auto) con tasa de revisión en [8%, 40%] sobre validación."
    else:
        # Respaldo determinístico si ningún candidato cae en el rango operativo
        valid_recs = [r for r in grid_records if r["mae_separation"] is not None]
        if valid_recs:
            best = max(valid_recs, key=lambda r: (r["mae_separation"], -r["review_rate"]))
            criterion_note = "Respaldo: ningún tau_U cayó en [8%, 40%]; se eligió el de mayor separación."
        else:
            best = {"tau_u": 0.25, "review_rate": 0.0}
            criterion_note = "Respaldo por defecto tau_U=0.25 (sin muestras en ambos lados)."

    return {
        "selected_tau_u": float(best["tau_u"]),
        "selection_criterion": criterion_note,
        "selected_val_stats": best,
        "grid_search_val": grid_records,
    }


def apply_hitl_gate(
    u_ord: np.ndarray,
    tau_u: float,
    estado_filtro: str = "valida",
) -> bool:
    """Evalúa si un registro individual requiere revisión docente."""
    if estado_filtro in ("ilegible", "error_lectura"):
        return True
    if estado_filtro == "vacio_o_guion":
        return False
    return bool(u_ord > tau_u)
