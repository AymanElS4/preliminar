# -*- coding: utf-8 -*-
"""Diagrama B (Componente 3c): Consolidador de calificaciones y generación del archivo de salida."""

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd


def consolidate_batch_results(
    valid_df: pd.DataFrame,
    decoded_valid: Dict[str, np.ndarray],
    p_cum_valid: np.ndarray,
    special_df: pd.DataFrame,
    tau_u: float,
    model_version: str,
    out_csv_path: Path = None,
) -> pd.DataFrame:
    """Combina predicciones del modelo, regla determinística (nota 0) y cola HITL en un CSV final."""
    rows = []

    for i in range(len(valid_df)):
        row = valid_df.iloc[i]
        u_val = float(decoded_valid["u_ord"][i])
        c_pm1 = float(decoded_valid["c_pm1"][i])
        nota = int(decoded_valid["nota_final"][i])
        exp_score = float(decoded_valid["expected_score"][i])
        p_vec = p_cum_valid[i]

        req_rev = bool(u_val > tau_u)
        motivo = f"U_ord ({u_val:.4f}) > tau_U ({tau_u:.2f})" if req_rev else ""
        origen = "modelo_revision_pendiente" if req_rev else "modelo"

        rows.append(
            {
                "ID": row["ID"],
                "QuestionID": row["QuestionID"],
                "nota_final": nota,
                "E_Y_X": round(exp_score, 4),
                "C_pm1": round(c_pm1, 4),
                "U_ord": round(u_val, 4),
                "confianza": round(1.0 - u_val, 4),
                "requiere_revision": req_rev,
                "motivo_revision": motivo,
                "origen": origen,
                "version_modelo": model_version,
                "p1": round(float(p_vec[0]), 4),
                "p2": round(float(p_vec[1]), 4),
                "p3": round(float(p_vec[2]), 4),
                "p4": round(float(p_vec[3]), 4),
                "p5": round(float(p_vec[4]), 4),
            }
        )

    for i in range(len(special_df)):
        row = special_df.iloc[i]
        estado = row["estado_filtro"]
        if estado == "vacio_o_guion":
            rows.append(
                {
                    "ID": row["ID"],
                    "QuestionID": row["QuestionID"],
                    "nota_final": 0,
                    "E_Y_X": 0.0,
                    "C_pm1": 1.0,
                    "U_ord": 0.0,
                    "confianza": 1.0,
                    "requiere_revision": False,
                    "motivo_revision": "",
                    "origen": "regla_vacio",
                    "version_modelo": model_version,
                    "p1": 0.0,
                    "p2": 0.0,
                    "p3": 0.0,
                    "p4": 0.0,
                    "p5": 0.0,
                }
            )
        else:
            # ilegible o error_lectura -> cola de revisión docente sin nota automática
            rows.append(
                {
                    "ID": row["ID"],
                    "QuestionID": row["QuestionID"],
                    "nota_final": -1,
                    "E_Y_X": np.nan,
                    "C_pm1": 0.0,
                    "U_ord": 1.0,
                    "confianza": 0.0,
                    "requiere_revision": True,
                    "motivo_revision": f"filtro:{estado}",
                    "origen": "docente_requerido",
                    "version_modelo": model_version,
                    "p1": np.nan,
                    "p2": np.nan,
                    "p3": np.nan,
                    "p4": np.nan,
                    "p5": np.nan,
                }
            )

    out_df = pd.DataFrame(rows).sort_values("ID").reset_index(drop=True)
    if out_csv_path is not None:
        out_csv_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(out_csv_path, index=False)
    return out_df
