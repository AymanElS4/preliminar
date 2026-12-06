# -*- coding: utf-8 -*-
"""Subproblema 1: Carga, reconstrucción de filas desplazadas y auditoría del corpus SPRAG."""

import csv
import re
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score


# Preguntas PythonQ fuera del sílabo CCPG1043 (POO, Excepciones y ML) según el informe
PROVISIONAL_EXCLUDED_PYTHONQ = {
    "PythonQ018",  # NumPy vs Lists (ciencia de datos)
    "PythonQ034",  # Librerías de Machine Learning
    "PythonQ051",  # Excepciones
    "PythonQ052",  # try/except (Excepciones)
    "PythonQ059",  # Clases (POO)
}


def normalize_for_grouping(text: str) -> str:
    """Normaliza espacios y signos únicamente para agrupar duplicados sin alterar la entrada del modelo."""
    s = str(text).strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[\s.,;:!?]+$", "", s)
    return s


def load_and_reconstruct_sprag(
    refstd_path: Path,
    question_data_path: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """Lee Question_data.csv y refstdcombined.csv preservando 'None' y reconstruyendo filas desplazadas."""
    q_df = pd.read_csv(question_data_path, keep_default_na=False)
    valid_qids = set(q_df["QuestionID"].tolist())

    physical_rows = 0
    displaced_rows = 0
    broken_record_ids = set()
    records = []

    with open(refstd_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        cur = None
        for row in reader:
            physical_rows += 1
            if len(row) >= 2 and row[1] in valid_qids:
                if cur is not None:
                    records.append(cur)
                cur = row[:]
            else:
                displaced_rows += 1
                if cur is not None:
                    broken_record_ids.add((cur[0], cur[1]))
                    if row and row[0] == "":
                        cur.extend(row[1:])
                    else:
                        cur.extend(row)
        if cur is not None:
            records.append(cur)

    df = pd.DataFrame(records, columns=header)
    if "" in df.columns:
        df = df.rename(columns={"": "orig_row_id"})
    elif "Unnamed: 0" in df.columns:
        df = df.rename(columns={"Unnamed: 0": "orig_row_id"})

    df["Score1"] = df["Score1"].astype(int)
    df["Score2"] = df["Score2"].astype(int)
    df["avg_score"] = df["avg_score"].astype(float)
    df["max_score"] = df["max_score"].astype(int)

    # Redondeo al par más cercano (IEEE 754)
    df["Target_Score"] = np.round(df["avg_score"]).astype(int)
    df["Target_Score_floor"] = np.floor(df["avg_score"]).astype(int)

    df = df.merge(
        q_df[["QuestionID", "QuestionText", "QuestionType", "Reference Answer"]],
        on="QuestionID",
        how="left",
    )

    # Auditoría de filtro curricular provisional (solo PythonQ excluyendo POO/Excepciones/ML)
    py_only = df[df["QuestionID"].str.startswith("PythonQ")]
    py_ccpg1043 = py_only[~py_only["QuestionID"].isin(PROVISIONAL_EXCLUDED_PYTHONQ)]

    even_dist = {str(k): int(v) for k, v in df["Target_Score"].value_counts().sort_index().items()}
    floor_dist = {str(k): int(v) for k, v in df["Target_Score_floor"].value_counts().sort_index().items()}

    none_mask = df["StudentAnswer"].str.strip().str.lower() == "none"
    empty_or_dash_mask = df["StudentAnswer"].str.strip().isin(["", "-"])

    audit = {
        "physical_rows_refstd": int(physical_rows),
        "displaced_physical_rows": int(displaced_rows),
        "affected_logical_records": int(len(broken_record_ids)),
        "reconstructed_logical_records": int(len(df)),
        "total_questions_in_question_data": int(len(q_df)),
        "pythonq_questions": int(q_df["QuestionID"].str.startswith("PythonQ").sum()),
        "pythonq_responses": int(len(py_only)),
        "basicml_questions": int(q_df["QuestionID"].str.startswith("BasicML").sum()),
        "basicml_responses": int((df["QuestionID"].str.startswith("BasicML")).sum()),
        "provisional_ccpg1043_pythonq_questions": int(py_ccpg1043["QuestionID"].nunique()),
        "provisional_ccpg1043_pythonq_responses": int(len(py_ccpg1043)),
        "report_claimed_questions": 95,
        "report_claimed_responses": 3474,
        "human_kappa_unweighted_all": round(float(cohen_kappa_score(df["Score1"], df["Score2"])), 4),
        "human_qwk_all": round(float(cohen_kappa_score(df["Score1"], df["Score2"], weights="quadratic")), 4),
        "human_kappa_unweighted_pythonq": round(float(cohen_kappa_score(py_only["Score1"], py_only["Score2"])), 4),
        "human_qwk_pythonq": round(float(cohen_kappa_score(py_only["Score1"], py_only["Score2"], weights="quadratic")), 4),
        "none_literal_preserved_count": int(none_mask.sum()),
        "empty_or_dash_count": int(empty_or_dash_mask.sum()),
        "target_score_even_distribution_all": even_dist,
        "target_score_floor_distribution_all": floor_dist,
    }
    return df, q_df, audit
