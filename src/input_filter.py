# -*- coding: utf-8 -*-
"""Diagrama B (Componente 1): Filtro de entrada, emparejamiento con banco de referencia y triaje inicial."""

import re
from pathlib import Path
from typing import Tuple

import pandas as pd


_READABLE_TOKEN_RE = re.compile(r"[A-Za-z0-9_/\\%+\-*=<>()\[\]{}:]")


def classify_answer_state(question_id: str, answer: str, valid_qids: set) -> str:
    """Discrimina el estado de entrada según el Diagrama B: valida, vacio_o_guion, ilegible o error_lectura."""
    if not question_id or question_id not in valid_qids:
        return "error_lectura"
    stripped = str(answer).strip()
    # Conserva 'None' / 'none' como respuesta válida en Python
    if stripped.lower() == "none":
        return "valida"
    if stripped == "" or stripped == "-":
        return "vacio_o_guion"
    if not _READABLE_TOKEN_RE.search(stripped):
        return "ilegible"
    return "valida"


def filter_and_enrich_batch(
    batch_df: pd.DataFrame,
    reference_bank: pd.DataFrame,
    answer_col: str = "StudentAnswer_ES",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Procesa un lote de respuestas, las empareja con el banco de referencia y separa válidas de excepciones."""
    df = batch_df.copy()
    if "ID" not in df.columns:
        df["ID"] = [f"BATCH_{i:04d}" for i in range(len(df))]

    ref_cols = ["QuestionID", "QuestionType", "QuestionText_ES", "ReferenceAnswer_ES"]
    bank_lookup = reference_bank[ref_cols].drop_duplicates("QuestionID")
    valid_qids = set(bank_lookup["QuestionID"].tolist())

    df["estado_filtro"] = [
        classify_answer_state(str(qid), ans, valid_qids)
        for qid, ans in zip(df["QuestionID"], df[answer_col])
    ]

    # Evitar duplicar columnas si batch_df ya trae referencia
    cols_to_drop = [c for c in ["QuestionType", "QuestionText_ES", "ReferenceAnswer_ES"] if c in df.columns]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)

    df = df.merge(bank_lookup, on="QuestionID", how="left")
    valid_df = df[df["estado_filtro"] == "valida"].copy().reset_index(drop=True)
    special_df = df[df["estado_filtro"] != "valida"].copy().reset_index(drop=True)
    return valid_df, special_df


def load_batch_csv(csv_path: Path) -> pd.DataFrame:
    """Lee un CSV de lote docente conservando literales como 'None' intactos."""
    return pd.read_csv(csv_path, keep_default_na=False)
