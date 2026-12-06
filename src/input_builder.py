# -*- coding: utf-8 -*-
"""Diagrama B (Componente 2a): Armador de entradas [Pregunta + Referencia + Respuesta] sin normalizar código."""

from typing import List
import pandas as pd


def build_model_inputs(
    df: pd.DataFrame,
    question_col: str = "QuestionText_ES",
    ref_col: str = "ReferenceAnswer_ES",
    ans_col: str = "StudentAnswer_ES",
    sep_token: str = " </s> ",
) -> List[str]:
    """Concatena enunciado, referencia y respuesta estudiantil conservando símbolos y palabras reservadas."""
    texts = []
    for q, r, a in zip(df[question_col], df[ref_col], df[ans_col]):
        texts.append(f"{str(q).strip()}{sep_token}{str(r).strip()}{sep_token}{str(a)}")
    return texts


def build_structured_pairs_for_baseline(
    df: pd.DataFrame,
    question_col: str = "QuestionText_ES",
    ref_col: str = "ReferenceAnswer_ES",
    ans_col: str = "StudentAnswer_ES",
) -> List[str]:
    """Forma la entrada concatenada para la línea base TF-IDF con delimitadores explícitos."""
    return [
        f"PREGUNTA: {str(q).strip()} [SEP] REFERENCIA: {str(r).strip()} [SEP] RESPUESTA: {str(a)}"
        for q, r, a in zip(df[question_col], df[ref_col], df[ans_col])
    ]
