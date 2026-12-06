# -*- coding: utf-8 -*-
"""Construye el dataset limpio completo y el subconjunto traducido de 10 preguntas."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.config import DATA_PROCESSED_DIR, DATA_RAW_DIR, RESULTS_DIR, SELECTED_10_QIDS
from src.data_prep import load_and_reconstruct_sprag, normalize_for_grouping
from scripts.translations_10q import QUESTION_TRANSLATIONS, STUDENT_ANSWER_TRANSLATIONS


def main() -> None:
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df_all, q_df, audit = load_and_reconstruct_sprag(
        DATA_RAW_DIR / "refstdcombined.csv",
        DATA_RAW_DIR / "Question_data.csv",
    )
    df_all.to_csv(DATA_PROCESSED_DIR / "sprag_clean_all.csv", index=False)

    sub = df_all[df_all["QuestionID"].isin(SELECTED_10_QIDS)].copy().reset_index(drop=True)

    # Verificar cobertura completa de traducciones
    missing_q = [qid for qid in SELECTED_10_QIDS if qid not in QUESTION_TRANSLATIONS]
    missing_a = [ans for ans in sub["StudentAnswer"].unique() if ans not in STUDENT_ANSWER_TRANSLATIONS]
    if missing_q or missing_a:
        raise ValueError(f"Faltan traducciones: preguntas={missing_q}, respuestas={len(missing_a)} ({missing_a[:3]})")

    sub["ID"] = [f"RESP_{i:04d}" for i in range(len(sub))]
    sub["QuestionText_ES"] = sub["QuestionID"].map(lambda x: QUESTION_TRANSLATIONS[x]["QuestionText_ES"])
    sub["ReferenceAnswer_ES"] = sub["QuestionID"].map(lambda x: QUESTION_TRANSLATIONS[x]["ReferenceAnswer_ES"])
    sub["StudentAnswer_ES"] = sub["StudentAnswer"].map(STUDENT_ANSWER_TRANSLATIONS)
    sub["norm_text"] = sub["StudentAnswer"].map(normalize_for_grouping)
    sub["group_key"] = sub["QuestionID"] + "::" + sub["norm_text"]

    # Verificar que None y '-' se mantuvieron intactos tras traducir
    none_es = int((sub["StudentAnswer_ES"].str.strip().str.lower() == "none").sum())
    dash_es = int((sub["StudentAnswer_ES"].str.strip().isin(["", "-"])).sum())

    # Guardar dataset traducido de 10 preguntas
    cols = [
        "ID",
        "orig_row_id",
        "QuestionID",
        "QuestionType",
        "QuestionText",
        "QuestionText_ES",
        "ReferenceAnswer",
        "ReferenceAnswer_ES",
        "StudentAnswer",
        "StudentAnswer_ES",
        "Score1",
        "Score2",
        "avg_score",
        "max_score",
        "Target_Score",
        "norm_text",
        "group_key",
    ]
    sub[cols].to_csv(DATA_PROCESSED_DIR / "sprag_10q_es.csv", index=False)

    # Banco de referencia de las 10 preguntas (Diagrama B)
    ref_bank = (
        sub[["QuestionID", "QuestionType", "QuestionText_ES", "ReferenceAnswer_ES"]]
        .drop_duplicates("QuestionID")
        .sort_values("QuestionID")
    )
    ref_bank.to_csv(DATA_PROCESSED_DIR / "reference_bank_10q_es.csv", index=False)

    sub_dist = {str(k): int(v) for k, v in sub["Target_Score"].value_counts().sort_index().items()}
    per_q = (
        sub.groupby(["QuestionID", "QuestionType"])["Target_Score"]
        .count()
        .reset_index(name="n_responses")
        .to_dict(orient="records")
    )

    audit["subset_10q"] = {
        "n_questions": int(sub["QuestionID"].nunique()),
        "n_responses": int(len(sub)),
        "n_unique_groups": int(sub["group_key"].nunique()),
        "none_preserved_count": none_es,
        "empty_or_dash_count": dash_es,
        "target_score_distribution": sub_dist,
        "pct_classes_4_5": round(float(sub["Target_Score"].isin([4, 5]).mean() * 100), 2),
        "pct_classes_0_1": round(float(sub["Target_Score"].isin([0, 1]).mean() * 100), 2),
        "per_question_counts": per_q,
    }

    with open(RESULTS_DIR / "dataset_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)

    print("Dataset audit saved. 10Q rows:", len(sub), "Groups:", sub["group_key"].nunique())
    print("10Q class distribution:", sub_dist)


if __name__ == "__main__":
    main()
