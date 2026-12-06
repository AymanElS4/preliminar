# -*- coding: utf-8 -*-
"""Partición estratificada por QuestionID y agrupada por (QuestionID, texto_normalizado)."""

import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def _make_strat_labels(df: pd.DataFrame, min_groups_per_stratum: int = 5) -> pd.Series:
    """Crea etiquetas de estratificación (QuestionID + Target_Score), colapsando estratos raros a QuestionID."""
    combo = df["QuestionID"] + "::" + df["Target_Score"].astype(str)
    group_counts = df.groupby(combo)["group_key"].nunique()
    rare = set(group_counts[group_counts < min_groups_per_stratum].index)
    return np.where(combo.isin(rare), df["QuestionID"], combo)


def create_and_save_splits(
    df: pd.DataFrame,
    out_path: Path,
    split_seed: int = 42,
) -> Dict:
    """Genera hold-out test (~20%) y 5 pliegues CV agrupados sobre desarrollo (~80%)."""
    df = df.reset_index(drop=True)
    y_strat = _make_strat_labels(df, min_groups_per_stratum=8)

    outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=split_seed)
    dev_idx, test_idx = next(outer_cv.split(df, y_strat, groups=df["group_key"]))

    dev_df = df.iloc[dev_idx].reset_index(drop=True)
    y_strat_dev = _make_strat_labels(dev_df, min_groups_per_stratum=8)
    inner_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=split_seed)

    cv_folds = []
    for fold_id, (tr_rel, va_rel) in enumerate(inner_cv.split(dev_df, y_strat_dev, groups=dev_df["group_key"])):
        cv_folds.append(
            {
                "fold": fold_id,
                "train_indices": dev_idx[tr_rel].tolist(),
                "val_indices": dev_idx[va_rel].tolist(),
            }
        )

    # Pliegue 0 para el prototipo preliminar (train / val)
    train_idx = cv_folds[0]["train_indices"]
    val_idx = cv_folds[0]["val_indices"]

    # Verificación estricta de no fuga de grupos y cobertura de preguntas
    g_train = set(df.iloc[train_idx]["group_key"])
    g_val = set(df.iloc[val_idx]["group_key"])
    g_test = set(df.iloc[test_idx]["group_key"])

    assert len(g_train & g_val) == 0, "Fuga de grupos entre train y val"
    assert len(g_train & g_test) == 0, "Fuga de grupos entre train y test"
    assert len(g_val & g_test) == 0, "Fuga de grupos entre val y test"

    q_all = set(df["QuestionID"].unique())
    assert set(df.iloc[train_idx]["QuestionID"].unique()) == q_all, "Falta QuestionID en train"
    assert set(df.iloc[val_idx]["QuestionID"].unique()) == q_all, "Falta QuestionID en val"
    assert set(df.iloc[test_idx]["QuestionID"].unique()) == q_all, "Falta QuestionID en test"

    splits_payload = {
        "split_seed": split_seed,
        "n_total": int(len(df)),
        "n_dev": int(len(dev_idx)),
        "n_train_fold0": int(len(train_idx)),
        "n_val_fold0": int(len(val_idx)),
        "n_test": int(len(test_idx)),
        "zero_group_overlap_verified": True,
        "all_questions_in_all_splits_verified": True,
        "train_indices": train_idx,
        "val_indices": val_idx,
        "dev_indices": dev_idx.tolist(),
        "test_indices": test_idx.tolist(),
        "dev_cv_folds": cv_folds,
        "question_counts": {
            "train": {str(k): int(v) for k, v in df.iloc[train_idx]["QuestionID"].value_counts().sort_index().items()},
            "val": {str(k): int(v) for k, v in df.iloc[val_idx]["QuestionID"].value_counts().sort_index().items()},
            "test": {str(k): int(v) for k, v in df.iloc[test_idx]["QuestionID"].value_counts().sort_index().items()},
        },
        "class_counts": {
            "train": {str(k): int(v) for k, v in df.iloc[train_idx]["Target_Score"].value_counts().sort_index().items()},
            "val": {str(k): int(v) for k, v in df.iloc[val_idx]["Target_Score"].value_counts().sort_index().items()},
            "test": {str(k): int(v) for k, v in df.iloc[test_idx]["Target_Score"].value_counts().sort_index().items()},
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(splits_payload, f, ensure_ascii=False, indent=2)

    return splits_payload
