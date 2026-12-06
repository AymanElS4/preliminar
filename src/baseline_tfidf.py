# -*- coding: utf-8 -*-
"""Línea base sin GPU: TF-IDF + 5 regresiones logísticas ordinales con soft labels y ponderación."""

from typing import Dict, List

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion


def compute_soft_ordinal_targets(score1: np.ndarray, score2: np.ndarray) -> np.ndarray:
    """Construye soft labels acumulativas d_k = [I(y1>=k) + I(y2>=k)] / 2 en {0, 0.5, 1}."""
    s1 = np.asarray(score1, dtype=np.float64)
    s2 = np.asarray(score2, dtype=np.float64)
    thresholds = np.arange(1, 6, dtype=np.float64)
    g1 = (s1[:, None] >= thresholds[None, :]).astype(np.float64)
    g2 = (s2[:, None] >= thresholds[None, :]).astype(np.float64)
    return 0.5 * (g1 + g2)


def compute_threshold_pos_weights(soft_targets: np.ndarray) -> np.ndarray:
    """Calcula pesos inversamente proporcionales a la frecuencia positiva por umbral (solo train)."""
    pos_freq = np.clip(soft_targets.mean(axis=0), 1e-4, 1.0 - 1e-4)
    return (1.0 - pos_freq) / pos_freq


class TfidfOrdinalBaseline:
    """Cinco clasificadores binarios LogisticRegression (uno por umbral k=1..5) sobre TF-IDF."""

    def __init__(self, random_state: int = 1044, c_reg: float = 2.0):
        self.random_state = random_state
        self.c_reg = c_reg
        # Conserva palabras reservadas, símbolos y operadores Python junto con n-gramas de caracteres
        self.vectorizer = FeatureUnion(
            transformer_list=[
                (
                    "word_code",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        lowercase=False,
                        sublinear_tf=True,
                        min_df=2,
                        token_pattern=r"(?u)[A-Za-z_ÁÉÍÓÚáéíóúÑñ0-9]+|//|==|!=|<=|>=|\*\*|[(){}\[\]:.,=/%+\-*]",
                    ),
                ),
                (
                    "char_wb",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        lowercase=False,
                        sublinear_tf=True,
                        min_df=3,
                    ),
                ),
            ]
        )
        self.classifiers: List[LogisticRegression] = []
        self.pos_weights_: np.ndarray = np.ones(5, dtype=np.float64)

    def fit(self, texts: List[str], score1: np.ndarray, score2: np.ndarray) -> "TfidfOrdinalBaseline":
        """Ajusta TF-IDF y los 5 clasificadores ordinales exclusivamente con datos de entrenamiento."""
        X = self.vectorizer.fit_transform(texts)
        soft_targets = compute_soft_ordinal_targets(score1, score2)
        self.pos_weights_ = compute_threshold_pos_weights(soft_targets)

        self.classifiers = []
        for k in range(5):
            d_k = soft_targets[:, k]
            pos_w = float(self.pos_weights_[k])

            # Expansión exacta de soft labels d_k in {0, 0.5, 1} para optimizar BCE ponderada
            rows_idx = []
            y_bin = []
            sample_w = []
            for i, val in enumerate(d_k):
                if val == 1.0:
                    rows_idx.append(i)
                    y_bin.append(1)
                    sample_w.append(pos_w)
                elif val == 0.0:
                    rows_idx.append(i)
                    y_bin.append(0)
                    sample_w.append(1.0)
                else:  # 0.5 -> desacuerdo humano conservado
                    rows_idx.extend([i, i])
                    y_bin.extend([1, 0])
                    sample_w.extend([0.5 * pos_w, 0.5 * 1.0])

            X_k = X[rows_idx]
            clf = LogisticRegression(
                C=self.c_reg,
                max_iter=1000,
                solver="lbfgs",
                random_state=self.random_state,
            )
            clf.fit(X_k, np.asarray(y_bin), sample_weight=np.asarray(sample_w))
            self.classifiers.append(clf)

        return self

    def predict_logits(self, texts: List[str]) -> np.ndarray:
        """Devuelve matriz (N, 5) de logits ordinales crudos."""
        if not texts:
            return np.zeros((0, 5), dtype=np.float64)
        X = self.vectorizer.transform(texts)
        logits = np.column_stack([clf.decision_function(X) for clf in self.classifiers])
        return logits

    def get_summary(self) -> Dict:
        n_feats = len(self.vectorizer.get_feature_names_out()) if hasattr(self.vectorizer, "get_feature_names_out") else -1
        return {
            "n_tfidf_features": int(n_feats),
            "c_reg": self.c_reg,
            "pos_weights_train": [round(float(w), 4) for w in self.pos_weights_],
        }
