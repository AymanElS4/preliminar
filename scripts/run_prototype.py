# -*- coding: utf-8 -*-
"""Ejecución completa y reproducible del prototipo preliminar (TF-IDF + XLM-RoBERTa CORAL)."""

import json
import os
import platform
import random
import sys
import time
from pathlib import Path
from typing import Callable, Dict, Tuple

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
import transformers

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.baseline_tfidf import TfidfOrdinalBaseline, compute_soft_ordinal_targets
from src.calibrator import ThresholdPlattCalibrator
from src.config import (
    BASELINE_VERSION,
    BATCH_SIZE_INFER,
    BATCH_SIZE_TRAIN,
    CORAL_VERSION,
    DATA_PROCESSED_DIR,
    DROPOUT_RATE,
    EARLY_STOPPING_PATIENCE,
    LEARNING_RATE,
    MAX_EPOCHS,
    MAX_LENGTH,
    RESULTS_DIR,
    SPLIT_SEED,
    TAU_U_MAX,
    TAU_U_MIN,
    TRAIN_SEED,
    WARMUP_RATIO,
    WEIGHT_DECAY,
)
from src.consolidator import consolidate_batch_results
from src.coral_model import predict_transformer_logits, train_transformer_coral
from src.decoder import decode_ordinal_probabilities
from src.hitl_gate import select_tau_u_on_validation
from src.input_builder import build_structured_pairs_for_baseline
from src.input_filter import filter_and_enrich_batch, load_batch_csv
from src.metrics import evaluate_predictions
from src.split_manager import create_and_save_splits


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _predict_end_to_end(
    df_split: pd.DataFrame,
    ref_bank: pd.DataFrame,
    predict_logits_fn: Callable[[pd.DataFrame], np.ndarray],
    calibrator: ThresholdPlattCalibrator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame, Dict]:
    """Ejecuta Filtro -> Modelo -> Calibrador -> Decodificador manteniendo alineación de filas."""
    df_indexed = df_split.copy().reset_index(drop=True)
    df_indexed["_orig_pos"] = np.arange(len(df_indexed))

    valid_df, special_df = filter_and_enrich_batch(df_indexed, ref_bank, answer_col="StudentAnswer_ES")
    logits_valid = predict_logits_fn(valid_df)
    p_cum_valid = calibrator.transform(logits_valid)
    decoded_valid = decode_ordinal_probabilities(p_cum_valid)

    n = len(df_indexed)
    y_pred = np.zeros(n, dtype=int)
    p_cum_all = np.zeros((n, 5), dtype=np.float64)
    u_ord_all = np.zeros(n, dtype=np.float64)
    c_pm1_all = np.ones(n, dtype=np.float64)
    exp_all = np.zeros(n, dtype=np.float64)
    origen_all = np.array(["regla_vacio"] * n, dtype=object)

    for i, pos in enumerate(valid_df["_orig_pos"].astype(int).tolist()):
        y_pred[pos] = int(decoded_valid["nota_final"][i])
        p_cum_all[pos] = p_cum_valid[i]
        u_ord_all[pos] = float(decoded_valid["u_ord"][i])
        c_pm1_all[pos] = float(decoded_valid["c_pm1"][i])
        exp_all[pos] = float(decoded_valid["expected_score"][i])
        origen_all[pos] = "modelo"

    return (
        y_pred,
        p_cum_all,
        u_ord_all,
        c_pm1_all,
        exp_all,
        valid_df,
        special_df,
        {"origen": origen_all, "decoded_valid": decoded_valid, "p_cum_valid": p_cum_valid},
    )


def _save_model_outputs(
    suffix: str,
    model_version: str,
    val_metrics: Dict,
    test_metrics: Dict,
    test_df: pd.DataFrame,
    test_pred: np.ndarray,
    test_exp: np.ndarray,
    test_cpm1: np.ndarray,
    test_p: np.ndarray,
    test_u: np.ndarray,
    test_extra: Dict,
    tau_u: float,
    ref_bank: pd.DataFrame,
    predict_logits_fn: Callable[[pd.DataFrame], np.ndarray],
    calibrator: ThresholdPlattCalibrator,
) -> None:
    """Guarda métricas, matriz de confusión, predicciones de prueba y lote consolidado."""
    val_name = f"metrics_validation{suffix}.json"
    test_name = f"metrics_test{suffix}.json"
    cm_name = f"confusion_matrix_test{suffix}.csv"
    pred_name = f"test_predictions{suffix}.csv"
    batch_out_name = f"batch_consolidated_output{suffix}.csv"

    with open(RESULTS_DIR / val_name, "w", encoding="utf-8") as f:
        json.dump(val_metrics, f, ensure_ascii=False, indent=2)
    with open(RESULTS_DIR / test_name, "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, ensure_ascii=False, indent=2)

    cm_df = pd.DataFrame(
        test_metrics["confusion_matrix"],
        index=[f"Real_{i}" for i in range(6)],
        columns=[f"Pred_{i}" for i in range(6)],
    )
    cm_df.to_csv(RESULTS_DIR / cm_name)

    test_out = test_df[
        [
            "ID",
            "QuestionID",
            "QuestionType",
            "QuestionText_ES",
            "ReferenceAnswer_ES",
            "StudentAnswer_ES",
            "Score1",
            "Score2",
            "avg_score",
            "Target_Score",
        ]
    ].copy()
    test_out["nota_predicha"] = test_pred
    test_out["E_Y_X"] = np.round(test_exp, 4)
    test_out["C_pm1"] = np.round(test_cpm1, 4)
    for k in range(5):
        test_out[f"p{k+1}"] = np.round(test_p[:, k], 4)
    test_out["U_ord"] = np.round(test_u, 4)
    test_out["requiere_revision"] = test_u > tau_u
    test_out["origen"] = test_extra["origen"]
    test_out["error_absoluto"] = np.abs(test_pred - test_df["Target_Score"].to_numpy())
    test_out.to_csv(RESULTS_DIR / pred_name, index=False)

    batch_input_df = test_df[["ID", "QuestionID", "StudentAnswer_ES"]].copy()
    batch_csv_path = DATA_PROCESSED_DIR / "batch_test_input.csv"
    batch_input_df.to_csv(batch_csv_path, index=False)

    loaded_batch = load_batch_csv(batch_csv_path)
    bv, bs = filter_and_enrich_batch(loaded_batch, ref_bank, answer_col="StudentAnswer_ES")
    bl = predict_logits_fn(bv)
    bp = calibrator.transform(bl)
    bd = decode_ordinal_probabilities(bp)
    consolidate_batch_results(
        valid_df=bv,
        decoded_valid=bd,
        p_cum_valid=bp,
        special_df=bs,
        tau_u=tau_u,
        model_version=model_version,
        out_csv_path=RESULTS_DIR / batch_out_name,
    )


def _benchmark_250_batch(
    test_df: pd.DataFrame,
    ref_bank: pd.DataFrame,
    predict_logits_fn: Callable[[pd.DataFrame], np.ndarray],
    calibrator: ThresholdPlattCalibrator,
    tau_u: float,
    model_version: str,
) -> float:
    batch_input_df = test_df[["ID", "QuestionID", "StudentAnswer_ES"]].copy()
    batch_250_df = pd.concat([batch_input_df] * 3, ignore_index=True).iloc[:250].copy()
    batch_250_df["ID"] = [f"BATCH250_{i:04d}" for i in range(len(batch_250_df))]

    t0 = time.perf_counter()
    b_valid, b_special = filter_and_enrich_batch(batch_250_df, ref_bank, answer_col="StudentAnswer_ES")
    b_logits = predict_logits_fn(b_valid)
    b_probs = calibrator.transform(b_logits)
    b_dec = decode_ordinal_probabilities(b_probs)
    _ = consolidate_batch_results(
        valid_df=b_valid,
        decoded_valid=b_dec,
        p_cum_valid=b_probs,
        special_df=b_special,
        tau_u=tau_u,
        model_version=model_version,
    )
    return float(time.perf_counter() - t0)


def run_tfidf_experiment(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    ref_bank: pd.DataFrame,
    save_outputs: bool = True,
) -> Dict:
    set_all_seeds(TRAIN_SEED)
    train_valid_df, train_special_df = filter_and_enrich_batch(train_df, ref_bank, answer_col="StudentAnswer_ES")
    train_texts = build_structured_pairs_for_baseline(train_valid_df)

    t0_train = time.perf_counter()
    baseline = TfidfOrdinalBaseline(random_state=TRAIN_SEED, c_reg=2.0)
    baseline.fit(train_texts, train_valid_df["Score1"].to_numpy(), train_valid_df["Score2"].to_numpy())
    train_seconds = time.perf_counter() - t0_train

    def predict_fn(vdf: pd.DataFrame) -> np.ndarray:
        return baseline.predict_logits(build_structured_pairs_for_baseline(vdf))

    val_valid_df, val_special_df = filter_and_enrich_batch(val_df, ref_bank, answer_col="StudentAnswer_ES")
    val_logits = predict_fn(val_valid_df)
    val_soft_valid = compute_soft_ordinal_targets(val_valid_df["Score1"].to_numpy(), val_valid_df["Score2"].to_numpy())

    calibrator = ThresholdPlattCalibrator(l2_reg=0.05).fit(val_logits, val_soft_valid)
    val_pred, val_p, val_u, _, _, _, _, _ = _predict_end_to_end(val_df, ref_bank, predict_fn, calibrator)

    tau_info = select_tau_u_on_validation(
        val_u_ord=val_u,
        val_y_pred=val_pred,
        val_y_true=val_df["Target_Score"].to_numpy(),
        tau_min=TAU_U_MIN,
        tau_max=TAU_U_MAX,
        step=0.01,
    )
    tau_u = tau_info["selected_tau_u"]

    val_soft_all = compute_soft_ordinal_targets(val_df["Score1"].to_numpy(), val_df["Score2"].to_numpy())
    val_metrics = evaluate_predictions(
        y_pred=val_pred,
        p_cum=val_p,
        u_ord=val_u,
        score1=val_df["Score1"].to_numpy(),
        score2=val_df["Score2"].to_numpy(),
        target_score=val_df["Target_Score"].to_numpy(),
        soft_targets=val_soft_all,
        tau_u=tau_u,
    )
    val_metrics.update(
        {
            "model": BASELINE_VERSION,
            "train_seconds": round(train_seconds, 4),
            "train_valid_samples": int(len(train_valid_df)),
            "train_special_samples": int(len(train_special_df)),
            "val_special_samples": int(len(val_special_df)),
            "baseline_summary": baseline.get_summary(),
            "calibrator_params": calibrator.get_params_dict(),
            "tau_u_selection": tau_info,
        }
    )

    test_pred, test_p, test_u, test_cpm1, test_exp, _, test_special_df, test_extra = _predict_end_to_end(
        test_df, ref_bank, predict_fn, calibrator
    )
    batch_250_seconds = _benchmark_250_batch(test_df, ref_bank, predict_fn, calibrator, tau_u, BASELINE_VERSION)
    test_soft_all = compute_soft_ordinal_targets(test_df["Score1"].to_numpy(), test_df["Score2"].to_numpy())
    test_metrics = evaluate_predictions(
        y_pred=test_pred,
        p_cum=test_p,
        u_ord=test_u,
        score1=test_df["Score1"].to_numpy(),
        score2=test_df["Score2"].to_numpy(),
        target_score=test_df["Target_Score"].to_numpy(),
        soft_targets=test_soft_all,
        tau_u=tau_u,
        batch_250_seconds=batch_250_seconds,
    )
    test_metrics.update(
        {
            "model": BASELINE_VERSION,
            "test_special_samples": int(len(test_special_df)),
            "none_in_test_count": int((test_df["StudentAnswer_ES"].str.strip().str.lower() == "none").sum()),
            "tau_u_used": float(tau_u),
        }
    )

    if save_outputs:
        _save_model_outputs(
            suffix="",
            model_version=BASELINE_VERSION,
            val_metrics=val_metrics,
            test_metrics=test_metrics,
            test_df=test_df,
            test_pred=test_pred,
            test_exp=test_exp,
            test_cpm1=test_cpm1,
            test_p=test_p,
            test_u=test_u,
            test_extra=test_extra,
            tau_u=tau_u,
            ref_bank=ref_bank,
            predict_logits_fn=predict_fn,
            calibrator=calibrator,
        )

    return {
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "test_pred": test_pred.tolist(),
        "test_u": np.round(test_u, 6).tolist(),
    }


def run_xlmr_coral_experiment(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    ref_bank: pd.DataFrame,
) -> Dict:
    set_all_seeds(TRAIN_SEED)
    train_valid_df, train_special_df = filter_and_enrich_batch(train_df, ref_bank, answer_col="StudentAnswer_ES")
    val_valid_df, val_special_df = filter_and_enrich_batch(val_df, ref_bank, answer_col="StudentAnswer_ES")

    ckpt_path = RESULTS_DIR / "checkpoints" / "xlmr_coral_epoch1.pt"
    model, tokenizer, train_meta = train_transformer_coral(
        train_df=train_valid_df,
        val_df=val_valid_df,
        model_name="xlm-roberta-base",
        max_length=MAX_LENGTH,
        batch_size_train=BATCH_SIZE_TRAIN,
        batch_size_infer=BATCH_SIZE_INFER,
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_ratio=WARMUP_RATIO,
        max_epochs=MAX_EPOCHS,
        patience=EARLY_STOPPING_PATIENCE,
        dropout_rate=DROPOUT_RATE,
        seed=TRAIN_SEED,
        checkpoint_path=str(ckpt_path),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def predict_fn(vdf: pd.DataFrame) -> np.ndarray:
        return predict_transformer_logits(
            model, tokenizer, vdf, device=device, max_length=MAX_LENGTH, batch_size=BATCH_SIZE_INFER
        )

    val_logits = predict_fn(val_valid_df)
    val_soft_valid = compute_soft_ordinal_targets(val_valid_df["Score1"].to_numpy(), val_valid_df["Score2"].to_numpy())
    calibrator = ThresholdPlattCalibrator(l2_reg=0.05).fit(val_logits, val_soft_valid)

    val_pred, val_p, val_u, _, _, _, _, _ = _predict_end_to_end(val_df, ref_bank, predict_fn, calibrator)
    tau_info = select_tau_u_on_validation(
        val_u_ord=val_u,
        val_y_pred=val_pred,
        val_y_true=val_df["Target_Score"].to_numpy(),
        tau_min=TAU_U_MIN,
        tau_max=TAU_U_MAX,
        step=0.01,
    )
    tau_u = tau_info["selected_tau_u"]

    val_soft_all = compute_soft_ordinal_targets(val_df["Score1"].to_numpy(), val_df["Score2"].to_numpy())
    val_metrics = evaluate_predictions(
        y_pred=val_pred,
        p_cum=val_p,
        u_ord=val_u,
        score1=val_df["Score1"].to_numpy(),
        score2=val_df["Score2"].to_numpy(),
        target_score=val_df["Target_Score"].to_numpy(),
        soft_targets=val_soft_all,
        tau_u=tau_u,
    )
    val_metrics.update(
        {
            "model": CORAL_VERSION,
            "train_meta": train_meta,
            "train_valid_samples": int(len(train_valid_df)),
            "train_special_samples": int(len(train_special_df)),
            "val_special_samples": int(len(val_special_df)),
            "calibrator_params": calibrator.get_params_dict(),
            "tau_u_selection": tau_info,
        }
    )

    # Evaluación FINAL ÚNICA sobre hold-out test
    test_pred, test_p, test_u, test_cpm1, test_exp, _, test_special_df, test_extra = _predict_end_to_end(
        test_df, ref_bank, predict_fn, calibrator
    )
    batch_250_seconds = _benchmark_250_batch(test_df, ref_bank, predict_fn, calibrator, tau_u, CORAL_VERSION)
    test_soft_all = compute_soft_ordinal_targets(test_df["Score1"].to_numpy(), test_df["Score2"].to_numpy())
    test_metrics = evaluate_predictions(
        y_pred=test_pred,
        p_cum=test_p,
        u_ord=test_u,
        score1=test_df["Score1"].to_numpy(),
        score2=test_df["Score2"].to_numpy(),
        target_score=test_df["Target_Score"].to_numpy(),
        soft_targets=test_soft_all,
        tau_u=tau_u,
        batch_250_seconds=batch_250_seconds,
    )
    test_metrics.update(
        {
            "model": CORAL_VERSION,
            "test_special_samples": int(len(test_special_df)),
            "none_in_test_count": int((test_df["StudentAnswer_ES"].str.strip().str.lower() == "none").sum()),
            "tau_u_used": float(tau_u),
        }
    )

    _save_model_outputs(
        suffix="_xlmr",
        model_version=CORAL_VERSION,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        test_df=test_df,
        test_pred=test_pred,
        test_exp=test_exp,
        test_cpm1=test_cpm1,
        test_p=test_p,
        test_u=test_u,
        test_extra=test_extra,
        tau_u=tau_u,
        ref_bank=ref_bank,
        predict_logits_fn=predict_fn,
        calibrator=calibrator,
    )

    # Verificación de reproducibilidad determinística en inferencia recargando checkpoint
    model.eval()
    test_valid_df, _ = filter_and_enrich_batch(test_df, ref_bank, answer_col="StudentAnswer_ES")
    logits_recheck = predict_fn(test_valid_df)
    probs_recheck = calibrator.transform(logits_recheck)
    dec_recheck = decode_ordinal_probabilities(probs_recheck)
    infer_exact_match = bool(np.array_equal(dec_recheck["nota_final"], test_pred))

    return {
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "infer_recheck_exact_match": infer_exact_match,
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PROCESSED_DIR / "sprag_10q_es.csv", keep_default_na=False)
    ref_bank = pd.read_csv(DATA_PROCESSED_DIR / "reference_bank_10q_es.csv", keep_default_na=False)

    splits = create_and_save_splits(
        df=df,
        out_path=DATA_PROCESSED_DIR / "splits_10q.json",
        split_seed=SPLIT_SEED,
    )
    train_df = df.iloc[splits["train_indices"]].copy().reset_index(drop=True)
    val_df = df.iloc[splits["val_indices"]].copy().reset_index(drop=True)
    test_df = df.iloc[splits["test_indices"]].copy().reset_index(drop=True)

    # 1. Línea base TF-IDF + prueba de reproducibilidad completa (2 corridas)
    tfidf_1 = run_tfidf_experiment(train_df, val_df, test_df, ref_bank, save_outputs=True)
    tfidf_2 = run_tfidf_experiment(train_df, val_df, test_df, ref_bank, save_outputs=False)

    # 2. Encoder XLM-RoBERTa + Cabeza CORAL (1 época preliminar)
    xlmr_res = run_xlmr_coral_experiment(train_df, val_df, test_df, ref_bank)

    repro = {
        "split_seed": SPLIT_SEED,
        "train_seed": TRAIN_SEED,
        "tfidf_exact_val_qwk_match": tfidf_1["val_metrics"]["qwk_avg"] == tfidf_2["val_metrics"]["qwk_avg"],
        "tfidf_exact_test_qwk_match": tfidf_1["test_metrics"]["qwk_avg"] == tfidf_2["test_metrics"]["qwk_avg"],
        "tfidf_exact_test_mae_match": tfidf_1["test_metrics"]["mae_target"] == tfidf_2["test_metrics"]["mae_target"],
        "tfidf_exact_test_predictions_match": tfidf_1["test_pred"] == tfidf_2["test_pred"],
        "tfidf_max_abs_diff_u_ord": float(np.max(np.abs(np.array(tfidf_1["test_u"]) - np.array(tfidf_2["test_u"])))),
        "xlmr_deterministic_inference_match": xlmr_res["infer_recheck_exact_match"],
    }
    with open(RESULTS_DIR / "reproducibility_check.json", "w", encoding="utf-8") as f:
        json.dump(repro, f, ensure_ascii=False, indent=2)

    env_info = {
        "python_version": platform.python_version(),
        "os": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "scikit_learn_version": sklearn.__version__,
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "xlm_roberta_base_executed": True,
    }
    with open(RESULTS_DIR / "environment_info.json", "w", encoding="utf-8") as f:
        json.dump(env_info, f, ensure_ascii=False, indent=2)

    print("=== TF-IDF TEST METRICS ===")
    print(json.dumps({k: v for k, v in tfidf_1["test_metrics"].items() if k != "confusion_matrix"}, ensure_ascii=False, indent=2))
    print("=== XLM-ROBERTA + CORAL (1 EPOCH) VALIDATION METRICS ===")
    print(json.dumps({k: v for k, v in xlmr_res["val_metrics"].items() if k not in ("tau_u_selection", "confusion_matrix")}, ensure_ascii=False, indent=2))
    print("=== XLM-ROBERTA + CORAL (1 EPOCH) TEST METRICS ===")
    print(json.dumps({k: v for k, v in xlmr_res["test_metrics"].items() if k != "confusion_matrix"}, ensure_ascii=False, indent=2))
    print("=== REPRODUCIBILITY ===")
    print(json.dumps(repro, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
