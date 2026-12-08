# -*- coding: utf-8 -*-
"""Arquitectura neuronal: Encoder Transformer (BERT/RoBERTa/XLM-RoBERTa) + Cabeza Ordinal CORAL."""

import copy
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.baseline_tfidf import compute_soft_ordinal_targets, compute_threshold_pos_weights


class CoralOrdinalHead(nn.Module):
    """Cabeza ordinal CORAL: proyección lineal compartida w^T h + 5 sesgos b_1..b_5."""

    def __init__(self, hidden_size: int = 768, num_classes: int = 6, dropout_rate: float = 0.2):
        super().__init__()
        self.dropout = nn.Dropout(dropout_rate)
        self.shared_linear = nn.Linear(hidden_size, 1, bias=False)
        self.biases = nn.Parameter(torch.zeros(num_classes - 1))

    def forward(self, pooled_repr: torch.Tensor) -> torch.Tensor:
        h = self.dropout(pooled_repr)
        shared_logit = self.shared_linear(h)  # (B, 1)
        return shared_logit + self.biases.unsqueeze(0)  # (B, 5)


def soft_ordinal_bce_loss(
    logits: torch.Tensor,
    soft_targets: torch.Tensor,
    pos_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """BCEWithLogitsLoss sobre 5 umbrales contra soft labels d_k in {0, 0.5, 1} ponderada por umbral."""
    return F.binary_cross_entropy_with_logits(
        logits,
        soft_targets,
        pos_weight=pos_weights,
        reduction="mean",
    )


def _load_hf_auto(cls_obj, model_name: str, **kwargs):
    """Intenta cargar desde caché local primero para funcionar sin red en sandbox."""
    try:
        return cls_obj.from_pretrained(model_name, local_files_only=True, **kwargs)
    except Exception:
        return cls_obj.from_pretrained(model_name, **kwargs)


class TransformerCoralClassifier(nn.Module):
    """Wrapper completo de encoder Transformer + mean pooling + cabeza CORAL."""

    def __init__(self, model_name: str = "xlm-roberta-base", dropout_rate: float = 0.2):
        super().__init__()
        from transformers import AutoConfig, AutoModel

        self.model_name = model_name
        self.config = _load_hf_auto(AutoConfig, model_name)
        self.encoder = _load_hf_auto(AutoModel, model_name, config=self.config)
        self.coral_head = CoralOrdinalHead(
            hidden_size=self.config.hidden_size,
            num_classes=6,
            dropout_rate=dropout_rate,
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        token_embeddings = outputs.last_hidden_state  # (B, L, H)
        mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * mask_expanded, dim=1)
        sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
        mean_pooled = sum_embeddings / sum_mask
        return self.coral_head(mean_pooled)


class AsagCoralDataset(Dataset):
    """Dataset de tripletas [Pregunta + Referencia] y [RespuestaEstudiante] sin normalizar código."""

    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer,
        max_length: int = 256,
        with_labels: bool = True,
        question_col: str = "QuestionText_ES",
        ref_col: str = "ReferenceAnswer_ES",
        ans_col: str = "StudentAnswer_ES",
    ):
        self.encodings = []
        sep = tokenizer.sep_token or "</s>"
        for q, r, a in zip(df[question_col], df[ref_col], df[ans_col]):
            pair_left = f"{str(q).strip()} {sep} {str(r).strip()}"
            enc = tokenizer(
                pair_left,
                str(a),
                truncation=True,
                max_length=max_length,
            )
            self.encodings.append(enc)

        self.with_labels = with_labels
        if with_labels:
            self.soft_targets = compute_soft_ordinal_targets(
                df["Score1"].to_numpy(), df["Score2"].to_numpy()
            ).astype(np.float32)
        else:
            self.soft_targets = None

    def __len__(self) -> int:
        return len(self.encodings)

    def __getitem__(self, idx: int) -> Dict:
        item = {
            "input_ids": self.encodings[idx]["input_ids"],
            "attention_mask": self.encodings[idx]["attention_mask"],
        }
        if self.with_labels:
            item["soft_targets"] = self.soft_targets[idx]
        return item


def make_dynamic_collate_fn(pad_token_id: int):
    """Acolchado dinámico al máximo del lote (hasta max_length=256) manteniendo idéntica salida matemática."""

    def collate(batch: List[Dict]) -> Dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids = []
        attention_mask = []
        for x in batch:
            pad_n = max_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_token_id] * pad_n)
            attention_mask.append(x["attention_mask"] + [0] * pad_n)

        out = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }
        if "soft_targets" in batch[0]:
            out["soft_targets"] = torch.tensor(
                np.stack([x["soft_targets"] for x in batch], axis=0),
                dtype=torch.float32,
            )
        return out

    return collate


@torch.no_grad()
def predict_transformer_logits(
    model: TransformerCoralClassifier,
    tokenizer,
    df: pd.DataFrame,
    device: torch.device,
    max_length: int = 256,
    batch_size: int = 64,
) -> np.ndarray:
    """Genera matriz (N, 5) de logits ordinales crudos con el encoder + cabeza CORAL."""
    if len(df) == 0:
        return np.zeros((0, 5), dtype=np.float64)
    ds = AsagCoralDataset(df, tokenizer=tokenizer, max_length=max_length, with_labels=False)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=make_dynamic_collate_fn(pad_id))
    model.eval()
    chunks = []
    for batch in loader:
        logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        chunks.append(logits.cpu().numpy().astype(np.float64))
    return np.vstack(chunks)


def train_transformer_coral(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    model_name: str = "xlm-roberta-base",
    max_length: int = 256,
    batch_size_train: int = 16,
    batch_size_infer: int = 64,
    lr: float = 2e-5,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.10,
    max_epochs: int = 5,
    patience: int = 2,
    dropout_rate: float = 0.2,
    seed: int = 1044,
    checkpoint_path: Optional[str] = None,
) -> Tuple[TransformerCoralClassifier, object, Dict]:
    """Entrena el encoder Transformer + cabeza CORAL con early stopping por QWK en validación."""
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup
    from src.decoder import decode_ordinal_probabilities
    from src.metrics import evaluate_predictions

    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = _load_hf_auto(AutoTokenizer, model_name)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collate_fn = make_dynamic_collate_fn(pad_id)

    train_ds = AsagCoralDataset(train_df, tokenizer=tokenizer, max_length=max_length, with_labels=True)
    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size_train, shuffle=True, collate_fn=collate_fn, generator=g)

    pos_w_np = compute_threshold_pos_weights(train_ds.soft_targets)
    pos_w_tensor = torch.tensor(pos_w_np, dtype=torch.float32, device=device)

    model = TransformerCoralClassifier(model_name=model_name, dropout_rate=dropout_rate).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(1, len(train_loader) * max_epochs)
    warmup_steps = max(1, int(total_steps * warmup_ratio)) if total_steps > 1 else 0
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    val_soft = compute_soft_ordinal_targets(val_df["Score1"].to_numpy(), val_df["Score2"].to_numpy())
    best_qwk = -999.0
    best_state = None
    no_improve = 0
    history = []

    t0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        ep_losses = []
        for batch in train_loader:
            optimizer.zero_grad()
            logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            loss = soft_ordinal_bce_loss(logits, batch["soft_targets"].to(device), pos_weights=pos_w_tensor)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ep_losses.append(float(loss.item()))

        val_logits = predict_transformer_logits(
            model, tokenizer, val_df, device=device, max_length=max_length, batch_size=batch_size_infer
        )
        raw_probs = 1.0 / (1.0 + np.exp(-val_logits))
        dec = decode_ordinal_probabilities(raw_probs)
        m_val = evaluate_predictions(
            y_pred=dec["nota_final"],
            p_cum=raw_probs,
            u_ord=dec["u_ord"],
            score1=val_df["Score1"].to_numpy(),
            score2=val_df["Score2"].to_numpy(),
            target_score=val_df["Target_Score"].to_numpy(),
            soft_targets=val_soft,
            tau_u=0.25,
        )
        ep_info = {
            "epoch": epoch,
            "train_bce_loss": round(float(np.mean(ep_losses)), 4),
            "val_qwk_avg_raw": m_val["qwk_avg"],
            "val_mae_raw": m_val["mae_target"],
        }
        history.append(ep_info)
        print(f"[CORAL {model_name}] Epoch {epoch}/{max_epochs} | loss={ep_info['train_bce_loss']:.4f} | val_qwk_raw={ep_info['val_qwk_avg_raw']:.4f} | val_mae_raw={ep_info['val_mae_raw']:.4f}", flush=True)

        if m_val["qwk_avg"] > best_qwk:
            best_qwk = m_val["qwk_avg"]
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    train_seconds = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    if checkpoint_path is not None:
        from pathlib import Path
        cp = Path(checkpoint_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), cp)

    train_meta = {
        "model_name": model_name,
        "device": str(device),
        "max_length": max_length,
        "batch_size_train": batch_size_train,
        "batch_size_infer": batch_size_infer,
        "lr": lr,
        "weight_decay": weight_decay,
        "warmup_ratio": warmup_ratio,
        "max_epochs": max_epochs,
        "dropout_rate": dropout_rate,
        "train_seconds": round(float(train_seconds), 4),
        "pos_weights_train": [round(float(w), 4) for w in pos_w_np],
        "history": history,
    }
    return model, tokenizer, train_meta


def run_coral_smoke_test(
    n_samples: int = 32,
    hidden_size: int = 768,
    seed: int = 1044,
) -> Dict:
    """Prueba de humo rápida de CoralOrdinalHead + soft_ordinal_bce_loss con embeddings sintéticos."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    true_y = rng.integers(0, 6, size=n_samples)
    signal = ((true_y - 2.5) / 2.5)[:, None].astype(np.float32)
    synth_h = torch.tensor(
        signal * np.ones((1, hidden_size), dtype=np.float32) * 0.25
        + rng.normal(0, 0.3, (n_samples, hidden_size)).astype(np.float32)
    )

    s1 = true_y
    s2 = np.clip(true_y + rng.choice([-1, 0, 0, 0, 1], size=n_samples), 0, 5)
    thresholds = np.arange(1, 6)
    soft_np = 0.5 * (
        (s1[:, None] >= thresholds[None, :]).astype(np.float32)
        + (s2[:, None] >= thresholds[None, :]).astype(np.float32)
    )
    soft_t = torch.tensor(soft_np)

    pos_freq = np.clip(soft_np.mean(axis=0), 1e-4, 1.0 - 1e-4)
    pos_w = torch.tensor((1.0 - pos_freq) / pos_freq, dtype=torch.float32)

    head = CoralOrdinalHead(hidden_size=hidden_size, num_classes=6, dropout_rate=0.2)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-2, weight_decay=0.01)

    head.train()
    losses: List[float] = []
    for _ in range(10):
        opt.zero_grad()
        logits = head(synth_h)
        loss = soft_ordinal_bce_loss(logits, soft_t, pos_weights=pos_w)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    head.eval()
    with torch.no_grad():
        final_logits = head(synth_h).numpy()

    return {
        "is_smoke_test": True,
        "n_samples": int(n_samples),
        "hidden_size": int(hidden_size),
        "initial_bce_loss": round(losses[0], 4),
        "after_10_steps_bce_loss": round(losses[-1], 4),
        "logits_shape": list(final_logits.shape),
        "synthetic_logits": final_logits,
        "synthetic_score1": s1,
        "synthetic_score2": s2,
        "synthetic_target": np.round(0.5 * (s1 + s2)).astype(int),
    }
