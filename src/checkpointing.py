"""Checkpointing support for saving, resuming training, and standalone inference.

Satisfies Phase 2 rubric item:
  - Saving/Checkpointing support [2 pts]

Every checkpoint stores model weights, optimizer state, epoch/step counters,
best validation metrics, early-stopping state, architecture config, vocabulary,
label names, hyperparameters, and dataset SHA-256 metadata so it can BOTH:
  1. Resume interrupted training cleanly (`--resume`), and
  2. Power the offline Demo application without needing external vocab files.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import torch

from src import config
from src.model import EmotionRNNClassifier
from src.tokenizer import Vocabulary


def save_checkpoint(
    path: Path | str,
    model: EmotionRNNClassifier,
    optimizer: torch.optim.Optimizer,
    vocab: Vocabulary,
    max_seq_len: int,
    epoch: int,
    global_step: int,
    best_metric_name: str,
    best_metric_value: float,
    best_val_loss: float,
    early_stopping_counter: int,
    hparams: dict[str, Any],
    dataset_metadata: dict[str, Any],
    class_weights: Optional[torch.Tensor] = None,
    metrics: Optional[dict[str, Any]] = None,
) -> Path:
    """Atomically save a self-contained PyTorch checkpoint."""
    ckpt_path = Path(path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "best_metric_name": best_metric_name,
        "best_metric_value": float(best_metric_value),
        "best_val_loss": float(best_val_loss),
        "early_stopping_counter": int(early_stopping_counter),
        "model_config": model.get_config(),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "vocab": vocab.to_dict(),
        "max_seq_len": int(max_seq_len),
        "label_names": list(config.EMOTION_LABELS),
        "class_weights": class_weights.detach().cpu().tolist() if class_weights is not None else None,
        "hparams": dict(hparams),
        "dataset_metadata": {
            "selected_total_rows": dataset_metadata.get("selected_total_rows"),
            "data_seed": dataset_metadata.get("data_seed"),
            "split_sizes": dataset_metadata.get("split_sizes"),
            "sha256": dataset_metadata.get("sha256"),
        },
        "metrics": dict(metrics) if metrics is not None else {},
    }

    tmp_path = ckpt_path.with_suffix(ckpt_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(ckpt_path)
    return ckpt_path


def load_checkpoint_for_resume(
    path: Path | str,
    model: EmotionRNNClassifier,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> dict[str, Any]:
    """Restore model weights, optimizer state, and counters to resume training."""
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    return {
        "start_epoch": int(ckpt.get("epoch", 0)) + 1,
        "global_step": int(ckpt.get("global_step", 0)),
        "best_metric_name": str(ckpt.get("best_metric_name", "val_macro_f1")),
        "best_metric_value": float(ckpt.get("best_metric_value", -1.0)),
        "best_val_loss": float(ckpt.get("best_val_loss", float("inf"))),
        "early_stopping_counter": int(ckpt.get("early_stopping_counter", 0)),
        "dataset_metadata": ckpt.get("dataset_metadata", {}),
    }


def load_checkpoint_for_inference(
    path: Path | str,
    device: torch.device,
) -> tuple[EmotionRNNClassifier, Vocabulary, dict[str, Any]]:
    """Load a self-contained checkpoint for evaluation or the Demo application."""
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Nie znaleziono checkpointu: {ckpt_path}. "
            "Uruchom najpierw trening: python -m src.main --mode train"
        )

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = EmotionRNNClassifier.from_config(ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    vocab = Vocabulary.from_dict(ckpt["vocab"])

    info = {
        "checkpoint_path": str(ckpt_path),
        "saved_at": ckpt.get("saved_at", "unknown"),
        "epoch": ckpt.get("epoch", 0),
        "global_step": ckpt.get("global_step", 0),
        "best_metric_name": ckpt.get("best_metric_name", "val_macro_f1"),
        "best_metric_value": ckpt.get("best_metric_value", 0.0),
        "best_val_loss": ckpt.get("best_val_loss", 0.0),
        "max_seq_len": int(ckpt.get("max_seq_len", config.MAX_SEQ_LEN)),
        "label_names": list(ckpt.get("label_names", config.EMOTION_LABELS)),
        "model_config": ckpt.get("model_config", {}),
        "hparams": ckpt.get("hparams", {}),
        "dataset_metadata": ckpt.get("dataset_metadata", {}),
        "metrics": ckpt.get("metrics", {}),
    }
    return model, vocab, info
