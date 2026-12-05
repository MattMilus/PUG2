"""Training, single-batch sanity check, evaluation, and inference routines."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import time
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src import config
from src.checkpointing import load_checkpoint_for_resume, save_checkpoint
from src.logging_utils import ExperimentLogger
from src.metrics import compute_classification_metrics
from src.model import EmotionRNNClassifier
from src.tokenizer import Vocabulary


def build_optimizer(
    model: nn.Module,
    optimizer_name: str = config.OPTIMIZER_NAME,
    lr: float = config.LEARNING_RATE,
    weight_decay: float = config.WEIGHT_DECAY,
    momentum: float = config.SGD_MOMENTUM,
) -> torch.optim.Optimizer:
    """Create optimizer (Adam or SGD per Phase 2 base-model guidance; AdamW also supported)."""
    name = optimizer_name.strip().lower()
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(
            model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
        )
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer '{optimizer_name}'. Choose from: adam, sgd, adamw.")


@torch.no_grad()
def evaluate_loader(
    model: EmotionRNNClassifier,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    label_names: Sequence[str] = config.EMOTION_LABELS,
) -> dict[str, Any]:
    """Evaluate model across a full DataLoader and compute all presentation metrics."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_targets: list[int] = []
    all_preds: list[int] = []

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        lengths = batch["lengths"].to(device)
        labels = batch["labels"].to(device)

        logits = model(input_ids=input_ids, lengths=lengths)
        loss = criterion(logits, labels)

        batch_size = labels.size(0)
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size

        preds = logits.argmax(dim=-1)
        all_targets.extend(labels.cpu().tolist())
        all_preds.extend(preds.cpu().tolist())

    avg_loss = total_loss / max(total_samples, 1)
    cls_metrics = compute_classification_metrics(
        y_true=all_targets,
        y_pred=all_preds,
        label_names=label_names,
    )
    return {
        "loss": avg_loss,
        "accuracy": cls_metrics["accuracy"],
        "macro_f1": cls_metrics["macro_f1"],
        "weighted_f1": cls_metrics["weighted_f1"],
        "per_class_f1": cls_metrics["per_class_f1"],
        "confusion_matrix": cls_metrics["confusion_matrix"],
        "num_samples": total_samples,
    }


def _compute_grad_norm(model: nn.Module) -> float:
    """Compute total L2 norm of parameter gradients."""
    total_sq = 0.0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.detach().data.norm(2).item()
            total_sq += param_norm * param_norm
    return float(total_sq ** 0.5)


def run_sanity_check(
    model: EmotionRNNClassifier,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    train_loader: DataLoader,
    vocab: Vocabulary,
    max_seq_len: int,
    device: torch.device,
    logger: ExperimentLogger,
    hparams: dict[str, Any],
    dataset_metadata: dict[str, Any],
    class_weights: Optional[torch.Tensor] = None,
    steps: int = config.SANITY_STEPS,
    grad_clip_norm: float = config.GRAD_CLIP_NORM,
    ckpt_path: Optional[Path | str] = None,
    log_every: int = 5,
) -> dict[str, Any]:
    """Single-batch overfitting sanity check (Phase 2 requirement).

    Repeatedly optimizes on ONE fixed training batch and verifies that:
      - Gradients flow cleanly through Embedding -> BiLSTM -> Pooling -> Classifier,
      - Weighted Cross-Entropy Loss drops steadily toward ~0,
      - Accuracy, Macro F1, and Weighted F1 converge to ~1.0000.
    """
    batch = next(iter(train_loader))
    input_ids = batch["input_ids"].to(device)
    lengths = batch["lengths"].to(device)
    labels = batch["labels"].to(device)
    texts: list[str] = list(batch["texts"])

    batch_counts = Counter(labels.cpu().tolist())
    batch_dist = {
        config.EMOTION_LABELS[c]: batch_counts.get(c, 0) for c in range(config.NUM_CLASSES)
    }

    logger.log_info(
        f"[SANITY] Rozpoczynam sanity check: overfitting na 1 batchu treningowym "
        f"(batch_size={labels.size(0)}, steps={steps})"
    )
    logger.log_info(f"[SANITY] Rozkład klas w batchu: {batch_dist}")
    for i in range(min(3, len(texts))):
        lbl_name = config.EMOTION_LABELS[int(labels[i].item())]
        preview = texts[i][:100] + ("..." if len(texts[i]) > 100 else "")
        logger.log_info(f"[SANITY] Przykład {i + 1} [{lbl_name}]: {preview}")

    model.train()
    initial_loss: Optional[float] = None
    final_loss = 0.0
    final_metrics: dict[str, Any] = {}

    start_time = time.perf_counter()
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        logits = model(input_ids=input_ids, lengths=lengths)
        loss = criterion(logits, labels)
        loss.backward()

        grad_norm = _compute_grad_norm(model)
        if grad_clip_norm > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        optimizer.step()

        loss_val = float(loss.item())
        if initial_loss is None:
            initial_loss = loss_val
        final_loss = loss_val

        preds = logits.argmax(dim=-1).detach().cpu().numpy()
        targets = labels.detach().cpu().numpy()
        cls_metrics = compute_classification_metrics(targets, preds)
        final_metrics = cls_metrics

        if step == 1 or step % log_every == 0 or step == steps:
            logger.log_scalars(
                step=step,
                metrics={
                    "loss": loss_val,
                    "acc": float(cls_metrics["accuracy"]),
                    "macro_f1": float(cls_metrics["macro_f1"]),
                    "weighted_f1": float(cls_metrics["weighted_f1"]),
                    "grad_norm": grad_norm,
                },
                split="sanity_batch",
            )

    elapsed = time.perf_counter() - start_time
    final_acc = float(final_metrics["accuracy"])
    final_macro_f1 = float(final_metrics["macro_f1"])
    final_weighted_f1 = float(final_metrics["weighted_f1"])

    logger.log_confusion_matrix(
        cm=final_metrics["confusion_matrix"],
        split="sanity_batch",
        step=steps,
    )

    passed = final_acc >= 0.98 and final_loss < 0.05
    status_str = "PASS" if passed else "FAIL"
    logger.log_info(
        f"[SANITY] SANITY_CHECK_STATUS: {status_str} | "
        f"initial_loss={initial_loss:.6f} -> final_loss={final_loss:.6f} | "
        f"final_acc={final_acc:.4f} | final_macro_f1={final_macro_f1:.4f} | "
        f"elapsed={elapsed:.2f}s"
    )

    if ckpt_path is not None:
        saved = save_checkpoint(
            path=ckpt_path,
            model=model,
            optimizer=optimizer,
            vocab=vocab,
            max_seq_len=max_seq_len,
            epoch=1,
            global_step=steps,
            best_metric_name="sanity_macro_f1",
            best_metric_value=final_macro_f1,
            best_val_loss=final_loss,
            early_stopping_counter=0,
            hparams=hparams,
            dataset_metadata=dataset_metadata,
            class_weights=class_weights,
            metrics={
                "sanity_initial_loss": initial_loss,
                "sanity_final_loss": final_loss,
                "sanity_final_acc": final_acc,
                "sanity_final_macro_f1": final_macro_f1,
                "sanity_final_weighted_f1": final_weighted_f1,
            },
        )
        logger.log_info(f"[SANITY] Zapisano checkpoint sanity check: {saved}")

    summary = {
        "passed": passed,
        "sanity_initial_loss": float(initial_loss or 0.0),
        "sanity_final_loss": final_loss,
        "sanity_final_acc": final_acc,
        "sanity_final_macro_f1": final_macro_f1,
        "sanity_final_weighted_f1": final_weighted_f1,
        "elapsed_sec": round(elapsed, 3),
    }
    logger.log_hparams(
        {
            "sanity_passed": 1.0 if passed else 0.0,
            "sanity_initial_loss": summary["sanity_initial_loss"],
            "sanity_final_loss": summary["sanity_final_loss"],
            "sanity_final_acc": summary["sanity_final_acc"],
            "sanity_final_macro_f1": summary["sanity_final_macro_f1"],
            "sanity_final_weighted_f1": summary["sanity_final_weighted_f1"],
        }
    )
    return summary


def run_training(
    model: EmotionRNNClassifier,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: Optional[DataLoader],
    vocab: Vocabulary,
    max_seq_len: int,
    device: torch.device,
    logger: ExperimentLogger,
    hparams: dict[str, Any],
    dataset_metadata: dict[str, Any],
    class_weights: Optional[torch.Tensor] = None,
    epochs: int = config.EPOCHS,
    grad_clip_norm: float = config.GRAD_CLIP_NORM,
    early_stopping_patience: int = config.EARLY_STOPPING_PATIENCE,
    early_stopping_min_delta: float = config.EARLY_STOPPING_MIN_DELTA,
    best_ckpt_path: Path | str = config.CHECKPOINTS_DIR / "best_model.pt",
    last_ckpt_path: Path | str = config.CHECKPOINTS_DIR / "last_model.pt",
    resume_path: Optional[Path | str] = None,
    log_interval: int = 100,
) -> dict[str, Any]:
    """Full training loop with checkpointing, Early Stopping, and isolated test eval."""
    start_epoch = 1
    global_step = 0
    best_val_macro_f1 = -1.0
    best_val_weighted_f1 = 0.0
    best_val_acc = 0.0
    best_val_loss = float("inf")
    best_epoch = 0
    early_stopping_counter = 0

    if resume_path is not None:
        resume_state = load_checkpoint_for_resume(resume_path, model, optimizer, device)
        start_epoch = resume_state["start_epoch"]
        global_step = resume_state["global_step"]
        best_val_macro_f1 = resume_state["best_metric_value"]
        best_val_loss = resume_state["best_val_loss"]
        early_stopping_counter = resume_state["early_stopping_counter"]
        logger.log_info(
            f"[TRAIN] Wznowiono trening z checkpointu {resume_path} "
            f"(start_epoch={start_epoch}, global_step={global_step}, "
            f"best_val_macro_f1={best_val_macro_f1:.4f})"
        )

    total_start = time.perf_counter()
    epochs_completed = start_epoch - 1

    for epoch in range(start_epoch, epochs + 1):
        epoch_start = time.perf_counter()
        model.train()

        running_loss = 0.0
        running_samples = 0
        epoch_targets: list[int] = []
        epoch_preds: list[int] = []

        for batch_idx, batch in enumerate(train_loader, start=1):
            global_step += 1
            optimizer.zero_grad(set_to_none=True)

            input_ids = batch["input_ids"].to(device)
            lengths = batch["lengths"].to(device)
            labels = batch["labels"].to(device)

            logits = model(input_ids=input_ids, lengths=lengths)
            loss = criterion(logits, labels)
            loss.backward()

            grad_norm = _compute_grad_norm(model)
            if grad_clip_norm > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

            batch_size = labels.size(0)
            loss_val = float(loss.item())
            running_loss += loss_val * batch_size
            running_samples += batch_size

            preds = logits.argmax(dim=-1)
            epoch_targets.extend(labels.detach().cpu().tolist())
            epoch_preds.extend(preds.detach().cpu().tolist())

            if log_interval > 0 and (global_step % log_interval == 0 or batch_idx == 1):
                batch_acc = float((preds == labels).float().mean().item())
                current_lr = float(optimizer.param_groups[0]["lr"])
                logger.log_scalars(
                    step=global_step,
                    epoch=epoch,
                    metrics={
                        "batch_loss": loss_val,
                        "batch_acc": batch_acc,
                        "grad_norm": grad_norm,
                        "lr": current_lr,
                    },
                    split="train_step",
                    print_stdout=(global_step % log_interval == 0),
                )

        # End-of-epoch training summary
        train_loss = running_loss / max(running_samples, 1)
        train_cls = compute_classification_metrics(epoch_targets, epoch_preds)
        logger.log_scalars(
            step=global_step,
            epoch=epoch,
            metrics={
                "loss": train_loss,
                "acc": float(train_cls["accuracy"]),
                "macro_f1": float(train_cls["macro_f1"]),
                "weighted_f1": float(train_cls["weighted_f1"]),
            },
            split="train_epoch",
        )

        # Validation evaluation
        val_res = evaluate_loader(model, val_loader, criterion, device)
        val_scalars: dict[str, float | int] = {
            "loss": float(val_res["loss"]),
            "acc": float(val_res["accuracy"]),
            "macro_f1": float(val_res["macro_f1"]),
            "weighted_f1": float(val_res["weighted_f1"]),
            "epoch_sec": round(time.perf_counter() - epoch_start, 2),
        }
        for cls_name, cls_f1 in val_res["per_class_f1"].items():
            val_scalars[f"f1_{cls_name}"] = float(cls_f1)

        logger.log_scalars(step=global_step, epoch=epoch, metrics=val_scalars, split="val")
        epochs_completed = epoch

        # Check improvement on primary metric (Macro F1)
        improved = float(val_res["macro_f1"]) > (best_val_macro_f1 + early_stopping_min_delta)
        if improved:
            best_val_macro_f1 = float(val_res["macro_f1"])
            best_val_weighted_f1 = float(val_res["weighted_f1"])
            best_val_acc = float(val_res["accuracy"])
            best_val_loss = float(val_res["loss"])
            best_epoch = epoch
            early_stopping_counter = 0

            saved_best = save_checkpoint(
                path=best_ckpt_path,
                model=model,
                optimizer=optimizer,
                vocab=vocab,
                max_seq_len=max_seq_len,
                epoch=epoch,
                global_step=global_step,
                best_metric_name="val_macro_f1",
                best_metric_value=best_val_macro_f1,
                best_val_loss=best_val_loss,
                early_stopping_counter=early_stopping_counter,
                hparams=hparams,
                dataset_metadata=dataset_metadata,
                class_weights=class_weights,
                metrics={
                    "val_loss": best_val_loss,
                    "val_acc": best_val_acc,
                    "val_macro_f1": best_val_macro_f1,
                    "val_weighted_f1": best_val_weighted_f1,
                    "val_per_class_f1": val_res["per_class_f1"],
                },
            )
            logger.log_confusion_matrix(
                cm=val_res["confusion_matrix"],
                split="val_best",
                step=global_step,
                epoch=epoch,
            )
            logger.log_info(
                f"[CKPT] Nowy najlepszy model zapisany do {saved_best} "
                f"(epoch={epoch}, val_macro_f1={best_val_macro_f1:.4f}, "
                f"val_weighted_f1={best_val_weighted_f1:.4f}, val_acc={best_val_acc:.4f})"
            )
        else:
            early_stopping_counter += 1
            logger.log_info(
                f"[EARLY_STOP] Brak poprawy val_macro_f1 "
                f"({early_stopping_counter}/{early_stopping_patience})"
            )

        # Always save latest checkpoint so training is resumable after any epoch
        save_checkpoint(
            path=last_ckpt_path,
            model=model,
            optimizer=optimizer,
            vocab=vocab,
            max_seq_len=max_seq_len,
            epoch=epoch,
            global_step=global_step,
            best_metric_name="val_macro_f1",
            best_metric_value=best_val_macro_f1,
            best_val_loss=best_val_loss,
            early_stopping_counter=early_stopping_counter,
            hparams=hparams,
            dataset_metadata=dataset_metadata,
            class_weights=class_weights,
            metrics={
                "val_loss": float(val_res["loss"]),
                "val_acc": float(val_res["accuracy"]),
                "val_macro_f1": float(val_res["macro_f1"]),
                "val_weighted_f1": float(val_res["weighted_f1"]),
            },
        )

        if early_stopping_patience > 0 and early_stopping_counter >= early_stopping_patience:
            logger.log_info(
                f"[EARLY_STOP] Zatrzymano trening po epoce {epoch} "
                f"(najlepsza epoka: {best_epoch}, best_val_macro_f1={best_val_macro_f1:.4f})."
            )
            break

    total_elapsed = time.perf_counter() - total_start
    final_summary: dict[str, Any] = {
        "best_epoch": best_epoch,
        "epochs_completed": epochs_completed,
        "best_val_macro_f1": best_val_macro_f1,
        "best_val_weighted_f1": best_val_weighted_f1,
        "best_val_acc": best_val_acc,
        "best_val_loss": best_val_loss,
        "total_train_sec": round(total_elapsed, 2),
    }

    # Final evaluation on isolated test split using best checkpoint weights
    if test_loader is not None and Path(best_ckpt_path).exists():
        best_ckpt = torch.load(Path(best_ckpt_path), map_location=device, weights_only=False)
        model.load_state_dict(best_ckpt["model_state_dict"])
        test_res = evaluate_loader(model, test_loader, criterion, device)

        test_scalars: dict[str, float | int] = {
            "loss": float(test_res["loss"]),
            "acc": float(test_res["accuracy"]),
            "macro_f1": float(test_res["macro_f1"]),
            "weighted_f1": float(test_res["weighted_f1"]),
        }
        for cls_name, cls_f1 in test_res["per_class_f1"].items():
            test_scalars[f"f1_{cls_name}"] = float(cls_f1)

        logger.log_scalars(step=global_step, epoch=best_epoch, metrics=test_scalars, split="test")
        logger.log_confusion_matrix(
            cm=test_res["confusion_matrix"],
            split="test",
            step=global_step,
            epoch=best_epoch,
        )

        final_summary.update(
            {
                "test_loss": float(test_res["loss"]),
                "test_acc": float(test_res["accuracy"]),
                "test_macro_f1": float(test_res["macro_f1"]),
                "test_weighted_f1": float(test_res["weighted_f1"]),
            }
        )

        # Persist test metrics inside best_model.pt metadata so Demo app can display them
        best_ckpt["metrics"] = dict(best_ckpt.get("metrics", {}))
        best_ckpt["metrics"].update(
            {
                "test_loss": float(test_res["loss"]),
                "test_acc": float(test_res["accuracy"]),
                "test_macro_f1": float(test_res["macro_f1"]),
                "test_weighted_f1": float(test_res["weighted_f1"]),
                "test_per_class_f1": test_res["per_class_f1"],
            }
        )
        tmp_best = Path(best_ckpt_path).with_suffix(".pt.tmp")
        torch.save(best_ckpt, tmp_best)
        tmp_best.replace(Path(best_ckpt_path))

    logger.log_hparams(final_summary)
    return final_summary


@torch.no_grad()
def predict_text(
    model: EmotionRNNClassifier,
    vocab: Vocabulary,
    text: str,
    device: torch.device,
    max_seq_len: int = config.MAX_SEQ_LEN,
    label_names: Sequence[str] = config.EMOTION_LABELS,
) -> dict[str, Any]:
    """Run single-text inference and return predicted emotion, probabilities, and tokens."""
    model.eval()
    encoded = vocab.encode(text, max_len=max_seq_len)
    input_ids = torch.tensor([encoded], dtype=torch.long, device=device)
    lengths = torch.tensor([len(encoded)], dtype=torch.long, device=device)

    logits = model(input_ids=input_ids, lengths=lengths)
    probs = F.softmax(logits, dim=-1).squeeze(0).cpu().tolist()

    best_idx = int(np.argmax(probs))
    predicted_label = str(label_names[best_idx])
    confidence = float(probs[best_idx])

    prob_map = {str(label_names[i]): float(probs[i]) for i in range(len(label_names))}
    sorted_probs = sorted(prob_map.items(), key=lambda kv: kv[1], reverse=True)
    token_info = vocab.inspect_tokens(text, max_len=max_seq_len)

    return {
        "text": text,
        "predicted_id": best_idx,
        "predicted_label": predicted_label,
        "confidence": confidence,
        "probabilities": prob_map,
        "ranked_probabilities": [
            {"label": lbl, "probability": prob} for lbl, prob in sorted_probs
        ],
        "tokens": token_info,
        "num_tokens": len(token_info),
        "unknown_tokens": sum(1 for t in token_info if not t["known"]),
    }
