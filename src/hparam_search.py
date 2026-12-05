"""Hyperparameter selection runner with TensorBoard HParams Dashboard logging.

Satisfies Phase 2 rubric item:
  - Hyperparameters selection logging [2 pts]

Runs a controlled comparison of hyperparameter configurations on the EXACT same
deterministic dataset split, logging every trial to:
  - TensorBoard Scalars & HParams Dashboard (`logs/tb/`)
  - Per-trial searchable `.txt` logs (`logs/txt/`)
  - Unified CSV history (`logs/hparams_history.csv`)
  - Ranked plain-text comparison summary (`logs/txt/*_hparam_search_summary.txt`)
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn

from src import config
from src.data import compute_class_weights, create_dataloaders, prepare_or_load_splits
from src.logging_utils import ExperimentLogger
from src.model import EmotionRNNClassifier
from src.tokenizer import Vocabulary
from src.trainer import build_optimizer, run_training
from src.utils import count_parameters, get_device, set_seed

# Default Phase 2 baseline hyperparameter grid (no regularization first; Adam vs SGD)
DEFAULT_HPARAM_TRIALS: list[dict[str, Any]] = [
    {
        "trial_name": "bilstm_adam_lr1e3_h128",
        "optimizer": "adam",
        "lr": 1e-3,
        "embedding_dim": 128,
        "hidden_dim": 128,
        "num_layers": 1,
        "bidirectional": True,
        "batch_size": 64,
    },
    {
        "trial_name": "bilstm_adam_lr5e4_h192",
        "optimizer": "adam",
        "lr": 5e-4,
        "embedding_dim": 128,
        "hidden_dim": 192,
        "num_layers": 1,
        "bidirectional": True,
        "batch_size": 64,
    },
    {
        "trial_name": "lstm_adam_lr1e3_h128",
        "optimizer": "adam",
        "lr": 1e-3,
        "embedding_dim": 128,
        "hidden_dim": 128,
        "num_layers": 1,
        "bidirectional": False,
        "batch_size": 64,
    },
    {
        "trial_name": "bilstm_sgd_lr5e2_h128",
        "optimizer": "sgd",
        "lr": 5e-2,
        "embedding_dim": 128,
        "hidden_dim": 128,
        "num_layers": 1,
        "bidirectional": True,
        "batch_size": 64,
    },
]


def run_hparam_search(
    dataset_size: Optional[int] = config.DATASET_SIZE,
    data_seed: int = config.DATA_SEED,
    model_seed: int = config.MODEL_SEED,
    epochs: int = 3,
    early_stopping_patience: int = 2,
    max_vocab_size: int = config.MAX_VOCAB_SIZE,
    min_freq: int = config.MIN_TOKEN_FREQ,
    max_seq_len: int = config.MAX_SEQ_LEN,
    log_dir: Path | str = config.LOGS_DIR,
    ckpt_dir: Path | str = config.CHECKPOINTS_DIR / "hparam_search",
    prefer_cpu: bool = False,
    trials: Optional[list[dict[str, Any]]] = None,
) -> list[dict[str, Any]]:
    """Execute hyperparameter selection trials on the exact same deterministic data split."""
    device = get_device(prefer_cpu=prefer_cpu)
    trial_configs = trials if trials is not None else DEFAULT_HPARAM_TRIALS

    splits = prepare_or_load_splits(dataset_size=dataset_size, data_seed=data_seed)
    vocab = Vocabulary.build(
        splits.train["text"].tolist(),
        max_vocab_size=max_vocab_size,
        min_freq=min_freq,
    )
    class_weights = compute_class_weights(splits.train["label"], device=device)

    results: list[dict[str, Any]] = []
    ckpt_root = Path(ckpt_dir)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    print(
        f"\n[HPARAM_SEARCH] Rozpoczynam porównanie {len(trial_configs)} konfiguracji "
        f"(dataset_size={splits.metadata['selected_total_rows']}, "
        f"sha256={splits.metadata['sha256']['combined'][:12]}..., epochs={epochs}, device={device})"
    )

    for idx, cfg in enumerate(trial_configs, start=1):
        trial_name = str(cfg["trial_name"])
        print(f"\n--- Trial {idx}/{len(trial_configs)}: {trial_name} ---")
        set_seed(model_seed)

        train_loader, val_loader, test_loader = create_dataloaders(
            splits=splits,
            vocab=vocab,
            max_len=max_seq_len,
            batch_size=int(cfg["batch_size"]),
            seed=model_seed,
        )

        model = EmotionRNNClassifier(
            vocab_size=len(vocab),
            num_classes=config.NUM_CLASSES,
            embedding_dim=int(cfg["embedding_dim"]),
            hidden_dim=int(cfg["hidden_dim"]),
            num_layers=int(cfg["num_layers"]),
            bidirectional=bool(cfg["bidirectional"]),
            dropout=0.0,
        ).to(device)

        total_params, trainable_params = count_parameters(model)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = build_optimizer(
            model=model,
            optimizer_name=str(cfg["optimizer"]),
            lr=float(cfg["lr"]),
            weight_decay=0.0,
        )

        hparams: dict[str, Any] = {
            "mode": "hparam_search",
            "trial_name": trial_name,
            "arch": "bilstm" if cfg["bidirectional"] else "lstm",
            "optimizer": cfg["optimizer"],
            "lr": cfg["lr"],
            "embedding_dim": cfg["embedding_dim"],
            "hidden_dim": cfg["hidden_dim"],
            "num_layers": cfg["num_layers"],
            "bidirectional": cfg["bidirectional"],
            "dropout": 0.0,
            "weight_decay": 0.0,
            "batch_size": cfg["batch_size"],
            "epochs": epochs,
            "max_seq_len": max_seq_len,
            "vocab_size": len(vocab),
            "dataset_size": splits.metadata["selected_total_rows"],
            "data_seed": data_seed,
            "model_seed": model_seed,
            "use_class_weights": True,
            "total_params": total_params,
            "device": str(device),
        }

        logger = ExperimentLogger(log_dir=log_dir, run_name=f"hp_{trial_name}", hparams=hparams)
        logger.log_info(
            f"[INFO] Model params: total={total_params:,}, trainable={trainable_params:,} | "
            f"dataset_sha256={splits.metadata['sha256']['combined']}"
        )

        try:
            summary = run_training(
                model=model,
                optimizer=optimizer,
                criterion=criterion,
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                vocab=vocab,
                max_seq_len=max_seq_len,
                device=device,
                logger=logger,
                hparams=hparams,
                dataset_metadata=splits.metadata,
                class_weights=class_weights,
                epochs=epochs,
                early_stopping_patience=early_stopping_patience,
                best_ckpt_path=ckpt_root / f"{trial_name}_best.pt",
                last_ckpt_path=ckpt_root / f"{trial_name}_last.pt",
                log_interval=200,
            )
        finally:
            logger.close()

        results.append(
            {
                "trial_name": trial_name,
                "optimizer": cfg["optimizer"],
                "lr": cfg["lr"],
                "hidden_dim": cfg["hidden_dim"],
                "bidirectional": cfg["bidirectional"],
                "best_val_macro_f1": summary["best_val_macro_f1"],
                "best_val_weighted_f1": summary["best_val_weighted_f1"],
                "best_val_acc": summary["best_val_acc"],
                "test_macro_f1": summary.get("test_macro_f1", 0.0),
                "test_acc": summary.get("test_acc", 0.0),
                "best_ckpt": str(ckpt_root / f"{trial_name}_best.pt"),
                "txt_log": str(logger.txt_path),
            }
        )

    ranked = sorted(results, key=lambda r: r["best_val_macro_f1"], reverse=True)

    # Save ranked plain-text summary report
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_path = Path(log_dir) / "txt" / f"{stamp}_hparam_search_summary.txt"
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "=" * 92,
        f"HYPERPARAMETER SELECTION SUMMARY ({stamp})",
        f"Dataset: {splits.metadata['source_dataset']} | Size: {splits.metadata['selected_total_rows']} | "
        f"Seed: {data_seed} | SHA256: {splits.metadata['sha256']['combined']}",
        "=" * 92,
        f"{'Rank':<5} {'Trial':<28} {'Opt':<6} {'LR':<9} {'Hid':<5} {'ValMacroF1':<11} {'ValAcc':<9} {'TestMacroF1':<11}",
        "-" * 92,
    ]
    for rank, row in enumerate(ranked, start=1):
        lines.append(
            f"{rank:<5} {row['trial_name']:<28} {row['optimizer']:<6} {row['lr']:<9.1e} "
            f"{row['hidden_dim']:<5} {row['best_val_macro_f1']:<11.4f} {row['best_val_acc']:<9.4f} "
            f"{row['test_macro_f1']:<11.4f}"
        )
    lines.append("=" * 92)
    if ranked:
        lines.append(
            f"BEST CONFIGURATION: {ranked[0]['trial_name']} "
            f"(val_macro_f1={ranked[0]['best_val_macro_f1']:.4f}, "
            f"test_macro_f1={ranked[0]['test_macro_f1']:.4f})"
        )

    report = "\n".join(lines)
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(report + "\n")

    print("\n" + report)
    print(f"[HPARAM_SEARCH] Raport zapisany do: {summary_path}")
    return ranked
