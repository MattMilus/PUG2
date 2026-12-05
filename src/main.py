"""Main CLI entry point for Emotion Classification in English Text (Phase 2).

Supports five modes:
  - prepare_data  : Download (once) & build/verify deterministic 80/10/10 dataset splits
  - sanity        : Single-batch overfitting sanity check (logs saved to logs/sanity_check/)
  - train         : Train base BiLSTM/LSTM model with Weighted Cross-Entropy & Early Stopping
  - eval          : Evaluate any saved checkpoint on the isolated test split
  - hparam_search : Run hyperparameter comparison logged to TensorBoard HParams Dashboard

Usage examples:
  python -m src.main --mode sanity
  python -m src.main --mode train
  python -m src.main --mode hparam_search --epochs 3
  python -m src.main --mode eval --checkpoint checkpoints/best_model.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

# Allow running both `python -m src.main` and `python src/main.py` directly
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import torch
import torch.nn as nn

from src import config
from src.checkpointing import load_checkpoint_for_inference
from src.data import (
    compute_class_weights,
    create_dataloaders,
    prepare_or_load_splits,
)
from src.hparam_search import run_hparam_search
from src.logging_utils import ExperimentLogger
from src.metrics import format_confusion_matrix_text
from src.model import EmotionRNNClassifier
from src.tokenizer import Vocabulary
from src.trainer import build_optimizer, evaluate_loader, run_sanity_check, run_training
from src.utils import count_parameters, get_device, set_seed


def _parse_dataset_size(raw: str) -> int | None:
    if raw.strip().lower() in {"all", "none", "full", "-1"}:
        return None
    val = int(raw)
    if val <= 0:
        raise argparse.ArgumentTypeError("--dataset-size musi być liczbą dodatnią albo 'all'.")
    return val


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Klasyfikacja emocji w tekście angielskim (PUG - Etap 2)"
    )
    parser.add_argument(
        "--mode",
        choices=["prepare_data", "sanity", "train", "eval", "hparam_search"],
        default="sanity",
        help="Tryb uruchomienia programu.",
    )

    # Dataset configuration (defaults read from src/config.py -> easy to change in code!)
    parser.add_argument(
        "--dataset-size",
        type=_parse_dataset_size,
        default=config.DATASET_SIZE,
        help=f"Wielkość wyselekcjonowanej puli danych (domyślnie {config.DATASET_SIZE} z src/config.py, lub 'all').",
    )
    parser.add_argument("--data-seed", type=int, default=config.DATA_SEED)
    parser.add_argument("--model-seed", type=int, default=config.MODEL_SEED)
    parser.add_argument(
        "--force-rebuild-data",
        action="store_true",
        help="Wymuś ponowne wygenerowanie deterministycznego podziału z lokalnego pliku raw.",
    )

    # Tokenizer / vocabulary
    parser.add_argument("--max-vocab-size", type=int, default=config.MAX_VOCAB_SIZE)
    parser.add_argument("--min-freq", type=int, default=config.MIN_TOKEN_FREQ)
    parser.add_argument("--max-len", type=int, default=config.MAX_SEQ_LEN)

    # Base model architecture (Slide 4: LSTM / BiLSTM with Word Embeddings trained from scratch)
    parser.add_argument("--embedding-dim", type=int, default=config.EMBEDDING_DIM)
    parser.add_argument("--hidden-dim", type=int, default=config.HIDDEN_DIM)
    parser.add_argument("--num-layers", type=int, default=config.NUM_LAYERS)
    parser.add_argument(
        "--unidirectional",
        action="store_true",
        help="Użyj jednokierunkowego LSTM zamiast domyślnego BiLSTM.",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=config.DROPOUT,
        help="Dropout (domyślnie 0.0 w modelu bazowym Etapu 2 — bez regularyzacji na starcie).",
    )

    # Training & optimizer (Phase 2 diagram: Adam or SGD, Weighted Cross-Entropy, Early Stopping)
    parser.add_argument(
        "--optimizer",
        choices=["adam", "sgd", "adamw"],
        default=config.OPTIMIZER_NAME,
    )
    parser.add_argument("--lr", type=float, default=None, help="Learning rate (domyślnie wg trybu).")
    parser.add_argument("--weight-decay", type=float, default=config.WEIGHT_DECAY)
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size (domyślnie wg trybu).")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--grad-clip", type=float, default=config.GRAD_CLIP_NORM)
    parser.add_argument("--early-stopping-patience", type=int, default=config.EARLY_STOPPING_PATIENCE)
    parser.add_argument(
        "--no-class-weights",
        action="store_true",
        help="Wyłącz wagi klas w Cross-Entropy (domyślnie Weighted Cross-Entropy zgodnie z prezentacją).",
    )

    # Sanity check parameters
    parser.add_argument("--sanity-steps", type=int, default=config.SANITY_STEPS)
    parser.add_argument("--sanity-log-every", type=int, default=5)

    # Paths & checkpointing
    parser.add_argument("--log-dir", type=Path, default=config.LOGS_DIR)
    parser.add_argument("--ckpt-dir", type=Path, default=config.CHECKPOINTS_DIR)
    parser.add_argument("--checkpoint", type=Path, default=config.CHECKPOINTS_DIR / "best_model.pt")
    parser.add_argument("--resume", type=Path, default=None, help="Ścieżka do checkpointu do wznowienia treningu.")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--cpu", action="store_true", help="Wymuś uruchomienie na CPU.")
    parser.add_argument("--log-interval", type=int, default=100)
    return parser.parse_args()


def _log_dataset_summary(logger: ExperimentLogger, metadata: dict[str, Any]) -> None:
    split_sizes = metadata["split_sizes"]
    sha = metadata["sha256"]
    logger.log_info(
        f"[DATA] Źródło: {metadata['source_dataset']} | "
        f"Pula: {metadata['selected_total_rows']:,} "
        f"(train={split_sizes['train']:,}, val={split_sizes['val']:,}, test={split_sizes['test']:,}) | "
        f"seed={metadata['data_seed']} | dedup={metadata['deduplicate']}"
    )
    logger.log_info(
        f"[DATA] SHA256: combined={sha['combined']} | "
        f"train={sha['train'][:16]}... | val={sha['val'][:16]}... | test={sha['test'][:16]}..."
    )
    train_dist = metadata["class_distribution"]["train"]
    dist_parts = [f"{lbl}={info['count']}({info['percent']}%)" for lbl, info in train_dist.items()]
    logger.log_info("[DATA] Rozkład klas (train): " + ", ".join(dist_parts))


def main() -> None:
    args = parse_args()

    if args.mode == "prepare_data":
        splits = prepare_or_load_splits(
            dataset_size=args.dataset_size,
            data_seed=args.data_seed,
            force_rebuild=args.force_rebuild_data,
        )
        meta = splits.metadata
        print("=" * 72)
        print("DETERMINISTYCZNY ZBIÓR DANYCH GOTOWY")
        print("=" * 72)
        print(f"Katalog cache : {splits.split_dir}")
        print(f"Źródło        : {meta['source_dataset']}")
        print(f"Pula danych   : {meta['selected_total_rows']:,} (seed={meta['data_seed']}, dedup={meta['deduplicate']})")
        print(f"Podział       : {meta['split_sizes']}")
        print(f"SHA256        : {meta['sha256']['combined']}")
        for split_name in ("train", "val", "test"):
            dist = meta["class_distribution"][split_name]
            dist_str = ", ".join(f"{k}:{v['count']} ({v['percent']}%)" for k, v in dist.items())
            print(f"  {split_name:<5} -> {dist_str}")
        return

    if args.mode == "hparam_search":
        run_hparam_search(
            dataset_size=args.dataset_size,
            data_seed=args.data_seed,
            model_seed=args.model_seed,
            epochs=min(args.epochs, 4) if args.epochs == config.EPOCHS else args.epochs,
            early_stopping_patience=args.early_stopping_patience,
            max_vocab_size=args.max_vocab_size,
            min_freq=args.min_freq,
            max_seq_len=args.max_len,
            log_dir=args.log_dir,
            ckpt_dir=args.ckpt_dir / "hparam_search",
            prefer_cpu=args.cpu,
        )
        return

    device = get_device(prefer_cpu=args.cpu)
    set_seed(args.model_seed)

    splits = prepare_or_load_splits(
        dataset_size=args.dataset_size,
        data_seed=args.data_seed,
        force_rebuild=args.force_rebuild_data,
    )

    if args.mode == "eval":
        model, vocab, ckpt_info = load_checkpoint_for_inference(args.checkpoint, device=device)
        max_len = int(ckpt_info["max_seq_len"])
        _, _, test_loader = create_dataloaders(
            splits=splits,
            vocab=vocab,
            max_len=max_len,
            batch_size=args.batch_size or config.BATCH_SIZE,
            seed=args.model_seed,
        )
        use_weights = not args.no_class_weights
        class_weights = compute_class_weights(splits.train["label"], device=device) if use_weights else None
        criterion = nn.CrossEntropyLoss(weight=class_weights)

        res = evaluate_loader(model, test_loader, criterion, device)
        print("=" * 72)
        print(f"EWALUACJA CHECKPOINTU: {args.checkpoint}")
        print(f"Test samples : {res['num_samples']:,} (SHA256={splits.metadata['sha256']['test'][:16]}...)")
        print(f"Test Loss    : {res['loss']:.4f}")
        print(f"Macro F1     : {res['macro_f1']:.4f}")
        print(f"Weighted F1  : {res['weighted_f1']:.4f}")
        print(f"Accuracy     : {res['accuracy']:.4f}")
        print("Per-class F1 :", {k: round(v, 4) for k, v in res["per_class_f1"].items()})
        print("\nMacierz pomyłek (test):")
        print(format_confusion_matrix_text(res["confusion_matrix"]))
        print("=" * 72)
        return

    # Sanity check or full training
    bidirectional = not args.unidirectional
    use_class_weights = not args.no_class_weights

    if args.mode == "sanity":
        lr = args.lr if args.lr is not None else config.SANITY_LR
        batch_size = args.batch_size if args.batch_size is not None else config.SANITY_BATCH_SIZE
        run_name = args.run_name or ("sanity_bilstm" if bidirectional else "sanity_lstm")
        mirror_txt = args.log_dir / "sanity_check" / "sanity_check_latest.txt"
    else:
        lr = args.lr if args.lr is not None else config.LEARNING_RATE
        batch_size = args.batch_size if args.batch_size is not None else config.BATCH_SIZE
        run_name = args.run_name or ("base_bilstm" if bidirectional else "base_lstm")
        mirror_txt = None

    vocab = Vocabulary.build(
        splits.train["text"].tolist(),
        max_vocab_size=args.max_vocab_size,
        min_freq=args.min_freq,
    )

    train_loader, val_loader, test_loader = create_dataloaders(
        splits=splits,
        vocab=vocab,
        max_len=args.max_len,
        batch_size=batch_size,
        seed=args.model_seed,
    )

    model = EmotionRNNClassifier(
        vocab_size=len(vocab),
        num_classes=config.NUM_CLASSES,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        bidirectional=bidirectional,
        dropout=args.dropout,
    ).to(device)

    total_params, trainable_params = count_parameters(model)
    class_weights = compute_class_weights(splits.train["label"], device=device) if use_class_weights else None
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = build_optimizer(
        model=model,
        optimizer_name=args.optimizer,
        lr=lr,
        weight_decay=args.weight_decay,
    )

    hparams: dict[str, Any] = {
        "mode": args.mode,
        "arch": "bilstm" if bidirectional else "lstm",
        "optimizer": args.optimizer,
        "lr": lr,
        "weight_decay": args.weight_decay,
        "dropout": args.dropout,
        "embedding_dim": args.embedding_dim,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "bidirectional": bidirectional,
        "batch_size": batch_size,
        "epochs": args.epochs if args.mode == "train" else 1,
        "sanity_steps": args.sanity_steps if args.mode == "sanity" else 0,
        "max_len": args.max_len,
        "max_vocab_size": args.max_vocab_size,
        "min_freq": args.min_freq,
        "vocab_size": len(vocab),
        "use_class_weights": use_class_weights,
        "early_stopping_patience": args.early_stopping_patience,
        "dataset_size": splits.metadata["selected_total_rows"],
        "data_seed": args.data_seed,
        "model_seed": args.model_seed,
        "total_params": total_params,
        "device": str(device),
    }

    logger = ExperimentLogger(
        log_dir=args.log_dir,
        run_name=run_name,
        hparams=hparams,
        mirror_txt_path=mirror_txt,
    )

    try:
        _log_dataset_summary(logger, splits.metadata)
        logger.log_info(
            f"[MODEL] Arch={hparams['arch']} | vocab_size={len(vocab):,} | "
            f"emb={args.embedding_dim} | hidden={args.hidden_dim} | layers={args.num_layers} | "
            f"dropout={args.dropout} | params={total_params:,} (trainable={trainable_params:,}) | "
            f"device={device}"
        )
        if class_weights is not None:
            w_str = ", ".join(
                f"{config.EMOTION_LABELS[i]}={class_weights[i].item():.3f}"
                for i in range(config.NUM_CLASSES)
            )
            logger.log_info(f"[LOSS] Weighted Cross-Entropy weights: {w_str}")
        else:
            logger.log_info("[LOSS] Unweighted Cross-Entropy")

        if args.mode == "sanity":
            run_sanity_check(
                model=model,
                optimizer=optimizer,
                criterion=criterion,
                train_loader=train_loader,
                vocab=vocab,
                max_seq_len=args.max_len,
                device=device,
                logger=logger,
                hparams=hparams,
                dataset_metadata=splits.metadata,
                class_weights=class_weights,
                steps=args.sanity_steps,
                grad_clip_norm=args.grad_clip,
                ckpt_path=args.ckpt_dir / "sanity_model.pt",
                log_every=args.sanity_log_every,
            )
        else:
            run_training(
                model=model,
                optimizer=optimizer,
                criterion=criterion,
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                vocab=vocab,
                max_seq_len=args.max_len,
                device=device,
                logger=logger,
                hparams=hparams,
                dataset_metadata=splits.metadata,
                class_weights=class_weights,
                epochs=args.epochs,
                grad_clip_norm=args.grad_clip,
                early_stopping_patience=args.early_stopping_patience,
                best_ckpt_path=args.ckpt_dir / "best_model.pt",
                last_ckpt_path=args.ckpt_dir / "last_model.pt",
                resume_path=args.resume,
                log_interval=args.log_interval,
            )
    finally:
        logger.close()
        print(f"[LOG] Plain-text log: {logger.txt_path}")
        if mirror_txt is not None:
            print(f"[LOG] Sanity check copy: {mirror_txt}")
        print(f"[LOG] TensorBoard dir: {logger.tb_path}")


if __name__ == "__main__":
    main()
