"""Deterministic, offline-first dataset pipeline for dair-ai/emotion.

Compliance with project constraints:
1. Only `dair-ai/emotion` is ever downloaded from the internet (and cached locally
   in `data/raw/` on first run so all subsequent runs require zero internet access).
2. Deterministic stratified sampling + 80/10/10 stratified split with fixed
   DATA_SEED=42, verified via SHA-256 fingerprints and cached in `data/processed/`.
   Every run with the same DATASET_SIZE and DATA_SEED receives the exact same samples.
3. Easy dataset size configuration via `src/config.py::DATASET_SIZE` or CLI flag
   `--dataset-size` (each size gets its own isolated cache directory).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader, Dataset

from src import config
from src.tokenizer import PAD_IDX, Vocabulary


@dataclass(frozen=True)
class DatasetSplits:
    """Container holding deterministic train/val/test DataFrames and metadata."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    metadata: dict[str, object]
    split_dir: Path


def _compute_df_sha256(df: pd.DataFrame) -> str:
    """Compute a deterministic SHA-256 hash over ordered (text, label) pairs."""
    hasher = hashlib.sha256()
    for text, label in zip(df["text"].tolist(), df["label"].tolist()):
        hasher.update(f"{int(label)}\t{text}\n".encode("utf-8"))
    return hasher.hexdigest()


def _class_distribution(labels: pd.Series) -> dict[str, dict[str, float | int]]:
    """Compute exact per-class counts and percentages."""
    total = max(len(labels), 1)
    counts = labels.value_counts().to_dict()
    dist: dict[str, dict[str, float | int]] = {}
    for idx, name in enumerate(config.EMOTION_LABELS):
        c = int(counts.get(idx, 0))
        dist[name] = {
            "id": idx,
            "count": c,
            "percent": round(100.0 * c / total, 2),
        }
    return dist


def _ensure_raw_dataset(raw_dir: Path = config.RAW_DATA_DIR) -> Path:
    """Ensure the raw `dair-ai/emotion` (unsplit) parquet exists locally.

    This is the ONLY place in the entire codebase that downloads anything from
    the internet (the dair-ai/emotion dataset itself). Once cached locally,
    no network calls are made ever again.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / "dair_ai_emotion_unsplit.parquet"
    if raw_path.exists():
        return raw_path

    # Disable symlink warning on Windows while fetching the dataset once
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from datasets import load_dataset

    print(
        f"[DATA] Pobieranie zbioru '{config.HF_DATASET_NAME}' "
        f"(konfiguracja '{config.HF_DATASET_CONFIG}') do lokalnego cache..."
    )
    ds = load_dataset(config.HF_DATASET_NAME, config.HF_DATASET_CONFIG)["train"]
    df = pd.DataFrame({"text": ds["text"], "label": ds["label"]})
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(int)
    df.to_parquet(raw_path, index=False)
    print(f"[DATA] Zapisano surowy zbiór lokalnie ({len(df):,} wpisów): {raw_path}")
    return raw_path


def _build_split_dir(
    processed_dir: Path,
    dataset_size: Optional[int],
    data_seed: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    deduplicate: bool,
) -> Path:
    size_tag = "all" if dataset_size is None else str(dataset_size)
    ratio_tag = f"{int(round(train_ratio * 100))}_{int(round(val_ratio * 100))}_{int(round(test_ratio * 100))}"
    dedup_tag = "dedup1" if deduplicate else "dedup0"
    return processed_dir / f"emotion_n{size_tag}_seed{data_seed}_r{ratio_tag}_{dedup_tag}"


def prepare_or_load_splits(
    dataset_size: Optional[int] = config.DATASET_SIZE,
    train_ratio: float = config.TRAIN_RATIO,
    val_ratio: float = config.VAL_RATIO,
    test_ratio: float = config.TEST_RATIO,
    data_seed: int = config.DATA_SEED,
    deduplicate: bool = config.DEDUPLICATE_TEXTS,
    raw_dir: Path = config.RAW_DATA_DIR,
    processed_dir: Path = config.PROCESSED_DATA_DIR,
    force_rebuild: bool = False,
) -> DatasetSplits:
    """Load or deterministically create stratified train/val/test splits.

    - Uses fixed `data_seed` so selected samples are bit-for-bit identical across runs.
    - Deduplicates texts before splitting (when `deduplicate=True`) to eliminate
      data leakage between train, validation, and test sets.
    - Caches splits on disk and verifies SHA-256 checksums on every load.
    """
    ratio_sum = train_ratio + val_ratio + test_ratio
    if not math.isclose(ratio_sum, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(
            f"Split ratios must sum to 1.0, got {train_ratio}+{val_ratio}+{test_ratio}={ratio_sum}"
        )

    split_dir = _build_split_dir(
        processed_dir=processed_dir,
        dataset_size=dataset_size,
        data_seed=data_seed,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        deduplicate=deduplicate,
    )
    train_path = split_dir / "train.parquet"
    val_path = split_dir / "val.parquet"
    test_path = split_dir / "test.parquet"
    meta_path = split_dir / "metadata.json"

    if (
        not force_rebuild
        and train_path.exists()
        and val_path.exists()
        and test_path.exists()
        and meta_path.exists()
    ):
        train_df = pd.read_parquet(train_path)
        val_df = pd.read_parquet(val_path)
        test_df = pd.read_parquet(test_path)
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        # Verify integrity against saved SHA-256 fingerprints
        actual_hashes = {
            "train": _compute_df_sha256(train_df),
            "val": _compute_df_sha256(val_df),
            "test": _compute_df_sha256(test_df),
        }
        expected_hashes = metadata.get("sha256", {})
        if (
            actual_hashes["train"] == expected_hashes.get("train")
            and actual_hashes["val"] == expected_hashes.get("val")
            and actual_hashes["test"] == expected_hashes.get("test")
        ):
            return DatasetSplits(
                train=train_df,
                val=val_df,
                test=test_df,
                metadata=metadata,
                split_dir=split_dir,
            )
        print("[DATA] Uwaga: niezgodność sumy kontrolnej cache — odbudowuję deterministyczny podział...")

    raw_path = _ensure_raw_dataset(raw_dir=raw_dir)
    df = pd.read_parquet(raw_path)
    raw_count = len(df)

    # Clean whitespace and remove any empty entries deterministically
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(int)
    df = df[df["text"].str.len() > 0].reset_index(drop=True)

    if deduplicate:
        df = df.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)

    available_count = len(df)

    if dataset_size is not None:
        if dataset_size < config.NUM_CLASSES * 10:
            raise ValueError(
                f"dataset_size={dataset_size} jest zbyt mały dla stratyfikowanego podziału 6 klas."
            )
        if dataset_size > available_count:
            raise ValueError(
                f"Żądany dataset_size={dataset_size:,} przekracza liczbę dostępnych "
                f"próbek ({available_count:,})."
            )
        if dataset_size < available_count:
            df, _ = train_test_split(
                df,
                train_size=dataset_size,
                stratify=df["label"],
                random_state=data_seed,
                shuffle=True,
            )
            df = df.reset_index(drop=True)

    # Deterministic stratified split: 80% train / 10% val / 10% test
    train_df, temp_df = train_test_split(
        df,
        train_size=train_ratio,
        stratify=df["label"],
        random_state=data_seed,
        shuffle=True,
    )
    relative_test_ratio = test_ratio / (val_ratio + test_ratio)
    temp_class_counts = temp_df["label"].value_counts()
    if len(temp_class_counts) < config.NUM_CLASSES or int(temp_class_counts.min()) < 2:
        raise ValueError(
            f"dataset_size={len(df)} jest zbyt mały dla stratyfikowanego podziału "
            f"({train_ratio:.0%}/{val_ratio:.0%}/{test_ratio:.0%}) przy niezbalansowanych klasach "
            f"(najrzadsza klasa w części val+test ma < 2 próbki). Użyj co najmniej ~400 próbek."
        )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_ratio,
        stratify=temp_df["label"],
        random_state=data_seed,
        shuffle=True,
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # Verify zero text leakage across splits when deduplication is enabled
    if deduplicate:
        train_texts = set(train_df["text"])
        val_texts = set(val_df["text"])
        test_texts = set(test_df["text"])
        assert not (train_texts & val_texts), "Data leakage detected between train and val!"
        assert not (train_texts & test_texts), "Data leakage detected between train and test!"
        assert not (val_texts & test_texts), "Data leakage detected between val and test!"

    train_sha = _compute_df_sha256(train_df)
    val_sha = _compute_df_sha256(val_df)
    test_sha = _compute_df_sha256(test_df)
    combined_sha = hashlib.sha256(f"{train_sha}:{val_sha}:{test_sha}".encode("utf-8")).hexdigest()

    metadata: dict[str, object] = {
        "source_dataset": f"{config.HF_DATASET_NAME} ({config.HF_DATASET_CONFIG})",
        "raw_total_rows": raw_count,
        "available_rows_after_cleaning": available_count,
        "deduplicate": deduplicate,
        "requested_dataset_size": dataset_size,
        "selected_total_rows": len(train_df) + len(val_df) + len(test_df),
        "data_seed": data_seed,
        "ratios": {
            "train": train_ratio,
            "val": val_ratio,
            "test": test_ratio,
        },
        "split_sizes": {
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df),
        },
        "class_distribution": {
            "train": _class_distribution(train_df["label"]),
            "val": _class_distribution(val_df["label"]),
            "test": _class_distribution(test_df["label"]),
        },
        "sha256": {
            "train": train_sha,
            "val": val_sha,
            "test": test_sha,
            "combined": combined_sha,
        },
    }

    split_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_parquet(train_path, index=False)
    val_df.to_parquet(val_path, index=False)
    test_df.to_parquet(test_path, index=False)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    return DatasetSplits(
        train=train_df,
        val=val_df,
        test=test_df,
        metadata=metadata,
        split_dir=split_dir,
    )


def compute_class_weights(
    labels: pd.Series | np.ndarray | list[int],
    num_classes: int = config.NUM_CLASSES,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Compute balanced inverse-frequency class weights strictly on training labels.

    Formula: w_c = N / (C * N_c)
    Matches Weighted Cross-Entropy Loss from Slide 3 of the presentation.
    """
    label_tensor = torch.as_tensor(list(labels), dtype=torch.long)
    counts = torch.bincount(label_tensor, minlength=num_classes).float()
    weights = counts.sum() / (num_classes * counts.clamp(min=1.0))
    if device is not None:
        weights = weights.to(device)
    return weights


class EmotionDataset(Dataset):
    """PyTorch Dataset holding pre-encoded token IDs and emotion labels."""

    def __init__(self, df: pd.DataFrame, vocab: Vocabulary, max_len: int) -> None:
        self.texts: list[str] = df["text"].tolist()
        self.labels: list[int] = [int(y) for y in df["label"].tolist()]
        self.encoded: list[list[int]] = [vocab.encode(t, max_len=max_len) for t in self.texts]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, object]:
        return {
            "input_ids": self.encoded[idx],
            "label": self.labels[idx],
            "text": self.texts[idx],
        }


def collate_emotion_batch(batch: list[dict[str, object]]) -> dict[str, object]:
    """Dynamically pad token ID sequences in a batch to the longest sample."""
    sequences: list[list[int]] = [item["input_ids"] for item in batch]  # type: ignore[misc]
    lengths = torch.tensor([len(seq) for seq in sequences], dtype=torch.long)
    max_batch_len = int(lengths.max().item())

    input_ids = torch.full((len(batch), max_batch_len), PAD_IDX, dtype=torch.long)
    for row_idx, seq in enumerate(sequences):
        input_ids[row_idx, : len(seq)] = torch.tensor(seq, dtype=torch.long)

    labels = torch.tensor([int(item["label"]) for item in batch], dtype=torch.long)  # type: ignore[arg-type]
    texts = [str(item["text"]) for item in batch]

    return {
        "input_ids": input_ids,
        "lengths": lengths,
        "labels": labels,
        "texts": texts,
    }


def create_dataloaders(
    splits: DatasetSplits,
    vocab: Vocabulary,
    max_len: int = config.MAX_SEQ_LEN,
    batch_size: int = config.BATCH_SIZE,
    seed: int = config.MODEL_SEED,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create deterministic train, validation, and test PyTorch DataLoaders."""
    train_ds = EmotionDataset(splits.train, vocab=vocab, max_len=max_len)
    val_ds = EmotionDataset(splits.val, vocab=vocab, max_len=max_len)
    test_ds = EmotionDataset(splits.test, vocab=vocab, max_len=max_len)

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_emotion_batch,
        generator=generator,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_emotion_batch,
        num_workers=0,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_emotion_batch,
        num_workers=0,
    )
    return train_loader, val_loader, test_loader
