"""Wczytywanie i deterministyczny podział zbioru dair-ai/emotion (80/10/10)."""

import os
from datasets import load_dataset
import pandas as pd
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset

from config import DATA_DIR, DATASET_SIZE, SEED, TEST_RATIO, TRAIN_RATIO, VAL_RATIO


def load_emotion_splits(dataset_size=DATASET_SIZE, seed=SEED):
    """Zwraca (train_df, val_df, test_df) dla ustalonej, powtarzalnej próbki danych."""
    size_tag = "all" if dataset_size is None else str(dataset_size)
    split_dir = os.path.join(DATA_DIR, f"emotion_{size_tag}_seed{seed}")
    train_path = os.path.join(split_dir, "train.parquet")
    val_path = os.path.join(split_dir, "val.parquet")
    test_path = os.path.join(split_dir, "test.parquet")

    # Jeśli próbka była już wygenerowana, wczytujemy ją z dysku (zawsze identyczne dane)
    if os.path.exists(train_path) and os.path.exists(val_path) and os.path.exists(test_path):
        return pd.read_parquet(train_path), pd.read_parquet(val_path), pd.read_parquet(test_path)

    # Surowy zbiór unsplit zapisujemy lokalnie raz, żeby zmiana DATASET_SIZE była błyskawiczna
    raw_path = os.path.join(DATA_DIR, "raw", "dair_ai_emotion_unsplit.parquet")
    if os.path.exists(raw_path):
        df = pd.read_parquet(raw_path)
    else:
        os.makedirs(os.path.dirname(raw_path), exist_ok=True)
        ds = load_dataset("dair-ai/emotion", "unsplit")["train"]
        df = pd.DataFrame({"text": ds["text"], "label": ds["label"]})
        df.to_parquet(raw_path, index=False)

    # Usuwamy duplikaty tekstów, żeby ten sam wpis nie trafił naraz do train i val/test
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(int)
    df = df[df["text"].str.len() > 0].drop_duplicates(subset=["text"]).reset_index(drop=True)

    # Stratyfikowana selekcja reprezentatywnej puli o rozmiarze dataset_size
    if dataset_size is not None and dataset_size < len(df):
        df, _ = train_test_split(
            df,
            train_size=dataset_size,
            stratify=df["label"],
            random_state=seed,
        )

    # Podział stratyfikowany 80% train / 10% val / 10% test
    train_df, temp_df = train_test_split(
        df,
        train_size=TRAIN_RATIO,
        stratify=df["label"],
        random_state=seed,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO),
        stratify=temp_df["label"],
        random_state=seed,
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    os.makedirs(split_dir, exist_ok=True)
    train_df.to_parquet(train_path, index=False)
    val_df.to_parquet(val_path, index=False)
    test_df.to_parquet(test_path, index=False)

    print(
        f"Zapisano deterministyczny podział w {split_dir} "
        f"(train={len(train_df)}, val={len(val_df)}, test={len(test_df)})"
    )
    return train_df, val_df, test_df


class EmotionDataset(Dataset):
    def __init__(self, df):
        self.texts = df["text"].tolist()
        self.labels = df["label"].tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {"text": self.texts[idx], "label": int(self.labels[idx])}


def make_collate_fn(tokenizer, max_len):
    def collate(batch):
        texts = [item["text"] for item in batch]
        labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        enc["labels"] = labels
        return enc

    return collate


def compute_class_weights(labels, num_classes, device):
    """Wagi odwrotnie proporcjonalne do liczności klas (Weighted Cross-Entropy Loss)."""
    counts = torch.bincount(torch.tensor(list(labels), dtype=torch.long), minlength=num_classes).float()
    weights = counts.sum() / (num_classes * counts.clamp(min=1.0))
    return weights.to(device)
