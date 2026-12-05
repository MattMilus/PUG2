"""Automated verification suite for Phase 2 Emotion Classification project.

Tests cover:
  1. Deterministic stratified sampling & SHA-256 identicality across rebuilds (Condition #2)
  2. Easy dataset size switching (Condition #3) & zero train/val/test leakage
  3. 100% offline local tokenizer & vocabulary serialization (Condition #1)
  4. BiLSTM & LSTM forward/backward pass, Weighted Cross-Entropy Loss
  5. Single-batch sanity check overfitting verification (loss -> ~0, acc -> 1.0)
  6. Checkpoint save / resume / standalone inference roundtrip
  7. Offline Demo backend live prediction & isolated test-set explorer + HTTP API
"""

from __future__ import annotations

import json
from pathlib import Path
import threading
from urllib.request import Request, urlopen

import pandas as pd
import pytest
import torch
import torch.nn as nn

from src import config
from src.checkpointing import (
    load_checkpoint_for_inference,
    load_checkpoint_for_resume,
    save_checkpoint,
)
from src.data import compute_class_weights, create_dataloaders, prepare_or_load_splits
from src.demo_app import DemoBackend, create_http_server
from src.logging_utils import ExperimentLogger
from src.model import EmotionRNNClassifier
from src.tokenizer import PAD_IDX, UNK_IDX, Vocabulary, tokenize_text
from src.trainer import build_optimizer, predict_text, run_sanity_check
from src.utils import set_seed


def _make_synthetic_raw_parquet(raw_dir: Path, n_rows: int = 600) -> Path:
    """Create a realistic 6-class imbalanced local parquet to test pipeline 100% offline."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / "dair_ai_emotion_unsplit.parquet"

    class_templates = {
        0: "i feel deeply sad lonely heartbroken gloomy number",
        1: "i feel happy joyful thrilled excited wonderful number",
        2: "i feel tender loving romantic affectionate cherished number",
        3: "i feel furious angry annoyed frustrated outraged number",
        4: "i feel scared anxious terrified nervous worried number",
        5: "i feel shocked stunned amazed surprised astonished number",
    }
    # Imbalanced proportions mirroring dair-ai/emotion
    counts = [174, 204, 48, 84, 66, 24]
    assert sum(counts) == n_rows

    rows: list[dict[str, object]] = []
    idx = 0
    for label, count in enumerate(counts):
        for k in range(count):
            rows.append({"text": f"{class_templates[label]} {idx} sample{k}", "label": label})
            idx += 1

    # Add intentional duplicates to verify deduplication prevents leakage
    rows.append(dict(rows[0]))
    rows.append(dict(rows[1]))

    pd.DataFrame(rows).to_parquet(raw_path, index=False)
    return raw_path


def test_deterministic_split_and_easy_size_change(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    _make_synthetic_raw_parquet(raw_dir, n_rows=600)

    # First build at size=300
    s1 = prepare_or_load_splits(
        dataset_size=300,
        data_seed=42,
        raw_dir=raw_dir,
        processed_dir=proc_dir,
    )
    assert len(s1.train) == 240
    assert len(s1.val) == 30
    assert len(s1.test) == 30

    # Zero leakage between splits
    assert set(s1.train["text"]).isdisjoint(set(s1.val["text"]))
    assert set(s1.train["text"]).isdisjoint(set(s1.test["text"]))
    assert set(s1.val["text"]).isdisjoint(set(s1.test["text"]))

    # Force rebuild from scratch with same seed -> MUST produce identical SHA-256!
    s2 = prepare_or_load_splits(
        dataset_size=300,
        data_seed=42,
        raw_dir=raw_dir,
        processed_dir=proc_dir,
        force_rebuild=True,
    )
    assert s1.metadata["sha256"] == s2.metadata["sha256"]
    assert s1.train["text"].tolist() == s2.train["text"].tolist()
    assert s1.val["text"].tolist() == s2.val["text"].tolist()
    assert s1.test["text"].tolist() == s2.test["text"].tolist()

    # Changing dataset_size easily creates a distinct 80/10/10 split
    s_larger = prepare_or_load_splits(
        dataset_size=450,
        data_seed=42,
        raw_dir=raw_dir,
        processed_dir=proc_dir,
    )
    assert len(s_larger.train) == 360
    assert len(s_larger.val) == 45
    assert len(s_larger.test) == 45
    assert s_larger.split_dir != s1.split_dir

    # Too-small dataset_size for imbalanced 6-class stratification raises clear ValueError
    with pytest.raises(ValueError, match="zbyt mały"):
        prepare_or_load_splits(
            dataset_size=150,
            data_seed=42,
            raw_dir=raw_dir,
            processed_dir=proc_dir,
        )


def test_local_tokenizer_and_vocab_roundtrip() -> None:
    texts = ["I'm SO happy today!!", "I feel sad and tired", "Happy happy joy!"]
    vocab = Vocabulary.build(texts, max_vocab_size=100, min_freq=1)
    assert vocab.token_to_idx["<PAD>"] == PAD_IDX
    assert vocab.token_to_idx["<UNK>"] == UNK_IDX
    assert tokenize_text("I'm happy!!") == ["i'm", "happy", "!!"]

    # Empty string safely encodes to [UNK_IDX]
    assert vocab.encode("") == [UNK_IDX]

    # Roundtrip serialization
    restored = Vocabulary.from_dict(vocab.to_dict())
    assert restored.token_to_idx == vocab.token_to_idx
    assert restored.encode("I'm happy unseenword") == vocab.encode("I'm happy unseenword")


def test_sanity_overfit_checkpoint_and_demo_http(tmp_path: Path) -> None:
    set_seed(42)
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    log_dir = tmp_path / "logs"
    ckpt_dir = tmp_path / "checkpoints"
    _make_synthetic_raw_parquet(raw_dir, n_rows=600)

    splits = prepare_or_load_splits(
        dataset_size=300,
        data_seed=42,
        raw_dir=raw_dir,
        processed_dir=proc_dir,
    )
    vocab = Vocabulary.build(splits.train["text"].tolist(), max_vocab_size=5000, min_freq=1)
    train_loader, _, _ = create_dataloaders(splits, vocab, max_len=32, batch_size=32, seed=42)

    device = torch.device("cpu")
    model = EmotionRNNClassifier(
        vocab_size=len(vocab),
        num_classes=config.NUM_CLASSES,
        embedding_dim=32,
        hidden_dim=32,
        num_layers=1,
        bidirectional=True,
        dropout=0.0,
    ).to(device)

    class_weights = compute_class_weights(splits.train["label"], device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = build_optimizer(model, optimizer_name="adam", lr=1e-2)

    hparams = {"mode": "sanity", "lr": 1e-2, "hidden_dim": 32, "optimizer": "adam"}
    logger = ExperimentLogger(log_dir=log_dir, run_name="test_sanity", hparams=hparams)
    ckpt_path = ckpt_dir / "sanity_test.pt"

    try:
        summary = run_sanity_check(
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            train_loader=train_loader,
            vocab=vocab,
            max_seq_len=32,
            device=device,
            logger=logger,
            hparams=hparams,
            dataset_metadata=splits.metadata,
            class_weights=class_weights,
            steps=60,
            ckpt_path=ckpt_path,
            log_every=15,
        )
    finally:
        logger.close()

    # Sanity check must overfit single batch
    assert summary["passed"] is True
    assert summary["sanity_final_acc"] >= 0.98
    assert summary["sanity_final_loss"] < 0.05
    assert logger.txt_path.exists()
    assert (log_dir / "hparams_history.csv").exists()
    assert ckpt_path.exists()

    # Verify checkpoint resume roundtrip
    model2 = EmotionRNNClassifier.from_config(model.get_config()).to(device)
    opt2 = build_optimizer(model2, optimizer_name="adam", lr=1e-2)
    resume_state = load_checkpoint_for_resume(ckpt_path, model2, opt2, device)
    assert resume_state["global_step"] == 60
    assert resume_state["start_epoch"] == 2

    # Verify standalone inference loading
    inf_model, inf_vocab, info = load_checkpoint_for_inference(ckpt_path, device)
    pred = predict_text(inf_model, inf_vocab, "i feel happy joyful thrilled", device, max_seq_len=32)
    assert pred["predicted_label"] in config.EMOTION_LABELS
    assert abs(sum(pred["probabilities"].values()) - 1.0) < 1e-4

    # Verify DemoBackend + local HTTP server endpoints
    # Point prepare_or_load_splits to our synthetic test split via monkeypatch-free direct construction
    backend = DemoBackend.__new__(DemoBackend)
    backend.device = device
    backend.model = inf_model
    backend.vocab = inf_vocab
    backend.ckpt_info = info
    backend.max_seq_len = 32
    backend.label_names = list(config.EMOTION_LABELS)
    backend.test_df = splits.test.reset_index(drop=True)
    backend.dataset_metadata = splits.metadata

    server = create_http_server(backend, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(f"http://127.0.0.1:{port}/api/info") as resp:
            api_info = json.loads(resp.read().decode("utf-8"))
            assert api_info["test_set_size"] == 30

        req = Request(
            f"http://127.0.0.1:{port}/api/predict",
            data=json.dumps({"text": "i feel furious angry outraged"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req) as resp:
            api_pred = json.loads(resp.read().decode("utf-8"))
            assert api_pred["predicted_label"] in config.EMOTION_LABELS

        with urlopen(f"http://127.0.0.1:{port}/api/predict_test?index=0") as resp:
            api_test = json.loads(resp.read().decode("utf-8"))
            assert api_test["test_index"] == 0
            assert api_test["true_label"] in config.EMOTION_LABELS
    finally:
        server.shutdown()
        server.server_close()
