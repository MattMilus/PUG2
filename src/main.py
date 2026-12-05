"""Główny skrypt treningowy i sanity check - Klasyfikacja emocji (Etap 2)."""

import argparse
from datetime import datetime
import json
import os
import random
import sys

# Pozwala uruchamiać zarówno `python src/main.py`, jak i `python -m src.main`
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import (
    BATCH_SIZE,
    CKPT_DIR,
    DATASET_SIZE,
    EMOTION_LABELS,
    EPOCHS,
    LOG_DIR,
    LR,
    MAX_LEN,
    MODEL_NAME,
    SANITY_STEPS,
    SEED,
)
from data import EmotionDataset, compute_class_weights, load_emotion_splits, make_collate_fn


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_logger(log_dir, run_name, hparams):
    os.makedirs(os.path.join(log_dir, "tb"), exist_ok=True)
    os.makedirs(os.path.join(log_dir, "txt"), exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    full_name = f"{stamp}_{run_name}"
    tb_path = os.path.join(log_dir, "tb", full_name)
    txt_path = os.path.join(log_dir, "txt", f"{full_name}.txt")

    writer = SummaryWriter(log_dir=tb_path)

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"RUN: {full_name}\n")
        f.write("HPARAMS: " + json.dumps(hparams, ensure_ascii=False) + "\n")
        f.write("-" * 70 + "\n")

    def log(step, metrics, split="train"):
        parts = [f"step={step}", f"split={split}"]
        for k, v in metrics.items():
            writer.add_scalar(f"{split}/{k}", v, step)
            parts.append(f"{k}={v:.6f}" if isinstance(v, float) else f"{k}={v}")
        line = " | ".join(parts)
        with open(txt_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        print(line)

    def log_text(msg):
        with open(txt_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")
        print(msg)

    def close(final_metrics=None):
        clean_hp = {
            k: (v if isinstance(v, (int, float, str, bool)) else str(v))
            for k, v in hparams.items()
        }
        hp_metrics = {f"hparam/{k}": float(v) for k, v in (final_metrics or {}).items()}
        writer.add_hparams(clean_hp, hp_metrics, run_name=".")
        writer.flush()
        writer.close()

    return log, log_text, close, txt_path, tb_path


def compute_metrics(y_true, y_pred):
    present = sorted(set(y_true) | set(y_pred))
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=present, average="weighted", zero_division=0)),
    }


def save_checkpoint(path, model, optimizer, epoch, step, best_metric, args):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "step": step,
            "best_macro_f1": best_metric,
            "model_name": args.model_name,
            "max_len": args.max_len,
            "label_names": EMOTION_LABELS,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        path,
    )


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    y_true, y_pred = [], []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            loss = criterion(logits, labels)

            total_loss += loss.item() * labels.size(0)
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(logits.argmax(dim=-1).cpu().tolist())

    metrics = compute_metrics(y_true, y_pred)
    metrics["loss"] = total_loss / max(len(y_true), 1)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(EMOTION_LABELS))))
    return metrics, cm


def run_sanity_check(model, optimizer, criterion, loader, device, log, log_text, ckpt_path, args):
    """Overfit na jednym batchu treningowym - sprawdzenie poprawności potoku uczenia."""
    model.train()
    batch = next(iter(loader))
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    labels = batch["labels"].to(device)

    log_text(f"Sanity check: overfit na 1 batchu ({labels.size(0)} próbek, {args.sanity_steps} kroków)")

    last_metrics = {}
    for step in range(1, args.sanity_steps + 1):
        optimizer.zero_grad()
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        preds = logits.argmax(dim=-1).detach().cpu().tolist()
        targets = labels.detach().cpu().tolist()
        m = compute_metrics(targets, preds)
        m["loss"] = float(loss.item())
        last_metrics = m

        if step == 1 or step % 5 == 0 or step == args.sanity_steps:
            log(step, m, split="sanity_batch")

    save_checkpoint(ckpt_path, model, optimizer, 1, args.sanity_steps, last_metrics["macro_f1"], args)
    log_text(f"Zapisano checkpoint sanity check: {ckpt_path}")
    return last_metrics


def run_train(model, optimizer, criterion, train_loader, val_loader, test_loader, device, log, log_text, args):
    best_macro_f1 = -1.0
    start_epoch = 1
    global_step = 0

    best_ckpt = os.path.join(args.ckpt_dir, "best_model.pt")
    last_ckpt = os.path.join(args.ckpt_dir, "last_model.pt")

    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt.get("epoch", 0) + 1
        global_step = ckpt.get("step", 0)
        best_macro_f1 = ckpt.get("best_macro_f1", -1.0)
        log_text(f"Wznowiono trening z {args.resume} (start_epoch={start_epoch})")

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        for batch in train_loader:
            global_step += 1
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            if global_step % 50 == 0:
                log(global_step, {"epoch": epoch, "loss": float(loss.item())}, split="train")

        val_metrics, _ = evaluate(model, val_loader, criterion, device)
        val_metrics["epoch"] = epoch
        log(global_step, val_metrics, split="val")

        if val_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1"]
            save_checkpoint(best_ckpt, model, optimizer, epoch, global_step, best_macro_f1, args)
            log_text(f"Zapisano najlepszy model: {best_ckpt} (val_macro_f1={best_macro_f1:.4f})")

        save_checkpoint(last_ckpt, model, optimizer, epoch, global_step, best_macro_f1, args)

    # Ewaluacja na wyizolowanym zbiorze testowym dla najlepszego checkpointu
    best_state = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(best_state["model_state_dict"])
    test_metrics, cm = evaluate(model, test_loader, criterion, device)
    log(global_step, test_metrics, split="test")
    log_text("Macierz pomyłek (test):\n" + str(cm))
    return {"best_val_macro_f1": best_macro_f1, "test_macro_f1": test_metrics["macro_f1"], "test_acc": test_metrics["acc"]}


def parse_args():
    parser = argparse.ArgumentParser(description="Klasyfikacja emocji w tekście - Etap 2")
    parser.add_argument("--mode", choices=["sanity", "train", "eval"], default="sanity")
    parser.add_argument("--dataset-size", type=int, default=DATASET_SIZE, help="Rozmiar próbki danych (domyślnie z config.py)")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--max-len", type=int, default=MAX_LEN)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--sanity-steps", type=int, default=SANITY_STEPS)
    parser.add_argument("--log-dir", default=LOG_DIR)
    parser.add_argument("--ckpt-dir", default=CKPT_DIR)
    parser.add_argument("--checkpoint", default=os.path.join(CKPT_DIR, "best_model.pt"))
    parser.add_argument("--resume", default=None)
    parser.add_argument("--run-name", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_df, val_df, test_df = load_emotion_splits(dataset_size=args.dataset_size, seed=args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    collate_fn = make_collate_fn(tokenizer, args.max_len)

    gen = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(EmotionDataset(train_df), batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, generator=gen)
    val_loader = DataLoader(EmotionDataset(val_df), batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(EmotionDataset(test_df), batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    # Ważona funkcja Cross-Entropy (zgodnie z prezentacją)
    class_weights = compute_class_weights(train_df["label"], len(EMOTION_LABELS), device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    if args.mode == "eval":
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model = AutoModelForSequenceClassification.from_pretrained(
            ckpt["model_name"], num_labels=len(EMOTION_LABELS)
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        metrics, cm = evaluate(model, test_loader, criterion, device)
        print("Wyniki na zbiorze testowym:", metrics)
        print("Macierz pomyłek:\n", cm)
        return

    run_name = args.run_name or f"{args.mode}_distilbert"
    hparams = vars(args) | {
        "device": str(device),
        "train_size": len(train_df),
        "val_size": len(val_df),
        "test_size": len(test_df),
    }
    log, log_text, close, txt_path, tb_path = get_logger(args.log_dir, run_name, hparams)
    final_metrics = {}

    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_name, num_labels=len(EMOTION_LABELS)
        ).to(device)

        # Model bazowy Etapu 2: bez dodatkowej regularyzacji (weight_decay=0), Adam lub SGD
        if args.optimizer == "adam":
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        else:
            optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)

        log_text(f"Device: {device} | Model: {args.model_name} | Split: {len(train_df)}/{len(val_df)}/{len(test_df)}")
        log_text("Wagi klas: " + ", ".join(f"{l}={w:.3f}" for l, w in zip(EMOTION_LABELS, class_weights.tolist())))

        if args.mode == "sanity":
            sanity_ckpt = os.path.join(args.ckpt_dir, "sanity_model.pt")
            final_metrics = run_sanity_check(
                model, optimizer, criterion, train_loader, device, log, log_text, sanity_ckpt, args
            )
        else:
            final_metrics = run_train(
                model, optimizer, criterion, train_loader, val_loader, test_loader, device, log, log_text, args
            )
    finally:
        close(final_metrics)
        print("Log tekstowy:", txt_path)
        print("TensorBoard :", tb_path)


if __name__ == "__main__":
    main()
