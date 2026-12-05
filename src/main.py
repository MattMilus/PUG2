"""Główny skrypt treningowy i sanity check - Klasyfikacja emocji (Etap 2)."""

import argparse
from datetime import datetime
import json
import os
import random
import re
import sys
import time

# Pozwala uruchamiać zarówno `python src/main.py`, jak i `python -m src.main`
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import config
from data import EmotionDataset, compute_class_weights, load_emotion_splits, make_collate_fn


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def model_slug(model_name):
    short = model_name.split("/")[-1]
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", short)


def format_confusion_matrix(cm, labels):
    col_width = max(max(len(lbl) for lbl in labels), len(str(int(cm.max()))) if cm.size else 1, 5) + 2
    row_width = max(max(len(lbl) for lbl in labels), len("true\\pred")) + 2
    header = f"{'true\\pred':<{row_width}}" + "".join(f"{lbl:>{col_width}}" for lbl in labels)
    sep = "-" * len(header)
    rows = [header, sep]
    for lbl, row in zip(labels, cm):
        rows.append(f"{lbl:<{row_width}}" + "".join(f"{int(val):>{col_width}}" for val in row))
    return "\n".join(rows)


def get_logger(log_dir, mode, run_name, hparams):
    tb_mode_dir = os.path.join(log_dir, "tb", mode)
    txt_dir = os.path.join(log_dir, "txt")
    os.makedirs(tb_mode_dir, exist_ok=True)
    os.makedirs(txt_dir, exist_ok=True)

    now = datetime.now()
    stamp = now.strftime("%Y%m%d_%H%M%S")
    full_name = f"{stamp}_{run_name}"
    tb_path = os.path.join(tb_mode_dir, full_name)
    txt_path = os.path.join(txt_dir, f"{full_name}.txt")
    start_time = time.perf_counter()

    writer = SummaryWriter(log_dir=tb_path)

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"RUN: {full_name}\n")
        f.write(f"STARTED_AT: {now.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("HPARAMS: " + json.dumps(hparams, ensure_ascii=False) + "\n")
        f.write("-" * 70 + "\n")

    def log(step, metrics, split="train", epoch=None):
        ts = datetime.now().strftime("%H:%M:%S")
        elapsed = time.perf_counter() - start_time
        parts = [f"time={ts}", f"elapsed={elapsed:.2f}s", f"step={step}"]
        if epoch is not None:
            parts.append(f"epoch={epoch}")
        parts.append(f"split={split}")
        for k, v in metrics.items():
            writer.add_scalar(f"{split}/{k}", v, step)
            parts.append(f"{k}={v:.6f}" if isinstance(v, float) else f"{k}={v}")
        line = " | ".join(parts)
        with open(txt_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        print(line)

    def log_text(msg, tb_tag=None, step=0, tb_msg=None):
        ts = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        with open(txt_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        if tb_tag is not None:
            writer.add_text(tb_tag, tb_msg if tb_msg is not None else msg, step)
        print(line)

    def close(final_metrics=None, final_step=0, succeeded=False):
        elapsed = time.perf_counter() - start_time
        if succeeded and final_metrics:
            summary_line = "FINAL_METRICS: " + json.dumps(
                {k: round(float(v), 6) for k, v in final_metrics.items()}, ensure_ascii=False
            )
            duration_line = f"Czas trwania: {elapsed:.2f}s"
            with open(txt_path, "a", encoding="utf-8") as f:
                f.write(summary_line + "\n")
                f.write(duration_line + "\n")
            print(summary_line)
            print(duration_line)

            clean_hp = {
                k: (v if isinstance(v, (int, float, str, bool)) else str(v))
                for k, v in hparams.items()
            }
            hp_metrics = {f"hparam/{k}": float(v) for k, v in final_metrics.items()}
            writer.add_hparams(clean_hp, hp_metrics, run_name=".", global_step=final_step)
        else:
            abort_line = f"Przerwano uruchomienie po {elapsed:.2f}s (bez zapisu HParams)."
            with open(txt_path, "a", encoding="utf-8") as f:
                f.write(abort_line + "\n")
            print(abort_line)
        writer.flush()
        writer.close()

    return log, log_text, close, full_name, txt_path, tb_path


def compute_metrics(y_true, y_pred):
    present = sorted(set(y_true) | set(y_pred))
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=present, average="weighted", zero_division=0)),
    }


def save_checkpoint(path, model, optimizer, epoch, step, best_macro_f1, mode):
    ckpt_dir = os.path.dirname(path)
    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)
    torch.save(
        {
            "mode": mode,
            "epoch": epoch,
            "step": step,
            "best_macro_f1": best_macro_f1,
            "model_name": config.MODEL_NAME,
            "max_len": config.MAX_LEN,
            "label_names": config.EMOTION_LABELS,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        path,
    )


def evaluate(model, loader, criterion, device, num_classes=None):
    model.eval()
    total_loss = 0.0
    total_weight = 0.0
    y_true, y_pred = [], []
    class_weights = getattr(criterion, "weight", None)
    n_classes = num_classes if num_classes is not None else len(config.EMOTION_LABELS)

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            loss = criterion(logits, labels)

            if class_weights is not None:
                batch_weight = float(class_weights[labels].sum().item())
            else:
                batch_weight = float(labels.size(0))

            total_loss += float(loss.item()) * batch_weight
            total_weight += batch_weight
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(logits.argmax(dim=-1).cpu().tolist())

    metrics = compute_metrics(y_true, y_pred)
    metrics["loss"] = total_loss / max(total_weight, 1e-12)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    return metrics, cm


def run_sanity_check(model, optimizer, criterion, loader, device, log, log_text, ckpt_path):
    """Overfit na jednym batchu treningowym - sprawdzenie poprawności potoku uczenia."""
    model.train()
    batch = next(iter(loader))
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    labels = batch["labels"].to(device)

    counts = torch.bincount(labels.detach().cpu(), minlength=len(config.EMOTION_LABELS)).tolist()
    present_classes = sum(c > 0 for c in counts)
    dist_str = ", ".join(f"{lbl}={cnt}" for lbl, cnt in zip(config.EMOTION_LABELS, counts))

    log_text(f"Sanity check: overfit na 1 batchu ({labels.size(0)} próbek, {config.SANITY_STEPS} kroków)")
    log_text(f"Rozkład klas w batchu sanity ({present_classes}/{len(config.EMOTION_LABELS)} klas): {dist_str}")

    last_metrics = {}
    for step in range(1, config.SANITY_STEPS + 1):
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

        if step == 1 or step % 5 == 0 or step == config.SANITY_STEPS:
            log(step, m, split="sanity_batch")

    save_checkpoint(ckpt_path, model, optimizer, 1, config.SANITY_STEPS, last_metrics["macro_f1"], mode="sanity")
    log_text(f"Zapisano checkpoint sanity check: {ckpt_path}")
    return last_metrics, config.SANITY_STEPS


def run_train(
    model, optimizer, criterion, train_loader, val_loader, test_loader, device, log, log_text, run_name, resume_path=None
):
    best_macro_f1 = -1.0
    start_epoch = 1
    global_step = 0
    class_weights = getattr(criterion, "weight", None)

    run_ckpt_dir = os.path.join(config.CKPT_DIR, run_name)
    best_ckpt = os.path.join(run_ckpt_dir, "best_model.pt")
    last_ckpt = os.path.join(run_ckpt_dir, "last_model.pt")

    if resume_path is not None:
        if not os.path.exists(resume_path):
            raise FileNotFoundError(f"Nie znaleziono checkpointu do wznowienia: {resume_path}")
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        ckpt_model = ckpt.get("model_name", config.MODEL_NAME)
        if ckpt_model != config.MODEL_NAME:
            raise ValueError(
                f"Niezgodność modelu przy wznawianiu: checkpoint='{ckpt_model}', config='{config.MODEL_NAME}'."
            )
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if ckpt.get("mode") == "sanity":
            log_text(f"Wznowiono wagi z checkpointu sanity ({resume_path}) — start od epoki 1 i reset best_macro_f1.")
        else:
            start_epoch = ckpt.get("epoch", 0) + 1
            global_step = ckpt.get("step", 0)
            best_macro_f1 = ckpt.get("best_macro_f1", -1.0)
            log_text(
                f"Wznowiono trening z {resume_path} (start_epoch={start_epoch}, "
                f"global_step={global_step}, best_macro_f1={best_macro_f1:.4f})"
            )

    for epoch in range(start_epoch, config.EPOCHS + 1):
        model.train()
        epoch_loss_sum = 0.0
        epoch_weight_sum = 0.0
        train_y_true, train_y_pred = [], []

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

            if class_weights is not None:
                batch_weight = float(class_weights[labels].sum().item())
            else:
                batch_weight = float(labels.size(0))

            epoch_loss_sum += float(loss.item()) * batch_weight
            epoch_weight_sum += batch_weight
            train_y_true.extend(labels.detach().cpu().tolist())
            train_y_pred.extend(logits.argmax(dim=-1).detach().cpu().tolist())

            if global_step % 50 == 0:
                log(global_step, {"batch_loss": float(loss.item())}, split="train", epoch=epoch)

        train_metrics = compute_metrics(train_y_true, train_y_pred)
        train_metrics["loss"] = epoch_loss_sum / max(epoch_weight_sum, 1e-12)
        log(global_step, train_metrics, split="train", epoch=epoch)

        val_metrics, _ = evaluate(model, val_loader, criterion, device)
        log(global_step, val_metrics, split="val", epoch=epoch)

        if val_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1"]
            save_checkpoint(best_ckpt, model, optimizer, epoch, global_step, best_macro_f1, mode="train")
            log_text(f"Zapisano najlepszy model: {best_ckpt} (val_macro_f1={best_macro_f1:.4f})")

        save_checkpoint(last_ckpt, model, optimizer, epoch, global_step, best_macro_f1, mode="train")

    # Ewaluacja na wyizolowanym zbiorze testowym dla najlepszego checkpointu z tego przebiegu
    if os.path.exists(best_ckpt):
        best_state = torch.load(best_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(best_state["model_state_dict"])
    else:
        log_text("Uwaga: brak nowego best_model.pt w tym przebiegu — ewaluacja na bieżących wagach modelu.")

    test_metrics, cm = evaluate(model, test_loader, criterion, device)
    log(global_step, test_metrics, split="test")
    cm_table = format_confusion_matrix(cm, config.EMOTION_LABELS)
    log_text(
        "Macierz pomyłek (test):\n" + cm_table,
        tb_tag="test/confusion_matrix",
        step=global_step,
        tb_msg="```\n" + cm_table + "\n```",
    )

    final_metrics = {
        "best_val_macro_f1": best_macro_f1,
        "test_macro_f1": test_metrics["macro_f1"],
        "test_weighted_f1": test_metrics["weighted_f1"],
        "test_acc": test_metrics["acc"],
    }
    return final_metrics, global_step


def parse_args():
    parser = argparse.ArgumentParser(description="Klasyfikacja emocji w tekście - Etap 2")
    parser.add_argument("--mode", choices=["sanity", "train", "eval"], default="sanity")
    parser.add_argument("--checkpoint", default=os.path.join(config.CKPT_DIR, "best_model.pt"))
    parser.add_argument("--resume", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_df, val_df, test_df = load_emotion_splits(dataset_size=config.DATASET_SIZE, seed=config.SEED)

    if args.mode == "eval":
        if not os.path.exists(args.checkpoint):
            raise FileNotFoundError(f"Nie znaleziono checkpointu do ewaluacji: {args.checkpoint}")
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model_name = ckpt.get("model_name", config.MODEL_NAME)
        max_len = ckpt.get("max_len", config.MAX_LEN)
        label_names = ckpt.get("label_names", config.EMOTION_LABELS)

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        collate_fn = make_collate_fn(tokenizer, max_len)
        test_loader = DataLoader(EmotionDataset(test_df), batch_size=config.BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

        class_weights = compute_class_weights(train_df["label"], len(label_names), device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)

        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=len(label_names)
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        metrics, cm = evaluate(model, test_loader, criterion, device, num_classes=len(label_names))
        print(f"Checkpoint: {args.checkpoint} (model={model_name}, max_len={max_len})")
        print("Wyniki na zbiorze testowym:", {k: round(v, 6) for k, v in metrics.items()})
        print("Macierz pomyłek (test):\n" + format_confusion_matrix(cm, label_names))
        return

    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    collate_fn = make_collate_fn(tokenizer, config.MAX_LEN)

    gen = torch.Generator().manual_seed(config.SEED)
    train_loader = DataLoader(EmotionDataset(train_df), batch_size=config.BATCH_SIZE, shuffle=True, collate_fn=collate_fn, generator=gen)
    val_loader = DataLoader(EmotionDataset(val_df), batch_size=config.BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(EmotionDataset(test_df), batch_size=config.BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    # Ważona funkcja Cross-Entropy (zgodnie z prezentacją)
    class_weights = compute_class_weights(train_df["label"], len(config.EMOTION_LABELS), device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    hparams = {
        "mode": args.mode,
        "model_name": config.MODEL_NAME,
        "loss_fn": "weighted_cross_entropy",
        "optimizer": "AdamW",
        "lr": config.LR,
        "weight_decay": config.WEIGHT_DECAY,
        "batch_size": config.BATCH_SIZE,
        "max_len": config.MAX_LEN,
        "epochs": config.EPOCHS if args.mode == "train" else 1,
        "sanity_steps": config.SANITY_STEPS if args.mode == "sanity" else 0,
        "dataset_size": config.DATASET_SIZE,
        "seed": config.SEED,
        "device": str(device),
        "train_size": len(train_df),
        "val_size": len(val_df),
        "test_size": len(test_df),
    }
    run_tag = f"{args.mode}_{model_slug(config.MODEL_NAME)}"
    log, log_text, close, full_name, txt_path, tb_path = get_logger(config.LOG_DIR, args.mode, run_tag, hparams)
    final_metrics = {}
    final_step = 0
    succeeded = False

    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            config.MODEL_NAME, num_labels=len(config.EMOTION_LABELS)
        ).to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY)

        log_text(f"Device: {device} | Model: {config.MODEL_NAME} | Split: {len(train_df)}/{len(val_df)}/{len(test_df)}")
        log_text("Wagi klas: " + ", ".join(f"{l}={w:.3f}" for l, w in zip(config.EMOTION_LABELS, class_weights.tolist())))

        if args.mode == "sanity":
            sanity_ckpt = os.path.join(config.CKPT_DIR, "sanity_model.pt")
            final_metrics, final_step = run_sanity_check(
                model, optimizer, criterion, train_loader, device, log, log_text, sanity_ckpt
            )
        else:
            final_metrics, final_step = run_train(
                model,
                optimizer,
                criterion,
                train_loader,
                val_loader,
                test_loader,
                device,
                log,
                log_text,
                full_name,
                args.resume,
            )
        succeeded = True
    finally:
        close(final_metrics, final_step=final_step, succeeded=succeeded)
        print("Log tekstowy:", txt_path)
        print("TensorBoard :", tb_path)


if __name__ == "__main__":
    main()
