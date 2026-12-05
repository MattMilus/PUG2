import argparse
import json
import os
from datetime import datetime

from datasets import load_dataset
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from transformers import AutoModelForSequenceClassification, AutoTokenizer

EMOTION_LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]


def get_logger(log_dir: str, run_name: str, hparams: dict):
    os.makedirs(os.path.join(log_dir, "tb"), exist_ok=True)
    os.makedirs(os.path.join(log_dir, "txt"), exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    full_name = f"{stamp}_{run_name}"
    tb_path = os.path.join(log_dir, "tb", full_name)
    txt_path = os.path.join(log_dir, "txt", f"{full_name}.txt")

    writer = SummaryWriter(log_dir=tb_path)
    writer.add_hparams(
        {k: (str(v) if isinstance(v, (list, dict)) else v) for k, v in hparams.items()},
        {},
    )

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"RUN: {full_name}\n")
        f.write("HPARAMS: " + json.dumps(hparams) + "\n")
        f.write("-" * 60 + "\n")

    def log(step: int, metrics: dict, split: str = "train"):
        parts = [f"step={step}", f"split={split}"]
        for k, v in metrics.items():
            writer.add_scalar(f"{split}/{k}", v, step)
            parts.append(f"{k}={v:.6f}" if isinstance(v, float) else f"{k}={v}")
        line = " | ".join(parts)
        with open(txt_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        print(line)

    def close():
        writer.flush()
        writer.close()

    return log, close, txt_path


def make_collate_fn(tokenizer, max_len: int):
    def collate(batch):
        texts = [item["text"] for item in batch]
        labels = torch.tensor([int(item["label"]) for item in batch], dtype=torch.long)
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


def compute_class_weights(dataset, num_classes: int, device: torch.device) -> torch.Tensor:
    counts = torch.bincount(torch.tensor(dataset["label"]), minlength=num_classes).float()
    weights = counts.sum() / (num_classes * counts.clamp(min=1.0))
    return weights.to(device)


def save_checkpoint(path: str, model, optimizer, step: int, best_loss: float):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "step": step,
            "best_loss": best_loss,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        path,
    )


def run_sanity_check(model, optimizer, criterion, loader, device, log, steps: int = 40):
    model.train()
    batch = next(iter(loader))
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    labels = batch["labels"].to(device)

    for step in range(1, steps + 1):
        optimizer.zero_grad()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        loss = criterion(outputs.logits, labels)
        loss.backward()
        optimizer.step()

        preds = outputs.logits.argmax(dim=-1)
        acc = (preds == labels).float().mean().item()
        if step == 1 or step % 5 == 0 or step == steps:
            log(step, {"loss": loss.item(), "acc": acc}, split="sanity_batch")


def run_train(model, optimizer, criterion, train_loader, val_loader, device, log, ckpt_path: str, epochs: int):
    best_val_loss = float("inf")
    global_step = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            global_step += 1
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(outputs.logits, labels)
            loss.backward()
            optimizer.step()

            if global_step % 50 == 0:
                log(global_step, {"epoch": epoch, "loss": loss.item()}, split="train")

        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(outputs.logits, labels)

                val_loss += loss.item() * labels.size(0)
                val_correct += (outputs.logits.argmax(dim=-1) == labels).sum().item()
                val_total += labels.size(0)

        avg_val_loss = val_loss / max(val_total, 1)
        val_acc = val_correct / max(val_total, 1)
        log(global_step, {"epoch": epoch, "loss": avg_val_loss, "acc": val_acc}, split="val")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            save_checkpoint(ckpt_path, model, optimizer, global_step, best_val_loss)
            print(f"Saved best checkpoint to {ckpt_path} (val_loss={best_val_loss:.4f})")


def parse_args():
    parser = argparse.ArgumentParser(description="Emotion classification - Phase 2 entry point")
    parser.add_argument("--mode", choices=["sanity", "train"], default="sanity")
    parser.add_argument("--model-name", default="distilbert-base-uncased")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--sanity-steps", type=int, default=40)
    parser.add_argument("--log-dir", default="/content/drive/MyDrive/dlb_emotion_phase2/logs")
    parser.add_argument("--ckpt-path", default="/content/drive/MyDrive/dlb_emotion_phase2/checkpoints/base_model.pt")
    parser.add_argument("--run-name", default="base_distilbert")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    hparams = vars(args) | {"device": str(device), "num_classes": len(EMOTION_LABELS)}
    log, close, txt_path = get_logger(args.log_dir, args.run_name, hparams)

    try:
        ds = load_dataset("dair-ai/emotion")
        tokenizer = AutoTokenizer.from_pretrained(args.model_name)
        collate_fn = make_collate_fn(tokenizer, args.max_len)

        train_loader = DataLoader(ds["train"], batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
        val_loader = DataLoader(ds["validation"], batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_name, num_labels=len(EMOTION_LABELS)
        ).to(device)

        # Bez dodatkowej regularyzacji na starcie modelu bazowego; ważona Cross-Entropy na klasy
        class_weights = compute_class_weights(ds["train"], len(EMOTION_LABELS), device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

        if args.mode == "sanity":
            run_sanity_check(model, optimizer, criterion, train_loader, device, log, steps=args.sanity_steps)
        else:
            run_train(
                model, optimizer, criterion, train_loader, val_loader, device, log, args.ckpt_path, args.epochs
            )
    finally:
        close()
        print("Text log saved to:", txt_path)


if __name__ == "__main__":
    main()