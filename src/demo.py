"""Prosta aplikacja demonstracyjna w terminalu (CLI) - Etap 2."""

import argparse
import glob
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import config
from data import load_emotion_splits


def predict(text, model, tokenizer, max_len, device, labels):
    enc = tokenizer(text, truncation=True, max_length=max_len, return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        logits = model(**enc).logits
        probs = F.softmax(logits, dim=-1).squeeze(0).cpu().tolist()
    pred_id = int(logits.argmax(dim=-1).item())
    return labels[pred_id], probs


def show_prediction(text, pred_label, probs, labels, true_label=None):
    print("\n" + "-" * 65)
    print(f"Tekst      : {text}")
    print(f"Predykcja  : {pred_label.upper()} ({max(probs) * 100:.1f}%)")
    if true_label is not None:
        status = "POPRAWNA" if pred_label == true_label else "BŁĘDNA"
        print(f"Prawda     : {true_label.upper()} [{status}]")
    probs_str = " | ".join(f"{lbl}: {p * 100:.1f}%" for lbl, p in zip(labels, probs))
    print(f"Rozkład    : {probs_str}")
    print("-" * 65)


def default_checkpoint():
    per_run = glob.glob(os.path.join(config.CKPT_DIR, "*", "best_model.pt"))
    if per_run:
        return max(per_run, key=os.path.getmtime)
    best = os.path.join(config.CKPT_DIR, "best_model.pt")
    if os.path.exists(best):
        return best
    return os.path.join(config.CKPT_DIR, "sanity_model.pt")


def main():
    parser = argparse.ArgumentParser(description="Demo CLI - Klasyfikacja emocji w tekście")
    parser.add_argument("--checkpoint", default=default_checkpoint())
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = config.MODEL_NAME
    max_len = config.MAX_LEN
    labels = config.EMOTION_LABELS

    if os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model_name = ckpt.get("model_name", config.MODEL_NAME)
        max_len = ckpt.get("max_len", config.MAX_LEN)
        labels = ckpt.get("label_names", config.EMOTION_LABELS)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=len(labels)
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"Załadowano checkpoint: {args.checkpoint} ({model_name}, device={device})")
    else:
        print(f"Uwaga: nie znaleziono {args.checkpoint} - ładowanie bazowego {model_name}.")
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=len(labels)
        ).to(device)

    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    _, _, test_df = load_emotion_splits(dataset_size=config.DATASET_SIZE, seed=config.SEED)
    print(f"Załadowano wyizolowany zbiór testowy ({len(test_df)} próbek).")

    try:
        while True:
            print("\n[1] Wpisz własny tekst (EN)")
            print("[2] Losowa próbka ze zbioru testowego")
            print(f"[3] Próbka testowa po numerze (0..{len(test_df) - 1})")
            print("[q] Wyjście")
            choice = input("Wybór (lub wpisz od razu zdanie po angielsku): ").strip()

            if choice.lower() == "q":
                break
            elif choice == "1":
                text = input("Podaj tekst po angielsku: ").strip()
                if text:
                    pred, probs = predict(text, model, tokenizer, max_len, device, labels)
                    show_prediction(text, pred, probs, labels)
            elif choice == "2":
                idx = random.randrange(len(test_df))
                row = test_df.iloc[idx]
                pred, probs = predict(row["text"], model, tokenizer, max_len, device, labels)
                show_prediction(row["text"], pred, probs, labels, true_label=labels[int(row["label"])])
            elif choice == "3":
                try:
                    idx = int(input(f"Indeks (0..{len(test_df) - 1}): ").strip())
                    if not (0 <= idx < len(test_df)):
                        raise IndexError
                    row = test_df.iloc[idx]
                    pred, probs = predict(row["text"], model, tokenizer, max_len, device, labels)
                    show_prediction(row["text"], pred, probs, labels, true_label=labels[int(row["label"])])
                except (ValueError, IndexError):
                    print("Niepoprawny indeks.")
            elif choice:
                # Jeśli użytkownik od razu wpisał tekst zamiast cyfry menu, klasyfikujemy go bezpośrednio
                pred, probs = predict(choice, model, tokenizer, max_len, device, labels)
                show_prediction(choice, pred, probs, labels)
    except (KeyboardInterrupt, EOFError):
        print("\nZakończono działanie aplikacji demo.")


if __name__ == "__main__":
    main()
