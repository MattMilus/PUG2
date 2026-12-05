"""Prosta aplikacja demonstracyjna w terminalu (CLI) - Etap 2."""

import argparse
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import CKPT_DIR, DATASET_SIZE, EMOTION_LABELS, MAX_LEN, MODEL_NAME, SEED
from data import load_emotion_splits


def predict(text, model, tokenizer, max_len, device):
    enc = tokenizer(text, truncation=True, max_length=max_len, return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        logits = model(**enc).logits
        probs = F.softmax(logits, dim=-1).squeeze(0).cpu().tolist()
    pred_id = int(torch.tensor(probs).argmax().item())
    return EMOTION_LABELS[pred_id], probs


def show_prediction(text, pred_label, probs, true_label=None):
    print("\n" + "-" * 65)
    print(f"Tekst      : {text}")
    print(f"Predykcja  : {pred_label.upper()} ({max(probs) * 100:.1f}%)")
    if true_label is not None:
        status = "POPRAWNA" if pred_label == true_label else "BŁĘDNA"
        print(f"Prawda     : {true_label.upper()} [{status}]")
    probs_str = " | ".join(f"{lbl}: {p * 100:.1f}%" for lbl, p in zip(EMOTION_LABELS, probs))
    print(f"Rozkład    : {probs_str}")
    print("-" * 65)


def main():
    parser = argparse.ArgumentParser(description="Demo CLI - Klasyfikacja emocji w tekście")
    parser.add_argument("--checkpoint", default=os.path.join(CKPT_DIR, "sanity_model.pt"))
    parser.add_argument("--dataset-size", type=int, default=DATASET_SIZE)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = MODEL_NAME
    max_len = MAX_LEN

    if os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model_name = ckpt.get("model_name", MODEL_NAME)
        max_len = ckpt.get("max_len", MAX_LEN)
        model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=len(EMOTION_LABELS)).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"Załadowano checkpoint: {args.checkpoint} ({model_name}, device={device})")
    else:
        print(f"Uwaga: nie znaleziono {args.checkpoint} - ładowanie bazowego {model_name} (bez wag z treningu).")
        model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=len(EMOTION_LABELS)).to(device)

    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    _, _, test_df = load_emotion_splits(dataset_size=args.dataset_size, seed=args.seed)
    print(f"Załadowano wyizolowany zbiór testowy ({len(test_df)} próbek).")

    while True:
        print("\n[1] Wpisz własny tekst (EN)")
        print("[2] Losowa próbka ze zbioru testowego")
        print(f"[3] Próbka testowa po numerze (0..{len(test_df) - 1})")
        print("[q] Wyjście")
        choice = input("Wybór: ").strip().lower()

        if choice == "q":
            break
        elif choice == "1":
            text = input("Podaj tekst po angielsku: ").strip()
            if text:
                pred, probs = predict(text, model, tokenizer, max_len, device)
                show_prediction(text, pred, probs)
        elif choice == "2":
            idx = random.randrange(len(test_df))
            row = test_df.iloc[idx]
            pred, probs = predict(row["text"], model, tokenizer, max_len, device)
            show_prediction(row["text"], pred, probs, true_label=EMOTION_LABELS[int(row["label"])])
        elif choice == "3":
            try:
                idx = int(input(f"Indeks (0..{len(test_df) - 1}): ").strip())
                row = test_df.iloc[idx]
                pred, probs = predict(row["text"], model, tokenizer, max_len, device)
                show_prediction(row["text"], pred, probs, true_label=EMOTION_LABELS[int(row["label"])])
            except (ValueError, IndexError):
                print("Niepoprawny indeks.")
        else:
            print("Nieznana opcja.")


if __name__ == "__main__":
    main()
