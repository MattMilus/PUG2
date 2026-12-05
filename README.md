# Klasyfikacja emocji w tekście w języku angielskim (PUG — Etap 2)

**Autorzy:** Mateusz Milewski (203714), Wiktor Müller (203610)  
**Zbiór danych:** `dair-ai/emotion` (6 klas: `sadness`, `joy`, `love`, `anger`, `fear`, `surprise`)  
**Model bazowy:** `distilbert-base-uncased` (Hugging Face `transformers`) + Weighted Cross-Entropy Loss + `AdamW`

## Struktura plików

- `src/config.py` — wszystkie parametry projektu w jednym miejscu (`DATASET_SIZE`, `SEED`, `LR`, `BATCH_SIZE`, `EPOCHS`, itd.)
- `src/data.py` — deterministyczny, stratyfikowany podział zbioru 80/10/10 (zapisywany w osobnym podfolderze `data/emotion_<rozmiar>_seed<seed>/`) + wagi klas
- `src/main.py` — sanity check (overfit na 1 batchu), kod pełnego treningu pod Etap 3, ewaluacja, logowanie TensorBoard + HParams + `.txt`, zapis/wznawianie checkpointów
- `src/demo.py` — prosta aplikacja CLI (wpisywanie własnego tekstu na żywo + losowanie/wybór próbki z wyizolowanego zbioru testowego)

## Zmiana wielkości zbioru danych i hiperparametrów

Wszystkie ustawienia zmienia się bezpośrednio w `src/config.py`, np.:

```python
DATASET_SIZE = 50_000  # np. 10_000, 50_000 albo None (cały unikalny zbiór)
```

Nie trzeba ręcznie usuwać plików `.parquet` — każdy rozmiar zapisuje się w osobnym podfolderze (np. `data/emotion_10000_seed42/`).

## Uruchomienie

Instalacja zależności:
```bash
pip install -r requirements.txt
```

1. **Sanity check (overfitting na 1 batchu — Etap 2):**
```bash
python src/main.py --mode sanity
```
Log tekstowy zapisuje się w `logs/txt/`, a wykresy + HParams w `logs/tb/sanity/` (dla pełnego treningu w `logs/tb/train/`).

2. **Podgląd logów i HParams w TensorBoard:**
```bash
tensorboard --logdir logs/tb/sanity
# lub dla pełnego treningu:
tensorboard --logdir logs/tb/train
```

3. **Aplikacja Demo (CLI):**
```bash
python src/demo.py
```
*(Domyślnie używa najnowszego `checkpoints/<run>/best_model.pt` lub `checkpoints/best_model.pt` jeśli istnieje, w przeciwnym razie `checkpoints/sanity_model.pt`; można też podać `--checkpoint ...`.)*

4. **Pełny trening (pod Etap 3) i ewaluacja:**
```bash
python src/main.py --mode train
python src/main.py --mode eval --checkpoint checkpoints/<run>/best_model.pt
```
Wznowienie przerwanego treningu:
```bash
python src/main.py --mode train --resume checkpoints/<run>/last_model.pt
```

