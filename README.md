# Klasyfikacja emocji w tekście w języku angielskim (PUG — Etap 2)

**Autorzy:** Mateusz Milewski (203714), Wiktor Müller (203610)  
**Zbiór danych:** `dair-ai/emotion` (6 klas: `sadness`, `joy`, `love`, `anger`, `fear`, `surprise`)  
**Model bazowy:** `distilbert-base-uncased` (Hugging Face `transformers`) + Weighted Cross-Entropy Loss + Adam/SGD (bez regularyzacji na starcie)

## Struktura plików

- `src/config.py` — ustawienia projektu (w tym `DATASET_SIZE = 50_000` oraz `SEED = 42`)
- `src/data.py` — deterministyczny, stratyfikowany podział zbioru 80/10/10 (zapisywany w `data/`, przy każdym uruchomieniu dokładnie ta sama próbka) + wagi klas
- `src/main.py` — sanity check (overfit na 1 batchu), kod pełnego treningu pod Etap 3, ewaluacja, logowanie TensorBoard + HParams + `.txt`, zapis/wznawianie checkpointów
- `src/demo.py` — prosta aplikacja CLI (własny tekst na żywo + losowanie/wybór próbki z wyizolowanego zbioru testowego)

## Zmiana wielkości zbioru danych

Wystarczy zmienić jedną stałą w `src/config.py`:

```python
DATASET_SIZE = 50_000  # np. 10_000, 50_000 albo None (cały unikalny zbiór)
```

albo podać argument `--dataset-size` przy uruchomieniu skryptu.

## Uruchomienie

Instalacja zależności:
```bash
pip install -r requirements.txt
```

1. **Sanity check (overfitting na 1 batchu — wymagany na Etap 2):**
```bash
python src/main.py --mode sanity
```
Log tekstowy zapisuje się w `logs/txt/`, a wykresy + HParams w `logs/tb/`.

2. **Podgląd logów i HParams w TensorBoard:**
```bash
tensorboard --logdir logs/tb
```

3. **Aplikacja Demo (CLI):**
```bash
python src/demo.py --checkpoint checkpoints/sanity_model.pt
```
(Po pełnym treningu w Etapie 3: `--checkpoint checkpoints/best_model.pt`.)

4. **Pełny trening (gotowy pod Etap 3):**
```bash
python src/main.py --mode train --epochs 3
```
Wznowienie z checkpointu:
```bash
python src/main.py --mode train --resume checkpoints/last_model.pt --epochs 5
```
