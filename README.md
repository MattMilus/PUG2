# Klasyfikacja emocji w tekście w języku angielskim (PUG — Etap 2)

**Autorzy:** Mateusz Milewski (203714), Wiktor Müller (203610)  
**Zbiór danych:** `dair-ai/emotion` (6 klas: `sadness`, `joy`, `love`, `anger`, `fear`, `surprise`)

---

## Realizacja wymagań Etapu 2 (15/15 pkt) oraz warunków dodatkowych

| Wymaganie | Realizacja w kodzie |
| :--- | :--- |
| **Building the model (3 pkt)** | Model bazowy zgodny ze slajdem 4 prezentacji i diagramem Etapu 2: **BiLSTM / LSTM** z warstwą zanurzeń `nn.Embedding` trenowaną od zera + maskowany mean & max pooling (`src/model.py`). Funkcja straty: **Weighted Cross-Entropy Loss** z wagami klas ze zbioru treningowego (`src/data.py`). Domyślnie bez regularyzacji (`dropout=0.0`, `weight_decay=0.0`), z optymalizatorem **Adam / SGD** i **Early Stopping** na metryce głównej (**Macro F1**). |
| **Logging support (2 pkt)** | Podwójny system logowania (`src/logging_utils.py`): **TensorBoard** (skalary straty, Macro F1, Weighted F1, Accuracy, F1 per klasa, norma gradientu, macierz pomyłek jako obraz) oraz przeszukiwalne pliki tekstowe **`.txt`** (`logs/txt/`). |
| **Saving/Checkpointing (2 pkt)** | Atomowy zapis kompletnych checkpointów (`src/checkpointing.py`): `best_model.pt`, `last_model.pt`, `sanity_model.pt` zawierających wagi modelu, stan optymalizatora, epokę/krok, najlepsze metryki, konfigurację architektury, słownik tokenizera i sumy kontrolne SHA-256 zbioru. Obsługa wznawiania treningu (`--resume`) oraz samodzielnej inferencji. |
| **Hyperparameters selection logging (2 pkt)** | Pełna obsługa **TensorBoard HParams Dashboard** (`writer.add_hparams` z rzeczywistymi metrykami końcowymi), zapisywanie historii wszystkich prób do `logs/hparams_history.csv` oraz tryb automatycznego porównania hiperparametrów `--mode hparam_search` (`src/hparam_search.py`). |
| **Logs from a sanity check (2 pkt)** | Tryb `--mode sanity` wykonuje overfitting na jednym ustalonym batchu treningowym i zapisuje przeszukiwalny log tekstowy w `logs/sanity_check/sanity_check_latest.txt` (oraz `logs/txt/` i TensorBoard). |
| **Demo application (4 pkt)** | W pełni offline'owa aplikacja demonstracyjna (`src/demo_app.py`) z nowoczesnym interfejsem webowym (czysty Python `http.server`, zero zewnętrznych CDN) oraz trybem terminalowym (`--cli`). Obsługuje wpisywanie własnego tekstu na żywo (w tym gotowe przykłady z mediów społecznościowych) oraz przeglądanie i testowanie próbek z wyizolowanego zbioru testowego (5 000 wpisów). |
| **Warunek 1: Tylko zbiór z internetu** | Jedyny zasób pobierany z sieci to `dair-ai/emotion` (zapisywany w `data/raw/`). Brak zewnętrznych modeli (zero `transformers`, zero GloVe/Word2Vec, zero pobrań NLTK, zero CDN w aplikacji Demo). |
| **Warunek 2: Deterministyczna próbka** | Stały `DATA_SEED = 42`, deterministyczna deduplikacja (zero wycieku tekstów między `train`/`val`/`test`), stratyfikowana selekcja i podział 80/10/10 zapisywany w `data/processed/` wraz z weryfikacją sum kontrolnych **SHA-256** przy każdym uruchomieniu. |
| **Warunek 3: Łatwa zmiana rozmiaru zbioru** | Jedna stała `DATASET_SIZE = 50_000` na górze pliku `src/config.py` (można ustawić dowolną liczbę lub `None` dla całego unikalnego zbioru) oraz flaga CLI `--dataset-size`. Każdy rozmiar posiada oddzielny katalog cache. |

---

## Struktura projektu

```text
PUG2/
├── requirements.txt            # Minimalne zależności (bez transformers)
├── README.md                   # Instrukcja uruchomienia i opis projektu
├── src/
│   ├── config.py               # Centralna konfiguracja (m.in. DATASET_SIZE, DATA_SEED)
│   ├── utils.py                # Ustawienie seedów (reprodukowalność), wybór GPU/CPU
│   ├── tokenizer.py            # 100% lokalny tokenizer regex + słownik ze zbioru train
│   ├── data.py                 # Deterministyczny podział 80/10/10, SHA-256, wagi klas, DataLoader
│   ├── model.py                # Model bazowy EmotionRNNClassifier (BiLSTM / LSTM)
│   ├── metrics.py              # Macro F1, Weighted F1, Accuracy, Macierz pomyłek (TXT + PNG)
│   ├── logging_utils.py        # TensorBoard + HParams Dashboard + logi .txt + hparams_history.csv
│   ├── checkpointing.py        # Zapis/odczyt/wznawianie checkpointów
│   ├── trainer.py              # Sanity check (1 batch), pętla treningowa, ewaluacja, inferencja
│   ├── hparam_search.py        # Porównanie hiperparametrów na identycznej próbce danych
│   ├── main.py                 # Główny punkt wejścia CLI
│   └── demo_app.py             # Offline'owa aplikacja Demo (Web UI + tryb --cli)
├── tests/
│   └── test_pipeline.py        # Testy automatyczne pytest
└── logs/
    └── sanity_check/           # Najnowszy log tekstowy z sanity check (do oddania na eNauczanie)
```

---

## Instalacja środowiska

```powershell
# Utworzenie środowiska (Python 3.12 rekomendowany dla PyTorch CUDA)
uv venv --python 3.12 .venv
.\.venv\Scripts\activate

# Instalacja PyTorch z obsługą CUDA (dla GPU NVIDIA)
uv pip install torch --index-url https://download.pytorch.org/whl/cu126
# (lub wersja CPU: pip install torch)

# Instalacja pozostałych zależności
uv pip install -r requirements.txt
```

---

## Zmiana rozmiaru zbioru danych

Aby zmienić wielkość używanej puli danych, wystarczy edytować jedną linijkę w [`src/config.py`](src/config.py):

```python
DATASET_SIZE: Optional[int] = 50_000  # np. 10_000, 50_000, 100_000 lub None (cały zbiór 393 822)
```

lub przekazać parametr w linii poleceń, np. `--dataset-size 20000` lub `--dataset-size all`. Podział stratyfikowany **80% train / 10% val / 10% test** oraz sumy kontrolne SHA-256 wygenerują się automatycznie i deterministycznie.

---

## Komendy uruchomienia

### 1. Przygotowanie i weryfikacja deterministycznego zbioru danych
```powershell
python -m src.main --mode prepare_data
```

### 2. Sanity check (overfitting na jednym batchu treningowym)
```powershell
python -m src.main --mode sanity
```
Log tekstowy gotowy do wgrania na eNauczanie zapisuje się w `logs/sanity_check/sanity_check_latest.txt`.

### 3. Trening modelu bazowego BiLSTM (Weighted Cross-Entropy + Early Stopping)
```powershell
python -m src.main --mode train
```
Wznowienie przerwanego treningu:
```powershell
python -m src.main --mode train --resume checkpoints/last_model.pt --epochs 15
```

### 4. Wybór i logowanie hiperparametrów (TensorBoard HParams Dashboard)
```powershell
python -m src.main --mode hparam_search --epochs 3
```

### 5. Ewaluacja zapisanego modelu na wyizolowanym zbiorze testowym (5 000 próbek)
```powershell
python -m src.main --mode eval --checkpoint checkpoints/best_model.pt
```

### 6. Podgląd wykresów i HParams Dashboard w TensorBoard
```powershell
tensorboard --logdir logs/tb
```

### 7. Aplikacja demonstracyjna (100% offline)
Tryb webowy (`http://127.0.0.1:7860`):
```powershell
python -m src.demo_app --checkpoint checkpoints/best_model.pt
```
Tryb terminalowy (np. Google Colab / Kaggle / SSH):
```powershell
python -m src.demo_app --checkpoint checkpoints/best_model.pt --cli
```

### 8. Testy automatyczne
```powershell
pytest -v
```
