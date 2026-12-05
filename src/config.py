"""Central configuration for the Emotion Classification project (Phase 2).

All key dataset size, reproducibility seed, base model, and training parameters
are defined here so they can be modified in a single place.
"""

from pathlib import Path
from typing import Optional

# ==============================================================================
# 1. KONFIGURACJA ROZMIARU ZBIORU DANYCH (łatwa zmiana w jednym miejscu)
# ==============================================================================
# Zmień DATASET_SIZE, aby łatwo zwiększyć lub zmniejszyć pulę danych.
# Wartość z prezentacji: 50_000 (podział 80/10/10 -> 40 000 / 5 000 / 5 000).
# Ustawienie None użyje całego unikalnego zbioru dair-ai/emotion (393 822 wpisów).
DATASET_SIZE: Optional[int] = 50_000

# Proporcjonalny (stratyfikowany) podział zbioru zgodny z prezentacją (80/10/10)
TRAIN_RATIO: float = 0.80
VAL_RATIO: float = 0.10
TEST_RATIO: float = 0.10

# Stały seed selekcji danych — gwarantuje identyczną próbkę w każdym uruchomieniu
DATA_SEED: int = 42

# Usunięcie duplikatów tekstów z konfiguracji "unsplit" przed podziałem 80/10/10,
# aby zapobiec wyciekowi danych (data leakage) między train / val / test.
DEDUPLICATE_TEXTS: bool = True

# Źródło zbioru (jedyny zasób pobierany z internetu, następnie cache'owany lokalnie)
HF_DATASET_NAME: str = "dair-ai/emotion"
HF_DATASET_CONFIG: str = "unsplit"

# Oficjalne mapowanie etykiet w dair-ai/emotion (0..5)
EMOTION_LABELS: tuple[str, ...] = (
    "sadness",   # 0
    "joy",       # 1
    "love",      # 2
    "anger",     # 3
    "fear",      # 4
    "surprise",  # 5
)
NUM_CLASSES: int = len(EMOTION_LABELS)

# ==============================================================================
# 2. ŚCIEŻKI PROJEKTU
# ==============================================================================
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
LOGS_DIR: Path = PROJECT_ROOT / "logs"
CHECKPOINTS_DIR: Path = PROJECT_ROOT / "checkpoints"

# ==============================================================================
# 3. DOMYŚLNE HIPERPARAMETRY MODELU BAZOWEGO (ETAP 2)
#    Zgodnie z instrukcją (Phase 2) oraz prezentacją:
#    - Architektura bazowa: BiLSTM z warstwą nn.Embedding trenowaną od zera
#    - Funkcja straty: Weighted Cross-Entropy Loss
#    - Bez regularyzacji na starcie (dropout=0.0, weight_decay=0.0),
#      ale z włączonym Early Stopping na metryce głównej (Macro F1)
#    - Optymalizator: Adam (lub SGD)
# ==============================================================================
MODEL_SEED: int = 42

# Lokalny tokenizer i słownik (budowany wyłącznie na zbiorze treningowym)
MAX_VOCAB_SIZE: int = 25_000
MIN_TOKEN_FREQ: int = 2
MAX_SEQ_LEN: int = 80

# Architektura modelu bazowego (LSTM / BiLSTM)
EMBEDDING_DIM: int = 128
HIDDEN_DIM: int = 128
NUM_LAYERS: int = 1
BIDIRECTIONAL: bool = True
DROPOUT: float = 0.0  # Etap 2: bez regularyzacji na starcie

# Parametry uczenia
OPTIMIZER_NAME: str = "adam"  # Obsługiwane: "adam", "sgd"
LEARNING_RATE: float = 1e-3
WEIGHT_DECAY: float = 0.0     # Etap 2: bez regularyzacji na starcie
SGD_MOMENTUM: float = 0.9
GRAD_CLIP_NORM: float = 1.0
BATCH_SIZE: int = 64
EPOCHS: int = 12
EARLY_STOPPING_PATIENCE: int = 3
EARLY_STOPPING_MIN_DELTA: float = 1e-4
USE_CLASS_WEIGHTS: bool = True

# Sanity check (overfitting na jednym batchu treningowym)
SANITY_STEPS: int = 80
SANITY_BATCH_SIZE: int = 64
SANITY_LR: float = 3e-3
