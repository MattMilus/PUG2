"""Główna konfiguracja projektu (Etap 2)."""

# === ŁATWA ZMIANA WIELKOŚCI ZBIORU DANYCH ===
# Ustaw dowolną liczbę (np. 10_000, 50_000) albo None, żeby użyć całego zbioru.
DATASET_SIZE = 50_000

# Podział 80/10/10 z prezentacji (przy 50 000 -> 40 000 / 5 000 / 5 000)
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10

# Stały seed - gwarantuje identyczną próbkę danych przy każdym uruchomieniu
SEED = 42

# 6 klas emocji w zbiorze dair-ai/emotion
EMOTION_LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]

# Model i hiperparametry bazowe (Etap 2: bez regularyzacji na starcie -> weight_decay=0.0)
MODEL_NAME = "distilbert-base-uncased"
MAX_LEN = 128
BATCH_SIZE = 32
LR = 5e-5
WEIGHT_DECAY = 0.0
EPOCHS = 3
SANITY_STEPS = 40

# Ścieżki robocze
DATA_DIR = "data"
LOG_DIR = "logs"
CKPT_DIR = "checkpoints"
