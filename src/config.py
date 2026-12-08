DATA_DIR = "data"
LOG_DIR = "logs"
CKPT_DIR = "checkpoints"

# Dowolna liczba albo None, żeby użyć całego zbioru.
DATASET_SIZE = 50_000

# Podział 80/10/10 (przy 50 000 -> 40 000 / 5 000 / 5 000)
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10

SEED = 42

EMOTION_LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]

# Model i hiperparametry bazowe
MODEL_NAME = "distilbert-base-uncased"
MAX_LEN = 128
BATCH_SIZE = 32
LR = 5e-5
WEIGHT_DECAY = 0.0
EPOCHS = 3
SANITY_STEPS = 40