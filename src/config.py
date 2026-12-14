"""Central configuration: paths, hyper-parameters and naming."""
from pathlib import Path

AUTHOR = "aichetou_ba"

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_PATH = DATA_DIR / "stackoverflow_posts.csv"
MODELS_DIR = ROOT / "models"

# Data
MIN_SAMPLES_PER_TAG = 30   # keep tags with at least this many posts (main tag only)
TEST_SIZE = 0.15
VAL_SIZE = 0.15
SEED = 42

# Below this probability the prediction is flagged as uncertain (advice from the teacher: 0.4 or 0.5)
CONFIDENCE_THRESHOLD = 0.5

# Deep learning (TextCNN) hyper-parameters
DL = {
    "max_len": 32,
    "embed_dim": 128,
    "num_filters": 128,
    "kernel_sizes": (2, 3, 4),
    "dropout": 0.5,
    "batch_size": 64,
    "epochs": 25,
    "lr": 1e-3,
    "min_word_freq": 1,
    "patience": 4,
}

# BERT fine-tuning hyper-parameters
BERT = {
    "pretrained": "distilbert-base-uncased",
    "max_len": 48,
    "batch_size": 32,
    "epochs": 4,
    "lr": 5e-5,
}
