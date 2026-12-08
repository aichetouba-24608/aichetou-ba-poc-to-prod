"""Central configuration: paths, hyper-parameters and naming."""
from pathlib import Path

AUTHOR = "aichetou_ba"

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "stackoverflow_posts.csv"
MODELS_DIR = ROOT / "models"

# Data
MIN_SAMPLES_PER_TAG = 30   # keep tags with at least this many posts (main tag only)
TEST_SIZE = 0.15
VAL_SIZE = 0.15
SEED = 42

# Artifact names (author name in every model filename)
ML_MODEL_PATH = MODELS_DIR / f"{AUTHOR}_ml_tfidf_logreg.joblib"
DL_MODEL_PATH = MODELS_DIR / f"{AUTHOR}_dl_textcnn.pt"
BERT_MODEL_DIR = MODELS_DIR / f"{AUTHOR}_bert_distilbert"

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
