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

# ---------------------------------------------------------------- automated workflow
REPORTS_DIR = ROOT / "reports"

# Frozen test set (the 520 test posts of v1). Never used for training, so every version
# is evaluated on exactly the same questions: comparisons between versions are fair.
REFERENCE_TEST_PATH = DATA_DIR / "reference" / "reference_test.csv"

# Gate 1: checks on every data file BEFORE training
DATA_CHECKS = {
    "min_rows": 100,              # a file that is too small is suspicious
    "max_empty_title_ratio": 0.05,
    "max_duplicate_row_ratio": 0.10,
}

# Gate 2: checks on the new model BEFORE deployment (measured on the reference test set)
QUALITY_GATE = {
    "min_metrics": {              # absolute minimum to be allowed in production
        "ml": {"accuracy": 0.50, "top3_accuracy": 0.70},
        "dl": {"accuracy": 0.40, "top3_accuracy": 0.60},
        "bert": {"accuracy": 0.50, "top3_accuracy": 0.70},
    },
    "max_drop": 0.02,             # may not be worse than the current production model by more than 2 points
}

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
