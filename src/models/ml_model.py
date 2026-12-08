"""Machine learning model: TF-IDF (word + character n-grams) + Logistic Regression."""
from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

from src import config


def build_pipeline(C: float = 10.0) -> Pipeline:
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"[a-z0-9#+.\-_]+")),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)),
    ])
    clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
    return Pipeline([("tfidf", features), ("clf", clf)])


class MLTagClassifier:
    def __init__(self, pipeline: Pipeline | None = None):
        self.pipeline = pipeline or build_pipeline()

    def fit(self, texts, labels):
        self.pipeline.fit(list(texts), list(labels))
        return self

    def predict(self, texts):
        return list(self.pipeline.predict(list(texts)))

    def predict_top_k(self, texts, k: int = 3):
        probs = self.pipeline.predict_proba(list(texts))
        classes = self.pipeline.classes_
        out = []
        for row in probs:
            idx = row.argsort()[::-1][:k]
            out.append([(classes[i], float(row[i])) for i in idx])
        return out

    def save(self, path: Path = config.ML_MODEL_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, path)

    @classmethod
    def load(cls, path: Path = config.ML_MODEL_PATH):
        return cls(joblib.load(path))
