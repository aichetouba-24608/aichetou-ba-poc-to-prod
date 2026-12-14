"""Train a model, evaluate it on the held-out test set and register it as a new version.

Usage:
    python -m src.train --model ml
    python -m src.train --model dl
    python -m src.train --model bert   # needs internet access to Hugging Face
    python -m src.train --model all    # ml + dl

Every run creates a NEW version (ml-v1, ml-v2, ...): old versions are kept,
so users can still compare them through the API (GET /models).
"""
import argparse
import json

from sklearn.metrics import accuracy_score, classification_report, f1_score

from src import config, registry
from src.preprocessing.data import load_main_tag_dataset, make_splits


def top_k_accuracy(top_k_preds, truth):
    return sum(t in [l for l, _ in preds] for preds, t in zip(top_k_preds, truth)) / len(truth)


def evaluate(model, texts, truth):
    preds = model.predict(texts)
    metrics = {
        "accuracy": round(accuracy_score(truth, preds), 4),
        "macro_f1": round(f1_score(truth, preds, average="macro"), 4),
        "weighted_f1": round(f1_score(truth, preds, average="weighted"), 4),
        "top3_accuracy": round(top_k_accuracy(model.predict_top_k(texts, 3), truth), 4),
        "n_test": len(truth),
    }
    return metrics, classification_report(truth, preds, zero_division=0)


def train_one(model_type: str, s) -> dict:
    if model_type == "ml":
        from src.models.ml_model import MLTagClassifier
        # hyper-parameters were chosen on val beforehand, so we refit on train + val
        model = MLTagClassifier().fit(list(s.train.text) + list(s.val.text),
                                      list(s.train.tag_name) + list(s.val.tag_name))
        n_train = len(s.train) + len(s.val)
    elif model_type == "dl":
        from src.models.dl_model import DLTagClassifier
        model = DLTagClassifier().fit(list(s.train.text), list(s.train.tag_name),
                                      list(s.val.text), list(s.val.tag_name))
        n_train = len(s.train)
    elif model_type == "bert":
        from src.models.bert_model import BertTagClassifier
        model = BertTagClassifier().fit(list(s.train.title), list(s.train.tag_name),
                                        list(s.val.title), list(s.val.tag_name))
        n_train = len(s.train)
    else:
        raise ValueError(model_type)

    texts = s.test.title if model_type == "bert" else s.test.text
    metrics, report = evaluate(model, list(texts), list(s.test.tag_name))

    version = registry.next_version(model_type)
    model.save(config.MODELS_DIR / registry.model_file(model_type, version))
    (config.MODELS_DIR / f"{config.AUTHOR}_{model_type}_v{version}_report.txt").write_text(report)
    data_files = ", ".join(sorted(p.name for p in config.DATA_DIR.glob("*.csv")))
    entry = registry.register(model_type, version, metrics, n_train, data_files)
    print(report)
    print(json.dumps(entry, indent=2))
    return entry


def main(model_name: str):
    df = load_main_tag_dataset()
    s = make_splits(df)
    print(f"{len(df)} posts, {len(s.labels)} tags | train={len(s.train)} val={len(s.val)} test={len(s.test)}")
    types = ["ml", "dl"] if model_name == "all" else [model_name]
    for t in types:
        train_one(t, s)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["ml", "dl", "bert", "all"], required=True)
    main(parser.parse_args().model)
