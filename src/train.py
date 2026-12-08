"""Train a model and evaluate it on the held-out test set.

Usage:
    python -m src.train --model ml
    python -m src.train --model dl
    python -m src.train --model bert   # needs internet access to Hugging Face
"""
import argparse
import json

from sklearn.metrics import accuracy_score, classification_report, f1_score

from src import config
from src.preprocessing.data import load_main_tag_dataset, make_splits


def top_k_accuracy(top_k_preds, truth):
    return sum(t in [l for l, _ in preds] for preds, t in zip(top_k_preds, truth)) / len(truth)


def evaluate(model, texts, truth, name):
    preds = model.predict(texts)
    metrics = {
        "model": name,
        "accuracy": round(accuracy_score(truth, preds), 4),
        "macro_f1": round(f1_score(truth, preds, average="macro"), 4),
        "weighted_f1": round(f1_score(truth, preds, average="weighted"), 4),
        "top3_accuracy": round(top_k_accuracy(model.predict_top_k(texts, 3), truth), 4),
        "n_test": len(truth),
    }
    report = classification_report(truth, preds, zero_division=0)
    return metrics, report


def main(model_name: str):
    df = load_main_tag_dataset()
    s = make_splits(df)
    print(f"{len(df)} posts, {len(s.labels)} tags | train={len(s.train)} val={len(s.val)} test={len(s.test)}")

    if model_name == "ml":
        from src.models.ml_model import MLTagClassifier
        # train + val are both used for fitting: hyper-parameters were chosen on val beforehand
        model = MLTagClassifier().fit(list(s.train.text) + list(s.val.text),
                                      list(s.train.tag_name) + list(s.val.tag_name))
        out_path = config.ML_MODEL_PATH
    elif model_name == "dl":
        from src.models.dl_model import DLTagClassifier
        model = DLTagClassifier().fit(list(s.train.text), list(s.train.tag_name),
                                      list(s.val.text), list(s.val.tag_name))
        out_path = config.DL_MODEL_PATH
    elif model_name == "bert":
        from src.models.bert_model import BertTagClassifier
        model = BertTagClassifier().fit(list(s.train.title), list(s.train.tag_name),
                                        list(s.val.title), list(s.val.tag_name))
        out_path = config.BERT_MODEL_DIR
    else:
        raise ValueError(model_name)

    texts = s.test.title if model_name == "bert" else s.test.text
    metrics, report = evaluate(model, list(texts), list(s.test.tag_name), model_name)
    model.save(out_path)
    print(report)
    print(json.dumps(metrics, indent=2))
    metrics_path = config.MODELS_DIR / f"{config.AUTHOR}_{model_name}_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    (config.MODELS_DIR / f"{config.AUTHOR}_{model_name}_classification_report.txt").write_text(report)
    print(f"Saved model to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["ml", "dl", "bert"], required=True)
    main(parser.parse_args().model)
