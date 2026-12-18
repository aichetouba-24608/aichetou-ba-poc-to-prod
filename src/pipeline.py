"""Automated retraining pipeline (run by GitHub Actions when a new data file is pushed).

    python -m src.pipeline              # ml + dl
    python -m src.pipeline --models ml  # only ml
    python -m src.pipeline --dry-run    # everything except publishing

Steps
  1. Gate 1 - data quality: every CSV of data/ is checked. One bad file -> stop, nothing is trained.
  2. Retrain each model type on ALL the data (old + new), except the frozen reference test set.
  3. Evaluate the candidate AND the current production model on the same reference test set.
  4. Gate 2 - model quality: the candidate is published only if
       - it reaches the minimum metrics (config.QUALITY_GATE["min_metrics"]), and
       - it is not worse than the current production model by more than config.QUALITY_GATE["max_drop"].
     Otherwise it is rejected and production keeps the current model.
  5. Write a report (reports/) and tell GitHub Actions whether something must be deployed.
"""
import argparse
import json
import os
from datetime import datetime, timezone

import pandas as pd

from src import config, registry
from src.data_quality import check_folder
from src.predict import _load
from sklearn.model_selection import train_test_split

from src.preprocessing.data import Splits, clean_text, load_main_tag_dataset
from src.train import evaluate, fit_model, model_inputs, publish

GATE_METRICS = ("accuracy", "top3_accuracy")


def load_reference() -> pd.DataFrame:
    ref = pd.read_csv(config.REFERENCE_TEST_PATH)
    ref["text"] = ref["title"].map(clean_text)
    return ref


def quality_gate(model_type: str, candidate: dict, current: dict | None, gate: dict = config.QUALITY_GATE):
    """Return (passed, reasons). `candidate` and `current` are metrics on the reference test set."""
    reasons = []
    for metric, minimum in gate["min_metrics"][model_type].items():
        if candidate[metric] < minimum:
            reasons.append(f"{metric} {candidate[metric]:.4f} < minimum {minimum}")
    if current is not None:
        for metric in GATE_METRICS:
            if candidate[metric] < current[metric] - gate["max_drop"]:
                reasons.append(f"{metric} {candidate[metric]:.4f} is worse than production "
                               f"({current[metric]:.4f}) by more than {gate['max_drop']}")
    return not reasons, reasons


def current_production(model_type: str, ref: pd.DataFrame):
    """Latest registered version of this type and its metrics on the reference set (None if none)."""
    try:
        entry = registry.resolve(model_type)
    except KeyError:
        return None, None
    model = _load(entry["type"], entry["file"])
    metrics, _ = evaluate(model, model_inputs(model_type, ref), list(ref.tag_name))
    return entry, metrics


def run(model_types=("ml", "dl"), dry_run=False) -> dict:
    report = {
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_checks": check_folder(config.DATA_DIR),
        "candidates": [],
        "published": [],
    }

    # ---- 1. Gate 1: data quality
    bad = [c for c in report["data_checks"] if not c["passed"]]
    if bad:
        report["status"] = "stopped: bad data"
        return report

    # ---- 2. Dataset = all data files, minus the reference test set
    ref = load_reference()
    df = load_main_tag_dataset()
    df = df[~df.post_id.isin(ref.post_id)].reset_index(drop=True)
    # The reference set is the test set, so the rest is only split into train / validation
    train, val = train_test_split(df, test_size=config.VAL_SIZE, stratify=df["tag_name"], random_state=config.SEED)
    s = Splits(train.reset_index(drop=True), val.reset_index(drop=True), ref, sorted(df["tag_name"].unique()))
    report["dataset"] = {"posts": len(df), "tags": len(s.labels), "train": len(s.train),
                         "val": len(s.val), "reference_test": len(ref)}

    for model_type in model_types:
        # ---- 3. Train the candidate and evaluate it like production
        model, n_train = fit_model(model_type, s)
        cand_metrics, cand_report = evaluate(model, model_inputs(model_type, ref), list(ref.tag_name))
        prod_entry, prod_metrics = current_production(model_type, ref)

        # ---- 4. Gate 2: model quality
        passed, reasons = quality_gate(model_type, cand_metrics, prod_metrics)
        result = {
            "type": model_type,
            "candidate_metrics": cand_metrics,
            "production": prod_entry["id"] if prod_entry else None,
            "production_metrics": prod_metrics,
            "n_train": n_train,
            "passed": passed,
            "reasons": reasons,
        }
        if passed and not dry_run:
            entry = publish(model_type, model, cand_metrics, cand_report, n_train,
                            extra={"replaced": result["production"], "gate": "passed"})
            result["published_as"] = entry["id"]
            report["published"].append(entry["id"])
        report["candidates"].append(result)

    report["status"] = "published" if report["published"] else "nothing published"
    return report


def summary_markdown(report: dict) -> str:
    """Human-readable report, shown in the GitHub Actions run page."""
    lines = [f"## Retraining pipeline: {report['status']}", "", "### 1. Data checks", "",
             "| File | Rows | Result |", "|---|---|---|"]
    for c in report["data_checks"]:
        lines.append(f"| {c['file']} | {c['rows']} | {'✅ ok' if c['passed'] else '❌ ' + '; '.join(c['problems'])} |")
    if "dataset" in report:
        d = report["dataset"]
        lines += ["", f"Dataset: {d['posts']} posts, {d['tags']} tags (train {d['train']}, val {d['val']}); "
                      f"reference test set: {d['reference_test']} posts"]
    if report["candidates"]:
        lines += ["", "### 2. Quality gate (reference test set)", "",
                  "| Model | Production | Prod. accuracy | New accuracy | Prod. top-3 | New top-3 | Decision |",
                  "|---|---|---|---|---|---|---|"]
        for c in report["candidates"]:
            p = c["production_metrics"] or {}
            decision = f"✅ published as {c['published_as']}" if c.get("published_as") else \
                ("✅ passed (dry run)" if c["passed"] else "❌ rejected: " + "; ".join(c["reasons"]))
            lines.append(f"| {c['type']} | {c['production'] or '-'} | {p.get('accuracy', '-')} | "
                         f"{c['candidate_metrics']['accuracy']} | {p.get('top3_accuracy', '-')} | "
                         f"{c['candidate_metrics']['top3_accuracy']} | {decision} |")
    return "\n".join(lines) + "\n"


def save_report(report: dict):
    config.REPORTS_DIR.mkdir(exist_ok=True)
    (config.REPORTS_DIR / "last_pipeline_report.json").write_text(json.dumps(report, indent=2))
    (config.REPORTS_DIR / "last_pipeline_summary.md").write_text(summary_markdown(report))
    with open(config.REPORTS_DIR / "history.jsonl", "a") as f:   # one line per run: metrics history
        f.write(json.dumps({k: report[k] for k in ("started_at", "status", "published")}
                           | {"candidates": [{k: c[k] for k in ("type", "passed", "candidate_metrics", "reasons")}
                                             for c in report["candidates"]]}) + "\n")


def github_outputs(report: dict):
    """Tell the next workflow steps what happened (only when running in GitHub Actions)."""
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a") as f:
            f.write(f"published={'true' if report['published'] else 'false'}\n")
            f.write(f"versions={' '.join(report['published'])}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["ml", "dl"], choices=["ml", "dl", "bert"])
    parser.add_argument("--dry-run", action="store_true", help="run every check but publish nothing")
    args = parser.parse_args()
    rep = run(args.models, args.dry_run)
    save_report(rep)
    github_outputs(rep)
    print(summary_markdown(rep))
    if rep["status"].startswith("stopped"):
        raise SystemExit(1)   # bad data: the workflow run is shown in red
