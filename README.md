# From POC to Prod: Stack Overflow tag prediction

**Author:** Aichetou Alioune Ba, EPF Montpellier

Predict the **main tag** of a Stack Overflow post from its **title**, serve the models with an API,
offer a user interface, and keep every model version so they can be compared.

## 1. POC definition

| Item | Choice |
|---|---|
| Business value | Suggest a tag automatically when a user writes a question, so posts reach the right experts faster |
| Data | CSV files in `data/` (columns post_id, tag_name, tag_id, tag_position, title). **All CSV files of the folder are combined** |
| Target | Main tag (`tag_position == 0`), restricted to tags with ≥ 30 posts |
| Split | Stratified 70 / 15 / 15 (train / validation / test), seed 42 |
| Success criteria | Beat the majority-class baseline (14.6%); top-3 accuracy ≥ 70% |

## 2. Models and versions

| Type | Model | Saved as |
|---|---|---|
| `ml` | TF-IDF (word + char n-grams) + Logistic Regression | `models/aichetou_ba_ml_vN.joblib` |
| `dl` | TextCNN (PyTorch, trained from scratch) | checkpoint `aichetou_ba_dl_vN.pt` + production export `aichetou_ba_dl_vN.onnx` / `.json` |
| `bert` | DistilBERT fine-tuning (optional, needs Hugging Face access) | folder `aichetou_ba_bert_vN/` |

Every training run creates a **new version** (`ml-v1`, `ml-v2`, …) recorded in `models/registry.json`
with its date, metrics, training size and data files. Old versions are kept.
Asking for `ml` gives the latest version; asking for `ml-v1` gives that exact version.

**Why ONNX?** PyTorch takes ~500 MB of memory, more than a free Render instance (512 MB).
The TextCNN is exported to ONNX and served with ONNX Runtime: same predictions, API at ~275 MB.

### Results v1 (test set, 520 posts, 25 classes)

| Model | Accuracy | Macro F1 | Weighted F1 | Top-3 accuracy |
|---|---|---|---|---|
| Majority class (c#) | 0.146 | – | – | – |
| **ml-v1** | **0.567** | **0.541** | **0.566** | **0.758** |
| dl-v1 | 0.465 | 0.399 | 0.450 | 0.660 |

With ~2,400 short titles the TextCNN overfits; character n-grams help the linear model with `c#`, `.net`…
Many errors are between overlapping tags (`c#` / `.net` / `asp.net`), hence the much higher top-3 accuracy.

## 3. API (FastAPI)

| Endpoint | Use |
|---|---|
| `GET /health` | Is the service up? |
| `GET /models` | List of every model version with metrics and a `latest` flag |
| `POST /predict` | One or several titles (JSON): `{"titles": ["..."], "model": "ml", "k": 3}` |
| `POST /predict/file` | Batch: upload a CSV with a `title` column, get the CSV back with predicted tags |

Interactive documentation: `/docs`.

**Confidence threshold** (`threshold`, default 0.5, set in `src/config.py`): if the best probability is below it,
the prediction is flagged as uncertain (`"confident": false`, `"predicted_tag": null`, `uncertain` in the batch CSV).
The suggestions are still returned so a human can check them. Example: `How to convert NSString to int` → dl-v1
hesitates (0.42) and the answer is flagged instead of returning a wrong tag with confidence.

## 4. User interface (Streamlit)

`ui/streamlit_app.py` calls the API (URL in the `API_URL` environment variable):
model choice (list loaded from `GET /models`), one question, batch file, comparison of all versions.

## 5. How to run locally

```bash
pip install -r requirements-dev.txt

python -m src.train --model ml        # or dl, bert, all  -> creates a new version
python -m src.predict --model ml-v1 "How to parse JSON in python"
pytest -q

uvicorn src.api.app:app --port 8000               # terminal 1 -> http://localhost:8000/docs
streamlit run ui/streamlit_app.py                 # terminal 2 -> http://localhost:8501
```

## 6. Deployment on Render (two web services from this repo)

| Service | Build command | Start command | Environment |
|---|---|---|---|
| API | `pip install -r requirements.txt` | `uvicorn src.api.app:app --host 0.0.0.0 --port $PORT` | `PYTHON_VERSION=3.12.10` |
| Interface | `pip install -r requirements-ui.txt` | `streamlit run ui/streamlit_app.py --server.port $PORT --server.address 0.0.0.0` | `PYTHON_VERSION=3.12.10`, `API_URL=<API URL>` |

Free instances sleep after 15 minutes without traffic: the first request then takes about a minute.


## 7. Automated retraining workflow (MLOps)

Goal: **drop a new data file, and everything else is automatic**, without ever putting a bad model in production.

```
new CSV pushed to data/  (or "Run workflow" by hand)
        │
        ▼  GitHub Actions: .github/workflows/retrain.yml
1. Gate 1 - data quality      src/data_quality.py   columns, size, empty titles, duplicates
        │  one bad file → STOP (red run), nothing is trained
        ▼
2. Retrain ml + dl            src/pipeline.py       on ALL data (old + new), minus the reference test set
        ▼
3. Evaluate candidate AND current production model on the SAME frozen reference test set (520 posts)
        ▼
4. Gate 2 - model quality     config.QUALITY_GATE
        │  below the minimum metrics, or worse than production by > 2 points → REJECTED,
        │  production keeps the current version
        ▼  (only models that passed)
5. pytest: the API must still work with the new versions
6. Commit the new versions (models/ + registry.json + reports/) → ml-v2, dl-v2 ...
7. Call the Render Deploy Hook → the API is redeployed
8. Smoke test on the live API: the new versions answer   scripts/smoke_test.py
```

The Streamlit interface needs no redeployment: it reads `GET /models`, so new versions appear by themselves,
and users can still select and compare older versions.

**Why a frozen reference test set?** If each retraining made its own random test split, metrics of
different versions would be measured on different questions and could not be compared.

**Tested scenarios** (see `tests/test_pipeline.py`)

| Scenario | Result |
|---|---|
| Same data again | ml: identical metrics (0.5673) → published; dl: random variation (-2.7 pts top-3) → rejected |
| Batch of 4,000 rows with random labels (good format, bad quality) | passes gate 1, but ml accuracy falls to 0.215 → **both rejected**, production unchanged |
| File with wrong columns | stopped at gate 1, nothing trained |

**Reports**: `reports/last_pipeline_summary.md` (also shown on the GitHub Actions run page),
`reports/history.jsonl` (one line per run: metrics history).

**Setup**: on Render, API service > Settings > Deploy Hook: copy the URL. On GitHub, Settings > Secrets and
variables > Actions > New repository secret: `RENDER_DEPLOY_HOOK_API` = that URL.

**Limits and next steps (not implemented here)**
- Data storage: new files arrive through Git; in a real product they would land in object storage (S3, GCS)
  and be versioned (DVC), with a scheduled run (cron) instead of a push.
- Model storage: model files are committed to Git, which grows the repository; a model registry
  (MLflow, Hugging Face Hub, S3) would be better.
- Gradual rollout: canary / A/B test of the new version on part of the traffic, automatic rollback.
- Monitoring in production: share of uncertain predictions, data drift (new tags, new vocabulary).
- Render free plan: no zero-downtime deploys, instances sleep after 15 min.

## 8. Project structure

```
data/                       CSV files (old + new data are combined)
models/                     model versions + registry.json + test reports
src/config.py               paths and hyper-parameters
src/registry.py             model versions (list, register, resolve)
src/preprocessing/data.py   loading, cleaning, stratified splits
src/models/                 ml_model, dl_model (PyTorch), dl_onnx (production), bert_model, text_vocab
src/train.py                manual training: train + evaluate + register a new version
src/data_quality.py         gate 1: checks on data files
src/pipeline.py             automated retraining with quality gate
scripts/smoke_test.py       check of the live API after deployment
data/reference/             frozen reference test set (never used for training)
reports/                    pipeline reports and metrics history
src/predict.py              inference
src/api/app.py              FastAPI micro-service
ui/streamlit_app.py         Streamlit interface
tests/                      data, models, registry, API and pipeline tests (27)
requirements*.txt           production API / interface / development
Dockerfile, .github/workflows/ci.yml (tests), .github/workflows/retrain.yml (retraining)
```
