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

## 7. Project structure

```
data/                       CSV files (old + new data are combined)
models/                     model versions + registry.json + test reports
src/config.py               paths and hyper-parameters
src/registry.py             model versions (list, register, resolve)
src/preprocessing/data.py   loading, cleaning, stratified splits
src/models/                 ml_model, dl_model (PyTorch), dl_onnx (production), bert_model, text_vocab
src/train.py                train + evaluate + register a new version
src/predict.py              inference
src/api/app.py              FastAPI micro-service
ui/streamlit_app.py         Streamlit interface
tests/                      data, models, registry and API tests (20)
requirements*.txt           production API / interface / development
Dockerfile, .github/workflows/ci.yml
```
