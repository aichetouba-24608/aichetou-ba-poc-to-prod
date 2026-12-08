# From POC to Prod: Stack Overflow tag prediction

**Author:** Aichetou Alioune Ba, EPF Montpellier

Predict the **main tag** of a Stack Overflow post from its **title** and serve the models as a micro-service.

## 1. POC definition

| Item | Choice |
|---|---|
| Business value | Suggest a tag automatically when a user writes a question, so posts reach the right experts faster |
| Data | `data/stackoverflow_posts.csv`: 9,999 rows (post_id, tag_name, tag_id, tag_position, title), 4,609 posts, 681 tags |
| Target | Main tag (`tag_position == 0`), restricted to the **25 tags with ≥ 30 posts** (3,465 posts) |
| Split | Stratified 70 / 15 / 15 (train / validation / test), seed 42 |
| Success criteria | Beat the majority-class baseline (14.6%) by a wide margin; top-3 accuracy ≥ 70% so the top-3 suggestions are useful in a UI |

## 2. Models

All model files carry the author's name.

| Model | Type | File |
|---|---|---|
| TF-IDF (word 1-2 grams + char 2-5 grams) + Logistic Regression | Machine learning | `models/aichetou_ba_ml_tfidf_logreg.joblib` |
| TextCNN (embeddings + 3 convolution widths + max-pooling), PyTorch, trained from scratch | Deep learning | `models/aichetou_ba_dl_textcnn.pt` |
| DistilBERT fine-tuning | Deep learning (optional) | `models/aichetou_ba_bert_distilbert/` (created by `--model bert`) |

## 3. Results (test set, 520 posts, 25 classes)

| Model | Accuracy | Macro F1 | Weighted F1 | Top-3 accuracy |
|---|---|---|---|---|
| Majority class (c#) | 0.146 | – | – | – |
| **ML: TF-IDF + LogReg** | **0.567** | **0.541** | **0.566** | **0.758** |
| DL: TextCNN | 0.465 | 0.399 | 0.450 | 0.660 |

Per-class reports are in `models/*_classification_report.txt`.

**Analysis**
- The linear TF-IDF model wins: with ~2,400 short titles, a CNN trained from scratch overfits (training loss → 0.15 while validation accuracy plateaus at ~46%). Character n-grams also help with rare words and spellings (`c#`, `.net`, `nsstring`).
- Many errors are between tags that genuinely overlap: `c#` / `.net` / `asp.net`, `iphone` / `objective-c`, `javascript` / `jquery`. A title often fits several of them, which is why top-3 accuracy (76%) is much higher than top-1.
- The ML model was refit on train + validation after choosing `C=10` on validation; the TextCNN uses validation for early stopping.
- A pre-trained model (DistilBERT) is the natural next step to close the gap for the deep learning approach.

## 4. Project structure

```
src/
  config.py                 paths, hyper-parameters, author name
  preprocessing/data.py     loading, cleaning, stratified splits
  models/ml_model.py        TF-IDF + Logistic Regression
  models/dl_model.py        TextCNN (PyTorch)
  models/bert_model.py      DistilBERT fine-tuning
  train.py                  training + evaluation CLI
  predict.py                inference CLI
  api/app.py                FastAPI micro-service
tests/                      unit tests (data, models, API)
models/                     trained models + metrics
Dockerfile, .github/workflows/ci.yml
```

## 5. How to run

```bash
pip install -r requirements.txt

# Train (writes model + metrics into models/)
python -m src.train --model ml
python -m src.train --model dl
python -m src.train --model bert     # needs internet (Hugging Face); GPU / Colab recommended

# Predict
python -m src.predict --model ml "How to parse JSON in python" "jquery click event not firing"

# Tests
pytest -q

# API
uvicorn src.api.app:app --port 8000
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"titles": ["NSString to int in objective-c"], "model": "ml", "k": 3}'

# Docker
docker build -t aichetou-ba-tag-predictor .
docker run -p 8000:8000 aichetou-ba-tag-predictor
```

## 6. Production practices applied

1. Code organised in modules instead of notebooks
2. Version control ready (`.gitignore`, CI workflow)
3. Single config file, fixed seeds, pinned dependencies → reproducible
4. Unit tests for data, models and API (`pytest`, 9 tests)
5. Automated tests on every push (GitHub Actions)
6. Model served as a micro-service (FastAPI) and containerised (Docker)
