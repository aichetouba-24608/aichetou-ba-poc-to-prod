"""Serve the models as a micro-service.

Run locally:  uvicorn src.api.app:app --port 8000
Docs:         http://localhost:8000/docs

Endpoints
    GET  /health           is the service up?
    GET  /models           list of every model version, with its metrics
    POST /predict          predict tags for one or several titles (JSON)
    POST /predict/file     batch prediction on a CSV file with a 'title' column
"""
import io

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src import config, registry
from src.predict import predict_tags

app = FastAPI(title="Stack Overflow tag predictor", version="2.0.0",
              description=f"POC to Prod project by {config.AUTHOR}")


class PredictRequest(BaseModel):
    titles: list[str] = Field(..., min_length=1, max_length=100,
                              examples=[["How to parse JSON in python"]])
    model: str = Field("ml", description="'ml', 'dl' (latest version) or a version id such as 'ml-v1'")
    k: int = Field(3, ge=1, le=10)
    threshold: float = Field(config.CONFIDENCE_THRESHOLD, ge=0, le=1,
                             description="Below this probability the prediction is flagged as uncertain")


@app.get("/")
def root():
    return {"message": "Stack Overflow tag predictor", "docs": "/docs", "models": "/models"}


@app.get("/health")
def health():
    return {"status": "ok", "n_models": len(registry.list_models())}


@app.get("/models")
def models():
    return registry.list_models()


@app.post("/predict")
def predict(req: PredictRequest):
    if any(not t.strip() for t in req.titles):
        raise HTTPException(status_code=422, detail="Titles must not be empty")
    try:
        used, results = predict_tags(req.titles, req.model, req.k, req.threshold)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Unknown model '{req.model}'. See GET /models")
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail=f"Model file for '{req.model}' is missing")
    return {"model": used, "results": results}


@app.post("/predict/file")
async def predict_file(file: UploadFile = File(..., description="CSV file with a 'title' column"),
                       model: str = Form("ml"), k: int = Form(3),
                       threshold: float = Form(config.CONFIDENCE_THRESHOLD)):
    """Batch prediction: upload a CSV, get back the same CSV with predicted tags added."""
    try:
        df = pd.read_csv(io.BytesIO(await file.read()))
    except Exception:
        raise HTTPException(status_code=400, detail="The file is not a valid CSV")
    if "title" not in df.columns:
        raise HTTPException(status_code=400, detail="The CSV must contain a 'title' column")
    df = df.dropna(subset=["title"])
    if df.empty or len(df) > 5000:
        raise HTTPException(status_code=400, detail="The CSV must contain between 1 and 5000 titles")
    try:
        used, results = predict_tags(df["title"].astype(str).tolist(), model, k, threshold)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Unknown model '{model}'. See GET /models")
    df["predicted_tag"] = [r["predicted_tag"] or "uncertain" for r in results]
    df["probability"] = [r["predictions"][0]["probability"] for r in results]
    df["confident"] = [r["confident"] for r in results]
    df[f"top{k}_tags"] = ["|".join(p["tag"] for p in r["predictions"]) for r in results]
    df["model"] = used
    return StreamingResponse(io.StringIO(df.to_csv(index=False)), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=predictions.csv"})
