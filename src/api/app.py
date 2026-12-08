"""Serve the models as a micro-service.

Run:  uvicorn src.api.app:app --host 0.0.0.0 --port 8000
Docs: http://localhost:8000/docs
"""
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src import config
from src.predict import predict_tags

app = FastAPI(title="Stack Overflow tag predictor", version="1.0.0",
              description=f"POC to Prod project by {config.AUTHOR}")


class PredictRequest(BaseModel):
    titles: list[str] = Field(..., min_length=1, max_length=100)
    model: Literal["ml", "dl", "bert"] = "ml"
    k: int = Field(3, ge=1, le=10)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(req: PredictRequest):
    if any(not t.strip() for t in req.titles):
        raise HTTPException(status_code=422, detail="Titles must not be empty")
    try:
        return {"model": req.model, "results": predict_tags(req.titles, req.model, req.k)}
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail=f"Model '{req.model}' is not trained yet")
