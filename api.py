"""
FastAPI REST API — Serve recommendations from the trained hybrid model.

Run:
    uvicorn api:app --reload --port 8000

Endpoints:
    GET  /recommend/{user_id}?top_n=10
    GET  /health
    POST /feedback
"""

import pickle
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(
    title="Social Media Recommendation API",
    description="Hybrid CF + CB + KMeans recommendation engine",
    version="1.0.0",
)

MODEL_PATH = Path("data/model.pkl")
_model     = None


# ── Load model on startup ──────────────────────────────────────────────────────

@app.on_event("startup")
def load_model():
    global _model
    if MODEL_PATH.exists():
        with open(MODEL_PATH, "rb") as f:
            _model = pickle.load(f)
        print(f"[API] Model loaded from {MODEL_PATH}")
    else:
        print("[API] Warning: no model.pkl found. Run train.py first.")


# ── Schemas ────────────────────────────────────────────────────────────────────

class RecommendationItem(BaseModel):
    post_id:       int
    hybrid_score:  float
    cf_score:      float
    cb_score:      float
    cluster_score: float


class RecommendationResponse(BaseModel):
    user_id:         int
    top_n:           int
    recommendations: List[RecommendationItem]


class FeedbackPayload(BaseModel):
    user_id:     int
    post_id:     int
    interaction: str   # view | like | share | comment
    rating:      Optional[int] = None


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _model is not None}


@app.get("/recommend/{user_id}", response_model=RecommendationResponse)
def recommend(user_id: int, top_n: int = 10):
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run train.py first.")
    if top_n < 1 or top_n > 100:
        raise HTTPException(status_code=400, detail="top_n must be between 1 and 100.")

    try:
        recs = _model.recommend(user_id, top_n=top_n)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    items = [
        RecommendationItem(
            post_id=       int(row["post_id"]),
            hybrid_score=  round(float(row["hybrid_score"]),  4),
            cf_score=      round(float(row["cf_score"]),       4),
            cb_score=      round(float(row["cb_score"]),       4),
            cluster_score= round(float(row["cluster_score"]),  4),
        )
        for _, row in recs.iterrows()
    ]
    return RecommendationResponse(user_id=user_id, top_n=top_n, recommendations=items)


@app.post("/feedback", status_code=202)
def feedback(payload: FeedbackPayload):
    """
    Accept real-time feedback for future model retraining.
    In production this would write to a DB / Kafka topic.
    """
    print(f"[Feedback] user={payload.user_id} post={payload.post_id} "
          f"action={payload.interaction}")
    return {"status": "accepted", "message": "Feedback logged for retraining."}
