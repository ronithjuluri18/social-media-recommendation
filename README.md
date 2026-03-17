# Social Media Recommendation System — Hybrid ML Engine

A production-style hybrid recommendation engine combining **Collaborative Filtering (SVD)**, **Content-Based Filtering**, and **KMeans User Segmentation** — with a FastAPI serving layer, MLflow experiment tracking, and A/B test evaluation framework.

Built by **Ronith Pradyumna Juluri** · [LinkedIn](https://linkedin.com/in/ronith-juluri)

---

## Results

| Metric | K=5 | K=10 | K=20 |
|---|---|---|---|
| Precision@K | 0.0031 | 0.0052 | 0.0042 |
| Recall@K | 0.0054 | 0.0139 | 0.0223 |
| NDCG@K | 0.0068 | 0.0111 | 0.0143 |

**A/B Test:** CF-Heavy (70/20/10) vs Hybrid (50/30/20) — p-value: 0.0437 ✓ Statistically Significant

---

## Screenshots

### Evaluation Metrics
![Evaluation Metrics](screenshots/01_evaluation_metrics.png)

### Score Breakdown per User
![Score Breakdown](screenshots/02_score_breakdown.png)

### Dataset Overview
![Dataset Overview](screenshots/03_dataset_overview.png)

### A/B Test Results
![AB Test](screenshots/04_ab_test.png)

### KMeans User Segmentation
![Cluster Sizes](screenshots/05_cluster_sizes.png)

---

## Architecture

```
User-Item Interactions
        |
        |---- Collaborative Filter  (TruncatedSVD)
        |         Matrix factorisation on rating matrix
        |
        |---- Content-Based Filter  (Cosine Similarity)
        |         User profile vector vs post feature vectors
        |
        +---- KMeans User Segmentation
                  Cluster-level popularity boost

CF x 0.50  +  CB x 0.30  +  Cluster x 0.20
        |
        v
   Ranked Top-N
        |
        v
   FastAPI  /recommend/{user_id}
```

---

## Quick Start

### 1 - Clone & install

```bash
git clone https://github.com/ronithjuluri18/social-media-recommendation.git
cd social-media-recommendation
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2 - Generate data & train

```bash
python train.py
```

### 3 - Serve recommendations

```bash
uvicorn api:app --reload --port 8000
```

Open http://localhost:8000/docs for interactive API docs.

### 4 - View MLflow experiments

```bash
mlflow ui
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Model load status |
| GET | /recommend/{user_id}?top_n=10 | Top-N recommendations |
| POST | /feedback | Log user interaction for retraining |

**Example response:**
```json
{
  "user_id": 42,
  "top_n": 5,
  "recommendations": [
    { "post_id": 631,  "hybrid_score": 0.5712, "cf_score": 0.6368, "cb_score": 0.3981, "cluster_score": 0.6667 },
    { "post_id": 1516, "hybrid_score": 0.5503, "cf_score": 0.7458, "cb_score": 0.5912, "cluster_score": 0.0000 }
  ]
}
```

---

## Project Structure

```
social-media-recommendation/
├── train.py                  <- Train model + MLflow logging
├── api.py                    <- FastAPI serving layer
├── src/
│   ├── data_utils.py         <- Synthetic data generation + feature engineering
│   ├── recommender.py        <- CF + CB + KMeans hybrid engine
│   └── evaluation.py         <- Precision@K, Recall@K, NDCG@K, A/B test
├── screenshots/              <- Result charts
├── data/                     <- Generated CSVs + model artifacts (gitignored)
├── Dockerfile
├── requirements.txt
└── .gitignore
```

---

## Tech Stack

- **scikit-learn** - TruncatedSVD, KMeans, cosine similarity, MinMaxScaler
- **FastAPI + Uvicorn** - REST API serving layer
- **MLflow** - Experiment tracking, metric logging, artifact storage
- **Pandas / NumPy** - Feature engineering, data wrangling
- **SciPy** - A/B test statistical significance (t-test)
- **Matplotlib** - Result visualisations
- **Docker** - Containerized deployment

---

## License

MIT
