"""
train.py — Train the hybrid recommender and log results to MLflow.

Usage:
    python train.py
    python train.py --alpha 0.6 --beta 0.2 --gamma 0.2
"""

import argparse
import mlflow
import mlflow.sklearn
import pandas as pd

from src.data_utils   import load_data, build_user_item_matrix, build_content_features, build_user_features
from src.recommender  import HybridRecommender
from src.evaluation   import temporal_split, evaluate_model


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--alpha",  type=float, default=0.50, help="CF weight")
    p.add_argument("--beta",   type=float, default=0.30, help="CB weight")
    p.add_argument("--gamma",  type=float, default=0.20, help="Cluster weight")
    p.add_argument("--top_n",  type=int,   default=10,   help="Recommendations per user")
    return p.parse_args()


def main():
    args = parse_args()

    # ── Load data ──────────────────────────────────────────────────────────────
    users, posts, interactions = load_data()
    train_int, test_int        = temporal_split(interactions)

    print(f"Train interactions: {len(train_int):,}  |  Test: {len(test_int):,}")

    # ── Build feature matrices ─────────────────────────────────────────────────
    user_item_matrix = build_user_item_matrix(train_int)
    content_features = build_content_features(posts)
    user_features    = build_user_features(users)

    # ── MLflow experiment ──────────────────────────────────────────────────────
    mlflow.set_experiment("hybrid-recommender")

    with mlflow.start_run():
        # Log hyper-parameters
        mlflow.log_params({
            "alpha":  args.alpha,
            "beta":   args.beta,
            "gamma":  args.gamma,
            "top_n":  args.top_n,
            "n_users_train": train_int["user_id"].nunique(),
            "n_items_train": train_int["post_id"].nunique(),
        })

        # ── Train ──────────────────────────────────────────────────────────────
        model = HybridRecommender(alpha=args.alpha, beta=args.beta, gamma=args.gamma)
        model.fit(user_item_matrix, content_features, user_features, train_int)

        # ── Evaluate ───────────────────────────────────────────────────────────
        print("\nEvaluating…")
        metrics_df = evaluate_model(model, test_int, k_values=[5, 10, 20])
        print("\n" + metrics_df.to_string())

        # Log metrics for k=10 (primary)
        row10 = metrics_df.loc[10]
        mlflow.log_metrics({
            "precision_at_10": row10["Precision@K"],
            "recall_at_10":    row10["Recall@K"],
            "ndcg_at_10":      row10["NDCG@K"],
        })

        # Log full metrics table as artifact
        metrics_df.to_csv("data/eval_metrics.csv")
        mlflow.log_artifact("data/eval_metrics.csv")

        print(f"\nRun logged to MLflow.")
        print(f"  Precision@10 : {row10['Precision@K']:.4f}")
        print(f"  Recall@10    : {row10['Recall@K']:.4f}")
        print(f"  NDCG@10      : {row10['NDCG@K']:.4f}")


if __name__ == "__main__":
    main()
