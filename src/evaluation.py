"""
Evaluation — Precision@K, Recall@K, NDCG@K, and A/B test simulation.
"""

import numpy as np
import pandas as pd
from typing import List, Dict
from sklearn.model_selection import train_test_split


# ── Train / Test Split ─────────────────────────────────────────────────────────

def temporal_split(interactions: pd.DataFrame,
                   test_ratio: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split interactions by timestamp so test set is always chronologically later.
    Falls back to random split if timestamp column is missing.
    """
    if "timestamp" in interactions.columns:
        interactions = interactions.sort_values("timestamp")
        split_idx    = int(len(interactions) * (1 - test_ratio))
        return interactions.iloc[:split_idx], interactions.iloc[split_idx:]
    return train_test_split(interactions, test_size=test_ratio, random_state=42)


# ── Ranking Metrics ────────────────────────────────────────────────────────────

def precision_at_k(recommended: List[int], relevant: List[int], k: int) -> float:
    """Fraction of top-K recommendations that are relevant."""
    top_k = set(recommended[:k])
    rel   = set(relevant)
    return len(top_k & rel) / k if k > 0 else 0.0


def recall_at_k(recommended: List[int], relevant: List[int], k: int) -> float:
    """Fraction of relevant items that appear in top-K."""
    top_k = set(recommended[:k])
    rel   = set(relevant)
    return len(top_k & rel) / len(rel) if rel else 0.0


def dcg_at_k(recommended: List[int], relevant: List[int], k: int) -> float:
    """Discounted Cumulative Gain @ K."""
    rel_set = set(relevant)
    dcg     = 0.0
    for i, item in enumerate(recommended[:k], start=1):
        if item in rel_set:
            dcg += 1.0 / np.log2(i + 1)
    return dcg


def ndcg_at_k(recommended: List[int], relevant: List[int], k: int) -> float:
    """Normalised DCG @ K (ideal DCG = all relevant items at top)."""
    ideal = dcg_at_k(relevant, relevant, k)
    if ideal == 0:
        return 0.0
    return dcg_at_k(recommended, relevant, k) / ideal


# ── Batch Evaluation ──────────────────────────────────────────────────────────

def evaluate_model(recommender,
                   test_interactions: pd.DataFrame,
                   k_values: List[int] = [5, 10, 20],
                   min_interactions: int = 3,
                   max_users: int = 200) -> pd.DataFrame:
    """
    Evaluate a recommender model over a sample of test users.

    Args:
        recommender         : Fitted HybridRecommender instance
        test_interactions   : Hold-out interaction DataFrame
        k_values            : List of K values for metrics
        min_interactions    : Skip users with fewer test interactions
        max_users           : Cap evaluation users for speed

    Returns:
        DataFrame of per-K metrics (precision, recall, ndcg)
    """
    test_users = (
        test_interactions.groupby("user_id")
        .filter(lambda x: len(x) >= min_interactions)["user_id"]
        .unique()
    )

    # Sample for speed
    rng = np.random.default_rng(42)
    if len(test_users) > max_users:
        test_users = rng.choice(test_users, max_users, replace=False)

    results: Dict[int, Dict[str, List[float]]] = {
        k: {"precision": [], "recall": [], "ndcg": []} for k in k_values
    }

    for user_id in test_users:
        relevant = (
            test_interactions[
                (test_interactions["user_id"] == user_id) &
                (test_interactions["rating"] >= 2)           # like / share / comment
            ]["post_id"].tolist()
        )
        if not relevant:
            continue

        try:
            recs = recommender.recommend(user_id, top_n=max(k_values))
            recommended = recs["post_id"].tolist()
        except Exception:
            continue

        for k in k_values:
            results[k]["precision"].append(precision_at_k(recommended, relevant, k))
            results[k]["recall"].append(   recall_at_k(   recommended, relevant, k))
            results[k]["ndcg"].append(     ndcg_at_k(     recommended, relevant, k))

    rows = []
    for k in k_values:
        rows.append({
            "K":           k,
            "Precision@K": np.mean(results[k]["precision"]),
            "Recall@K":    np.mean(results[k]["recall"]),
            "NDCG@K":      np.mean(results[k]["ndcg"]),
            "n_users":     len(results[k]["precision"]),
        })

    return pd.DataFrame(rows).set_index("K").round(4)


# ── A/B Test Simulation ───────────────────────────────────────────────────────

def simulate_ab_test(recommender_a,
                     recommender_b,
                     test_interactions: pd.DataFrame,
                     k: int = 10,
                     n_users: int = 100,
                     label_a: str = "Model A",
                     label_b: str = "Model B") -> pd.DataFrame:
    """
    Simulate an A/B test: randomly assign users to model A or B,
    evaluate CTR proxy (Precision@K), and report results.
    """
    users  = test_interactions["user_id"].unique()
    rng    = np.random.default_rng(42)
    sample = rng.choice(users, min(n_users, len(users)), replace=False)

    group_a = sample[:len(sample) // 2]
    group_b = sample[len(sample) // 2:]

    def eval_group(model, group):
        scores = []
        for uid in group:
            relevant = test_interactions[
                (test_interactions["user_id"] == uid) &
                (test_interactions["rating"] >= 2)
            ]["post_id"].tolist()
            if not relevant:
                continue
            try:
                recs  = model.recommend(uid, top_n=k)
                score = precision_at_k(recs["post_id"].tolist(), relevant, k)
                scores.append(score)
            except Exception:
                continue
        return scores

    scores_a = eval_group(recommender_a, group_a)
    scores_b = eval_group(recommender_b, group_b)

    # Simple t-test significance
    from scipy import stats
    t_stat, p_val = stats.ttest_ind(scores_a, scores_b)

    return pd.DataFrame({
        "Model":        [label_a, label_b],
        f"Precision@{k}": [np.mean(scores_a), np.mean(scores_b)],
        "Std":          [np.std(scores_a),  np.std(scores_b)],
        "n_users":      [len(scores_a),     len(scores_b)],
        "p_value":      [p_val, p_val],
        "significant":  [p_val < 0.05, p_val < 0.05],
    })
