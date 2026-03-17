"""
Hybrid Recommendation Engine
─────────────────────────────
Combines three strategies:
  1. Collaborative Filtering  — SVD on user-item rating matrix
  2. Content-Based Filtering  — cosine similarity on post features
  3. User Segmentation        — KMeans clustering to group similar users
                                and boost recommendations from peer activity

Final score = α·CF_score + β·CB_score + γ·cluster_boost
"""

import numpy as np
import pandas as pd
from typing import Optional
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
import warnings
warnings.filterwarnings("ignore")

SEED = 42


# ── 1. Collaborative Filtering (SVD) ──────────────────────────────────────────

class CollaborativeFilter:
    """
    Matrix Factorisation via TruncatedSVD on the user-item rating matrix.
    Predicts unseen ratings and retrieves top-N posts for a user.
    """

    def __init__(self, n_components: int = 50):
        self.n_components = n_components
        self.svd          = TruncatedSVD(n_components=n_components, random_state=SEED)
        self.user_factors : Optional[np.ndarray] = None
        self.item_factors : Optional[np.ndarray] = None
        self.user_index   : Optional[pd.Index]   = None
        self.item_index   : Optional[pd.Index]   = None

    def fit(self, user_item_matrix: pd.DataFrame) -> "CollaborativeFilter":
        self.user_index  = user_item_matrix.index
        self.item_index  = user_item_matrix.columns
        matrix           = user_item_matrix.values.astype(float)

        self.user_factors = self.svd.fit_transform(matrix)          # (users, k)
        self.item_factors = self.svd.components_.T                   # (items, k)
        return self

    def predict_scores(self, user_id: int) -> pd.Series:
        """Return predicted rating for all items for a given user."""
        if user_id not in self.user_index:
            raise ValueError(f"user_id {user_id} not found in training data.")
        u_idx  = list(self.user_index).index(user_id)
        scores = self.user_factors[u_idx] @ self.item_factors.T
        return pd.Series(scores, index=self.item_index)

    def recommend(self, user_id: int, top_n: int = 10,
                  exclude_seen: Optional[pd.Series] = None) -> pd.Series:
        scores = self.predict_scores(user_id)
        if exclude_seen is not None:
            seen = exclude_seen[exclude_seen > 0].index
            scores = scores.drop(seen, errors="ignore")
        return scores.nlargest(top_n)


# ── 2. Content-Based Filtering ────────────────────────────────────────────────

class ContentBasedFilter:
    """
    Cosine similarity between a user's interaction history (weighted average
    of post feature vectors) and all posts in the catalogue.
    """

    def __init__(self):
        self.post_features: Optional[np.ndarray] = None
        self.post_ids:      Optional[np.ndarray] = None

    def fit(self, content_features: pd.DataFrame) -> "ContentBasedFilter":
        self.post_ids      = content_features["post_id"].values
        feature_matrix     = content_features.drop(columns=["post_id"]).values.astype(float)
        self.post_features = normalize(feature_matrix)              # unit vectors
        return self

    def _user_profile(self, interactions: pd.DataFrame,
                       content_features: pd.DataFrame) -> np.ndarray:
        """
        Build a user profile vector = weighted average of interacted post vectors.
        Weight = interaction rating.
        """
        feature_lookup = content_features.set_index("post_id")
        weights, vecs  = [], []
        for _, row in interactions.iterrows():
            pid = row["post_id"]
            if pid in feature_lookup.index:
                vecs.append(feature_lookup.loc[pid].values.astype(float))
                weights.append(row.get("rating", 1))

        if not vecs:
            return np.zeros(self.post_features.shape[1])

        weights = np.array(weights, dtype=float)
        weights /= weights.sum()
        profile = np.average(vecs, axis=0, weights=weights)
        return normalize(profile.reshape(1, -1))[0]

    def recommend(self, user_interactions: pd.DataFrame,
                  content_features: pd.DataFrame,
                  top_n: int = 10,
                  exclude_seen: bool = True) -> pd.Series:
        profile = self._user_profile(user_interactions, content_features)
        sims    = cosine_similarity(profile.reshape(1, -1), self.post_features)[0]
        scores  = pd.Series(sims, index=self.post_ids)

        if exclude_seen:
            seen = user_interactions["post_id"].values
            scores = scores.drop(seen, errors="ignore")

        return scores.nlargest(top_n)


# ── 3. KMeans User Segmentation ───────────────────────────────────────────────

class UserSegmenter:
    """
    KMeans clustering on user feature vectors.
    Provides cluster-level post popularity boosts.
    """

    def __init__(self, n_clusters: int = 8):
        self.n_clusters   = n_clusters
        self.kmeans       = KMeans(n_clusters=n_clusters, random_state=SEED, n_init=10)
        self.user_labels: Optional[np.ndarray] = None
        self.user_ids:    Optional[np.ndarray] = None

    def fit(self, user_features: pd.DataFrame) -> "UserSegmenter":
        self.user_ids    = user_features["user_id"].values
        feature_matrix   = user_features.drop(columns=["user_id"]).values.astype(float)
        self.user_labels = self.kmeans.fit_predict(feature_matrix)
        return self

    def get_cluster(self, user_id: int) -> int:
        idx = list(self.user_ids).index(user_id)
        return int(self.user_labels[idx])

    def cluster_popular_posts(self, user_id: int,
                               interactions: pd.DataFrame,
                               top_n: int = 20) -> pd.Series:
        """Return posts most popular among users in the same cluster."""
        cluster = self.get_cluster(user_id)
        peer_ids = self.user_ids[self.user_labels == cluster]

        peer_interactions = interactions[interactions["user_id"].isin(peer_ids)]
        popular = (
            peer_interactions
            .groupby("post_id")["rating"]
            .mean()
            .nlargest(top_n)
        )
        # Normalise to 0-1
        if popular.max() > 0:
            popular = popular / popular.max()
        return popular


# ── 4. Hybrid Engine ──────────────────────────────────────────────────────────

class HybridRecommender:
    """
    Blends CF, CB, and cluster-boost scores into a single ranked list.
    Default weights: CF=0.5, CB=0.3, Cluster=0.2
    """

    def __init__(self, alpha: float = 0.50,
                       beta:  float = 0.30,
                       gamma: float = 0.20):
        assert abs(alpha + beta + gamma - 1.0) < 1e-6, "Weights must sum to 1"
        self.alpha = alpha
        self.beta  = beta
        self.gamma = gamma

        self.cf        = CollaborativeFilter()
        self.cb        = ContentBasedFilter()
        self.segmenter = UserSegmenter()

        self._is_fit   = False

    def fit(self, user_item_matrix: pd.DataFrame,
             content_features: pd.DataFrame,
             user_features:   pd.DataFrame,
             interactions:    pd.DataFrame) -> "HybridRecommender":

        print("[Hybrid] Training Collaborative Filter (SVD)…")
        self.cf.fit(user_item_matrix)

        print("[Hybrid] Fitting Content-Based Filter…")
        self.cb.fit(content_features)

        print("[Hybrid] Clustering users (KMeans)…")
        self.segmenter.fit(user_features)

        self._interactions     = interactions
        self._content_features = content_features
        self._is_fit           = True
        print("[Hybrid] Training complete.")
        return self

    def recommend(self, user_id: int, top_n: int = 10) -> pd.DataFrame:
        """
        Return top-N recommendations for a user.
        Output DataFrame: post_id, cf_score, cb_score, cluster_score, hybrid_score.
        """
        assert self._is_fit, "Call fit() before recommend()"

        user_hist = self._interactions[self._interactions["user_id"] == user_id]

        # ── CF scores ─────────────────────────────────────────────
        cf_scores = self.cf.recommend(user_id, top_n=200, exclude_seen=user_hist.set_index("post_id")["rating"] if len(user_hist) else None)
        cf_scores = (cf_scores - cf_scores.min()) / (cf_scores.max() - cf_scores.min() + 1e-9)

        # ── CB scores ─────────────────────────────────────────────
        cb_scores = self.cb.recommend(user_hist, self._content_features, top_n=200)
        cb_scores = (cb_scores - cb_scores.min()) / (cb_scores.max() - cb_scores.min() + 1e-9)

        # ── Cluster boost ─────────────────────────────────────────
        cluster_scores = self.segmenter.cluster_popular_posts(user_id, self._interactions, top_n=200)

        # ── Combine on union of candidate posts ───────────────────
        all_posts = cf_scores.index.union(cb_scores.index).union(cluster_scores.index)
        df = pd.DataFrame(index=all_posts)
        df["cf_score"]      = cf_scores.reindex(all_posts, fill_value=0)
        df["cb_score"]      = cb_scores.reindex(all_posts, fill_value=0)
        df["cluster_score"] = cluster_scores.reindex(all_posts, fill_value=0)

        df["hybrid_score"] = (
            self.alpha * df["cf_score"] +
            self.beta  * df["cb_score"] +
            self.gamma * df["cluster_score"]
        )

        df.index.name = "post_id"
        return df.nlargest(top_n, "hybrid_score").reset_index()
