"""
Data utilities — synthetic dataset generation and preprocessing
for the hybrid recommendation engine.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import LabelEncoder, MinMaxScaler


# ── Reproducibility ────────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)


# ── Synthetic Dataset Generation ───────────────────────────────────────────────

CATEGORIES  = ["tech", "sports", "music", "food", "travel", "fashion", "gaming", "news"]
N_USERS     = 500
N_POSTS     = 2_000
N_INTERACTIONS = 15_000


def generate_users(n: int = N_USERS) -> pd.DataFrame:
    """Generate synthetic user profiles."""
    users = pd.DataFrame({
        "user_id":       range(n),
        "age":           np.random.randint(18, 55, n),
        "gender":        np.random.choice(["M", "F", "NB"], n),
        "primary_interest": np.random.choice(CATEGORIES, n),
        "activity_score":   np.random.uniform(0, 1, n).round(3),
        "account_age_days": np.random.randint(30, 1500, n),
    })
    return users


def generate_posts(n: int = N_POSTS) -> pd.DataFrame:
    """Generate synthetic post/content items."""
    posts = pd.DataFrame({
        "post_id":    range(n),
        "category":   np.random.choice(CATEGORIES, n),
        "likes":      np.random.randint(0, 10_000, n),
        "shares":     np.random.randint(0, 2_000, n),
        "comments":   np.random.randint(0, 500, n),
        "media_type": np.random.choice(["image", "video", "text", "reel"], n),
        "length_sec": np.random.randint(5, 300, n),
    })
    # Engagement score (0–1)
    posts["engagement"] = (
        (posts["likes"]    / posts["likes"].max()    * 0.5) +
        (posts["shares"]   / posts["shares"].max()   * 0.3) +
        (posts["comments"] / posts["comments"].max() * 0.2)
    ).round(4)
    return posts


def generate_interactions(users: pd.DataFrame, posts: pd.DataFrame,
                           n: int = N_INTERACTIONS) -> pd.DataFrame:
    """
    Generate synthetic user–post interactions.
    Users are biased toward their primary interest category.
    """
    rows = []
    for _ in range(n):
        user = users.sample(1).iloc[0]
        # 60% chance user interacts with their preferred category
        if np.random.rand() < 0.6:
            cat_posts = posts[posts["category"] == user["primary_interest"]]
            post = cat_posts.sample(1).iloc[0] if len(cat_posts) else posts.sample(1).iloc[0]
        else:
            post = posts.sample(1).iloc[0]

        rows.append({
            "user_id":     user["user_id"],
            "post_id":     post["post_id"],
            "interaction": np.random.choice(
                ["view", "like", "share", "comment"],
                p=[0.55, 0.25, 0.12, 0.08]
            ),
            "watch_pct":   round(np.random.uniform(0.1, 1.0), 2),
            "timestamp":   pd.Timestamp("2024-01-01") + pd.Timedelta(
                seconds=int(np.random.uniform(0, 365 * 24 * 3600))
            ),
        })

    df = pd.DataFrame(rows)

    # Implicit rating: view=1, like=2, share=3, comment=4
    rating_map = {"view": 1, "like": 2, "share": 3, "comment": 4}
    df["rating"] = df["interaction"].map(rating_map)
    return df


# ── Feature Engineering ────────────────────────────────────────────────────────

def build_user_item_matrix(interactions: pd.DataFrame) -> pd.DataFrame:
    """
    Build a user × post rating matrix for collaborative filtering.
    Missing values filled with 0 (implicit feedback).
    """
    matrix = interactions.pivot_table(
        index="user_id", columns="post_id", values="rating", fill_value=0
    )
    return matrix


def build_content_features(posts: pd.DataFrame) -> pd.DataFrame:
    """
    Encode post features for content-based filtering.
    Returns normalised feature matrix.
    """
    df = posts.copy()

    # Encode categoricals
    le_cat   = LabelEncoder()
    le_media = LabelEncoder()
    df["category_enc"]   = le_cat.fit_transform(df["category"])
    df["media_type_enc"] = le_media.fit_transform(df["media_type"])

    feature_cols = ["category_enc", "media_type_enc", "engagement",
                    "likes", "shares", "comments", "length_sec"]

    scaler = MinMaxScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols])
    return df[["post_id"] + feature_cols]


def build_user_features(users: pd.DataFrame) -> pd.DataFrame:
    """Encode and normalise user profile features."""
    df = users.copy()
    le_gender   = LabelEncoder()
    le_interest = LabelEncoder()
    df["gender_enc"]   = le_gender.fit_transform(df["gender"])
    df["interest_enc"] = le_interest.fit_transform(df["primary_interest"])

    feature_cols = ["age", "gender_enc", "interest_enc",
                    "activity_score", "account_age_days"]
    scaler = MinMaxScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols])
    return df[["user_id"] + feature_cols]


# ── Save / Load helpers ────────────────────────────────────────────────────────

def generate_and_save() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate full synthetic dataset and persist to data/."""
    print("[Data] Generating synthetic dataset…")
    users        = generate_users()
    posts        = generate_posts()
    interactions = generate_interactions(users, posts)

    users.to_csv(DATA_DIR / "users.csv",        index=False)
    posts.to_csv(DATA_DIR / "posts.csv",         index=False)
    interactions.to_csv(DATA_DIR / "interactions.csv", index=False)

    print(f"[Data] Users: {len(users):,}  Posts: {len(posts):,}  "
          f"Interactions: {len(interactions):,}")
    print(f"[Data] Saved to {DATA_DIR}/")
    return users, posts, interactions


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load data from disk, generating it first if not present."""
    if not (DATA_DIR / "interactions.csv").exists():
        return generate_and_save()
    users        = pd.read_csv(DATA_DIR / "users.csv")
    posts        = pd.read_csv(DATA_DIR / "posts.csv")
    interactions = pd.read_csv(DATA_DIR / "interactions.csv")
    return users, posts, interactions


if __name__ == "__main__":
    generate_and_save()
