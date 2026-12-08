"""Shared helpers: data loading, preprocessing, models, metrics.

Everything random uses SEED so that results are reproducible.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "bank-additional-full.csv"
SEED = 42
TEST_SIZE = 0.20


def results_dir(quick: bool) -> Path:
    d = ROOT / "results" / ("quick" if quick else "full")
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_raw() -> pd.DataFrame:
    return pd.read_csv(DATA_FILE, sep=";")


def load_xy(drop_duration: bool = True):
    """Return features X (DataFrame) and binary target y (1 = subscribed)."""
    df = load_raw()
    y = (df["y"] == "yes").astype(int)
    X = df.drop(columns=["y"])
    # pdays == 999 means "never contacted before": make that explicit.
    X["pdays_contacted"] = (X["pdays"] != 999).astype(int)
    X["pdays"] = X["pdays"].where(X["pdays"] != 999, 0)
    if drop_duration:
        # Call length is only known after the call ends -> leakage.
        X = X.drop(columns=["duration"])
    return X, y


def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    cat = X.select_dtypes(include=["object", "string"]).columns.tolist()
    num = [c for c in X.columns if c not in cat]
    return ColumnTransformer(
        [
            ("num", StandardScaler(), num),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
        ]
    )


def model_specs():
    """name -> (estimator, hyper-parameter search space)."""
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=3000),
            {"C": loguniform(1e-3, 1e2), "class_weight": [None, "balanced"]},
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=SEED, n_jobs=1),
            {
                "n_estimators": randint(150, 400),
                "max_depth": [6, 10, 14, None],
                "min_samples_leaf": randint(1, 30),
                "max_features": ["sqrt", 0.3],
                "class_weight": [None, "balanced_subsample"],
            },
        ),
        "Gradient Boosting": (
            HistGradientBoostingClassifier(
                random_state=SEED, early_stopping=True, n_iter_no_change=15
            ),
            {
                "learning_rate": loguniform(0.02, 0.2),
                "max_iter": randint(100, 500),
                "max_leaf_nodes": randint(8, 64),
                "min_samples_leaf": randint(20, 200),
                "l2_regularization": loguniform(1e-3, 10),
            },
        ),
        "Neural Network (MLP)": (
            MLPClassifier(
                random_state=SEED, early_stopping=True, max_iter=200, n_iter_no_change=10
            ),
            {
                "hidden_layer_sizes": [(32,), (64,), (64, 32)],
                "alpha": loguniform(1e-5, 1e-1),
                "learning_rate_init": loguniform(1e-4, 1e-2),
            },
        ),
    }


def build_pipeline(X: pd.DataFrame, estimator) -> Pipeline:
    return Pipeline([("prep", make_preprocessor(X)), ("model", estimator)])


def top_fraction_stats(y_true, scores, frac=0.10):
    """Lift, precision and share of all buyers captured in the top `frac` of calls."""
    y_true = np.asarray(y_true)
    n_top = max(1, int(round(len(y_true) * frac)))
    order = np.argsort(-np.asarray(scores), kind="stable")[:n_top]
    hits = y_true[order].sum()
    precision = hits / n_top
    base_rate = y_true.mean()
    return {
        f"precision@{int(frac*100)}%": precision,
        f"lift@{int(frac*100)}%": precision / base_rate,
        f"capture@{int(frac*100)}%": hits / y_true.sum(),
    }


def evaluate(y_true, scores):
    out = {
        "AUC": roc_auc_score(y_true, scores),
        "PR-AUC": average_precision_score(y_true, scores),
    }
    out.update(top_fraction_stats(y_true, scores, 0.10))
    return out


def bootstrap_auc_ci(y_true, scores, n_boot=500, seed=SEED):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if y_true[idx].min() == y_true[idx].max():
            continue
        vals.append(roc_auc_score(y_true[idx], scores[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def split_data(X, y, quick: bool = False):
    """Stratified 80/20 split. The quick configuration trains on a 30% subsample."""
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED
    )
    if quick:
        X_tr, _, y_tr, _ = train_test_split(
            X_tr, y_tr, train_size=0.3, stratify=y_tr, random_state=SEED
        )
    return X_tr, X_te, y_tr, y_te


def estimator_with_params(name: str, params: dict):
    est, _ = model_specs()[name]
    if "hidden_layer_sizes" in params:
        params = dict(params)
        params["hidden_layer_sizes"] = tuple(params["hidden_layer_sizes"])
    return est.set_params(**params)
