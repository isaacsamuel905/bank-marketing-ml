"""Step 3: tune and compare models, then evaluate once on the held-out test set.

Split: 80% train / 20% test, stratified, SEED fixed.
Tuning: RandomizedSearchCV with stratified 5-fold CV on the training part only,
scored by ROC AUC. The test set is touched once, after tuning.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve  # noqa: E402
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import (  # noqa: E402
    SEED, TEST_SIZE, bootstrap_auc_ci, build_pipeline, evaluate, load_xy,
    model_specs, results_dir, split_data,
)

COLORS = {
    "Logistic Regression": "#5E746B",
    "Random Forest": "#2F6F9F",
    "Gradient Boosting": "#1F7A5C",
    "Neural Network (MLP)": "#C4553B",
}


def main(quick: bool) -> None:
    out = results_dir(quick)
    n_iter, n_folds = (3, 3) if quick else (25, 5)

    X, y = load_xy(drop_duration=True)
    X_tr, X_te, y_tr, y_te = split_data(X, y, quick)
    print(f"train={len(X_tr)} test={len(X_te)} yes-rate train={y_tr.mean():.3f} test={y_te.mean():.3f}")

    rows, best_params, test_scores = [], {}, {}

    # Reference point: always predict the base rate (AUC = 0.5 by construction)
    dummy = build_pipeline(X_tr, DummyClassifier(strategy="prior")).fit(X_tr, y_tr)
    s = dummy.predict_proba(X_te)[:, 1]
    rows.append({"Model": "Always predict base rate", **evaluate(y_te, s), "CV AUC": np.nan,
                 "AUC 95% CI": "-", "Tuning time (s)": 0.0})

    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    for name, (est, space) in model_specs().items():
        t0 = time.time()
        search = RandomizedSearchCV(
            build_pipeline(X_tr, est),
            {f"model__{k}": v for k, v in space.items()},
            n_iter=n_iter, scoring="roc_auc", cv=cv, random_state=SEED,
            n_jobs=-1, refit=True,
        )
        search.fit(X_tr, y_tr)
        elapsed = time.time() - t0
        s = search.predict_proba(X_te)[:, 1]
        test_scores[name] = s
        lo, hi = bootstrap_auc_ci(y_te, s)
        rows.append({"Model": name, **evaluate(y_te, s), "CV AUC": search.best_score_,
                     "AUC 95% CI": f"{lo:.3f}-{hi:.3f}", "Tuning time (s)": elapsed})
        best_params[name] = {k.replace("model__", ""): (v if not isinstance(v, (np.generic,)) else v.item())
                             for k, v in search.best_params_.items()}
        print(f"{name}: CV AUC={search.best_score_:.4f} test AUC={rows[-1]['AUC']:.4f} ({elapsed:.0f}s)")

    res = pd.DataFrame(rows)
    res.to_csv(out / "metrics.csv", index=False, float_format="%.4f")
    (out / "best_params.json").write_text(json.dumps(best_params, indent=2, default=str))
    pd.DataFrame(test_scores).assign(y_true=y_te.values).to_csv(
        out / "test_predictions.csv", index=False, float_format="%.6f")

    # ROC and PR curves
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, s in test_scores.items():
        fpr, tpr, _ = roc_curve(y_te, s)
        ax[0].plot(fpr, tpr, color=COLORS[name], label=f"{name} (AUC {roc_auc_score(y_te, s):.3f})")
        prec, rec, _ = precision_recall_curve(y_te, s)
        ax[1].plot(rec, prec, color=COLORS[name], label=name)
    ax[0].plot([0, 1], [0, 1], "--", color="#aaaaaa")
    ax[0].set_title("ROC curves (test set)")
    ax[0].set_xlabel("False positive rate")
    ax[0].set_ylabel("True positive rate")
    ax[0].legend(loc="lower right", fontsize=8)
    ax[1].set_xlabel("Recall")
    ax[1].set_ylabel("Precision")
    ax[1].legend(loc="upper right", fontsize=8)
    ax[1].axhline(y_te.mean(), ls="--", color="#aaaaaa")
    ax[1].set_title("Precision-recall curves (test set)")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "fig_roc_pr.png", dpi=130)
    plt.close(fig)

    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true", help="small, fast configuration")
    main(p.parse_args().quick)
