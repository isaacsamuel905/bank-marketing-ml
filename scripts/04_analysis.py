"""Step 4: analysis of the results.

1. Leakage check: what happens if the call-duration column is kept?
2. Time-based check: train on the earliest 80% of calls, test on the latest 20%.
3. Permutation importance of the selected model.
4. Cumulative gains chart: how many buyers do we reach by calling fewer people?

The model used here is the one with the best cross-validated AUC in step 3
(selected on training data only, never on the test set).
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import (  # noqa: E402
    SEED, build_pipeline, estimator_with_params, evaluate, load_xy, results_dir, split_data,
)


def main(quick: bool) -> None:
    out = results_dir(quick)
    metrics = pd.read_csv(out / "metrics.csv")
    params = json.loads((out / "best_params.json").read_text())
    models = metrics[metrics["Model"].isin(params)]
    best_name = models.sort_values("CV AUC", ascending=False).iloc[0]["Model"]
    print("Selected model (best CV AUC):", best_name)

    def fit_eval(X_tr, y_tr, X_te, y_te, name=best_name):
        pipe = build_pipeline(X_tr, estimator_with_params(name, params[name]))
        pipe.fit(X_tr, y_tr)
        return pipe, evaluate(y_te, pipe.predict_proba(X_te)[:, 1])

    report = {"selected_model": best_name}

    # ---- 1. Leakage check -------------------------------------------------
    X, y = load_xy(drop_duration=True)
    X_tr, X_te, y_tr, y_te = split_data(X, y, quick)
    pipe, base = fit_eval(X_tr, y_tr, X_te, y_te)
    report["honest_split"] = base

    Xd, yd = load_xy(drop_duration=False)
    Xd_tr, Xd_te, yd_tr, yd_te = split_data(Xd, yd, quick)
    _, leaked = fit_eval(Xd_tr, yd_tr, Xd_te, yd_te)
    report["with_duration_leakage"] = leaked

    # ---- 2. Time-based split ---------------------------------------------
    # Rows are in chronological order (May 2008 -> Nov 2010).
    cut = int(len(X) * 0.8)
    Xt_tr, Xt_te, yt_tr, yt_te = X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:]
    if quick:
        Xt_tr, yt_tr = Xt_tr.iloc[::3], yt_tr.iloc[::3]
    _, timed = fit_eval(Xt_tr, yt_tr, Xt_te, yt_te)
    report["time_split"] = {**timed, "test_yes_rate": float(yt_te.mean()),
                            "train_yes_rate": float(yt_tr.mean())}

    (out / "analysis.json").write_text(json.dumps(report, indent=2, default=float))

    # ---- 3. Permutation importance (on the honest test split) -------------
    imp = permutation_importance(
        pipe, X_te, y_te, scoring="roc_auc", n_repeats=3 if quick else 8,
        random_state=SEED, n_jobs=1,
    )
    imp_df = (pd.DataFrame({"feature": X_te.columns, "auc_drop": imp.importances_mean,
                            "std": imp.importances_std})
              .sort_values("auc_drop", ascending=False))
    imp_df.to_csv(out / "permutation_importance.csv", index=False, float_format="%.5f")
    top = imp_df.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.barh(top["feature"], top["auc_drop"], xerr=top["std"], color="#1F7A5C")
    ax.set_xlabel("Drop in test AUC when the feature is shuffled")
    ax.set_title(f"Top features ({best_name})")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "fig_importance.png", dpi=130)
    plt.close(fig)

    # ---- 4. Cumulative gains ---------------------------------------------
    preds = pd.read_csv(out / "test_predictions.csv")
    yt = preds["y_true"].to_numpy()
    n = len(yt)
    x = np.arange(1, n + 1) / n
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for name, color in [(best_name, "#1F7A5C"), ("Logistic Regression", "#5E746B")]:
        order = np.argsort(-preds[name].to_numpy(), kind="stable")
        ax.plot(x, np.cumsum(yt[order]) / yt.sum(), label=name, color=color)
    ax.plot([0, 1], [0, 1], "--", color="#aaaaaa", label="Random calling")
    ax.set_xlabel("Share of customers called (highest score first)")
    ax.set_ylabel("Share of all buyers reached")
    ax.set_title("Cumulative gains (test set)")
    ax.legend(loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "fig_gains.png", dpi=130)
    plt.close(fig)

    print(json.dumps(report, indent=2, default=float))
    print(imp_df.head(10).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    main(p.parse_args().quick)
