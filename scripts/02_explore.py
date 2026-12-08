"""Step 2: data understanding. Writes summary numbers and figures to results/."""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import load_raw, results_dir  # noqa: E402

MONTH_ORDER = ["mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def main(quick: bool) -> None:
    out = results_dir(quick)
    df = load_raw()
    df["target"] = (df["y"] == "yes").astype(int)

    cat_cols = df.select_dtypes(include=["object", "string"]).columns.drop("y").tolist()
    unknown = {c: int((df[c] == "unknown").sum()) for c in cat_cols if (df[c] == "unknown").any()}
    summary = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "input_features": int(df.shape[1] - 1),
        "yes_count": int(df["target"].sum()),
        "yes_rate": float(df["target"].mean()),
        "missing_values": int(df.isna().sum().sum()),
        "unknown_counts": unknown,
        "duplicate_rows": int(df.duplicated().sum()),
        "pdays_999_share": float((df["pdays"] == 999).mean()),
        "duration_mean_yes": float(df.loc[df.target == 1, "duration"].mean()),
        "duration_mean_no": float(df.loc[df.target == 0, "duration"].mean()),
    }
    (out / "eda_summary.json").write_text(json.dumps(summary, indent=2))

    # Figure 1: yes-rate by month and by job
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    by_month = df.groupby("month")["target"].mean().reindex(MONTH_ORDER).dropna()
    by_month.mul(100).plot.bar(ax=ax[0], color="#1F7A5C")
    ax[0].set_title("Subscription rate by month of call")
    ax[0].set_ylabel("% subscribed")
    ax[0].set_xlabel("")
    by_job = df.groupby("job")["target"].mean().sort_values()
    by_job.mul(100).plot.barh(ax=ax[1], color="#2F6F9F")
    ax[1].set_title("Subscription rate by job")
    ax[1].set_xlabel("% subscribed")
    ax[1].set_ylabel("")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "fig_eda_month_job.png", dpi=130)
    plt.close(fig)

    # Figure 2: call duration vs outcome (the leakage column)
    fig, ax = plt.subplots(figsize=(6, 4))
    for label, color, name in [(0, "#5E746B", "No"), (1, "#E0A526", "Yes")]:
        ax.hist(df.loc[df.target == label, "duration"].clip(upper=1500), bins=50,
                alpha=0.7, color=color, label=name, density=True)
    ax.set_title("Call duration by outcome (known only after the call)")
    ax.set_xlabel("duration (seconds, clipped at 1500)")
    ax.legend(title="Subscribed")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "fig_eda_duration.png", dpi=130)
    plt.close(fig)

    # Figure 3: yes-rate by previous campaign outcome
    fig, ax = plt.subplots(figsize=(5, 3.5))
    df.groupby("poutcome")["target"].mean().mul(100).plot.bar(ax=ax, color="#C4553B")
    ax.set_title("Subscription rate by previous campaign outcome")
    ax.set_ylabel("% subscribed")
    ax.set_xlabel("")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "fig_eda_poutcome.png", dpi=130)
    plt.close(fig)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    main(p.parse_args().quick)
