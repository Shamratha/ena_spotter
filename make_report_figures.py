"""Figures used in the report. Usage: python make_report_figures.py (after run_validation.py)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from freight.data import TARGET, city_table, clean, daily_market_index, label_outlier_mask, load
from freight.model import HybridRateModel

BLUE, GREY, INK, MUTED = "#257de0", "#9aa3a8", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c9cfd2", "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False})


def finish(fig, ax, title, path):
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    ax.grid(axis="y", color="#e6eaec", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main() -> None:
    tr, va = load("data/train_test.csv"), load("data/validation.csv")

    # 1. quote_signal regime, measured without labels so Nov-Dec can be included
    both = pd.concat([tr, va])
    corr = both.groupby(both["date"].dt.month).apply(
        lambda d: np.corrcoef(d["quote_signal"], np.log(d["distance"]))[0, 1])
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    ax.bar(corr.index, corr.values, width=0.7, color=[BLUE] * 10 + [GREY] * 2)
    ax.axhline(0, color="#8a9296", linewidth=0.8)
    ax.set_xticks(range(1, 13), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_ylabel("corr(quote_signal, log distance)")
    ax.set_ylim(-1, 1)
    ax.annotate("scoring window:\nno relationship", xy=(11.5, 0.03), xytext=(11.5, 0.45), ha="center",
                color=MUTED, fontsize=9, arrowprops=dict(arrowstyle="-", color=GREY))
    finish(fig, ax, "quote_signal flips sign month to month and is noise in Nov-Dec", "outputs/fig_quote_signal.png")

    # 2. quarter-end ramp: residual of a model with no ramp term, by day of month
    df = clean(tr, daily_market_index(tr), city_table(tr), tr["weight"].abs().median())
    df = df[~label_outlier_mask(df)]
    m = HybridRateModel(use_ramp=False, use_gbm=False).fit(df)
    res = np.log(df[TARGET]) - m.predict_log(df)
    ok = res.abs() < 0.2
    qe = df["date"].dt.month % 3 == 0
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    for mask, color, label in ((qe, BLUE, "Mar, Jun, Sep"), (~qe, GREY, "other months")):
        s = (100 * res[ok & mask]).groupby(df["date"].dt.day[ok & mask]).mean()
        s = s - s.iloc[:3].mean()
        ax.plot(s.index, s.values, color=color, linewidth=2)
        ax.text(31.5, s.iloc[-2:].mean(), label, color=INK, va="center", fontsize=9)
    ax.set_xlim(1, 37)
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
    ax.set_xlabel("day of month")
    ax.set_ylabel("rate vs. start of month (%)")
    finish(fig, ax, "Rates climb about 3% through the last month of each quarter", "outputs/fig_quarter_end.png")

    # 3. forward-validation comparison
    r = pd.read_csv("outputs/validation_results.csv")
    r = r[r["split"].str.startswith("train") & (r["subset"] == "all")].groupby("model")["MAPE%"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    labels = [x.split(" ", 1)[1] for x in r.index]
    ax.barh(labels, r.values, height=0.62, color=[BLUE if "final" in x else GREY for x in r.index])
    for y, v in enumerate(r.values):
        ax.text(v + 0.05, y, f"{v:.2f}%", va="center", fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("MAPE, mean of 3 forward folds (lower is better)")
    ax.set_xlim(0, r.max() * 1.15)
    ax.set_title("Forward-in-time validation error by model", loc="left", fontsize=12, fontweight="bold")
    ax.grid(axis="x", color="#e6eaec", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig("outputs/fig_validation.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
