"""Draw the three README figures from the results saved in reports/.

No data is downloaded and nothing is recomputed: every number comes from a JSON or
CSV file written by the experiments.

Usage:
    python scripts/make_figures.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIGURES = ROOT / "figures"

BLUE = "#257de0"
ORANGE = "#f47230"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"
BAND = ["#f4f4f4", "#ebebeb", "#e0e0e0"]

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": INK_2,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def load(relative: str) -> dict:
    return json.loads((REPORTS / relative).read_text(encoding="utf-8"))


def tcn_costs() -> None:
    """Figure 1: the TCN's gross edge against its trading costs on 2025-12-10."""
    day = "01_tcn_microstructure/recovery_day_2025-12-10"
    stem = "BTCUSDT_2025-12-10_full_full_features_compact_v7"
    metrics = load(f"{day}/METRICS_{stem}.json")["metrics"]
    ic = load("01_tcn_microstructure/tcn_checkpoint_validation.json")["corr_reg"]
    net, costs = metrics["Net PnL"], metrics["Costs"]
    gross = net + costs

    gross_bp, cost_bp = [], []
    with open(REPORTS / day / f"TRADES_{stem}.csv", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            notional = float(row["Quantity"]) * float(row["Entry Price"])
            gross_bp.append(1e4 * float(row["Gross PnL"]) / notional)
            cost_bp.append(1e4 * float(row["Costs"]) / notional)
    gross_bp, cost_bp = np.array(gross_bp), np.array(cost_bp)

    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.4]}
    )

    labels = ["Gross P&L", "Costs", "Net P&L"]
    values = [gross, -costs, net]
    colors = [BLUE if v >= 0 else ORANGE for v in values]
    left.barh(labels, values, color=colors, height=0.55)
    left.axvline(0, color=INK_2, linewidth=1)
    for y, v in enumerate(values):
        left.text(
            v + (250 if v >= 0 else -250),
            y,
            f"{v:+,.0f}",
            va="center",
            ha="left" if v >= 0 else "right",
            color=INK,
        )
    left.set_xlim(-12500, 3000)
    left.set_xticks([-10000, -5000, 0])
    left.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    left.invert_yaxis()
    left.set_xlabel("USD, starting capital 10,000")
    left.set_title(f"One day, {len(gross_bp):,} trades")
    left.grid(axis="y", visible=False)

    bins = np.arange(-8, 14.01, 0.5)
    right.hist(np.clip(gross_bp, -8, 14), bins=bins, color=BLUE, edgecolor="white", linewidth=0.6)
    cost = cost_bp.mean()
    right.axvline(gross_bp.mean(), color=INK, linewidth=2)
    right.axvline(cost, color=ORANGE, linewidth=2)
    top = right.get_ylim()[1]
    right.text(
        gross_bp.mean() - 0.5,
        top * 0.6,
        f"mean gross move\n{gross_bp.mean():.2f} bp",
        ha="right",
        va="top",
        color=INK,
    )
    right.text(
        cost - 0.3,
        top * 0.93,
        f"mean round-trip cost\n{cost:.1f} bp",
        ha="right",
        va="top",
        color=INK,
    )
    right.set_xlabel("Gross return per trade (bp, clipped to [-8, 14])")
    right.set_ylabel("Trades")
    right.set_title("Per-trade gross move against cost")

    fig.suptitle(
        f"TCN on BTCUSDT ticks: validation IC {ic:.2f}, yet every trade loses after costs",
        x=0.01,
        ha="left",
        fontsize=12,
        color=INK,
    )
    fig.text(
        0.01,
        -0.03,
        "2025-12-10 was also the validation day used to select the checkpoint, so this is a diagnostic, "
        "not an out-of-sample test. Fee 0.04% and slippage 0.01% per side.",
        color=INK_2,
        fontsize=8.5,
    )
    fig.savefig(FIGURES / "01_tcn_gross_vs_costs.png")
    plt.close(fig)


def research_lines() -> None:
    """Figure 2: out-of-sample result of every line, as mean daily return on capital."""
    tcn = load(
        "01_tcn_microstructure/recovery_day_2025-12-10/"
        "METRICS_BTCUSDT_2025-12-10_full_full_features_compact_v7.json"
    )["metrics"]
    ridge = load("01_tcn_microstructure/cost_aware_v3/results.json")["test"][0]["metrics"]
    events = load("02_afml_events/afml_events_v1_run2/results.json")["test"]
    spot = load("02_afml_events/afml_spot_2026_v1/results.json")
    retail = load("02_afml_events/retail_value_v1/retrospective_2026/results.json")
    memes = load("02_afml_events/meme_alternative_v1/results.json")

    def from_bootstrap(
        result: dict, trades: int, label: str, independent: bool, extra: str = ""
    ) -> dict:
        boot = result["bootstrap"] if "bootstrap" in result else result["test_bootstrap"]
        low, high = boot["mean_daily_return_95pct"]
        return dict(
            label=label,
            mean=1e4 * boot["mean_daily_return"],
            low=1e4 * low,
            high=1e4 * high,
            note=f"{trades} trades, {boot['days']} days{extra}",
            independent=independent,
        )

    rows = [
        dict(
            label="TCN, BTC ticks",
            mean=1e4 * tcn["Net PnL"] / 10_000,
            low=None,
            high=None,
            note=f"{tcn['Total Trades']:,} trades, 1 day",
            independent=False,
        ),
        dict(
            label="Ridge with cost hurdle, BTC ticks",
            mean=1e4 * ridge["Net PnL"] / 10_000,
            low=None,
            high=None,
            note="no trade passed the hurdle, 1 day",
            independent=False,
        ),
        dict(
            label="AFML events, meta-labelling",
            mean=1e4 * events["net_pnl"] / 10_000,
            low=None,
            high=None,
            note=f"{events['trades']} trades, 1 day",
            independent=False,
        ),
        from_bootstrap(spot, spot["test"]["trades"], "AFML candles, BTC/ETH spot", True),
        from_bootstrap(retail, retail["model"]["trades"], "Expected-value filter, BTC", False),
        from_bootstrap(
            memes,
            memes["test"]["trades"],
            "Memecoins on exchanges",
            True,
            "; period seen by other lines",
        ),
    ]

    fig, ax = plt.subplots(figsize=(10, 4.4))
    limit = 2.0
    for y, row in enumerate(rows):
        face = BLUE if row["independent"] else "white"
        if row["low"] is not None:
            ax.plot(
                [row["low"], row["high"]], [y, y], color=BLUE, linewidth=2, solid_capstyle="round"
            )
        if abs(row["mean"]) > limit:
            ax.annotate(
                "",
                xy=(-limit, y),
                xytext=(-limit + 0.35, y),
                arrowprops=dict(arrowstyle="-|>", color=ORANGE, linewidth=2),
            )
            text = f"{row['mean']:,.0f} bp (off scale); {row['note']}"
            ax.text(-limit + 0.45, y, text, va="center", color=INK, fontsize=9)
            continue
        ax.plot(
            row["mean"],
            y,
            "o",
            markersize=8,
            markerfacecolor=face,
            markeredgecolor=BLUE,
            markeredgewidth=2,
        )
        anchor = row["high"] if row["high"] is not None else row["mean"]
        ax.text(
            anchor + 0.08,
            y,
            f"{row['mean']:+.2f} bp; {row['note']}",
            va="center",
            color=INK,
            fontsize=9,
        )

    ax.axvline(0, color=INK_2, linewidth=1)
    ax.set_yticks(range(len(rows)), [row["label"] for row in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlim(-limit, limit + 1.6)
    ax.set_xticks(np.arange(-2, 2.01, 0.5))
    ax.set_xlabel(
        "Mean daily net return on capital (basis points); bars are 95% block-bootstrap intervals"
    )
    ax.grid(axis="y", visible=False)
    ax.plot(
        [],
        [],
        "o",
        markersize=8,
        markerfacecolor=BLUE,
        markeredgecolor=BLUE,
        label="model frozen before the evaluation period",
    )
    ax.plot(
        [],
        [],
        "o",
        markersize=8,
        markerfacecolor="white",
        markeredgecolor=BLUE,
        markeredgewidth=2,
        label="selection day or data already inspected",
    )
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.16), ncol=2, frameon=False, fontsize=9)
    ax.set_title(
        "No research line shows a return distinguishable from zero after costs",
        loc="left",
        fontsize=12,
    )
    fig.savefig(FIGURES / "02_research_lines.png")
    plt.close(fig)


def gate_a() -> None:
    """Figure 3: the pre-registered Solana study against its decision rules."""
    h1 = [
        ("Confirmation", load("03_solana_preregistered/gate_a_v1/h1_confirmation.json")),
        (
            "Single extension",
            load("03_solana_preregistered/gate_a_v1_extension/h1_confirmation.json"),
        ),
    ]
    h2 = load("03_solana_preregistered/gate_a_v1/h2.json")["variants"]

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1, 1]})

    left.axvspan(-12, -2.5, color=BAND[2], linewidth=0)
    left.axvspan(-2.5, 0, color=BAND[1], linewidth=0)
    left.axvspan(0, 6, color=BAND[0], linewidth=0)
    for x, text in [(-7.2, "abandon"), (-1.25, "reduced\nscope"), (3, "continue")]:
        left.text(x, -0.75, text, ha="center", va="center", color=INK_2, fontsize=9)
    for y, (_, doc) in enumerate(h1):
        m = doc["metrics"]
        mean, low, high = 100 * m["mean"], 100 * m["bootstrap_p5"], 100 * m["bootstrap_p95"]
        left.plot([low, high], [y, y], color=BLUE, linewidth=2, solid_capstyle="round")
        left.plot(mean, y, "o", markersize=8, color=BLUE)
        left.text(
            mean,
            y + 0.28,
            f"{mean:+.2f}%, n={m['executed']}: {doc['decision'].replace('_', ' ')}",
            ha="center",
            va="top",
            color=INK,
            fontsize=9,
        )
    left.set_yticks(range(len(h1)), [name for name, _ in h1])
    left.set_ylim(len(h1) - 0.4, -1.1)
    left.set_xlim(-12, 6)
    left.set_xlabel("Mean net return per trade (%); bars are 90% week-bootstrap intervals")
    left.set_title("H1, survivors: below 40 trades counts as inconclusive", loc="left")
    left.grid(axis="y", visible=False)

    names = {"h2a": "H2a, quiet floor", "h2b": "H2b, early revival"}
    for y, m in enumerate(h2.values()):
        mean, low, high = 100 * m["mean"], 100 * m["bootstrap_p2_5"], 100 * m["bootstrap_p97_5"]
        right.plot([low, high], [y, y], color=BLUE, linewidth=2, solid_capstyle="round")
        right.plot(mean, y, "o", markersize=8, color=BLUE)
        right.plot(low, y, "|", markersize=14, markeredgewidth=2, color=ORANGE)
        label = f"{mean:+.2f}%, n={m['tickets']:,}: {m['decision']}"
        if high > -1:  # keep the label clear of the threshold line
            right.text(high + 0.8, y, label, va="center", color=INK, fontsize=9)
        else:
            right.text(mean, y + 0.28, label, ha="center", va="top", color=INK, fontsize=9)
    right.axvline(0, color=INK_2, linewidth=1)
    right.axvline(-1, color=ORANGE, linewidth=1.5, linestyle="--")
    right.text(-1.4, -0.75, "bound: 2.5th percentile > −1%", ha="right", color=INK, fontsize=9)
    right.set_yticks(range(len(h2)), [names[k] for k in h2])
    right.set_ylim(len(h2) - 0.4, -1.1)
    right.set_xlim(-30, 22)
    right.set_xlabel("Mean net return per ticket (%); bars are 95% week-bootstrap intervals")
    right.set_title("H2, buying at the floor: pass needs mean > 0 and the bound", loc="left")
    right.grid(axis="y", visible=False)

    fig.suptitle(
        "Pre-registered Solana study (Gate A): results against rules fixed in advance",
        x=0.01,
        ha="left",
        fontsize=12,
        color=INK,
    )
    fig.tight_layout()
    fig.savefig(FIGURES / "03_gate_a_decisions.png")
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    tcn_costs()
    research_lines()
    gate_a()
    print(f"Figures written to {FIGURES}")


if __name__ == "__main__":
    main()
