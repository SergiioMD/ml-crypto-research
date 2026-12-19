"""``REPORT.md``: every table of the study, built from the stage outputs (no new computation).

Each return is shown with its number of trades and its interval.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from cryptolab.solana.study.analysis import stats
from cryptolab.solana.study.analysis.descriptive import HORIZONS_S, PEAKS, RATE_WINDOWS_MIN

DASH = "—"
H1_DECISIONS = {
    "continue": "continue: build the collector and models (mean > 0)",
    "reduced_scope": "continue with reduced scope (mean between −2.5% and 0, inclusive)",
    "abandon": "abandon H1 (mean < −2.5%)",
    "inconclusive": "inconclusive (fewer than 40 trades in confirmation); one extension "
    "with new pools from the same weeks is allowed",
    "not_evaluable": "H1 cannot be evaluated with simple rules (no combination reaches 60 "
    "trades in discovery); reported and abandoned",
}
H2_DECISIONS = {"pass": "passes", "abandon": "abandoned"}


def _num(value: Any, digits: int = 2) -> str:
    return DASH if value is None else f"{value:,.{digits}f}"


def _pct(value: Any, digits: int = 2) -> str:
    return DASH if value is None else f"{_num(100 * value, digits)}%"


def _int(value: Any) -> str:
    return DASH if value is None else _num(value, 0)


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return lines


def _interval(low: Any, high: Any) -> str:
    return f"[{_pct(low)}; {_pct(high)}]"


def _descriptive(doc: Mapping[str, Any]) -> list[str]:
    out = [
        "## Descriptive",
        "",
        "No hypotheses and no thresholds. One-minute candles (part B). 'At the floor' means "
        "the last known close is ≤ 1.15 × `p_floor`; before the first candle the initial "
        "price is used. A time after `observed_until` is counted separately as censored.",
        "",
    ]
    total = doc["candles"]["total"]
    out.append(
        f"Cohort pools: {_int(total['pools'])}; with a usable series: "
        f"{_int(total['usable'])}; excluded for data reasons: "
        f"{total['excluded'] or 'none'}."
    )
    out.append("")
    header = ["Week", "Pools"] + [f"Floor {label}" for label in HORIZONS_S]
    rows = []
    for week, block in [*doc["candles"]["by_week"].items(), ("Total", total)]:
        cells = [week, _int(block["usable"])]
        for label in HORIZONS_S:
            item = block["at_floor"][label]
            cells.append(
                f"{_pct(item['fraction'], 1)} (n={item['known']}, cens.={item['censored']})"
            )
        rows.append(cells)
    out += ["### Fraction of pools at the floor", ""] + _table(header, rows) + [""]
    header = [
        "Week",
        "Reach floor",
        "Do not reach (observed)",
        "p10 min",
        "p25 min",
        "Median min",
        "p75 min",
        "p90 min",
    ]
    rows = []
    for week, block in [*doc["candles"]["by_week"].items(), ("Total", total)]:
        t = block["time_to_floor"]
        rows.append(
            [week, _int(t["reached"]), _int(t["not_reached_while_observed"])]
            + [_num(t["minutes"][f"p{q}"], 1) for q in (10, 25, 50, 75, 90)]
        )
    out += ["### Time to the floor", ""] + _table(header, rows) + [""]
    header = ["Week"] + [f"Max ≥ {label} initial price" for label in PEAKS]
    rows = [
        [week]
        + [
            f"{_pct(block['peak_above'][label]['fraction'], 1)} "
            f"({block['peak_above'][label]['pools']})"
            for label in PEAKS
        ]
        for week, block in [*doc["candles"]["by_week"].items(), ("Total", total)]
    ]
    out += ["### Peaks above the graduation price", ""] + _table(header, rows) + [""]
    for title, key in (
        ("Without cashback pools", "candles_without_cashback"),
        ("Cashback pools only", "candles_cashback_only"),
    ):
        block = doc[key]
        out.append(
            f"- {title}: {block['usable']} pools; at the floor after 60 min "
            f"{_pct(block['at_floor']['60m']['fraction'], 1)}, after 24 h "
            f"{_pct(block['at_floor']['24h']['fraction'], 1)}."
        )
    out.append("")
    part_a = doc["part_a"]["total"]
    out += [
        "### Part A: activity and candle error",
        "",
        f"Pools with exact trades: {part_a['pools']} (complete window: "
        f"{part_a['window_complete']}; quality checks without issues: "
        f"{part_a['qa_ok']}).",
        "",
    ]
    header = ["Window", "Pools", "Mean trades/min", "Median trades/min", "p90 trades/min"]
    rows = [
        [
            label,
            _int(part_a["ops_per_min"][label]["pools"]),
            _num(part_a["ops_per_min"][label]["mean"]),
            _num(part_a["ops_per_min"][label]["median"]),
            _num(part_a["ops_per_min"][label]["p90"]),
        ]
        for label in RATE_WINDOWS_MIN
    ]
    out += _table(header, rows) + [""]
    err = part_a["candle_error"]
    out.append(
        f"Relative error of the 15 s candle close against the exact price: "
        f"median {_pct(err['median'], 3)}, p90 {_pct(err['p90'], 3)}, p99 "
        f"{_pct(err['p99'], 3)} ({_int(err['candles'])} candles)."
    )
    failed = part_a["failed_transactions"]
    out.append(
        f"Failed transactions: {failed['note']} (count in the metadata: "
        f"{failed['failed']} of {failed['transactions']})."
    )
    if doc.get("part_a_failures"):
        out.append(f"Part A pools that could not be rebuilt: {len(doc['part_a_failures'])}.")
    return out + [""]


H1_HEADER = [
    "Age",
    "Horizon",
    "Rule",
    "Cand.",
    "Exec.",
    "Exec. rate",
    "Not entered",
    "Unknown",
    "Unsold",
    "Capped sale",
    "Mean",
    "Median",
    "p5",
    "p25",
    "p75",
    "p95",
    "P(<−50%)",
    "Bootstrap 90% CI",
    "Without top 3",
    "Weighted mean",
    "Stress (n)",
    "Optimistic (n)",
    "No cashback (n)",
]


def _h1_row(m: Mapping[str, Any]) -> list[str]:
    return [
        str(m["age_min"]),
        str(m["horizon_min"]),
        m["rule"],
        _int(m["candidates"]),
        _int(m["executed"]),
        _pct(m["execution_rate"], 1),
        _int(m["not_entered"]),
        _int(m["unknown"]),
        _int(m["unsold"]),
        _int(m.get("sale_capped")),
        _pct(m["mean"]),
        _pct(m["median"]),
        _pct(m["p5"]),
        _pct(m["p25"]),
        _pct(m["p75"]),
        _pct(m["p95"]),
        _pct(m["prob_below_minus_half"], 1),
        _interval(m["bootstrap_p5"], m["bootstrap_p95"]),
        _pct(m["mean_without_top3"]),
        _pct(m["weighted_mean"]),
        f"{_pct(m['mean_stress'])} ({m['n_stress']})",
        f"{_pct(m['mean_flow_preserving'])} ({m['n_flow_preserving']})",
        f"{_pct(m['mean_without_cashback'])} ({m['n_without_cashback']})",
    ]


def _h1(
    discovery: Mapping[str, Any], selection: Mapping[str, Any], confirmation: Mapping[str, Any]
) -> list[str]:
    out = [
        "## H1 — Survivors",
        "",
        "Size 0.25 SOL; entry only if the size is safe against a sandwich. Net return per "
        "trade from the frozen simulator (sale against the observed price). Trades not "
        "entered and trades with unknown state do not count in the mean; an impossible "
        "sale counts with its value (≈ −100%). 90% CI = 5th and 95th percentiles of a "
        "week-block bootstrap (2,000 resamples).",
        "",
    ]
    counts = discovery["counts"]
    out.append(
        f"Discovery ({discovery['weeks'][0]} to {discovery['weeks'][-1]}): "
        f"{counts['pools_with_files']} pools with exact trades out of "
        f"{counts['pools_in_cohort_part_a']} in part A; "
        f"{counts['pools_failed']} could not be rebuilt."
    )
    ages = discovery["by_age"]
    out.append(
        "Pools with known state / tradable, by age: "
        + "; ".join(f"{age} min: {v['known_state']} / {v['operable']}" for age, v in ages.items())
        + "."
    )
    out.append(
        "R3 threshold (median number of distinct buyers in discovery): "
        + "; ".join(f"{age} min: {_num(v, 1)}" for age, v in discovery["r3_thresholds"].items())
        + "."
    )
    out += ["", "### The 84 combinations in discovery", ""]
    out += _table(H1_HEADER, [_h1_row(m) for m in discovery["table"]]) + [""]
    chosen = selection.get("selected")
    if chosen:
        out.append(
            f"**Selected combination:** age {chosen['age_min']} min, horizon "
            f"{chosen['horizon_min']} min, rule {chosen['rule']} "
            f"({chosen['executed']} executed trades, bootstrap 5th percentile "
            f"{_pct(chosen['bootstrap_p5'])}). Criterion: {selection['criterion']}, "
            f"among combinations with at least {selection['minimum_executed']} "
            "trades; ties broken by (age, horizon, rule)."
        )
    else:
        out.append(f"**No combination selected:** {selection.get('reason')}.")
    out += ["", "### Confirmation", ""]
    decision = confirmation["decision"]
    if confirmation.get("metrics"):
        m = confirmation["metrics"]
        out.append(
            f"Weeks {confirmation['weeks'][0]} to {confirmation['weeks'][-1]}, selected "
            "combination only."
        )
        out.append("")
        rows = [
            ["Candidates", _int(m["candidates"])],
            ["Executed", _int(m["executed"])],
            ["Execution rate", _pct(m["execution_rate"], 1)],
            ["Not entered (by cause)", f"{m['not_entered']} {m['not_entered_by_status']}"],
            ["Unknown state", _int(m["unknown"])],
            ["Impossible sales", _int(m["unsold"])],
            ["Sales capped by supply", _int(m.get("sale_capped"))],
            [
                "Mean (n, 90% CI)",
                f"{_pct(m['mean'])} (n={m['executed']}, "
                f"{_interval(m['bootstrap_p5'], m['bootstrap_p95'])})",
            ],
            ["Median", _pct(m["median"])],
            ["Percentiles 5 / 25 / 75 / 95", " / ".join(_pct(m[f"p{q}"]) for q in (5, 25, 75, 95))],
            ["Probability of losing more than 50%", _pct(m["prob_below_minus_half"], 1)],
            ["Mean without the top 3", _pct(m["mean_without_top3"])],
            ["Population-weighted mean", _pct(m["weighted_mean"])],
            ["Stress (n)", f"{_pct(m['mean_stress'])} ({m['n_stress']})"],
            [
                "Optimistic sale (n)",
                f"{_pct(m['mean_flow_preserving'])} ({m['n_flow_preserving']})",
            ],
            ["No cashback (n)", f"{_pct(m['mean_without_cashback'])} ({m['n_without_cashback']})"],
            ["Cashback only (n)", f"{_pct(m['mean_cashback_only'])} ({m['n_cashback_only']})"],
        ]
        out += _table(["Metric", "Value"], rows) + [""]
        out += _table(
            ["Week", "Trades", "Mean"],
            [[week, _int(v["n"]), _pct(v["mean"])] for week, v in m["mean_by_week"].items()],
        ) + [""]
    out.append(
        f"**H1 decision:** `{decision}` — {H1_DECISIONS[decision]}. Pre-registered rule: "
        "mean > 0 continue; between −2.5% and 0 reduced scope; < −2.5% abandon; fewer "
        "than 40 trades inconclusive; no selected combination not evaluable."
    )
    return out + [""]


def _h2(doc: Mapping[str, Any]) -> list[str]:
    out = [
        "## H2 — Tickets at the floor",
        "",
        "Ticket of 0.066 SOL, one-minute candles, all 23 weeks. Static state rebuilt from "
        "the price (no latency, no dropped transactions). An impossible sale is worth 0. "
        "An entry is censored if `observed_until` < entry + 3 days. 95% CI = 2.5th and "
        "97.5th percentiles of a week-block bootstrap.",
        "",
    ]
    names = {"h2a": "H2a, quiet floor", "h2b": "H2b, early revival"}
    for variant, m in doc["variants"].items():
        out += [f"### {names[variant]}", ""]
        rows = [
            ["Tickets", _int(m["tickets"])],
            ["Censored", _int(m["censored"])],
            ["States", str(m["status_counts"])],
            ["No entry (by cause)", str(m["no_entry_reasons"])],
            [
                "Mean (n, 95% CI)",
                f"{_pct(m['mean'])} (n={m['tickets']}, "
                f"{_interval(m['bootstrap_p2_5'], m['bootstrap_p97_5'])})",
            ],
            ["Median", _pct(m["median"])],
            ["Percentiles 5 / 25 / 75 / 95", " / ".join(_pct(m[f"p{q}"]) for q in (5, 25, 75, 95))],
            [
                "Mean without the top 1%",
                f"{_pct(m['mean_without_top_1pct'])} ({m['top_removed']} removed)",
            ],
            ["Fraction reaching the target", _pct(m["target_fraction"], 1)],
            ["Impossible sales", _int(m["sale_impossible"])],
            ["Sales capped by supply", _int(m.get("sale_capped"))],
            ["Capital days per ticket", _num(m["capital_days_per_ticket"])],
            ["Simultaneous tickets with 2.65 SOL", _int(m["simultaneous_tickets_2_65_sol"])],
            ["Tickets per day with 2.65 SOL", _num(m["tickets_per_day_2_65_sol"])],
            ["No cashback (n)", f"{_pct(m['mean_without_cashback'])} ({m['n_without_cashback']})"],
            ["Stress, not decisive (n)", f"{_pct(m['mean_stress'])} ({m['n_stress']})"],
            [
                "Optimistic sale, not decisive (n)",
                f"{_pct(m['mean_flow_preserving'])} ({m['n_flow_preserving']})",
            ],
        ]
        out += _table(["Metric", "Value"], rows) + [""]
        out += _table(
            ["Week", "Tickets", "Mean"],
            [[week, _int(v["n"]), _pct(v["mean"])] for week, v in m["mean_by_week"].items()],
        ) + [""]
        out.append(
            f"**{names[variant].split(',')[0]} decision:** `{m['decision']}` — "
            f"{H2_DECISIONS[m['decision']]}. Rule: mean > 0 "
            f"({_pct(m['mean'])}), bootstrap 2.5th percentile > −1% "
            f"({_pct(m['bootstrap_p2_5'])}) and mean without the top 1% > 0 "
            f"({_pct(m['mean_without_top_1pct'])})."
        )
        out.append("")
    return out


LIMITATIONS = [
    "The H1 rules are deliberately simple: a negative result does not prove that a model "
    "cannot find an edge, only that no edge is obvious.",
    "With few part A pools per week, late cells can have few trades in confirmation.",
    "H2 uses one-minute candles, so the exact time of a rise is unknown; the sale is taken "
    "at the low of the next candle and the H2b purchase at the high.",
    "Returns are in SOL; they exclude the SOL/EUR rate and taxes.",
    "The period contains a regime change; confirmation only measures the recent regime.",
    "Cashback pools are simulated with the normal fee table and no cashback refund "
    "(pessimistic for those pools); they are also reported separately.",
    "The share of failed transactions cannot be measured: the download filters them server-side.",
    "Past behaviour does not guarantee future results: passing this gate only allows further "
    "research, not trading.",
]


def render(inputs: Mapping[str, Mapping[str, Any]]) -> str:
    freeze = inputs["freeze.json"]
    counts = freeze.get("data_counts", {})
    lines = [
        "# Report — ceiling study (Gate A)",
        "",
        "## What was done",
        "",
        f"Pre-registered analysis in `{freeze['prereg']}` (SHA256 "
        f"`{freeze['prereg_sha256'][:12]}…`). Code frozen at commit "
        f"`{freeze['git_commit']}` on {freeze['created_utc']}; seed {freeze['seed']}. "
        f"Frozen data files: {counts.get('swaps', 0)} of exact trades, "
        f"{counts.get('candles', 0)} of candles and {counts.get('cohort', 0)} of the cohort. "
        "Stages: descriptive, H1 discovery (14 weeks), saved selection, H1 confirmation "
        "(9 weeks, selected combination only) and H2 (23 weeks). Trials registered before "
        "computing: " + ", ".join(f"`{trial}`" for trial in freeze["trials"]) + ".",
        "",
    ]
    lines += [
        "### Method rules (deviations 9 and 10 of the pre-registration)",
        "",
        "- **Feasible pessimistic sale.** A sale against the observed price uses the "
        "observed state unless that state, with our tokens removed, exceeds the supply "
        "(`base_vault + t > supply`); then the state of the same curve with "
        "`base = supply − t` is used (nobody else holds tokens), together with the "
        "difference in effective vault reserve. It applies to H1 and H2 (base and stress "
        "scenarios); the optimistic sale is unchanged. Tables count these sales as "
        "'capped sale'.",
        "- **Candle prices in H2.** The state is rebuilt with the price bounded below by "
        "the physical floor (`base_vault ≤ 10^15`). Purchases use the candle price × 1.0125 "
        "and sales × 0.9875 (fee distortion of up to 125 bp in an unknown direction). "
        "Thresholds (1.15, 1.3–2.0, 2.5 and the 2× target) use unadjusted prices; the "
        "target's entry price is that of the purchased state. If there are no candles "
        "after entry, the time exit uses the entry price with the sale adjustment.",
        "",
    ]
    lines += _descriptive(inputs["descriptive.json"])
    lines += _h1(
        inputs["h1_discovery.json"], inputs["h1_selection.json"], inputs["h1_confirmation.json"]
    )
    lines += _h2(inputs["h2.json"])
    lines += [
        "## Sensitivities",
        "",
        "They decide nothing. Stress: latency ×2, dropped transactions ×1.5, sandwich 10%, "
        "pool fees ×1.5 and priority fees ×1.5. Optimistic: `flow_preserving` sale. Their "
        "means appear in the H1 and H2 tables with their number of trades. In H2 (static): "
        "network costs ×1.5 on both legs and a ×1.5 surcharge on pool fees; optimistic "
        "sale against the shifted state, as if our tokens were still outside the pool.",
        "",
        "## Limitations",
        "",
    ]
    lines += [f"- {item}" for item in LIMITATIONS]
    lines += [
        "",
        f"Parameters: H1 size {stats.H1_SIZE:,} lamports, H2 {stats.H2_SIZE:,} lamports.",
        "",
    ]
    return "\n".join(lines)
