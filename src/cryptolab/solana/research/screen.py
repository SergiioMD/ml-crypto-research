"""Univariate screen of a panel: every variable x decision age x horizon is one cell.

    python -m cryptolab.solana.research.screen --panel <parquet> --out <dir>

Per cell (rows of age ``t`` with ``y_net_h`` known):

* Spearman correlation of the variable with ``y_net_h`` inside each week (weeks with at
  least :data:`MIN_ROWS_PER_WEEK` rows and both series non-constant), its mean over weeks,
  the t statistic across weeks ``mean / (sd / sqrt(k))`` and its two-sided p-value
  (Student t, ``k - 1`` degrees of freedom). A cell needs :data:`MIN_WEEKS` weeks.
* Deciles inside each age, ties kept together: the top decile is every row whose value is
  at or above the age's 90th percentile, the bottom one every row at or below the 10th; a
  variable whose two cut points coincide has no decile figures. Mean ``y_net_h`` of each,
  its number of operations and a 95 % interval from a bootstrap of weeks (2,000 resamples
  of the weeks with operations in the decile, pooled mean, fixed seed per cell).
* Benjamini-Hochberg q-values over every cell with a p-value.

Outputs ``screen_cells.csv`` (every cell) and ``RESUMEN.md`` (Spanish summary). The screen
refuses a panel with rows outside the exploration weeks unless validation is explicitly unlocked.
No model is fitted.
"""

from __future__ import annotations

import argparse
import math
import zlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sstats

from cryptolab.solana.research import splits

HORIZONS = (1, 5, 15, 30, 60)
MIN_ROWS_PER_WEEK = 8
MIN_WEEKS = 3
BOOTSTRAP = 2_000
SEED = 20261113
TOP_CELLS = 40
Q_LIMIT = 0.10


def check_panel(frame: pd.DataFrame, *, unlock_validation: bool) -> None:
    outside = sorted(set(frame["week"]) - set(splits.SPLITS["exploration"]))
    if outside and not unlock_validation:
        raise splits.SplitRefused(f"the panel has rows outside exploration: {outside}")


def bh_qvalues(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q-values; NaN p-values stay NaN and are not counted."""
    p = np.asarray(p, dtype=np.float64)
    q = np.full(len(p), np.nan)
    valid = np.flatnonzero(~np.isnan(p))
    m = len(valid)
    if not m:
        return q
    order = valid[np.argsort(p[valid], kind="stable")]
    ranked = p[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q[order] = np.minimum(ranked, 1.0)
    return q


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < MIN_ROWS_PER_WEEK or np.ptp(x) == 0 or np.ptp(y) == 0:
        return math.nan
    rx, ry = sstats.rankdata(x), sstats.rankdata(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def _bootstrap(weeks: np.ndarray, y: np.ndarray, key: str) -> tuple[float, float]:
    labels, codes = np.unique(weeks, return_inverse=True)
    k = len(labels)
    if not k:
        return math.nan, math.nan
    sums = np.bincount(codes, weights=y, minlength=k)
    counts = np.bincount(codes, minlength=k).astype(np.float64)
    rng = np.random.default_rng([SEED, zlib.crc32(key.encode())])
    draws = rng.integers(0, k, size=(BOOTSTRAP, k))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def _decile(
    x: np.ndarray, y: np.ndarray, weeks: np.ndarray, mask: np.ndarray, key: str
) -> dict[str, float]:
    yy, ww = y[mask], weeks[mask]
    ok = ~np.isnan(yy)
    yy, ww = yy[ok], ww[ok]
    if not len(yy):
        return {"mean": math.nan, "n": 0, "low": math.nan, "high": math.nan}
    low, high = _bootstrap(ww, yy, key)
    return {"mean": float(yy.mean()), "n": int(len(yy)), "low": low, "high": high}


def screen(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per variable x age x horizon (see the module docstring)."""
    variables = [
        c for c in frame.columns if c.startswith("x_") and pd.api.types.is_numeric_dtype(frame[c])
    ]
    cells = []
    for t, at in frame.groupby("t_min", sort=True):
        weeks = at["week"].to_numpy(dtype=object)
        for variable in variables:
            x = at[variable].to_numpy(dtype=np.float64)
            known = ~np.isnan(x)
            if known.any():
                hi, lo = np.percentile(x[known], [90, 10])
                top, bottom = known & (x >= hi), known & (x <= lo)
                has_deciles = hi != lo
            else:
                has_deciles = False
            for h in HORIZONS:
                y = at[f"y_net_{h}"].to_numpy(dtype=np.float64)
                both = known & ~np.isnan(y)
                rhos = []
                for week in sorted(set(weeks[both])):
                    sel = both & (weeks == week)
                    rho = _spearman(x[sel], y[sel])
                    if not math.isnan(rho):
                        rhos.append(rho)
                k = len(rhos)
                cell = {
                    "variable": variable,
                    "t_min": int(t),
                    "h_min": h,
                    "n_rows": int(both.sum()),
                    "weeks": k,
                    "rho_mean": math.nan,
                    "t_stat": math.nan,
                    "p_value": math.nan,
                }
                if k >= MIN_WEEKS:
                    mean, sd = float(np.mean(rhos)), float(np.std(rhos, ddof=1))
                    cell["rho_mean"] = mean
                    if sd > 0:
                        cell["t_stat"] = mean / (sd / math.sqrt(k))
                        cell["p_value"] = float(2 * sstats.t.sf(abs(cell["t_stat"]), k - 1))
                    else:
                        cell["t_stat"] = math.copysign(math.inf, mean) if mean else math.nan
                        cell["p_value"] = 0.0 if mean else math.nan
                key = f"{variable}|{t}|{h}"
                for name, mask in (
                    ("top", top if has_deciles else None),
                    ("bottom", bottom if has_deciles else None),
                ):
                    if mask is None:
                        d = {"mean": math.nan, "n": 0, "low": math.nan, "high": math.nan}
                    else:
                        d = _decile(x, y, weeks, mask, f"{key}|{name}")
                    cell[f"{name}_mean"] = d["mean"]
                    cell[f"{name}_n"] = d["n"]
                    cell[f"{name}_ci_low"] = d["low"]
                    cell[f"{name}_ci_high"] = d["high"]
                cells.append(cell)
    out = pd.DataFrame(cells)
    if len(out):
        out["q_value"] = bh_qvalues(out["p_value"].to_numpy())
    return out


def _pct(value: float) -> str:
    return (
        "—"
        if value is None or (isinstance(value, float) and math.isnan(value))
        else f"{100 * value:+.2f} %"
    )


def _num(value: float, digits: int = 3) -> str:
    return "—" if isinstance(value, float) and math.isnan(value) else f"{value:.{digits}f}"


def summary_markdown(cells: pd.DataFrame, panel_path: str, panel: pd.DataFrame) -> str:
    tested = cells[cells["p_value"].notna()]
    n_q = int((tested["q_value"] < Q_LIMIT).sum())
    positive = cells[(cells["top_mean"] > 0) & (cells["top_ci_low"] > 0)]
    lines = [
        "# Univariate screen (exploratory)",
        "",
        f"Panel: `{panel_path}` ({len(panel)} rows, {panel['pool'].nunique()} pools, "
        f"weeks {', '.join(sorted(panel['week'].unique()))}).",
        "",
        f"Cells tested: {len(tested)} (variable × t × h with a p-value; "
        f"{len(cells)} cells in total, {len(cells) - len(tested)} without enough data: "
        f"fewer than {MIN_WEEKS} weeks with at least {MIN_ROWS_PER_WEEK} trades and "
        "non-constant values).",
        "",
        f"- Cells with Benjamini–Hochberg q < {Q_LIMIT:.2f}: **{n_q}**.",
        f"- Cells whose top decile has mean net return > 0 and a lower bound of the "
        f"week-bootstrap 95% interval > 0: **{len(positive)}**.",
        "",
        "Spearman correlation computed within each week against `y_net_h` (deterministic "
        "0.25 SOL round trip); t = mean / (sd / √weeks). Deciles within each t, ties kept "
        "together. No model.",
        "",
        f"## The {TOP_CELLS} cells with the largest |t|",
        "",
        "| Variable | t (min) | h (min) | weeks | mean ρ | t | q | top decile (n) "
        "| top 95% CI | bottom decile (n) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |",
    ]
    order = tested.assign(abs_t=tested["t_stat"].abs()).sort_values(
        ["abs_t", "variable", "t_min", "h_min"], ascending=[False, True, True, True]
    )
    for row in order.head(TOP_CELLS).itertuples():
        lines.append(
            f"| `{row.variable}` | {row.t_min} | {row.h_min} | {row.weeks} | "
            f"{_num(row.rho_mean)} | {_num(row.t_stat, 2)} | {_num(row.q_value)} | "
            f"{_pct(row.top_mean)} ({row.top_n}) | [{_pct(row.top_ci_low)}, "
            f"{_pct(row.top_ci_high)}] | {_pct(row.bottom_mean)} ({row.bottom_n}) |"
        )
    if len(positive):
        lines += [
            "",
            "## Cells with top decile > 0 and lower bound > 0",
            "",
            "| Variable | t | h | top decile (n) | 95% CI | q |",
            "| --- | ---: | ---: | --- | --- | ---: |",
        ]
        for row in positive.sort_values("top_ci_low", ascending=False).itertuples():
            lines.append(
                f"| `{row.variable}` | {row.t_min} | {row.h_min} | "
                f"{_pct(row.top_mean)} ({row.top_n}) | [{_pct(row.top_ci_low)}, "
                f"{_pct(row.top_ci_high)}] | {_num(row.q_value)} |"
            )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m cryptolab.solana.research.screen", description=__doc__.splitlines()[0]
    )
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(splits.VALIDATION_FLAG, dest="unlock_validation", action="store_true")
    args = parser.parse_args(argv)
    panel = pd.read_parquet(args.panel)
    try:
        check_panel(panel, unlock_validation=args.unlock_validation)
    except splits.SplitRefused as error:
        parser.error(str(error))
    cells = screen(panel)
    args.out.mkdir(parents=True, exist_ok=True)
    cells.to_csv(args.out / "screen_cells.csv", index=False, lineterminator="\n")
    (args.out / "RESUMEN.md").write_text(
        summary_markdown(cells, str(args.panel), panel), encoding="utf-8", newline="\n"
    )
    tested = int(cells["p_value"].notna().sum()) if len(cells) else 0
    print(f"{tested} cells tested, {len(cells)} cells")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
