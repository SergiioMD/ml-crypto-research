"""Causal tick backtest with a verified model input contract.

A decision observed at tick t is filled at mid[t+1]. It starts earning PnL
on the following interval. Each trade fixes quantity using current equity;
fees and slippage are charged on actual entry/exit notional. Final positions
are liquidated. This is a simplified mid-price execution model, not a fill simulator.
"""

import argparse
import glob
import hashlib
import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cryptolab.microstructure.model_artifacts import feature_matrix, load_model

FEE_PCT = 0.0004
SLIPPAGE_PCT = 0.0001
CAPITAL_INICIAL = 10_000.0
SMOOTH_SPAN = 200
DEFAULT_THRESHOLD = 2.0
BATCH_INFER_SIZE = 256
MIN_TICKS_BETWEEN_TRADES = 3
TRADE_COLUMNS = [
    "Entry Time",
    "Exit Time",
    "Entry Tick",
    "Exit Tick",
    "Side",
    "Entry Price",
    "Exit Price",
    "Quantity",
    "Gross PnL",
    "Costs",
    "PnL",
    "Duration",
]


def smooth_signal(signal, span=SMOOTH_SPAN):
    if span < 1:
        raise ValueError("span must be positive")
    return pd.Series(signal, dtype=float).ewm(span=span, adjust=False).mean().to_numpy()


def zscore(signal, window=2000, min_periods=200):
    """Standardize against strictly past observations; warmup produces zero."""
    series = pd.Series(signal, dtype=float)
    history = series.shift(1).rolling(window, min_periods=min_periods)
    mean, std = history.mean(), history.std(ddof=0)
    return (
        ((series - mean) / std.where(std > 1e-12))
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .to_numpy()
    )


def positions_from_predictions(
    reg,
    cls,
    aux,
    seq_len,
    threshold=DEFAULT_THRESHOLD,
    smooth_span=SMOOTH_SPAN,
    z_window=2000,
    z_min_periods=200,
    min_ticks=MIN_TICKS_BETWEEN_TRADES,
    use_cls_filter=True,
    use_aux_filter=True,
):
    """Return executable positions, with a one-tick delay and no warmup trades."""
    if not np.isfinite(threshold) or threshold <= 0 or min_ticks < 1:
        raise ValueError("threshold must be positive and min_ticks >= 1")
    if seq_len < 1 or not 2 <= z_min_periods <= z_window:
        raise ValueError("Invalid sequence length or z-score history")
    arrays = [np.asarray(v, dtype=float) for v in (reg, cls, aux)]
    if any(v.ndim != 1 for v in arrays) or len({len(v) for v in arrays}) != 1:
        raise ValueError("Predictions must be aligned one-dimensional arrays")
    if not all(np.isfinite(v).all() for v in arrays):
        raise ValueError("Nonfinite model predictions")
    reg, cls, aux = arrays
    decision = np.zeros(len(reg), dtype=np.int8)
    start = seq_len - 1
    if start >= len(reg):
        return decision
    # Only actual predictions enter smoothing/history, never the padded prefix.
    z = zscore(smooth_signal(reg[start:], smooth_span), z_window, z_min_periods)
    direction = np.where(z > threshold, 1, np.where(z < -threshold, -1, 0))
    if use_cls_filter:
        direction = np.where(np.sign(cls[start:]) == direction, direction, 0)
    if use_aux_filter:
        direction = np.where(np.sign(aux[start:]) == direction, direction, 0)
    decision[start:] = direction
    executed = np.zeros(len(reg), dtype=np.int8)
    last_fill = -min_ticks
    for t in range(1, len(reg)):
        desired = decision[t - 1]
        previous = executed[t - 1]
        if desired != previous and t - last_fill >= min_ticks:
            executed[t] = desired
            last_fill = t
        else:
            executed[t] = previous
    return executed


def simulate_positions(
    price, signal, ts=None, capital=CAPITAL_INICIAL, fee_pct=FEE_PCT, slippage_pct=SLIPPAGE_PCT
):
    """Simulate positions filled at each tick, then held until the next fill.

    Uses fixed units per trade and 1x entry exposure for long and short. Slippage
    is an explicit notional cost. Returns post-fill equity and reconciled trades.
    """
    price = np.asarray(price, dtype=float)
    signal = np.asarray(signal)
    if price.ndim != 1 or not len(price) or not np.isfinite(price).all() or (price <= 0).any():
        raise ValueError("Prices must be a nonempty positive finite series")
    if signal.shape != price.shape or not np.isin(signal, [-1, 0, 1]).all():
        raise ValueError("Positions must align with prices and be -1, 0 or 1")
    if (
        not np.isfinite([capital, fee_pct, slippage_pct]).all()
        or capital <= 0
        or min(fee_pct, slippage_pct) < 0
    ):
        raise ValueError("Invalid capital or costs")
    rate = fee_pct + slippage_pct
    if rate >= 1:
        raise ValueError("Total per-side cost must be below 100%")
    ts = np.arange(len(price)) if ts is None else np.asarray(ts)
    if ts.shape != price.shape:
        raise ValueError("Timestamps must align with prices")
    # No new position at the final observation; liquidate existing exposure.
    fills = signal.astype(np.int8, copy=True)
    fills[-1] = 0
    changes = np.flatnonzero(np.diff(fills, prepend=0))
    equity = np.full(len(price), capital, dtype=float)
    records = []
    cash = float(capital)
    side, entry = 0, 0
    quantity = entry_fee = entry_equity = 0.0
    last_event = 0
    for i in changes:
        if side:
            # Mark the held position from its entry through its exit tick.
            segment = (
                entry_equity - entry_fee + side * quantity * (price[entry : i + 1] - price[entry])
            )
            if (segment <= 0).any():
                raise ValueError("Equity exhausted: margin/liquidation modelling required")
            equity[entry : i + 1] = segment
            gross = side * quantity * (price[i] - price[entry])
            exit_fee = quantity * price[i] * rate
            cash = float(segment[-1] - exit_fee)
            pnl = gross - entry_fee - exit_fee
            records.append(
                dict(
                    zip(
                        TRADE_COLUMNS,
                        [
                            ts[entry],
                            ts[i],
                            entry,
                            int(i),
                            "LONG" if side == 1 else "SHORT",
                            price[entry],
                            price[i],
                            quantity,
                            gross,
                            entry_fee + exit_fee,
                            pnl,
                            i - entry,
                        ],
                    )
                )
            )
            side = 0
        else:
            equity[last_event : i + 1] = cash
        if cash <= 0:
            raise ValueError("Equity exhausted after costs")
        equity[i] = cash
        last_event = i
        if fills[i]:
            side, entry = int(fills[i]), int(i)
            entry_equity = cash
            # Reserve entry costs within current equity, avoiding implicit leverage.
            quantity = cash / (price[i] * (1 + rate))
            entry_fee = quantity * price[i] * rate
            equity[i] = cash - entry_fee
    equity[last_event:] = cash
    trades = pd.DataFrame(records, columns=TRADE_COLUMNS)
    if not np.isclose(equity[-1] - capital, trades["PnL"].sum(), rtol=1e-9, atol=1e-7):
        raise RuntimeError("Trade ledger and equity do not reconcile")
    return {
        "equity": equity,
        "trades": trades,
        "signal": fills,
        "price": price,
        "ts": ts,
        "metrics": calculate_metrics(trades, equity, capital),
    }


def calculate_metrics(trades, equity, capital=CAPITAL_INICIAL):
    pnl = trades["PnL"]
    gross_profit = float(pnl[pnl > 0].sum())
    gross_loss = float(-pnl[pnl < 0].sum())
    peak = np.maximum.accumulate(np.r_[capital, equity])
    drawdown = np.r_[capital, equity] / peak - 1
    return {
        "Net PnL": float(equity[-1] - capital),
        "ROI": float((equity[-1] / capital - 1) * 100),
        "Win Rate": float((pnl > 0).mean() * 100) if len(pnl) else 0.0,
        "Profit Factor": gross_profit / gross_loss if gross_loss else None,
        "Max Drawdown": float(drawdown.min() * 100),
        "Total Trades": len(trades),
        "Avg Trade": float(pnl.mean()) if len(pnl) else 0.0,
        "Costs": float(trades["Costs"].sum()),
        "Final Equity": float(equity[-1]),
    }


class Backtester:
    def __init__(self, model_path, device="cuda", **signal_options):
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self.device = device
        self.model, self.checkpoint = load_model(model_path, device)
        self.model_feat_dim = self.checkpoint["feat_dim"]
        self.model_seq_len = self.checkpoint["seq_len"]
        self.feature_names = self.checkpoint["feature_names"]
        self.signal_options = dict(
            smooth_span=SMOOTH_SPAN,
            z_window=2000,
            z_min_periods=200,
            min_ticks=MIN_TICKS_BETWEEN_TRADES,
            use_cls_filter=True,
            use_aux_filter=True,
        )
        self.signal_options.update(signal_options)
        if "recovery" in self.checkpoint:
            warnings.warn(
                "Legacy checkpoint: feature values/order verified; historical feature causality is unverified.",
                stacklevel=2,
            )

    def get_signal(self, df, threshold=None, batch_size=BATCH_INFER_SIZE):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        x = feature_matrix(df, self.feature_names)
        n = len(x)
        predictions = [np.zeros(n, dtype=np.float32) for _ in range(3)]
        if n < self.model_seq_len:
            return np.zeros(n, dtype=np.int8)
        # Copy only each inference batch, keeping total window storage bounded.
        windows = np.lib.stride_tricks.sliding_window_view(x, self.model_seq_len, axis=0).transpose(
            0, 2, 1
        )
        with torch.inference_mode():
            for start in range(0, len(windows), batch_size):
                batch = torch.from_numpy(windows[start : start + batch_size].copy()).to(self.device)
                output = self.model(batch)
                offset = start + self.model_seq_len - 1
                for dest, pred in zip(predictions, output):
                    values = pred.detach().cpu().numpy().reshape(-1)
                    dest[offset : offset + len(values)] = values
                done = min(start + batch_size, len(windows))
                if len(windows) >= 100000 and (
                    done // 100000 != start // 100000 or done == len(windows)
                ):
                    print(
                        f"Inference: {done:,}/{len(windows):,} windows ({done / len(windows):.1%})",
                        flush=True,
                    )
        return positions_from_predictions(
            *predictions,
            self.model_seq_len,
            threshold=DEFAULT_THRESHOLD if threshold is None else threshold,
            **self.signal_options,
        )

    def run_frame(self, df, threshold=None, batch_size=BATCH_INFER_SIZE, execution_df=None):
        if df.empty:
            raise ValueError("Empty input data")
        if "timestamp" in df:
            ts = df["timestamp"].to_numpy()
            if pd.isna(ts).any() or not pd.Index(ts).is_monotonic_increasing:
                raise ValueError(
                    "Timestamps must be nondecreasing and non-null; row order breaks ties"
                )
        else:
            ts = np.arange(len(df))
        prices_frame = df if execution_df is None else execution_df
        if execution_df is not None:
            if (
                len(execution_df) != len(df)
                or "timestamp" not in df
                or "timestamp" not in execution_df
            ):
                raise ValueError("Execution data must have aligned rows and timestamps")
            raw_ts = execution_df["timestamp"].to_numpy()
            if (
                not np.isfinite(raw_ts).all()
                or not pd.Index(raw_ts).is_monotonic_increasing
                or not np.array_equal(raw_ts.astype(ts.dtype), ts)
            ):
                raise ValueError("Execution timestamps/order do not match feature rows")
            ts = raw_ts
        elif "timestamp" in df and df["timestamp"].dtype == np.float32:
            warnings.warn(
                "Float32 timestamps have lost precision; use raw execution data. Tick IDs remain exact.",
                stacklevel=2,
            )
        if "mid_price" in prices_frame:
            price = prices_frame["mid_price"].to_numpy()
        elif {"bid_p_0", "ask_p_0"}.issubset(prices_frame.columns):
            price = (prices_frame["bid_p_0"] + prices_frame["ask_p_0"]).to_numpy() / 2
        else:
            raise ValueError("Missing mid_price or best bid/ask")
        result = simulate_positions(price, self.get_signal(df, threshold, batch_size), ts)
        result["df"] = df
        return result

    def run_backtest(
        self,
        parquet_path,
        threshold=None,
        batch_size=BATCH_INFER_SIZE,
        max_rows=None,
        execution_path=None,
    ):
        import pyarrow.parquet as pq

        if max_rows is not None:
            if max_rows < 1:
                raise ValueError("max_rows must be positive")
            parquet = pq.ParquetFile(parquet_path)
            batches = []
            remaining = max_rows
            for batch in parquet.iter_batches(batch_size=min(max_rows, 65536)):
                batch = batch.slice(0, remaining)
                batches.append(batch)
                remaining -= len(batch)
                if remaining <= 0:
                    break
            import pyarrow as pa

            df = pa.Table.from_batches(batches, schema=parquet.schema_arrow).to_pandas()
        else:
            df = pd.read_parquet(parquet_path)
        execution = None
        if execution_path is not None:
            if (
                pq.ParquetFile(execution_path).metadata.num_rows
                != pq.ParquetFile(parquet_path).metadata.num_rows
            ):
                raise ValueError("Raw and feature files have different row counts")
            execution = pd.read_parquet(execution_path, columns=["timestamp", "bid_p_0", "ask_p_0"])
            # Reproduce the legacy builder's sort, including its tie ordering.
            execution = execution.sort_values("timestamp").reset_index(drop=True)
            execution = execution.iloc[: len(df)]
        return self.run_frame(df, threshold, batch_size, execution_df=execution)

    def generate_dashboard(self, result, filename="dashboard.html"):
        try:
            import plotly.graph_objects as go
            from plotly.subplots import make_subplots
        except ImportError:
            warnings.warn("Plotly unavailable; CSV and JSON results are still saved", stacklevel=2)
            return
        n = len(result["equity"])
        idx = np.unique(np.r_[np.arange(0, n, max(1, n // 60000)), n - 1])
        x = result["ts"][idx]
        if "timestamp" in result["df"]:
            x = pd.to_datetime(x, unit="ms")
        fig = make_subplots(
            rows=4,
            cols=1,
            shared_xaxes=False,
            subplot_titles=("Equity (USD)", "Mid price", "Executed position", "Trade PnL (USD)"),
        )
        for row, key in enumerate(["equity", "price", "signal"], start=1):
            fig.add_trace(go.Scattergl(x=x, y=result[key][idx], name=key), row=row, col=1)
        fig.add_trace(go.Histogram(x=result["trades"]["PnL"], name="PnL"), row=4, col=1)
        # The histogram has a monetary x-axis, separate from the time series.
        for row in (2, 3):
            fig.update_xaxes(matches="x", row=row, col=1)
        summary = " | ".join(
            f"{key}: {value:.4g}" if isinstance(value, float) else f"{key}: {value}"
            for key, value in result["metrics"].items()
        )
        label = result.get("execution_label", "Tick backtest - simplified mid-price execution")
        fig.update_layout(
            template="plotly_dark",
            height=1000,
            title=dict(text=label + "<br><sup>" + summary + "</sup>"),
            showlegend=False,
        )
        fig.write_html(filename, include_plotlyjs=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", help="Legacy TCN diagnostic backtest")
    mode.add_argument(
        "--cost_aware",
        action="store_true",
        help="Train/select the raw-data cost-aware research baseline",
    )
    mode.add_argument(
        "--afml_events",
        action="store_true",
        help="CUSUM/triple-barrier/meta-label research on local order books",
    )
    mode.add_argument(
        "--afml_spot",
        action="store_true",
        help="Long-only spot research with 2025 selection and 2026 evaluation",
    )
    mode.add_argument(
        "--retail_value",
        action="store_true",
        help="Development-only net payoff / ETH context research at retail costs",
    )
    mode.add_argument(
        "--meme_research",
        action="store_true",
        help="Registered multi-asset meme study with settled funding",
    )
    parser.add_argument("--raw_root", default="data/raw_merged/BTCUSDT")
    parser.add_argument("--data_glob")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--report_dir")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch_size", type=int, default=BATCH_INFER_SIZE)
    parser.add_argument(
        "--max_rows", type=int, help="Smoke test only: use the first N rows per file"
    )
    parser.add_argument(
        "--execution_data",
        help="Original raw parquet for prices and timestamps; one feature file per invocation",
    )
    args = parser.parse_args()
    if args.meme_research:
        from cryptolab.afml.run_memes import run

        run(args.report_dir or "reports/02_afml_events/meme_alternative_new")
        return
    if args.retail_value:
        from cryptolab.afml.run_expected_value import run

        run(args.report_dir or "reports/02_afml_events/retail_value_new")
        return
    if args.afml_events:
        from cryptolab.afml.run_events import run

        run(args.raw_root, args.report_dir or "reports/02_afml_events/afml_events_new")
        return
    if args.afml_spot:
        from cryptolab.afml.run_candles import run

        run(args.report_dir or "reports/02_afml_events/afml_spot_new")
        return
    if args.cost_aware:
        from cryptolab.microstructure.cost_aware import run_experiment

        run_experiment(
            args.raw_root, args.report_dir or "reports/01_tcn_microstructure/cost_aware_new"
        )
        return
    if not args.data_glob or not args.execution_data:
        parser.error("Legacy --model mode requires --data_glob and --execution_data")
    args.report_dir = args.report_dir or "reports"
    files = sorted(glob.glob(args.data_glob))
    if not files:
        parser.error("No files matched data_glob")
    if len(files) != 1:
        parser.error("Use one feature file with its corresponding --execution_data raw file")
    os.makedirs(args.report_dir, exist_ok=True)
    bt = Backtester(args.model, device=args.device)
    for path in files:
        result = bt.run_backtest(
            path, args.threshold, args.batch_size, args.max_rows, args.execution_data
        )
        base = os.path.splitext(os.path.basename(path))[0]
        bt.generate_dashboard(result, os.path.join(args.report_dir, f"REPORT_{base}.html"))
        result["trades"].to_csv(os.path.join(args.report_dir, f"TRADES_{base}.csv"), index=False)
        metrics = dict(
            metrics=result["metrics"],
            rows=len(result["price"]),
            model=args.model,
            data=path,
            threshold=args.threshold,
            model_sha256=hashlib.sha256(Path(args.model).read_bytes()).hexdigest(),
            model_config=bt.checkpoint["model_config"],
            feature_names=bt.feature_names,
            signal_options=bt.signal_options,
            device=str(bt.device),
            batch_size=args.batch_size,
            execution_data=args.execution_data,
            alignment="Legacy timestamp sort and row counts; timestamps match after original dtype cast",
            partial=args.max_rows is not None,
            execution="1-tick latency, fixed quantity, 1x entry notional, terminal liquidation",
            fee_pct=FEE_PCT,
            slippage_pct=SLIPPAGE_PCT,
            feature_causality_verified=False,
            evaluation="Diagnostic only; not an independent held-out test",
        )
        with open(
            os.path.join(args.report_dir, f"METRICS_{base}.json"), "w", encoding="utf-8"
        ) as handle:
            json.dump(metrics, handle, indent=2, allow_nan=False)
        print(json.dumps(metrics, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
