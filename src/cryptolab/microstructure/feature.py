"""Order-book and trade-flow features for BTCUSDT tick data.

Writes the compact ``full_features_compact_v7`` schema used by the saved datasets.
The intent is that every model input depends only on the past (rolling clipping,
one-tick lag of inter-tick signals, trailing z-scores), but this has not been
verified by prefix tests: the clipping warm-up uses ``bfill`` and some quality
thresholds use whole-day quantiles. See experiments/01_tcn_microstructure/README.md.
"""

import argparse
import glob
import logging
import os

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s][%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("feature_builder_pro_v14")

# 1. Helpers


def safe_div(a, b, eps=1e-12):
    return a / (b + eps)


def zscore_roll(series: pd.Series, window: int = 500) -> pd.Series:
    """
    Z-score rolling CAUSAL:
    - Media/STD se calculan sobre series.shift(1) → solo pasado.
    - The numerator is series(t) - mean(t-1), so the mean excludes the current value.
    """
    lagged = series.shift(1)
    m = lagged.rolling(window=window, min_periods=100).mean()
    s = lagged.rolling(window=window, min_periods=100).std().replace(0, 1e-12)
    z = (series - m) / s
    return z.replace([np.inf, -np.inf], 0.0).fillna(0.0)


def clip_outliers_rolling(s: pd.Series, window: int = 2000, sigma: float = 10.0) -> pd.Series:
    """
    Winsorizado CAUSAL:
    - Mean/STD basadas en s.shift(1) → solo pasado.
    - Clipping en [m - sigma*std, m + sigma*std].
    """
    if s.nunique() <= 2:
        return s
    lagged = s.shift(1)
    m = lagged.rolling(window=window, min_periods=100).mean()
    std = lagged.rolling(window=window, min_periods=100).std().replace(0, 1e-12)
    m = m.fillna(method="bfill").fillna(0.0)
    std = std.fillna(method="bfill").fillna(1.0)
    upper = m + sigma * std
    lower = m - sigma * std
    return s.clip(lower=lower, upper=upper)


def ensure_numeric_df(df: pd.DataFrame, exclude_cols=None) -> pd.DataFrame:
    if exclude_cols is None:
        exclude_cols = []
    for c in df.columns:
        if c in exclude_cols:
            continue
        if df[c].dtype == "object":
            try:
                df[c] = pd.to_numeric(df[c], errors="coerce")
            except Exception:
                df[c] = 0.0
    return df


# 2. Features


def build_depth_arrays(df: pd.DataFrame, top_k: int):
    n = len(df)
    bid_s = np.zeros((n, top_k), dtype=np.float32)
    ask_s = np.zeros((n, top_k), dtype=np.float32)
    bid_p = np.zeros((n, top_k), dtype=np.float32)
    ask_p = np.zeros((n, top_k), dtype=np.float32)

    def get_col_safe(name: str):
        if name in df.columns:
            return df[name].to_numpy(dtype=np.float32)
        return np.zeros(n, dtype=np.float32)

    for i in range(top_k):
        bid_s[:, i] = get_col_safe(f"bid_s_{i}")
        ask_s[:, i] = get_col_safe(f"ask_s_{i}")
        bid_p[:, i] = get_col_safe(f"bid_p_{i}")
        ask_p[:, i] = get_col_safe(f"ask_p_{i}")

    return bid_s, ask_s, bid_p, ask_p


def compute_basic_mid_and_spread(df: pd.DataFrame) -> pd.DataFrame:
    df["mid_price"] = (df.get("bid_p_0", 0.0) + df.get("ask_p_0", 0.0)) / 2.0
    df["spread"] = (df.get("ask_p_0", 0.0) - df.get("bid_p_0", 0.0)).fillna(0.0)
    return df


def compute_depth_aggregates(df, bid_s, ask_s):
    df["depth_bid_sum"] = bid_s.sum(axis=1)
    df["depth_ask_sum"] = ask_s.sum(axis=1)
    df["depth_imbalance"] = safe_div(
        df["depth_bid_sum"] - df["depth_ask_sum"],
        df["depth_bid_sum"] + df["depth_ask_sum"],
    )
    df["depth_ratio"] = safe_div(df["depth_bid_sum"], df["depth_ask_sum"])
    return df


def level_imbalances(df, bid_s, ask_s, top_levels=8):
    L = min(top_levels, bid_s.shape[1])
    for i in range(L):
        a = bid_s[:, i]
        b = ask_s[:, i]
        df[f"imb_level_{i}"] = safe_div(a - b, a + b)
    return df


def slopes_convexity(df, bid_p, ask_p):
    levels = np.arange(bid_p.shape[1], dtype=np.float32)
    m = levels.mean()
    var = ((levels - m) ** 2).sum() + 1e-12
    bid_mean = bid_p.mean(axis=1)
    ask_mean = ask_p.mean(axis=1)

    df["bid_slope"] = safe_div(((bid_p - bid_mean[:, None]) * (levels - m)).sum(axis=1), var)
    df["ask_slope"] = safe_div(((ask_p - ask_mean[:, None]) * (levels - m)).sum(axis=1), var)

    if bid_p.shape[1] >= 3:
        df["bid_convex"] = (bid_p[:, 2:] - 2 * bid_p[:, 1:-1] + bid_p[:, :-2]).sum(axis=1)
        df["ask_convex"] = (ask_p[:, 2:] - 2 * ask_p[:, 1:-1] + ask_p[:, :-2]).sum(axis=1)
    else:
        df["bid_convex"] = 0.0
        df["ask_convex"] = 0.0

    return df


def cumulative_depth_quantiles(df, bid_s, ask_s):
    K = bid_s.shape[1]
    q25 = int(max(1, K * 0.25))
    q50 = int(max(1, K * 0.5))
    total_b = bid_s.sum(axis=1)
    total_a = ask_s.sum(axis=1)

    df["depth_bid_q25"] = safe_div(bid_s[:, :q25].sum(axis=1), total_b)
    df["depth_ask_q25"] = safe_div(ask_s[:, :q25].sum(axis=1), total_a)
    df["depth_bid_q50"] = safe_div(bid_s[:, :q50].sum(axis=1), total_b)
    df["depth_ask_q50"] = safe_div(ask_s[:, :q50].sum(axis=1), total_a)

    return df


def liquidity_voids(df, bid_s, ask_s, thr=0.05):
    tb = bid_s.sum(axis=1)
    ta = ask_s.sum(axis=1)

    df["liquidity_void_bid_count"] = (bid_s < (tb[:, None] * thr)).sum(axis=1)
    df["liquidity_void_ask_count"] = (ask_s < (ta[:, None] * thr)).sum(axis=1)

    df["liquidity_void_bid_bool"] = (df["liquidity_void_bid_count"] > bid_s.shape[1] * 0.5).astype(
        float
    )
    df["liquidity_void_ask_bool"] = (df["liquidity_void_ask_count"] > ask_s.shape[1] * 0.5).astype(
        float
    )

    return df


def compute_aggressor_flow_and_ofi(df, seq_windows=(5, 10, 20)):
    top_bid = df.get("bid_s_0", 0.0)
    top_ask = df.get("ask_s_0", 0.0)

    df["agg_flow_top"] = (top_bid - top_ask).fillna(0.0)

    for w in seq_windows:
        df[f"agg_flow_top_{w}"] = df["agg_flow_top"].rolling(window=w, min_periods=1).sum()

    if "trade_qty" in df.columns and "trade_side" in df.columns:
        df["signed_trade_qty"] = df["trade_qty"] * df["trade_side"]

        for w in seq_windows:
            df[f"agg_flow_{w}"] = df["signed_trade_qty"].rolling(window=w, min_periods=1).sum()
            df[f"agg_flow_abs_{w}"] = df["trade_qty"].rolling(window=w, min_periods=1).sum()

        df["agg_flow_ratio"] = safe_div(df.get("agg_flow_20", 0.0), df.get("agg_flow_abs_20", 1.0))

    return df


def compute_trade_stats(df, seq_windows=(5, 10, 20)):
    if "trade_price" in df.columns and "trade_qty" in df.columns:
        for w in seq_windows:
            q = df["trade_qty"].rolling(w, min_periods=1).sum()
            vw = (df["trade_price"] * df["trade_qty"]).rolling(w, min_periods=1).sum()

            df[f"vwap_{w}"] = safe_div(vw, q)
            df[f"trade_vol_{w}"] = q
            df[f"trade_price_std_{w}"] = (
                df["trade_price"].rolling(w, min_periods=1).std().fillna(0.0)
            )

        df["price_pressure_5"] = safe_div(df.get("vwap_5", 0.0) - df["mid_price"], df["mid_price"])
    else:
        for w in seq_windows:
            df[f"vwap_{w}"] = 0.0
            df[f"trade_vol_{w}"] = 0.0
            df[f"trade_price_std_{w}"] = 0.0
        df["price_pressure_5"] = 0.0

    return df


def realized_vol(df, windows=(5, 10, 20, 40)):
    lr = np.log(df["mid_price"].replace(0, np.nan)).diff().fillna(0.0)
    for w in windows:
        df[f"realized_vol_{w}"] = lr.rolling(w, min_periods=1).std().fillna(0.0)
    return df


def compute_vpin(df, window=20):
    if "trade_qty" in df.columns and "trade_side" in df.columns:
        signed = (df["trade_qty"] * df["trade_side"]).fillna(0.0)
        absvol = df["trade_qty"].abs().fillna(0.0)

        num = signed.rolling(window, min_periods=1).apply(lambda x: np.abs(x.sum()))
        den = absvol.rolling(window, min_periods=1).sum().replace(0, 1e-12)

        df["vpin_20"] = safe_div(num, den)
    else:
        df["vpin_20"] = 0.0
    return df


def microstructure_extras(df, bid_s, ask_s, bid_p, ask_p):
    if "vwap_5" in df.columns:
        df["microprice_dev"] = safe_div(df["mid_price"] - df["vwap_5"], df["mid_price"])
    else:
        df["microprice_dev"] = 0.0

    df["microprice_dev_diff1"] = df["microprice_dev"].diff().fillna(0.0)
    df["microprice_dev_diff5"] = df["microprice_dev"].diff(5).fillna(0.0)

    top_bid = bid_s[:, 0]
    top_ask = ask_s[:, 0]
    rest_bid = bid_s[:, 1:].sum(axis=1)
    rest_ask = ask_s[:, 1:].sum(axis=1)

    df["top_vs_rest_bid"] = safe_div(top_bid, top_bid + rest_bid)
    df["top_vs_rest_ask"] = safe_div(top_ask, top_ask + rest_ask)

    df["depth_imbalance_diff1"] = df["depth_imbalance"].diff().fillna(0.0)
    return df


def compute_regimes(df):
    df["vol_regime"] = 0
    df["liq_regime"] = 0

    if "realized_vol_10" in df.columns and "depth_bid_sum" in df.columns:
        vol_med = df["realized_vol_10"].rolling(window=100, min_periods=50).median().fillna(0.0)
        liq_med = df["depth_bid_sum"].rolling(window=100, min_periods=50).median().fillna(0.0)

        df.loc[df["realized_vol_10"] > 2 * vol_med, "vol_regime"] = 2
        df.loc[
            (df["realized_vol_10"] > 0.8 * vol_med) & (df["realized_vol_10"] <= 2 * vol_med),
            "vol_regime",
        ] = 1

        df.loc[df["depth_bid_sum"] < 0.5 * liq_med, "liq_regime"] = 2
        df.loc[
            (df["depth_bid_sum"] >= 0.5 * liq_med) & (df["depth_bid_sum"] < liq_med),
            "liq_regime",
        ] = 1

    return df


def _pro_features_hft(df, bid_s, ask_s, bid_p, ask_p):
    n = len(df)

    b0 = df["bid_s_0"].astype(float)
    a0 = df["ask_s_0"].astype(float)

    # level-1 queue imbalance at t
    df["l1_queue_imb"] = safe_div(b0 - a0, b0 + a0)

    if "depth_imbalance" in df.columns:
        df["ofi_delta_1"] = df["depth_imbalance"].diff().fillna(0.0)
        df["ofi_cum_20"] = df["ofi_delta_1"].rolling(20, min_periods=1).sum()
        df["ofi_cum_50"] = df["ofi_delta_1"].rolling(50, min_periods=1).sum()
    else:
        df["ofi_delta_1"] = 0.0
        df["ofi_cum_20"] = 0.0
        df["ofi_cum_50"] = 0.0

    den = a0 + b0 + 1e-12
    micro = ((a0 * df["bid_p_0"]) + (b0 * df["ask_p_0"])) / den

    df["microprice"] = micro
    df["micro_accel"] = df["microprice"].diff().rolling(3, min_periods=1).mean().fillna(0.0)
    df["fair_price_dev"] = df["microprice"] - df["mid_price"]

    rel_b_cols = [c for c in df.columns if c.startswith("bid_s_rel_")]
    rel_a_cols = [c for c in df.columns if c.startswith("ask_s_rel_")]

    if rel_b_cols and rel_a_cols:
        rel_b = df[rel_b_cols].to_numpy(dtype=float)
        rel_a = df[rel_a_cols].to_numpy(dtype=float)

        rel_b = rel_b / (rel_b.sum(axis=1, keepdims=True) + 1e-12)
        rel_a = rel_a / (rel_a.sum(axis=1, keepdims=True) + 1e-12)

        ent_b = -(rel_b * np.log(rel_b + 1e-12)).sum(axis=1)
        ent_a = -(rel_a * np.log(rel_a + 1e-12)).sum(axis=1)

        df["depth_entropy_bid"] = ent_b
        df["depth_entropy_ask"] = ent_a

        levels = np.arange(rel_b.shape[1], dtype=float)
        center_b = (rel_b * levels).sum(axis=1)
        center_a = (rel_a * levels).sum(axis=1)

        df["shape_center_bid"] = center_b
        df["shape_center_ask"] = center_a

        width_b = (rel_b * (levels - center_b[:, None]) ** 2).sum(axis=1)
        width_a = (rel_a * (levels - center_a[:, None]) ** 2).sum(axis=1)

        df["shape_width_bid"] = width_b
        df["shape_width_ask"] = width_a
    else:
        df["depth_entropy_bid"] = 0.0
        df["depth_entropy_ask"] = 0.0
        df["shape_center_bid"] = 0.0
        df["shape_center_ask"] = 0.0
        df["shape_width_bid"] = 0.0
        df["shape_width_ask"] = 0.0

    if "depth_imbalance" in df.columns:
        df["imbalance_grad_1"] = df["depth_imbalance"].diff().fillna(0.0)
    else:
        df["imbalance_grad_1"] = 0.0

    if bid_p.shape[1] >= 2 and ask_p.shape[1] >= 2:
        df["lvl_spread_01"] = ask_p[:, 1] - bid_p[:, 1]
    else:
        df["lvl_spread_01"] = 0.0

    if bid_p.shape[1] >= 3 and ask_p.shape[1] >= 3:
        df["lvl_spread_02"] = ask_p[:, 2] - bid_p[:, 2]
    else:
        df["lvl_spread_02"] = 0.0

    s = df["spread"]
    reg = np.zeros(n, dtype=np.int64)
    reg[s > 0.5] = 1
    reg[s > 1.0] = 2
    df["spread_regime"] = reg.astype(float)

    dmid = df["mid_price"].diff().abs().fillna(0.0)
    total_depth = (df["depth_bid_sum"] + df["depth_ask_sum"]).replace(0.0, 1e-12)

    df["hidden_liq_proxy"] = safe_div(dmid, total_depth)

    if "trade_qty" in df.columns:
        df["impact_now"] = safe_div(dmid, df["trade_qty"].replace(0.0, 1e-12))
    else:
        df["impact_now"] = 0.0

    return df


# 3. Compact schema


def build_compact_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compact schema HFT-grade:
    - Static book shape at t (no lag needed).
    - Z-scores of the one-tick-lagged signals and of volatility and aggressor flow.
    - mid_price and timestamp are kept for targets and the mask, not as inputs.
    """

    wanted_cols = [
        # 1) static book shape
        "ask_s_rel_0",
        "ask_s_rel_1",
        "ask_s_rel_2",
        "ask_s_rel_3",
        "ask_s_rel_4",
        "ask_s_rel_5",
        "bid_s_rel_0",
        "bid_s_rel_1",
        "bid_s_rel_2",
        "bid_s_rel_3",
        "bid_s_rel_4",
        "bid_s_rel_5",
        # 2) entropy and global shape
        "depth_entropy_ask",
        "depth_entropy_bid",
        "shape_center_ask",
        "shape_center_bid",
        "shape_width_ask",
        "shape_width_bid",
        # 3) one-tick-lagged microstructure z-scores
        "depth_imbalance_tlag1_z",
        "l1_queue_imb_tlag1_z",
        "microprice_dev_tlag1_z",
        "micro_accel_tlag1_z",
        "fair_price_dev_tlag1_z",
        "impact_now_tlag1_z",
        "ofi_cum_20_tlag1_z",
        "depth_bid_q25_tlag1_z",
        "depth_ask_q25_tlag1_z",
        "depth_bid_q50_tlag1_z",
        "depth_ask_q50_tlag1_z",
        # 4) volatility
        "realized_vol_10_z",
        "realized_vol_10_z_lag1",
        "realized_vol_10_z_lag5",
        "realized_vol_10_z_lag10",
        # 5) aggressor flow (normalised)
        "agg_flow_top_z",
        "agg_flow_top_z_lag1",
        "agg_flow_top_z_lag5",
        "agg_flow_top_z_lag10",
        # 6) other features
        "spread_regime",
        "spread_z",
        "top_vs_rest_bid",
        "top_vs_rest_ask",
        "trade_price_std_5_z",
        "vpin_20_z",
        "liquidity_void_ask_bool",
        "liquidity_void_bid_bool",
        # 7) needed for targets and the mask; not model inputs
        "mid_price",
        "timestamp",
    ]

    # drop duplicated columns
    wanted_cols = sorted(set(wanted_cols))

    final_data = {}
    for col in wanted_cols:
        if col in df.columns:
            final_data[col] = df[col]
        else:
            # missing columns are filled with 0 to keep the schema
            final_data[col] = 0.0

    compact = pd.DataFrame(final_data)

    # float32 to halve memory
    # Epoch timestamps in float32 lose minutes of precision. Keep their dtype.
    fcols = compact.select_dtypes(include=["float64"]).columns.difference(["timestamp"])
    compact[fcols] = compact[fcols].astype("float32")

    return compact


# 4. Pipeline


def process_file(
    path: str, output_folder: str, top_k: int = 20, seq_windows=(5, 10, 20), debug: bool = False
) -> str:

    logger.info(f"[FeatureBuilder] Processing: {path}")

    df = pd.read_parquet(path)

    if "timestamp" in df.columns:
        df = df.sort_values("timestamp").reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    # tick index, for checks
    df["tick_idx"] = np.arange(len(df), dtype=np.int32)

    # numeric clean-up
    for col in df.columns:
        if col != "timestamp":
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    # forward-fill the book
    book_cols = [c for c in df.columns if c.startswith("bid_") or c.startswith("ask_")]
    if book_cols:
        df[book_cols] = df[book_cols].ffill().fillna(0.0)

    # rolling clipping of tails (sizes, prices, trade_qty)
    raw_tail_cols = [
        c
        for c in df.columns
        if any(k in c for k in ["trade_qty", "bid_s_", "ask_s_", "bid_p_", "ask_p_"])
    ]
    for c in raw_tail_cols:
        df[c] = clip_outliers_rolling(df[c], window=2000, sigma=15.0)

    # feature engineering

    df = compute_basic_mid_and_spread(df)

    bid_s, ask_s, bid_p, ask_p = build_depth_arrays(df, top_k)

    df = compute_depth_aggregates(df, bid_s, ask_s)
    df = level_imbalances(df, bid_s, ask_s, top_levels=min(8, top_k))
    df = slopes_convexity(df, bid_p, ask_p)
    df = cumulative_depth_quantiles(df, bid_s, ask_s)
    df = liquidity_voids(df, bid_s, ask_s)

    # relative depth (local shape)
    if "depth_bid_sum" in df.columns:
        tot_b = df["depth_bid_sum"].replace(0.0, 1e-12).to_numpy()
        tot_a = df["depth_ask_sum"].replace(0.0, 1e-12).to_numpy()

        bid_s_rel = bid_s / tot_b[:, None]
        ask_s_rel = ask_s / tot_a[:, None]

        for i in range(min(6, bid_s_rel.shape[1])):
            df[f"bid_s_rel_{i}"] = bid_s_rel[:, i]
            df[f"ask_s_rel_{i}"] = ask_s_rel[:, i]

    df = compute_aggressor_flow_and_ofi(df, seq_windows)
    df = compute_trade_stats(df, seq_windows)
    df = realized_vol(df)
    df = compute_vpin(df)
    df = microstructure_extras(df, bid_s, ask_s, bid_p, ask_p)
    df = compute_regimes(df)
    df = _pro_features_hft(df, bid_s, ask_s, bid_p, ask_p)

    # A) basic lags of raw series
    lag_cols = [
        "mid_price",
        "depth_imbalance",
        "agg_flow_20",
        "realized_vol_10",
        "vwap_5",
        "microprice_dev",
        "fair_price_dev",
    ]
    for c in lag_cols:
        if c in df.columns:
            df[c + "_lag1"] = df[c].shift(1).fillna(0.0)
            df[c + "_lag5"] = df[c].shift(5).fillna(0.0)
            df[c + "_lag10"] = df[c].shift(10).fillna(0.0)

    # B) shift signals from t to t-1 before normalising
    alpha_shift_list = [
        # book and microstructure signals
        "depth_imbalance",
        "l1_queue_imb",
        "microprice_dev",
        "micro_accel",
        "fair_price_dev",
        "impact_now",
        "ofi_cum_20",
        "depth_bid_q25",
        "depth_ask_q25",
        "depth_bid_q50",
        "depth_ask_q50",
    ]

    for c in alpha_shift_list:
        if c in df.columns:
            df[c + "_tlag1"] = df[c].shift(1).fillna(0.0)

    # C) trailing z-scores
    selected_norm = [
        # slow-moving depth and structure
        "depth_bid_sum",
        "depth_ask_sum",
        "bid_slope",
        "ask_slope",
        "spread",
        # slow-moving flow and microstructure
        "vpin_20",
        "trade_price_std_5",
        "agg_flow_top",
        "agg_flow_20",
        "price_pressure_5",
        "realized_vol_10",
        # lagged signals (tlag1) to z-scores
        "depth_imbalance_tlag1",
        "microprice_dev_tlag1",
        "l1_queue_imb_tlag1",
        "micro_accel_tlag1",
        "fair_price_dev_tlag1",
        "ofi_cum_20_tlag1",
        "impact_now_tlag1",
        "depth_bid_q25_tlag1",
        "depth_ask_q25_tlag1",
        "depth_bid_q50_tlag1",
        "depth_ask_q50_tlag1",
    ]

    for c in selected_norm:
        if c in df.columns:
            df[c + "_z"] = zscore_roll(df[c], window=1000)

    # lags of the already normalised realized_vol_10_z and agg_flow_top_z
    for lag in [1, 5, 10]:
        if "realized_vol_10_z" in df.columns:
            df[f"realized_vol_10_z_lag{lag}"] = df["realized_vol_10_z"].shift(lag).fillna(0.0)
        if "agg_flow_top_z" in df.columns:
            df[f"agg_flow_top_z_lag{lag}"] = df["agg_flow_top_z"].shift(lag).fillna(0.0)

    # spread_z simple
    if "spread" in df.columns:
        df["spread_z"] = zscore_roll(df["spread"], window=1000)

    # vpin_20_z
    if "vpin_20" in df.columns:
        df["vpin_20_z"] = zscore_roll(df["vpin_20"], window=1000)

    # trade_price_std_5_z
    if "trade_price_std_5" in df.columns:
        df["trade_price_std_5_z"] = zscore_roll(df["trade_price_std_5"], window=1000)

    df = ensure_numeric_df(df, exclude_cols=["timestamp"])

    compact = build_compact_df(df)

    base = os.path.basename(path).replace(".parquet", "")
    os.makedirs(output_folder, exist_ok=True)

    out_comp = os.path.join(output_folder, base + "_full_features_compact_v7.parquet")
    compact.to_parquet(out_comp, index=False)

    logger.info(
        f"[FeatureBuilder] Saved {out_comp} rows={len(compact)} cols={len(compact.columns)}"
    )

    return out_comp


# MAIN


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_folder", type=str, default="data/raw_merged/BTCUSDT/2025-12-10/")
    parser.add_argument("--output_folder", type=str, default="data/features/BTCUSDT")
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--seq_windows", type=str, default="5,10,20")
    parser.add_argument("--limit_files", type=int, default=None)
    parser.add_argument("--debug", type=int, default=0)
    args = parser.parse_args()

    os.makedirs(args.output_folder, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.input_folder, "*.parquet")))
    if not files:
        logger.error("No files found in input_folder.")
        return

    seq_windows = [int(x) for x in args.seq_windows.split(",")]

    for i, f in enumerate(files, 1):
        try:
            process_file(
                f,
                args.output_folder,
                top_k=args.top_k,
                seq_windows=seq_windows,
                debug=bool(args.debug),
            )
        except Exception as e:
            logger.exception(f"Failed on {f}: {e}")

        if args.limit_files and i >= args.limit_files:
            break

    logger.info("All done.")


if __name__ == "__main__":
    main()
