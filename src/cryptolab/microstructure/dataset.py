"""Targets, validity mask and memmap-indexed sequence datasets for the TCN.

One dataset per day: a flat feature matrix plus the start index of every valid
window, so windows are sliced on demand instead of being materialised.
"""

import glob
import json
import os

import numpy as np
import pandas as pd

# Utils


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def rolling_std_fast(x: np.ndarray, window: int = 200) -> np.ndarray:
    """Trailing rolling std in O(N) from cumulative sums.

    The first ``window`` values use the std of the whole first block, which looks
    ahead. This leak is kept so that the saved datasets can be reproduced.
    """
    x = x.astype(np.float64)
    N = len(x)
    if N == 0:
        return np.zeros(0, dtype=np.float64)

    cs = np.cumsum(x)
    cs2 = np.cumsum(x * x)
    out = np.zeros(N, dtype=np.float64)

    w0 = min(window, N)
    out[:w0] = np.std(x[:w0])

    if window < N:
        num = cs[window:] - cs[:-window]
        num2 = cs2[window:] - cs2[:-window]
        mean = num / window
        var = (num2 / window) - mean * mean
        out[window:] = np.sqrt(np.maximum(var, 1e-12))

    out[out == 0] = 1e-6
    return out


# Targets: reg_multi_norm, cls_vol075, aux_flow


def build_targets(df: pd.DataFrame, H_reg=(45, 50, 55), H_cls: int = 45):
    """Build the three training targets.

    - reg_multi_norm: mean log return over the ``H_reg`` horizons, divided by volatility
    - cls_vol075: -1/0/+1 depending on whether the return exceeds 0.75 * volatility
    - aux_flow: -1/0/+1 sign of the aggressor flow at t (|z| > 1, or beyond the day's
      75th percentile of |flow| when only the raw series exists)
    """

    # 1) mid & log-mid
    if "mid_price" in df.columns:
        mid = df["mid_price"].values.astype(np.float64)
    else:
        # fallback: mid from the best quotes
        mid = ((df["bid_p_0"] + df["ask_p_0"]) / 2.0).values.astype(np.float64)

    log_mid = np.log(mid + 1e-12)

    # 2) rolling volatility of log returns (see rolling_std_fast for the warm-up)
    lr = np.diff(log_mid, prepend=log_mid[0])
    vol = rolling_std_fast(lr, window=200)
    vol = np.maximum(vol, 1e-5)

    # 3) multi-horizon returns for the regression target
    Hs = list(H_reg)
    weights = np.array([0.25, 0.5, 0.25], dtype=np.float64)
    weights = weights / weights.sum()

    rets = {}
    N = len(log_mid)
    for H in Hs:
        r = np.roll(log_mid, -H) - log_mid
        r[-H:] = 0.0
        rets[H] = r

    ret_multi = np.zeros(N, dtype=np.float64)
    for w, H in zip(weights, Hs):
        ret_multi += w * rets[H]

    reg_multi_norm = np.clip(ret_multi / vol, -5.0, 5.0).astype(np.float32)

    # 4) cls_vol075 at horizon H_cls
    r_cls = np.roll(log_mid, -H_cls) - log_mid
    r_cls[-H_cls:] = 0.0
    thr = 0.75 * vol

    cls = np.zeros(N, dtype=np.float32)
    cls[r_cls > thr] = 1.0
    cls[r_cls < -thr] = -1.0
    cls_vol075 = cls

    # 5) auxiliary target: aggressor flow state at t
    if "agg_flow_top_z" in df.columns:
        flow = df["agg_flow_top_z"].values.astype(np.float64)
        thr_high = 1.0
        thr_low = -1.0
    elif "agg_flow_top" in df.columns:
        flow = df["agg_flow_top"].values.astype(np.float64)
        thr_abs = np.percentile(np.abs(flow), 75)
        thr_high = thr_abs
        thr_low = -thr_abs
    else:
        print("Warning: neither agg_flow_top nor agg_flow_top_z found; aux target set to 0.")
        flow = np.zeros(len(mid), dtype=np.float64)
        thr_high = 999999.0
        thr_low = -999999.0

    aux = np.zeros(len(mid), dtype=np.float32)
    aux[flow > thr_high] = 1.0
    aux[flow < thr_low] = -1.0
    aux_flow = aux

    # 6) mask of rows whose future is fully observed
    max_H = max(max(Hs), H_cls)
    valid_future = np.ones(N, dtype=bool)
    valid_future[-max_H:] = False

    return {
        "reg_multi_norm": reg_multi_norm,
        "cls_vol075": cls_vol075,
        "aux_flow": aux_flow,
        "valid_future": valid_future,
    }


# Per-tick quality mask


def build_mask(df: pd.DataFrame, valid_future: np.ndarray) -> np.ndarray:
    """Boolean mask (N,) of rows that may end an input sequence."""
    N = len(df)
    mask = np.ones(N, dtype=bool)

    # regular timestamps
    if "timestamp" in df.columns:
        ts = df["timestamp"].values
        dt = np.diff(ts, prepend=ts[0])
        mask &= dt < 300_000  # gaps of at least 300 ms invalidate the row
    else:
        ts = None

    # reasonable spread
    if "spread" in df.columns:
        spread = df["spread"].values.astype(np.float64)
        mask &= spread < 1.0

    # enough depth
    if "depth_bid_sum" in df.columns and "depth_ask_sum" in df.columns:
        depth = (df["depth_bid_sum"].values + df["depth_ask_sum"].values).astype(np.float64)
        q5 = np.percentile(depth, 5)
        mask &= depth > q5

    # no extreme jumps
    if "bid_p_0" in df.columns and "ask_p_0" in df.columns:
        mid = ((df["bid_p_0"] + df["ask_p_0"]) / 2.0).values.astype(np.float64)
        log_mid = np.log(mid + 1e-12)
        lr_abs = np.abs(np.diff(log_mid, prepend=log_mid[0]))
        thr_j = np.quantile(lr_abs, 0.9995)
        mask &= lr_abs < thr_j

    # future available
    mask &= valid_future

    return mask


# Indexed Dataset (memmap)


def build_indexed_dataset(
    X: np.ndarray, targets: dict, mask: np.ndarray, seq_len: int, out_dir: str
):
    """Write an indexed dataset to ``out_dir``.

    - X_flat.dat: flat features (N, F)
    - indices.dat: start index of each valid sequence (N_seq,)
    - y_*_flat.dat: flat targets (N,)
    - meta.json
    """
    ensure_dir(out_dir)
    N, F = X.shape

    # 1) a start is valid only if every tick in its window is valid
    valid_int = mask.astype(np.int32)
    window_sum = np.convolve(valid_int, np.ones(seq_len, dtype=np.int32), mode="valid")
    valid_starts = np.where(window_sum == seq_len)[0]
    Nseq = len(valid_starts)

    print(f"  valid sequences: {Nseq:,}")

    # 2) flat features
    X_path = os.path.join(out_dir, "X_flat.dat")
    X_mm = np.memmap(X_path, dtype=np.float32, mode="w+", shape=(N, F))
    X_mm[:] = X[:]
    X_mm.flush()

    # 3) sequence start indices
    idx_path = os.path.join(out_dir, "indices.dat")
    idx_mm = np.memmap(idx_path, dtype=np.int32, mode="w+", shape=(Nseq,))
    idx_mm[:] = valid_starts.astype(np.int32)
    idx_mm.flush()

    # 4) flat targets
    target_paths = {}
    for key in ["reg_multi_norm", "cls_vol075", "aux_flow"]:
        t_path = os.path.join(out_dir, f"y_{key}_flat.dat")
        t_mm = np.memmap(t_path, dtype=np.float32, mode="w+", shape=(N,))
        t_mm[:] = targets[key][:]
        t_mm.flush()
        target_paths[key] = os.path.basename(t_path)

    # 5) metadata
    meta = {
        "type": "indexed",
        "n_flat": int(N),
        "n_seq": int(Nseq),
        "seq_len": int(seq_len),
        "feat_dim": int(F),
        "X_path": os.path.basename(X_path),
        "indices_path": os.path.basename(idx_path),
        "targets": target_paths,
    }

    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=4)

    print("Guardado dataset optimizado en", out_dir)
    return meta


# build_dataset_for_day


def build_dataset_for_day(features_path: str, seq_len: int = 160, out_root: str = "datasets_tcn"):
    print(f"\nProcesando features: {features_path}")
    df = pd.read_parquet(features_path).reset_index(drop=True)

    if "mid_price" not in df.columns:
        print("mid_price missing from the feature file; skipping.")
        return

    # 1) targets and mask
    t = build_targets(df)
    mask = build_mask(df, t["valid_future"])

    # 2) model inputs
    # Columns used for targets and the mask but not given to the model
    hard_drop = ["timestamp", "mid_price", "microprice_dev_tlag1_z"]

    feat_cols = [c for c in df.columns if c not in hard_drop]
    safe_df = df[feat_cols].copy()

    X = safe_df.astype(np.float32).values

    base = os.path.basename(features_path).replace(".parquet", "")
    out_dir = os.path.join(out_root, f"dataset_{base}")

    build_indexed_dataset(X, t, mask, seq_len, out_dir)


# MAIN

if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument(
        "--features_glob",
        type=str,
        default="data/features/BTCUSDT/BTCUSDT_*_full_features_compact_v7.parquet",
        help="Glob of daily feature parquets",
    )
    p.add_argument("--seq_len", type=int, default=160, help="Sequence length T")
    p.add_argument(
        "--out_root",
        type=str,
        default="datasets_tcn",
        help="Output folder for the daily datasets",
    )

    args = p.parse_args()

    paths = sorted(glob.glob(args.features_glob))
    if not paths:
        print("No parquet files match", args.features_glob)
        raise SystemExit

    print("Encontrados", len(paths), "parquets diarios.")
    for path in paths:
        build_dataset_for_day(path, seq_len=args.seq_len, out_root=args.out_root)
