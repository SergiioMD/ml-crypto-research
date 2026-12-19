"""Record Binance BTCUSDT order-book (L2, top 30 levels) and trade snapshots to parquet.

Keeps a local book from the depth stream, resynchronised from the REST snapshot,
and aggregates trades between snapshots. Each output file holds SAVE_INTERVAL
snapshots.

Usage:
    python -m cryptolab.microstructure.ws_collector
"""

import asyncio
import json
import logging
import math
import os
import random
import signal
import time
from collections import deque
from datetime import datetime

import numpy as np
import pandas as pd
import requests
import websockets

# CONFIG
SYMBOL = "BTCUSDT"
TOP_K = 30
SNAPSHOT_INTERVAL = 0.03  # seconds
SAVE_INTERVAL = 3000  # snapshots per parquet file
TARGET_SNAPSHOTS = 150000
OUTPUT_FOLDER = "data/raw"
LOG_FOLDER = "logs"
REST_ENDPOINT = "https://api.binance.com/api/v3/depth"
DEPTH_WS = f"wss://stream.binance.com:9443/ws/{SYMBOL.lower()}@depth@100ms"
TRADE_WS = f"wss://stream.binance.com:9443/ws/{SYMBOL.lower()}@trade"
# reconnection/backoff
MAX_RETRIES = 999999
RETRY_BASE = 1.0

os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(LOG_FOLDER, exist_ok=True)

# Logging
logger = logging.getLogger("ws_collector")
logger.setLevel(logging.INFO)
logger.handlers = []

fmt = logging.Formatter("[%(asctime)s][%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
ch = logging.StreamHandler()
ch.setFormatter(fmt)
fh = logging.FileHandler(os.path.join(LOG_FOLDER, "ws_collector.log"))
fh.setFormatter(fmt)
logger.addHandler(ch)
logger.addHandler(fh)

# Shared state structures
# For orderbook we store dict price->size for bids and asks (string price keys)
bids = {}  # price -> size
asks = {}  # price -> size
lastUpdateId = None
depth_buffer = deque()  # store depth updates arriving before snapshot applied
trade_buffer = deque()  # store trades since last snapshot

# Locks (asyncio primitives)
orderbook_lock = asyncio.Lock()
trades_lock = asyncio.Lock()

# termination flag
STOP = False

# Data collection
dataset = []
snapshot_count = 0


# Helpers
def rest_snapshot(symbol, limit=1000, timeout=10):
    """
    REST snapshot required by Binance:
    GET /api/v3/depth?symbol=BTCUSDT&limit=1000
    """
    params = {"symbol": symbol, "limit": limit}
    r = requests.get(REST_ENDPOINT, params=params, timeout=timeout)
    r.raise_for_status()
    return r.json()


def price_to_float(p):
    try:
        return float(p)
    except (TypeError, ValueError):
        return math.nan


def sizes_array_from_book(book_dict, top_k, side="bids"):
    """
    Convert internal dict price->size to sorted arrays (top levels)
    bids: sorted desc by price
    asks: sorted asc by price
    return arrays of prices, sizes length top_k (pad with nan/0)
    """
    if side == "bids":
        items = sorted(book_dict.items(), key=lambda x: float(x[0]), reverse=True)
    else:
        items = sorted(book_dict.items(), key=lambda x: float(x[0]), reverse=False)
    prices = [float(p) for p, s in items[:top_k]]
    sizes = [float(s) for p, s in items[:top_k]]
    # pad
    if len(prices) < top_k:
        prices += [math.nan] * (top_k - len(prices))
        sizes += [0.0] * (top_k - len(sizes))
    return np.array(prices), np.array(sizes)


def compute_slopes(prices_arr):
    # prices_arr may contain NaNs
    valid = ~np.isnan(prices_arr)
    if valid.sum() >= 2:
        idx = np.where(valid)[0]
        p = prices_arr[valid]
        # linear fit slope
        m = np.polyfit(idx, p, 1)[0]
        return float(m)
    return 0.0


def safe_save_batch(batch_df):
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    file_path = os.path.join(OUTPUT_FOLDER, f"{SYMBOL}_snapshot_{timestamp}.parquet")
    batch_df.to_parquet(file_path, index=False)
    logger.info(f"Saved {len(batch_df)} snapshots to {file_path}")


# Orderbook application logic (Binance L2)
async def apply_depth_update(update: dict):
    """
    Update structure: per Binance depth stream
    fields: { "e": "depthUpdate", "E": eventTime, "s": symbol,
              "U": firstUpdateId, "u": finalUpdateId, "b": [...], "a":[...] }
    Must follow: drop updates with u <= lastUpdateId, apply updates with U == lastUpdateId+1 (or buffer)
    """
    global lastUpdateId, bids, asks
    async with orderbook_lock:
        U = update.get("U")
        u = update.get("u")
        # if no snapshot yet, buffer
        if lastUpdateId is None:
            # store update in buffer until snapshot applied
            depth_buffer.append(update)
            return
        # drop if update older than or equal to lastUpdateId
        if u <= lastUpdateId:
            return
        # if update's firstUpdateId is greater than lastUpdateId+1 -> missing updates -> need resync
        if U > lastUpdateId + 1:
            # Out-of-sync - request resync
            logger.warning("Depth update gap detected (U > lastUpdateId+1). Requesting resync.")
            await do_resync()
            return
        # apply bids
        for p_s in update.get("b", []):
            p = str(p_s[0])
            s = float(p_s[1])
            if s == 0.0:
                if p in bids:
                    del bids[p]
            else:
                bids[p] = s
        # apply asks
        for p_s in update.get("a", []):
            p = str(p_s[0])
            s = float(p_s[1])
            if s == 0.0:
                if p in asks:
                    del asks[p]
            else:
                asks[p] = s
        lastUpdateId = u


async def do_resync():
    """
    Re-obtain REST snapshot and apply buffered updates (classic Binance recipe)
    """
    global lastUpdateId, bids, asks, depth_buffer
    try:
        logger.info("Performing REST snapshot for resync...")
        snap = rest_snapshot(SYMBOL, limit=1000)
        lastUpdateId = int(snap["lastUpdateId"])
        # rebuild book dicts
        bids = {str(p): float(s) for p, s in snap.get("bids", [])}
        asks = {str(p): float(s) for p, s in snap.get("asks", [])}
        # apply buffered updates in order, ignoring those with u <= lastUpdateId
        new_buf = deque()
        while depth_buffer:
            upd = depth_buffer.popleft()
            u = upd.get("u")
            U = upd.get("U")
            if u <= lastUpdateId:
                continue
            # if U <= lastUpdateId+1 <= u -> apply
            if U <= lastUpdateId + 1 <= u:
                # apply update
                for p_s in upd.get("b", []):
                    p = str(p_s[0])
                    s = float(p_s[1])
                    if s == 0.0:
                        if p in bids:
                            del bids[p]
                    else:
                        bids[p] = s
                for p_s in upd.get("a", []):
                    p = str(p_s[0])
                    s = float(p_s[1])
                    if s == 0.0:
                        if p in asks:
                            del asks[p]
                    else:
                        asks[p] = s
                lastUpdateId = u
            else:
                # still future, keep
                new_buf.append(upd)
        depth_buffer = new_buf
        logger.info(
            "Resync finished. lastUpdateId=%s bids=%d asks=%d", lastUpdateId, len(bids), len(asks)
        )
    except Exception as e:
        logger.exception("Resync failed: %s", e)


# WebSocket consumers
async def depth_consumer():
    """
    Connects to DEPTH_WS and forwards updates to apply_depth_update.
    Reconnects with backoff on failure.
    """
    global STOP
    retry = 0
    while not STOP and retry < MAX_RETRIES:
        try:
            logger.info("Connecting to depth websocket...")
            async with websockets.connect(DEPTH_WS, ping_interval=20, max_size=None) as ws:
                logger.info("Depth websocket connected.")
                # receive forever
                async for msg in ws:
                    obj = json.loads(msg)
                    # Binance depth event may come as {"e":"depthUpdate", ...}
                    if obj.get("e") == "depthUpdate":
                        await apply_depth_update(obj)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            retry += 1
            backoff = RETRY_BASE * (1.5 ** (retry - 1)) + random.random() * 0.5
            logger.warning(
                "Depth WS error: %s. Reconnecting in %.2fs (retry %d)", e, backoff, retry
            )
            await asyncio.sleep(min(backoff, 30.0))
    logger.info("Depth consumer stopped.")


async def trade_consumer():
    """
    Connects to TRADE_WS and appends trades to trade_buffer.
    """
    global STOP
    retry = 0
    while not STOP and retry < MAX_RETRIES:
        try:
            logger.info("Connecting to trade websocket...")
            async with websockets.connect(TRADE_WS, ping_interval=20, max_size=None) as ws:
                logger.info("Trade websocket connected.")
                async for msg in ws:
                    obj = json.loads(msg)
                    # trade event format per Binance: e=="trade"
                    if obj.get("e") == "trade":
                        # keep fields: price, qty, isBuyerMaker, tradeTime
                        t = {
                            "price": obj.get("p"),
                            "qty": obj.get("q"),
                            "isBuyerMaker": obj.get(
                                "m"
                            ),  # m==true means buyer is maker (so seller agressor)
                            "t": obj.get("T"),
                            "tradeId": obj.get("t"),
                        }
                        # push to buffer (thread-safe)
                        async with trades_lock:
                            trade_buffer.append(t)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            retry += 1
            backoff = RETRY_BASE * (1.5 ** (retry - 1)) + random.random() * 0.5
            logger.warning(
                "Trade WS error: %s. Reconnecting in %.2fs (retry %d)", e, backoff, retry
            )
            await asyncio.sleep(min(backoff, 30.0))
    logger.info("Trade consumer stopped.")


# Snapshot worker: every SNAPSHOT_INTERVAL produce a snapshot
async def snapshot_worker():
    """
    Periodically produce snapshots from current book + aggregated trades.
    """
    global dataset, snapshot_count, STOP
    logger.info("Snapshot worker starting. interval=%.3fs top_k=%d", SNAPSHOT_INTERVAL, TOP_K)
    while not STOP and snapshot_count < TARGET_SNAPSHOTS:
        t0 = time.time()
        # build snapshot atomically
        async with orderbook_lock:
            bid_prices, bid_sizes = sizes_array_from_book(bids, TOP_K, side="bids")
            ask_prices, ask_sizes = sizes_array_from_book(asks, TOP_K, side="asks")
            depth_bid_sum = float(np.sum(bid_sizes))
            depth_ask_sum = float(np.sum(ask_sizes))
            ob_imbalance = (depth_bid_sum - depth_ask_sum) / (depth_bid_sum + depth_ask_sum + 1e-12)
            bid_slope = compute_slopes(bid_prices)
            ask_slope = compute_slopes(ask_prices)

        # aggregate trades since last snapshot
        async with trades_lock:
            trades_list = list(trade_buffer)
            trade_buffer.clear()

        # parse trades arrays safely
        try:
            trade_prices = (
                np.array([float(t["price"]) for t in trades_list]) if trades_list else np.array([])
            )
            trade_qtys = (
                np.array([float(t["qty"]) for t in trades_list]) if trades_list else np.array([])
            )
            trade_sides = (
                np.array([-1 if t.get("isBuyerMaker", False) else 1 for t in trades_list])
                if trades_list
                else np.array([])
            )
        except Exception:
            trade_prices = np.array([])
            trade_qtys = np.array([])
            trade_sides = np.array([])

        features = {}
        # top_k levels
        for i in range(TOP_K):
            features[f"bid_p_{i}"] = float(bid_prices[i]) if not np.isnan(bid_prices[i]) else np.nan
            features[f"bid_s_{i}"] = float(bid_sizes[i])
            features[f"ask_p_{i}"] = float(ask_prices[i]) if not np.isnan(ask_prices[i]) else np.nan
            features[f"ask_s_{i}"] = float(ask_sizes[i])

        features["depth_bid_sum"] = depth_bid_sum
        features["depth_ask_sum"] = depth_ask_sum
        features["ob_imbalance"] = ob_imbalance
        features["bid_slope"] = bid_slope
        features["ask_slope"] = ask_slope

        # trade-derived aggregated features
        if trade_qtys.size > 0:
            # agg flow (signed volume / total volume)
            features["agg_flow"] = float(
                np.sum(trade_qtys * trade_sides) / (np.sum(trade_qtys) + 1e-12)
            )
            features["trade_volatility"] = float(np.std(trade_prices))
            features["trade_mean_price"] = float(np.mean(trade_prices))
            features["trade_total_volume"] = float(np.sum(trade_qtys))
            # last trade fields, used by the feature builder
            last_trade = trades_list[-1]
            features["trade_price"] = float(last_trade.get("price", math.nan))
            features["trade_qty"] = float(last_trade.get("qty", 0.0))
            features["trade_side"] = -1 if last_trade.get("isBuyerMaker", False) else 1
        else:
            features["agg_flow"] = 0.0
            features["trade_volatility"] = 0.0
            features["trade_mean_price"] = math.nan
            features["trade_total_volume"] = 0.0
            features["trade_price"] = math.nan
            features["trade_qty"] = 0.0
            features["trade_side"] = 0

        # timestamp
        features["timestamp"] = float(time.time())

        dataset.append(features)
        snapshot_count += 1

        # periodic save
        if snapshot_count % SAVE_INTERVAL == 0:
            try:
                df = pd.DataFrame(dataset)
                # same cleaning as the feature pipeline
                for col in df.columns:
                    if col != "timestamp":
                        df[col] = pd.to_numeric(df[col], errors="coerce")
                df = df.sort_values("timestamp").reset_index(drop=True)
                df.fillna(method="ffill", inplace=True)
                df.fillna(0.0, inplace=True)
                safe_save_batch(df)
                dataset = []
                logger.info(
                    "Saved snapshot batch. progress: %d/%d", snapshot_count, TARGET_SNAPSHOTS
                )
            except Exception as e:
                logger.exception("Failed saving batch: %s", e)

        # sleep until next interval (account execution time)
        elapsed = time.time() - t0
        to_sleep = max(0.0, SNAPSHOT_INTERVAL - elapsed)
        await asyncio.sleep(to_sleep)

    # final save on exit
    if dataset:
        try:
            df = pd.DataFrame(dataset)
            for col in df.columns:
                if col != "timestamp":
                    df[col] = pd.to_numeric(df[col], errors="coerce")
            df = df.sort_values("timestamp").reset_index(drop=True)
            df.fillna(method="ffill", inplace=True)
            df.fillna(0.0, inplace=True)
            safe_save_batch(df)
            dataset = []
            logger.info("Final batch saved.")
        except Exception as e:
            logger.exception("Failed saving final batch: %s", e)
    logger.info("Snapshot worker finished.")


# Orchestration
async def main_loop():
    global lastUpdateId, bids, asks
    # initial REST snapshot
    try:
        logger.info("Requesting initial REST snapshot (required)...")
        snap = rest_snapshot(SYMBOL, limit=1000)
        lastUpdateId = int(snap["lastUpdateId"])
        bids = {str(p): float(s) for p, s in snap.get("bids", [])}
        asks = {str(p): float(s) for p, s in snap.get("asks", [])}
        logger.info(
            "REST snapshot applied: lastUpdateId=%s bids=%d asks=%d",
            lastUpdateId,
            len(bids),
            len(asks),
        )
    except Exception as e:
        logger.exception("Initial REST snapshot failed: %s", e)
        # if snapshot fails, still continue; depth_consumer will buffer updates and resync when possible
        lastUpdateId = None

    # start consumers + snapshot worker
    tasks = [
        asyncio.create_task(depth_consumer()),
        asyncio.create_task(trade_consumer()),
        asyncio.create_task(snapshot_worker()),
    ]

    # wait until snapshot worker finishes or cancelled
    try:
        await asyncio.gather(*tasks)
    except asyncio.CancelledError:
        logger.info("Main loop cancelled, shutting down tasks...")
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    except Exception as e:
        logger.exception("Main loop exception: %s", e)
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


# graceful shutdown
def ask_exit(signum, frame):
    global STOP
    logger.info("Signal %s received: stopping...", signum)
    STOP = True


signal.signal(signal.SIGINT, ask_exit)
signal.signal(signal.SIGTERM, ask_exit)

if __name__ == "__main__":
    logger.info(
        "Starting WebSocket collector for %s top_k=%d interval=%.3fs",
        SYMBOL,
        TOP_K,
        SNAPSHOT_INTERVAL,
    )
    try:
        asyncio.run(main_loop())
    except Exception as e:
        logger.exception("Collector terminated with exception: %s", e)
    logger.info("Collector finished.")
