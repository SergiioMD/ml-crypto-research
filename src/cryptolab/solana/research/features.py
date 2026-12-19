"""Decision-time variables (prefix ``x_``) of one Gate A pool at age ``t``.

Causality rule. :func:`features_at` first cuts the pool to its prefix at ``t``
(:func:`prefix`): the swap rows whose end of slot (the time base of
:mod:`cryptolab.solana.study.paths`) is ``<= t`` and the non-swap actions of slots ending ``<= t``.
Every variable is then computed from that prefix and from migration metadata only, so
truncating or rewriting the operations after ``t`` cannot change any variable of the row at
``t``; ``tests/test_research_features.py`` checks this (prefix invariance). The pool state
used by the price variables comes from :func:`cryptolab.solana.study.paths.build_state_path` run on
the prefix itself, never on the full path (the full path takes the end-of-slot state from
the next slot's first swap, a later row).

Conventions.

* Times are ms since the migration (end of slot); windows look back ``(t - w, t]`` with
  ``w`` = 30 s, 2 min, 5 min, or the whole history since the migration (``all``).
* SOL amounts are in SOL. A buy's amount is ``max(quote_amount, user_quote_amount)`` (the
  total paid, fees included, as in :mod:`cryptolab.solana.study.analysis.h1`); a sell's is
  ``user_quote_amount`` (what the seller received).
* Trader rows exclude ``boost_buy_and_burn`` (protocol buybacks); those move the price and
  enter the pool path, and are counted apart (``x_boost_*``).
* ``user_base_token_reserves`` / ``user_quote_token_reserves`` are the operator's token and
  WSOL account balances **before** the swap (checked on the data: the next operation of the
  same wallet reports the previous balance plus or minus the previous swap in 96 % of
  consecutive pairs; the rest are transfers in between). The WSOL balance is not the wallet's
  SOL: about half of the buys wrap exactly what they spend, so ``x_wallet_sol_*`` is a lower
  bound of wealth and ``x_exact_wrap_frac_*`` measures that.
* Holdings: a wallet's tokens after its last operation ``<= t``, i.e. its pre-swap balance
  plus or minus that swap (tokens bought on the bonding curve before the migration count).
* Snipers: wallets that bought in the migration slot or the next two slots.
* Slippage slack of an operation: how far its limit is from what it executed, in the
  protective direction: ``max_quote_in / paid - 1`` (``buy``), ``base_out / min_base_out -
  1`` (``buy_exact_quote_in``), ``received / min_quote_out - 1`` (``sell``); a zero limit
  (no protection) and any slack above 100 count as 100.
* A ratio with a zero denominator, or a statistic of an empty set, is NaN.

The column table is :data:`VARIABLES` (name -> description).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

from cryptolab.solana.chain.pumpswap import ZERO_KEY
from cryptolab.solana.execution.amm import PoolState, SwapError
from cryptolab.solana.execution.fees import FeeSchedule
from cryptolab.solana.execution.orders import StatePath
from cryptolab.solana.study.analysis import h1
from cryptolab.solana.study.paths import build_state_path, slot_time_ms, window_slots

MINUTE_MS = 60_000
SOL = 1_000_000_000
WINDOWS: dict[str, int | None] = {"30s": 30_000, "2m": 120_000, "5m": 300_000, "all": None}
SIZE_WINDOWS = ("30s", "2m", "5m", "all")
WEALTH_WINDOWS = ("2m", "all")
MICRO_WINDOWS = ("2m", "all")
SMALL_LAMPORTS = 100_000_000  # < 0.1 SOL
LARGE_LAMPORTS = 2_000_000_000  # > 2 SOL
SNIPER_SLOTS = 3  # migration slot and the next two
LOW_TX_INDEX = 50  # "top of the block"
SLACK_CAP = 100.0
SLACK_WIDE = 0.10
PROTOCOL_INSTRUCTIONS = frozenset({"boost_buy_and_burn"})
PATH_COLUMNS = tuple(h1.SWAP_COLUMNS)
COLUMNS = tuple(
    dict.fromkeys(
        PATH_COLUMNS
        + (
            "tx_index",
            "position_in_tx",
            "base_amount",
            "arg_limit",
            "user_base_token_reserves",
            "user_quote_token_reserves",
            "cashback_fee_bps",
        )
    )
)
NAN = math.nan


# --------------------------------------------------------------------------- variable table


def _variable_table() -> dict[str, str]:
    v: dict[str, str] = {}
    span = {
        "30s": "last 30 s",
        "2m": "last 2 min",
        "5m": "last 5 min",
        "all": "since the migration",
    }
    for w in WINDOWS:
        s = span[w]
        v[f"x_n_buys_{w}"] = f"number of trader buys, {s}"
        v[f"x_n_sells_{w}"] = f"number of trader sells, {s}"
        v[f"x_vol_buy_{w}"] = f"SOL paid by buys, {s}"
        v[f"x_vol_sell_{w}"] = f"SOL received by sells, {s}"
        v[f"x_imb_n_{w}"] = f"(buys - sells) / (buys + sells) in count, {s}"
        v[f"x_imb_vol_{w}"] = f"(buy SOL - sell SOL) / (buy SOL + sell SOL), {s}"
        v[f"x_netflow_{w}"] = f"buy SOL - sell SOL, {s}"
        v[f"x_rate_{w}"] = f"trader operations per minute, {s} (window clipped at t)"
        v[f"x_buyers_{w}"] = f"distinct buying wallets, {s}"
        v[f"x_sellers_{w}"] = f"distinct selling wallets, {s}"
        v[f"x_rotator_vol_frac_{w}"] = (
            f"share of the SOL volume, {s}, from wallets that have both bought and sold up to t"
        )
        if w != "all":
            v[f"x_new_wallets_{w}"] = f"wallets whose first operation falls in the {s}"
            v[f"x_ret_{w}"] = (
                f"effective price at t over the price {s.replace('last ', '')} before, minus 1"
            )
        v[f"x_vol_{w}"] = (
            f"realised volatility of the effective price, {s}: sqrt of the sum "
            "of squared log changes between path points"
        )
    for w in SIZE_WINDOWS:
        s = span[w]
        for side in ("buy", "sell"):
            v[f"x_{side}_med_{w}"] = f"median {side} size in SOL, {s}"
            v[f"x_{side}_p90_{w}"] = f"90th percentile {side} size in SOL, {s}"
            v[f"x_{side}_max_{w}"] = f"largest {side} in SOL, {s}"
        v[f"x_top_share_{w}"] = f"largest single operation over the SOL volume, {s}"
        v[f"x_small_frac_{w}"] = f"share of operations under 0.1 SOL, {s}"
        v[f"x_large_frac_{w}"] = f"share of operations over 2 SOL, {s}"
    for w in WEALTH_WINDOWS:
        s = span[w]
        v[f"x_wallet_sol_med_{w}"] = f"median WSOL balance of buyers before the buy, {s}"
        v[f"x_wallet_sol_p90_{w}"] = f"90th percentile WSOL balance of buyers before the buy, {s}"
        v[f"x_spend_gt50_frac_{w}"] = (
            f"share of buys (balance > 0) spending over 50 % of the WSOL balance, {s}"
        )
        v[f"x_exact_wrap_frac_{w}"] = (
            f"share of buys whose WSOL balance is at most 1.02x what "
            f"they pay (wrapped just for the trade), {s}"
        )
        v[f"x_slack_med_{w}"] = f"median slippage slack of trader operations, {s}"
        v[f"x_slack_frac_gt10_{w}"] = f"share of trader operations with slack over 10 %, {s}"
    for w in MICRO_WINDOWS:
        s = span[w]
        v[f"x_ops_per_slot_mean_{w}"] = f"trader operations per active slot (mean), {s}"
        v[f"x_ops_per_slot_max_{w}"] = f"trader operations in the busiest slot, {s}"
        v[f"x_multi_buy_slot_frac_{w}"] = f"share of active slots with two or more buys, {s}"
        v[f"x_low_txidx_frac_{w}"] = (
            f"share of trader operations with tx_index < {LOW_TX_INDEX}, {s}"
        )
        v[f"x_same_slot_rt_n_{w}"] = f"(wallet, slot) pairs with both a buy and a sell, {s}"
        v[f"x_same_slot_rt_frac_{w}"] = f"share of trader operations inside such pairs, {s}"
    v["x_rate_chg_30s_2m"] = "x_rate_30s / x_rate_2m"
    v["x_rate_chg_2m_5m"] = "x_rate_2m / x_rate_5m"
    v["x_rate_chg_5m_all"] = "x_rate_5m / x_rate_all"
    v.update(
        {
            "x_wallets_all": "distinct trader wallets since the migration",
            "x_holders_n": "wallets holding tokens after their last operation <= t",
            "x_hhi": "Herfindahl index of the holdings of the wallets seen up to t",
            "x_top5_share": "share of the 5 largest holdings in the holdings seen up to t",
            "x_top10_share": "share of the 10 largest holdings in the holdings seen up to t",
            "x_buyers_kept_frac": "share of buyers up to t that have not sold up to t",
            "x_sniper_n": "wallets that bought in the first three slots",
            "x_sniper_sold_frac": "share of snipers that have sold up to t",
            "x_sniper_kept_frac": (
                "sum over snipers of min(holding, tokens bought up to t) over "
                "the tokens they bought up to t"
            ),
            "x_creator_traded": "1 if the creator (coin_creator or curve creator) has operated",
            "x_creator_sold": "1 if the creator has sold in the pool up to t",
            "x_creator_net_sol": "creator's SOL bought minus SOL sold up to t",
            "x_creator_min_since_last": "minutes since the creator's last operation (NaN if none)",
            "x_boost_n_all": "boost_buy_and_burn operations up to t (protocol buybacks)",
            "x_boost_sol_all": "SOL spent by boost_buy_and_burn up to t",
            "x_state_known": "1 if the pool state at t is known from the prefix path",
            "x_price_rel": "effective price at t over the price at the migration",
            "x_price_max_rel": "highest effective price up to t over the migration price",
            "x_price_min_rel": "lowest effective price up to t over the migration price",
            "x_drawdown": "price at t over the highest price up to t, minus 1",
            "x_min_since_max": "minutes since the highest price up to t",
            "x_eff_quote_sol": "effective quote reserve (vault + virtual) at t, SOL",
            "x_real_quote_sol": "real quote liquidity (vault minus kept fees) at t, SOL",
            "x_mcap_sol": "market cap used for the fee tier at t, SOL",
            "x_fee_bps": "total pool fee in force at t (lp + protocol + creator), bps",
            "x_mig_hour_utc": "UTC hour of the migration",
            "x_mig_dow": "weekday of the migration (Monday = 0)",
            "x_cashback": "1 if the cohort flags the coin as cashback (is_cashback_coin)",
            "x_cashback_seen": "1 if a swap up to t charged a cashback fee",
            "x_creator_fee_bps": "pool creator_fee_bps at the migration",
            "x_has_coin_creator": "1 if the pool has a non-zero coin_creator",
            "x_mayhem": "1 if the pool is in mayhem mode",
            "x_same_tx_swaps": "swaps inside the migration transaction",
        }
    )
    return v


VARIABLES: dict[str, str] = _variable_table()


# --------------------------------------------------------------------------- pool input


class PoolInput:
    """One pool: its ``meta.json``, swap rows (sorted by ``seq``, with derived columns) and
    cohort entry. The full path is only for the outcomes (:mod:`cryptolab.solana.research.outcomes`).
    """

    def __init__(
        self,
        pool: str,
        week: str,
        meta: Mapping[str, Any],
        frame: pd.DataFrame,
        entry: Mapping[str, Any],
    ) -> None:
        self.pool = pool
        self.week = week
        self.meta = meta
        self.frame = frame
        self.entry = entry
        self.migration_slot = int(meta["migration"]["slot"])
        self.window_slots = window_slots(meta)
        self._full_path: StatePath | None = None

    def slot_ms(self, slot: int) -> int:
        return slot_time_ms(int(slot), self.migration_slot, self.window_slots)

    @property
    def coverage_end_ms(self) -> int:
        return self.slot_ms(int(self.meta["coverage_end_slot"]))

    def full_path(self) -> StatePath:
        if self._full_path is None:
            self._full_path = build_state_path(self.meta, self.frame[list(PATH_COLUMNS)])
        return self._full_path


def pool_input(
    meta: Mapping[str, Any], table: Any, *, week: str, entry: Mapping[str, Any] | None = None
) -> PoolInput:
    """Rows as a DataFrame sorted by ``seq`` with ``time_ms``, ``lamports`` and side flags."""
    frame = table.to_pandas() if hasattr(table, "to_pandas") else pd.DataFrame(table)
    frame = frame[[c for c in COLUMNS if c in frame.columns]]
    frame = frame.sort_values("seq", kind="stable").reset_index(drop=True)
    pool = PoolInput(str(meta["pool"]), week, meta, frame, entry or {})
    n, m = pool.window_slots, pool.migration_slot
    slots = frame["slot"].to_numpy(dtype=np.int64)
    frame["time_ms"] = (slots - m + 1) * 7_800_000 // n
    buy = (frame["kind"] == "buy").to_numpy()
    paid = np.maximum(
        frame["quote_amount"].to_numpy(dtype=np.float64),
        frame["user_quote_amount"].to_numpy(dtype=np.float64),
    )
    frame["lamports"] = np.where(buy, paid, frame["user_quote_amount"].to_numpy(np.float64))
    frame["is_buy"] = buy
    frame["is_sell"] = (frame["kind"] == "sell").to_numpy()
    frame["is_protocol"] = frame["instruction"].isin(PROTOCOL_INSTRUCTIONS).to_numpy()
    frame["slack"] = _slack(frame)
    return pool


def _slack(frame: pd.DataFrame) -> np.ndarray:
    limit = frame["arg_limit"].to_numpy(dtype=np.float64)
    instruction = frame["instruction"].to_numpy(dtype=object)
    has_args = frame["has_args"].to_numpy(dtype=bool)
    paid = (
        frame["lamports"].to_numpy(dtype=np.float64)
        if "lamports" in frame
        else np.maximum(
            frame["quote_amount"].to_numpy(np.float64),
            frame["user_quote_amount"].to_numpy(np.float64),
        )
    )
    base = frame["base_amount"].to_numpy(dtype=np.float64)
    received = frame["user_quote_amount"].to_numpy(dtype=np.float64)
    out = np.full(len(frame), NAN)
    with np.errstate(divide="ignore", invalid="ignore"):
        exact_out = (instruction == "buy") & (paid > 0)
        out[exact_out] = limit[exact_out] / paid[exact_out] - 1
        exact_in = instruction == "buy_exact_quote_in"
        out[exact_in] = np.where(
            limit[exact_in] > 0, base[exact_in] / limit[exact_in] - 1, SLACK_CAP
        )
        sell = instruction == "sell"
        out[sell] = np.where(limit[sell] > 0, received[sell] / limit[sell] - 1, SLACK_CAP)
    out[~has_args] = NAN
    return np.minimum(out, SLACK_CAP)


def prefix(
    meta: Mapping[str, Any], frame: pd.DataFrame, t_ms: int
) -> tuple[dict[str, Any], pd.DataFrame]:
    """The meta with only the actions of slots ending ``<= t`` and the rows ending ``<= t``."""
    first, n = int(meta["migration"]["slot"]), window_slots(meta)
    actions = [
        a for a in meta.get("actions") or [] if slot_time_ms(int(a["slot"]), first, n) <= t_ms
    ]
    cut = dict(meta)
    cut["actions"] = actions
    return cut, frame[frame["time_ms"] <= t_ms]


# --------------------------------------------------------------------------- helpers


def _ratio(a: float, b: float) -> float:
    return a / b if b else NAN


def _stat(values: np.ndarray, fn) -> float:
    return float(fn(values)) if len(values) else NAN


def _p90(values: np.ndarray) -> float:
    return _stat(values, lambda a: np.percentile(a, 90))


def _creators(pool: PoolInput) -> set[str]:
    names = {pool.meta["migration"].get("coin_creator"), pool.entry.get("creator")}
    return {n for n in names if n and n != ZERO_KEY}


def _price(state: PoolState) -> float:
    return state.effective_quote / state.base_vault if state.base_vault > 0 else NAN


# --------------------------------------------------------------------------- families


def _window(
    g: pd.DataFrame, rotators: set[str], first_ms: pd.Series, w: str, lo: float, minutes: float
) -> dict[str, float]:
    x: dict[str, float] = {}
    buy, sell = g["is_buy"].to_numpy(), g["is_sell"].to_numpy()
    sol = g["lamports"].to_numpy(dtype=np.float64) / SOL
    nb, ns = int(buy.sum()), int(sell.sum())
    vb, vs = float(sol[buy].sum()), float(sol[sell].sum())
    x[f"x_n_buys_{w}"], x[f"x_n_sells_{w}"] = float(nb), float(ns)
    x[f"x_vol_buy_{w}"], x[f"x_vol_sell_{w}"] = vb, vs
    x[f"x_imb_n_{w}"] = _ratio(nb - ns, nb + ns)
    x[f"x_imb_vol_{w}"] = _ratio(vb - vs, vb + vs)
    x[f"x_netflow_{w}"] = vb - vs
    x[f"x_rate_{w}"] = _ratio(nb + ns, minutes)
    users = g["user"].to_numpy(dtype=object)
    x[f"x_buyers_{w}"] = float(len(set(users[buy])))
    x[f"x_sellers_{w}"] = float(len(set(users[sell])))
    rot = np.fromiter((u in rotators for u in users), bool, len(users))
    x[f"x_rotator_vol_frac_{w}"] = _ratio(float(sol[rot].sum()), vb + vs)
    if w != "all":
        seen = set(users.tolist())
        x[f"x_new_wallets_{w}"] = float(sum(1 for u in seen if first_ms[u] > lo))
    if w in SIZE_WINDOWS:
        for side, mask in (("buy", buy), ("sell", sell)):
            values = sol[mask]
            x[f"x_{side}_med_{w}"] = _stat(values, np.median)
            x[f"x_{side}_p90_{w}"] = _p90(values)
            x[f"x_{side}_max_{w}"] = _stat(values, np.max)
        x[f"x_top_share_{w}"] = _ratio(_stat(sol, np.max), vb + vs) if len(sol) else NAN
        lamports = g["lamports"].to_numpy(dtype=np.float64)
        x[f"x_small_frac_{w}"] = _stat(lamports < SMALL_LAMPORTS, np.mean)
        x[f"x_large_frac_{w}"] = _stat(lamports > LARGE_LAMPORTS, np.mean)
    if w in WEALTH_WINDOWS:
        b = g[buy]
        balance = b["user_quote_token_reserves"].to_numpy(dtype=np.float64)
        paid = b["lamports"].to_numpy(dtype=np.float64)
        x[f"x_wallet_sol_med_{w}"] = _stat(balance / SOL, np.median)
        x[f"x_wallet_sol_p90_{w}"] = _p90(balance / SOL)
        positive = balance > 0
        x[f"x_spend_gt50_frac_{w}"] = _stat(paid[positive] > 0.5 * balance[positive], np.mean)
        x[f"x_exact_wrap_frac_{w}"] = _stat(balance <= 1.02 * paid, np.mean)
        slack = g["slack"].to_numpy(dtype=np.float64)
        slack = slack[~np.isnan(slack)]
        x[f"x_slack_med_{w}"] = _stat(slack, np.median)
        x[f"x_slack_frac_gt10_{w}"] = _stat(slack > SLACK_WIDE, np.mean)
    if w in MICRO_WINDOWS:
        if len(g):
            per_slot = g.groupby("slot").agg(ops=("is_buy", "size"), buys=("is_buy", "sum"))
            x[f"x_ops_per_slot_mean_{w}"] = float(per_slot["ops"].mean())
            x[f"x_ops_per_slot_max_{w}"] = float(per_slot["ops"].max())
            x[f"x_multi_buy_slot_frac_{w}"] = float((per_slot["buys"] >= 2).mean())
            pair = g.groupby(["user", "slot"]).agg(
                b=("is_buy", "any"), s=("is_sell", "any"), n=("is_buy", "size")
            )
            both = pair[pair["b"] & pair["s"]]
            x[f"x_same_slot_rt_n_{w}"] = float(len(both))
            x[f"x_same_slot_rt_frac_{w}"] = float(both["n"].sum()) / len(g)
        else:
            for key in (
                "ops_per_slot_mean",
                "ops_per_slot_max",
                "multi_buy_slot_frac",
                "same_slot_rt_frac",
            ):
                x[f"x_{key}_{w}"] = NAN
            x[f"x_same_slot_rt_n_{w}"] = 0.0
        index = g["tx_index"].to_numpy(dtype=np.int64)
        index = index[index >= 0]
        x[f"x_low_txidx_frac_{w}"] = _stat(index < LOW_TX_INDEX, np.mean)
    return x


def _wallets(pool: PoolInput, trader: pd.DataFrame, t_ms: int) -> dict[str, float]:
    x: dict[str, float] = {"x_wallets_all": float(trader["user"].nunique())}
    if len(trader):
        last = trader.groupby("user").tail(1)
        amount = last["base_amount"].to_numpy(dtype=np.float64)
        delta = np.where(last["is_buy"].to_numpy(), amount, -amount)
        before = last["user_base_token_reserves"].to_numpy(dtype=np.float64)
        holding = np.maximum(before + delta, 0.0)
        holdings = pd.Series(holding, index=last["user"].to_numpy())
    else:
        holdings = pd.Series(dtype=np.float64)
    positive = holdings[holdings > 0]
    total = float(positive.sum())
    x["x_holders_n"] = float(len(positive))
    if total > 0:
        shares = np.sort(positive.to_numpy() / total)[::-1]
        x["x_hhi"] = float((shares**2).sum())
        x["x_top5_share"] = float(shares[:5].sum())
        x["x_top10_share"] = float(shares[:10].sum())
    else:
        x["x_hhi"] = x["x_top5_share"] = x["x_top10_share"] = NAN
    buyers = set(trader.loc[trader["is_buy"], "user"])
    sellers = set(trader.loc[trader["is_sell"], "user"])
    x["x_buyers_kept_frac"] = _ratio(len(buyers - sellers), len(buyers))
    early = trader[trader["is_buy"] & (trader["slot"] < pool.migration_slot + SNIPER_SLOTS)]
    snipers = set(early["user"])
    x["x_sniper_n"] = float(len(snipers))
    x["x_sniper_sold_frac"] = _ratio(len(snipers & sellers), len(snipers))
    if snipers:
        bought = (
            trader[trader["is_buy"] & trader["user"].isin(snipers)]
            .groupby("user")["base_amount"]
            .sum()
            .astype(np.float64)
        )
        kept = np.minimum(holdings.reindex(bought.index).fillna(0.0).to_numpy(), bought.to_numpy())
        x["x_sniper_kept_frac"] = _ratio(float(kept.sum()), float(bought.sum()))
    else:
        x["x_sniper_kept_frac"] = NAN
    creators = _creators(pool)
    mine = trader[trader["user"].isin(creators)] if creators else trader.iloc[0:0]
    x["x_creator_traded"] = float(len(mine) > 0)
    x["x_creator_sold"] = float(bool(mine["is_sell"].any()))
    sol = mine["lamports"].to_numpy(np.float64) / SOL
    x["x_creator_net_sol"] = float(
        sol[mine["is_buy"].to_numpy()].sum() - sol[mine["is_sell"].to_numpy()].sum()
    )
    x["x_creator_min_since_last"] = (
        (t_ms - float(mine["time_ms"].max())) / MINUTE_MS if len(mine) else NAN
    )
    return x


def _price_state(path: StatePath, t_ms: int, schedule: FeeSchedule) -> dict[str, float]:
    keys = (
        [
            "x_price_rel",
            "x_price_max_rel",
            "x_price_min_rel",
            "x_drawdown",
            "x_min_since_max",
            "x_eff_quote_sol",
            "x_real_quote_sol",
            "x_mcap_sol",
            "x_fee_bps",
        ]
        + [f"x_ret_{w}" for w in WINDOWS if w != "all"]
        + [f"x_vol_{w}" for w in WINDOWS]
    )
    x: dict[str, float] = {key: NAN for key in keys}
    state = path.state_at(t_ms)
    points = [p for p in path._points if p.time_ms <= t_ms]  # the prefix path's own points
    x["x_state_known"] = float(state is not None)
    if state is None or not points:
        return x
    times = np.array([p.time_ms for p in points], dtype=np.int64)
    prices = np.array([_price(p.state) for p in points], dtype=np.float64)
    p0, pt = prices[0], _price(state)
    top = int(np.argmax(prices))
    x["x_price_rel"] = pt / p0
    x["x_price_max_rel"] = float(prices.max()) / p0
    x["x_price_min_rel"] = float(prices.min()) / p0
    x["x_drawdown"] = pt / float(prices.max()) - 1
    x["x_min_since_max"] = (t_ms - int(times[top])) / MINUTE_MS
    x["x_eff_quote_sol"] = state.effective_quote / SOL
    x["x_real_quote_sol"] = state.real_quote / SOL
    try:
        cap = state.market_cap_lamports()
        rates = schedule.rates_for(cap)
        creator = (state.creator_fee_bps or rates.creator_bps) if state.has_coin_creator else 0
        x["x_mcap_sol"] = cap / SOL
        x["x_fee_bps"] = float(rates.lp_bps + rates.protocol_bps + creator)
    except SwapError:
        pass
    logs = np.log(prices)
    for w, span in WINDOWS.items():
        if span is None:
            inside = logs
        else:
            lo = t_ms - span
            before = logs[times <= lo]
            inside = np.concatenate([before[-1:], logs[times > lo]])
            ref = float(np.exp(before[-1])) if len(before) else p0
            x[f"x_ret_{w}"] = pt / ref - 1
        x[f"x_vol_{w}"] = float(np.sqrt((np.diff(inside) ** 2).sum())) if len(inside) > 1 else 0.0
    return x


def _context(pool: PoolInput, rows: pd.DataFrame) -> dict[str, float]:
    migration = pool.meta["migration"]
    when = datetime.fromtimestamp(int(migration["block_time"]), UTC)
    coin_creator = migration.get("coin_creator")
    return {
        "x_mig_hour_utc": float(when.hour),
        "x_mig_dow": float(when.weekday()),
        "x_cashback": float(bool(pool.entry.get("is_cashback_coin"))),
        "x_cashback_seen": float(bool((rows["cashback_fee_bps"] > 0).any()))
        if "cashback_fee_bps" in rows
        else 0.0,
        "x_creator_fee_bps": float(migration.get("creator_fee_bps") or 0),
        "x_has_coin_creator": float(coin_creator not in (None, "", ZERO_KEY)),
        "x_mayhem": float(bool(migration.get("is_mayhem_mode"))),
        "x_same_tx_swaps": float(
            migration.get("same_tx_swaps")
            if migration.get("same_tx_swaps") is not None
            else pool.entry.get("same_tx_swaps") or 0
        ),
    }


# --------------------------------------------------------------------------- entry point


def features_at(pool: PoolInput, t_ms: int, schedule: FeeSchedule) -> dict[str, float]:
    """Every ``x_`` variable at ``t_ms``, computed from the prefix at ``t_ms`` only."""
    meta_t, rows = prefix(pool.meta, pool.frame, t_ms)
    x = _context(pool, rows)
    protocol = rows[rows["is_protocol"]]
    trader = rows[~rows["is_protocol"]]
    x["x_boost_n_all"] = float(len(protocol))
    x["x_boost_sol_all"] = float(protocol["lamports"].sum()) / SOL
    first_ms = trader.groupby("user")["time_ms"].min() if len(trader) else pd.Series(dtype=np.int64)
    rotators = set(trader.loc[trader["is_buy"], "user"]) & set(
        trader.loc[trader["is_sell"], "user"]
    )
    for w, span in WINDOWS.items():
        lo = -math.inf if span is None else t_ms - span
        g = trader[trader["time_ms"] > lo]
        minutes = (t_ms if span is None else min(span, t_ms)) / MINUTE_MS
        x.update(_window(g, rotators, first_ms, w, lo, minutes))
    x["x_rate_chg_30s_2m"] = _ratio(x["x_rate_30s"], x["x_rate_2m"])
    x["x_rate_chg_2m_5m"] = _ratio(x["x_rate_2m"], x["x_rate_5m"])
    x["x_rate_chg_5m_all"] = _ratio(x["x_rate_5m"], x["x_rate_all"])
    x.update(_wallets(pool, trader, t_ms))
    path = build_state_path(meta_t, rows[list(PATH_COLUMNS)])
    x.update(_price_state(path, t_ms, schedule))
    return {key: float(value) for key, value in x.items()}
