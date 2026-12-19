"""Exact swaps of each part-A pool's first 130 minutes: ``python -m cryptolab.solana.study.swaps``.

For every cohort pool with ``part_a: true`` (oldest week first, cohort order within a week)
all successful transactions that touch the pool, from the migration slot to the migration
``blockTime + 7,800 s``, are downloaded with Helius ``getTransactionsForAddress`` (full
transactions, ascending, filtered by slot, block time and status on the server, including
transactions that change the pool's token accounts). Outputs in
``<data_root>/puerta_a/swaps``:

* ``{pool}.parquet``: one row per ``BuyEvent``/``SellEvent`` of the pool, in execution
  order, with the pool state **before** the swap as the event reports it;
* ``{pool}.meta.json``: the migration, the successful non-swap transactions, every non-swap
  pool action (for :func:`cryptolab.solana.study.paths.build_state_path`), counts, credits, whether
  the window completed, and the quality control (``qa_ok``);
* ``index.json``: status of every part-A pool (``done``, ``incomplete``,
  ``skipped_budget``, ``capped_pool_budget``, ``error``, ``pending``) and credits by week;
* ``credits.jsonl``: one line per request, the source of every budget decision.

Raw pages are kept gzip-compressed (``<data_root>/puerta_a/swaps_raw/{pool}``) so an
interrupted pool resumes from its last page and the decoding can be rerun for free.

Budgets: no new pool starts in a week that has spent 24,000 credits (it is marked
``skipped_budget``); a pool never spends more than 6,000 credits (summed over all runs):
before each page the spend is checked and, at the cap, the pool is finalised with what is
downloaded (``window_complete: false``, ``capped_pool_budget: true``) and is final, so no
later run requests more pages for it; a pool already over the cap is finalised from its
raw cache without any request, decoding only the first ``pool_budget // 10`` cached pages
(the rest stay on disk, ignored; the meta records ``pages_used`` and ``pages_cached``); 600,000 credits in total is a hard stop before the next
request. The limits are ``--week-budget``, ``--pool-budget`` and the total.
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from cryptolab.config import load_config
from cryptolab.solana.chain.pumpswap import (
    ZERO_KEY,
    log_instruction_names,
    pool_actions,
    token_balances,
)
from cryptolab.solana.chain.rpc import CREDITS, RpcFailure
from cryptolab.solana.execution.amm import TOTAL_TOKEN_SUPPLY, SwapError
from cryptolab.solana.execution.fees import FeeSchedule
from cryptolab.solana.study.cohort import WEEKS, WINDOW_SECONDS
from cryptolab.solana.study.paths import (
    STATE_NEUTRAL_ACTIONS,
    is_modelled,
    row_pre_state,
    simulate_row,
)

WEEK_BUDGET = 24_000
POOL_BUDGET = 6_000
TOTAL_BUDGET = 600_000
PAGE_LIMIT = 100
PAGE_CREDITS = CREDITS["getTransactionsForAddress"]

log = logging.getLogger("cryptolab.solana.study.swaps")

U64, I64 = pa.uint64(), pa.int64()
ROW_SCHEMA = pa.schema(
    [
        ("seq", I64),
        ("slot", I64),
        ("tx_index", I64),
        ("position_in_tx", I64),
        ("block_time", I64),
        ("signature", pa.string()),
        ("kind", pa.string()),
        ("instruction", pa.string()),
        ("variant", pa.string()),
        ("ix_name", pa.string()),
        ("user", pa.string()),
        ("has_args", pa.bool_()),
        ("arg_amount", U64),
        ("arg_limit", U64),
        # Amounts from the event. buy: quote_amount = quote_amount_in, user_quote_amount =
        # user_quote_amount_in, quote_amount_lp = quote_amount_in_with_lp_fee, event_limit =
        # max_quote_amount_in. sell: quote_amount_out, user_quote_amount_out,
        # quote_amount_out_without_lp_fee, min_quote_amount_out.
        ("base_amount", U64),
        ("quote_amount", U64),
        ("user_quote_amount", U64),
        ("quote_amount_lp", U64),
        ("event_limit", U64),
        ("min_base_amount_out", U64),
        ("lp_fee", U64),
        ("protocol_fee", U64),
        ("coin_creator_fee", U64),
        ("buyback_fee", U64),
        ("cashback", U64),
        ("holder_rewards", U64),
        ("lp_fee_bps", U64),
        ("protocol_fee_bps", U64),
        ("coin_creator_fee_bps", U64),
        ("buyback_fee_bps", U64),
        ("cashback_fee_bps", U64),
        ("holder_rewards_bps", U64),
        ("fees_kept", pa.bool_()),
        ("coin_creator", pa.string()),
        ("user_base_token_reserves", U64),
        ("user_quote_token_reserves", U64),
        # Pool state before the swap (event), and fees kept in the pool.
        ("quote_vault", U64),
        ("base_vault", U64),
        ("virtual_quote", I64),
        ("base_supply", U64),
        ("creator_fees", U64),
        ("protocol_fees", U64),
        ("protocol_fees_known", pa.bool_()),
        ("creator_fee_unclaimed", U64),
        ("base_supply_from_event", pa.bool_()),
        ("creator_fees_from_event", pa.bool_()),
        ("event_missing_fields", I64),
        ("event_missing", pa.string()),
    ]
)
STATE_FIELDS = ("quote_vault", "base_vault", "virtual_quote", "base_supply", "creator_fees")


# --------------------------------------------------------------------------- decoding


def _row(
    action: Mapping[str, Any],
    tx: Mapping[str, Any],
    *,
    seq: int,
    position: int,
    protocol_fees: int | None,
    creator_fees: int,
) -> dict[str, Any]:
    """One swap row. Fields absent from older, shorter events get explicit values.

    ``base_supply`` missing: the full supply (10^15), flagged ``base_supply_from_event``.
    ``creator_fee_unclaimed`` missing: ``creator_fees`` is the running sum of creator fees
    kept by earlier swaps (``creator_fees`` argument), flagged ``creator_fees_from_event``.
    ``virtual_quote_reserves`` missing reads as 0 (pools without virtual reserves).
    """
    event, buy = action["event"], action["side"] == "buy"
    missing = set(event.get("_missing") or [])
    kept = event["protocol_fee_recipient"] == ZERO_KEY
    supply_known = "base_supply" not in missing
    creator_known = "creator_fee_unclaimed" not in missing
    args = action["args"] or {}
    arg_values = list(args.values())
    return {
        "seq": seq,
        "slot": tx["slot"],
        "tx_index": tx.get("transactionIndex", -1),
        "position_in_tx": position,
        "block_time": tx.get("blockTime"),
        "signature": tx["transaction"]["signatures"][0],
        "kind": action["side"],
        "instruction": action["instruction"],
        "variant": action["variant"],
        "ix_name": event.get("ix_name", ""),
        "user": event["user"],
        "has_args": bool(args),
        "arg_amount": arg_values[0] if args else 0,
        "arg_limit": arg_values[1] if args else 0,
        "base_amount": event["base_amount_out" if buy else "base_amount_in"],
        "quote_amount": event["quote_amount_in" if buy else "quote_amount_out"],
        "user_quote_amount": event["user_quote_amount_in" if buy else "user_quote_amount_out"],
        "quote_amount_lp": event[
            "quote_amount_in_with_lp_fee" if buy else "quote_amount_out_without_lp_fee"
        ],
        "event_limit": event["max_quote_amount_in" if buy else "min_quote_amount_out"],
        "min_base_amount_out": event.get("min_base_amount_out", 0) if buy else 0,
        "lp_fee": event["lp_fee"],
        "protocol_fee": event["protocol_fee"],
        "coin_creator_fee": event["coin_creator_fee"],
        "buyback_fee": event["buyback_fee"],
        "cashback": event["cashback"],
        "holder_rewards": event["holder_rewards"],
        "lp_fee_bps": event["lp_fee_basis_points"],
        "protocol_fee_bps": event["protocol_fee_basis_points"],
        "coin_creator_fee_bps": event["coin_creator_fee_basis_points"],
        "buyback_fee_bps": event["buyback_fee_basis_points"],
        "cashback_fee_bps": event["cashback_fee_basis_points"],
        "holder_rewards_bps": event["holder_rewards_bps"],
        "fees_kept": kept,
        "coin_creator": event["coin_creator"],
        "user_base_token_reserves": event["user_base_token_reserves"],
        "user_quote_token_reserves": event["user_quote_token_reserves"],
        "quote_vault": event["pool_quote_token_reserves"],
        "base_vault": event["pool_base_token_reserves"],
        "virtual_quote": event["virtual_quote_reserves"],
        "base_supply": event["base_supply"] if supply_known else TOTAL_TOKEN_SUPPLY,
        "base_supply_from_event": supply_known,
        # As in the Phase 2a sample: creator_fee_unclaimed is Pool.creator_fees after.
        "creator_fees": event["creator_fee_unclaimed"] - (event["coin_creator_fee"] if kept else 0)
        if creator_known
        else creator_fees,
        "creator_fees_from_event": creator_known,
        "protocol_fees": protocol_fees or 0,
        "protocol_fees_known": protocol_fees is not None,
        "creator_fee_unclaimed": event["creator_fee_unclaimed"],
        "event_missing_fields": len(missing),
        "event_missing": ",".join(event.get("_missing") or []),
    }


def _vaults_changed(tx: Mapping[str, Any], vaults: Iterable[str]) -> bool:
    pre, post = token_balances(tx, "pre"), token_balances(tx, "post")
    return any(
        (pre.get(v) or {}).get("amount") != (post.get(v) or {}).get("amount") for v in vaults
    )


def decode_window(
    txs: Sequence[Mapping[str, Any]], entry: Mapping[str, Any], *, complete: bool
) -> dict[str, Any]:
    """Rows, actions, non-swap transactions, counts and QA of one pool's window."""
    pool, first_slot = entry["pool"], int(entry["slot"])
    end_time = int(entry["block_time"]) + WINDOW_SECONDS
    vaults = (entry["pool_base_token_account"], entry["pool_quote_token_account"])
    counts: Counter[str] = Counter()
    ordered = sorted(
        {tx["transaction"]["signatures"][0]: tx for tx in txs}.values(),
        key=lambda tx: (tx["slot"], tx.get("transactionIndex", -1)),
    )
    counts["duplicates"] = len(txs) - len(ordered)
    rows: list[dict[str, Any]] = []
    actions: list[dict[str, Any]] = []
    non_swap: list[dict[str, Any]] = []
    protocol_fees: int | None = 0
    creator_fees = 0  # fallback for events without creator_fee_unclaimed
    last_slot = first_slot
    for tx in ordered:
        if tx["slot"] < first_slot or (tx.get("blockTime") or 0) > end_time:
            counts["transactions_outside_window"] += 1
            continue
        counts["transactions"] += 1
        last_slot = max(last_slot, tx["slot"])
        if tx["meta"].get("err") is not None:
            counts["transactions_failed"] += 1
            continue
        signature = tx["transaction"]["signatures"][0]
        creation = signature == entry["signature"]
        mine = pool_actions(tx, pool)
        if not mine:
            name = "external_vault_change" if _vaults_changed(tx, vaults) else "reference_only"
            mine = [{"type": "action", "name": name}]
        swapped = False
        for position, action in enumerate(mine):
            if action["type"] == "swap":
                row = _row(
                    action,
                    tx,
                    seq=len(rows),
                    position=position,
                    protocol_fees=protocol_fees,
                    creator_fees=creator_fees,
                )
                rows.append(row)
                swapped = True
                if protocol_fees is not None and row["fees_kept"]:
                    protocol_fees += row["protocol_fee"] - row["buyback_fee"]
                creator_fees = row["creator_fees"] + (
                    row["coin_creator_fee"] if row["fees_kept"] else 0
                )
                counts[f"swap_{row['instruction']}_{row['variant']}"] += 1
            else:
                name = action["name"]
                counts[f"action_{name}"] += 1
                if name == "sweep_protocol_fee":
                    protocol_fees = None  # the bucket is no longer known
                if name == "sweep_creator_fee":
                    creator_fees = 0
                actions.append(
                    {
                        "slot": tx["slot"],
                        "tx_index": tx.get("transactionIndex", -1),
                        "signature": signature,
                        "after_seq": len(rows) - 1,
                        "name": name,
                        "part_of_creation": creation,
                    }
                )
        if not swapped:
            non_swap.append(
                {
                    "slot": tx["slot"],
                    "tx_index": tx.get("transactionIndex", -1),
                    "signature": signature,
                    "instructions": log_instruction_names(tx),
                    "pool_actions": [a["name"] for a in mine],
                }
            )
    counts["swap_rows"] = len(rows)
    counts["non_swap_transactions"] = len(non_swap)
    if complete:
        coverage_end = max(int(entry.get("window_end_slot_lower_bound") or first_slot), last_slot)
    else:
        coverage_end = last_slot
    qa = quality_control(rows, actions, entry)
    return {
        "rows": rows,
        "actions": actions,
        "non_swap_txs": non_swap,
        "counts": dict(sorted(counts.items())),
        "coverage_end_slot": coverage_end,
        "qa": qa,
        "qa_ok": qa_passes(qa),
    }


# --------------------------------------------------------------------------- quality control


def _event_amounts(row: Mapping[str, Any]) -> dict[str, int]:
    """What the chain did, in the AMM module's terms (see test_execution_amm_onchain)."""
    common = {
        "lp_fee": row["lp_fee"],
        "protocol_fee": row["protocol_fee"],
        "creator_fee": row["coin_creator_fee"],
        "buyback_fee": row["buyback_fee"],
    }
    if row["instruction"] == "buy_exact_quote_in":
        return {
            "quote": row["quote_amount"],
            "quote_swapped": row["user_quote_amount"],
            "base": row["base_amount"],
            **common,
        }
    if row["instruction"] == "buy":
        return {
            "quote": row["user_quote_amount"],
            "quote_swapped": row["quote_amount"],
            "base": row["base_amount"],
            **common,
        }
    return {
        "quote": row["user_quote_amount"],
        "quote_swapped": row["quote_amount"],
        "base": row["base_amount"],
        **common,
    }


def quality_control(
    rows: Sequence[Mapping[str, Any]],
    actions: Sequence[Mapping[str, Any]],
    entry: Mapping[str, Any],
) -> dict[str, int]:
    """Consistency counts of consecutive swaps (no outcome is computed).

    A pair (k, k+1) matches when the AMM state after swap k equals the event pre-state of
    swap k+1 on quote vault, base vault, virtual quote reserves, base supply and creator
    fees. A mismatch is explained when an unmodelled action lies between them or swap k is
    not modelled; a mismatch in the base supply alone (a burn outside the pool) is counted
    apart. Everything else is unexplained.
    """
    mayhem = bool(entry.get("is_mayhem_mode"))
    qa: Counter[str] = Counter()
    between: dict[int, list[str]] = {}
    for action in actions:
        if action["name"] in STATE_NEUTRAL_ACTIONS or action.get("part_of_creation"):
            continue
        between.setdefault(int(action["after_seq"]), []).append(action["name"])
    snapshot = FeeSchedule.load_snapshot()
    flags = {
        "has_coin_creator": entry.get("coin_creator") not in (None, ZERO_KEY),
        "creator_fee_bps": int(entry.get("creator_fee_bps") or 0),
        "is_mayhem_mode": mayhem,
    }
    for row in rows:
        qa["rows"] += 1
        if row["event_missing_fields"]:
            qa["rows_with_missing_event_fields"] += 1
        if not row.get("base_supply_from_event", True):
            qa["rows_base_supply_assumed"] += 1
        if is_modelled(row) and row["fees_kept"] != (row["variant"] == "v2"):
            qa["rows_fees_kept_not_matching_variant"] += 1
        if not is_modelled(row):
            qa["rows_unmodelled"] += 1
        try:
            state = row_pre_state(row, **flags)
            rates = snapshot.rates_for(state.market_cap_lamports())
            creator = (state.creator_fee_bps or rates.creator_bps) if state.has_coin_creator else 0
            if (rates.lp_bps, rates.protocol_bps, creator) != (
                row["lp_fee_bps"],
                row["protocol_fee_bps"],
                row["coin_creator_fee_bps"],
            ):
                qa["rows_rates_differ_from_fee_snapshot"] += 1
        except SwapError:
            qa["rows_rates_not_checkable"] += 1
    results: dict[int, Any] = {}
    for row in rows:
        if not is_modelled(row):
            continue
        try:
            results[int(row["seq"])] = simulate_row(row, is_mayhem_mode=mayhem)
        except SwapError:
            results[int(row["seq"])] = None
            qa["simulation_errors"] += 1
            continue
        result = results[int(row["seq"])]
        got = {
            "quote": result.quote,
            "quote_swapped": result.quote_swapped,
            "base": result.base,
            "lp_fee": result.lp_fee,
            "protocol_fee": result.protocol_fee,
            "creator_fee": result.creator_fee,
            "buyback_fee": result.buyback_fee,
        }
        if got != _event_amounts(row):
            qa["amount_mismatches"] += 1
    for previous, current in zip(rows, rows[1:]):
        qa["pairs"] += 1
        unmodelled_between = bool(between.get(int(previous["seq"])))
        if unmodelled_between:
            qa["pairs_with_unmodelled_action"] += 1
        result = results.get(int(previous["seq"]))
        if result is None:
            if is_modelled(previous) and not unmodelled_between:
                qa["pairs_simulation_error_unexplained"] += 1
            else:
                qa["pairs_not_replayable"] += 1
            continue
        after = result.state_after
        differing = [f for f in STATE_FIELDS if getattr(after, f) != int(current[f])]
        if not differing:
            qa["pairs_matched"] += 1
        elif unmodelled_between:
            qa["pairs_mismatch_with_unmodelled_action"] += 1
        elif differing == ["base_supply"]:
            qa["pairs_mismatch_supply_only"] += 1
        else:
            qa["pairs_mismatch_unexplained"] += 1
    # The first swap against the creation balances, when nothing else came between.
    qa["creation_mismatch"] = 0
    if rows and not between.get(-1):
        first = rows[0]
        creation = (
            entry.get("quote_reserve_after_migration"),
            entry.get("base_reserve_after_migration"),
            entry.get("virtual_quote_at_creation") or 0,
        )  # no InitBoostEvent: 0
        same_tx = first["signature"] == entry.get("signature")
        if not same_tx and creation != (
            first["quote_vault"],
            first["base_vault"],
            first["virtual_quote"],
        ):
            qa["creation_mismatch"] = 1
    for key in (
        "pairs",
        "pairs_matched",
        "pairs_mismatch_unexplained",
        "pairs_mismatch_with_unmodelled_action",
        "pairs_mismatch_supply_only",
        "pairs_simulation_error_unexplained",
        "amount_mismatches",
    ):
        qa.setdefault(key, 0)
    return dict(sorted(qa.items()))


def qa_passes(qa: Mapping[str, int]) -> bool:
    """False when any pair or the creation check has no explanation."""
    return (
        qa.get("pairs_mismatch_unexplained", 0) == 0
        and qa.get("pairs_simulation_error_unexplained", 0) == 0
        and qa.get("creation_mismatch", 0) == 0
    )


# --------------------------------------------------------------------------- budgets


class Ledger:
    """Append-only record of every request's credits (``credits.jsonl``)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.by_week: Counter[str] = Counter()
        self.by_pool: Counter[str] = Counter()
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                self.by_week[item["week"]] += item["credits"]
                self.by_pool[item["pool"]] += item["credits"]

    @property
    def total(self) -> int:
        return sum(self.by_week.values())

    def add(self, *, week: str, pool: str, method: str, credits: int) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(
                json.dumps(
                    {
                        "week": week,
                        "pool": pool,
                        "method": method,
                        "credits": credits,
                        "utc": datetime.now(UTC).isoformat(timespec="seconds"),
                    }
                )
                + "\n"
            )
            handle.flush()
            os.fsync(handle.fileno())
        self.by_week[week] += credits
        self.by_pool[pool] += credits


class TotalBudgetReached(Exception):
    """The hard total budget would be exceeded by the next request."""


# --------------------------------------------------------------------------- download


def request_options(entry: Mapping[str, Any], token: str | None) -> dict[str, Any]:
    options: dict[str, Any] = {
        "transactionDetails": "full",
        "sortOrder": "asc",
        "limit": PAGE_LIMIT,
        "encoding": "json",
        "maxSupportedTransactionVersion": 1,
        "commitment": "finalized",
        "filters": {
            "slot": {"gte": int(entry["slot"])},
            "blockTime": {"lte": int(entry["block_time"]) + WINDOW_SECONDS},
            "status": "succeeded",
            "tokenAccounts": "balanceChanged",
        },
    }
    if token:
        options["paginationToken"] = token
    return options


def _pages(raw_dir: Path) -> list[Path]:
    return sorted(raw_dir.glob("page_*.json.gz"))


def pages_allowed(pool_budget: int) -> int:
    """Pages a pool may use: what its credit cap pays for."""
    return max(pool_budget, 0) // PAGE_CREDITS


def download_window(
    rpc: Any,
    entry: Mapping[str, Any],
    week: str,
    raw_dir: Path,
    ledger: Ledger,
    total_budget: int,
    pool_budget: int = POOL_BUDGET,
) -> tuple[list[dict[str, Any]], bool, bool]:
    """All cached and new pages of the pool's window: (transactions, complete, capped).

    ``capped`` is true when the pool has already spent ``pool_budget`` credits (all runs): no
    further page is requested and the window stays incomplete. Raises
    :class:`TotalBudgetReached` before a request that would pass the total budget (pages
    already fetched stay cached).
    """
    txs: list[dict[str, Any]] = []
    token: str | None = None
    complete = False
    allowed = pages_allowed(pool_budget)
    pages = _pages(raw_dir)
    for path in pages[:allowed]:  # cached pages beyond the cap are never read
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            result = json.load(handle)["result"]
        txs += result.get("data") or []
        token = result.get("paginationToken")
    if pages and not token:
        return txs, True, False
    number = len(pages)
    while not complete:
        if ledger.by_pool[entry["pool"]] >= pool_budget or number >= allowed:
            return txs, False, True
        if ledger.total + PAGE_CREDITS > total_budget:
            raise TotalBudgetReached
        before = rpc.credits
        try:
            result = rpc.call(
                "getTransactionsForAddress", [entry["pool"], request_options(entry, token)]
            )
        finally:
            ledger.add(
                week=week,
                pool=entry["pool"],
                method="getTransactionsForAddress",
                credits=rpc.credits - before,
            )
        raw_dir.mkdir(parents=True, exist_ok=True)
        path = raw_dir / f"page_{number:04d}.json.gz"
        tmp = path.with_name(path.name + ".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as handle:
            json.dump({"token_in": token, "result": result}, handle)
        os.replace(tmp, path)
        number += 1
        data = result.get("data") or []
        txs += data
        token = result.get("paginationToken")
        complete = not token or not data
    return txs, complete, False


def write_pool(
    out_dir: Path,
    entry: Mapping[str, Any],
    week: str,
    window: Mapping[str, Any],
    *,
    complete: bool,
    credits: int,
    pages: int,
    pages_cached: int | None = None,
    capped: bool = False,
) -> dict[str, Any]:
    """Write ``{pool}.parquet`` and ``{pool}.meta.json``; return the meta."""
    pool = entry["pool"]
    out_dir.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(list(window["rows"]), schema=ROW_SCHEMA)
    tmp = out_dir / f"{pool}.parquet.tmp"
    pq.write_table(table, tmp)
    os.replace(tmp, out_dir / f"{pool}.parquet")
    migration = {
        key: entry.get(key)
        for key in (
            "signature",
            "slot",
            "block_time",
            "base_mint",
            "quote_mint",
            "coin_creator",
            "creator_fee_bps",
            "is_mayhem_mode",
            "pool_base_token_account",
            "pool_quote_token_account",
            "base_reserve_after_migration",
            "quote_reserve_after_migration",
            "virtual_quote_at_creation",
            "same_tx_swaps",
        )
    }
    meta = {
        "pool": pool,
        "week": week,
        "rank": entry.get("rank"),
        "migration": migration,
        "window": {
            "start_slot": int(entry["slot"]),
            "end_block_time": int(entry["block_time"]) + WINDOW_SECONDS,
            "window_end_slot_lower_bound": entry.get("window_end_slot_lower_bound"),
        },
        "window_complete": complete,
        "capped_pool_budget": capped,
        "coverage_end_slot": window["coverage_end_slot"],
        "api_filters": {
            "status": "succeeded",
            "tokenAccounts": "balanceChanged",
            "note": "failed transactions are filtered out by the API",
        },
        "counts": window["counts"],
        "credits": credits,
        "pages": pages,
        "pages_used": pages,
        "pages_cached": pages if pages_cached is None else pages_cached,
        "qa": window["qa"],
        "qa_ok": window["qa_ok"],
        "non_swap_txs": window["non_swap_txs"],
        "actions": window["actions"],
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    tmp_meta = out_dir / f"{pool}.meta.json.tmp"
    tmp_meta.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp_meta, out_dir / f"{pool}.meta.json")
    return meta


# --------------------------------------------------------------------------- run


def run_swaps(
    rpc: Any,
    *,
    cohort_path: Path,
    out_dir: Path,
    raw_dir: Path,
    weeks: Iterable[str] = WEEKS,
    max_pools: int | None = None,
    dry_run: bool = False,
    week_budget: int = WEEK_BUDGET,
    total_budget: int = TOTAL_BUDGET,
    pool_budget: int = POOL_BUDGET,
    redecode: bool = False,
) -> dict[str, Any]:
    """Download what is missing for the part-A pools of ``weeks``; resumable by pool.

    ``redecode`` makes no request: every selected pool whose raw pages are cached is decoded
    again and its parquet and meta rewritten (for a decoder fix).

    A pool that reaches ``pool_budget`` credits is finalised with the pages it has (status
    ``capped_pool_budget``) and never requested again.
    """
    cohort = json.loads(cohort_path.read_text(encoding="utf-8"))
    selected = [week for week in sorted(cohort["weeks"]) if week in set(weeks)]
    ledger = Ledger(out_dir / "credits.jsonl")
    index_path = out_dir / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else {}
    statuses: dict[str, dict[str, Any]] = index.get("pools", {})
    started = 0
    capped_now = 0
    allowed = pages_allowed(pool_budget)
    stopped_total = False
    for week in sorted(cohort["weeks"]):
        for entry in cohort["weeks"][week]["pools"]:
            if not entry.get("part_a"):
                continue
            pool = entry["pool"]
            state = statuses.setdefault(
                pool, {"week": week, "rank": entry.get("rank"), "status": "pending"}
            )
            meta_path = out_dir / f"{pool}.meta.json"
            if redecode:
                if week in selected and _pages(raw_dir / pool):
                    cached = len(_pages(raw_dir / pool))
                    complete = _cached_complete(raw_dir / pool, allowed)
                    capped = not complete and (
                        _meta_capped(meta_path)
                        or ledger.by_pool[pool] >= pool_budget
                        or cached >= allowed
                    )
                    _decode_and_write(
                        out_dir,
                        entry,
                        week,
                        _cached(raw_dir / pool, allowed),
                        complete,
                        ledger,
                        min(cached, allowed),
                        state,
                        capped=capped,
                        pages_cached=cached,
                    )
                continue
            if meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if meta.get("window_complete"):
                    state["status"] = "done"
                    continue
                if meta.get("capped_pool_budget"):
                    state["status"] = "capped_pool_budget"  # final: never requested again
                    continue
            if week not in selected or stopped_total:
                continue
            pool_raw = raw_dir / pool
            if not _pages(pool_raw) and ledger.by_week[week] >= week_budget:
                state["status"] = "skipped_budget"
                continue
            if dry_run:
                state["status"] = "would_download"
                continue
            over_cap = (
                ledger.by_pool[pool] >= pool_budget or len(_pages(pool_raw)) >= allowed
            )  # finalised without any request
            if max_pools is not None and started >= max_pools and not over_cap:
                continue
            if not over_cap:
                started += 1
            log.info(
                "downloading pool", extra={"week": week, "pool": pool, "rank": entry.get("rank")}
            )
            try:
                txs, complete, capped = download_window(
                    rpc, entry, week, pool_raw, ledger, total_budget, pool_budget
                )
            except TotalBudgetReached:
                stopped_total = True
                log.warning(
                    "total credit budget reached: stopping",
                    extra={"spent": ledger.total, "budget": total_budget},
                )
                txs, complete, capped = _cached(pool_raw, allowed), False, False
                if not txs:
                    continue
            except RpcFailure as error:
                state["status"] = "error"
                state["error"] = str(error)
                log.warning("pool download failed", extra={"pool": pool, "error": str(error)})
                continue
            if capped and not complete:
                capped_now += 1
                log.warning(
                    "pool credit cap reached: pool finalised with what is downloaded",
                    extra={"pool": pool, "spent": ledger.by_pool[pool], "pool_budget": pool_budget},
                )
            cached = len(_pages(pool_raw))
            _decode_and_write(
                out_dir,
                entry,
                week,
                txs,
                complete,
                ledger,
                min(cached, allowed),
                state,
                capped=capped and not complete,
                pages_cached=cached,
            )
    counts = Counter(state["status"] for state in statuses.values())
    summary = {
        "status": dict(counts),
        "credits_total": ledger.total,
        "credits_by_week": dict(sorted(ledger.by_week.items())),
        "pools_capped": counts["capped_pool_budget"],
        "pools_capped_this_run": capped_now,
        "stopped_total_budget": stopped_total,
        "dry_run": dry_run,
        "week_budget": week_budget,
        "pool_budget": pool_budget,
        "total_budget": total_budget,
    }
    log.info(
        "swaps run summary",
        extra={
            key: summary[key]
            for key in (
                "pools_capped",
                "pools_capped_this_run",
                "credits_total",
                "stopped_total_budget",
            )
        },
    )
    if not dry_run:
        document = {
            **summary,
            "pools": statuses,
            "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        out_dir.mkdir(parents=True, exist_ok=True)
        tmp = index_path.with_name("index.json.tmp")
        tmp.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, index_path)
    return summary


def _decode_and_write(
    out_dir: Path,
    entry: Mapping[str, Any],
    week: str,
    txs: list[dict[str, Any]],
    complete: bool,
    ledger: Ledger,
    pages: int,
    state: dict[str, Any],
    *,
    capped: bool = False,
    pages_cached: int | None = None,
) -> None:
    pool = entry["pool"]
    window = decode_window(txs, entry, complete=complete)
    meta = write_pool(
        out_dir,
        entry,
        week,
        window,
        complete=complete,
        credits=ledger.by_pool[pool],
        pages=pages,
        pages_cached=pages_cached,
        capped=capped,
    )
    state.update(
        {
            "status": "done" if complete else "capped_pool_budget" if capped else "incomplete",
            "credits": meta["credits"],
            "qa_ok": meta["qa_ok"],
        }
    )
    state.pop("error", None)
    log.info(
        "pool written",
        extra={
            "pool": pool,
            "complete": complete,
            "capped": capped,
            "rows": meta["counts"].get("swap_rows", 0),
            "credits": meta["credits"],
            "qa_ok": meta["qa_ok"],
        },
    )


def _meta_capped(meta_path: Path) -> bool:
    return meta_path.exists() and bool(
        json.loads(meta_path.read_text(encoding="utf-8")).get("capped_pool_budget")
    )


def _cached_complete(raw_dir: Path, limit: int | None = None) -> bool:
    """Whether the last of the first ``limit`` cached pages ends the window."""
    pages = _pages(raw_dir)[:limit]
    if not pages:
        return False
    with gzip.open(pages[-1], "rt", encoding="utf-8") as handle:
        result = json.load(handle)["result"]
    return not result.get("paginationToken") or not result.get("data")


def _cached(raw_dir: Path, limit: int | None = None) -> list[dict[str, Any]]:
    """Transactions of the first ``limit`` cached pages, read one page at a time."""
    txs: list[dict[str, Any]] = []
    for path in _pages(raw_dir)[:limit]:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            txs += json.load(handle)["result"].get("data") or []
    return txs


# --------------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m cryptolab.solana.study.swaps", description=__doc__.splitlines()[0]
    )
    parser.add_argument("--weeks", nargs="+", default=list(WEEKS), choices=WEEKS, metavar="WEEK")
    parser.add_argument("--max-pools", type=int, default=None, help="pools started in this run")
    parser.add_argument("--dry-run", action="store_true", help="show the plan; no requests")
    parser.add_argument(
        "--redecode",
        action="store_true",
        help="rebuild parquet and meta from the raw cache; no requests",
    )
    parser.add_argument(
        "--week-budget",
        type=int,
        default=WEEK_BUDGET,
        help="credits a week may spend before no new pool starts in it",
    )
    parser.add_argument(
        "--pool-budget",
        type=int,
        default=POOL_BUDGET,
        help="credits a pool may spend in total (all runs) before it is "
        "finalised with what is downloaded",
    )
    parser.add_argument(
        "--total-budget", type=int, default=TOTAL_BUDGET, help="credits all runs may spend in total"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    from cryptolab.logging_setup import configure_logging
    from cryptolab.solana.chain.rpc import HeliusRpc

    args = build_parser().parse_args(argv)

    config = load_config()
    data_root = config.paths.data_root
    rpc = None if args.dry_run or args.redecode else HeliusRpc()
    stamp = datetime.now(UTC).strftime("%Y%m%d")
    configure_logging(
        config.logging.level,
        log_file=data_root / config.logging.directory / f"puerta_a_swaps_{stamp}.jsonl",
        secrets=rpc.secret_values() if rpc else (),
    )
    base = data_root / "puerta_a"
    summary = run_swaps(
        rpc,
        cohort_path=base / "cohort" / "cohort.json",
        out_dir=base / "swaps",
        raw_dir=base / "swaps_raw",
        weeks=args.weeks,
        max_pools=args.max_pools,
        dry_run=args.dry_run,
        week_budget=args.week_budget,
        pool_budget=args.pool_budget,
        total_budget=args.total_budget,
        redecode=args.redecode,
    )
    print(json.dumps(summary, indent=1))
    if summary["stopped_total_budget"]:
        print("STOPPED: the total credit budget is exhausted", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
