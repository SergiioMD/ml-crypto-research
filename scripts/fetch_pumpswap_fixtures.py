"""Download real PumpSwap swaps and write the versioned validation sample.

Research only: this script reads public chain data and never signs or sends anything.

Stages (run in order; ``build`` and ``schedule`` work offline from the raw cache):

    python scripts/fetch_pumpswap_fixtures.py fetch      # pages of full transactions per pool
    python scripts/fetch_pumpswap_fixtures.py accounts   # fee_config, global_config, Pool accounts
    python scripts/fetch_pumpswap_fixtures.py schedule   # config/pumpswap_fee_schedule.json
    python scripts/fetch_pumpswap_fixtures.py build      # tests/fixtures/pumpswap_swaps.json

Raw responses go to ``<data_root>/fase_2a/raw`` (outside the repository). The Helius key
is read from ``HELIUS_API_KEY`` and never printed: errors are reported by HTTP status only,
because the request URL contains the key.
"""

from __future__ import annotations

import base64
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cryptolab.config import REPO_ROOT, load_config
from cryptolab.solana.chain.codec import Reader
from cryptolab.solana.chain.pumpswap import (
    PUMP_AMM_PROGRAM,
    PUMP_FEES_PROGRAM,
    ZERO_KEY,
    decode_pool,
    extract,
)
from cryptolab.solana.chain.rpc import HeliusRpc

FEE_CONFIG = "5PHirr8joyTMp9JMm6nW7hNDVyEYdkzDqazxPD7RaTjx"  # PDA ["fee_config", pump_amm]
GLOBAL_CONFIG = "ADyA8hdefvWN2dbGGWFotbzWxrAvLW83WG6QCVXvJKqw"

RAW = load_config().paths.data_root / "fase_2a" / "raw"
FIXTURE = REPO_ROOT / "tests" / "fixtures" / "pumpswap_swaps.json"
SCHEDULE = REPO_ROOT / "config" / "pumpswap_fee_schedule.json"

# Pools to sample: (pool, sort order, pages of up to 100 transactions). "asc" starts at the
# pool's creation, where trading is dense and the price crosses the first fee tiers.
POOLS: list[tuple[str, str, int]] = [
    ("7CTjY1EK7r4RbcuMW6RGbeXomVUrEyeCvRje5Mz7xiGo", "asc", 3),
    ("H9cKr3xDcydh9R84Zd9kKdmtXEJBuzLFtTvKnSQmNCvJ", "asc", 3),
    ("H9cKr3xDcydh9R84Zd9kKdmtXEJBuzLFtTvKnSQmNCvJ", "desc", 2),
    ("8rXw19EFUE6xeLtJPDdZq3Aq68Le6MLK5x9TKr4a7M8X", "asc", 3),
    ("DsWYUJ4teUtWc3R3EesrxBsoF6Y3s4yX1HYmF16Ghf1W", "asc", 3),
    ("B66Aiwz5deT3WTryDS5E1BsM8BwX23CCJhjRQLr8fojQ", "asc", 2),
    ("FoqE7dZTA6pCEU8Ko2WjZqR9B2WxM1fcJqFEYsi769A9", "asc", 2),
    ("84GPAQCgKkdPx4e6VsBWnn1NUm38FgUikuFRQWp5B7u3", "asc", 2),
]

# --------------------------------------------------------------------------- RPC

_CLIENT: HeliusRpc | None = None


def rpc(method: str, params: list[Any]) -> Any:
    """Call Helius JSON-RPC with back-off on HTTP 429. One request at a time."""
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = HeliusRpc()
    return _CLIENT.call(method, params)


def credits_spent() -> int:
    return _CLIENT.credits if _CLIENT else 0


def calls() -> dict[str, int]:
    return dict(_CLIENT.calls) if _CLIENT else {}


# --------------------------------------------------------------------------- decoding
# Decoders live in cryptolab.solana.chain.pumpswap; this script only builds the fixture.

# Event fields copied into the fixture (the rest are user accounts and volume tracking).
_KEEP_EVENT_FIELDS = {
    "base_amount_out",
    "max_quote_amount_in",
    "base_amount_in",
    "min_quote_amount_out",
    "min_base_amount_out",
    "quote_amount_in",
    "quote_amount_out",
    "quote_amount_in_with_lp_fee",
    "quote_amount_out_without_lp_fee",
    "user_quote_amount_in",
    "user_quote_amount_out",
    "lp_fee_basis_points",
    "lp_fee",
    "protocol_fee_basis_points",
    "protocol_fee",
    "coin_creator_fee_basis_points",
    "coin_creator_fee",
    "buyback_fee_basis_points",
    "buyback_fee",
    "cashback_fee_basis_points",
    "cashback",
    "holder_rewards_bps",
    "holder_rewards",
    "creator_fee_unclaimed",
    "ix_name",
}

# --------------------------------------------------------------------------- fetch


def _page_path(pool: str, order: str, number: int) -> Path:
    return RAW / pool / f"{order}_{number:03d}.json"


def fetch() -> None:
    """Download pages of full transactions for each pool into the raw cache."""
    for pool, order, pages in POOLS:
        token = None
        for number in range(pages):
            path = _page_path(pool, order, number)
            if path.exists():
                token = json.loads(path.read_text(encoding="utf-8")).get("paginationToken")
                if token is None:
                    break
                continue
            options: dict[str, Any] = {
                "transactionDetails": "full",
                "limit": 100,
                "sortOrder": order,
                "encoding": "json",
                "maxSupportedTransactionVersion": 1,
            }
            if token:
                options["paginationToken"] = token
            result = rpc("getTransactionsForAddress", [pool, options])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result), encoding="utf-8")
            token = result.get("paginationToken")
            print(f"{pool[:8]} {order} page {number}: {len(result.get('data') or [])} txs")
            if not token:
                break
    print("calls", calls(), "credits", credits_spent())


def accounts() -> None:
    """Read fee_config, global_config and every sampled Pool account (current state)."""
    pools = sorted({pool for pool, _, _ in POOLS})
    result = rpc(
        "getMultipleAccounts", [[FEE_CONFIG, GLOBAL_CONFIG, *pools], {"encoding": "base64"}]
    )
    read_at = datetime.now(UTC).isoformat(timespec="seconds")
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / "accounts.json").write_text(
        json.dumps(
            {
                "read_at_utc": read_at,
                "slot": result["context"]["slot"],
                "keys": [FEE_CONFIG, GLOBAL_CONFIG, *pools],
                "value": result["value"],
            }
        ),
        encoding="utf-8",
    )
    print("slot", result["context"]["slot"], "calls", calls(), "credits", credits_spent())


def _accounts() -> dict[str, Any]:
    raw = json.loads((RAW / "accounts.json").read_text(encoding="utf-8"))
    data = {
        key: base64.b64decode(value["data"][0])
        for key, value in zip(raw["keys"], raw["value"], strict=True)
    }
    owners = {key: value["owner"] for key, value in zip(raw["keys"], raw["value"], strict=True)}
    if owners[FEE_CONFIG] != PUMP_FEES_PROGRAM or any(
        owner != PUMP_AMM_PROGRAM for key, owner in owners.items() if key != FEE_CONFIG
    ):
        raise SystemExit("unexpected account owner in the accounts snapshot")
    return {"slot": raw["slot"], "read_at_utc": raw["read_at_utc"], "data": data}


def schedule() -> None:
    """Write the versioned fee schedule decoded from the on-chain fee_config account."""
    from cryptolab.solana.execution.fees import FeeSchedule

    snap = _accounts()
    data = snap["data"][FEE_CONFIG]
    parsed = FeeSchedule.from_account_data(data)
    document = {
        "source": {
            "account": FEE_CONFIG,
            "owner_program": PUMP_FEES_PROGRAM,
            "slot": snap["slot"],
            "read_at_utc": snap["read_at_utc"],
            "data_base64": base64.b64encode(data).decode(),
        },
        "units": "basis points per side; thresholds in lamports of market cap",
        "fee_tiers": [
            {
                "market_cap_lamports_threshold": tier.threshold,
                "lp_fee_bps": tier.rates.lp_bps,
                "protocol_fee_bps": tier.rates.protocol_bps,
                "creator_fee_bps": tier.rates.creator_bps,
            }
            for tier in parsed.tiers
        ],
    }
    SCHEDULE.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    print("wrote", SCHEDULE.relative_to(REPO_ROOT), len(parsed.tiers), "tiers")


# --------------------------------------------------------------------------- build


def _vault_balances(tx: dict[str, Any], pool: str) -> dict[str, dict[str, int]]:
    """Pool-owned token balances before and after the transaction, keyed by mint."""
    out: dict[str, dict[str, int]] = {"pre": {}, "post": {}}
    for side in ("pre", "post"):
        for balance in tx["meta"].get(f"{side}TokenBalances") or []:
            if balance.get("owner") == pool:
                out[side][balance["mint"]] = int(balance["uiTokenAmount"]["amount"])
    return out


def _load_pages(pool: str, order: str) -> list[dict[str, Any]]:
    txs: list[dict[str, Any]] = []
    for path in sorted((RAW / pool).glob(f"{order}_*.json")):
        txs += json.loads(path.read_text(encoding="utf-8")).get("data") or []
    return txs


def build() -> None:
    """Turn the raw cache into the compact, versioned fixture."""
    snap = _accounts()
    global_config = snap["data"][GLOBAL_CONFIG]
    reader = Reader(
        global_config, 8 + 32 + 8 + 8 + 1 + 32 * 8 + 8 + 32 + 32 + 32 + 1 + 32 * 7 + 1 + 32 * 8
    )
    buyback_bps = reader.uint(8)
    pools: dict[str, Any] = {}
    records: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    stats: Counter[str] = Counter()
    for pool, order, _ in POOLS:
        account = decode_pool(snap["data"][pool])
        pools[pool] = {
            key: account[key]
            for key in (
                "base_mint",
                "quote_mint",
                "coin_creator",
                "creator",
                "is_mayhem_mode",
                "is_cashback_coin",
                "creator_fee_bps",
                "is_holder_reward",
            )
        }
        # Boost reserves are virtual plus the fee buckets; constant between boost changes.
        pools[pool]["boost_reserves_now"] = (
            account["virtual_quote_reserves"] + account["protocol_fees"] + account["creator_fees"]
        )
        txs = _load_pages(pool, order)
        if order == "desc":
            txs.reverse()
        sequence = f"{pool[:8]}:{order}"
        position = 0
        gap: list[str] = []  # non-swap actions on this pool since the previous swap
        for tx in txs:
            if tx["meta"]["err"] is not None:
                stats["failed_tx"] += 1
                continue
            signature = tx["transaction"]["signatures"][0]
            actions = [a for a in extract(tx) if a.get("pool") == pool]
            balances = _vault_balances(tx, pool)
            for number, action in enumerate(actions):
                if action["kind"] != "swap":
                    stats[action["kind"]] += 1
                    gap.append(action["kind"])
                    continue
                event = action["event"]
                kept = event["protocol_fee_recipient"] == ZERO_KEY
                creator_fees_before = event["creator_fee_unclaimed"] - (
                    event["coin_creator_fee"] if kept else 0
                )
                record = {
                    "signature": signature,
                    "n": number,
                    "slot": tx["slot"],
                    "pool": pool,
                    "sequence": sequence,
                    "position": position,
                    "gap_before": gap,
                    "instruction": action["instruction"],
                    "variant": action["variant"],
                    "args": action["args"],
                    "pre": {
                        "quote_vault": event["pool_quote_token_reserves"],
                        "base_vault": event["pool_base_token_reserves"],
                        "virtual_quote": event["virtual_quote_reserves"],
                        "base_supply": event["base_supply"],
                        "creator_fees": creator_fees_before,
                    },
                    "event": {k: v for k, v in event.items() if k in _KEEP_EVENT_FIELDS},
                    "fees_kept_in_pool": kept,
                }
                if len(actions) == 1:
                    # Only one action on this pool in the transaction: the vault balances
                    # around the transaction are the state around this swap.
                    record["vaults_tx"] = {
                        "quote_pre": balances["pre"].get(account["quote_mint"]),
                        "quote_post": balances["post"].get(account["quote_mint"]),
                        "base_pre": balances["pre"].get(account["base_mint"]),
                        "base_post": balances["post"].get(account["base_mint"]),
                    }
                stats[f"{action['instruction']}_{action['variant']}"] += 1
                position += 1
                gap = []
                if (signature, number) not in seen:
                    seen.add((signature, number))
                    records.append(record)
    fixture = {
        "description": "Real PumpSwap swaps with their BuyEvent/SellEvent, for exact "
        "reproduction tests. Generated by scripts/fetch_pumpswap_fixtures.py. "
        "'pre' is the pool state the program priced against (from the event); "
        "'gap_before' lists other actions on the pool since the previous swap "
        "of the same sequence.",
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "accounts_slot": snap["slot"],
        "global_config": {"buyback_basis_points": buyback_bps},
        "pools": pools,
        "swaps": records,
    }
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(fixture, separators=(",", ":"))
    FIXTURE.write_text(text, encoding="utf-8")
    print("records", len(records), "bytes", len(text), dict(stats))


if __name__ == "__main__":
    stages = {"fetch": fetch, "accounts": accounts, "schedule": schedule, "build": build}
    if len(sys.argv) != 2 or sys.argv[1] not in stages:
        sys.exit(f"usage: {Path(__file__).name} {{{'|'.join(stages)}}}")
    stages[sys.argv[1]]()
