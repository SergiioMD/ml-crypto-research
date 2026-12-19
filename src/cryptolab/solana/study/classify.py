"""Classification of one signature of the pump.fun migration account.

Classes:

* ``migration``: the transaction runs pump_amm ``create_pool``. The pool, its mints and its
  vaults are read from the ``create_pool`` accounts in IDL order (not guessed from balances),
  then checked against the ``Pool`` account read with ``getAccountInfo``.
* ``noop``: a log line contains "already migrated" (a duplicate call).
* ``other``: anything else; the instruction names from the logs are kept.
* ``error``: the data could not be obtained (retried on the next run).

A migration is **standard** when the pool account agrees with the instruction, the quote
mint is wrapped SOL and the pool is not in mayhem mode. The mayhem flag is the
``create_pool`` argument (state at creation) when the instruction carries it, else the
account's.
"""

from __future__ import annotations

import base64
from typing import Any

from cryptolab.solana.chain.pumpswap import (
    CREATE_POOL_ACCOUNTS,
    PUMP_AMM_PROGRAM,
    WSOL,
    account_keys,
    amm_actions,
    decode_create_pool_args,
    decode_pool,
    init_boost_events,
    log_instruction_names,
    token_balances,
)
from cryptolab.solana.chain.rpc import RpcFailure

TX_OPTIONS = {"encoding": "json", "maxSupportedTransactionVersion": 1, "commitment": "finalized"}


def classify_transaction(tx: dict[str, Any]) -> dict[str, Any]:
    """Classify a ``getTransaction`` result (``json`` encoding). Pure function."""
    names = log_instruction_names(tx)
    base = {
        "slot": tx.get("slot"),
        "block_time": tx.get("blockTime"),
        "tx_version": tx.get("version"),
        "instructions": names,
    }
    if tx["meta"].get("err") is not None:
        return {"kind": "other", "failed": True, **base}
    actions = amm_actions(tx)
    creates = [a for a in actions if a["type"] == "action" and a["name"] == "create_pool"]
    if not creates:
        logs = tx["meta"].get("logMessages") or []
        if any("already migrated" in line for line in logs):
            return {"kind": "noop", **base}
        keys = account_keys(tx)
        programs = [
            keys[ix["programIdIndex"]] for ix in tx["transaction"]["message"]["instructions"]
        ]
        return {"kind": "other", "programs": programs, **base}
    create = creates[0]
    accounts = dict(zip(CREATE_POOL_ACCOUNTS, create["accounts"]))
    args = decode_create_pool_args(create["data"])
    pool = accounts["pool"]
    post = token_balances(tx, "post")
    base_vault, quote_vault = (
        accounts["pool_base_token_account"],
        accounts["pool_quote_token_account"],
    )
    boosts = [event for event in init_boost_events(tx) if event["pool"] == pool]
    swaps = [a for a in actions if a["type"] == "swap" and a["pool"] == pool]
    return {
        "kind": "migration",
        **base,
        "create_pool_count": len(creates),
        "pool": pool,
        "base_mint": accounts["base_mint"],
        "quote_mint": accounts["quote_mint"],
        "lp_mint": accounts["lp_mint"],
        "creator": accounts["creator"],
        "pool_base_token_account": base_vault,
        "pool_quote_token_account": quote_vault,
        "coin_creator_args": args["coin_creator"],
        "is_mayhem_mode_args": args["is_mayhem_mode"] if args["has_is_mayhem_mode"] else None,
        "create_pool_args_bytes": args["args_bytes"],
        "base_amount_in": args["base_amount_in"],
        "quote_amount_in": args["quote_amount_in"],
        "base_reserve_after_migration": post.get(base_vault, {}).get("amount"),
        "quote_reserve_after_migration": post.get(quote_vault, {}).get("amount"),
        # None: no InitBoostEvent, so the pool starts without virtual reserves (0).
        "virtual_quote_at_creation": boosts[0]["virtual_quote_reserves"] if boosts else None,
        "same_tx_swaps": len(swaps),
        "same_tx_actions": [
            a["name"] for a in actions if a["type"] == "action" and pool in a["accounts"]
        ],
    }


def complete_with_account(record: dict[str, Any], response: dict[str, Any]) -> dict[str, Any]:
    """Add the ``Pool`` account fields and the ``standard`` flag to a migration record.

    Raises :class:`LookupError` when the account does not exist (treated as an error and
    retried, since a PumpSwap pool is never closed).
    """
    value = response.get("value") if response else None
    if value is None:
        raise LookupError("pool account not found")
    out = dict(record)
    out["account_read_slot"] = (response.get("context") or {}).get("slot")
    out["account_owner"] = value.get("owner")
    account = decode_pool(base64.b64decode(value["data"][0]))
    out.update(
        {
            "coin_creator": account["coin_creator"],
            "is_mayhem_mode_account": account["is_mayhem_mode"],
            "is_cashback_coin": account["is_cashback_coin"],
            "virtual_quote_reserves": account["virtual_quote_reserves"],
            "creator_fee_bps": account["creator_fee_bps"],
            "is_holder_reward": account["is_holder_reward"],
            "account_protocol_fees": account["protocol_fees"],
            "account_creator_fees": account["creator_fees"],
            "account_bytes": account["bytes"],
        }
    )
    out["account_consistent"] = (
        value.get("owner") == PUMP_AMM_PROGRAM
        and not account["truncated"]
        and account["base_mint"] == record["base_mint"]
        and account["quote_mint"] == record["quote_mint"]
        and account["pool_base_token_account"] == record["pool_base_token_account"]
        and account["pool_quote_token_account"] == record["pool_quote_token_account"]
    )
    args_flag = record.get("is_mayhem_mode_args")
    out["is_mayhem_mode"] = account["is_mayhem_mode"] if args_flag is None else args_flag
    out["is_mayhem_mode_source"] = "account" if args_flag is None else "create_pool_args"
    out["standard"] = bool(
        out["account_consistent"] and record["quote_mint"] == WSOL and not out["is_mayhem_mode"]
    )
    return out


def classify_signature(rpc: Any, signature: str) -> dict[str, Any]:
    """Classify one signature with 1 ``getTransaction`` (+1 ``getAccountInfo``).

    Never raises for data problems: they become ``{"kind": "error"}`` records. The record
    carries the credits it cost.
    """
    before = rpc.credits
    try:
        tx = rpc.call("getTransaction", [signature, TX_OPTIONS])
        if tx is None:
            raise LookupError("transaction not found")
        record = classify_transaction(tx)
        if record["kind"] == "migration":
            account = rpc.call(
                "getAccountInfo",
                [record["pool"], {"encoding": "base64", "commitment": "finalized"}],
            )
            record = complete_with_account(record, account)
    except RpcFailure as error:
        record = {"kind": "error", "error": str(error)}
    except (LookupError, ValueError, TypeError) as error:
        record = {"kind": "error", "error": f"{type(error).__name__}: {str(error)[:200]}"}
    return {"signature": signature, **record, "credits": rpc.credits - before}
