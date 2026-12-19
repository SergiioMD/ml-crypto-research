"""Decoding of PumpSwap (pump_amm) transactions, events and accounts.

Layouts, discriminators and account orders come from the official IDLs
(``pump-fun/pump-public-docs``: ``idl/pump_amm.json`` and ``idl/pump.json``). Transactions
are the ``json`` encoding of ``getTransaction`` / ``getTransactionsForAddress``.

Event semantics (checked against real swaps in tests/test_execution_amm_onchain.py):

* ``BuyEvent``/``SellEvent`` are Anchor CPI events: a self-invocation of pump_amm whose data
  is ``EVENT_IX_TAG + discriminator + Borsh body``. Their ``pool_*_token_reserves`` and
  ``virtual_quote_reserves`` are the pool state **before** the swap.
* A direct swap instruction (``buy``, ``buy_exact_quote_in``, ``sell`` and their ``_v2``)
  is followed by the event it emits. Events emitted inside another instruction
  (``multi_hop_swap``, ``boost_buy_and_burn``) carry no swap arguments of their own.
* ``protocol_fee_recipient`` equal to the zero key means the protocol and creator fees were
  kept in the pool (v2 behaviour); ``creator_fee_unclaimed`` is ``Pool.creator_fees`` after
  the swap.
"""

from __future__ import annotations

from typing import Any

from cryptolab.solana.chain.codec import Reader, b58decode

PUMP_AMM_PROGRAM = "pAMMBay6oceH9fJKBRHGP5D4bD4sWpmSwMn52FMfXEA"
PUMP_PROGRAM = "6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P"
PUMP_FEES_PROGRAM = "pfeeUxB6jkeY1Hxd7CsFCAjcbHA9rWtchMGdZ6VojVZ"
MIGRATION_AUTHORITY = "39azUYFWPz3VHgKCf3VChUwbpURdCHRxjWVowf5jUJjg"
WSOL = "So11111111111111111111111111111111111111112"
ZERO_KEY = "11111111111111111111111111111111"
EVENT_IX_TAG = bytes.fromhex("e445a52e51cb9a1d")

# Every pump_amm instruction discriminator (idl/pump_amm.json).
AMM_INSTRUCTIONS: dict[bytes, str] = {
    bytes.fromhex(k): v
    for k, v in {
        "2d3da597680031bd": "admin_cto_pool",
        "d10b7357d5177ccc": "admin_update_token_incentives",
        "694406af000723a2": "boost_buy_and_burn",
        "66063d1201daebea": "buy",
        "c62e1552b4d9e870": "buy_exact_quote_in",
        "c2ab1c46684d5b2f": "buy_exact_quote_in_v2",
        "b817ee6167c5d33d": "buy_v2",
        "253a237ebe35e4c5": "claim_cashback",
        "1004471ccc01281b": "claim_token_incentives",
        "f945a4da9667548a": "close_user_volume_accumulator",
        "a039592ab58b2b42": "collect_coin_creator_fee",
        "c9cff3724b6f2fbd": "create_config",
        "e992d18ecf6840bc": "create_pool",
        "f223c68952e1f2b6": "deposit",
        "b9adbb5ad80feee9": "disable",
        "ea66c2cb96483ee5": "extend_account",
        "8ce9215e845ac28f": "init_boost",
        "5e06ca73ff60e8b7": "init_user_volume_accumulator",
        "d0089f044aaf103a": "migrate_pool_coin_creator",
        "2b644913e9f66f94": "multi_hop_swap",
        "33e685a4017f83ad": "sell",
        "5df6823ce7e940b2": "sell_v2",
        "e3954c2a8227eacd": "set_boost_authority",
        "d295802dbc3a4eaf": "set_coin_creator",
        "6faca2e87259d58e": "set_reserved_fee_recipients",
        "20f6bf3408c949ba": "sweep_creator_fee",
        "0830be07b644b7e5": "sweep_protocol_fee",
        "561fc057a3574fee": "sync_user_volume_accumulator",
        "75a1a04adf897663": "toggle_boost",
        "7367e0ffbd5956c3": "toggle_cashback_enabled",
        "01096fd0641fffa3": "toggle_mayhem_mode",
        "8b348655e4e56cf1": "transfer_creator_fees_to_pump",
        "01214eb921432c5c": "transfer_creator_fees_to_pump_v2",
        "a1b028d53cb8b3e4": "update_admin",
        "fbe0ab92a01a71e9": "update_buyback_config",
        "3dafa0f9424288af": "update_creator_fee_config",
        "68b867f258976b14": "update_fee_config",
        "b712469c946da122": "withdraw",
    }.items()
}

# Swap instructions: (instruction, variant, argument names), all arguments u64.
SWAP_INSTRUCTIONS: dict[str, tuple[str, str, tuple[str, str]]] = {
    "buy": ("buy", "v1", ("base_amount_out", "max_quote_amount_in")),
    "buy_v2": ("buy", "v2", ("base_amount_out", "max_quote_amount_in")),
    "buy_exact_quote_in": (
        "buy_exact_quote_in",
        "v1",
        ("spendable_quote_in", "min_base_amount_out"),
    ),
    "buy_exact_quote_in_v2": (
        "buy_exact_quote_in",
        "v2",
        ("spendable_quote_in", "min_base_amount_out"),
    ),
    "sell": ("sell", "v1", ("base_amount_in", "min_quote_amount_out")),
    "sell_v2": ("sell", "v2", ("base_amount_in", "min_quote_amount_out")),
}
# Instructions represented by the Buy/Sell events they emit, not as separate actions.
EVENT_CONTEXTS = frozenset({"multi_hop_swap", "boost_buy_and_burn"})

# create_pool accounts in IDL order (idl/pump_amm.json).
CREATE_POOL_ACCOUNTS = (
    "pool",
    "global_config",
    "creator",
    "base_mint",
    "quote_mint",
    "lp_mint",
    "user_base_token_account",
    "user_quote_token_account",
    "user_pool_token_account",
    "pool_base_token_account",
    "pool_quote_token_account",
    "system_program",
    "token_2022_program",
    "base_token_program",
    "quote_token_program",
    "associated_token_program",
    "event_authority",
    "program",
)

# Field order and types from idl/pump_amm.json.
BUY_EVENT = (
    ("timestamp", "i64"),
    ("base_amount_out", "u64"),
    ("max_quote_amount_in", "u64"),
    ("user_base_token_reserves", "u64"),
    ("user_quote_token_reserves", "u64"),
    ("pool_base_token_reserves", "u64"),
    ("pool_quote_token_reserves", "u64"),
    ("quote_amount_in", "u64"),
    ("lp_fee_basis_points", "u64"),
    ("lp_fee", "u64"),
    ("protocol_fee_basis_points", "u64"),
    ("protocol_fee", "u64"),
    ("quote_amount_in_with_lp_fee", "u64"),
    ("user_quote_amount_in", "u64"),
    ("pool", "key"),
    ("user", "key"),
    ("user_base_token_account", "key"),
    ("user_quote_token_account", "key"),
    ("protocol_fee_recipient", "key"),
    ("protocol_fee_recipient_token_account", "key"),
    ("coin_creator", "key"),
    ("coin_creator_fee_basis_points", "u64"),
    ("coin_creator_fee", "u64"),
    ("track_volume", "bool"),
    ("total_unclaimed_tokens", "u64"),
    ("total_claimed_tokens", "u64"),
    ("current_sol_volume", "u64"),
    ("last_update_timestamp", "i64"),
    ("min_base_amount_out", "u64"),
    ("ix_name", "string"),
    ("cashback_fee_basis_points", "u64"),
    ("cashback", "u64"),
    ("buyback_fee_basis_points", "u64"),
    ("buyback_fee", "u64"),
    ("virtual_quote_reserves", "i128"),
    ("can_boost", "bool"),
    ("base_supply", "u64"),
    ("holder_rewards_bps", "u64"),
    ("holder_rewards", "u64"),
    ("creator_fee_unclaimed", "u64"),
)
SELL_EVENT = (
    ("timestamp", "i64"),
    ("base_amount_in", "u64"),
    ("min_quote_amount_out", "u64"),
    ("user_base_token_reserves", "u64"),
    ("user_quote_token_reserves", "u64"),
    ("pool_base_token_reserves", "u64"),
    ("pool_quote_token_reserves", "u64"),
    ("quote_amount_out", "u64"),
    ("lp_fee_basis_points", "u64"),
    ("lp_fee", "u64"),
    ("protocol_fee_basis_points", "u64"),
    ("protocol_fee", "u64"),
    ("quote_amount_out_without_lp_fee", "u64"),
    ("user_quote_amount_out", "u64"),
    ("pool", "key"),
    ("user", "key"),
    ("user_base_token_account", "key"),
    ("user_quote_token_account", "key"),
    ("protocol_fee_recipient", "key"),
    ("protocol_fee_recipient_token_account", "key"),
    ("coin_creator", "key"),
    ("coin_creator_fee_basis_points", "u64"),
    ("coin_creator_fee", "u64"),
    ("cashback_fee_basis_points", "u64"),
    ("cashback", "u64"),
    ("buyback_fee_basis_points", "u64"),
    ("buyback_fee", "u64"),
    ("virtual_quote_reserves", "i128"),
    ("can_boost", "bool"),
    ("base_supply", "u64"),
    ("holder_rewards_bps", "u64"),
    ("holder_rewards", "u64"),
    ("creator_fee_unclaimed", "u64"),
)
EVENTS = {
    bytes.fromhex("67f4521f2cf57777"): ("buy", BUY_EVENT),
    bytes.fromhex("3e2f370aa503dc2a"): ("sell", SELL_EVENT),
}


def _read_fields(
    reader: Reader, spec: tuple[tuple[str, str], ...]
) -> tuple[dict[str, Any], list[str]]:
    fields: dict[str, Any] = {}
    missing: list[str] = []
    for name, kind in spec:
        if kind == "key":
            fields[name] = reader.key()
        elif kind == "string":
            try:
                fields[name] = reader.string()
            except UnicodeDecodeError:
                fields[name] = ""
        elif kind == "bool":
            fields[name] = reader.bool()
        elif kind[0] == "i":
            fields[name] = reader.int(int(kind[1:]) // 8)
        else:
            fields[name] = reader.uint(int(kind[1:]) // 8)
        if reader.overrun:
            missing.append(name)
    return fields, missing


def decode_event(data: bytes) -> tuple[str, dict[str, Any]] | None:
    """Decode a ``BuyEvent``/``SellEvent`` (with or without the CPI tag).

    Returns ``(side, fields)``; ``fields["_missing"]`` lists the fields absent from older,
    shorter events (they read as zero).
    """
    if data[:8] == EVENT_IX_TAG:
        data = data[8:]
    spec = EVENTS.get(data[:8])
    if spec is None:
        return None
    fields, missing = _read_fields(Reader(data, 8), spec[1])
    fields["_missing"] = missing
    return spec[0], fields


INIT_BOOST_EVENT = bytes.fromhex("ae7c4af90451f611")


def decode_init_boost_event(data: bytes) -> dict[str, Any] | None:
    """Decode an ``InitBoostEvent`` (pool, mint and the initial ``virtual_quote_reserves``)."""
    if data[:8] == EVENT_IX_TAG:
        data = data[8:]
    if data[:8] != INIT_BOOST_EVENT:
        return None
    reader = Reader(data, 8)
    event = {
        "timestamp": reader.int(8),
        "mint": reader.key(),
        "bonding_curve": reader.key(),
        "pool": reader.key(),
        "virtual_quote_reserves": reader.int(16),
        "real_quote_reserves_after": reader.uint(8),
    }
    event["truncated"] = reader.overrun
    return event


def init_boost_events(tx: dict[str, Any]) -> list[dict[str, Any]]:
    """Every ``InitBoostEvent`` of a transaction, in execution order."""
    out = []
    for program, data, _ in ordered_instructions(tx):
        if program == PUMP_AMM_PROGRAM and data[:8] == EVENT_IX_TAG:
            event = decode_init_boost_event(data)
            if event is not None:
                out.append(event)
    return out


def decode_pool(data: bytes) -> dict[str, Any]:
    """Decode a PumpSwap ``Pool`` account (IDL layout; short accounts read as 0)."""
    reader = Reader(data, 8)
    pool: dict[str, Any] = {"pool_bump": reader.uint(1), "index": reader.uint(2)}
    for name in (
        "creator",
        "base_mint",
        "quote_mint",
        "lp_mint",
        "pool_base_token_account",
        "pool_quote_token_account",
    ):
        pool[name] = reader.key()
    pool["lp_supply"] = reader.uint(8)
    pool["coin_creator"] = reader.key()
    pool["is_mayhem_mode"] = reader.bool()
    pool["is_cashback_coin"] = reader.bool()
    pool["virtual_quote_reserves"] = reader.int(16)
    pool["creator_fee_bps"] = reader.uint(8)
    pool["can_edit_creator_fee"] = reader.bool()
    pool["is_holder_reward"] = reader.bool()
    pool["protocol_fees"] = reader.uint(8)
    pool["creator_fees"] = reader.uint(8)
    pool["bytes"] = len(data)
    pool["truncated"] = reader.overrun
    return pool


def decode_create_pool_args(data: bytes) -> dict[str, Any]:
    """Arguments of ``create_pool`` (``Option*`` types are one-field structs in the IDL)."""
    reader = Reader(data, 8)
    args: dict[str, Any] = {
        "index": reader.uint(2),
        "base_amount_in": reader.uint(8),
        "quote_amount_in": reader.uint(8),
        "coin_creator": reader.key(),
    }
    before = reader.offset
    args["is_mayhem_mode"] = reader.bool()
    args["has_is_mayhem_mode"] = len(data) > before
    args["is_cashback_coin"] = reader.bool()
    args["creator_fee_bps"] = reader.uint(8)
    args["can_edit_creator_fee"] = reader.bool()
    args["is_holder_reward"] = reader.bool()
    args["args_bytes"] = len(data) - 8
    return args


def account_keys(tx: dict[str, Any]) -> list[str]:
    """Static keys followed by the keys loaded from address lookup tables."""
    message = tx["transaction"]["message"]
    loaded = tx["meta"].get("loadedAddresses") or {}
    return (
        list(message["accountKeys"])
        + list(loaded.get("writable", []))
        + list(loaded.get("readonly", []))
    )


def ordered_instructions(tx: dict[str, Any]) -> list[tuple[str, bytes, list[str]]]:
    """Every instruction in execution order as (program, data, account keys)."""
    message = tx["transaction"]["message"]
    keys = account_keys(tx)
    inner = {
        group["index"]: group["instructions"] for group in tx["meta"].get("innerInstructions") or []
    }
    out = []
    for index, ix in enumerate(message["instructions"]):
        for item in [ix, *inner.get(index, [])]:
            out.append(
                (
                    keys[item["programIdIndex"]],
                    b58decode(item["data"]),
                    [keys[a] for a in item["accounts"]],
                )
            )
    return out


def log_instruction_names(tx: dict[str, Any]) -> list[str]:
    """Names from ``Program log: Instruction: X`` lines, in order."""
    names = []
    for line in tx["meta"].get("logMessages") or []:
        if line.startswith("Program log: Instruction: "):
            names.append(line[len("Program log: Instruction: ") :].strip())
    return names


_PHASE_2A_ACTIONS = frozenset(
    {
        "sweep_protocol_fee",
        "sweep_creator_fee",
        "deposit",
        "withdraw",
        "create_pool",
        "extend_account",
    }
)


def extract(tx: dict[str, Any]) -> list[dict[str, Any]]:
    """Every PumpSwap action in a transaction, in execution order (Phase 2a format).

    A direct swap instruction is paired with the event it emits. Events emitted inside
    another instruction (``multi_hop_swap``, ``boost_buy_and_burn``) become actions of that
    kind for the event's pool: they change the pool state but are not modelled.
    """
    actions: list[dict[str, Any]] = []
    for action in amm_actions(tx):
        if action["type"] == "swap" and action["context"] is None:
            event = {k: v for k, v in action["event"].items() if k != "_missing"}
            actions.append(
                {
                    "kind": "swap",
                    "instruction": action["instruction"],
                    "variant": action["variant"],
                    "side": action["side"],
                    "pool": action["pool"],
                    "args": action["args"],
                    "event": event,
                }
            )
        elif action["type"] == "swap":
            actions.append({"kind": action["context"], "pool": action["pool"]})
        elif action["name"] in _PHASE_2A_ACTIONS:
            name = action["name"]
            pool_index = 2 if name.startswith("sweep") else 0
            accounts = action["accounts"]
            actions.append(
                {"kind": name, "pool": accounts[pool_index] if len(accounts) > pool_index else None}
            )
    return actions


def amm_actions(tx: dict[str, Any]) -> list[dict[str, Any]]:
    """Every pump_amm action of a transaction, in execution order.

    * ``{"type": "swap", ...}``: one per ``BuyEvent``/``SellEvent``, with ``pool`` from
      the event, ``side``, the decoded ``event``, ``context`` (``None`` for a direct swap
      instruction, else the instruction that emitted it or ``"unknown"``), and for direct
      swaps ``instruction``, ``variant`` and ``args``.
    * ``{"type": "action", "name": ..., "accounts": [...]}``: any other pump_amm
      instruction, with its account keys (for the pool test use ``pool in accounts``).
    """
    actions: list[dict[str, Any]] = []
    pending: dict[str, Any] | None = None
    context = "unknown"
    for program, data, accounts in ordered_instructions(tx):
        if program != PUMP_AMM_PROGRAM:
            continue
        head = data[:8]
        if head == EVENT_IX_TAG:
            decoded = decode_event(data)
            if decoded is None:
                continue
            side, event = decoded
            if pending is not None and side == pending["side"] and event["pool"] == pending["pool"]:
                pending["event"] = event
                actions.append(pending)
                pending = None
            else:
                actions.append(
                    {
                        "type": "swap",
                        "side": side,
                        "pool": event["pool"],
                        "event": event,
                        "context": context,
                        "instruction": context,
                        "variant": None,
                        "args": None,
                    }
                )
            continue
        name = AMM_INSTRUCTIONS.get(head, "unknown_" + head.hex())
        if name in SWAP_INSTRUCTIONS:
            instruction, variant, arg_names = SWAP_INSTRUCTIONS[name]
            reader = Reader(data, 8)
            context = name
            pending = {
                "type": "swap",
                "side": "sell" if instruction == "sell" else "buy",
                "pool": accounts[0] if accounts else None,
                "context": None,
                "instruction": instruction,
                "variant": variant,
                "args": {arg: reader.uint(8) for arg in arg_names},
            }
            continue
        context = name
        if name in EVENT_CONTEXTS:
            continue  # recorded through the events it emits
        actions.append({"type": "action", "name": name, "accounts": accounts, "data": data})
    return actions


def pool_actions(tx: dict[str, Any], pool: str) -> list[dict[str, Any]]:
    """The actions of :func:`amm_actions` that concern ``pool``, in execution order."""
    return [
        action
        for action in amm_actions(tx)
        if (action["type"] == "swap" and action["pool"] == pool)
        or (action["type"] == "action" and pool in action["accounts"])
    ]


def token_balances(tx: dict[str, Any], side: str) -> dict[str, dict[str, Any]]:
    """Token balances (``pre``/``post``) keyed by token account address."""
    keys = account_keys(tx)
    out = {}
    for balance in tx["meta"].get(f"{side}TokenBalances") or []:
        out[keys[balance["accountIndex"]]] = {
            "mint": balance["mint"],
            "owner": balance.get("owner"),
            "amount": int(balance["uiTokenAmount"]["amount"]),
        }
    return out
