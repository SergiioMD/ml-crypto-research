"""Causal observed-pool features with censored forward marks, never trade PnL."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = [
    "age_hours",
    "liquidity_usd",
    "fdv_usd",
    "volume_5m_usd",
    "volume_1h_usd",
    "buy_transaction_fraction",
    "liquidity_fdv",
    "volume_liquidity_1h",
    "active_boosts",
]


def build(observations, horizon_ms=3600000, tolerance_ms=120000):
    if horizon_ms <= 0 or tolerance_ms < 0:
        raise ValueError("Invalid outcome horizon")
    source = observations.sort_values(["token_address", "observed_ms"]).copy()
    for column in FEATURES + ["price_usd"]:
        source[column] = (
            pd.to_numeric(source[column], errors="coerce") if column in source else np.nan
        )
    if source.duplicated(["token_address", "observed_ms"]).any():
        raise ValueError("Duplicate observation keys")
    rows = []
    for address, group in source.groupby("token_address", sort=True):
        records = group.to_dict("records")
        times = group.observed_ms.to_numpy(dtype=np.int64)
        for i, row in enumerate(records):
            if (
                row["status"] != "observed"
                or not np.isfinite(row.get("price_usd", np.nan))
                or row["price_usd"] <= 0
            ):
                continue
            out = dict(
                token_address=address,
                pair_address=row["pair_address"],
                observed_ms=int(times[i]),
                **{name: row.get(name, np.nan) for name in FEATURES},
            )
            # The prior observation is chosen by clock, not by finding a successful quote.
            before = int(np.searchsorted(times, times[i] - 300000, side="right")) - 1
            out["liquidity_change_5m"] = np.nan
            if before >= 0 and times[before] >= times[i] - 300000 - tolerance_ms:
                old = records[before]
                liq = old.get("liquidity_usd")
                now = row.get("liquidity_usd")
                if (
                    old["status"] == "observed"
                    and old["pair_address"] == row["pair_address"]
                    and np.isfinite(liq)
                    and liq > 0
                    and np.isfinite(now)
                ):
                    out["liquidity_change_5m"] = now / liq - 1
            target = times[i] + horizon_ms
            after = int(np.searchsorted(times, target))
            out.update(
                label_status="pending_or_unobserved",
                label_available_ms=None,
                gross_mark_return=np.nan,
                future_liquidity_usd=np.nan,
                executable_return=False,
            )
            if after < len(times) and times[after] <= target + tolerance_ms:
                future = records[after]
                out["label_available_ms"] = int(times[after])
                if future["status"] != "observed":
                    out["label_status"] = "future_" + future["status"]
                elif future["pair_address"] != row["pair_address"]:
                    out["label_status"] = "pool_changed"
                elif not np.isfinite(future.get("price_usd", np.nan)) or future["price_usd"] <= 0:
                    out["label_status"] = "invalid_future_price"
                else:
                    out["label_status"] = "observed_mark_not_executable"
                    out["gross_mark_return"] = future["price_usd"] / row["price_usd"] - 1
                    out["future_liquidity_usd"] = future.get("liquidity_usd", np.nan)
            rows.append(out)
    return pd.DataFrame(rows)


def run(source_dir, output_dir):
    source = Path(source_dir)
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a fresh dataset directory")
    output.mkdir(parents=True, exist_ok=True)
    observations = pd.read_json(source / "observations.jsonl", lines=True)
    dataset = build(observations)
    dataset.to_parquet(output / "observations_with_forward_marks.parquet", index=False)
    counts = dataset.label_status.value_counts().to_dict() if len(dataset) else {}
    summary = dict(
        source_rows=len(observations),
        source_tokens=int(observations.token_address.nunique()),
        excluded_entry_observations_without_valid_price=len(observations) - len(dataset),
        rows=len(dataset),
        tokens=int(dataset.token_address.nunique()) if len(dataset) else 0,
        horizon_minutes=60,
        label_status=counts,
        ready_for_profitability_claim=False,
        note="Forward price marks exclude fees, price impact, MEV and exitability. Missing quotes are censored, not dropped as losses or replaced by later surviving quotes.",
        source_contract=json.loads((source / "collection_contract.json").read_text()),
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="data/dex_observations/solana_profiles_v1")
    parser.add_argument("--output", default="reports/02_afml_events/dex_dataset_new")
    args = parser.parse_args()
    run(args.source, args.output)
