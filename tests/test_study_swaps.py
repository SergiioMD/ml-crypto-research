"""Exact swap download: decoding, quality control, budgets and resumption (no network)."""

from __future__ import annotations

import copy
import gzip
import hashlib
import io
import json
import logging
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pyarrow.parquet as pq

from cryptolab.logging_setup import configure_logging
from cryptolab.solana.chain.codec import b58decode, b58encode
from cryptolab.solana.chain.pumpswap import pool_actions
from cryptolab.solana.chain.rpc import CREDITS
from cryptolab.solana.study import swaps
from cryptolab.solana.study.classify import classify_transaction, complete_with_account
from cryptolab.solana.study.paths import build_state_path, slot_time_ms

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "puerta_a"
POOL = "7CTjY1EK7r4RbcuMW6RGbeXomVUrEyeCvRje5Mz7xiGo"


def load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def fake_key(seed: str) -> str:
    return b58encode(hashlib.sha256(seed.encode()).digest())


def entry_for(pool: str = POOL, rank: int = 1) -> dict:
    """Cohort entry of the recorded standard migration, moved to ``pool``."""
    fixture = load("migration_standard.json")
    record = complete_with_account(
        classify_transaction(fixture["transaction"]), fixture["pool_account"]
    )
    record["signature"] = fixture["transaction"]["transaction"]["signatures"][0]
    text = json.dumps(record).replace(POOL, pool)
    entry = json.loads(text)
    entry.update(
        {"rank": rank, "part_a": True, "window_end_slot_lower_bound": entry["slot"] + 19_000}
    )
    return entry


def window_txs(pool: str = POOL) -> list[dict]:
    """The recorded window moved to ``pool`` (account keys and event bytes)."""
    txs = json.loads(json.dumps(load("pool_window_pages.json")["transactions"]).replace(POOL, pool))
    if pool == POOL:
        return txs
    old, new = b58decode(POOL), b58decode(pool)
    for tx in txs:
        groups = [tx["transaction"]["message"]["instructions"]] + [
            group["instructions"] for group in tx["meta"].get("innerInstructions") or []
        ]
        for group in groups:
            for ix in group:
                ix["data"] = b58encode(b58decode(ix["data"]).replace(old, new))
    return txs


class DecodeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.entry = entry_for()
        self.window = swaps.decode_window(window_txs(), self.entry, complete=True)

    def test_one_row_per_swap_event_in_execution_order(self) -> None:
        rows = self.window["rows"]
        self.assertEqual(len(rows), 9)
        self.assertEqual([r["seq"] for r in rows], list(range(9)))
        keys = [(r["slot"], r["tx_index"], r["position_in_tx"]) for r in rows]
        self.assertEqual(keys, sorted(keys))
        self.assertTrue(all(r["kind"] == "buy" for r in rows))
        self.assertEqual(self.window["counts"]["transactions_failed"], 5)

    def test_migration_transaction_is_a_non_swap_transaction_of_the_creation(self) -> None:
        (first,) = [t for t in self.window["non_swap_txs"]]
        self.assertEqual(first["signature"], self.entry["signature"])
        self.assertEqual(first["pool_actions"], ["create_pool", "init_boost"])
        self.assertTrue(all(a["part_of_creation"] for a in self.window["actions"]))

    def test_quality_control_on_real_swaps(self) -> None:
        qa = self.window["qa"]
        self.assertEqual(qa["pairs"], 8)
        self.assertEqual(qa["pairs_matched"], 8)
        self.assertEqual(qa["pairs_mismatch_unexplained"], 0)
        self.assertEqual(qa["amount_mismatches"], 0)
        self.assertEqual(qa["creation_mismatch"], 0)
        self.assertTrue(self.window["qa_ok"])

    def test_tampered_state_is_an_unexplained_pair(self) -> None:
        rows = copy.deepcopy(self.window["rows"])
        rows[4]["quote_vault"] += 1
        qa = swaps.quality_control(rows, [], self.entry)
        self.assertEqual(qa["pairs_mismatch_unexplained"], 2)  # (3,4) and (4,5)
        self.assertFalse(swaps.qa_passes(qa))
        action = {
            "slot": rows[4]["slot"],
            "after_seq": 3,
            "name": "sweep_creator_fee",
            "part_of_creation": False,
        }
        qa = swaps.quality_control(rows, [action], self.entry)
        self.assertEqual(qa["pairs_mismatch_with_unmodelled_action"], 1)
        self.assertEqual(qa["pairs_mismatch_unexplained"], 1)

    def test_events_of_the_older_layout_get_explicit_defaults(self) -> None:
        fixture = load("same_pool_two_swaps.json")
        action = [
            a for a in pool_actions(fixture["transaction"], fixture["pool"]) if a["type"] == "swap"
        ][0]
        event = dict(
            action["event"],
            base_supply=0,
            virtual_quote_reserves=0,
            creator_fee_unclaimed=0,
            _missing=[
                "virtual_quote_reserves",
                "can_boost",
                "base_supply",
                "holder_rewards_bps",
                "holder_rewards",
                "creator_fee_unclaimed",
            ],
        )
        row = swaps._row(
            dict(action, event=event),
            fixture["transaction"],
            seq=0,
            position=0,
            protocol_fees=0,
            creator_fees=123,
        )
        self.assertEqual(row["base_supply"], 1_000_000_000_000_000)
        self.assertFalse(row["base_supply_from_event"])
        self.assertEqual(row["creator_fees"], 123)  # running sum of kept creator fees
        self.assertFalse(row["creator_fees_from_event"])
        self.assertEqual(row["virtual_quote"], 0)
        self.assertIn("base_supply", row["event_missing"])
        self.assertTrue(self.window["rows"][0]["base_supply_from_event"])

    def test_coverage_end_slot(self) -> None:
        last_slot = max(tx["slot"] for tx in window_txs())
        self.assertEqual(
            self.window["coverage_end_slot"], self.entry["window_end_slot_lower_bound"]
        )
        partial = swaps.decode_window(window_txs(), self.entry, complete=False)
        self.assertEqual(partial["coverage_end_slot"], last_slot)

    def test_rows_outside_the_window_are_dropped(self) -> None:
        entry = dict(self.entry, block_time=self.entry["block_time"] - 7_801)
        window = swaps.decode_window(window_txs(), entry, complete=True)
        self.assertEqual(window["rows"], [])
        self.assertEqual(window["counts"]["transactions_outside_window"], 14)


class Interrupted(Exception):
    pass


class FakePagesRpc:
    """Serves the recorded window of any pool in pages of five transactions."""

    page_size = 5

    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None]] = []
        self.credits = 0

    def call(self, method: str, params: list) -> dict:
        assert method == "getTransactionsForAddress"
        pool, options = params
        self.calls.append((pool, options.get("paginationToken")))
        self.credits += CREDITS[method]
        txs = window_txs(pool)
        offset = int(options.get("paginationToken") or 0)
        data = txs[offset : offset + self.page_size]
        more = offset + self.page_size < len(txs)
        return {"data": data, "paginationToken": str(offset + self.page_size) if more else None}


def write_cohort(path: Path, weeks: dict[str, int]) -> dict[str, list[str]]:
    document: dict = {"weeks": {}}
    pools: dict[str, list[str]] = {}
    for week, count in weeks.items():
        entries = [entry_for(fake_key(f"{week}:{n}"), rank=n + 1) for n in range(count)]
        entries.append(dict(entry_for(fake_key(f"{week}:b"), rank=count + 1), part_a=False))
        document["weeks"][week] = {"status": "complete", "pools": entries}
        pools[week] = [e["pool"] for e in entries if e["part_a"]]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document), encoding="utf-8")
    return pools


class RunTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cohort = self.root / "cohort" / "cohort.json"
        self.pools = write_cohort(self.cohort, {"2026-W22": 3, "2026-W23": 2})
        self.out = self.root / "swaps"

    def tearDown(self) -> None:
        self.tmp.cleanup()
        logger = logging.getLogger("cryptolab")
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)

    def run_swaps(self, rpc, **options) -> dict:
        options.setdefault("raw_dir", self.root / "raw")
        return swaps.run_swaps(rpc, cohort_path=self.cohort, out_dir=self.out, **options)

    def test_downloads_part_a_pools_with_parquet_and_meta(self) -> None:
        rpc = FakePagesRpc()
        summary = self.run_swaps(rpc)
        self.assertEqual(summary["status"]["done"], 5)
        self.assertEqual(rpc.credits, 5 * 3 * 10)
        pool = self.pools["2026-W22"][0]
        meta = json.loads((self.out / f"{pool}.meta.json").read_text(encoding="utf-8"))
        table = pq.read_table(self.out / f"{pool}.parquet")
        self.assertEqual(table.num_rows, 9)
        self.assertTrue(meta["window_complete"])
        self.assertTrue(meta["qa_ok"])
        self.assertEqual(meta["credits"], 30)
        self.assertEqual(meta["pages"], 3)
        path = build_state_path(meta, table)
        first = slot_time_ms(meta["migration"]["slot"], meta["migration"]["slot"], 19_000)
        self.assertIsNone(path.state_at(first - 1))
        self.assertIsNotNone(path.state_at(first))
        # Part B pools are not downloaded.
        self.assertFalse(any(p.name.startswith(fake_key("2026-W22:b")) for p in self.out.iterdir()))
        # A second run downloads nothing.
        again = FakePagesRpc()
        self.run_swaps(again)
        self.assertEqual(again.calls, [])

    def test_a_week_out_of_budget_starts_no_new_pool(self) -> None:
        rpc = FakePagesRpc()
        summary = self.run_swaps(rpc, week_budget=30)
        index = json.loads((self.out / "index.json").read_text(encoding="utf-8"))
        w22 = [index["pools"][p]["status"] for p in self.pools["2026-W22"]]
        w23 = [index["pools"][p]["status"] for p in self.pools["2026-W23"]]
        self.assertEqual(w22, ["done", "skipped_budget", "skipped_budget"])
        self.assertEqual(w23, ["done", "skipped_budget"])
        self.assertEqual(summary["credits_by_week"], {"2026-W22": 30, "2026-W23": 30})

    def test_total_budget_is_a_hard_stop_and_the_pool_resumes_later(self) -> None:
        rpc = FakePagesRpc()
        summary = self.run_swaps(rpc, total_budget=45)
        self.assertTrue(summary["stopped_total_budget"])
        self.assertLessEqual(rpc.credits, 45)
        index = json.loads((self.out / "index.json").read_text(encoding="utf-8"))
        second = self.pools["2026-W22"][1]
        self.assertEqual(index["pools"][second]["status"], "incomplete")
        meta = json.loads((self.out / f"{second}.meta.json").read_text(encoding="utf-8"))
        self.assertFalse(meta["window_complete"])
        # The budget counts what earlier runs spent: nothing more is requested.
        idle = FakePagesRpc()
        self.run_swaps(idle, total_budget=45)
        self.assertEqual(idle.calls, [])
        # With room, the interrupted pool continues from its cached page.
        more = FakePagesRpc()
        self.run_swaps(more, total_budget=10_000)
        self.assertEqual([c for c in more.calls if c[0] == second], [(second, "5"), (second, "10")])
        meta = json.loads((self.out / f"{second}.meta.json").read_text(encoding="utf-8"))
        self.assertTrue(meta["window_complete"])
        self.assertEqual(meta["credits"], 30)

    def test_max_pools_weeks_and_dry_run(self) -> None:
        rpc = FakePagesRpc()
        plan = self.run_swaps(rpc, dry_run=True)
        self.assertEqual(rpc.calls, [])
        self.assertEqual(plan["status"]["would_download"], 5)
        self.run_swaps(rpc, weeks=["2026-W23"], max_pools=1)
        self.assertEqual({c[0] for c in rpc.calls}, {self.pools["2026-W23"][0]})

    def test_redecode_rebuilds_from_the_raw_cache_without_requests(self) -> None:
        self.run_swaps(FakePagesRpc())
        pool = self.pools["2026-W22"][0]
        meta_path = self.out / f"{pool}.meta.json"
        meta_path.unlink()
        idle = FakePagesRpc()
        summary = self.run_swaps(idle, redecode=True)
        self.assertEqual(idle.calls, [])
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.assertTrue(meta["window_complete"])
        self.assertEqual(meta["credits"], 30)
        self.assertEqual(summary["status"]["done"], 5)

    def meta_of(self, pool: str) -> dict:
        return json.loads((self.out / f"{pool}.meta.json").read_text(encoding="utf-8"))

    def digest(self, pool: str) -> tuple[str, str]:
        return tuple(
            hashlib.sha256((self.out / f"{pool}{suffix}").read_bytes()).hexdigest()
            for suffix in (".parquet", ".meta.json")
        )

    def test_a_pool_stops_exactly_at_its_credit_cap(self) -> None:
        rpc = FakePagesRpc()
        pool = self.pools["2026-W22"][0]
        summary = self.run_swaps(rpc, pool_budget=20, max_pools=1)
        self.assertEqual(len(rpc.calls), 2)  # a third page (30 credits) is never requested
        self.assertEqual(rpc.credits, 20)
        meta = self.meta_of(pool)
        self.assertFalse(meta["window_complete"])
        self.assertTrue(meta["capped_pool_budget"])
        self.assertEqual(meta["credits"], 20)
        self.assertEqual(meta["pages"], 2)
        downloaded = window_txs(pool)[: 2 * FakePagesRpc.page_size]
        self.assertEqual(meta["coverage_end_slot"], max(tx["slot"] for tx in downloaded))
        self.assertLess(meta["coverage_end_slot"], self.entry_end(pool))
        table = pq.read_table(self.out / f"{pool}.parquet")
        self.assertEqual(table.num_rows, meta["counts"]["swap_rows"])
        index = json.loads((self.out / "index.json").read_text(encoding="utf-8"))
        self.assertEqual(index["pools"][pool]["status"], "capped_pool_budget")
        self.assertEqual(summary["status"]["capped_pool_budget"], 1)
        self.assertEqual(summary["pools_capped"], 1)
        self.assertEqual(summary["pool_budget"], 20)

    def entry_end(self, pool: str) -> int:
        cohort = json.loads(self.cohort.read_text(encoding="utf-8"))
        (entry,) = [e for w in cohort["weeks"].values() for e in w["pools"] if e["pool"] == pool]
        return int(entry["window_end_slot_lower_bound"])

    def test_a_capped_pool_is_final_and_later_runs_leave_it_alone(self) -> None:
        pool = self.pools["2026-W22"][0]
        self.run_swaps(FakePagesRpc(), pool_budget=20, max_pools=1)
        before = self.digest(pool)
        again = FakePagesRpc()
        summary = self.run_swaps(again, pool_budget=20, max_pools=1)
        self.assertEqual([c for c in again.calls if c[0] == pool], [])
        self.assertEqual(self.digest(pool), before)
        self.assertEqual(self.meta_of(pool)["credits"], 20)
        # Even with a larger cap the capped pool is not reopened.
        later = FakePagesRpc()
        self.run_swaps(later, pool_budget=10_000)
        self.assertEqual([c for c in later.calls if c[0] == pool], [])
        self.assertEqual(self.digest(pool), before)
        self.assertGreaterEqual(summary["pools_capped"], 1)

    def cache_pages(self, pool: str, pages: int, size: int = FakePagesRpc.page_size) -> None:
        """Raw pages as an earlier run left them (no parquet, no meta)."""
        txs = window_txs(pool)
        raw = self.root / "raw" / pool
        raw.mkdir(parents=True)
        for number in range(pages):
            offset = number * size
            result = {"data": txs[offset : offset + size], "paginationToken": str(offset + size)}
            with gzip.open(raw / f"page_{number:04d}.json.gz", "wt", encoding="utf-8") as h:
                json.dump({"token_in": str(offset) if number else None, "result": result}, h)

    def test_a_pool_already_over_its_cap_is_finalised_from_the_cache(self) -> None:
        pool = self.pools["2026-W22"][0]
        self.cache_pages(pool, 2)
        self.out.mkdir(parents=True)
        (self.out / "credits.jsonl").write_text(
            "".join(
                json.dumps(
                    {
                        "week": "2026-W22",
                        "pool": pool,
                        "method": "getTransactionsForAddress",
                        "credits": 10,
                        "utc": "2026-06-01T00:00:00+00:00",
                    }
                )
                + "\n"
                for _ in range(4139)
            ),
            encoding="utf-8",
        )  # 41,390 credits
        rpc = FakePagesRpc()
        summary = self.run_swaps(rpc, weeks=["2026-W22"], max_pools=1)
        self.assertEqual(rpc.calls, [])  # the week is also over its budget: nothing starts
        meta = self.meta_of(pool)
        self.assertFalse(meta["window_complete"])
        self.assertTrue(meta["capped_pool_budget"])
        self.assertEqual(meta["credits"], 41_390)
        self.assertEqual(meta["pages"], 2)
        self.assertEqual(
            pq.read_table(self.out / f"{pool}.parquet").num_rows, meta["counts"]["swap_rows"]
        )
        self.assertEqual(summary["status"]["capped_pool_budget"], 1)
        self.assertEqual(summary["pools_capped"], 1)

    def test_capping_from_the_cache_does_not_use_up_max_pools(self) -> None:
        pool = self.pools["2026-W23"][0]
        self.cache_pages(pool, 2)
        self.out.mkdir(parents=True)
        (self.out / "credits.jsonl").write_text(
            json.dumps(
                {
                    "week": "2026-W23",
                    "pool": pool,
                    "method": "getTransactionsForAddress",
                    "credits": 7_000,
                    "utc": "2026-06-01T00:00:00+00:00",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        rpc = FakePagesRpc()
        self.run_swaps(rpc, weeks=["2026-W23"], max_pools=1)
        self.assertEqual({c[0] for c in rpc.calls}, {self.pools["2026-W23"][1]})
        self.assertTrue(self.meta_of(pool)["capped_pool_budget"])

    def test_a_capped_pool_uses_only_the_pages_its_cap_pays_for(self) -> None:
        pool = self.pools["2026-W22"][0]
        self.cache_pages(pool, 12, size=1)
        raw = self.root / "raw" / pool
        files = {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in raw.glob("page_*.json.gz")
        }
        self.assertEqual(len(files), 12)
        opened: list[str] = []
        real_open = gzip.open

        def spy(path, *args, **kwargs):
            opened.append(Path(path).name)
            return real_open(path, *args, **kwargs)

        rpc = FakePagesRpc()
        with mock.patch.object(swaps.gzip, "open", spy):
            summary = self.run_swaps(rpc, weeks=["2026-W22"], pool_budget=50, max_pools=0)
        self.assertEqual(rpc.calls, [])
        self.assertEqual(sorted(opened), [f"page_{n:04d}.json.gz" for n in range(5)])
        meta = self.meta_of(pool)
        self.assertEqual((meta["pages_used"], meta["pages_cached"], meta["pages"]), (5, 12, 5))
        self.assertTrue(meta["capped_pool_budget"])
        self.assertFalse(meta["window_complete"])
        self.assertEqual(meta["coverage_end_slot"], max(tx["slot"] for tx in window_txs(pool)[:5]))
        self.assertEqual(summary["pools_capped"], 1)
        # The cached files beyond the cap are neither deleted nor modified.
        self.assertEqual(
            {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in raw.glob("page_*.json.gz")
            },
            files,
        )
        # A later run leaves the pool untouched and requests nothing.
        before = self.digest(pool)
        again = FakePagesRpc()
        self.run_swaps(again, weeks=["2026-W22"], pool_budget=50, max_pools=0)
        self.assertEqual(again.calls, [])
        self.assertEqual(self.digest(pool), before)

    def test_a_pool_capped_mid_download_reports_its_pages(self) -> None:
        pool = self.pools["2026-W22"][0]
        self.run_swaps(FakePagesRpc(), pool_budget=20, max_pools=1)
        meta = self.meta_of(pool)
        self.assertEqual((meta["pages_used"], meta["pages_cached"]), (2, 2))

    def test_redecode_keeps_a_capped_pool_capped(self) -> None:
        pool = self.pools["2026-W22"][0]
        self.run_swaps(FakePagesRpc(), pool_budget=20, max_pools=1)
        self.run_swaps(FakePagesRpc(), pool_budget=20, redecode=True)
        meta = self.meta_of(pool)
        self.assertTrue(meta["capped_pool_budget"])
        self.assertFalse(meta["window_complete"])

    def test_complete_pools_are_not_flagged_as_capped(self) -> None:
        self.run_swaps(FakePagesRpc())
        for pool in self.pools["2026-W22"]:
            self.assertFalse(self.meta_of(pool)["capped_pool_budget"])

    def test_budget_defaults_and_week_budget_option(self) -> None:
        self.assertEqual(swaps.WEEK_BUDGET, 24_000)
        self.assertEqual(swaps.POOL_BUDGET, 6_000)
        self.assertEqual(swaps.TOTAL_BUDGET, 600_000)
        args = swaps.build_parser().parse_args([])
        self.assertEqual((args.week_budget, args.pool_budget), (24_000, 6_000))
        args = swaps.build_parser().parse_args(["--week-budget", "30000", "--pool-budget", "100"])
        self.assertEqual((args.week_budget, args.pool_budget), (30_000, 100))

    def spend(self, week: str, credits: int) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "credits.jsonl").write_text(
            json.dumps(
                {
                    "week": week,
                    "pool": "elsewhere",
                    "method": "getTransactionsForAddress",
                    "credits": credits,
                    "utc": "2026-06-01T00:00:00+00:00",
                }
            )
            + "\n",
            encoding="utf-8",
        )

    def test_a_week_over_the_default_budget_starts_no_new_pool(self) -> None:
        self.spend("2026-W22", 24_000)
        rpc = FakePagesRpc()
        self.run_swaps(rpc)
        index = json.loads((self.out / "index.json").read_text(encoding="utf-8"))
        self.assertEqual(
            [index["pools"][p]["status"] for p in self.pools["2026-W22"]], ["skipped_budget"] * 3
        )
        self.assertEqual(
            [index["pools"][p]["status"] for p in self.pools["2026-W23"]], ["done", "done"]
        )
        self.assertEqual({c[0] for c in rpc.calls}, set(self.pools["2026-W23"]))

    def test_week_budget_override_lets_the_week_continue(self) -> None:
        self.spend("2026-W22", 24_000)
        rpc = FakePagesRpc()
        self.run_swaps(rpc, week_budget=24_001, max_pools=1)
        self.assertEqual({c[0] for c in rpc.calls}, {self.pools["2026-W22"][0]})

    def test_total_budget_stops_before_the_pool_cap_does(self) -> None:
        rpc = FakePagesRpc()
        summary = self.run_swaps(rpc, total_budget=15, pool_budget=20)
        self.assertTrue(summary["stopped_total_budget"])
        self.assertLessEqual(rpc.credits, 15)
        first = self.pools["2026-W22"][0]
        self.assertFalse(self.meta_of(first)["capped_pool_budget"])
        self.assertNotIn("capped_pool_budget", summary["status"])
        self.assertEqual(summary["pools_capped"], 0)

    def test_logs_never_contain_the_key_or_url(self) -> None:
        stream = io.StringIO()
        configure_logging(stream=stream, secrets=["secret-key-123"])
        self.run_swaps(FakePagesRpc(), max_pools=1)
        text = stream.getvalue()
        self.assertTrue(text)
        self.assertNotIn("secret-key-123", text)
        self.assertNotIn("api-key", text)
        self.assertNotIn("helius-rpc.com", text)


if __name__ == "__main__":
    unittest.main()
