"""Cohort sampling and classification of migration signatures (no network)."""

from __future__ import annotations

import copy
import hashlib
import json
import random
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

from cryptolab.solana.chain.codec import b58encode
from cryptolab.solana.chain.rpc import CREDITS, RpcFailure
from cryptolab.solana.study import cohort
from cryptolab.solana.study.classify import classify_transaction, complete_with_account

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "puerta_a"
STANDARD_POOL = "7CTjY1EK7r4RbcuMW6RGbeXomVUrEyeCvRje5Mz7xiGo"


def load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def ts(text: str) -> int:
    return int(datetime.fromisoformat(text).replace(tzinfo=UTC).timestamp())


def fake_key(seed: str) -> str:
    return b58encode(hashlib.sha256(seed.encode()).digest())


# --------------------------------------------------------------------------- weeks / shuffle


class WeekTests(unittest.TestCase):
    def test_week_22_starts_on_25_may_and_week_44_ends_on_1_november(self) -> None:
        self.assertEqual(
            cohort.week_bounds("2026-W22"), (ts("2026-05-25T00:00:00"), ts("2026-05-31T23:59:59"))
        )
        self.assertEqual(cohort.week_bounds("2026-W44")[1], ts("2026-11-01T23:59:59"))
        self.assertEqual(cohort.WEEKS[0], "2026-W22")
        self.assertEqual(cohort.WEEKS[-1], "2026-W44")
        self.assertEqual(len(cohort.WEEKS), 23)

    def test_sunday_last_second_and_monday_midnight_fall_in_different_weeks(self) -> None:
        self.assertEqual(cohort.iso_week(ts("2026-05-31T23:59:59")), "2026-W22")
        self.assertEqual(cohort.iso_week(ts("2026-06-01T00:00:00")), "2026-W23")
        self.assertEqual(cohort.iso_week(ts("2026-05-25T00:00:00")), "2026-W22")
        self.assertEqual(cohort.iso_week(ts("2026-05-24T23:59:59")), "2026-W21")


class ShuffleTests(unittest.TestCase):
    signatures = [fake_key(str(n)) for n in range(500)]

    def test_deterministic_for_seed_and_week(self) -> None:
        a = cohort.shuffled(self.signatures, "2026-W22")
        b = cohort.shuffled(list(self.signatures), "2026-W22")
        self.assertEqual(a, b)
        self.assertEqual(sorted(a), sorted(self.signatures))
        expected = sorted(self.signatures)
        random.Random("20261111:2026-W22").shuffle(expected)
        self.assertEqual(a, expected)

    def test_independent_of_the_input_order(self) -> None:
        reordered = list(reversed(self.signatures))
        random.Random(5).shuffle(reordered)
        self.assertEqual(
            cohort.shuffled(reordered, "2026-W30"), cohort.shuffled(self.signatures, "2026-W30")
        )

    def test_independent_between_weeks(self) -> None:
        self.assertNotEqual(
            cohort.shuffled(self.signatures, "2026-W22"),
            cohort.shuffled(self.signatures, "2026-W23"),
        )
        # Adding signatures to another week does not change this week's order.
        self.assertEqual(
            cohort.shuffled(self.signatures[:100], "2026-W22"),
            cohort.shuffled(list(reversed(self.signatures[:100])), "2026-W22"),
        )


# --------------------------------------------------------------------------- classification


class ClassificationTests(unittest.TestCase):
    def classify(self, name: str) -> dict:
        fixture = load(name)
        record = classify_transaction(fixture["transaction"])
        if record["kind"] == "migration":
            record = complete_with_account(record, fixture["pool_account"])
        return record

    def test_standard_migration(self) -> None:
        record = self.classify("migration_standard.json")
        self.assertEqual(record["kind"], "migration")
        self.assertEqual(record["pool"], STANDARD_POOL)
        self.assertEqual(record["quote_mint"], "So11111111111111111111111111111111111111112")
        self.assertFalse(record["is_mayhem_mode"])
        self.assertTrue(record["account_consistent"])
        self.assertTrue(record["standard"])
        for field in (
            "base_mint",
            "coin_creator",
            "pool_base_token_account",
            "pool_quote_token_account",
            "slot",
            "block_time",
            "base_reserve_after_migration",
            "quote_reserve_after_migration",
            "virtual_quote_reserves",
            "virtual_quote_at_creation",
            "creator_fee_bps",
        ):
            self.assertIsNotNone(record[field], field)
        self.assertEqual(record["same_tx_swaps"], 0)
        self.assertIn("MigrateV2", record["instructions"])

    def test_already_migrated_call_is_a_noop(self) -> None:
        record = classify_transaction(load("noop_already_migrated.json")["transaction"])
        self.assertEqual(record["kind"], "noop")

    def test_mayhem_pool_is_not_standard(self) -> None:
        record = self.classify("migration_mayhem.json")
        self.assertEqual(record["kind"], "migration")
        self.assertTrue(record["is_mayhem_mode"])
        self.assertFalse(record["standard"])

    def test_other_quote_mints_are_not_standard(self) -> None:
        for name in ("migration_usdc.json", "migration_pumpquote.json"):
            record = self.classify(name)
            self.assertEqual(record["kind"], "migration", name)
            self.assertNotEqual(record["quote_mint"], "So11111111111111111111111111111111111111112")
            self.assertFalse(record["standard"], name)

    def test_unrelated_transaction_is_other_with_instruction_names(self) -> None:
        record = classify_transaction(load("same_pool_two_swaps.json")["transaction"])
        self.assertEqual(record["kind"], "other")
        self.assertTrue(record["instructions"])
        self.assertTrue(record["programs"])  # top-level programs, even if they log nothing

    def test_inconsistent_pool_account_is_not_standard(self) -> None:
        fixture = load("migration_standard.json")
        record = classify_transaction(fixture["transaction"])
        account = copy.deepcopy(fixture["pool_account"])
        account["value"]["owner"] = "11111111111111111111111111111111"
        done = complete_with_account(record, account)
        self.assertFalse(done["account_consistent"])
        self.assertFalse(done["standard"])

    def test_missing_pool_account_raises(self) -> None:
        record = classify_transaction(load("migration_standard.json")["transaction"])
        with self.assertRaises(LookupError):
            complete_with_account(record, {"context": {"slot": 1}, "value": None})


# --------------------------------------------------------------------------- selection


def rec(kind: str, pool: str | None = None, standard: bool = False) -> dict:
    return {"kind": kind, "pool": pool, "standard": standard}


class SelectionTests(unittest.TestCase):
    def test_stops_at_100_standard_pools_and_marks_the_first_60(self) -> None:
        order = [fake_key(f"s{n}") for n in range(400)]
        records = {}
        for n, sig in enumerate(order):
            records[sig] = rec("noop") if n % 3 == 0 else rec("migration", fake_key(f"p{n}"), True)
        week = cohort.select_week(order, records, excluded=set())
        self.assertEqual(week["status"], "complete")
        self.assertEqual(week["stop_reason"], "target")
        self.assertEqual(len(week["pools"]), 100)
        self.assertEqual([p["part_a"] for p in week["pools"]], [True] * 60 + [False] * 40)
        self.assertEqual([p["rank"] for p in week["pools"]], list(range(1, 101)))
        last = week["pools"][-1]["signature"]
        self.assertEqual(week["classified"], order.index(last) + 1)

    def test_stops_at_1000_classified_signatures(self) -> None:
        order = [fake_key(f"s{n}") for n in range(1500)]
        records = {sig: rec("noop") for sig in order}
        for n in (10, 500, 999, 1000):  # the 1001st signature is never reached
            records[order[n]] = rec("migration", fake_key(f"p{n}"), True)
        week = cohort.select_week(order, records, excluded=set())
        self.assertEqual(week["stop_reason"], "cap")
        self.assertEqual(week["classified"], 1000)
        self.assertEqual(
            [p["signature"] for p in week["pools"]], [order[10], order[500], order[999]]
        )

    def test_excluded_pools_and_non_standard_do_not_count(self) -> None:
        order = [fake_key(f"s{n}") for n in range(6)]
        excluded_pool = fake_key("excluded")
        records = {
            order[0]: rec("migration", excluded_pool, True),
            order[1]: rec("migration", fake_key("mayhem"), False),
            order[2]: rec("migration", fake_key("ok1"), True),
            order[3]: rec("other"),
            order[4]: rec("migration", fake_key("ok2"), True),
            order[5]: rec("migration", fake_key("ok3"), True),
        }
        week = cohort.select_week(order, records, excluded={excluded_pool}, target=2)
        self.assertEqual([p["pool"] for p in week["pools"]], [fake_key("ok1"), fake_key("ok2")])
        self.assertEqual(week["excluded_seen"], [excluded_pool])
        self.assertEqual(week["classified"], 5)

    def test_an_unresolved_signature_ends_the_final_prefix(self) -> None:
        order = [fake_key(f"s{n}") for n in range(5)]
        records = {
            order[0]: rec("migration", fake_key("a"), True),
            order[1]: {"kind": "error", "error": "x"},
            order[2]: rec("migration", fake_key("b"), True),
        }
        week = cohort.select_week(order, records, excluded=set())
        self.assertEqual(week["status"], "incomplete")
        self.assertEqual([p["pool"] for p in week["pools"]], [fake_key("a")])

    def test_population_exhausted(self) -> None:
        order = [fake_key("only")]
        week = cohort.select_week(order, {order[0]: rec("noop")}, excluded=set())
        self.assertEqual((week["status"], week["stop_reason"]), ("complete", "exhausted"))

    def test_the_brief_excluded_pools_are_known(self) -> None:
        excluded = cohort.excluded_pools()
        self.assertIn("9m5HMyN1SGR31ZhbrihBq2Bivv2iyrXJAPvsp57HE1PS", excluded)
        self.assertIn("AdtwHUWEzULuyJtwP9As4X6q2pxKXxLedEdRZ1nChwTp", excluded)
        self.assertIn(STANDARD_POOL, excluded)  # from tests/fixtures/pumpswap_swaps.json
        self.assertEqual(len(excluded), 11)


# --------------------------------------------------------------------------- full runs


class Interrupted(Exception):
    pass


class FakeRpc:
    """Serves recorded transactions; every migration gets its own pool address.

    ``kinds`` maps signature -> fixture kind; ``fail_once`` signatures raise RpcFailure the
    first time; after ``interrupt_after`` calls an exception simulates a crash.
    """

    def __init__(
        self,
        kinds: dict[str, str],
        *,
        fail_once: set[str] = frozenset(),
        interrupt_after: int | None = None,
    ) -> None:
        self.kinds, self.fail_once = kinds, set(fail_once)
        self.interrupt_after = interrupt_after
        self.calls: list[str] = []
        self.credits = 0
        self.standard = load("migration_standard.json")
        self.mayhem = load("migration_mayhem.json")
        self.noop = load("noop_already_migrated.json")

    def call(self, method: str, params: list) -> dict:
        if self.interrupt_after is not None and len(self.calls) >= self.interrupt_after:
            raise Interrupted()
        self.calls.append(method)
        self.credits += CREDITS[method]
        if method == "getTransaction":
            signature = params[0]
            if signature in self.fail_once:
                self.fail_once.discard(signature)
                raise RpcFailure("getTransaction: HTTP 500 after 5 attempts")
            kind = self.kinds[signature]
            if kind == "noop":
                return copy.deepcopy(self.noop["transaction"])
            source = self.standard if kind == "standard" else self.mayhem
            pool = classify_transaction(source["transaction"])["pool"]
            text = json.dumps(source["transaction"]).replace(pool, fake_key("pool" + signature))
            return json.loads(text)
        if method == "getAccountInfo":
            pool = params[0]
            source = self.standard
            for signature, k in self.kinds.items():
                if fake_key("pool" + signature) == pool:
                    source = self.mayhem if k == "mayhem" else self.standard
            return copy.deepcopy(source["pool_account"])
        raise AssertionError(method)


def write_signatures(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


class RunTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        start = ts("2026-05-25T00:00:00")
        rows, kinds = [], {}
        rng = random.Random(1)
        for n in range(240):
            sig = fake_key(f"sig{n}")
            week_offset = 0 if n < 160 else 7 * 86400
            rows.append(
                {
                    "s": sig,
                    "slot": 400_000_000 + n * 10,
                    "t": start + week_offset + n * 60,
                    "ok": n % 17 != 0,
                }
            )
            kinds[sig] = rng.choice(["standard", "standard", "noop", "mayhem"])
        rows.sort(key=lambda r: -r["t"])  # newest first, like the real file
        rows.append({"s": fake_key("old"), "slot": 1, "t": ts("2026-05-10T00:00:00"), "ok": True})
        self.signatures = self.root / "signatures.jsonl"
        write_signatures(self.signatures, rows)
        self.kinds = kinds

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def run_cohort(self, out: Path, rpc: FakeRpc, **options) -> dict:
        options.setdefault("weeks", ["2026-W22", "2026-W23"])
        options.setdefault("target", 20)
        options.setdefault("cap", 60)
        return cohort.run_cohort(
            rpc, signatures_path=self.signatures, out_dir=out, excluded=set(), **options
        )

    def test_resuming_after_interruptions_gives_the_same_cohort(self) -> None:
        straight = self.root / "straight"
        self.run_cohort(straight, FakeRpc(self.kinds))
        resumed = self.root / "resumed"
        fail_once = {sig for sig, kind in self.kinds.items() if kind == "standard"}
        for interrupt_after in (3, 10, 11):
            with self.assertRaises(Interrupted):
                self.run_cohort(
                    resumed, FakeRpc(self.kinds, fail_once=set(), interrupt_after=interrupt_after)
                )
        rpc = FakeRpc(self.kinds, fail_once=fail_once)
        first = self.run_cohort(resumed, rpc)
        self.assertGreater(first["errors_this_run"], 0)
        self.run_cohort(resumed, FakeRpc(self.kinds))  # retries the errors
        a = (straight / "cohort.json").read_bytes()
        b = (resumed / "cohort.json").read_bytes()
        self.assertEqual(a, b)
        weeks = json.loads(a)["weeks"]
        self.assertEqual(weeks["2026-W22"]["status"], "complete")
        self.assertTrue(weeks["2026-W22"]["pools"])
        # Re-running a finished cohort makes no calls.
        idle = FakeRpc(self.kinds)
        self.run_cohort(resumed, idle)
        self.assertEqual(idle.calls, [])

    def test_classified_rows_are_append_only_and_not_repeated(self) -> None:
        out = self.root / "out"
        self.run_cohort(out, FakeRpc(self.kinds), max_signatures=5)
        lines = (out / "classified.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 5)
        self.run_cohort(out, FakeRpc(self.kinds), max_signatures=5)
        again = (out / "classified.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(again[:5], lines)
        self.assertEqual(len(again), 10)
        self.assertEqual(len({json.loads(line)["signature"] for line in again}), 10)
        cohort_doc = json.loads((out / "cohort.json").read_text(encoding="utf-8"))
        self.assertEqual(cohort_doc["weeks"]["2026-W22"]["status"], "incomplete")

    def test_manifest_records_seed_source_hash_counts_and_credits(self) -> None:
        out = self.root / "out"
        rpc = FakeRpc(self.kinds)
        self.run_cohort(out, rpc)
        manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["seed"], 20261111)
        self.assertEqual(
            manifest["signatures"]["sha256"],
            hashlib.sha256(self.signatures.read_bytes()).hexdigest(),
        )
        self.assertEqual(manifest["signatures"]["rows"], 241)
        self.assertEqual(manifest["credits_spent"], rpc.credits)
        counts = manifest["weeks"]["2026-W22"]["classes"]
        self.assertEqual(sum(counts.values()), manifest["weeks"]["2026-W22"]["classified_rows"])
        self.assertIn("generated_utc", manifest)

    def test_budget_stops_the_run_and_says_so(self) -> None:
        out = self.root / "out"
        rpc = FakeRpc(self.kinds)
        summary = self.run_cohort(out, rpc, budget=9)
        self.assertTrue(summary["budget_exhausted"])
        self.assertLessEqual(rpc.credits, 9)
        manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        self.assertTrue(manifest["budget_exhausted"])
        # The budget counts what earlier runs spent too.
        again = FakeRpc(self.kinds)
        self.run_cohort(out, again, budget=9)
        self.assertEqual(again.calls, [])

    def test_population_is_cached_and_week_filtered(self) -> None:
        out = self.root / "out"
        population = cohort.ensure_population(self.signatures, out / "population")
        self.assertEqual(population["rows"], 241)
        w22 = cohort.load_week(out / "population", "2026-W22")
        self.assertEqual(w22, sorted(w22))
        self.assertEqual(len(w22), sum(1 for n in range(160) if n % 17 != 0))
        again = cohort.ensure_population(self.signatures, out / "population")
        self.assertEqual(population, again)
        lookup = cohort.SlotIndex.load(out / "population")
        start = ts("2026-05-25T00:00:00")
        self.assertEqual(lookup.last_slot_at_or_before(start + 125), 400_000_000 + 2 * 10)
        self.assertIsNone(lookup.last_slot_at_or_before(ts("2026-05-01T00:00:00")))


if __name__ == "__main__":
    unittest.main()
