"""Gate A analysis stages: freeze, hash checks, no overwrite, discovery lock, report.

Everything runs on a synthetic repository and data directory built in a temporary folder.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _puerta_a_synth import (  # noqa: E402
    SwapBuilder,
    candle,
    candle_meta,
    candle_table,
    cohort_document,
    cohort_entry,
    floor_price,
    manifest_document,
    write_json,
    write_table,
)

from cryptolab.solana.study.analysis import stages  # noqa: E402
from cryptolab.trials import TrialRegistry, canonical_sha256  # noqa: E402

SOL = 1_000_000_000
PF = float(floor_price())
DISCOVERY_POOLS = {"2026-W22": ["D1", "D2", "D3"], "2026-W23": ["D4"]}
CONFIRMATION_POOLS = {"2026-W36": ["C1", "C2"]}
NOW = datetime(2026, 11, 11, 13, 0, tzinfo=UTC)


def clean_git(_repo: Path) -> tuple[str, bool]:
    return "abc1234", False


def dirty_git(_repo: Path) -> tuple[str, bool]:
    return "abc1234", True


class SpyReader(stages.Reader):
    def __init__(self, data_dir: Path) -> None:
        super().__init__(data_dir)
        self.touched: list[str] = []

    def touch(self, relative: str) -> None:
        self.touched.append(relative)


class World:
    """A synthetic repository and study data directory."""

    def __init__(self, root: Path) -> None:
        self.repo = root / "repo"
        self.data = root / "data" / "puerta_a"
        self.out = root / "out"
        prereg = self.repo / "reports" / "03_solana_preregistered" / "preregistration.txt"
        prereg.parent.mkdir(parents=True, exist_ok=True)
        prereg.write_text("# Synthetic pre-registration\n", encoding="utf-8")
        code = self.repo / "src" / "cryptolab" / "fake.py"
        code.parent.mkdir(parents=True)
        code.write_text("X = 1\n", encoding="utf-8")
        (self.repo / "config").mkdir()
        (self.repo / "config" / "pumpswap_fee_schedule.json").write_text("{}\n", encoding="utf-8")
        import hashlib

        prereg_sha = hashlib.sha256(prereg.read_bytes()).hexdigest()
        registry = TrialRegistry(self.repo / "reports" / "trials_registry.jsonl")
        for trial in stages.REQUIRED_TRIALS:
            registry.register(
                line="pump_graduates",
                trial_id=trial,
                hypothesis="h",
                config={"prereg_sha256": prereg_sha},
                validation_period="p",
                now=NOW,
            )
        pools_by_week: dict[str, list[dict]] = {}
        rank = 0
        for week, names in {**DISCOVERY_POOLS, **CONFIRMATION_POOLS}.items():
            for number, name in enumerate(names, start=1):
                rank += 1
                entry = cohort_entry(name, week, rank=number, cashback=name == "D2")
                pools_by_week.setdefault(week, []).append(entry)
                builder = SwapBuilder(pool=name)
                for k in range(6):
                    builder.swap(20_000 + k * 15_000, "buy", SOL // 4, user=f"{name}u{k}")
                builder.swap(400_000, "sell", 1_000_000_000_000, user="S")
                write_table(self.data / "swaps" / f"{name}.parquet", builder.table())
                write_json(self.data / "swaps" / f"{name}.meta.json", builder.meta(week))
                t0 = entry["block_time"]
                rows = [
                    candle(t0 + 30, PF * 10, kind="15s"),
                    candle(t0, PF * 20),
                    candle(t0 + 300, PF * 1.1),
                    candle(t0 + 5_000, PF * 1.5),
                    candle(t0 + 5_060, PF * 1.6, high=PF * 2.0),
                    candle(t0 + 86_400, PF * 9, low=PF * 8),
                    candle(t0 + 86_460, PF * 9, low=PF * 8),
                ]
                write_table(self.data / "candles" / f"{name}.parquet", candle_table(rows))
                write_json(self.data / "candles" / f"{name}.meta.json", candle_meta(name, week, t0))
        write_json(self.data / "cohort" / "cohort.json", cohort_document(pools_by_week))
        write_json(self.data / "cohort" / "manifest.json", manifest_document())

    def layout(self) -> stages.Layout:
        return stages.Layout(repo_root=self.repo, data_dir=self.data, out=self.out)

    def run(self, stage: str, reader: stages.Reader | None = None, git=clean_git):
        return stages.run_stage(stage, self.layout(), reader=reader, git=git)


class StageTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.world = World(Path(self.tmp.name))


class FreezeTests(StageTestCase):
    def test_freeze_records_commit_hashes_seed_and_trials(self) -> None:
        self.world.run("freeze")
        freeze = json.loads((self.world.out / "freeze.json").read_text(encoding="utf-8"))
        self.assertEqual(freeze["git_commit"], "abc1234")
        self.assertEqual(freeze["seed"], 20261111)
        paths = [item["path"] for item in freeze["data_files"]]
        self.assertEqual(paths, sorted(paths))
        self.assertIn("cohort/cohort.json", paths)
        self.assertIn("swaps/C1.parquet", paths)
        self.assertTrue(
            all(item["bytes"] > 0 and len(item["sha256"]) == 64 for item in freeze["data_files"])
        )
        self.assertIn("src/cryptolab/fake.py", freeze["code_hashes"])
        self.assertEqual(sorted(freeze["trials"]), sorted(stages.REQUIRED_TRIALS))
        self.assertEqual(len(freeze["prereg_sha256"]), 64)

    def test_freeze_fails_with_a_dirty_tree(self) -> None:
        with self.assertRaisesRegex(stages.StageError, "not clean"):
            self.world.run("freeze", git=dirty_git)
        self.assertFalse((self.world.out / "freeze.json").exists())

    def test_freeze_fails_if_out_is_not_empty(self) -> None:
        self.world.out.mkdir()
        (self.world.out / "x.txt").write_text("x", encoding="utf-8")
        with self.assertRaisesRegex(stages.StageError, "not empty"):
            self.world.run("freeze")

    def test_freeze_accepts_an_existing_empty_out(self) -> None:
        self.world.out.mkdir()
        self.world.run("freeze")
        self.assertTrue((self.world.out / "freeze.json").exists())

    def test_freeze_fails_without_the_registered_trials(self) -> None:
        registry = self.world.repo / "reports" / "trials_registry.jsonl"
        lines = registry.read_text(encoding="utf-8").splitlines()
        registry.write_text(lines[0] + "\n", encoding="utf-8")
        with self.assertRaisesRegex(stages.StageError, "trial"):
            self.world.run("freeze")

    def _register_world_with(self, approved: str) -> Path:
        """Rebuild the registry so the three trials name ``approved`` as their text."""
        import hashlib

        prereg = self.world.repo / "reports" / "03_solana_preregistered" / "preregistration.txt"
        prereg.write_bytes(approved.encode("utf-8"))
        path = self.world.repo / "reports" / "trials_registry.jsonl"
        path.unlink()
        registry = TrialRegistry(path)
        sha = hashlib.sha256(approved.encode("utf-8")).hexdigest()
        for trial in stages.REQUIRED_TRIALS:
            registry.register(
                line="pump_graduates",
                trial_id=trial,
                hypothesis="h",
                config={"prereg_sha256": sha},
                validation_period="p",
                now=NOW,
            )
        return prereg

    def test_freeze_accepts_deviations_appended_after_approval(self) -> None:
        import hashlib

        approved = "# Text\n\nRule.\n\n## Deviations\n\n(None.)\n"
        prereg = self._register_world_with(approved)
        current = "# Text\n\nRule.\n\n## Deviations\n\n1. A deviation.\n"
        prereg.write_bytes(current.encode("utf-8"))
        self.world.run("freeze")
        freeze = json.loads((self.world.out / "freeze.json").read_text(encoding="utf-8"))
        self.assertEqual(
            freeze["prereg_sha256"], hashlib.sha256(current.encode("utf-8")).hexdigest()
        )
        self.assertEqual(
            freeze["prereg_approved_sha256"], hashlib.sha256(approved.encode("utf-8")).hexdigest()
        )

    def test_freeze_fails_if_the_approved_body_changed(self) -> None:
        prereg = self._register_world_with("# Text\n\nRule.\n\n## Deviations\n\n(None.)\n")
        prereg.write_bytes(b"# Text\n\nAnother rule.\n\n## Deviations\n\n1. A deviation.\n")
        with self.assertRaisesRegex(stages.StageError, "pre-registration"):
            self.world.run("freeze")

    def test_freeze_fails_if_a_trial_names_another_prereg(self) -> None:
        prereg = self.world.repo / "reports" / "03_solana_preregistered" / "preregistration.txt"
        prereg.write_text("# Otro texto\n", encoding="utf-8")
        with self.assertRaisesRegex(stages.StageError, "pre-registration"):
            self.world.run("freeze")


class LockTests(StageTestCase):
    def test_stages_require_freeze(self) -> None:
        for stage in ("descriptive", "h1-discovery", "h2", "h1-confirmation", "report"):
            with self.subTest(stage=stage), self.assertRaises(stages.StageError):
                self.world.run(stage)

    def test_a_data_file_changed_after_freeze_stops_the_stage(self) -> None:
        self.world.run("freeze")
        meta = self.world.data / "swaps" / "D1.meta.json"
        meta.write_text(meta.read_text(encoding="utf-8") + " ", encoding="utf-8")
        with self.assertRaisesRegex(stages.StageError, "D1"):
            self.world.run("h1-discovery")
        with self.assertRaisesRegex(stages.StageError, "D1"):
            self.world.run("descriptive")

    def test_changed_code_stops_the_stage(self) -> None:
        self.world.run("freeze")
        (self.world.repo / "src" / "cryptolab" / "fake.py").write_text("X = 2\n", encoding="utf-8")
        with self.assertRaisesRegex(stages.StageError, "fake.py"):
            self.world.run("h2")

    def test_no_stage_overwrites_its_outputs(self) -> None:
        self.world.run("freeze")
        with self.assertRaises(stages.StageError):
            self.world.run("freeze")
        for stage in ("descriptive", "h1-discovery", "h2"):
            with self.subTest(stage=stage):
                self.world.run(stage)
                with self.assertRaisesRegex(stages.StageError, "overwrite"):
                    self.world.run(stage)

    def test_discovery_never_opens_a_confirmation_pool(self) -> None:
        self.world.run("freeze")
        spy = SpyReader(self.world.data)
        self.world.run("h1-discovery", reader=spy)
        opened = " ".join(spy.touched)
        for names in CONFIRMATION_POOLS.values():
            for name in names:
                self.assertNotIn(name, opened)
        for names in DISCOVERY_POOLS.values():
            for name in names:
                self.assertIn(f"swaps/{name}.parquet", spy.touched)
        selection = json.loads((self.world.out / "h1_selection.json").read_text(encoding="utf-8"))
        self.assertIn("selected", selection)
        self.assertEqual(set(selection["r3_thresholds"]), {"2", "5", "15", "60"})
        table = (self.world.out / "h1_discovery_table.csv").read_text(encoding="utf-8")
        self.assertEqual(len(table.strip().splitlines()), 1 + 84)

    def test_confirmation_requires_the_selection(self) -> None:
        self.world.run("freeze")
        with self.assertRaisesRegex(stages.StageError, "h1_selection"):
            self.world.run("h1-confirmation")

    def write_selection(self, selected) -> None:
        write_json(
            self.world.out / "h1_selection.json",
            {
                "selected": selected,
                "reason": None,
                "r3_thresholds": {"2": 1.0, "5": 1.0, "15": 1.0, "60": 1.0},
            },
        )

    def test_confirmation_computes_only_the_selected_combination(self) -> None:
        self.world.run("freeze")
        self.write_selection({"age_min": 2, "horizon_min": 5, "rule": "R0"})
        spy = SpyReader(self.world.data)
        result = self.world.run("h1-confirmation", reader=spy)
        ops = pq.read_table(self.world.out / "h1_confirmation_operations.parquet").to_pandas()
        self.assertEqual(set(zip(ops["age_min"], ops["horizon_min"], ops["rule"])), {(2, 5, "R0")})
        self.assertEqual(set(ops["week"]), {"2026-W36"})
        self.assertNotIn("swaps/D1.parquet", spy.touched)
        self.assertIn(result["decision"], ("inconclusive", "continue", "reduced_scope", "abandon"))

    def test_null_selection_is_not_evaluable_without_loading_pools(self) -> None:
        self.world.run("freeze")
        self.write_selection(None)
        spy = SpyReader(self.world.data)
        result = self.world.run("h1-confirmation", reader=spy)
        self.assertEqual(result["decision"], "not_evaluable")
        self.assertFalse(any(path.startswith("swaps/") for path in spy.touched))


class PipelineTests(StageTestCase):
    def test_validate_counts_without_creating_out(self) -> None:
        result = self.world.run("validate")
        self.assertFalse(self.world.out.exists())
        self.assertEqual(result["cohort"]["pools"], 6)
        self.assertEqual(result["swaps"]["pairs"], 6)
        self.assertEqual(result["swaps"]["schema_errors"], 0)
        self.assertEqual(result["candles"]["schema_errors"], 0)

    def test_validate_reports_a_bad_schema(self) -> None:
        bad = self.world.data / "swaps" / "D1.parquet"
        shutil.copy(self.world.data / "candles" / "D1.parquet", bad)
        result = self.world.run("validate")
        self.assertEqual(result["swaps"]["schema_errors"], 1)

    def test_full_pipeline_and_report(self) -> None:
        for stage in ("freeze", "descriptive", "h1-discovery", "h1-confirmation", "h2"):
            self.world.run(stage)
        with self.assertRaises(stages.StageError):
            stages.run_stage(
                "report",
                stages.Layout(self.world.repo, self.world.data, self.world.out / "missing"),
                git=clean_git,
            )
        self.world.run("report")
        text = (self.world.out / "REPORT.md").read_text(encoding="utf-8")
        self.assertIn("H1", text)
        self.assertIn("H2a", text)
        self.assertIn("Descriptive", text)
        self.assertEqual(text.count("Stress, not decisive"), 2)  # H2a and H2b sensitivities
        self.assertIn("Feasible pessimistic sale", text)
        self.assertEqual(text.count("Sales capped by supply"), 2)  # H2a, H2b
        self.assertEqual(text.count("| 2 | 5 | R"), 7)  # every rule of the first cell
        h2 = json.loads((self.world.out / "h2.json").read_text(encoding="utf-8"))
        self.assertEqual(h2["variants"]["h2a"]["tickets"], 6)
        self.assertTrue((self.world.out / "h2_tickets.parquet").exists())
        with self.assertRaisesRegex(stages.StageError, "overwrite"):
            self.world.run("report")

    def test_cli_validate_and_refusal(self) -> None:
        import contextlib
        import io

        from cryptolab.solana.study.analysis.__main__ import main

        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = main(
                ["validate", "--out", str(self.world.out), "--data-dir", str(self.world.data)]
            )
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(stdout.getvalue())["cohort"]["pools"], 6)
        self.assertFalse(self.world.out.exists())
        with contextlib.redirect_stderr(stderr):
            code = main(["h2", "--out", str(self.world.out), "--data-dir", str(self.world.data)])
        self.assertEqual(code, 2)
        self.assertIn("freeze.json", stderr.getvalue())

    def test_registry_record_hash_is_checked(self) -> None:
        registry = self.world.repo / "reports" / "trials_registry.jsonl"
        lines = registry.read_text(encoding="utf-8").splitlines()
        record = json.loads(lines[1])
        record["hypothesis"] = "otra"
        lines[1] = json.dumps(record)
        registry.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.assertNotEqual(canonical_sha256(record), record["record_sha256"])
        with self.assertRaisesRegex(stages.StageError, "registry"):
            self.world.run("freeze")


if __name__ == "__main__":
    unittest.main()
