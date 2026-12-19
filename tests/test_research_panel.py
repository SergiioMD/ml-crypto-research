"""Research panel CLI on a synthetic data directory: split enforcement and outputs."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _puerta_a_synth import (  # noqa: E402,E501
    SwapBuilder,
    cohort_document,
    cohort_entry,
    write_json,
    write_table,
)

from cryptolab.solana.research import panel, splits  # noqa: E402

SOL = 1_000_000_000
MIN = 60_000


def make_data(root: Path) -> tuple[Path, Path]:
    swaps = root / "swaps"
    by_week: dict[str, list] = {}
    for name, week in (("P1", "2026-W22"), ("P2", "2026-W23"), ("V1", "2026-W36")):
        b = SwapBuilder(pool=name)
        b.swap(30_000, "buy", SOL, user="A")
        b.swap(4 * MIN, "sell", 10_000_000_000, user="A")
        b.swap(12 * MIN, "buy", SOL // 2, user="B")
        by_week.setdefault(week, []).append(cohort_entry(name, week))
        if name == "V1":
            # A validation pool whose files cannot be read: opening them would fail.
            (swaps / f"{name}.parquet").parent.mkdir(parents=True, exist_ok=True)
            (swaps / f"{name}.parquet").write_bytes(b"not a parquet")
            (swaps / f"{name}.meta.json").write_text("{not json", encoding="utf-8")
            continue
        write_table(swaps / f"{name}.parquet", b.table())
        write_json(swaps / f"{name}.meta.json", b.meta(week))
    by_week.setdefault("2026-W24", []).append(cohort_entry("MISSING", "2026-W24"))
    cohort = root / "cohort.json"
    write_json(cohort, cohort_document(by_week))
    return swaps, cohort


class PanelTests(unittest.TestCase):
    def test_exploration_panel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            swaps, cohort = make_data(root)
            out = root / "out"
            code = panel.main(
                [
                    "--split",
                    "exploration",
                    "--out",
                    str(out),
                    "--swaps-dir",
                    str(swaps),
                    "--cohort",
                    str(cohort),
                    "--ages",
                    "1,2,5,90",
                ]
            )
            self.assertEqual(code, 0)
            frame = pd.read_parquet(out / "panel_exploration.parquet")
            summary = json.loads((out / "panel_exploration.json").read_text(encoding="utf-8"))
            self.assertEqual(sorted(frame["pool"].unique()), ["P1", "P2"])
            self.assertEqual(len(frame), 2 * 4)
            self.assertEqual(sorted(frame["t_min"].unique()), [1, 2, 5, 90])
            self.assertTrue(set(frame["week"]) <= set(splits.SPLITS["exploration"]))
            self.assertEqual(summary["counts"]["pools_processed"], 2)
            self.assertEqual(summary["counts"]["pools_missing_files"], 1)
            self.assertEqual(summary["counts"]["rows"], 8)
            self.assertEqual(summary["pools"], ["P1", "P2"])
            self.assertEqual(summary["split"], "exploration")
            self.assertIn("code_sha256", summary)
            self.assertGreater(summary["counts"]["variables"], 100)
            x_cols = [c for c in frame.columns if c.startswith("x_")]
            y_cols = [c for c in frame.columns if c.startswith("y_")]
            self.assertEqual(len(x_cols), summary["counts"]["variables"])
            self.assertTrue(y_cols)
            self.assertFalse(set(x_cols) & set(y_cols))

    def test_validation_refused_without_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            swaps, cohort = make_data(root)
            out = root / "out"
            with self.assertRaises(SystemExit) as raised:
                panel.main(
                    [
                        "--split",
                        "validation",
                        "--out",
                        str(out),
                        "--swaps-dir",
                        str(swaps),
                        "--cohort",
                        str(cohort),
                    ]
                )
            self.assertNotEqual(raised.exception.code, 0)
            self.assertFalse(out.exists() and any(out.iterdir()))

    def test_validation_with_flag_writes_another_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            swaps, cohort = make_data(root)
            out = root / "out"
            code = panel.main(
                [
                    "--split",
                    "validation",
                    "--unlock-validation",
                    "--out",
                    str(out),
                    "--swaps-dir",
                    str(swaps),
                    "--cohort",
                    str(cohort),
                    "--ages",
                    "1",
                ]
            )
            self.assertEqual(code, 0)
            self.assertFalse((out / "panel_exploration.parquet").exists())
            summary = json.loads((out / "panel_validation.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["counts"]["pools_failed"], 1)  # the unreadable V1

    def test_pools_of_other_weeks_are_never_opened(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            swaps, cohort = make_data(root)
            opened: list[str] = []
            original = panel.open_pool

            def spy(swaps_dir, pool, week, split):
                opened.append(pool)
                return original(swaps_dir, pool, week, split)

            panel.open_pool = spy
            try:
                panel.main(
                    [
                        "--split",
                        "exploration",
                        "--out",
                        str(root / "o"),
                        "--swaps-dir",
                        str(swaps),
                        "--cohort",
                        str(cohort),
                        "--ages",
                        "1",
                    ]
                )
            finally:
                panel.open_pool = original
            self.assertNotIn("V1", opened)
            with self.assertRaises(splits.SplitRefused):
                panel.open_pool(swaps, "V1", "2026-W36", "exploration")

    def test_meta_week_must_match_the_index(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            swaps, cohort = make_data(root)
            meta = json.loads((swaps / "P1.meta.json").read_text(encoding="utf-8"))
            meta["week"] = "2026-W40"
            write_json(swaps / "P1.meta.json", meta)
            with self.assertRaises(splits.SplitRefused):
                panel.open_pool(swaps, "P1", "2026-W22", "exploration")


if __name__ == "__main__":
    unittest.main()
