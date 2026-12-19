"""Research splits: the date partition is enforced by the code, not by discipline."""

from __future__ import annotations

import unittest

from cryptolab.solana.research import splits


class SplitTests(unittest.TestCase):
    def test_weeks_of_each_split(self) -> None:
        self.assertEqual(splits.SPLITS["exploration"][0], "2026-W22")
        self.assertEqual(splits.SPLITS["exploration"][-1], "2026-W35")
        self.assertEqual(len(splits.SPLITS["exploration"]), 14)
        self.assertEqual(splits.SPLITS["validation"][0], "2026-W36")
        self.assertEqual(splits.SPLITS["validation"][-1], "2026-W44")
        self.assertEqual(len(splits.SPLITS["validation"]), 9)
        self.assertFalse(set(splits.SPLITS["exploration"]) & set(splits.SPLITS["validation"]))

    def test_split_of_week(self) -> None:
        self.assertEqual(splits.split_of_week("2026-W30"), "exploration")
        self.assertEqual(splits.split_of_week("2026-W40"), "validation")
        self.assertIsNone(splits.split_of_week("2026-W45"))
        self.assertIsNone(splits.split_of_week("2026-W21"))

    def test_validation_needs_the_unlock_validation_flag(self) -> None:
        splits.authorize("exploration", unlock_validation=False)
        with self.assertRaises(splits.SplitRefused):
            splits.authorize("validation", unlock_validation=False)
        splits.authorize("validation", unlock_validation=True)
        with self.assertRaises(ValueError):
            splits.authorize("holdout", unlock_validation=True)

    def test_check_week_refuses_other_splits(self) -> None:
        splits.check_week("2026-W22", "exploration")
        with self.assertRaises(splits.SplitRefused):
            splits.check_week("2026-W36", "exploration")
        with self.assertRaises(splits.SplitRefused):
            splits.check_week("2026-W35", "validation")
        with self.assertRaises(splits.SplitRefused):
            splits.check_week(None, "exploration")

    def test_output_names_differ(self) -> None:
        self.assertNotEqual(splits.output_stem("exploration"), splits.output_stem("validation"))

    def test_select_pools_reads_only_the_index(self) -> None:
        cohort = {
            "weeks": {
                "2026-W22": {
                    "pools": [{"pool": "A", "part_a": True}, {"pool": "B", "part_a": False}]
                },
                "2026-W36": {"pools": [{"pool": "C", "part_a": True}]},
            }
        }
        self.assertEqual(
            [(w, e["pool"]) for w, e in splits.select_pools(cohort, "exploration")],
            [("2026-W22", "A")],
        )
        self.assertEqual(
            [(w, e["pool"]) for w, e in splits.select_pools(cohort, "validation")],
            [("2026-W36", "C")],
        )


if __name__ == "__main__":
    unittest.main()
