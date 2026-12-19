"""Univariate screen: weekly Spearman, deciles with a week bootstrap, Benjamini-Hochberg."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from cryptolab.solana.research import screen, splits


def synthetic_panel(weeks=splits.SPLITS["exploration"][:8], n=60, seed=3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for week in weeks:
        for k in range(n):
            for t in (1, 5):
                signal = rng.normal()
                row = {
                    "pool": f"{week}-{k}",
                    "week": week,
                    "t_min": t,
                    "x_signal": signal,
                    "x_noise": rng.normal(),
                    "x_binary": float(k % 2),
                    "x_const": 1.0,
                    "x_sparse": rng.normal() if k < 3 else math.nan,
                }
                for h in screen.HORIZONS:
                    row[f"y_net_{h}"] = 0.05 * signal + rng.normal(scale=0.05)
                rows.append(row)
    return pd.DataFrame(rows)


class ScreenTests(unittest.TestCase):
    def test_benjamini_hochberg(self) -> None:
        q = screen.bh_qvalues(np.array([0.01, 0.04, 0.03, 0.5]))
        np.testing.assert_allclose(q, [0.04, 0.16 / 3, 0.16 / 3, 0.5])
        q_nan = screen.bh_qvalues(np.array([0.01, math.nan]))
        self.assertAlmostEqual(q_nan[0], 0.01)
        self.assertTrue(math.isnan(q_nan[1]))

    def test_cells_and_signal(self) -> None:
        frame = synthetic_panel()
        cells = screen.screen(frame)
        tested = cells[cells["p_value"].notna()]
        # x_const and x_sparse cannot be tested; the other three x 2 ages x 5 horizons can.
        self.assertEqual(len(tested), 3 * 2 * len(screen.HORIZONS))
        sig = tested[tested["variable"] == "x_signal"]
        self.assertTrue((sig["rho_mean"] > 0.3).all())
        self.assertTrue((sig["q_value"] < 0.10).all())
        self.assertTrue((sig["top_mean"] > sig["bottom_mean"]).all())
        self.assertTrue((sig["top_ci_low"] <= sig["top_mean"]).all())
        self.assertTrue((sig["top_n"] > 0).all())
        self.assertEqual(int(sig["weeks"].iloc[0]), 8)

    def test_bootstrap_is_reproducible(self) -> None:
        frame = synthetic_panel()
        a = screen.screen(frame)
        b = screen.screen(frame)
        pd.testing.assert_frame_equal(a, b)

    def test_binary_variable_deciles_keep_ties_together(self) -> None:
        cells = screen.screen(synthetic_panel())
        binary = cells[(cells["variable"] == "x_binary")].iloc[0]
        self.assertEqual(binary["top_n"], binary["bottom_n"])  # half ones, half zeros

    def test_refuses_validation_weeks(self) -> None:
        frame = synthetic_panel(weeks=("2026-W30", "2026-W36", "2026-W37"))
        with self.assertRaises(splits.SplitRefused):
            screen.check_panel(frame, unlock_validation=False)
        screen.check_panel(frame, unlock_validation=True)

    def test_cli_writes_csv_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            synthetic_panel().to_parquet(root / "panel.parquet")
            code = screen.main(["--panel", str(root / "panel.parquet"), "--out", str(root / "out")])
            self.assertEqual(code, 0)
            cells = pd.read_csv(root / "out" / "screen_cells.csv")
            self.assertIn("q_value", cells.columns)
            text = (root / "out" / "RESUMEN.md").read_text(encoding="utf-8")
            self.assertIn("Cells tested: 30", text)
            self.assertIn("x_signal", text)


if __name__ == "__main__":
    unittest.main()
