import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cryptolab.microstructure.backtester import (
    Backtester,
    positions_from_predictions,
    simulate_positions,
    zscore,
)
from cryptolab.microstructure.feature import build_compact_df
from cryptolab.microstructure.model_artifacts import feature_matrix, load_model
from cryptolab.microstructure.recover_checkpoint import recover
from cryptolab.microstructure.tcn import TCNv4Pro


class ExecutionTests(unittest.TestCase):
    def test_decision_filled_next_tick_does_not_earn_previous_move(self):
        # Buy at 200 after a decision at 100: the first doubling is not ours.
        result = simulate_positions(
            [100, 200, 220], [0, 1, 1], capital=1000, fee_pct=0, slippage_pct=0
        )
        np.testing.assert_allclose(result["equity"], [1000, 1000, 1100])
        self.assertEqual(result["trades"].iloc[0]["Entry Price"], 200)
        self.assertEqual(result["signal"][-1], 0)

    def test_long_short_flip_fees_and_final_liquidation(self):
        prices = [100, 110, 100, 90]
        result = simulate_positions(
            prices, [1, 1, -1, -1], capital=1000, fee_pct=0.001, slippage_pct=0.002
        )
        # First long closes flat, paying entry and exit; short then earns 10%.
        quantity1 = 1000 / (100 * 1.003)
        after1 = 1000 - quantity1 * 200 * 0.003
        quantity2 = after1 / (100 * 1.003)
        expected = after1 + quantity2 * 10 - quantity2 * 190 * 0.003
        self.assertEqual(len(result["trades"]), 2)
        self.assertAlmostEqual(result["equity"][-1], expected)
        self.assertAlmostEqual(result["trades"]["PnL"].sum(), expected - 1000)
        self.assertAlmostEqual(
            result["trades"]["Costs"].sum(), quantity1 * 200 * 0.003 + quantity2 * 190 * 0.003
        )

    def test_flat_and_single_tick(self):
        for prices, positions in [([100, 110], [0, 0]), ([100], [1])]:
            result = simulate_positions(prices, positions)
            self.assertEqual(len(result["trades"]), 0)
            self.assertEqual(result["metrics"]["Net PnL"], 0)

    def test_entry_fee_is_in_drawdown(self):
        result = simulate_positions([100, 100], [1, 0], capital=1000, fee_pct=0.01, slippage_pct=0)
        self.assertAlmostEqual(result["metrics"]["Max Drawdown"], -2 / 1.01)

    def test_invalid_prices_and_positions(self):
        for prices, positions in [
            ([100, 0], [0, 1]),
            ([np.nan], [0]),
            ([100], [2]),
            ([100, 110], [0]),
        ]:
            with self.assertRaises(ValueError):
                simulate_positions(prices, positions)

    def test_random_trade_ledger_reconciles(self):
        rng = np.random.default_rng(91)
        for _ in range(20):
            prices = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 300)))
            positions = rng.choice([-1, 0, 1], 300)
            result = simulate_positions(prices, positions)
            self.assertAlmostEqual(
                result["equity"][-1] - 10000, result["trades"]["PnL"].sum(), places=7
            )


class CausalityTests(unittest.TestCase):
    def test_future_does_not_change_past_signals(self):
        reg = np.random.default_rng(8).normal(size=200)
        cls = np.sign(reg)
        aux = np.sign(reg)
        options = dict(
            seq_len=5, threshold=0.5, smooth_span=3, z_window=20, z_min_periods=5, min_ticks=3
        )
        full = positions_from_predictions(reg, cls, aux, **options)
        self.assertGreater(np.count_nonzero(full), 0)
        for length in [20, 50, 99]:
            prefix = positions_from_predictions(reg[:length], cls[:length], aux[:length], **options)
            np.testing.assert_array_equal(prefix, full[:length])

    def test_filters_use_model_predictions_and_delay(self):
        reg = np.array([0, 0, 0, 0, 1, 2, 4, 8], dtype=float)
        ones = np.ones(len(reg))
        options = dict(
            seq_len=1, threshold=0.1, smooth_span=1, z_window=4, z_min_periods=2, min_ticks=1
        )
        allowed = positions_from_predictions(reg, ones, ones, **options)
        self.assertEqual(allowed[5], 0)  # No past variance at decision tick 4.
        self.assertEqual(allowed[6], 1)  # Decision 5 executes at tick 6.
        blocked = positions_from_predictions(reg, -ones, ones, **options)
        self.assertFalse(blocked.any())

    def test_constant_signal_and_warmup(self):
        ones = np.ones(30)
        self.assertFalse(zscore(ones, 10, 3).any())
        self.assertFalse(positions_from_predictions(ones, ones, ones, 40).any())


class ContractTests(unittest.TestCase):
    def test_compact_schema_preserves_epoch_timestamp_precision(self):
        ts = np.array([1765324800068.0, 1765324800071.0])
        compact = build_compact_df(pd.DataFrame({"timestamp": ts, "mid_price": [100.0, 101.0]}))
        np.testing.assert_array_equal(compact["timestamp"].to_numpy(), ts)
        self.assertEqual(compact["timestamp"].dtype, np.float64)

    def test_raw_prices_override_transformed_price_with_duplicate_timestamps(self):
        bt = object.__new__(Backtester)
        bt.get_signal = lambda df, threshold, batch: np.array([0, 1, 1])
        ts = np.array([1765324800068.0, 1765324800071.0, 1765324800071.0])
        features = pd.DataFrame(
            {"timestamp": ts.astype(np.float32), "mid_price": [100.0, 100.0, 100.0]}
        )
        raw = pd.DataFrame(
            {"timestamp": ts, "bid_p_0": [99.0, 199.0, 219.0], "ask_p_0": [101.0, 201.0, 221.0]}
        )
        result = bt.run_frame(features, execution_df=raw)
        np.testing.assert_array_equal(result["price"], [100.0, 200.0, 220.0])
        np.testing.assert_array_equal(result["ts"], ts)
        self.assertEqual(result["trades"].iloc[0]["Entry Tick"], 1)
        self.assertGreater(result["metrics"]["Net PnL"], 0)
        raw.loc[2, "timestamp"] += 1e6
        with self.assertRaisesRegex(ValueError, "timestamps/order"):
            bt.run_frame(features, execution_df=raw)

    def test_recovery_verifies_every_row_and_refuses_overwrite(self):
        import json

        config = dict(
            feat_dim=2, seq_len=2, hidden=8, layers=1, kernel=2, attn_heads=2, use_se=False
        )
        model = TCNv4Pro(**config)
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            source, output = folder / "legacy.pt", folder / "recovered.pt"
            features = folder / "features.parquet"
            torch.save(dict(model_state=model.state_dict(), feat_dim=2, seq_len=2), source)
            frame = pd.DataFrame(
                {
                    "b": [1.0, 2.0, 3.0],
                    "a": [4.0, 5.0, 6.0],
                    "timestamp": [1, 2, 3],
                    "mid_price": [100.0, 100.0, 100.0],
                }
            )
            frame.to_parquet(features, index=False)
            frame[["b", "a"]].to_numpy(dtype=np.float32).tofile(folder / "X.dat")
            (folder / "meta.json").write_text(
                json.dumps(dict(feat_dim=2, seq_len=2, n_flat=3, X_path="X.dat"))
            )
            ck = recover(source, folder, features, output, attn_heads=2)
            self.assertEqual(ck["feature_names"], ["b", "a"])
            self.assertEqual(ck["recovery"]["verified_rows"], 3)
            with self.assertRaises(FileExistsError):
                recover(source, folder, features, output, attn_heads=2)
            frame.loc[2, "a"] = 99.0
            frame.to_parquet(features, index=False)
            with self.assertRaisesRegex(ValueError, "values/order differ"):
                recover(source, folder, features, folder / "invalid.pt", attn_heads=2)
            self.assertFalse((folder / "invalid.pt").exists())

    def test_order_preserved_missing_and_nonfinite_rejected(self):
        df = pd.DataFrame({"b": [2], "a": [1], "cls_vol075": [1]})
        np.testing.assert_array_equal(feature_matrix(df, ["b", "a"]), [[2, 1]])
        for names in [["a", "missing"], ["a", "a"], ["cls_vol075"]]:
            with self.assertRaises(ValueError):
                feature_matrix(df, names)
        with self.assertRaises(ValueError):
            feature_matrix(pd.DataFrame({"a": [np.nan]}), ["a"])

    def test_compiled_checkpoint_and_inference_with_different_batch_sizes(self):
        config = dict(
            feat_dim=2,
            seq_len=4,
            hidden=8,
            layers=1,
            kernel=2,
            attn_heads=2,
            use_se=False,
            dropout=0,
        )
        torch.manual_seed(7)
        model = TCNv4Pro(**config).eval()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pt"
            torch.save(
                dict(
                    model_state={"_orig_mod." + k: v for k, v in model.state_dict().items()},
                    model_config=config,
                    feature_names=["b", "a"],
                    feat_dim=2,
                    seq_len=4,
                ),
                path,
            )
            loaded, _ = load_model(path)
            with torch.no_grad():
                x = torch.randn(1, 4, 2)
                for expected, actual in zip(model(x), loaded(x)):
                    torch.testing.assert_close(expected, actual)
            bt = Backtester(
                path,
                device="cpu",
                smooth_span=2,
                z_window=10,
                z_min_periods=3,
                use_cls_filter=False,
                use_aux_filter=False,
            )
            rng = np.random.default_rng(43)
            df = pd.DataFrame(rng.normal(size=(40, 2)), columns=["a", "b"])
            df["mid_price"] = np.linspace(100, 101, len(df))
            first = bt.get_signal(df, threshold=0.5, batch_size=3)
            second = bt.get_signal(df, threshold=0.5, batch_size=8)
            np.testing.assert_array_equal(first, second)
            np.testing.assert_array_equal(
                first[:25], bt.get_signal(df.iloc[:25], threshold=0.5, batch_size=3)
            )
            # Oracle labels in the frame must not influence the signal.
            df["cls_vol075"] = 1e9
            df["aux_flow"] = -1e9
            np.testing.assert_array_equal(first, bt.get_signal(df, threshold=0.5, batch_size=3))

    def test_legacy_checkpoint_fails_with_recovery_instructions(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "legacy.pt"
            torch.save({"feat_dim": 44}, path)
            with self.assertRaisesRegex(ValueError, "recover_checkpoint.py"):
                load_model(path)


if __name__ == "__main__":
    unittest.main()
