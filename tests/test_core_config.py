"""Typed configuration: approved limits, no secrets in files, data outside OneDrive."""

import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from cryptolab.config import MissingSecret, default_data_root, load_config, require_secret


def write_yaml(directory: str, text: str) -> Path:
    path = Path(directory) / "override.yaml"
    path.write_text(text, encoding="utf-8")
    return path


class DefaultConfigTest(unittest.TestCase):
    def test_default_risk_limits_are_the_approved_ones(self):
        risk = load_config(overrides=[]).risk
        self.assertEqual(risk.position_eur, 20)
        self.assertEqual(risk.max_positions, 3)
        self.assertEqual(risk.max_exposure_eur, 60)
        self.assertEqual(risk.daily_loss_eur, 10)
        self.assertEqual(risk.weekly_loss_eur, 20)
        self.assertEqual(risk.total_loss_eur, 40)

    def test_default_data_root_is_outside_onedrive(self):
        root = load_config(overrides=[]).paths.data_root
        self.assertTrue(root.is_absolute())
        self.assertFalse(any(part.lower().startswith("onedrive") for part in root.parts))

    def test_data_root_comes_from_the_environment_when_set(self):
        self.assertEqual(
            default_data_root(env={"CRYPTOLAB_DATA_ROOT": "/srv/data"}), Path("/srv/data")
        )
        self.assertEqual(default_data_root(env={}), Path.home() / "cryptolab-data")

    def test_default_trial_budget_is_twenty_per_validation_period(self):
        self.assertEqual(load_config(overrides=[]).trials.max_per_period, 20)

    def test_config_cannot_be_mutated_after_loading(self):
        config = load_config(overrides=[])
        with self.assertRaises(ValidationError):
            config.risk.position_eur = 100


class OverrideTest(unittest.TestCase):
    def test_override_changes_one_value_and_keeps_the_rest(self):
        with tempfile.TemporaryDirectory() as directory:
            override = write_yaml(directory, "risk:\n  position_eur: 10\n")
            risk = load_config(overrides=[override]).risk
        self.assertEqual(risk.position_eur, 10)
        self.assertEqual(risk.total_loss_eur, 40)

    def test_data_root_inside_onedrive_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            override = write_yaml(
                directory, "paths:\n  data_root: 'C:/Users/x/OneDrive/Desktop/data'\n"
            )
            with self.assertRaisesRegex(ValidationError, "OneDrive"):
                load_config(overrides=[override])

    def test_relative_data_root_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            override = write_yaml(directory, "paths:\n  data_root: 'data'\n")
            with self.assertRaisesRegex(ValidationError, "absolut"):
                load_config(overrides=[override])

    def test_unknown_key_is_rejected_so_secrets_cannot_live_in_yaml(self):
        with tempfile.TemporaryDirectory() as directory:
            override = write_yaml(directory, "helius_api_key: abc123\n")
            with self.assertRaises(ValidationError):
                load_config(overrides=[override])

    def test_position_above_total_loss_budget_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            override = write_yaml(directory, "risk:\n  position_eur: 50\n  max_exposure_eur: 150\n")
            with self.assertRaisesRegex(ValidationError, "total_loss_eur"):
                load_config(overrides=[override])

    def test_exposure_cap_below_simultaneous_positions_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            override = write_yaml(directory, "risk:\n  max_exposure_eur: 30\n")
            with self.assertRaisesRegex(ValidationError, "max_exposure_eur"):
                load_config(overrides=[override])

    def test_loss_limits_must_not_decrease_with_the_window(self):
        with tempfile.TemporaryDirectory() as directory:
            override = write_yaml(directory, "risk:\n  daily_loss_eur: 30\n")
            with self.assertRaisesRegex(ValidationError, "daily_loss_eur"):
                load_config(overrides=[override])


class SecretTest(unittest.TestCase):
    def test_secret_is_read_from_the_environment(self):
        self.assertEqual(require_secret("HELIUS_API_KEY", env={"HELIUS_API_KEY": "k"}), "k")

    def test_missing_secret_names_the_variable_without_a_value(self):
        with self.assertRaisesRegex(MissingSecret, "HELIUS_API_KEY"):
            require_secret("HELIUS_API_KEY", env={})

    def test_blank_secret_counts_as_missing(self):
        with self.assertRaises(MissingSecret):
            require_secret("HELIUS_API_KEY", env={"HELIUS_API_KEY": "  "})


if __name__ == "__main__":
    unittest.main()
