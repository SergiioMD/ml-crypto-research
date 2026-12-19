"""Trial registry: every experiment is recorded before its results, within a budget."""

import json
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

from cryptolab.trials import (
    DuplicateTrial,
    RegistryCorrupted,
    TrialBudgetExceeded,
    TrialRegistry,
)

NOW = datetime(2026, 11, 11, 12, 0, tzinfo=UTC)


def register(registry: TrialRegistry, trial_id: str, **changes) -> dict:
    fields = dict(
        line="pump_graduates",
        trial_id=trial_id,
        hypothesis="Filtered graduates have positive net return at 60 minutes",
        config={"horizon_min": 60, "size_eur": 20},
        validation_period="2026-W40..2026-W47",
        now=NOW,
    )
    fields.update(changes)
    return registry.register(**fields)


class TrialRegistryTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "nested" / "trials.jsonl"

    def test_registration_is_persisted_and_visible_to_a_new_instance(self):
        register(TrialRegistry(self.path), "t1")
        records = TrialRegistry(self.path).records()
        self.assertEqual([r["trial_id"] for r in records], ["t1"])
        self.assertEqual(records[0]["registered_at"], "2026-11-11T12:00:00+00:00")
        self.assertEqual(records[0]["index"], 0)

    def test_config_hash_ignores_key_order_and_detects_value_changes(self):
        registry = TrialRegistry(self.path)
        first = register(registry, "t1", config={"a": 1, "b": 2})
        second = register(registry, "t2", config={"b": 2, "a": 1})
        third = register(registry, "t3", config={"a": 1, "b": 3})
        self.assertEqual(first["config_sha256"], second["config_sha256"])
        self.assertNotEqual(first["config_sha256"], third["config_sha256"])

    def test_duplicate_trial_id_is_rejected(self):
        registry = TrialRegistry(self.path)
        register(registry, "t1")
        with self.assertRaises(DuplicateTrial):
            register(registry, "t1", config={"other": True})
        self.assertEqual(len(registry.records()), 1)

    def test_blank_hypothesis_is_rejected(self):
        with self.assertRaises(ValueError):
            register(TrialRegistry(self.path), "t1", hypothesis="   ")

    def test_naive_timestamp_is_rejected(self):
        with self.assertRaises(ValueError):
            register(TrialRegistry(self.path), "t1", now=datetime(2026, 11, 11, 12, 0))

    def test_budget_blocks_the_trial_after_the_last_allowed_one(self):
        registry = TrialRegistry(self.path, max_per_period=2)
        register(registry, "t1")
        register(registry, "t2")
        with self.assertRaises(TrialBudgetExceeded):
            register(registry, "t3")
        self.assertEqual(registry.count("pump_graduates", "2026-W40..2026-W47"), 2)

    def test_budget_is_separate_per_line_and_validation_period(self):
        registry = TrialRegistry(self.path, max_per_period=1)
        register(registry, "t1")
        register(registry, "t2", validation_period="2027-W01..2027-W08")
        register(registry, "t3", line="cex_listings")
        self.assertEqual(len(registry.records()), 3)

    def test_verify_accepts_an_untouched_registry(self):
        registry = TrialRegistry(self.path)
        register(registry, "t1")
        register(registry, "t2")
        registry.verify()

    def test_edited_record_is_detected(self):
        registry = TrialRegistry(self.path)
        register(registry, "t1")
        register(registry, "t2")
        rows = [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()]
        rows[0]["hypothesis"] = "rewritten after seeing results"
        self.path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        with self.assertRaises(RegistryCorrupted):
            TrialRegistry(self.path).verify()

    def test_deleted_record_is_detected(self):
        registry = TrialRegistry(self.path)
        register(registry, "t1")
        register(registry, "t2")
        kept = self.path.read_text(encoding="utf-8").splitlines()[1]
        self.path.write_text(kept + "\n", encoding="utf-8")
        with self.assertRaises(RegistryCorrupted):
            TrialRegistry(self.path).verify()

    def test_corrupted_registry_refuses_new_registrations(self):
        registry = TrialRegistry(self.path)
        register(registry, "t1")
        self.path.write_text("not json\n", encoding="utf-8")
        with self.assertRaises(RegistryCorrupted):
            register(TrialRegistry(self.path), "t2")


if __name__ == "__main__":
    unittest.main()
