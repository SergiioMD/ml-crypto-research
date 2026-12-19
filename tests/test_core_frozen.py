"""Frozen research code: hashes recorded in reports must still match the files."""

import hashlib
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from cryptolab.frozen import code_hash_mismatches

REPO = Path(__file__).resolve().parents[1]


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class CodeHashMismatchTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        (self.root / "research").mkdir()
        (self.root / "research" / "engine.py").write_bytes(b"x=1\n")
        self.record = self.root / "record.json"

    def write_record(self, hashes: dict) -> None:
        self.record.write_text(json.dumps({"code_hashes": hashes}), encoding="utf-8")

    def test_matching_file_reports_nothing(self):
        self.write_record({"research/engine.py": sha("x=1\n")})
        self.assertEqual(code_hash_mismatches(self.record, self.root), [])

    def test_changed_file_is_reported_by_relative_path(self):
        self.write_record({"research/engine.py": sha("x=1\n")})
        (self.root / "research" / "engine.py").write_bytes(b"x = 1\n")
        self.assertEqual(code_hash_mismatches(self.record, self.root), ["research/engine.py"])

    def test_missing_file_is_reported(self):
        self.write_record({"research/gone.py": sha("")})
        self.assertEqual(code_hash_mismatches(self.record, self.root), ["research/gone.py"])

    def test_absolute_windows_path_from_another_machine_is_resolved_by_suffix(self):
        self.write_record({r"D:\old\checkout\research\engine.py": sha("x=1\n")})
        self.assertEqual(code_hash_mismatches(self.record, self.root), [])

    def test_record_without_code_hashes_is_an_error(self):
        self.record.write_text("{}", encoding="utf-8")
        with self.assertRaises(KeyError):
            code_hash_mismatches(self.record, self.root)


REGISTERED_TAG = "registered-code"


def registered_tree() -> Path | None:
    """Export the code as registered (git tag ``registered-code``) to a temporary folder.

    The research code was later moved and reformatted, so recorded hashes are checked
    against the tagged commit, which holds the files byte for byte as they were run.
    """
    try:
        names = subprocess.run(
            ["git", "-C", str(REPO), "ls-tree", "-r", "--name-only", REGISTERED_TAG, "research"],
            capture_output=True,
            check=True,
            text=True,
        ).stdout.split()
    except (OSError, subprocess.CalledProcessError):
        return None
    root = Path(tempfile.mkdtemp())
    for name in names:
        blob = subprocess.run(
            ["git", "-C", str(REPO), "show", f"{REGISTERED_TAG}:{name}"],
            capture_output=True,
            check=True,
        ).stdout
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(blob)
    return root


def tag_available() -> bool:
    try:
        subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "--verify", "--quiet", REGISTERED_TAG],
            capture_output=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return False
    return True


@unittest.skipUnless(tag_available(), "git tag 'registered-code' not available")
class RecordedExperimentsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tree = registered_tree()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tree, ignore_errors=True)

    def test_meme_experiment_code_is_byte_identical_to_its_registration(self):
        record = (
            REPO
            / "reports"
            / "02_afml_events"
            / "meme_alternative_v1"
            / "implementation_before_fit.json"
        )
        self.assertEqual(code_hash_mismatches(record, self.tree), [])

    def test_retail_experiment_drift_is_limited_to_the_one_known_file(self):
        # run_expected_value.py was edited after retail_value_v1 was registered and
        # before version control existed. Any additional drift must fail this test.
        record = REPO / "reports" / "02_afml_events" / "retail_value_v1" / "preregistration.json"
        self.assertEqual(
            code_hash_mismatches(record, self.tree), ["research/run_expected_value.py"]
        )

    def test_event_experiment_code_matches_its_registration(self):
        record = (
            REPO / "reports" / "02_afml_events" / "afml_events_v1_run2" / "preregistration.json"
        )
        recorded = json.loads(record.read_text(encoding="utf-8"))["source_hashes"]
        alias = record.with_name("_alias.json")
        try:
            alias.write_text(json.dumps({"code_hashes": recorded}), encoding="utf-8")
            self.assertEqual(code_hash_mismatches(alias, self.tree), [])
        finally:
            alias.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
