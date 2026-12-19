"""Structured logs: one JSON object per line, UTC time, secrets never written."""

import io
import json
import logging
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

from cryptolab.logging_setup import configure_logging


def lines(stream: io.StringIO) -> list[dict]:
    return [json.loads(line) for line in stream.getvalue().splitlines()]


class JsonLogTest(unittest.TestCase):
    def tearDown(self):
        for handler in list(logging.getLogger("cryptolab").handlers):
            handler.close()
            logging.getLogger("cryptolab").removeHandler(handler)

    def test_record_is_one_json_line_with_message_level_and_extras(self):
        stream = io.StringIO()
        log = configure_logging(stream=stream)
        log.getChild("collector").info("pool observed", extra={"slot": 123, "mint": "abc"})
        (record,) = lines(stream)
        self.assertEqual(record["message"], "pool observed")
        self.assertEqual(record["level"], "INFO")
        self.assertEqual(record["logger"], "cryptolab.collector")
        self.assertEqual(record["slot"], 123)
        self.assertEqual(record["mint"], "abc")

    def test_timestamp_is_timezone_aware_utc(self):
        stream = io.StringIO()
        configure_logging(stream=stream).info("x")
        stamp = datetime.fromisoformat(lines(stream)[0]["ts"])
        self.assertEqual(stamp.utcoffset(), timedelta(0))

    def test_messages_below_the_level_are_dropped(self):
        stream = io.StringIO()
        log = configure_logging(level="WARNING", stream=stream)
        log.info("ignored")
        log.warning("kept")
        self.assertEqual([r["message"] for r in lines(stream)], ["kept"])

    def test_api_key_in_a_url_is_redacted(self):
        stream = io.StringIO()
        configure_logging(stream=stream).info("GET https://rpc.example/?api-key=SECRETVALUE123&x=1")
        self.assertNotIn("SECRETVALUE123", stream.getvalue())
        self.assertIn("api-key=***", lines(stream)[0]["message"])

    def test_registered_secret_is_redacted_in_extras_and_exceptions(self):
        stream = io.StringIO()
        log = configure_logging(stream=stream, secrets=["s3cr3t-value"])
        try:
            raise ValueError("bad header Bearer s3cr3t-value")
        except ValueError:
            log.exception("request failed", extra={"header": "Bearer s3cr3t-value"})
        self.assertNotIn("s3cr3t-value", stream.getvalue())
        record = lines(stream)[0]
        self.assertIn("ValueError", record["exc"])
        self.assertEqual(record["header"], "Bearer ***")

    def test_non_serializable_extra_does_not_break_logging(self):
        stream = io.StringIO()
        configure_logging(stream=stream).info("x", extra={"path": Path("a/b"), "obj": object()})
        self.assertEqual(lines(stream)[0]["path"], str(Path("a/b")))

    def test_reconfiguring_does_not_duplicate_lines(self):
        stream = io.StringIO()
        configure_logging(stream=io.StringIO())
        configure_logging(stream=stream).info("once")
        self.assertEqual(len(lines(stream)), 1)

    def test_log_file_receives_the_same_json_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "logs" / "cryptolab.jsonl"
            log = configure_logging(stream=io.StringIO(), log_file=path)
            log.info("to file", extra={"n": 1})
            for handler in log.handlers:
                handler.flush()
                handler.close()
            record = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual((record["message"], record["n"]), ("to file", 1))


if __name__ == "__main__":
    unittest.main()
