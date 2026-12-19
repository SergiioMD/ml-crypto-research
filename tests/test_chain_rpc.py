"""Helius JSON-RPC client: back-off, credit accounting and no key or URL in any output."""

from __future__ import annotations

import io
import logging
import unittest
import urllib.error

from cryptolab.logging_setup import configure_logging
from cryptolab.solana.chain.rpc import HeliusRpc, RpcFailure

KEY = "k3y-SECRET-0123456789abcdef"


def http_error(code: int) -> urllib.error.HTTPError:
    url = f"https://mainnet.helius-rpc.com/?api-key={KEY}"
    return urllib.error.HTTPError(url, code, f"failed {url}", {}, None)  # type: ignore[arg-type]


class FakeTransport:
    """Replays a script of responses or exceptions and records every payload."""

    def __init__(self, script):
        self.script = list(script)
        self.payloads = []

    def __call__(self, url, payload, timeout):
        self.payloads.append(payload)
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def client(script) -> tuple[HeliusRpc, FakeTransport]:
    transport = FakeTransport(script)
    return HeliusRpc(
        api_key=KEY, transport=transport, sleep=lambda _: None, min_interval=0.0
    ), transport


class RpcTests(unittest.TestCase):
    def tearDown(self) -> None:
        logger = logging.getLogger("cryptolab")
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)

    def test_returns_the_result_and_counts_credits_per_method(self) -> None:
        rpc, transport = client([{"result": {"a": 1}}, {"result": None}, {"result": {"data": []}}])
        self.assertEqual(rpc.call("getTransaction", ["sig"]), {"a": 1})
        self.assertIsNone(rpc.call("getAccountInfo", ["pool"]))
        rpc.call("getTransactionsForAddress", ["pool", {}])
        self.assertEqual(rpc.credits, 1 + 1 + 10)
        self.assertEqual(transport.payloads[0]["method"], "getTransaction")
        self.assertEqual(transport.payloads[0]["params"], ["sig"])

    def test_backs_off_on_429_and_retries(self) -> None:
        sleeps = []
        transport = FakeTransport([http_error(429), http_error(429), {"result": 7}])
        rpc = HeliusRpc(api_key=KEY, transport=transport, sleep=sleeps.append, min_interval=0.0)
        self.assertEqual(rpc.call("getTransaction", ["s"]), 7)
        self.assertEqual(rpc.rate_limited, 2)
        self.assertEqual(len([s for s in sleeps if s > 0]), 2)
        self.assertTrue(sleeps[1] > sleeps[0] > 0)

    def test_persistent_failure_raises_without_key_or_url(self) -> None:
        stream = io.StringIO()
        configure_logging(stream=stream, secrets=[KEY])
        failures = [http_error(500)] * 10 + [
            OSError(f"connection to https://mainnet.helius-rpc.com/?api-key={KEY} reset")
        ] * 10
        rpc, _ = client(failures)
        for _ in range(2):
            with self.assertRaises(RpcFailure) as caught:
                rpc.call("getTransaction", ["s"])
            error = caught.exception
            for text in (str(error), repr(error), repr(error.args)):
                self.assertNotIn(KEY, text)
                self.assertNotIn("helius-rpc.com", text)
                self.assertNotIn("api-key", text)
            self.assertIsNone(error.__cause__)
            self.assertTrue(error.__suppress_context__)
        output = stream.getvalue()
        self.assertNotIn(KEY, output)
        self.assertNotIn("helius-rpc.com", output)

    def test_rpc_error_body_is_reported_without_key(self) -> None:
        rpc, _ = client([{"error": {"code": -32602, "message": "invalid param"}}])
        with self.assertRaises(RpcFailure) as caught:
            rpc.call("getTransaction", ["s"])
        self.assertIn("-32602", str(caught.exception))
        self.assertNotIn(KEY, str(caught.exception))

    def test_repr_of_client_hides_the_key(self) -> None:
        rpc, _ = client([])
        self.assertNotIn(KEY, repr(rpc))
        self.assertNotIn(KEY, str(vars(rpc)))


if __name__ == "__main__":
    unittest.main()
