"""Helius JSON-RPC client with rate limiting, back-off and credit accounting.

Read-only. The API key travels in the request URL, so neither the URL nor any exception
that might quote it ever leaves this module: failures are re-raised as :class:`RpcFailure`
with only the method, the HTTP status or the exception type, and ``from None``.
"""

from __future__ import annotations

import json
import random
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable
from typing import Any

from cryptolab.config import require_secret

HELIUS_HOST = "https://mainnet.helius-rpc.com/"
USER_AGENT = "research-client/1.0 (read-only; no trading)"
# Credits per request (Helius pricing measured in Phase 2a).
CREDITS = {
    "getTransactionsForAddress": 10,
    "getTransaction": 1,
    "getAccountInfo": 1,
    "getMultipleAccounts": 1,
}

Transport = Callable[[str, dict[str, Any], float], dict[str, Any]]


class RpcFailure(Exception):
    """A request failed persistently. The message never contains the URL or the key."""


class _Retryable(Exception):
    def __init__(self, reason: str, rate_limited: bool = False) -> None:
        super().__init__(reason)
        self.reason, self.rate_limited = reason, rate_limited


def urllib_transport(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    """POST ``payload`` as JSON and return the decoded body."""
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "User-Agent": USER_AGENT},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


class HeliusRpc:
    """One request at a time, at most one every ``min_interval`` seconds.

    HTTP 429 is retried with growing waits up to ``max_rate_limited`` times; network errors
    and HTTP 5xx up to ``max_errors`` times. Every request sent is counted in ``credits``
    (conservative: rate-limited attempts are counted too).
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        transport: Transport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        min_interval: float = 0.12,
        timeout: float = 90.0,
        max_rate_limited: int = 12,
        max_errors: int = 4,
    ) -> None:
        key = api_key if api_key is not None else require_secret("HELIUS_API_KEY")
        # A closure keeps the key out of ``vars(self)`` and out of any repr.
        self._url: Callable[[], str] = lambda: f"{HELIUS_HOST}?api-key={key}"
        self.secret_values: Callable[[], list[str]] = lambda: [key]
        self._transport = transport or urllib_transport
        self._sleep = sleep
        self._min_interval = min_interval
        self._timeout = timeout
        self._max_rate_limited = max_rate_limited
        self._max_errors = max_errors
        self._last = 0.0
        self.calls: Counter[str] = Counter()
        self.rate_limited = 0

    def __repr__(self) -> str:
        return f"HeliusRpc(calls={dict(self.calls)}, credits={self.credits})"

    @property
    def credits(self) -> int:
        """Credits of every request sent so far."""
        return sum(CREDITS.get(method, 1) * count for method, count in self.calls.items())

    def _send(self, method: str, payload: dict[str, Any]) -> dict[str, Any]:
        wait = self._min_interval - (time.monotonic() - self._last)
        if wait > 0:
            self._sleep(wait)
        self._last = time.monotonic()
        self.calls[method] += 1
        try:
            return self._transport(self._url(), payload, self._timeout)
        except urllib.error.HTTPError as error:
            code = error.code
            if code == 429:
                raise _Retryable("HTTP 429", rate_limited=True) from None
            if code >= 500:
                raise _Retryable(f"HTTP {code}") from None
            raise RpcFailure(f"{method}: HTTP {code}") from None
        except (urllib.error.URLError, OSError, TimeoutError, ValueError) as error:
            raise _Retryable(type(error).__name__) from None

    def call(self, method: str, params: list[Any]) -> Any:
        """Return ``result`` of the call or raise :class:`RpcFailure`."""
        payload = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
        limited = errors = 0
        while True:
            try:
                body = self._send(method, payload)
                break
            except _Retryable as retry:
                if retry.rate_limited:
                    limited += 1
                    self.rate_limited += 1
                    if limited > self._max_rate_limited:
                        raise RpcFailure(f"{method}: rate limited {limited} times") from None
                    self._sleep(min(30.0, 1.5 * limited) + random.random() * 0.5)
                else:
                    errors += 1
                    if errors > self._max_errors:
                        raise RpcFailure(
                            f"{method}: {retry.reason} after {errors} attempts"
                        ) from None
                    self._sleep(2.0 * errors)
        if not isinstance(body, dict):
            raise RpcFailure(f"{method}: unexpected response type")
        if "error" in body:
            text = json.dumps(body["error"])[:300]
            for secret in self.secret_values():
                text = text.replace(secret, "***")
            raise RpcFailure(f"{method}: RPC error {text}")
        return body.get("result")
