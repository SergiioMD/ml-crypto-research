"""Base58 and little-endian Borsh reading for Solana account and instruction data."""

from __future__ import annotations

_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
_INDEX = {char: number for number, char in enumerate(_ALPHABET)}


def b58encode(data: bytes) -> str:
    """Bitcoin-alphabet base58 of ``data`` (leading zero bytes become ``1``)."""
    number = int.from_bytes(data, "big")
    text = ""
    while number:
        number, rest = divmod(number, 58)
        text = _ALPHABET[rest] + text
    return "1" * (len(data) - len(data.lstrip(b"\0"))) + text


def b58decode(text: str) -> bytes:
    """Inverse of :func:`b58encode`."""
    number = 0
    for char in text:
        number = number * 58 + _INDEX[char]
    body = number.to_bytes((number.bit_length() + 7) // 8, "big")
    return b"\0" * (len(text) - len(text.lstrip("1"))) + body


class Reader:
    """Little-endian Borsh reader.

    Reading past the end yields zeros (programs append fields over time, so older data is
    shorter); :attr:`overrun` tells whether any read went past the end.
    """

    def __init__(self, data: bytes, offset: int = 0) -> None:
        self.data, self.offset = data, offset

    @property
    def overrun(self) -> bool:
        return self.offset > len(self.data)

    def _take(self, size: int) -> bytes:
        chunk = self.data[self.offset : self.offset + size]
        self.offset += size
        return chunk.ljust(size, b"\0")

    def uint(self, size: int) -> int:
        return int.from_bytes(self._take(size), "little")

    def int(self, size: int) -> int:
        return int.from_bytes(self._take(size), "little", signed=True)

    def bool(self) -> bool:
        return bool(self.uint(1))

    def key(self) -> str:
        return b58encode(self._take(32))

    def string(self) -> str:
        return self._take(self.uint(4)).decode()
