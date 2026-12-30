"""Shared test guards for v1.

Stage 4 asks a local Ollama server for coaching text. Unit tests must never
reach it (or any other network), so the socket layer is blocked for every test
unless the developer opts in explicitly with `GUITAR_COACH_ALLOW_NETWORK=1`.
"""

from __future__ import annotations

import os
import socket

import pytest

ALLOW_NETWORK_ENV = "GUITAR_COACH_ALLOW_NETWORK"


def _target(args: tuple) -> object:
    """The address argument, for either `socket.connect` or `create_connection`."""
    if len(args) > 1 and isinstance(args[1], tuple):
        return args[1]
    if args and isinstance(args[0], tuple):
        return args[0]
    return args


def _blocked(*args: object, **kwargs: object) -> None:
    raise AssertionError(
        f"tests must not make live network calls (set {ALLOW_NETWORK_ENV}=1 to allow); "
        f"attempted target: {_target(args)!r}"
    )


@pytest.fixture(autouse=True)
def _no_live_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    if os.environ.get(ALLOW_NETWORK_ENV) == "1":
        return
    monkeypatch.setattr(socket, "create_connection", _blocked)
    monkeypatch.setattr(socket.socket, "connect", _blocked)
