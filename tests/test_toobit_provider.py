import sys
from types import SimpleNamespace

import pytest

from core.data import SUPPORTED_PUBLIC_EXCHANGES, _public_exchange


def test_toobit_is_listed_as_public_provider():
    assert SUPPORTED_PUBLIC_EXCHANGES["toobit"] == "Toobit"


def test_toobit_public_client_uses_ccxt_and_no_credentials(monkeypatch):
    captured = {}

    class FakeToobit:
        def __init__(self, config):
            captured.update(config)

    monkeypatch.setitem(sys.modules, "ccxt", SimpleNamespace(toobit=FakeToobit))
    client = _public_exchange("toobit", "future")

    assert isinstance(client, FakeToobit)
    assert captured["enableRateLimit"] is True
    assert captured["options"]["defaultType"] == "swap"
    assert "apiKey" not in captured and "secret" not in captured


def test_unsupported_exchange_still_rejected():
    with pytest.raises(ValueError):
        _public_exchange("binance", "spot")
