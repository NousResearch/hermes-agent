from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest


SCRIPT_PATH = (
    Path(__file__).resolve().parents[2]
    / "optional-skills"
    / "finance"
    / "stocks"
    / "scripts"
    / "stocks_client.py"
)


def load_module():
    spec = importlib.util.spec_from_file_location("stocks_skill_client", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def mod():
    return load_module()


def _chart(symbol: str, price: float) -> dict:
    return {
        "chart": {
            "result": [
                {
                    "meta": {
                        "symbol": symbol,
                        "regularMarketPrice": price,
                        "chartPreviousClose": price - 10,
                        "currency": "USD",
                    }
                }
            ],
            "error": None,
        }
    }


def _fake_yf_chart(calls):
    """Record requested tickers; return a chart for known ones, None otherwise."""

    def fake(symbol, interval="1d", range_="1d"):
        calls.append(symbol)
        if symbol in ("BTC-USD", "BTC-EUR", "ETH-USD", "SOL-USD"):
            return _chart(symbol, 1000.0)
        return None

    return fake


def test_single_crypto_symbol_prints_one_object(mod, capsys):
    with patch.object(mod, "yf_chart", _fake_yf_chart([])):
        mod.cmd_crypto(["BTC"])

    out = json.loads(capsys.readouterr().out)
    assert isinstance(out, dict)
    assert out["symbol"] == "BTC-USD"
    assert float(out["price"]) == 1000.0


def test_multiple_crypto_symbols_print_a_list(mod, capsys):
    calls: list[str] = []
    with patch.object(mod, "yf_chart", _fake_yf_chart(calls)):
        mod.cmd_crypto(["BTC", "ETH", "SOL"])

    out = json.loads(capsys.readouterr().out)
    assert isinstance(out, list)
    assert [entry["symbol"] for entry in out] == ["BTC-USD", "ETH-USD", "SOL-USD"]
    assert calls == ["BTC-USD", "ETH-USD", "SOL-USD"]


def test_vs_flag_applies_to_every_symbol(mod, capsys):
    calls: list[str] = []
    with patch.object(mod, "yf_chart", _fake_yf_chart(calls)):
        mod.cmd_crypto(["BTC"], vs="EUR")

    out = json.loads(capsys.readouterr().out)
    assert out["symbol"] == "BTC-EUR"
    assert calls == ["BTC-EUR"]


def test_failed_lookup_keeps_successful_symbols(mod, capsys):
    with patch.object(mod, "yf_chart", _fake_yf_chart([])):
        mod.cmd_crypto(["BTC", "NOPE", "ETH"])

    out = json.loads(capsys.readouterr().out)
    assert isinstance(out, list)
    assert [entry["symbol"] for entry in out] == ["BTC-USD", "NOPE-USD", "ETH-USD"]
    assert "error" in out[1]
    assert out[1]["error"] == "Failed to fetch crypto data for NOPE-USD"
    assert "price" in out[0] and "price" in out[2]


def test_cli_accepts_variadic_crypto_symbols(mod, capsys):
    with patch.object(mod, "yf_chart", _fake_yf_chart([])), patch.object(sys, "argv", ["stocks_client.py", "crypto", "BTC", "ETH"]):
        mod.main()

    out = json.loads(capsys.readouterr().out)
    assert isinstance(out, list)
    assert [entry["symbol"] for entry in out] == ["BTC-USD", "ETH-USD"]


def test_ts_to_date_uses_portable_utc(mod):
    # The skill documents a Python 3.8 floor, so ts_to_date cannot rely on the
    # 3.11-only datetime.UTC alias; the epoch must still render as a UTC date.
    assert mod.ts_to_date(0) == "1970-01-01"
