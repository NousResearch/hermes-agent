"""Regression tests for instrument identity in Yahoo Finance charts."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest


@pytest.fixture
def stocks_client():
    root = Path(__file__).resolve().parents[2]
    script = root / "optional-skills/finance/stocks/scripts/stocks_client.py"
    spec = importlib.util.spec_from_file_location("stocks_client", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(params=["quote", "history", "compare", "crypto"])
def chart_command(request, stocks_client, monkeypatch, capsys):
    command = request.param
    requested = "BTC-USD" if command == "crypto" else "VOD"
    args = [command, "btc" if command == "crypto" else "vod"]
    if command == "compare":
        args.append("AAPL")
    monkeypatch.setattr(sys, "argv", ["stocks_client", *args])
    summary = {"quoteSummary": {"result": [{"price": {"marketCap": {"raw": 1_000_000}}}]}}
    monkeypatch.setattr(stocks_client, "yf_quote_summary", lambda _symbol: summary)
    monkeypatch.delenv("ALPHA_VANTAGE_KEY", raising=False)

    def run(returned):
        def chart(symbol, **_kwargs):
            meta = {"currency": "USD", "regularMarketPrice": 12.34}
            provider_symbol = returned if symbol == requested else symbol
            if provider_symbol is not None:
                meta["symbol"] = provider_symbol
            row = {
                "meta": meta,
                "timestamp": [1_704_067_200],
                "indicators": {"quote": [{"close": [12.34]}]},
            }
            return {"chart": {"result": [row]}}

        monkeypatch.setattr(stocks_client, "yf_chart", chart)
        stocks_client.main()
        output = json.loads(capsys.readouterr().out)
        if command == "compare":
            first, second = output["comparison"]
            assert second["symbol"] == "AAPL" and second["price"] == "12.34"
            return first
        return output

    return command, requested, run


@pytest.mark.parametrize(
    "returned", ["VOD.L", None, "", 123], ids=["different-listing", "missing", "empty", "malformed"]
)
def test_chart_rejects_unverified_symbol(chart_command, returned):
    _command, requested, run = chart_command
    result = run(returned)
    assert result["symbol"] == requested
    assert "symbol" in result["error"]
    assert result.get("price") is None
    assert result.get("market_cap") is None
    assert "history" not in result


def test_chart_accepts_matching_symbol_case_insensitively(chart_command):
    command, requested, run = chart_command
    result = run(requested.lower())
    assert result["symbol"] == requested
    assert "error" not in result
    if command == "history":
        assert result["history"][0]["close"] == 12.34
    else:
        assert result["price"] == "12.34"
