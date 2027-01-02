"""Offline balance reports for the optional EVM skill."""

import importlib.util
import io
import json
from email.message import Message
from pathlib import Path
from unittest.mock import Mock
from urllib.error import HTTPError

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "optional-skills/blockchain/evm/scripts/evm_client.py"
)
ADDRESS = "0x" + "12" * 20
TOKENS = {"AAA": "0x" + "aa" * 20, "BBB": "0x" + "bb" * 20}
ERROR = {"code": -32000, "message": "provider unavailable"}


def result(value, request_id=1):
    return {"jsonrpc": "2.0", "id": request_id, "result": value}


def word(value):
    return f"0x{value:064x}"


@pytest.fixture
def evm(monkeypatch):
    spec = importlib.util.spec_from_file_location("evm_client", SCRIPT)
    assert spec is not None and spec.loader is not None
    client = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(client)
    monkeypatch.delenv("EVM_RPC_URL", raising=False)
    monkeypatch.setattr(client, "CHAINS", {"ethereum": client.CHAINS["ethereum"]})
    monkeypatch.setattr(client, "KNOWN_TOKENS", {"ethereum": TOKENS})
    monkeypatch.setattr(client, "get_native_price", Mock(return_value=2500))
    monkeypatch.setattr(client, "cg_price_by_contract", Mock(return_value=2))
    monkeypatch.setattr(client, "cg_price_by_id", Mock(return_value=2))
    return client


def wallet(evm, capsys, *responses, options=()):
    evm._http_post = Mock(side_effect=responses)
    evm.cmd_wallet(evm.build_parser().parse_args(["wallet", ADDRESS, *options]))
    return json.loads(capsys.readouterr().out)


@pytest.mark.parametrize(
    "batch",
    [
        [{"id": 0, "error": ERROR}, result(None)],
        {"error": ERROR, "id": None},
        [result("0x", 0), result("0xZZ")],
        [result(word(1), 0), result(word(0), 0), result(word(2), 0), None],
        [],
        RuntimeError("transport failed"),
    ],
)
def test_failed_token_scan_is_not_an_empty_portfolio(evm, capsys, batch):
    report = wallet(evm, capsys, result(hex(10**18)), batch)
    assert report["native_value_usd"] == 2500
    assert report["erc20_tokens"] == []
    assert report["portfolio_total_usd"] is None
    assert report["partial"] is True
    assert report["failed_queries"] == ["AAA.balanceOf", "BBB.balanceOf"]


def test_wallet_distinguishes_missing_reply_from_zero(evm, capsys):
    positive = result(word(1_500_000))
    complete = wallet(
        evm, capsys, result("0x0"), [positive, result(word(0), 0)], result(word(6))
    )
    assert complete["native_balance"] == 0
    assert complete["portfolio_total_usd"] == 3
    assert not complete.get("partial")
    assert [(t["symbol"], t["balance"]) for t in complete["erc20_tokens"]] == [
        ("BBB", 1.5)
    ]

    partial = wallet(evm, capsys, result("0x0"), [positive], result(word(6)))
    assert partial["erc20_tokens"] == complete["erc20_tokens"]
    assert partial["portfolio_total_usd"] is None
    assert partial["failed_queries"] == ["AAA.balanceOf"]


@pytest.mark.parametrize("native", [result(None), {"id": 1, "error": ERROR}])
def test_missing_native_and_decimals_keep_known_balances(evm, capsys, native):
    report = wallet(
        evm,
        capsys,
        native,
        [result(word(42), 0), result(word(2))],
        {"id": 1, "error": ERROR},
        result(word(0)),
        options=["--no-prices"],
    )
    assert report["native_balance"] is None
    assert report["failed_queries"] == ["native_balance", "AAA.decimals"]
    first, second = report["erc20_tokens"]
    assert first["balance"] is None
    assert first["raw_balance"] == "42"
    assert second["balance"] == 2
    assert report["portfolio_total_usd"] is None
    evm.get_native_price.assert_not_called()
    evm.cg_price_by_contract.assert_not_called()


def test_multichain_does_not_total_incomplete_chains(evm, capsys):
    evm._http_post = Mock(
        side_effect=[
            result(hex(10**18)),
            {"id": 1, "error": ERROR},
            result(word(2)),
            result(word(0)),
        ]
    )
    evm.cmd_multichain(evm.build_parser().parse_args(["multichain", ADDRESS]))
    report = json.loads(capsys.readouterr().out)
    chain = report["chains"]["ethereum"]
    assert chain["native_value_usd"] == 2500
    assert chain["tokens"] == [{"symbol": "BBB", "balance": 2, "value_usd": 4}]
    assert chain["failed_queries"] == ["AAA.balanceOf"]
    assert chain["total_usd"] is None
    assert report["partial"] is True
    assert report["grand_total_usd"] is None


@pytest.fixture(params=["timeout", "gateway_timeout"])
def rpc_outage(request):
    def fail():
        if request.param == "gateway_timeout":
            raise HTTPError(
                "https://rpc.invalid", 504, "Gateway Timeout", Message(), io.BytesIO()
            )
        raise TimeoutError

    return fail


@pytest.mark.parametrize("replies", [[], [hex(10**18)], [hex(10**18), word(42)]])
def test_multichain_stops_on_rpc_outage(evm, monkeypatch, capsys, replies, rpc_outage):
    successful = iter(replies)
    timed_out = set()

    def urlopen(request, timeout):
        value = next(successful, None)
        if value is None:
            timed_out.add(request.data)
            rpc_outage()
        return io.BytesIO(json.dumps(result(value)).encode())

    monkeypatch.setattr(evm.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(evm, "time", Mock())
    evm.cmd_multichain(evm.build_parser().parse_args(["multichain", ADDRESS]))
    report = json.loads(capsys.readouterr().out)
    chain = report["chains"]["ethereum"]
    # Once one request has exhausted its retries, don't retry every remaining token.
    assert len(timed_out) == 1
    assert report["grand_total_usd"] is None
    if not replies:
        assert "error" in chain
    else:
        assert chain["native_balance"] == 1
        assert "BBB.balanceOf" in chain["failed_queries"]
        if len(replies) == 2:
            assert chain["tokens"][0]["raw_balance"] == "42"


def test_wallet_stops_sending_batches_on_rpc_outage(
    evm, monkeypatch, capsys, rpc_outage
):
    evm.KNOWN_TOKENS["ethereum"] = {f"T{i}": f"0x{i:040x}" for i in range(21)}
    timed_out = set()

    def urlopen(request, timeout):
        payload = json.loads(request.data)
        if isinstance(payload, dict) and payload["method"] == "eth_getBalance":
            return io.BytesIO(json.dumps(result(hex(10**18))).encode())
        if isinstance(payload, list) and payload[0]["id"] == 0:
            replies = [
                result(word(42 if item["id"] == 0 else 0), item["id"])
                for item in payload
            ]
            return io.BytesIO(json.dumps(replies).encode())
        timed_out.add(request.data)
        rpc_outage()

    monkeypatch.setattr(evm.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(evm, "time", Mock())
    evm.cmd_wallet(evm.build_parser().parse_args(["wallet", ADDRESS, "--limit", "21"]))
    report = json.loads(capsys.readouterr().out)
    assert len(timed_out) == 1
    assert report["native_balance"] == 1
    assert report["erc20_tokens"][0]["raw_balance"] == "42"
    assert report["failed_queries"] == ["T0.decimals"] + [
        f"T{i}.balanceOf" for i in range(10, 21)
    ]
    assert report["portfolio_total_usd"] is None


def test_transport_failure_preserves_earlier_batch(evm, capsys):
    evm.KNOWN_TOKENS["ethereum"] = {f"T{i}": f"0x{i:040x}" for i in range(11)}
    first = [result(word(1 if i == 0 else 0), i) for i in range(10)]
    report = wallet(
        evm, capsys, result("0x0"), first, RuntimeError("timeout"), result(word(0))
    )
    assert report["erc20_tokens"][0]["balance"] == 1
    assert report["failed_queries"] == ["T10.balanceOf"]
    assert report["portfolio_total_usd"] is None


@pytest.mark.parametrize(
    "price",
    [None, "2.00", False, -1, float("nan"), float("inf"), pytest.param(10**400, id="overflow")],
)
def test_unpriced_holding_is_not_valued_at_zero(evm, capsys, price):
    evm.cg_price_by_contract.return_value = price
    report = wallet(
        evm,
        capsys,
        result(hex(10**18)),
        [result(word(1), 0), result(word(0))],
        result(word(0)),
    )
    assert report["native_value_usd"] == 2500
    assert report["erc20_tokens"][0]["balance"] == 1
    assert report["erc20_tokens"][0]["price_usd"] is None
    assert report["erc20_tokens"][0]["value_usd"] is None
    assert report["partial"] is True
    assert report["failed_queries"] == ["AAA.price_usd"]
    assert report["portfolio_total_usd"] is None


@pytest.mark.parametrize("quote", [0, 2.5])
def test_wallet_invalid_price_by_id_uses_contract_quote(evm, capsys, monkeypatch, quote):
    monkeypatch.setitem(evm.COINGECKO_IDS, "AAA", "aaa")
    evm.cg_price_by_id.return_value = "2.00"
    evm.cg_price_by_contract.return_value = quote
    evm.get_native_price.return_value = False
    report = wallet(
        evm,
        capsys,
        result(hex(10**18)),
        [result(word(1), 0), result(word(0))],
        result(word(0)),
    )
    assert report["native_balance"] == 1
    assert report["native_price_usd"] is None
    assert report["erc20_tokens"][0]["value_usd"] == quote
    assert report["failed_queries"] == ["native_price_usd"]
    assert report["portfolio_total_usd"] is None


def test_multichain_invalid_prices_keep_balances(evm, capsys):
    evm.get_native_price.return_value = float("nan")
    evm.cg_price_by_contract.return_value = "2.00"
    evm._http_post = Mock(
        side_effect=[result(hex(10**18)), result(word(1)), result(word(0)), result(word(0))]
    )
    evm.cmd_multichain(evm.build_parser().parse_args(["multichain", ADDRESS]))
    report = json.loads(capsys.readouterr().out)
    chain = report["chains"]["ethereum"]
    assert chain["native_balance"] == 1
    assert chain["native_price_usd"] is None
    assert chain["tokens"] == [{"symbol": "AAA", "balance": 1, "value_usd": None}]
    assert chain["failed_queries"] == ["native_price_usd", "AAA.price_usd"]
    assert chain["total_usd"] is None
    assert report["grand_total_usd"] is None


def test_no_usable_balance_is_a_command_error(evm, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["evm_client", "wallet", ADDRESS])
    evm._http_post = Mock(side_effect=[result(None), []])
    with pytest.raises(SystemExit) as exc:
        evm.main()
    assert exc.value.code == 1
    assert "balance" in json.loads(capsys.readouterr().out)["error"].lower()
