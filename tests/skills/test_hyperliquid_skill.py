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
    / "blockchain"
    / "hyperliquid"
    / "scripts"
    / "hyperliquid_client.py"
)


def load_module():
    spec = importlib.util.spec_from_file_location("hyperliquid_skill", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_normalize_perp_markets_extracts_change_and_volume():
    mod = load_module()

    payload = [
        {
            "universe": [
                {"name": "BTC", "szDecimals": 5, "maxLeverage": 50},
                {"name": "ETH", "szDecimals": 4, "maxLeverage": 25, "isDelisted": True},
            ]
        },
        [
            {
                "markPx": "100000",
                "prevDayPx": "95000",
                "funding": "0.0001",
                "openInterest": "123456789",
                "dayNtlVlm": "999999999",
            },
            {
                "markPx": "2500",
                "prevDayPx": "2600",
                "funding": "-0.0002",
                "openInterest": "20000000",
                "dayNtlVlm": "11111111",
            },
        ],
    ]

    rows = mod._normalize_perp_markets(payload)

    assert len(rows) == 2
    assert rows[0]["coin"] == "BTC"
    assert round(rows[0]["change_pct"], 2) == 5.26
    assert rows[0]["day_ntl_vlm"] == "999999999"
    assert rows[1]["is_delisted"] is True




def test_main_markets_json_prints_normalized_payload(capsys):
    mod = load_module()

    payload = [
        {"universe": [{"name": "BTC", "szDecimals": 5, "maxLeverage": 50}]},
        [{"markPx": "101000", "prevDayPx": "100000", "dayNtlVlm": "10"}],
    ]

    with patch.object(mod, "_post_info", return_value=payload):
        exit_code = mod.main(["markets", "--limit", "1", "--json"])

    stdout = capsys.readouterr().out
    rendered = json.loads(stdout)

    assert exit_code == 0
    assert rendered["count"] == 1
    assert rendered["markets"][0]["coin"] == "BTC"
    assert round(rendered["markets"][0]["change_pct"], 2) == 1.0














def test_env_lookup_reads_hermes_dotenv(tmp_path, monkeypatch):
    mod = load_module()
    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir(parents=True)
    (hermes_home / ".env").write_text(
        "HYPERLIQUID_USER_ADDRESS=0xdotenv123\nHYPERLIQUID_API_URL=https://api.hyperliquid-testnet.xyz\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.delenv("HYPERLIQUID_USER_ADDRESS", raising=False)
    monkeypatch.delenv("HYPERLIQUID_API_URL", raising=False)

    assert mod._env_lookup("HYPERLIQUID_USER_ADDRESS") == "0xdotenv123"
    assert mod._resolve_user("") == "0xdotenv123"
    assert mod._info_url() == "https://api.hyperliquid-testnet.xyz/info"


def test_env_lookup_reads_a_value_hermes_wrote_in_single_quotes(tmp_path, monkeypatch):
    from hermes_cli.config import save_env_value

    mod = load_module()
    url = "https://hl.example/info?key=a1&net=main"
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    save_env_value("HYPERLIQUID_API_URL", url)
    monkeypatch.delenv("HYPERLIQUID_API_URL")

    assert mod._env_lookup("HYPERLIQUID_API_URL") == url


def test_user_dotenv_overrides_project_dotenv(tmp_path, monkeypatch):
    mod = load_module()
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    (project_dir / ".env").write_text("HYPERLIQUID_USER_ADDRESS=0xproject\n", encoding="utf-8")

    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    (hermes_home / ".env").write_text("HYPERLIQUID_USER_ADDRESS=0xuserhome\n", encoding="utf-8")

    monkeypatch.chdir(project_dir)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.delenv("HYPERLIQUID_USER_ADDRESS", raising=False)

    assert mod._env_lookup("HYPERLIQUID_USER_ADDRESS") == "0xuserhome"


def test_main_delegations_json_surfaces_staked_hype(monkeypatch, capsys):
    mod = load_module()
    monkeypatch.setenv("HYPERLIQUID_USER_ADDRESS", "0xstaker")

    summary = {
        "delegated": "423.32",
        "undelegated": "1.5",
        "totalPendingWithdrawal": "10",
        "nPendingWithdrawals": 2,
    }

    with patch.object(mod, "_post_info", return_value=summary) as mock_post:
        exit_code = mod.main(["delegations", "--json"])

    stdout = capsys.readouterr().out
    rendered = json.loads(stdout)

    assert exit_code == 0
    assert mock_post.call_args[0][0] == {"type": "delegatorSummary", "user": "0xstaker"}
    assert rendered == {
        "user": "0xstaker",
        "delegated": "423.32",
        "undelegated": "1.5",
        "total_pending_withdrawal": "10",
        "n_pending_withdrawals": 2,
    }


def test_main_delegations_default_render_includes_staked(monkeypatch, capsys):
    monkeypatch.setenv("HYPERLIQUID_USER_ADDRESS", "0xdefault")
    mod = load_module()

    summary = {
        "delegated": "423.32",
        "undelegated": "0",
        "totalPendingWithdrawal": "0",
        "nPendingWithdrawals": 0,
    }

    with patch.object(mod, "_post_info", return_value=summary):
        exit_code = mod.main(["delegations", "0xabc"])

    stdout = capsys.readouterr().out

    assert exit_code == 0
    assert "User: 0xabc" in stdout
    assert "Delegated (staked):" in stdout
    assert "423.32" in stdout
    assert "Undelegated (available):" in stdout
    assert "Pending withdrawal:" in stdout
    assert "Pending withdrawals count:" in stdout


_ZERO_SUMMARY = {
    "delegated": "0.0",
    "undelegated": "0.0",
    "totalPendingWithdrawal": "0.0",
    "nPendingWithdrawals": 0,
}


@pytest.mark.parametrize(("pending", "count"), [("0.0", 0), ("0.00000005", 5)])
def test_main_delegations_zero_stake_keeps_withdrawal_status(pending, count, capsys):
    mod = load_module()
    summary = {**_ZERO_SUMMARY, "totalPendingWithdrawal": pending, "nPendingWithdrawals": count}

    with patch.object(mod, "_post_info", return_value=summary):
        assert mod.main(["delegations", "0xabc", "--json"]) == 0

    captured = capsys.readouterr()
    assert captured.err == ""
    assert json.loads(captured.out) == {
        "user": "0xabc",
        "delegated": "0.0",
        "undelegated": "0.0",
        "total_pending_withdrawal": pending,
        "n_pending_withdrawals": count,
    }


@pytest.mark.parametrize("flags", [[], ["--json"]])
@pytest.mark.parametrize(
    "summary",
    [
        None,
        [],
        {},
        {"error": "unavailable"},
        {"delegated": "0", "undelegated": "0", "nPendingWithdrawals": 0},
        {**_ZERO_SUMMARY, "delegated": None},
        {**_ZERO_SUMMARY, "delegated": ""},
        {**_ZERO_SUMMARY, "delegated": "NaN"},
        {**_ZERO_SUMMARY, "undelegated": "-1"},
        {**_ZERO_SUMMARY, "undelegated": True},
        {**_ZERO_SUMMARY, "totalPendingWithdrawal": "not a balance"},
        {**_ZERO_SUMMARY, "totalPendingWithdrawal": "9" * 309},
        {**_ZERO_SUMMARY, "nPendingWithdrawals": False},
        {**_ZERO_SUMMARY, "nPendingWithdrawals": "0"},
        {**_ZERO_SUMMARY, "nPendingWithdrawals": -1},
        {**_ZERO_SUMMARY, "nPendingWithdrawals": 6},
    ],
)
def test_main_delegations_rejects_invalid_summary(summary, flags, capsys):
    mod = load_module()
    with patch.object(mod, "_post_info", return_value=summary):
        with pytest.raises(SystemExit, match="Invalid Hyperliquid delegatorSummary") as error:
            mod.main(["delegations", "0xabc", *flags])

    assert "0xabc" not in str(error.value)
    assert capsys.readouterr().out == ""
