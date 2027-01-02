"""Computer-use app blocklist: deterministic denial at the tool boundary, before approval.

The built-in sensitive list denies BOTH the explicit ``app=`` path and the sticky-target path, token
matching never over-blocks lookalike names, and the config knobs all take effect.
"""
import contextlib
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tools.computer_use import app_blocklist, tool
from tools.computer_use.cua_backend import CuaDriverBackend
from tools.computer_use.tool import _dispatch, _reject_unsafe, _send_step


@pytest.fixture
def cu_config(monkeypatch):
    """Point the blocklist at a controlled computer_use config block."""
    def set_cfg(**cfg):
        monkeypatch.setattr(app_blocklist, "_cfg", lambda: cfg)
        return cfg
    return set_cfg


def test_sensitive_default_blocks_both_paths_without_overblocking(cu_config):
    cu_config()  # empty config: built-in sensitive list active by default
    # Explicit app= target denied before approval, structured code, and capture is covered too.
    for action, args in (("capture", {"app": "Ledger Live"}), ("type", {"text": "x", "app": "1Password"})):
        out = json.loads(_reject_unsafe(action, args))
        assert out["code"] == "app_blocked"
    # Sticky-target path: input to a blocklisted current target is denied even without app=.
    backend = SimpleNamespace(_last_app="Robinhood")
    out = json.loads(_dispatch(backend, "type", {"text": "sell everything"}))
    assert out["code"] == "app_blocked" and "Robinhood" in out["error"]
    # Pointer gestures in run_steps/program skip _dispatch; they are refused on the same target.
    out = json.loads(_send_step(backend, {"action": "move", "coordinate": [1, 1]}, lambda: None, None, False))
    assert out["code"] == "app_blocked"
    # Token matching never over-blocks lookalikes or unrelated apps; unknown target fails open.
    for name in ("GitKraken", "kate", "Ledger of Accounts.xlsx - LibreOffice", ""):
        assert app_blocklist.blocked_app_match(name) is None, name
    assert _reject_unsafe("click", {"element": 1}) is None  # no app= → no explicit-path denial


@pytest.mark.parametrize("name", ["KeePass2", "LedgerLive", "Ledger Wallet", "Trader Workstation", "Passwords"])
def test_builtin_list_covers_real_app_names(cu_config, name):
    cu_config()
    assert app_blocklist.blocked_app_match(name)


def test_non_latin_names_can_be_blocked(cu_config):
    cu_config(blocked_apps=["招商银行", "Cr\u00e9dit"])
    assert app_blocklist.blocked_app_match("招商银行") == "招商银行"
    assert app_blocklist.blocked_app_match("Cre\u0301dit Mutuel")  # decomposed
    assert app_blocklist.blocked_app_match("微信") is None


def test_plain_string_is_a_list_of_one(cu_config):
    cu_config(blocked_apps="My Bank", unblocked_apps="kraken")
    assert app_blocklist.blocked_app_match("My Bank") == "My Bank"
    assert app_blocklist.blocked_app_match("Kraken") is None


def test_config_knobs_extend_exempt_and_disable(cu_config):
    # blocked_apps extends; matching is case/punctuation-insensitive token sequence.
    cu_config(blocked_apps=["My Bank"])
    assert app_blocklist.blocked_app_match("my-bank Desktop") == "My Bank"
    assert app_blocklist.blocked_app_match("MyBankHelper") is None  # one token ≠ two-token pattern
    # unblocked_apps exempts a built-in pattern (false-positive valve) but not the others.
    cu_config(unblocked_apps=["kraken"])
    assert app_blocklist.blocked_app_match("Kraken Pro") is None
    assert app_blocklist.blocked_app_match("Coinbase") == "coinbase"
    # block_sensitive_apps=False disables the built-in list; explicit blocked_apps still applies.
    cu_config(block_sensitive_apps=False, blocked_apps=["coinbase"])
    assert app_blocklist.blocked_app_match("Robinhood") is None
    assert app_blocklist.blocked_app_match("Coinbase") == "coinbase"


_WINDOWS = [{"app_name": "1Password", "pid": 200, "window_id": 20, "title": "Personal Vault", "z_index": 3},
            {"app_name": "", "pid": 300, "window_id": 30, "title": "Vault", "z_index": 2},
            {"app_name": "Notes", "pid": 100, "window_id": 10, "title": "Draft", "z_index": 1}]
_APPS = [{"name": "1Password", "bundle_id": "com.agilebits.onepassword7", "pid": 200},
         {"name": "Bitwarden", "pid": 300}, {"name": "Notes", "pid": 100}]


@pytest.fixture
def driver(cu_config):
    cu_config()
    backend = CuaDriverBackend()
    backend._session = MagicMock()
    listing = {"windows": _WINDOWS, "apps": _APPS}

    def call_tool(name, args, **_):
        key = {"list_windows": "windows", "list_apps": "apps"}.get(name)
        return {"data": "", "images": [], "isError": False,
                "structuredContent": {key: listing[key]} if key else {"elements": []}}
    backend._session.call_tool.side_effect = call_tool
    backend.listing = listing
    return backend


def _calls(backend):
    return {call.args[0] for call in backend._session.call_tool.call_args_list}


@pytest.mark.parametrize("select", [
    lambda b: b.capture(app="1Pass"),
    lambda b: b.capture(app="com.agilebits.onepassword7"),
    lambda b: b.capture(),  # in front
    lambda b: b.capture(pid=200, window_id=20),
    lambda b: b.capture(pid=200, window_id=20, app="Notes"),
    lambda b: b.capture(pid=300, window_id=30),  # nameless X11 row, named by list_apps
    lambda b: b.capture(app="Vault"),
    lambda b: b.focus_app("1Pass", raise_window=True),
    lambda b: b.bring_to_front(pid=200, window_id=20),
    lambda b: b.read_ax(pid=200, window_id=20),
])
def test_resolved_window_is_checked_before_it_is_read_raised_or_armed(driver, select):
    driver.capture(app="Notes")
    driver._session.call_tool.reset_mock()
    with pytest.raises(app_blocklist.AppBlocked) as refused:
        select(driver)
    assert json.loads(str(refused.value))["code"] == "app_blocked"
    assert _calls(driver) <= {"list_windows", "list_apps"}
    assert driver._last_target is None  # nothing armed, the earlier target included


def test_exact_capture_of_other_windows_still_works(driver):
    driver.capture(pid=100, window_id=10)
    assert driver._last_target == {"pid": 100, "window_id": 10}
    driver._session.call_tool.reset_mock()
    driver.capture(pid=100, window_id=10)  # already identified: no second discovery
    assert _calls(driver).isdisjoint({"list_windows", "list_apps"})
    driver.listing.update(windows=[], apps=[])  # discovery down
    driver.capture(pid=400, window_id=40, app="Kate")
    assert driver._last_target == {"pid": 400, "window_id": 40}


def test_failed_lookup_is_retried_on_the_next_exact_capture(driver):
    driver.listing.update(windows=[], apps=[])  # discovery down
    driver.capture(pid=200, window_id=20)
    driver.listing.update(windows=_WINDOWS, apps=_APPS)
    with pytest.raises(app_blocklist.AppBlocked):
        driver.capture(pid=200, window_id=20)


def test_refusal_reaches_the_agent_as_app_blocked(driver, monkeypatch):
    monkeypatch.setattr(tool, "_backend_for_call", lambda *a, **k: contextlib.nullcontext(driver))
    out = json.loads(tool.handle_computer_use({"action": "capture", "pid": 200, "window_id": 20}))
    assert out["code"] == "app_blocked"
