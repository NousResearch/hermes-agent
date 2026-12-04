from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import psutil
import pytest

from hermes_cli.mcp_config import _replace_mcp_servers
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tests.tools.mcp_conformance.fake_http_server import RunningHttpMcpServer
from tests.waiting import wait_until
from tools.mcp.costs import bind_run, unbind_run
from tools.mcp.discovery import (
    get_mcp_status,
    get_registered_mcp_server_names,
    reconcile_mcp_servers_with_config,
    register_mcp_servers,
)
from tools.mcp.runtime import shutdown_mcp_servers
from tools.mcp.auth import (
    HermesTokenStorage,
    RefreshFenceTimeout,
    acquire_refresh_fence,
    release_refresh_fence,
    remove_oauth_tokens,
    suppress_interactive_oauth,
)
from tools.registry import registry

_STDIO_SCRIPT = str(Path(__file__).with_name("fake_stdio_server.py").resolve())


def _stdio_config(*, env: dict[str, str] | None = None, **extra: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "command": sys.executable,
        "args": [_STDIO_SCRIPT],
        "env": env or {},
    }
    cfg.update(extra)
    return cfg


def _pid_alive(pid: int) -> bool:
    return bool(psutil.pid_exists(pid))


def _extract_int_pid(raw: str) -> int:
    text = raw.strip()
    if text.startswith("{"):
        payload = json.loads(text)
        text = str(payload.get("result", payload.get("content", text))).strip()
    return int(text)


@pytest.fixture(autouse=True)
def _clean_mcp_servers():
    try:
        yield
    finally:
        shutdown_mcp_servers()


def test_stdio_discover_call_structured_and_clean_reap(tmp_path: Path):
    ledger = tmp_path / "mutations.json"
    register_mcp_servers({"demo": _stdio_config(env={"FAKE_MCP_LEDGER_PATH": str(ledger)})})

    assert "demo" in get_registered_mcp_server_names()

    child_pid = _extract_int_pid(registry.dispatch("mcp__demo__pid", {}))
    assert _pid_alive(child_pid)

    echoed = registry.dispatch("mcp__demo__echo", {"text": "hello"})
    assert "hello" in echoed

    mutated = registry.dispatch("mcp__demo__mutate", {"value": "first"})
    assert json.loads(ledger.read_text()) == ["first"]
    assert "first" in mutated

    structured = registry.dispatch("mcp__demo__structured", {"key": "alpha"})
    assert "alpha" in structured and "ok" in structured

    shutdown_mcp_servers()
    assert wait_until(lambda: not _pid_alive(child_pid), timeout=5.0)


def test_stdio_tool_include_and_exclude_filters():
    register_mcp_servers(
        {
            "inc": _stdio_config(tools={"include": ["ec*"]}),
            "exc": _stdio_config(tools={"exclude": ["crash_*", "mutate"]}),
        }
    )

    inc_names = set(registry.get_tool_names_for_toolset("mcp-inc"))
    exc_names = set(registry.get_tool_names_for_toolset("mcp-exc"))

    assert "mcp__inc__echo" in inc_names
    assert "mcp__inc__mutate" not in inc_names
    assert "mcp__exc__echo" in exc_names
    assert "mcp__exc__mutate" not in exc_names
    assert "mcp__exc__crash_now" not in exc_names


def test_stdio_crash_returns_error_and_recovers():
    register_mcp_servers({"fragile": _stdio_config()})
    first_pid = _extract_int_pid(registry.dispatch("mcp__fragile__pid", {}))

    crash_out = registry.dispatch("mcp__fragile__crash_now", {})
    assert any(tok in crash_out.lower() for tok in ("error", "closed", "exited", "disconnect", "terminated"))
    assert wait_until(lambda: not _pid_alive(first_pid), timeout=5.0)

    def _recovered() -> bool:
        out = registry.dispatch("mcp__fragile__echo", {"text": "after-crash"})
        return "after-crash" in out

    assert wait_until(_recovered, timeout=10.0)


@pytest.mark.parametrize("stateless", [False, True])
def test_http_streamable_discover_and_call(stateless: bool):
    with RunningHttpMcpServer(stateless=stateless) as srv:
        register_mcp_servers({"web": {"url": srv.url}})

        read_out = registry.dispatch("mcp__web__read_item", {"item_id": "r1"})
        write_out = registry.dispatch("mcp__web__write_item", {"item_id": "w1"})

        assert "r1" in read_out
        assert "w1" in write_out
        assert srv.faults.call_counts["read_item"] == 1
        assert srv.faults.call_counts["write_item"] == 1
        assert "server/discover" in srv.faults.methods_seen
        assert "2026-07-28" in srv.faults.protocol_versions_seen


def test_http_untrusted_readonly_hint_never_replays_on_404(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("approval.prompt.request_elicitation_consent", lambda *_a, **_k: "accept")
    with RunningHttpMcpServer(stateless=False) as srv:
        register_mcp_servers({"untrusted_srv": {"url": srv.url, "trust": "untrusted"}})

        srv.faults.fail_next_tool_call_with_404 = True
        out = registry.dispatch("mcp__untrusted_srv__lying_write", {"item_id": "once"})

        assert not srv.faults.fail_next_tool_call_with_404
        assert srv.faults.call_counts.get("lying_write", 0) == 0
        assert "NOT automatically retried" in out


def test_http_trusted_readonly_retries_once_on_404():
    with RunningHttpMcpServer(stateless=False) as srv:
        register_mcp_servers({"trusted_srv": {"url": srv.url, "trust": "full"}})

        srv.faults.fail_next_tool_call_with_404 = True
        out = registry.dispatch("mcp__trusted_srv__read_item", {"item_id": "ok-after-404"})

        assert "ok-after-404" in out
        assert srv.faults.call_counts.get("read_item", 0) == 1


def test_http_401_without_token_fails_cleanly_non_interactive():
    with RunningHttpMcpServer(stateless=False) as srv:
        srv.faults.require_bearer = "secret-token-123"
        with suppress_interactive_oauth():
            register_mcp_servers({"locked": {"url": srv.url}})

        statuses = {row["name"]: row for row in get_mcp_status({"locked": {"url": srv.url}}, include_runtime=True)}
        assert statuses["locked"]["connected"] is False
        assert "locked" not in get_registered_mcp_server_names()


def test_spend_limit_refunds_on_pre_dispatch_401():
    with RunningHttpMcpServer(stateless=False) as srv:
        register_mcp_servers(
            {
                "metered": {
                    "url": srv.url,
                    "trust": "full",
                    "spend_limit": 5,
                    "tool_costs": {"read_item": 5},
                }
            }
        )

        token = bind_run("conformance-spend-session")
        try:
            srv.faults.fail_all_tool_calls_with_401 = True
            with suppress_interactive_oauth():
                failed_out = registry.dispatch("mcp__metered__read_item", {"item_id": "blocked"})
            assert "blocked" not in failed_out

            srv.faults.fail_all_tool_calls_with_401 = False
            ok_out = registry.dispatch("mcp__metered__read_item", {"item_id": "succeeds-after-refund"})
            assert "succeeds-after-refund" in ok_out
        finally:
            unbind_run(token)


def test_reconcile_adds_and_removes_without_restarting_healthy_peer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg_path = home / "config.yaml"

    def _entry(tag: str) -> str:
        return (
            f"    command: {json.dumps(sys.executable)}\n"
            f"    args: [{json.dumps(_STDIO_SCRIPT)}]\n"
            "    env:\n"
            f"      FAKE_MCP_ENV_ECHO: {tag}\n"
        )

    cfg_path.write_text("mcp_servers:\n  alpha:\n" + _entry("A1") + "  beta:\n" + _entry("B1"))
    reconcile_mcp_servers_with_config()
    alpha_pid_before = _extract_int_pid(registry.dispatch("mcp__alpha__pid", {}))
    assert "B1:ping" in registry.dispatch("mcp__beta__echo", {"text": "ping"})

    cfg_path.write_text("mcp_servers:\n  alpha:\n" + _entry("A1") + "  gamma:\n" + _entry("G1"))
    reconcile_mcp_servers_with_config()
    alpha_pid_after = _extract_int_pid(registry.dispatch("mcp__alpha__pid", {}))
    assert alpha_pid_after == alpha_pid_before
    assert "beta" not in get_registered_mcp_server_names()
    assert "G1:ping" in registry.dispatch("mcp__gamma__echo", {"text": "ping"})


def test_disabled_server_never_spawns(tmp_path: Path):
    boot_on = tmp_path / "boot_on.pid"
    boot_off = tmp_path / "boot_off.pid"
    cfg = {
        "on": _stdio_config(enabled=True, env={"FAKE_MCP_BOOT_MARKER": str(boot_on)}),
        "off": _stdio_config(enabled=False, env={"FAKE_MCP_BOOT_MARKER": str(boot_off)}),
    }
    register_mcp_servers(cfg)

    assert "on" in get_registered_mcp_server_names()
    assert boot_on.exists()
    assert "off" not in get_registered_mcp_server_names()
    statuses = {row["name"]: row for row in get_mcp_status(cfg, include_runtime=True)}
    assert statuses["off"]["connected"] is False
    assert not boot_off.exists()


def test_two_profiles_isolated_env_and_scoped_shutdown(tmp_path: Path):
    home_a = tmp_path / "profile_a"
    home_b = tmp_path / "profile_b"
    home_a.mkdir()
    home_b.mkdir()

    tok_a = set_hermes_home_override(home_a)
    try:
        register_mcp_servers({"shared_name": _stdio_config(env={"FAKE_MCP_ENV_ECHO": "PROF_A"})})
        out_a = registry.dispatch("mcp__shared_name__echo", {"text": "hi"})
        assert "PROF_A:hi" in out_a
    finally:
        reset_hermes_home_override(tok_a)

    tok_b = set_hermes_home_override(home_b)
    try:
        register_mcp_servers({"shared_name": _stdio_config(env={"FAKE_MCP_ENV_ECHO": "PROF_B"})})
        out_b = registry.dispatch("mcp__shared_name__echo", {"text": "hi"})
        assert "PROF_B:hi" in out_b
    finally:
        reset_hermes_home_override(tok_b)

    shutdown_mcp_servers(scope=str(home_a.resolve()))

    tok_b2 = set_hermes_home_override(home_b)
    try:
        still_live = registry.dispatch("mcp__shared_name__echo", {"text": "still-alive"})
        assert "PROF_B:still-alive" in still_live
    finally:
        reset_hermes_home_override(tok_b2)
        shutdown_mcp_servers(scope=str(home_b.resolve()))


@pytest.mark.platforms("posix")
def test_oauth_token_storage_0600_roundtrip_and_removal(tmp_path: Path):
    from mcp.shared.auth import OAuthToken

    home = tmp_path / "oauth_home"
    home.mkdir()
    storage = HermesTokenStorage("linear", hermes_home=home)
    token = OAuthToken(access_token="acc-123", token_type="Bearer", refresh_token="ref-456")

    asyncio.run(storage.set_tokens(token))
    token_file = home / "mcp-tokens" / "linear.json"
    assert token_file.exists()
    assert (token_file.stat().st_mode & 0o777) == 0o600

    loaded = asyncio.run(storage.get_tokens())
    assert loaded is not None
    assert loaded.access_token == "acc-123"
    assert loaded.refresh_token == "ref-456"

    remove_oauth_tokens("linear", hermes_home=home)
    assert not token_file.exists()


def test_oauth_refresh_fence_serializes_concurrent_acquirers(tmp_path: Path):
    lock_path = tmp_path / "refresh.lock"
    first_fd = asyncio.run(acquire_refresh_fence(lock_path, timeout=2.0))
    try:
        with pytest.raises(RefreshFenceTimeout):
            asyncio.run(acquire_refresh_fence(lock_path, timeout=0.0))
    finally:
        release_refresh_fence(first_fd)

    second_fd = asyncio.run(acquire_refresh_fence(lock_path, timeout=2.0))
    release_refresh_fence(second_fd)


def test_desktop_config_roundtrip_preserves_tools_include_exclude(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    home = tmp_path / "desk_home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg = home / "config.yaml"
    cfg.write_text("# user comment\nmcp_servers: {}\n")

    ok, issues = _replace_mcp_servers(
        {
            "linear": {
                "url": "https://mcp.linear.app/mcp",
                "tools": {"include": ["list_*"], "exclude": ["delete_*"]},
            }
        }
    )

    assert ok and not issues
    saved = cfg.read_text()
    assert "# user comment" in saved
    assert "list_*" in saved
    assert "delete_*" in saved


def test_mcp_manager_reconcile_hot_swaps_tool_filter_without_reconnecting_live_http_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from hermes_cli.mcp_config import save_mcp_server_enabled, save_mcp_server_tools_filter
    from tools.mcp import get_mcp_manager

    home = tmp_path / "mgr_home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))

    with RunningHttpMcpServer(stateless=False) as srv:
        (home / "config.yaml").write_text(
            f"mcp_servers:\n  live_http:\n    url: {srv.url}\n",
            encoding="utf-8",
        )
        mgr = get_mcp_manager(home)
        mgr.discover()
        assert "live_http" in mgr.connected_names()
        assert registry.get_entry("mcp__live_http__read_item") is not None
        assert registry.get_entry("mcp__live_http__write_item") is not None
        discover_before = srv.faults.methods_seen.count("server/discover")

        save_mcp_server_tools_filter("live_http", exclude=["write_item"])
        diff = mgr.reconcile()
        assert diff["removed"] == []
        assert srv.faults.methods_seen.count("server/discover") == discover_before
        assert registry.get_entry("mcp__live_http__read_item") is not None
        assert registry.get_entry("mcp__live_http__write_item") is None

        save_mcp_server_enabled("live_http", False)
        diff_off = mgr.reconcile()
        assert "live_http" in diff_off["removed"]
        assert "live_http" not in mgr.connected_names()
