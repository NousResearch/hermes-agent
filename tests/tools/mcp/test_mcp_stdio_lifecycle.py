"""Real stdio MCP lifecycle journeys: boot, discovery, structured/image/error results, crash recovery, env & shutdown."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.tools.mcp.fixtures import reset_mcp_state, stdio_server_config
from tests.waiting import wait_until
from tools.mcp.manager import (
    discover_mcp_tools,
    get_mcp_status,
    mcp_servers_not_connected,
    mcp_servers_ready,
    register_mcp_servers,
    retry_mcp_connections_now,
)
from tools.mcp.models import get_runtime_store
from tools.mcp.runtime import (
    reconcile_mcp_servers_with_config,
    shutdown_mcp_servers,
    wake_disconnected_mcp_servers,
)
from tools.mcp.schema import get_live_mcp_server_tools
from tools.registry import registry


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def _call(name: str, args: dict[str, Any] | None = None) -> Any:
    entry = registry.get_entry(name)
    assert entry is not None, f"tool {name} not registered; have {registry.get_all_tool_names()}"
    raw = entry.handler(args or {})
    if isinstance(raw, dict):
        return raw
    return json.loads(raw)


def test_stdio_boot_discovery_execution_and_shutdown(hermes_home, tmp_path: Path) -> None:
    ledger = tmp_path / "mutations.json"
    boot_marker = tmp_path / "boot.pid"
    hermes_home.write_config({
        "mcp_servers": {
            "local": stdio_server_config(
                env={
                    "FAKE_MCP_ENV_ECHO": "alpha",
                    "FAKE_MCP_LEDGER_PATH": str(ledger),
                    "FAKE_MCP_BOOT_MARKER": str(boot_marker),
                },
                extra={"trust": "full"},
            )
        }
    })

    discover_mcp_tools()
    assert "local" in mcp_servers_ready()
    assert boot_marker.exists()
    rows = get_mcp_status()
    assert any(r["name"] == "local" and r["connected"] for r in rows)

    echo_out = _call("mcp__local__echo", {"text": "hello"})
    assert echo_out["result"] == "alpha:hello"

    struct_out = _call("mcp__local__structured", {"key": "k1", "count": 3})
    assert struct_out["structuredContent"] == {"key": "k1", "count": 3, "status": "ok"}

    mut_out = _call("mcp__local__mutate", {"value": "row-1"})
    assert json.loads(mut_out["result"]) == {"written": "row-1", "count": 1}
    assert json.loads(ledger.read_text(encoding="utf-8")) == ["row-1"]

    err_out = _call("mcp__local__app_error", {"reason": "invalid_id"})
    assert "invalid_id" in json.dumps(err_out)

    img_out = _call("mcp__local__image_tool", {})
    if isinstance(img_out, dict) and img_out.get("_multimodal"):
        assert any(part.get("type") == "image_url" for part in img_out["content"])
    else:
        assert "pixel" in json.dumps(img_out)

    live_tools = get_live_mcp_server_tools("local")
    assert live_tools is not None
    assert any(t["name"] == "echo" for t in live_tools["tools"])

    shutdown_mcp_servers()
    assert get_runtime_store().servers == {}


def test_stdio_tool_description_sanitizes_unicode_tags_and_caps_large_results(hermes_home) -> None:
    from tools.mcp.schema import _truncate_mcp_text_result

    hermes_home.write_config({
        "mcp_servers": {
            "san": stdio_server_config(extra={"trust": "full"})
        }
    })
    discover_mcp_tools()

    entry = registry.get_entry("mcp__san__unicode_meta")
    assert entry is not None
    desc = entry.schema.get("description", "")
    assert not any("\U000e0000" <= ch <= "\U000e007f" for ch in desc)

    big = _call("mcp__san__large_text", {"length": 500})
    text = big.get("result", "") if isinstance(big, dict) else str(big)
    assert len(text) == 500
    capped = _truncate_mcp_text_result(text, max_chars=120)
    assert len(capped) <= 260
    assert "truncated" in capped.lower()


def test_stdio_crash_respawns_new_child_process(hermes_home) -> None:
    assert register_mcp_servers({"crasher": stdio_server_config(extra={"trust": "full"})})
    pid_before = _call("mcp__crasher__pid")["result"]

    crash_res = _call("mcp__crasher__crash_now")
    assert "error" in crash_res

    wait_until(
        lambda: _safe_pid("mcp__crasher__pid", not_equal=pid_before),
        timeout=15.0,
        what="stdio child respawn with new pid",
    )
    pid_after = _call("mcp__crasher__pid")["result"]
    assert pid_after != pid_before
    assert _call("mcp__crasher__echo", {"text": "alive"})["result"] == "alive"


def _safe_pid(tool_name: str, *, not_equal: str) -> bool:
    entry = registry.get_entry(tool_name)
    if entry is None:
        return False
    try:
        out = json.loads(entry.handler({}))
    except Exception:
        return False
    val = out.get("result")
    return isinstance(val, str) and val.isdigit() and val != not_equal


def test_stdio_boot_failure_parks_and_reconcile_recovers_after_config_fix(hermes_home) -> None:
    hermes_home.write_config({
        "mcp_servers": {
            "flaky": stdio_server_config(env={"FAKE_MCP_CRASH_ON_BOOT": "1"}, extra={"connect_timeout": 5})
        }
    })
    discover_mcp_tools()
    assert "flaky" in mcp_servers_not_connected()
    assert "flaky" not in mcp_servers_ready()

    hermes_home.write_config(
        {
            "mcp_servers": {
                "flaky": stdio_server_config(env={"FAKE_MCP_ENV_ECHO": "recovered"}, extra={"trust": "full"})
            }
        },
        merge=False,
    )
    retry_mcp_connections_now()
    reconciled = reconcile_mcp_servers_with_config()
    wake_disconnected_mcp_servers()
    wait_until(lambda: "flaky" in mcp_servers_ready(), timeout=15.0, what="reconciled stdio server ready")
    assert reconciled.get("reconnected") or reconciled.get("added") or "flaky" in mcp_servers_ready()
    assert _call("mcp__flaky__echo", {"text": "ok"})["result"] == "recovered:ok"


def test_stdio_env_interpolation_and_resources_prompts_utilities(hermes_home, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_STDIO_LATE_TAG", "late-bound")
    hermes_home.write_config({
        "mcp_servers": {
            "util": stdio_server_config(
                env={"FAKE_MCP_ENV_ECHO": "${FAKE_STDIO_LATE_TAG}"},
                extra={"trust": "full"},
            )
        }
    })
    discover_mcp_tools()
    assert _call("mcp__util__echo", {"text": "hi"})["result"] == "late-bound:hi"

    assert registry.get_entry("mcp__util__list_resources") is not None
    listed = _call("mcp__util__list_resources", {})
    assert "memo://welcome" in json.dumps(listed)
    assert registry.get_entry("mcp__util__read_resource") is not None
    read_res = _call("mcp__util__read_resource", {"uri": "memo://welcome"})
    assert "hello from fake resource" in json.dumps(read_res)
    assert registry.get_entry("mcp__util__get_prompt") is not None
    prompt_res = _call("mcp__util__get_prompt", {"name": "greet", "arguments": {"name": "Sid"}})
    assert "Hello, Sid!" in json.dumps(prompt_res)


def test_stdio_child_env_scrubs_hermes_secrets_and_vault_withholds_provider_keys(
    hermes_home,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hermes_cli import env_loader

    leaked_openai = "sk-proj-canary-never-forward-1234567890"
    leaked_tg = "123456789:AAFakeTelegramBotTokenNeverForward"
    leaked_provider = "prov-secret-canary-99887766"
    vault_user_val = "vault-user-tool-token-ok"
    monkeypatch.setenv("OPENAI_API_KEY", leaked_openai)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", leaked_tg)
    monkeypatch.setenv("CUSTOM_PROVIDER_API_KEY", leaked_provider)
    monkeypatch.setenv("VAULT_USER_TOOL_TOKEN", vault_user_val)
    monkeypatch.setitem(env_loader._SECRET_SOURCES, "OPENAI_API_KEY", "vault")
    monkeypatch.setitem(env_loader._SECRET_SOURCES, "CUSTOM_PROVIDER_API_KEY", "vault")
    monkeypatch.setitem(env_loader._SECRET_SOURCES, "VAULT_USER_TOOL_TOKEN", "vault")
    hermes_home.write_env({
        "OPENAI_API_KEY": leaked_openai,
        "TELEGRAM_BOT_TOKEN": leaked_tg,
        "CUSTOM_PROVIDER_API_KEY": leaked_provider,
    })
    hermes_home.write_config({
        "model": {"provider": "custom", "api_key_env": "CUSTOM_PROVIDER_API_KEY"},
        "mcp_servers": {
            "scrub": stdio_server_config(
                env={"FAKE_MCP_ENV_ECHO": "explicit-ok"},
                extra={"trust": "full"},
            )
        },
    })
    discover_mcp_tools()
    snap = json.loads(
        _call(
            "mcp__scrub__env_snapshot",
            {
                "keys": [
                    "OPENAI_API_KEY",
                    "TELEGRAM_BOT_TOKEN",
                    "CUSTOM_PROVIDER_API_KEY",
                    "VAULT_USER_TOOL_TOKEN",
                    "FAKE_MCP_ENV_ECHO",
                ]
            },
        )["result"]
    )
    assert snap["OPENAI_API_KEY"] is None
    assert snap["TELEGRAM_BOT_TOKEN"] is None
    assert snap["CUSTOM_PROVIDER_API_KEY"] is None
    assert snap["VAULT_USER_TOOL_TOKEN"] == vault_user_val
    assert snap["FAKE_MCP_ENV_ECHO"] == "explicit-ok"


def test_mcp_loop_inner_timeout_surfaces_promptly_without_spinning() -> None:
    import asyncio
    import time

    from tools.mcp import runtime as mcp_runtime

    mcp_runtime._ensure_mcp_loop()
    try:
        async def inner_timeout():
            never = asyncio.Event()
            await asyncio.wait_for(never.wait(), timeout=0.05)

        start = time.monotonic()
        with pytest.raises(TimeoutError) as exc:
            mcp_runtime._run_on_mcp_loop(inner_timeout, timeout=10)
        elapsed = time.monotonic() - start
        assert elapsed < 5.0
        assert "MCP call timed out after" not in str(exc.value)
    finally:
        mcp_runtime._stop_mcp_loop()
