"""Protected-instruction writes ask the operator-selected plugin approval transport.

``security.approval.transport`` is the operator's chosen surface for approval prompts; the
dangerous-command and execute_code gates present the redacted request there before any built-in
surface. The protected agent-instruction gate must too, otherwise a headless worker (``chat -q``)
has no channel the operator can answer. The gate stays one-operation and fail-closed: only
once/deny are offered, a missing/failing transport denies, and the built-in prompt is reached only
under the explicit ``transport_fallback: builtin`` opt-in.
"""

import json

import pytest

from approval import context as approval_context, prompt as approval_prompt
from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest


@pytest.fixture(autouse=True)
def _isolated_guard(tmp_path, monkeypatch):
    from tools.builtin.files import guards
    from tools.terminal_tool import set_approval_callback

    monkeypatch.setattr(guards, "_protected_instruction_config", lambda: (True, []))
    for name in (
        "HERMES_SINGLE_QUERY_SESSION", "HERMES_CRON_SESSION", "HERMES_SESSION_PLATFORM",
        "HERMES_GATEWAY_SESSION", "HERMES_EXEC_ASK",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    set_approval_callback(None)
    yield
    set_approval_callback(None)


def _select_transport(monkeypatch, present, *, fallback=None):
    manager = PluginManager()
    manifest = PluginManifest(
        name="fixture-approval", version="1.0.0", description="fixture", source="user",
        key="fixture-approval",
    )
    PluginContext(manifest, manager).register_approval_transport("phone", present)
    monkeypatch.setattr(approval_prompt, "get_plugin_manager", lambda: manager)
    monkeypatch.setattr(
        approval_context, "_get_approval_transport_config", lambda: ("phone", fallback)
    )
    return manager


def test_headless_write_asks_selected_transport_and_lands(tmp_path, monkeypatch):
    """``hermes chat -q`` (every kanban worker) has no built-in prompt surface; the selected
    transport is the operator's channel, so an approve-once answer lands the write."""
    from tools.builtin.files.tool import write_file_tool
    from tools.terminal_tool import set_approval_callback

    seen = []
    _select_transport(
        monkeypatch, lambda request: seen.append(request) or request.respond("once")
    )
    monkeypatch.setenv("HERMES_SINGLE_QUERY_SESSION", "1")
    builtin_asked = []
    # A callback is registered on the agent thread, as in -q; nobody answers it.
    set_approval_callback(lambda *a, **k: builtin_asked.append(1) or "once")

    target = tmp_path / "AGENTS.md"
    res = json.loads(write_file_tool(str(target), "rules\n"))

    assert not res.get("error"), res
    assert target.read_text(encoding="utf-8") == "rules\n"
    assert builtin_asked == []
    assert len(seen) == 1
    request = seen[0]
    assert request.pattern_key == "protected_instruction_file"
    assert request.allowed_choices == ("once", "deny")  # one operation, nothing persisted
    assert request.surface == "cli"


def test_selected_transport_denial_blocks_the_write(tmp_path, monkeypatch):
    from tools.builtin.files.tool import write_file_tool

    seen = []

    def present(request):
        seen.append(request)
        return request.respond("deny")

    _select_transport(monkeypatch, present)

    target = tmp_path / "AGENTS.md"
    res = json.loads(write_file_tool(str(target), "hijack\n"))

    assert len(seen) == 1
    assert "protected agent-instruction" in (res.get("error") or "")
    assert "has NOT consented" in res["error"]
    assert not target.exists()


def test_transport_failure_denies_and_never_falls_back(tmp_path, monkeypatch):
    from tools.builtin.files.tool import write_file_tool
    from tools.terminal_tool import set_approval_callback

    # An unbound dict is not a bound ApprovalDecision: the host refuses it as invalid.
    _select_transport(monkeypatch, lambda request: {"choice": "once"})
    builtin_asked = []
    set_approval_callback(lambda *a, **k: builtin_asked.append(1) or "once")

    target = tmp_path / "AGENTS.md"
    res = json.loads(write_file_tool(str(target), "hijack\n"))

    assert "protected agent-instruction" in (res.get("error") or "")
    assert "selected approval transport (invalid)" in res["error"]
    assert builtin_asked == []
    assert not target.exists()


def test_explicit_builtin_fallback_uses_cli_surface(tmp_path, monkeypatch):
    from tools.builtin.files.tool import write_file_tool
    from tools.terminal_tool import set_approval_callback

    attempted = []

    def present(request):
        attempted.append(request)
        return {"choice": "once"}

    _select_transport(monkeypatch, present, fallback="builtin")
    builtin_asked = []
    set_approval_callback(lambda *a, **k: builtin_asked.append(1) or "once")

    target = tmp_path / "AGENTS.md"
    res = json.loads(write_file_tool(str(target), "rules\n"))

    assert not res.get("error"), res
    assert target.read_text(encoding="utf-8") == "rules\n"
    assert len(attempted) == 1
    assert builtin_asked == [1]
