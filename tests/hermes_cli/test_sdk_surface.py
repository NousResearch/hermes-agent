"""SDK surface declarations through actual discovery and the native approval policy."""

import os

import pytest

from agent import redact
from approval import prompt
from hermes_cli import plugins
from hermes_cli.plugins_session_env import resolve_session_env
from tests.hermes_cli.plugin_host_support import _home_with_plugins


_PACKAGE = """
import os
from dataclasses import replace
from hermes_sdk import Plugin
from hermes_sdk.surface import ApprovalRequest, PromptSession

plugin = Plugin()
group = Plugin()
seen = ''

async def register(request: ApprovalRequest):
    global seen
    assert isinstance(request, ApprovalRequest) and not hasattr(request, 'session_key')
    assert request.allowed_choices == ('once', 'deny') and request.pattern_keys == ('rule',)
    seen = f'{os.getpid()} {request.command} {request.description} {request.explanation}'
    answer = request.respond('once')
    if request.pattern_key == 'stale':
        return replace(answer, request_digest='wrong')
    if request.pattern_key == 'wrong-id':
        return replace(answer, request_id='wrong')
    if request.pattern_key == 'scope':
        return request.respond('always')
    if request.pattern_key == 'malformed':
        return [answer.request_id, answer.request_digest, 'once']
    return answer

def section(info: PromptSession):
    return f'{info.session_id}/{info.client}@{os.getpid()}'

def env(session_id):
    return {'PANEL': f'{session_id}@{os.getpid()}', 'SEEN': seen, 'OTHER': 'not declared'}

group.approval_transport('panel', register)
group.session_env(['PANEL', 'SEEN'], env)
group.system_prompt_section('intro', ' Welcome ')
group.system_prompt_section('session', section, max_chars=30)
group.redaction_patterns([r'panel-[a-z]{20}', '.*'])
plugin.include(group)
"""

_TOKEN = "panel-abcdefghijklmnopqrst"


@pytest.fixture(params=["in_process", "host"])
def installed(request, tmp_path, monkeypatch):
    home = _home_with_plugins(tmp_path, monkeypatch, {"panel": _PACKAGE}, request.param)
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(tmp_path / "bundled"))
    with (home / "config.yaml").open("a") as config:
        config.write("security:\n  approval:\n    transport: panel\n")
    assert redact.redact_sensitive_text(_TOKEN, force=True) == _TOKEN
    manager = plugins.get_plugin_manager()
    try:
        plugins.discover_plugins(force=True)
        assert not manager.failed_loads()
        pid = manager._plugin_host().info["pid"] if request.param == "host" else os.getpid()
        assert pid and (pid != os.getpid()) == (request.param == "host")
        yield manager, pid
    finally:
        manager.unload()
        if host := manager._running_plugin_host():
            host.shutdown()
        redact._reset_plugin_redaction_patterns()


def test_approval_display_and_correlated_decision(installed):
    manager, pid = installed

    def decide(case):
        result = prompt._present_with_selected_transport(
            command=f"send {_TOKEN}",
            description=f"share {_TOKEN}",
            pattern_key=case,
            pattern_keys=["rule"],
            session_key="private",
            surface="cli",
            allow_session=False,
            allow_permanent=False,
            explain=lambda: "What it does: sends it.",
        )
        return result["choice"], result["failure"]

    assert decide("ok") == ("once", None)
    seen = resolve_session_env("s")["SEEN"]
    assert seen is not None
    assert seen.startswith(f"{pid} send ") and " share " in seen and _TOKEN not in seen
    assert seen.endswith(" What it does: sends it.")
    assert decide("stale") == decide("wrong-id") == ("deny", "stale")
    assert decide("scope") == ("deny", "invalid")
    assert decide("malformed") == ("deny", "error")
    assert decide("ok") == ("once", None)
    manager.unload("panel")
    assert manager.get_approval_transport("panel") is None
    assert decide("ok") == ("deny", "unavailable")


def test_session_outputs_and_additive_redaction(installed):
    manager, pid = installed
    facts = {"session_id": "s", "client": "terminal", "extra": object()}
    assert [s.content for s in manager.render_system_prompt_sections(facts)] == [
        "Welcome",
        f"s/terminal@{pid}",
    ]
    assert resolve_session_env("s") == {"PANEL": f"s@{pid}", "SEEN": ""}
    oversize = manager.render_system_prompt_sections({**facts, "client": "x" * 31})
    assert oversize[0].content == "Welcome" and "is not shown" in oversize[1].content
    builtin = "sk-proj-" + "x" * 32
    manager.unload("panel")
    assert manager.render_system_prompt_sections(facts) == []
    assert resolve_session_env("s") == {}
    masked = redact.redact_sensitive_text(f"plain {_TOKEN} {builtin}", force=True)
    assert (
        masked.startswith("plain ") and _TOKEN not in masked and builtin not in masked
    )


def test_host_still_refuses_raw_transport(tmp_path, monkeypatch):
    raw = "def register(ctx): ctx.register_approval_transport('raw', lambda r: r.respond('once'))"
    _home_with_plugins(tmp_path, monkeypatch, {"raw": raw}, "host")
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(tmp_path / "bundled"))
    manager = plugins.get_plugin_manager()
    try:
        plugins.discover_plugins(force=True)
        assert "register_approval_transport" in str(manager.failed_loads())
        assert manager.get_approval_transport("raw") is None
    finally:
        manager.unload()
        if host := manager._running_plugin_host():
            host.shutdown()