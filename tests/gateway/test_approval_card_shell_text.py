"""Every approval surface reads a shell command as shell, once, and any other text as plain text."""

import asyncio
import io
import json
import threading
from types import SimpleNamespace

import pytest

from approval import context, gate, prompt
from gateway.platforms.api_server import _approval_request_event
from gateway.run_turn_runner import TurnRunner
from gateway.session_pending_controls import PendingControls
from tests.gateway.test_managed_turn_contract import assignment
from tests.gateway.test_managed_worker_route_key import _execute
from tui_gateway.server import _approval_request_payload

S = "S3cretPassw0rd!x"
KEY = "shell-text-fixture"
# The first mask takes the closing quote of the first value, so a second one reads on to the next quote.
COMMAND = f'echo "DB_PASSWORD=$(openssl rand -base64 12)" >> .env; export API_PASSWORD={S};rm -rf build'
QUESTION = f"Use DB_PASSWORD=abc;{S} for the demo?"


def _chat(data):
    """What the chat adapter is asked to send, by the real turn renderer."""
    sent = []

    class Adapter:
        def pause_typing_for_chat(self, chat_id):
            pass

        async def send_exec_approval(self, **kwargs):
            sent.append(kwargs["command"])
            return SimpleNamespace(success=True, error=None)

    async def run():
        ctx = SimpleNamespace(_status_adapter=Adapter(), _status_chat_id="c", _status_thread_metadata=None,
                              session_key=KEY, _loop_for_step=asyncio.get_running_loop(), stream_consumer_holder=[None])
        await asyncio.to_thread(TurnRunner(SimpleNamespace(), ctx)._approval_notify_sync, data)
    asyncio.run(run())
    return sent[0]


def _controls():
    return PendingControls(SimpleNamespace(lock=threading.RLock(), publish=lambda *a, **k: None))


def _surfaces(data):
    viewer = _controls().register("s", "route", 1, dict(data))
    return {"chat": _chat(dict(data)), "viewer": viewer["command"], "tui": _approval_request_payload(data)["command"],
            "api": _approval_request_event("r", data)["command"],
            "api after viewer": _approval_request_event("r", viewer)["command"]}


@pytest.fixture
def asked(monkeypatch):
    """Run a request in a gateway session; returns the surfaces' texts and what plugins were told."""
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.setenv("HERMES_EXEC_ASK", "1")
    monkeypatch.setenv("HERMES_SESSION_KEY", KEY)
    monkeypatch.setattr(context, "_get_approval_mode", lambda: "manual")
    hooks = []
    monkeypatch.setattr("hermes_cli.lifecycle.invoke_hook", lambda name, **kw: hooks.append((name, kw)))

    def run(request):
        got = []

        def notify(data):
            got.append(data)
            gate.resolve_gateway_approval(KEY, "deny", request_id=data["request_id"])
        token = context.set_current_session_key(KEY)
        gate.register_gateway_notify(KEY, notify)
        try:
            request()
        finally:
            gate.unregister_gateway_notify(KEY)
            context.reset_current_session_key(token)
        [data] = got
        return data, [kw["prompt"] for name, kw in hooks if name == "on_human_input_request"]
    return run


@pytest.mark.parametrize("redact_secrets", [True, False])
def test_a_chat_card_shows_the_command_after_a_masked_value(asked, monkeypatch, redact_secrets):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", redact_secrets)
    data, hook = asked(lambda: gate.check_all_command_guards(COMMAND, "local"))
    for surface, text in {**_surfaces(data), "plugin hook": hook[0]}.items():
        assert S not in text, surface
        assert text.endswith("export API_PASSWORD=***;rm -rf build"), surface


@pytest.mark.parametrize("redact_secrets", [True, False])
@pytest.mark.parametrize("command, shown", [
    (f"mount -t cifs //user:{S}@host/share /mnt; rm -rf build", "//user:***@host/share /mnt; rm -rf build"),
    (f"mount -t cifs //user:{S}@host/$(hostname) /mnt;rm -rf build", "//user:***@host/$(hostname) /mnt;rm -rf build"),
    (f"BASIC=user:{S} ./run; rm -rf build", "BASIC=user:*** ./run; rm -rf build"),
])
def test_a_card_hides_what_only_the_forced_rules_hide(asked, monkeypatch, command, shown, redact_secrets):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", redact_secrets)
    data, hook = asked(lambda: gate.check_all_command_guards(command, "local"))
    assert S in data["command"]  # the gate itself does not force: plugins that observe it see what they did
    for surface, text in {**_surfaces(data), "plugin hook": hook[0]}.items():
        assert S not in text and text.endswith(shown), surface


@pytest.mark.parametrize("redact_secrets", [True, False])
def test_the_cli_prompt_keeps_the_users_own_setting(monkeypatch, redact_secrets):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", redact_secrets)
    seen = []
    prompt.prompt_dangerous_approval(COMMAND, "d", approval_callback=lambda command, _d, **kw: seen.append(command) or "deny")
    assert (S in seen[0]) is not redact_secrets


def test_a_card_hides_a_key_echoed_into_a_header(asked):
    key = "AbCd1234EfGh5678Zz"
    data, hook = asked(lambda: gate.check_all_command_guards(
        f'curl -H "X-Api-Key: $(echo {key} | base64 -d)" https://api.example.com/v1; rm -rf build', "local"))
    for surface, text in {**_surfaces(data), "plugin hook": hook[0]}.items():
        assert key not in text, surface
        assert "$(echo *** | base64 -d)" in text and text.endswith("; rm -rf build"), surface


@pytest.mark.parametrize("ended", [None, lambda: False])
def test_an_mcp_question_is_not_read_as_shell(asked, ended):
    data, hook = asked(lambda: prompt.request_elicitation_consent(QUESTION, QUESTION, ended=ended))
    for surface, text in {**_surfaces(data), "plugin hook": hook[0],
                          "description": _approval_request_payload(data)["description"]}.items():
        assert S not in text, surface


def test_a_clarify_question_and_a_protected_write_are_not_read_as_shell(asked, monkeypatch):
    entry = SimpleNamespace(clarify_id="q", question=QUESTION, choices=[QUESTION], multi_select=False)
    shown = _controls().register_clarify("s", 1, entry)
    assert S not in shown["question"] + shown["choices"][0]

    from tools.builtin.files import guards
    seen = []
    monkeypatch.setattr("tools.terminal_tool._get_approval_callback",
                        lambda: lambda command, description, **kw: seen.append(command) or "deny")
    monkeypatch.setattr(context, "_no_user_can_answer", lambda: False)
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)
    guards._request_protected_instruction_approval(["AGENTS.md"], preview=lambda: (QUESTION, None))
    assert seen and S not in seen[0]
    assert type(seen[0]) is str  # the preview is masked already, so only the type tells it was not read as shell


def test_text_that_never_passed_the_gate_is_masked_on_every_surface():
    for surface, text in _surfaces({"request_id": "r", "command": COMMAND, "description": "d"}).items():
        assert S not in text, surface


@pytest.mark.parametrize("owner_reads_the_tag", [True, False])
def test_a_managed_workers_card_shows_the_following_command(asked, owner_reads_the_tag):
    from agent.managed_worker import APPROVAL_FRAME_FIELDS, WorkerControls, encode_frame, read_frame
    from gateway.session_managed_worker import _prompt_frame
    data, _hook = asked(lambda: gate.check_all_command_guards(f"mount -t cifs //u:{S}@h/s /mnt; {COMMAND}", "local"))
    wire = io.BytesIO()
    controls = WorkerControls.__new__(WorkerControls)  # no reader thread: only the outbound frame is under test
    controls.channel = SimpleNamespace(send=lambda kind, **kw: wire.write(encode_frame({"type": kind, **kw})))
    controls.route = KEY
    if owner_reads_the_tag:
        controls.tags_shell = True
    controls.approval(data)
    wire.seek(0)
    frame = read_frame(wire)
    assert ("shell_masked" in frame["data"]) is owner_reads_the_tag  # an older owner refuses an unknown field
    assert set(frame["data"]) <= APPROVAL_FRAME_FIELDS

    live = SimpleNamespace(controls=_controls(), route="r")
    authority = SimpleNamespace(sessions={"s": live}, register_approval=lambda sid, gen, route, card:
                                live.controls.register(sid, route, gen, card))
    assert _prompt_frame(authority, SimpleNamespace(session_id="s"), {"generation": 1},
                         SimpleNamespace(respond=None), frame)
    [(_route, card)] = live.controls.pending.values()
    assert S not in card["command"] and "shell_masked" not in card
    if owner_reads_the_tag:
        assert card["command"].endswith("export API_PASSWORD=***;rm -rf build")


def test_a_worker_tags_shell_commands_only_for_an_owner_that_asks(tmp_path, monkeypatch):
    notifiers = []
    monkeypatch.setattr(gate, "register_gateway_notify", lambda route, notify: notifiers.append(notify))
    bootstrap, _ = assignment(tmp_path, monkeypatch)
    request = json.loads(bootstrap["policy"]["request_json"])
    del request["approval_shell_v1"]
    older = {**bootstrap, "policy": {**bootstrap["policy"], "request_json": json.dumps(request)}}
    for frame in (bootstrap, older):
        _execute(frame, monkeypatch)
    assert [notify.__self__.tags_shell for notify in notifiers] == [True, False]
