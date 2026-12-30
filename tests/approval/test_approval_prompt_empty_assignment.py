import threading
from types import SimpleNamespace

import pytest

from approval import gate, human_input_hooks, preapproved, prompt

COMMAND = "API_KEY= rm -rf build"
SHOWN = "API_KEY='' rm -rf build"
SESSION = "empty-assignment"


@pytest.fixture
def chat(monkeypatch):
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.setenv("HERMES_SESSION_KEY", SESSION)
    monkeypatch.setattr("approval.context._get_approval_mode", lambda: "manual")
    cards = []

    def answer(data):
        cards.append(data["command"])
        gate.resolve_gateway_approval(SESSION, "deny", request_id=data["request_id"])

    gate.register_gateway_notify(SESSION, answer)
    yield cards
    gate.unregister_gateway_notify(SESSION)


@pytest.fixture
def hook_prompts(monkeypatch):
    prompts = []
    monkeypatch.setattr(human_input_hooks, "_fire", lambda _event, payload: prompts.append(payload["prompt"]))
    return prompts


def test_the_chat_card_names_the_program(chat, hook_prompts):
    assert gate.check_all_command_guards(COMMAND, "local")["approved"] is False
    assert chat == [SHOWN]
    assert set(hook_prompts) == {SHOWN}


def test_the_chat_card_for_a_script_keeps_its_mask(chat):
    gate.check_execute_code_guard("DB_PASSWORD= hunter2x\nimport shutil; shutil.rmtree('build')", "local")
    assert len(chat) == 1 and "hunter2x" not in chat[0]


def test_a_question_from_a_server_keeps_its_mask(chat, hook_prompts):
    prompt.request_elicitation_consent("DB_PASSWORD= hunter2x", "a server asks", timeout_seconds=5, surface="mcp")
    assert hook_prompts and set(hook_prompts) == {"DB_PASSWORD=***"}


@pytest.mark.parametrize("is_command, text, shown", [
    (True, COMMAND, SHOWN), (False, "DB_PASSWORD= hunter2x", "DB_PASSWORD=***")])
def test_the_terminal_prompt_and_its_hook(hook_prompts, is_command, text, shown):
    seen = []
    prompt.prompt_dangerous_approval(text, "reason", timeout_seconds=5, is_command=is_command,
                                     approval_callback=lambda command, *_a, **_k: seen.append(command) or "deny")
    assert seen == [shown]
    assert set(hook_prompts) == {shown}


def test_the_gate_tells_the_terminal_prompt_it_is_a_command(monkeypatch):
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    monkeypatch.setattr("approval.context._get_approval_mode", lambda: "manual")
    seen = []
    gate.check_all_command_guards(
        COMMAND, "local", approval_callback=lambda command, *_a, **_k: seen.append(command) or "deny")
    assert seen == [SHOWN]


def test_the_refusal_in_a_preapproved_only_chat_names_the_program():
    preapproved.enable(SESSION)
    try:
        assert SHOWN in preapproved.refuse(SESSION, kind="command", target=COMMAND)
    finally:
        preapproved.disable(SESSION)


@pytest.mark.parametrize("ask, shown", [
    (lambda: gate.check_all_command_guards(COMMAND, "local"), SHOWN),
    (lambda: gate.check_execute_code_guard("DB_PASSWORD= hunter2x\nimport shutil; shutil.rmtree('build')", "local"), None)])
def test_a_plugin_transport_gets_the_same_card(chat, monkeypatch, ask, shown):
    seen = []
    transport = SimpleNamespace(present=lambda request: seen.append(request.command) or request.respond("deny"))
    monkeypatch.setattr("approval.context._get_approval_transport_config", lambda: ("phone", None))
    monkeypatch.setattr(prompt, "get_plugin_manager", lambda: SimpleNamespace(get_approval_transport=lambda _name: transport))
    ask()
    assert len(seen) == 1 and "hunter2x" not in seen[0]
    assert shown is None or seen == [shown]


def test_the_sudo_question_names_the_program(monkeypatch, hook_prompts):
    from gateway import session_sudo_prompt
    from terminal_backends import sudo
    from tools import terminal_tool
    monkeypatch.setattr(terminal_tool, "_callback_tls", threading.local())
    monkeypatch.setattr("gateway.run_turn_progress.local_viewer_turn", lambda _turn: True)
    asked = []
    monkeypatch.setattr(session_sudo_prompt, "ask_sudo", lambda _stream, _sid, command, **_k: asked.append(command) or "")
    turn = SimpleNamespace(_approval_owner=(SimpleNamespace(sessions={"s": SimpleNamespace(event_stream=None)}), "s", 1))
    with session_sudo_prompt.sudo_prompt_scope(turn, None):
        sudo._prompt_for_sudo_password(5, command="sudo API_KEY= rm -rf build")
    assert asked == ["sudo API_KEY='' rm -rf build"]
    assert set(hook_prompts) == {"sudo API_KEY='' rm -rf build"}
