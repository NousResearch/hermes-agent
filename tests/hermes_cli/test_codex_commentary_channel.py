"""Classic CLI must consume first-class commentary rather than the reasoning fallback."""

from types import SimpleNamespace

import pytest


@pytest.fixture
def cli_shell(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    import cli as cli_mod

    shell = cli_mod.HermesCLI.__new__(cli_mod.HermesCLI)
    shell.show_reasoning = False
    shell.show_timestamps = False
    shell.streaming_enabled = True
    shell.verbose = False
    shell.tool_progress_mode = "all"
    shell.final_response_markdown = "raw"
    shell._app = None
    shell._held_status_lines = []
    shell._reasoning_shown_this_turn = False
    shell._reset_stream_state()
    shell._scrollback_box_width = lambda width=None: 100
    printed = []
    monkeypatch.setattr(cli_mod, "_cprint", lambda text="", **kwargs: printed.append(str(text)))
    monkeypatch.setitem(cli_mod.CLI_CONFIG, "display", {})
    return shell, printed, cli_mod


@pytest.mark.parametrize("show_reasoning", [False, True])
@pytest.mark.parametrize("streaming_enabled", [False, True])
def test_commentary_renders_as_assistant_independently_of_reasoning_and_streaming(
    cli_shell, show_reasoning, streaming_enabled,
):
    shell, printed, _ = cli_shell
    shell.show_reasoning = show_reasoning
    shell.streaming_enabled = streaming_enabled
    if show_reasoning:
        shell._stream_reasoning_delta("Reasoning summary.")

    callback = shell._current_interim_assistant_callback()
    assert callable(callback)
    callback("I'll inspect the file.")

    output = "\n".join(printed)
    assert output.count("I'll inspect the file.") == 1
    # The interim must be a normal response box, not text in the dim reasoning box.
    assert "╭" in output
    if show_reasoning:
        assert output.index("└") < output.index("I'll inspect the file.")
    else:
        assert " Reasoning " not in output
    assert shell._reasoning_box_opened is False
    assert shell._stream_started is False
    assert shell._stream_box_opened is False
    assert shell._stream_box_live is False

    # A subsequent answer must not be swallowed as an already-rendered final.
    shell._stream_delta("The file is correct.")
    shell._stream_delta(None)
    output = "\n".join(printed)
    assert output.count("I'll inspect the file.") == 1
    assert output.count("The file is correct.") == 1


def test_tool_progress_off_keeps_interim_consumer(cli_shell):
    shell, printed, _ = cli_shell
    shell.tool_progress_mode = "off"

    assert callable(shell._current_interim_assistant_callback())
    assert printed == []


def test_parseable_quiet_suppresses_interim_output(cli_shell):
    shell, printed, _ = cli_shell
    shell.agent = SimpleNamespace(suppress_status_output=True)

    shell._on_interim_assistant("Must stay out of -Q stdout.")

    assert printed == []
    assert shell._stream_started is False


def test_explicit_interim_opt_out_does_not_install_consumer(cli_shell):
    shell, printed, cli_mod = cli_shell
    cli_mod.CLI_CONFIG["display"] = {"interim_assistant_messages": False}

    assert shell._current_interim_assistant_callback() is None
    assert printed == []


def test_already_streamed_interim_is_not_printed_twice(cli_shell):
    shell, printed, _ = cli_shell
    shell._stream_delta("Already visible.")
    shell._on_interim_assistant("Already visible.", already_streamed=True)
    shell._stream_delta(None)

    assert "\n".join(printed).count("Already visible.") == 1


@pytest.mark.parametrize("text", [None, "", " \n\t"])
def test_empty_interim_does_not_open_a_box(cli_shell, text):
    shell, printed, _ = cli_shell
    shell._on_interim_assistant(text)
    assert printed == []
    assert shell._stream_started is False


def test_interim_sanitizes_terminal_control_sequences(cli_shell):
    shell, printed, _ = cli_shell
    shell._on_interim_assistant("\x1b[2JVisible progress.")
    output = "\n".join(printed)
    assert "Visible progress." in output
    assert "\x1b[2J" not in output


@pytest.mark.parametrize("streaming_enabled", [False, True])
def test_init_agent_installs_interim_consumer_even_without_reasoning(cli_shell, monkeypatch, streaming_enabled):
    _, _, cli_mod = cli_shell
    from hermes_cli import gateway_agent
    from agent import credits_tracker

    shell = cli_mod.HermesCLI(compact=True)
    shell.show_reasoning = False
    shell.streaming_enabled = streaming_enabled
    shell._session_db = object()
    shell._resumed = False
    shell.conversation_history = []
    shell._install_tool_callbacks = lambda: None
    shell._ensure_runtime_credentials = lambda: True
    shell._ensure_gateway_session = lambda: None
    monkeypatch.setattr(credits_tracker, "seed_credits_at_session_start", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli_mod, "_active_agent_ref", None)
    captured = {}

    def fake_agent(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace()

    monkeypatch.setattr(gateway_agent, "GatewayAgent", fake_agent)
    assert shell._init_agent(runtime_override={
        "provider": "openai-codex", "api_mode": "codex_responses",
        "base_url": "https://chatgpt.com/backend-api/codex", "api_key": "test-key",
    }) is True
    assert captured["reasoning_callback"] is None
    assert captured["interim_assistant_callback"] == shell._on_interim_assistant
    assert (captured["stream_delta_callback"] is not None) is streaming_enabled


@pytest.mark.parametrize("streaming_enabled", [False, True])
@pytest.mark.parametrize("delivery", ["live", "gap-before-deltas", "gap-after-deltas"])
def test_gateway_commentary_seal_reaches_the_cli_once_with_distinct_final(
    cli_shell, monkeypatch, streaming_enabled, delivery,
):
    """Drive the real viewer and CLI renderer; only the wire peer is scripted."""
    from hermes_cli.gateway_agent import GatewayAgent
    from hermes_cli.gateway_connection import GatewayConnection
    from tests.hermes_cli.test_gateway_agent import SID, FakeClient, connect_with, frame

    shell, printed, _ = cli_shell
    shell.streaming_enabled = streaming_enabled
    shell._last_turn_interrupted = False
    shell._spinner_text = ""
    shell._invalidate = lambda *a, **k: None
    shell._streamed_text_this_turn = ""
    commentary = "I'll inspect the file."
    final = "The file is correct."
    deltas = [frame("message.delta", {"text": "I'll inspect"}),
              frame("message.delta", {"text": " the file."})]
    continuation = [frame("message.interim", {"text": commentary, "already_streamed": True}),
                    frame("message.delta", {"text": None}),
                    frame("message.delta", {"text": final}),
                    frame("message.complete", {"text": final, "outcome": "completed"})]
    gap = frame("session.replay_gap", {}, admission=None)
    script = (deltas + continuation if delivery == "live" else
              [gap] if delivery == "gap-before-deltas" else deltas + [gap])
    client = FakeClient(script, result={"final_response": final, "completed": True})
    if delivery != "live":
        original_rpc = client.rpc

        async def rpc(method, **params):
            if method == "session.resume":
                for event in continuation:
                    await client.events.put(event)
                return {"pending": [{"admission_id": "adm-1", "status": "started"}]}
            return await original_rpc(method, **params)

        monkeypatch.setattr(client, "rpc", rpc)

    connection = GatewayConnection(connect=connect_with(client))
    connection.start(5)
    connection.state(SID)
    try:
        shell.agent = GatewayAgent(
            connection=connection, session_id=SID,
            stream_delta_callback=shell._stream_delta if streaming_enabled else None,
            interim_assistant_callback=shell._current_interim_assistant_callback(),
        )
        shell.agent.reply_before_card_callback = shell._reply_before_card
        result = shell.agent.run_conversation("Check the file.")
        assert not result["failed"] and result["final_response"] == final
        assert not result["response_previewed"]
        # Match the real CLI settlement, including the non-streamed final's panel.
        shell._flush_stream()
        shell._chat_print_response_panel(
            SimpleNamespace(result=result, use_streaming_tts=False, box_opened=False), final,
        )
    finally:
        connection.close()

    output = "\n".join(printed)
    assert output.count(commentary) == 1, output
    assert output.count(final) == 1, output
    assert output.index(commentary) < output.index(final)
