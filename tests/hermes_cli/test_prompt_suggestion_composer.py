"""The classic CLI composer paints the next-prompt suggestion as its placeholder and Tab / Right take it,
driven through prompt_toolkit's real input parser and key processor. Nothing is ever sent for the user."""
import asyncio
from types import SimpleNamespace

import pytest

from hermes_cli import gateway_tools_notify, prompt_suggestion
from hermes_cli.gateway_connection import SessionState
from tests.waiting import async_wait_until

SUGGESTED = "run the tests"


@pytest.fixture
def state():
    state = SessionState("sid")
    for kind, payload in (("message.start", {"turn_id": "t1"}), ("message.complete", {}),
                          ("prompt.suggestion", {"text": SUGGESTED, "turn_id": "t1"})):
        state.apply_event(kind, payload)
    return state


@pytest.fixture
def cli(monkeypatch, state):
    from cli import HermesCLI

    monkeypatch.setenv("HERMES_DEFER_AGENT_STARTUP", "1")
    cli = HermesCLI(model="fixture", provider="openai-compat", api_key="fixture", base_url="http://127.0.0.1:1/v1")
    cli._tui_init_run_state()
    cli.session_id = "sid"
    cli.conversation_history = [{"role": "user", "content": "ALPHA"}, {"role": "assistant", "content": "a1"}]
    cli._invalidate = lambda *a, **k: None
    store = SimpleNamespace(connection=SimpleNamespace(states={"sid": state}))
    monkeypatch.setattr(gateway_tools_notify, "gateway_store", lambda _cli: store)
    return cli


async def _until(predicate):
    await async_wait_until(predicate, timeout=3.0, interval=0.01)


def _drive(cli, script):
    from prompt_toolkit.application import Application
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.layout import Layout
    from prompt_toolkit.output import DummyOutput

    editor = cli._tui_build_input_area()
    cli._input_area = editor

    async def run():
        with create_pipe_input() as pipe:
            app = Application(layout=Layout(editor), key_bindings=cli._tui_build_key_bindings(),
                              input=pipe, output=DummyOutput())
            app.key_processor.after_key_press += cli._backtrack_after_key_press
            cli._app = app
            painted = asyncio.Event()
            app.after_render += lambda _: painted.set()
            task = asyncio.create_task(app.run_async())
            await asyncio.wait_for(painted.wait(), 3)
            try:
                await script(pipe, editor)
            finally:
                app.exit()
                await task
    asyncio.run(run())


def _sent(cli):
    with cli._pending_input.mutex:
        return list(cli._pending_input.queue)


def test_the_idle_empty_composer_paints_it_with_its_key_hint(cli):
    assert cli._tui_placeholder_text().startswith(SUGGESTED)
    assert cli._tui_placeholder_text().endswith(prompt_suggestion.KEY_HINT)


def test_busy_or_a_blocking_prompt_paints_the_usual_placeholder_instead(cli):
    cli._agent_running = True
    assert SUGGESTED not in cli._tui_placeholder_text()
    cli._agent_running = False
    cli._clarify_state = {"question": "?", "choices": []}
    assert prompt_suggestion.painted_suggestion(cli) is None
    cli._clarify_state = None
    cli._attached_images.append("/tmp/x.png")
    assert prompt_suggestion.painted_suggestion(cli) is None


def test_a_long_suggestion_fits_the_one_row_composer(cli, state):
    state.apply_event("message.start", {"turn_id": "t2"})
    state.apply_event("message.complete", {})
    state.apply_event("prompt.suggestion", {"text": "word " * 40, "turn_id": "t2"})
    text = prompt_suggestion.placeholder(cli, 30)
    assert len(text) <= 30 and text.endswith("…  " + prompt_suggestion.KEY_HINT)


@pytest.mark.parametrize("key", ["\t", "\x1b[C"])
def test_tab_or_right_makes_it_the_draft_with_the_caret_at_its_end_and_sends_nothing(cli, key):
    async def script(pipe, editor):
        pipe.send_text(key)
        await _until(lambda: editor.text == SUGGESTED)
        assert editor.buffer.cursor_position == len(SUGGESTED)
        assert _sent(cli) == []
        assert prompt_suggestion.painted_suggestion(cli) is None  # the draft is no longer empty
    _drive(cli, script)


def test_enter_on_the_empty_composer_never_sends_the_suggestion(cli):
    async def script(pipe, editor):
        pipe.send_text("\r")
        pipe.send_text("x")
        await _until(lambda: editor.text == "x")  # Enter was handled before the next key
        assert not any(SUGGESTED in str(item) for item in _sent(cli))
    _drive(cli, script)


def test_typing_hides_it_and_clearing_the_draft_shows_it_again(cli):
    async def script(pipe, editor):
        pipe.send_text("a")
        await _until(lambda: editor.text == "a")
        assert prompt_suggestion.painted_suggestion(cli) is None
        pipe.send_text("\x7f")
        await _until(lambda: editor.text == "")
        assert prompt_suggestion.painted_suggestion(cli) == SUGGESTED
    _drive(cli, script)


def test_right_with_a_draft_moves_the_caret_as_before(cli):
    async def script(pipe, editor):
        editor.buffer.text = "ab"
        editor.buffer.cursor_position = 0
        pipe.send_text("\x1b[C")
        await _until(lambda: editor.buffer.cursor_position == 1)
        assert editor.text == "ab"
    _drive(cli, script)


def test_esc_hides_it_until_the_next_turn_and_still_primes_browse(cli, state):
    async def script(pipe, editor):
        pipe.send_text("\x1b")
        await _until(lambda: cli._backtrack_primed is not None)
        assert prompt_suggestion.painted_suggestion(cli) is None
        pipe.send_text("\t")  # nothing painted: Tab does what it always did
        await _until(lambda: cli._backtrack_primed is None)
        assert editor.text == ""
        state.apply_event("message.start", {"turn_id": "t2"})
        state.apply_event("message.complete", {})
        state.apply_event("prompt.suggestion", {"text": "next one", "turn_id": "t2"})
        assert prompt_suggestion.painted_suggestion(cli) == "next one"
    _drive(cli, script)


def test_without_a_gateway_session_nothing_is_painted(cli, monkeypatch):
    monkeypatch.setattr(gateway_tools_notify, "gateway_store", lambda _cli: None)
    assert prompt_suggestion.painted_suggestion(cli) is None
    assert SUGGESTED not in cli._tui_placeholder_text()


def test_match_as_you_type_completes_matching_prefix_with_tab(cli):
    async def script(pipe, editor):
        prefix = SUGGESTED[:4].lower()
        pipe.send_text(prefix)
        await _until(lambda: editor.text == prefix)
        assert prompt_suggestion.inline_suffix(cli, editor.buffer) == SUGGESTED[4:]
        pipe.send_text("\t")
        await _until(lambda: editor.text == prefix + SUGGESTED[4:])
        assert not _sent(cli)
    _drive(cli, script)


def test_match_as_you_type_right_arrow_mid_draft_moves_caret_without_accepting(cli):
    async def script(pipe, editor):
        prefix = SUGGESTED[:4]
        editor.buffer.text = prefix
        editor.buffer.cursor_position = 1
        pipe.send_text("\x1b[C")
        await _until(lambda: editor.buffer.cursor_position == 2)
        assert editor.text == prefix
    _drive(cli, script)


def test_match_as_you_type_right_arrow_at_end_accepts_inline_suffix(cli):
    async def script(pipe, editor):
        prefix = SUGGESTED[:4]
        pipe.send_text(prefix)
        await _until(lambda: editor.text == prefix)
        pipe.send_text("\x1b[C")
        await _until(lambda: editor.text == SUGGESTED)
        assert not _sent(cli)
    _drive(cli, script)


def test_match_as_you_type_left_then_tab_never_inserts_cached_suffix_mid_draft(cli):
    async def script(pipe, editor):
        prefix = SUGGESTED[:4]
        pipe.send_text(prefix)
        await _until(lambda: editor.text == prefix)
        pipe.send_text("\x1b[D\t")
        await _until(lambda: editor.buffer.cursor_position == len(prefix) - 1)
        assert editor.text == prefix
    _drive(cli, script)


def test_match_as_you_type_esc_dismisses_inline_suffix(cli):
    async def script(pipe, editor):
        prefix = SUGGESTED[:4]
        pipe.send_text(prefix)
        await _until(lambda: editor.text == prefix)
        assert prompt_suggestion.inline_suffix_at_end(cli, editor.buffer) == SUGGESTED[4:]
        pipe.send_text("\x1b")
        await _until(lambda: prompt_suggestion.inline_suffix_at_end(cli, editor.buffer) is None)
        assert editor.text == prefix
    _drive(cli, script)


def test_cli_dismiss_and_accept_route_feedback_through_gateway_rpc(cli):
    import threading

    seen = []
    done = threading.Event()

    class _Conn:
        def call(self, method, **kwargs):
            seen.append((method, kwargs))
            done.set()
            return {"ok": True}

    from types import SimpleNamespace

    cli.agent = SimpleNamespace(connection=_Conn(), session_id="sess-1")

    assert prompt_suggestion.dismiss(cli) is True
    assert done.wait(timeout=2.0)
    assert seen == [
        (
            "prompt_suggestion.feedback",
            {"session_id": "sess-1", "action": "dismiss", "text": SUGGESTED, "turn_id": "t1"},
        )
    ]
