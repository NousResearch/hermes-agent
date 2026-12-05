"""The classic CLI footer never paints prompt_toolkit's "Window too small..." placeholder.

Regression for #57393: a footer row appearing between the renderer's measure pass and the paint
pass (the agent thread starting a turn) made the root ``HSplit`` give up on the whole footer, on
any terminal size.
"""
import asyncio

import pytest
from prompt_toolkit.application import Application
from prompt_toolkit.data_structures import Size
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import FormattedTextControl, HSplit, Layout, Window
from prompt_toolkit.layout.dimension import Dimension
from prompt_toolkit.layout.screen import WritePosition
from prompt_toolkit.output.vt100 import Vt100_Output


class _Tty:
    encoding = "utf-8"

    def __init__(self):
        self.chunks = []

    def write(self, data):
        self.chunks.append(data)

    def flush(self):
        pass

    def isatty(self):
        return True

    def fileno(self):
        return 1

    @property
    def text(self):
        return "".join(self.chunks)


def _render_once(layout, kb, style, tty, rows=50, columns=200):
    """One non-full-screen frame through the same CPR-disabled vt100 output the CLI ships."""
    output = Vt100_Output(tty, lambda: Size(rows=rows, columns=columns), term="xterm-256color", enable_cpr=False)

    async def run():
        with create_pipe_input() as pipe:
            app = Application(layout=layout, key_bindings=kb, style=style, full_screen=False,
                              input=pipe, output=output)
            painted = asyncio.Event()
            app.after_render += lambda _: painted.set()
            task = asyncio.create_task(app.run_async())
            await asyncio.wait_for(painted.wait(), 5)
            screen = app.renderer.last_rendered_screen
            app.exit()
            await asyncio.wait_for(task, 3)
            assert screen is not None
            return ["".join(screen.data_buffer[y][x].char for x in range(columns)) for y in range(screen.height)]

    return asyncio.run(run())


def test_footer_survives_a_row_appearing_between_measure_and_paint(monkeypatch):
    monkeypatch.setenv("HERMES_DEFER_AGENT_STARTUP", "1")
    from cli import HermesCLI

    cli = HermesCLI(model="fixture", provider="openai-compat", api_key="fixture", base_url="http://127.0.0.1:1/v1")
    cli._tui_init_run_state()
    kb = KeyBindings()
    layout, style = cli._tui_build_layout(kb)
    root = layout.container

    measured = HSplit.preferred_height

    def measure_then_agent_starts(self, width, max_available_height):
        dimension = measured(self, width, max_available_height)
        if self is root:
            # The agent thread flips these right after the renderer measured the footer.
            cli._agent_running = True
            cli._spinner_text = "⠋ Thinking..."
        return dimension

    monkeypatch.setattr(HSplit, "preferred_height", measure_then_agent_starts)
    tty = _Tty()
    _render_once(layout, kb, style, tty)

    assert "Window too small" not in tty.text
    assert "❯" in tty.text, "the composer prompt must survive the frame"


def test_footer_split_clips_from_the_top_when_minimums_overflow():
    from prompt_toolkit.application import DummyApplication, set_app

    from hermes_cli.cli_footer_split import FooterSplit

    top, middle, bottom = (Window(height=Dimension.exact(1)) for _ in range(3))
    split = FooterSplit([top, middle, bottom])
    with set_app(DummyApplication()):
        sizes = split._divide_heights(WritePosition(0, 0, 80, 2))

    # ``_all_children`` interleaves zero-height padding windows between the three children.
    assert sizes == [0, 0, 1, 0, 1], "composer-side rows keep their height; the late top row is clipped"


@pytest.mark.parametrize("preview_open", [True, False])
def test_modern_composer_puts_activity_and_preview_above_the_rule(monkeypatch, preview_open):
    from cli import HermesCLI
    from hermes_cli import cli_modern_layout as layout

    cli = HermesCLI.__new__(HermesCLI)
    cli._agent_running = True
    cli._cli_stream_preview_lines = 5
    cli._cli_stream_preview_open = preview_open
    cli._cli_stream_preview = "Live thinking text"
    cli._spinner_text = "Waiting for the provider"
    monkeypatch.setattr(cli, "_get_status_bar_session_title", lambda: "Session title")
    monkeypatch.setattr(cli, "_get_tui_terminal_width", lambda: 80)
    kb = KeyBindings()
    top, bottom = layout.modern_input_rules(cli, kb)
    tty = _Tty()
    composer = Window(FormattedTextControl("❯ prompt"), height=1)
    lines = _render_once(Layout(HSplit([top, composer, bottom])), kb, None, tty, columns=80)
    row, activity = next((i, line) for i, line in enumerate(lines) if "Waiting for the provider" in line)
    if preview_open:
        assert "Live thinking text" in lines[row + 1]
    else:
        assert "Live thinking text" not in tty.text
    assert "Session title" in activity
    assert "─" not in activity
    divider_row = row + (2 if preview_open else 1)
    assert lines[divider_row] == "─" * 80
    assert lines[divider_row + 1].startswith("❯ prompt")


@pytest.mark.parametrize("custom_keys", [False, True])
def test_inline_preview_resizes_and_scrolls_with_configured_keys(monkeypatch, tmp_path, custom_keys):
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.buffer import Buffer
    from prompt_toolkit.layout import BufferControl

    from cli import HermesCLI
    from hermes_cli.cli_config_load import load_cli_config
    from hermes_cli import cli_modern_layout as layout

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("cli._hermes_home", tmp_path)
    shortcuts = ("  cli_stream_preview_keys: {toggle: f6, full_height: alt+z, scroll_up: ctrl+up, scroll_down: ctrl+down}\n"
                 if custom_keys else "")
    (tmp_path / "config.yaml").write_text("display:\n  cli_stream_preview_lines: 2\n" + shortcuts)
    monkeypatch.setattr("cli.CLI_CONFIG", load_cli_config())
    monkeypatch.setattr("cli._configure_output_history", lambda **_: None)
    monkeypatch.setattr(layout, "_ACTIVE", True)
    cli = HermesCLI.__new__(HermesCLI)
    cli._init_display_options(verbose=False, compact=False)
    cli._agent_running = True
    cli._vim_mode = False
    cli._cli_stream_preview = "thought one\nthought two\nthought three\nthought four"
    cli._spinner_text = "Waiting for the provider"
    monkeypatch.setattr(cli, "_get_status_bar_session_title", lambda: "")
    monkeypatch.setattr(cli, "_get_tui_terminal_width", lambda: 80)
    monkeypatch.delenv("PROMPT_TOOLKIT_NO_CPR", raising=False)
    tty = _Tty()
    output = Vt100_Output(tty, lambda: Size(rows=24, columns=80), term="xterm-256color", enable_cpr=False)
    monkeypatch.setattr("cli._select_classic_cli_pt_output", lambda _: output)
    kb = KeyBindings()
    top, bottom = layout.modern_input_rules(cli, kb)
    composer = Window(BufferControl(buffer=Buffer()), height=1)
    prompt_layout = Layout(HSplit([top, composer, bottom]), focused_element=composer)
    toggle, full, up, down = ("\x1b[17~", "\x1bz", "\x1b[1;5A", "\x1b[1;5B") if custom_keys else (
        "\t", "\x1bf", "\x1b[1;3A", "\x1b[1;3B")

    async def run():
        with create_pipe_input() as pipe, create_app_session(input=pipe):
            app = cli._tui_build_application(prompt_layout, kb, None)
            frames = asyncio.Queue()

            def capture(_):
                screen = app.renderer.last_rendered_screen
                if screen is not None:
                    frames.put_nowait(["".join(screen.data_buffer[y][x].char for x in range(80)).rstrip()
                                       for y in range(screen.height)])

            async def wait_for_frame(predicate):
                while True:
                    lines = await asyncio.wait_for(frames.get(), 3)
                    if predicate(lines):
                        return lines

            app.after_render += capture
            task = asyncio.create_task(app.run_async())
            try:
                await wait_for_frame(lambda _: True)
                pipe.send_text(toggle)
                rows = await wait_for_frame(lambda rows: "thought four" in rows)
                assert "\x1b[6n" not in tty.text
                thought_row = rows.index("thought four")
                pipe.send_text(up)
                scrolled = await wait_for_frame(lambda rows: "thought two" in rows)
                assert scrolled[thought_row - 1:thought_row + 1] == ["thought two", "thought three"]
                assert scrolled[thought_row + 1] == "─" * 80

                cli._cli_stream_preview += "\nthought five"
                app.invalidate()
                redrawn = await wait_for_frame(lambda _: True)
                assert redrawn[thought_row - 1:thought_row + 2] == scrolled[thought_row - 1:thought_row + 2]
                pipe.send_text(down * 2)
                await wait_for_frame(lambda rows: "thought five" in rows)

                cli._cli_stream_preview += "".join(f"\nthought {n}" for n in range(6, 29))
                pipe.send_text(full)
                expanded = await wait_for_frame(lambda rows: "thought 28" in rows)
                assert len(expanded) == 24
                assert expanded[1:21] == [f"thought {n}" for n in range(9, 29)]
                assert expanded[21] == "─" * 80
                assert "\x1b[?1049h" in tty.text
                pipe.send_text(up)
                await wait_for_frame(lambda rows: "thought 8" in rows and "thought 28" not in rows)
                pipe.send_text(down)
                await wait_for_frame(lambda rows: "thought 28" in rows)

                pipe.send_text(full)
                compact = await wait_for_frame(lambda rows: len(rows) < 24)
                assert compact[1:3] == ["thought 27", "thought 28"]
                assert "\x1b[?1049l" in tty.text
                pipe.send_text(toggle)
                await wait_for_frame(lambda rows: "thought 28" not in rows)
                assert "\x1b[?1000h" not in tty.text
                assert "\x1b[?1006h" not in tty.text
            finally:
                app.exit()
                await asyncio.wait_for(task, 3)

    asyncio.run(run())
