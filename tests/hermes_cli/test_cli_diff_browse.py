"""``/diff pick``: keyboard-only line picking into one unsent draft, driven through prompt_toolkit's
real input parser and key processor over a real git repository; without an interactive prompt the
command prints the plain diff with no keyboard controls."""

import asyncio
import contextlib
import io
import shutil
import subprocess

import pytest

from tests.waiting import async_wait_until

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git required")


@pytest.fixture
def repo(tmp_path, monkeypatch):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)
    git("init", "-q")
    git("config", "user.email", "fixture@example.invalid")
    git("config", "user.name", "Fixture")
    (tmp_path / "calc.txt").write_text("one\ntwo\nthree\n")
    git("add", "calc.txt")
    git("commit", "-q", "-m", "base")
    (tmp_path / "calc.txt").write_text("one\nTWO\nthree\n")
    return tmp_path


@pytest.fixture
def cli(monkeypatch, repo):
    from cli import HermesCLI

    monkeypatch.setenv("HERMES_DEFER_AGENT_STARTUP", "1")
    cli = HermesCLI(model="fixture", provider="openai-compat", api_key="fixture",
                    base_url="http://127.0.0.1:1/v1")
    cli._tui_init_run_state()
    cli._invalidate = lambda *a, **k: None
    monkeypatch.setenv("TERMINAL_CWD", str(repo))  # after init, which points it at the launch cwd
    return cli


def _drive(cli, script):
    from prompt_toolkit.application import Application
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.layout import Layout
    from prompt_toolkit.output import DummyOutput

    editor = cli._tui_build_input_area()
    editor.buffer.on_text_changed += cli._tui_on_text_changed  # paste collapsing, as the layout wires it
    cli._input_area = editor

    async def run():
        with create_pipe_input() as pipe:
            app = Application(layout=Layout(editor), key_bindings=cli._tui_build_key_bindings(),
                              input=pipe, output=DummyOutput())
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


@pytest.mark.parametrize(("finish", "drafted"), [("d", True), ("q", False), ("\x03", False)])
def test_keyboard_picks_lines_into_one_unsent_draft_or_cancels(cli, finish, drafted):
    async def script(pipe, editor):
        cli._handle_diff_command("/diff pick")
        assert cli._diff_browser is not None and cli._diff_browser.mode == "files"
        pipe.send_text("\r")  # open calc.txt; the cursor starts on its first line
        await async_wait_until(lambda: cli._diff_browser.mode == "lines", timeout=3.0, interval=0.01)
        # Save the context line, then the removed line and the added line; a stray letter is swallowed.
        pipe.send_text(" jx j ")
        await async_wait_until(lambda: len(cli._diff_browser.saved) == 3, timeout=3.0, interval=0.01)
        assert editor.text == ""  # the typed "x" never reached the composer
        pipe.send_text(finish)
        await async_wait_until(lambda: cli._diff_browser is None, timeout=3.0, interval=0.01)
        if drafted:
            # In full and editable, never collapsed into a [Pasted text] placeholder.
            assert editor.text == "calc.txt:1\n>  one\n\ncalc.txt:2 (removed)\n> -two\n\ncalc.txt:2\n> +TWO\n\n"
        else:
            assert editor.text == ""
        assert cli._pending_input.empty()  # nothing was submitted either way
    _drive(cli, script)


def test_without_an_interactive_prompt_pick_prints_the_plain_diff(cli):
    def printed(command):
        buf = io.StringIO()
        cli.console = None
        with contextlib.redirect_stdout(buf):
            cli._handle_diff_command(command)
        return buf.getvalue()

    cli._app = None
    plain, picked = printed("/diff"), printed("/diff pick")
    assert cli._diff_browser is None
    assert picked == plain and "-two" in picked and "+TWO" in picked
    assert "↑↓" not in picked
