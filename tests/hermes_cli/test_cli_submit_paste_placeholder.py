"""A collapsed paste must reach the model as its text, never as the placeholder.

``_tui_collapse_paste`` stores a large paste under ``~/.hermes/pastes`` and leaves
``[Pasted text #N: M lines -> file]`` in the buffer. That placeholder used to be expanded
only on the history copy, taken AFTER the payload had already been routed to
``_pending_input`` / steer / queue, so the model received a file reference instead of what
the user pasted. ``_tui_submit_buffer`` now inlines before it routes anything.

Binds the real ``HermesCLI._tui_submit_buffer`` and the real ``_inline_pastes`` onto a bare
object (no ``__init__``, so no real-home I/O); asserts on what actually landed on the queue.
"""

import queue
import types


class _FakeBuffer:
    def __init__(self, text=""):
        self.text = text
        self.cursor_position = len(text)
        self.resets = 0

    def insert_text(self, s):  # pragma: no cover - gestures not under test
        self.text += s

    def reset(self, append_to_history=False):
        self.resets += 1
        self.text = ""


def _make_cli(buffer_text, cli_mod):
    # Bind the real methods onto a bare object: constructing HermesCLI reads the real home,
    # which the suite's home-IO guard refuses.
    # CLIBacktrackMixin overrides _tui_submit_buffer and delegates to the base, so the whole
    # mixin object is bound rather than the one function.
    cli_obj = cli_mod.HermesCLI.__new__(cli_mod.HermesCLI)
    cli_obj._attached_images = []
    cli_obj._agent_running = False
    cli_obj._tui_multiline_shortcuts = True
    cli_obj._prompt_stash = types.SimpleNamespace()
    cli_obj._pending_input = queue.Queue()
    cli_obj._skip_paste_collapse = False
    cli_obj._tui_enter_inline_command = lambda event, text, has_images: False

    def _must_not_recollapse(*_a, **_k):
        raise AssertionError("submitting re-collapsed the already-expanded paste")

    cli_obj._tui_collapse_paste = _must_not_recollapse
    buf = _FakeBuffer(buffer_text)
    event = types.SimpleNamespace(app=types.SimpleNamespace(invalidate=lambda: None),
                                  current_buffer=buf)
    return cli_obj, event, buf


def test_collapsed_paste_reaches_pending_input_as_real_text(tmp_path, monkeypatch):
    # Imported inside the test: ``cli`` reads HERMES_HOME at import time, and only after the
    # per-test fixture is that the sandbox rather than the real home.
    import pm.environments

    # The install tree is the real checkout, so ``cli``'s boot would stat the REAL
    # ~/.hermes/manifest.json (which the home-IO guard refuses). Nothing under test reads it.
    monkeypatch.setattr(pm.environments, "_payload_manifest", lambda _root: None)
    import cli as cli_mod

    paste_file = tmp_path / "paste_7_120000.txt"
    paste_file.write_text("def handler(event):\n    return event.data\n", encoding="utf-8")
    placeholder = f"[Pasted text #7: 3 lines \u2192 {paste_file}]"

    cli_obj, event, buf = _make_cli(f"look at this:\n{placeholder}", cli_mod)

    cli_obj._tui_submit_buffer(event, buf)

    routed = cli_obj._pending_input.get_nowait()
    assert "[Pasted text #" not in routed, f"placeholder reached the model: {routed!r}"
    assert "def handler(event):" in routed
    assert "return event.data" in routed
    assert routed.startswith("look at this:")
    assert buf.resets == 1


def test_missing_paste_file_keeps_the_placeholder_visible_in_the_payload(tmp_path, monkeypatch):
    """A vanished paste file must not silently drop the user's input."""
    import cli as cli_mod

    placeholder = f"[Pasted text #8: 2 lines \u2192 {tmp_path / 'gone.txt'}]"
    cli_obj, event, buf = _make_cli(placeholder, cli_mod)

    cli_obj._tui_submit_buffer(event, buf)

    routed = cli_obj._pending_input.get_nowait()
    assert routed == placeholder
