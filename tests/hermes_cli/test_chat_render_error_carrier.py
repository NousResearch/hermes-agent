"""Bare ``error`` turn results must render diagnostic text in interactive chat."""

from __future__ import annotations

import queue
from types import SimpleNamespace
from unittest.mock import MagicMock

from hermes_cli.cli_chat_turn_mixin import CLIChatTurnMixin


class _Stub(CLIChatTurnMixin):
    def __init__(self):
        self._interrupt_queue = queue.Queue()
        self._pending_input = queue.Queue()
        self._voice_tts = None
        self._voice_continuous = False
        self.agent = MagicMock(max_iterations=500, provider="openrouter", model="x")
        self.provider = "openrouter"
        self.model = "x"
        self.rendered = []
        self._chat_print_reasoning_box = lambda turn: None
        self._chat_print_response_panel = lambda turn, response: self.rendered.append(response)
        self._emit_focus_recovery_line = lambda: None
        self._ring_bell = lambda **kwargs: None
        self._chat_resolve_interrupt = lambda turn, agent_thread, interrupt_msg, response: (None, False)


class _RealPanelStub(_Stub):
    """The real ``_chat_print_response_panel`` with a streaming box already opened."""

    def __init__(self):
        super().__init__()
        del self._chat_print_response_panel
        self.show_reasoning = False
        self.final_response_markdown = "raw"
        self._last_turn_interrupted = False
        self._modern_layout = False
        self._streamed_text_this_turn = ""
        self._stream_started = True
        self._stream_box_opened = True
        self._scrollback_box_width = lambda: 100


def test_bare_error_with_empty_response_renders_diagnostic_text():
    cli = _Stub()
    turn = SimpleNamespace(
        result={"final_response": "", "error": "provider unavailable"},
        mute_notification_reply=False,
        use_streaming_tts=False,
    )

    response = cli._chat_render_turn(turn, MagicMock(), None)

    assert response
    assert "provider unavailable" in response
    assert cli.rendered == [response]


def test_empty_interrupted_turn_keeps_interruption_semantics():
    """The shared classifier's ``interrupted`` verdict also carries ``completed=False``: an empty
    interrupted turn is a cancellation, not a failure to synthesize copy for, and continuous voice
    must keep listening (tests/gateway/test_turn_outcome_parity.py's interrupted row)."""
    cli = _Stub()
    cli._voice_continuous = True
    turn = SimpleNamespace(
        result={"final_response": "", "completed": False, "interrupted": True},
        mute_notification_reply=False,
        use_streaming_tts=False,
    )

    response = cli._chat_render_turn(turn, MagicMock(), None)

    assert response == ""
    assert cli.rendered == [""]
    assert cli._voice_continuous is True


def test_synthesized_diagnostic_reaches_real_panel_with_stream_box_open(monkeypatch):
    """The synthesized diagnostic must reach the screen, not just the stub's panel: the real
    response panel decides separately whether an already-open streaming box hides the reply."""
    import cli as cli_module

    cli = _Stub()
    turn = SimpleNamespace(
        result={"final_response": "", "error": "provider unavailable"},
        mute_notification_reply=False,
        use_streaming_tts=False,
    )
    diagnostic = cli._chat_render_turn(turn, MagicMock(), None)
    assert "provider unavailable" in diagnostic

    printed = []
    monkeypatch.setattr(cli_module, "ChatConsole", lambda: SimpleNamespace(print=printed.append))
    monkeypatch.setattr(cli_module, "_cprint", lambda s="": None)
    panel = _RealPanelStub()
    panel._chat_print_response_panel(turn, diagnostic)

    assert printed, "the open stream box suppressed the synthesized diagnostic"
    assert "provider unavailable" in printed[0].renderable.plain
