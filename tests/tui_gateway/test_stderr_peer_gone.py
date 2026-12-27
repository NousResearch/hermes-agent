"""Same-process stderr writes must survive a peer-closed stderr.

The TUI gateway's stderr is a pipe to the TUI parent. When that parent goes away the next
diagnostic write raises ``BrokenPipeError`` or ``ValueError("I/O operation on closed file.")``
— the PEER is gone, not the host — and an unguarded write took the whole gateway down
(upstream #68614). Every same-process stderr write now goes through
``tui_gateway.transport.write_stderr``, which swallows exactly the peer-gone failures and
still lets genuine host faults (``UnicodeEncodeError``, ``ENOSPC``, ``EACCES``) surface.

Each diagnostic below is driven with a CLOSED stderr and must complete without raising.
"""

import errno
import os
import signal
import sys
import threading
import types

import pytest

from tui_gateway import agent_factory, entry, server, session_notifications
from tui_gateway.prompt_turn import _TurnRun
from tui_gateway.transport import write_stderr


class _BrokenPipeStream:
    """A stderr whose write fails the way a closed pipe does."""

    def write(self, text):
        raise BrokenPipeError(errno.EPIPE, "Broken pipe")

    def flush(self):
        pass


class _RecordingPeerGoneStream:
    """Records what was written, then fails the way a closed pipe does."""

    def __init__(self):
        self.written = []

    def write(self, text):
        self.written.append(text)
        raise BrokenPipeError(errno.EPIPE, "Broken pipe")

    def flush(self):
        pass


class _NoTimer:
    """Stand-in for ``threading.Timer`` so a signal handler does not arm a real timer."""

    def __init__(self, interval, function):
        self.daemon = False

    def start(self):
        pass


def _closed_stderr(monkeypatch):
    """Point ``sys.stderr`` at a closed file: writing raises
    ``ValueError('I/O operation on closed file.')`` — what the TUI parent's exit did."""
    stream = open(os.devnull, "w")
    stream.close()
    monkeypatch.setattr(sys, "stderr", stream)
    return stream


def _failing_stderr(monkeypatch, exc):
    """Point ``sys.stderr`` at a stream whose write always raises *exc*."""

    class _Stream:
        def write(self, text):
            raise exc

        def flush(self):
            pass

    monkeypatch.setattr(sys, "stderr", _Stream())


def _agent():
    return types.SimpleNamespace(
        provider="openai", model="gpt-4o", requested_provider="", api_mode="")


def _installed(name):
    """server.py installs the split-module functions at runtime; getattr says so honestly."""
    return getattr(server, name)


@pytest.fixture
def crash_log(tmp_path, monkeypatch):
    """Keep the crash log inside the test's temp dir.

    These diagnostics append to the gateway crash log; a test must never write to the real
    HERMES_HOME, and the log must also prove the code path really ran.
    """
    path = tmp_path / "tui_gateway_crash.log"
    monkeypatch.setattr("tui_gateway.server._CRASH_LOG", str(path))
    monkeypatch.setattr("tui_gateway.entry._CRASH_LOG", str(path))
    return path


# ── The helper's contract ─────────────────────────────────────────────────────────────

def test_write_stderr_writes_the_message(monkeypatch):
    written = []

    class _Stream:
        def write(self, text):
            written.append(text)

        def flush(self):
            pass

    monkeypatch.setattr(sys, "stderr", _Stream())
    write_stderr("diagnostic")
    assert "".join(written) == "diagnostic\n"


def test_write_stderr_swallows_closed_file(monkeypatch):
    _closed_stderr(monkeypatch)
    write_stderr("diagnostic")  # peer gone: must not raise


def test_write_stderr_swallows_broken_pipe(monkeypatch):
    monkeypatch.setattr(sys, "stderr", _BrokenPipeStream())
    write_stderr("diagnostic")  # peer gone: must not raise


@pytest.mark.parametrize("err", [errno.EPIPE, errno.ECONNRESET, errno.EBADF, errno.ESHUTDOWN])
def test_write_stderr_swallows_peer_gone_oserror(monkeypatch, err):
    _failing_stderr(monkeypatch, OSError(err, os.strerror(err)))
    write_stderr("diagnostic")  # peer gone: must not raise


def test_write_stderr_reraises_unicode_encode_error(monkeypatch):
    _failing_stderr(monkeypatch, UnicodeEncodeError("utf-8", "x", 0, 1, "not encodable"))
    with pytest.raises(UnicodeEncodeError):
        write_stderr("diagnostic")


@pytest.mark.parametrize("err", [errno.ENOSPC, errno.EACCES])
def test_write_stderr_reraises_genuine_host_error(monkeypatch, err):
    _failing_stderr(monkeypatch, OSError(err, os.strerror(err)))
    with pytest.raises(OSError):
        write_stderr("diagnostic")


def test_write_stderr_without_a_stderr_is_a_noop(monkeypatch):
    monkeypatch.setattr(sys, "stderr", None)
    write_stderr("diagnostic")  # no stderr at all: nothing to write to, nothing to lose


# ── Every same-process diagnostic, driven with a closed stderr ────────────────────────

def test_log_exit_survives_closed_stderr(monkeypatch, crash_log):
    _closed_stderr(monkeypatch)
    entry._log_exit("stdin EOF (peer closed)")
    assert "gateway exit" in crash_log.read_text()


def test_log_signal_survives_closed_stderr(monkeypatch, crash_log):
    _closed_stderr(monkeypatch)
    monkeypatch.setattr("tui_gateway.server._shutdown_sessions", lambda: None)
    monkeypatch.setattr(
        entry, "threading", types.SimpleNamespace(_active={}, Timer=_NoTimer))
    with pytest.raises(SystemExit):
        entry._log_signal(signal.SIGTERM, None)
    assert "SIGTERM received" in crash_log.read_text()


def test_record_crash_survives_closed_stderr(monkeypatch, crash_log):
    _closed_stderr(monkeypatch)
    server._record_crash("unhandled", ValueError, ValueError("boom"), None)
    assert "unhandled" in crash_log.read_text()


def test_hook_failure_survives_closed_stderr(monkeypatch):
    _closed_stderr(monkeypatch)
    _installed("_hook_failure")("image attach", RuntimeError("boom"))


def test_notif_log_failure_survives_closed_stderr(monkeypatch):
    _closed_stderr(monkeypatch)
    _installed("_notif_log_failure")("notification", RuntimeError("boom"))


def test_tui_notice_survives_closed_stderr(monkeypatch):
    _closed_stderr(monkeypatch)
    _installed("_tui_notice")("notice")


def test_commit_turn_history_mismatch_survives_closed_stderr(monkeypatch):
    _closed_stderr(monkeypatch)
    session = {"history": [], "history_lock": threading.Lock(), "history_version": 7}
    result = {"messages": [{"role": "assistant", "content": "hi"}]}
    warning = _installed("_commit_turn_history")(session, result, [], 3)
    assert warning is not None


def test_route_turn_images_decision_failure_survives_closed_stderr(monkeypatch):
    _closed_stderr(monkeypatch)

    def _boom(agent):
        raise RuntimeError("no routing identity")

    monkeypatch.setattr("tui_gateway.server._active_image_routing_identity", _boom)
    assert _installed("_route_turn_images")(_agent(), "hello", []) == "hello"


def test_route_turn_images_skipped_attachment_survives_closed_stderr(monkeypatch):
    from agent import image_routing, media_input
    from hermes_cli import config

    stream = _RecordingPeerGoneStream()
    monkeypatch.setattr(sys, "stderr", stream)
    monkeypatch.setattr("tui_gateway.server._active_image_routing_identity",
                        lambda agent: ("openai", "gpt-4o"))
    monkeypatch.setattr(config, "load_config", lambda *a, **k: {})
    monkeypatch.setattr(image_routing, "decide_image_input_mode", lambda *a, **k: "native")
    monkeypatch.setattr(media_input, "decide_media_input_mode", lambda *a, **k: "text")
    parts = [{"type": "text", "text": "hi"},
             {"type": "image_url", "image_url": {"url": "https://example.invalid/a.png"}}]
    monkeypatch.setattr(
        media_input, "build_native_media_parts",
        lambda *a, **k: (parts, [("a.png", "unsupported format")]))
    result = _installed("_route_turn_images")(_agent(), "hello", ["a.png"])
    # A peer-gone stderr must not turn the diagnostic into a second failure: the native
    # attachment still goes through, and the "skipped" note is the only diagnostic.
    assert result is parts
    assert any("native attachment skipped" in text for text in stream.written)
    assert not any("native attach failed" in text for text in stream.written)


def test_route_turn_images_native_attach_failure_survives_closed_stderr(monkeypatch):
    from agent import image_routing, media_input
    from hermes_cli import config

    _closed_stderr(monkeypatch)
    monkeypatch.setattr("tui_gateway.server._active_image_routing_identity",
                        lambda agent: ("openai", "gpt-4o"))
    monkeypatch.setattr(config, "load_config", lambda *a, **k: {})
    monkeypatch.setattr(image_routing, "decide_image_input_mode", lambda *a, **k: "native")
    monkeypatch.setattr(media_input, "decide_media_input_mode", lambda *a, **k: "text")

    def _boom(*a, **k):
        raise OSError("attach failed")

    monkeypatch.setattr(media_input, "build_native_media_parts", _boom)
    _installed("_route_turn_images")(_agent(), "hello", ["a.png"])


def test_recover_turn_exception_survives_closed_stderr(monkeypatch):
    _closed_stderr(monkeypatch)
    monkeypatch.setattr("tui_gateway.server._emit_terminal_turn_error", lambda *a, **k: None)
    session = {"history": [], "history_lock": threading.Lock(), "history_version": 0}
    st = _TurnRun(
        agent=types.SimpleNamespace(_session_messages=None),
        one_turn_restore=None,
        terminal_callback=None,
        receipt_committed=False,
    )
    _installed("_recover_turn_exception")("sid-1", session, st, RuntimeError("boom"))


def test_recover_turn_exception_emit_failure_survives_closed_stderr(monkeypatch):
    _closed_stderr(monkeypatch)

    def _boom(*a, **k):
        raise RuntimeError("emit failed")

    monkeypatch.setattr("tui_gateway.server._emit_terminal_turn_error", _boom)
    monkeypatch.setattr("tui_gateway.server._emit", lambda *a, **k: True)
    session = {"history": [], "history_lock": threading.Lock(), "history_version": 0}
    st = _TurnRun(
        agent=types.SimpleNamespace(_session_messages=None),
        one_turn_restore=None,
        terminal_callback=None,
        receipt_committed=False,
    )
    _installed("_recover_turn_exception")("sid-1", session, st, RuntimeError("boom"))


# ── A genuine host fault still surfaces at a call site (no blanket swallow) ───────────

def test_log_exit_still_raises_a_genuine_host_error(monkeypatch, crash_log):
    _failing_stderr(monkeypatch, OSError(errno.ENOSPC, "No space left on device"))
    with pytest.raises(OSError):
        entry._log_exit("stdin EOF (peer closed)")


def test_split_modules_share_the_transport_helper():
    """The split modules are rebound onto server.py's globals; they must resolve the
    helper from there, not from a private copy."""
    assert server.write_stderr is write_stderr
    assert agent_factory.write_stderr is write_stderr
    assert session_notifications.write_stderr is write_stderr
    assert entry.write_stderr is write_stderr
