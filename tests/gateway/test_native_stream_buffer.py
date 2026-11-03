"""Behavioral coverage for the optional Rust-backed stream accumulator.

The native component owns only append-heavy stream storage. Delivery policy,
rendering, and lifecycle remain in the Python gateway.
"""

from __future__ import annotations

import ctypes
from typing import cast

import pytest

from gateway.native_stream_buffer import StreamBuffer, rust_stream_buffer_available


def test_python_backend_keeps_active_and_ledger_views_independent() -> None:
    buffer = StreamBuffer(backend="python")

    buffer.append("hello")
    buffer.append(" 世界")
    buffer.set_active("tail")

    assert buffer.backend == "python"
    assert buffer.active() == "tail"
    assert buffer.ledger() == "hello 世界"


def test_python_backend_clear_resets_both_views() -> None:
    buffer = StreamBuffer(backend="python")
    buffer.append("payload")

    buffer.clear()

    assert buffer.active() == ""
    assert buffer.ledger() == ""


def test_ledger_only_append_leaves_the_active_view_alone() -> None:
    """The ledger takes every delta; the active view takes only what is on screen."""
    buffer = StreamBuffer(backend="python")

    buffer.append("on screen")
    buffer.append(" off screen", active=False)

    assert buffer.active() == "on screen"
    assert buffer.ledger() == "on screen off screen"


def test_consumer_compatibility_surface_preserves_append_contract() -> None:
    from gateway.stream_consumer import GatewayStreamConsumer

    consumer = object.__new__(GatewayStreamConsumer)
    consumer = cast(GatewayStreamConsumer, consumer)
    consumer._stream_buffer = StreamBuffer(backend="python")
    consumer._tool_progress_lines = []
    consumer._tool_progress_active = False
    consumer._accumulated = "active"
    consumer._stream_ledger = "ledger"

    consumer._append_accumulated(" + delta")

    assert consumer._accumulated == "active + delta"
    assert consumer._stream_ledger == "ledger + delta"


def test_consumer_stops_the_active_view_once_the_ceiling_is_hit() -> None:
    """A reply handed off as a file shows nothing more: the ledger keeps the delta."""
    from gateway.stream_consumer import GatewayStreamConsumer

    consumer = cast(GatewayStreamConsumer, object.__new__(GatewayStreamConsumer))
    consumer._tool_progress_lines = []
    consumer._tool_progress_active = False
    consumer._ceiling_hit = False

    consumer._append_accumulated("shown")
    consumer._ceiling_hit = True
    consumer._append_accumulated("hidden")

    assert consumer._accumulated == "shown"
    assert consumer._stream_ledger == "shownhidden"


@pytest.mark.skipif(not rust_stream_buffer_available(), reason="Rust stream buffer is not built")
def test_rust_backend_matches_python_stream_contract() -> None:
    buffer = StreamBuffer(backend="rust")

    buffer.append("前缀")
    buffer.append(" + suffix")
    buffer.set_active("tail")

    assert buffer.backend == "rust"
    assert buffer.active() == "tail"
    assert buffer.ledger() == "前缀 + suffix"

    buffer.clear()
    assert buffer.active() == ""
    assert buffer.ledger() == ""


@pytest.mark.skipif(not rust_stream_buffer_available(), reason="Rust stream buffer is not built")
def test_rust_backend_keeps_the_ledger_when_the_active_view_is_skipped() -> None:
    buffer = StreamBuffer(backend="rust")

    buffer.append("shown")
    buffer.append(" hidden", active=False)

    assert buffer.active() == "shown"
    assert buffer.ledger() == "shown hidden"


@pytest.mark.skipif(not rust_stream_buffer_available(), reason="Rust stream buffer is not built")
def test_reading_an_unchanged_view_does_not_copy_it_out_again(monkeypatch) -> None:
    """The gateway reads a view far more often than it writes one: an unchanged
    view must not be copied out of Rust for every read."""
    from gateway import native_stream_buffer as nsb

    path = next((p for p in nsb._candidate_paths() if p.is_file()), None)
    assert path is not None
    api = nsb._RustApi(ctypes.CDLL(str(path)))
    copies: list[int] = []
    original = api.active_copy

    def counting_copy(handle, out, capacity):
        copies.append(capacity)
        return original(handle, out, capacity)

    api.active_copy = counting_copy
    monkeypatch.setattr(nsb, "_load_rust_api", lambda: api)

    buffer = nsb.StreamBuffer(backend="rust")
    buffer.append("one")

    assert buffer.active() == "one"
    assert buffer.active() == "one"
    assert len(copies) == 1, copies

    buffer.append(" two")
    assert buffer.active() == "one two"
    assert len(copies) == 2, copies


def test_forced_rust_backend_fails_closed_without_artifact(monkeypatch) -> None:
    monkeypatch.setattr("gateway.native_stream_buffer._load_rust_api", lambda: None)

    with pytest.raises(RuntimeError, match="Rust stream buffer is unavailable"):
        StreamBuffer(backend="rust")


@pytest.mark.skipif(not rust_stream_buffer_available(), reason="Rust stream buffer is not built")
def test_consumer_uses_rust_buffer_for_append_fast_path() -> None:
    from gateway.stream_consumer import GatewayStreamConsumer

    consumer = cast(GatewayStreamConsumer, object.__new__(GatewayStreamConsumer))
    consumer._tool_progress_lines = []
    consumer._tool_progress_active = False

    consumer._append_accumulated("前缀")

    assert consumer._stream_text_buffer().backend == "rust"
    assert consumer._accumulated == "前缀"
    assert consumer._stream_ledger == "前缀"


def test_native_write_failure_demotes_without_losing_delta(monkeypatch) -> None:
    class FailingApi:
        def new(self):
            return object()

        def free(self, _handle):
            return None

        def append(self, _handle, _data, _length, _to_active):
            return 0

        def active_version(self, _handle):
            return 0

        def ledger_version(self, _handle):
            return 0

        def active_len(self, _handle):
            return 0

        def ledger_len(self, _handle):
            return 0

        def active_copy(self, _handle, _out, _capacity):
            return 0

        def ledger_copy(self, _handle, _out, _capacity):
            return 0

    monkeypatch.setattr("gateway.native_stream_buffer._load_rust_api", lambda: FailingApi())

    buffer = StreamBuffer(backend="rust")
    buffer.append("delta")

    assert buffer.backend == "python"
    assert buffer.active() == "delta"
    assert buffer.ledger() == "delta"
