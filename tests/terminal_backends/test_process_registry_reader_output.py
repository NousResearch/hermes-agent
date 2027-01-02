"""Regression for #163409: avoid copying the rolling tail for every 4 KiB of a burst."""

import io
import time
from types import SimpleNamespace

from terminal_backends.process_registry import ProcessRegistry, ProcessSession


def test_reader_batches_available_output_and_keeps_the_exact_tail(monkeypatch):
    registry = ProcessRegistry()
    monkeypatch.setattr(registry, "_move_to_finished", lambda session: None)
    chunks = []
    registry.on_output = lambda session, text: chunks.append(text)
    session = ProcessSession(id="proc_burst", command="build", task_id="task", started_at=time.time())
    # Split a multibyte character at the first 64 KiB boundary and roll past the tail limit.
    text = "x" * 65535 + "é" + "build log\n" * 30000
    with io.TextIOWrapper(io.BytesIO(text.encode()), encoding="utf-8") as stdout:
        session.process = SimpleNamespace(stdout=stdout, wait=lambda: 0, returncode=0)
        registry._reader_loop(session)

    assert "".join(chunks) == text
    assert session.output_buffer == text[-session.max_output_chars:]
    assert session.total_output_chars == len(text)
    # The whole burst was available up front. Allow smaller batches than the read cap.
    assert len(chunks) < 16
