"""agent/auxiliary_watchdog package contract: standalone import and the shared no-progress seam.

Pins the review shape of the watchdog extraction: the topic modules (``codex``, ``progress``,
``interrupt``) must import WITHOUT loading the ``auxiliary_client`` facade (topic modules import
one another, never the facade), and ``_AUX_STREAM_NO_PROGRESS_TIMEOUT_SECONDS`` must be resolved
at its lookup sites from ``progress`` so one seam retunes both the Codex stream guard and the
chat-stream watchdog.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from agent.auxiliary_stream_watchdog import chat_stream_windows
from agent.auxiliary_watchdog import progress
from agent.auxiliary_watchdog.codex import _CodexStreamGuard
from agent.auxiliary_watchdog.progress import aux_stream_deadline

_REPO_ROOT = Path(__file__).resolve().parents[2]


def test_watchdog_modules_import_without_the_facade():
    """An isolated interpreter importing the watchdog modules must not load ``agent.auxiliary_client``."""
    proc = subprocess.run(
        [
            sys.executable, "-c",
            "import sys; import agent.auxiliary_watchdog.codex, "
            "agent.auxiliary_watchdog.progress, agent.auxiliary_watchdog.interrupt; "
            "print('agent.auxiliary_client' in sys.modules)",
        ],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "False"


def test_shared_no_progress_default_reaches_codex_guard_and_chat_windows(monkeypatch):
    """One seam on ``progress`` retunes both consumers: the Codex guard's default window and the
    chat-stream watchdog resolve ``_AUX_STREAM_NO_PROGRESS_TIMEOUT_SECONDS`` at lookup time."""
    monkeypatch.setattr(progress, "_AUX_STREAM_NO_PROGRESS_TIMEOUT_SECONDS", 7.5)
    assert _CodexStreamGuard(None, 300.0).no_progress_timeout == 7.5
    # A loopback base_url reads as local: no first-token window is computed (no config/network),
    # and the inter-chunk window is the shared default itself.
    window, first = chat_stream_windows(
        client=SimpleNamespace(base_url="http://127.0.0.1:9/v1"), kwargs={}, task=None)
    assert window == 7.5
    assert first is None


def test_guard_keeps_callable_host_deadline():
    """The guard evaluates a callable host deadline live (``value() if callable(value) else value``)
    and clamps its hard ceiling to it."""
    with aux_stream_deadline(lambda: time.monotonic() + 5.0):
        guard = _CodexStreamGuard(None, 600.0)
    assert guard.hard_deadline <= time.monotonic() + 5.1
