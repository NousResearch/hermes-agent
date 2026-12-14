"""Worker-written run text is bounded and redacted before reaching the pane."""

from __future__ import annotations

from types import SimpleNamespace

import plugin_api


def _row(summary=None, error=None):
    run = SimpleNamespace(
        id=42, profile="alpha", step_key=None, status="done", outcome="crashed",
        started_at=1, ended_at=2, worker_pid=None, metadata=None,
        summary=summary, error=error,
    )
    return plugin_api._run_row(run)


def test_credential_shapes_are_redacted():
    row = _row(
        summary="ok",
        error="sk-abcdef123456 refused; Bearer abcdef123456xyz; "
              "api_key=SUPERSECRET base_url='http://internal.example'",
    )
    blob = str(row)
    for secret in ("sk-abcdef123456", "Bearer abcdef123456xyz", "SUPERSECRET", "internal.example"):
        assert secret not in blob, secret
    assert blob.count("[redacted]") >= 4
    assert row["summary"] == "ok"


def test_text_is_bounded_and_absent_text_stays_none():
    row = _row(summary="x" * 5000, error="   ")
    assert len(row["summary"]) == plugin_api._RUN_TEXT_MAX_LEN
    assert row["error"] is None


def test_ordinary_diagnosis_is_kept_readable():
    text = "pid 9664 exited with code 255; Config ref '${env:OPENAI_API_KEY}': not set"
    assert _row(error=text)["error"] == text
