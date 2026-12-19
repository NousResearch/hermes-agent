"""Start-here preface: older Brain answers on a card's first prompt.

The lookup is fail-open and network-stubbed: no token, no close hit, or an
HTTP error all render nothing, exactly as the card behaved before.
"""
import io
import json
import types
import urllib.request

import pytest

from hermes_cli import kanban_db_context as ctx


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _task(tmp_path, title="Redis hold proxy hard kills BullMQ", tid="t_new1"):
    (tmp_path / "tok").write_text("test-token")
    return types.SimpleNamespace(
        id=tid, title=title, body="Run the hold proxy with TLS through a kill drill.",
    )


def _hits(monkeypatch, tmp_path, hits):
    monkeypatch.setenv("COMPANY_BRAIN_TOKEN_FILE", str(tmp_path / "tok"))
    body = json.dumps({"hits": hits}).encode()
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: _Resp(body))


GOOD = {
    "snippet": "Question: Redis hold proxy hard kills BullMQ survive?\nAnswer: GO, 20/20, 0 lost acked writes through a kill drill with TLS.",
    "citation_url": "kanban://ember-workers/t_old1",
    "date": "2026-12-17",
    "source_state": "current",
    "similarity": 0.74,
}


def test_close_hit_renders_top_block(monkeypatch, tmp_path):
    _hits(monkeypatch, tmp_path, [GOOD])
    lines = []
    ctx._ctx_start_here(lines, _task(tmp_path))
    joined = "\n".join(lines)
    assert "## Start here" in joined
    assert "t_old1" in joined and "20/20" in joined


def test_self_and_superseded_hits_excluded(monkeypatch, tmp_path):
    self_hit = dict(GOOD, citation_url="kanban://ember-workers/t_new1")
    stale = dict(GOOD, citation_url="kanban://ember-workers/t_old2", source_state="superseded")
    _hits(monkeypatch, tmp_path, [self_hit, stale])
    lines = []
    ctx._ctx_start_here(lines, _task(tmp_path))
    assert lines == []


def test_unrelated_hit_below_bar_renders_nothing(monkeypatch, tmp_path):
    # Cosmetically similar words ("drill", "proxy") but a different subject:
    # weak upstream similarity keeps it out even though two tokens overlap.
    _hits(monkeypatch, tmp_path, [{"snippet": "Question: best proxy drill bits for concrete?\nAnswer: masonry bits.",
                                    "citation_url": "kanban://ember-workers/t_old3",
                                    "date": "2026-12-17", "source_state": "current",
                                    "similarity": 0.41}])
    lines = []
    ctx._ctx_start_here(lines, _task(tmp_path))
    assert lines == []


def test_no_token_and_http_error_fail_open(monkeypatch, tmp_path):
    monkeypatch.setenv("COMPANY_BRAIN_TOKEN_FILE", str(tmp_path / "missing"))
    lines = []
    ctx._ctx_start_here(lines, _task(tmp_path))
    assert lines == []

    _hits(monkeypatch, tmp_path, [GOOD])

    def boom(req, timeout=None):
        raise OSError("network down")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    lines = []
    ctx._ctx_start_here(lines, _task(tmp_path))
    assert lines == []
