"""An empty auxiliary reply must surface as a failure, not as a silent "".

A reasoning model can spend the entire ``max_tokens`` budget on reasoning tokens
and stop with ``finish_reason='length'`` before emitting any content. The old
``_call_aux`` turned that into ``("", "")``, so the decomposer reported
"LLM returned malformed JSON" and the dispatcher logged the skip at DEBUG — a
triage card could then sit unassigned for hours with nothing in the log.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_decompose as decomp
from hermes_cli import kanban_specify as spec


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _fake_response(content, finish_reason):
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = content
    resp.choices[0].finish_reason = finish_reason
    return resp


def test_call_aux_reports_empty_reply_as_failure():
    resp = _fake_response("", "length")
    with patch("agent.auxiliary_client.call_llm", MagicMock(return_value=resp)):
        raw, reason = spec._call_aux(
            "decompose", "t_probe", aux_task="kanban_decomposer",
            system="s", user="u", max_tokens=4000, timeout=10,
        )
    assert raw is None
    assert "empty reply" in reason
    assert "length" in reason
    assert "4000" in reason


def test_call_aux_passes_content_through():
    resp = _fake_response('{"fanout": false}', "stop")
    with patch("agent.auxiliary_client.call_llm", MagicMock(return_value=resp)):
        raw, reason = spec._call_aux(
            "decompose", "t_probe", aux_task="kanban_decomposer",
            system="s", user="u", max_tokens=4000, timeout=10,
        )
    assert raw == '{"fanout": false}'
    assert reason == ""


def test_call_aux_reports_a_reply_without_choices():
    resp = MagicMock()
    resp.choices = []
    with patch("agent.auxiliary_client.call_llm", MagicMock(return_value=resp)):
        raw, reason = spec._call_aux(
            "decompose", "t_probe", aux_task="kanban_decomposer",
            system="s", user="u", max_tokens=4000, timeout=10,
        )
    assert raw is None
    assert "no choices" in reason


def test_decompose_asks_for_its_own_token_cap(kanban_home):
    """The decomposer's reply is longer than a tightened spec's, so it must not
    share the old hard-coded 4000 cap."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="rough", triage=True)

    fake = MagicMock(return_value=(None, "stop"))
    with patch("hermes_cli.kanban_decompose._call_aux", fake):
        decomp.decompose_task(tid)

    assert fake.call_args.kwargs["max_tokens"] == 6000
    assert fake.call_args.kwargs["max_tokens"] > 4000


def test_decompose_token_cap_reads_config_at_call_time(kanban_home):
    """The cap is resolved from config on every call (not an import-time env
    constant), so a profile-scoped override takes effect and the floor holds."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="rough", triage=True)

    fake = MagicMock(return_value=(None, "stop"))
    with patch("hermes_cli.kanban_decompose._call_aux", fake):
        decomp.decompose_task(tid, config={"kanban": {"auto_decompose_max_tokens": 9000}})
    assert fake.call_args.kwargs["max_tokens"] == 9000

    fake.reset_mock()
    with patch("hermes_cli.kanban_decompose._call_aux", fake):
        decomp.decompose_task(tid, config={"kanban": {"auto_decompose_max_tokens": 500}})
    assert fake.call_args.kwargs["max_tokens"] == 2000  # floors at 2000
