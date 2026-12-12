"""Auto-decompose tick: settled cards cost nothing, failures are visible once (#109566).

A triage card that already carries a ``decomposed`` event can never be
decomposed again (``decompose_triage_task`` refuses a second graph), so the
tick must not spend an aux call or a per-tick slot on it. A card that keeps
failing for another reason is still retried, but the failure is now logged at
WARNING once per card instead of only at DEBUG.
"""

from __future__ import annotations

import logging
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from gateway import kanban_watchers_dispatcher as kwd


def _dispatcher():
    settings = kwd._DispatcherSettings(60.0, None, None, 2, 0, True, None, None)
    return kwd._KanbanDispatcher(SimpleNamespace(DEFAULT_BOARD="default"), settings)


def _install_fake_decomposer(monkeypatch, triage_ids, outcomes):
    import hermes_cli

    calls = []

    def fake_decompose(task_id, author=None):
        calls.append(task_id)
        return outcomes(task_id, len(calls))

    fake = SimpleNamespace(list_triage_ids=lambda **_: list(triage_ids), decompose_task=fake_decompose)
    monkeypatch.setitem(sys.modules, "hermes_cli.kanban_decompose", fake)
    monkeypatch.setattr(hermes_cli, "kanban_decompose", fake, raising=False)
    monkeypatch.setattr(kwd, "_board_slugs", lambda kb: ["default"])
    return calls


def _warnings(caplog, tid):
    return [r for r in caplog.records if r.levelno == logging.WARNING and tid in r.getMessage()]


def test_persistent_failure_warns_once_per_card(monkeypatch, tmp_path, caplog):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _install_fake_decomposer(
        monkeypatch, ["t1"],
        lambda tid, n: SimpleNamespace(ok=False, reason="LLM returned malformed JSON"),
    )
    dispatcher = _dispatcher()
    with caplog.at_level(logging.DEBUG, logger=kwd.logger.name):
        for _ in range(5):
            assert dispatcher.auto_decompose_tick(3) == 0

    assert len(_warnings(caplog, "t1")) == 1
    assert "malformed JSON" in _warnings(caplog, "t1")[0].getMessage()


def test_new_failure_reason_and_return_after_success_warn_again(monkeypatch, tmp_path, caplog):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    script = {
        1: SimpleNamespace(ok=False, reason="LLM returned malformed JSON"),
        2: SimpleNamespace(ok=False, reason="LLM error: APIConnectionError"),
        3: SimpleNamespace(ok=True, fanout=False, child_ids=None, reason=""),
        4: SimpleNamespace(ok=False, reason="LLM error: APIConnectionError"),
    }
    _install_fake_decomposer(monkeypatch, ["t1"], lambda tid, n: script[n])
    dispatcher = _dispatcher()
    with caplog.at_level(logging.DEBUG, logger=kwd.logger.name):
        for _ in range(4):
            dispatcher.auto_decompose_tick(3)

    assert len(_warnings(caplog, "t1")) == 3


def test_flapping_between_two_reasons_warns_once_per_reason(monkeypatch, tmp_path, caplog):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    reasons = ["LLM returned malformed JSON", "LLM error: APIConnectionError"]
    _install_fake_decomposer(
        monkeypatch, ["t1"], lambda tid, n: SimpleNamespace(ok=False, reason=reasons[n % 2]),
    )
    dispatcher = _dispatcher()
    with caplog.at_level(logging.DEBUG, logger=kwd.logger.name):
        for _ in range(6):
            dispatcher.auto_decompose_tick(3)

    assert len(_warnings(caplog, "t1")) == 2


def test_missing_aux_provider_stays_at_debug(monkeypatch, tmp_path, caplog):
    # The first reason is what decompose_task returns when no aux provider is configured
    # (call_llm raises AuxiliaryClientUnavailable); the second is the aux import failing.
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    reasons = {"t1": "LLM error: AuxiliaryClientUnavailable", "t2": "auxiliary client unavailable"}
    _install_fake_decomposer(
        monkeypatch, ["t1", "t2"], lambda tid, n: SimpleNamespace(ok=False, reason=reasons[tid]),
    )
    with caplog.at_level(logging.DEBUG, logger=kwd.logger.name):
        _dispatcher().auto_decompose_tick(3)

    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_tick_skips_already_decomposed_card_without_aux_call_or_budget(monkeypatch, tmp_path):
    """Real board + real decomposer: the settled card is never offered to the aux LLM, and it does
    not use the per-tick slot the fresh card needs."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_KANBAN_BOARD", raising=False)
    monkeypatch.setattr(kwd, "_board_slugs", lambda kb: ["default"])
    kb.init_db()
    with kbc.connect() as conn:
        # Higher priority so it is listed first and would take the only slot.
        settled = kb.create_task(conn, title="already fanned out", triage=True, priority=10)
        with kb.write_txn(conn):
            kb._append_event(conn, settled, "decomposed", {"child_ids": []})
        fresh = kb.create_task(conn, title="rough idea", triage=True)

    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = '{"fanout": false, "title": "Do the thing", "body": "spec"}'
    profiles = [SimpleNamespace(
        name="default", is_default=True, description="d", description_auto=False,
        model="m", provider="p", skill_count=0,
    )]
    with patch("agent.auxiliary_client.call_llm", return_value=resp) as aux, \
            patch("hermes_cli.profiles.list_profiles", return_value=profiles), \
            patch("hermes_cli.profiles.profile_exists", side_effect=lambda x: x == "default"), \
            patch("hermes_cli.profiles.get_active_profile_name", return_value="default"):
        assert _dispatcher().auto_decompose_tick(1) == 1

    assert aux.call_count == 1
    with kbc.connect() as conn:
        assert kb.get_task(conn, settled).status == "triage"
        assert kb.get_task(conn, fresh).status != "triage"
