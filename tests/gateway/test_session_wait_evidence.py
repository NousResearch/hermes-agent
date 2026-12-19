"""The drain binds network-wait evidence only for a native foreground Telegram turn, under the claim's own fence,
for its own top-level agent; /status reads it back for the caller's conversation without writing anything."""
import logging
import time
from types import SimpleNamespace

import pytest

from agent.i18n import SUPPORTED_LANGUAGES, t
from agent.turn_wait_evidence import admission_wait
from gateway.config import Platform
from gateway import session_ingress
from hermes_cli.status_report import STATUS_STAMP
from persistence import AuthorityRefusal, FenceStale, StaleFenceKind
from persistence.authority.admissions import AdmissionWait


class _Admissions:
    def __init__(self):
        self.calls = []

    def record_wait(self, **kw):
        self.calls.append(("record", kw))

    def clear_wait(self, **kw):
        self.calls.append(("clear", kw))


def _authority(admissions, lineage=None):
    lineage = lineage or {"tip": "root", "root": "root"}
    return SimpleNamespace(epoch=7, logical_owner=lambda sid: lineage.get(sid, sid), _store=SimpleNamespace(admissions=admissions))


def _row(**payload):
    return {"admission_id": "adm1", "generation": 3, "payload": payload or {"native_text_v1": {"text": "secret words"}}}


def _bound(monkeypatch, authority, row, platform=Platform.TELEGRAM, internal=False):
    monkeypatch.setattr(session_ingress, "authority_persistence", lambda a: a._store)
    with session_ingress._wait_evidence(authority, SimpleNamespace(session_id="root"), row,
                                        SimpleNamespace(platform=platform), SimpleNamespace(internal=internal)):
        return admission_wait.get()


def test_a_native_telegram_turn_binds_its_claims_fence(monkeypatch):
    admissions = _Admissions()
    binding = _bound(monkeypatch, _authority(admissions), _row())
    assert admission_wait.get() is None  # bound only for the turn
    agent = SimpleNamespace(platform="telegram", _delegate_depth=0, session_id="tip")  # compressed mid-turn
    assert binding.owns(agent)
    binding.record(10.0, 70.0)
    binding.clear()
    fence = {"epoch": 7, "admission_id": "adm1", "generation": 3}
    assert admissions.calls == [("record", {**fence, "first_observed_at": 10.0, "deadline_at": 70.0}),
                                ("clear", fence)]
    assert "secret" not in repr(admissions.calls)


def test_subagents_other_lineages_and_platforms_are_not_this_turn(monkeypatch):
    binding = _bound(monkeypatch, _authority(_Admissions()), _row())
    assert not binding.owns(SimpleNamespace(platform="telegram", _delegate_depth=1, session_id="tip"))
    assert not binding.owns(SimpleNamespace(platform="subagent", _delegate_depth=0, session_id="tip"))
    assert not binding.owns(SimpleNamespace(platform="telegram", _delegate_depth=0, session_id="sibling"))


def test_a_detached_fork_neither_records_nor_clears_the_foreground_wait(monkeypatch):
    """A background review or plugin fork keeps the platform, the session id and depth 0; ``_turn_origin`` marks it."""
    import httpx
    import openai
    from agent import turn_recovery_autorecover as autorecover
    from agent.turn_retry_state import TurnRetryState
    admissions = _Admissions()
    monkeypatch.setattr(session_ingress, "authority_persistence", lambda a: a._store)
    monkeypatch.setattr(autorecover, "offline_wait_seconds", lambda: 3600.0)
    monkeypatch.setattr(autorecover, "first_hop", lambda a: ("192.0.2.1", 9))
    monkeypatch.setattr(autorecover, "_announce_wait", lambda *a, **k: None)
    monkeypatch.setattr("agent.turn_interrupt_exit.interruptible_backoff_sleep", lambda *a, **k: None)
    err = openai.APIConnectionError(request=httpx.Request("POST", "http://192.0.2.1:9/v1/chat/completions"))
    err.__cause__ = httpx.ConnectError("refused")
    classified = SimpleNamespace(reason=next(iter(autorecover.TRANSIENT_REASONS)), status_code=None)

    def wait(agent):
        verdicts = [False, True]
        monkeypatch.setattr(autorecover, "hop_reachable", lambda a, hop, **kw: verdicts.pop(0))
        return autorecover.wait_for_network(agent, err, classified, TurnRetryState(), messages=[],
                                            conversation_history=[], api_call_count=1)

    def agent(origin=None):
        return SimpleNamespace(platform="telegram", _delegate_depth=0, session_id="tip", _turn_origin=origin,
                               log_prefix="", _interrupt_requested=False, _current_streamed_assistant_text="",
                               _has_content_after_think_block=lambda text: False, _touch_activity=lambda s: None,
                               _emit_diagnostic_status=lambda s: None)
    with session_ingress._wait_evidence(_authority(admissions), SimpleNamespace(session_id="root"), _row(),
                                        SimpleNamespace(platform=Platform.TELEGRAM), SimpleNamespace(internal=False)):
        for origin in ("background_review", "plugin_fork:local"):
            assert wait(agent(origin)) == {"action": "continue"}
        assert admissions.calls == []
        assert wait(agent()) == {"action": "continue"}
    assert [call for call, _ in admissions.calls] == ["record", "clear"]


def test_unsupported_rows_bind_nothing(monkeypatch):
    authority = _authority(_Admissions())
    assert _bound(monkeypatch, authority, _row(text="api"), platform=Platform.TELEGRAM) is None
    assert _bound(monkeypatch, authority, _row(), platform=Platform.API_SERVER) is None
    assert _bound(monkeypatch, authority, _row(), platform=Platform.DISCORD) is None
    assert _bound(monkeypatch, authority, _row(), internal=True) is None
    assert _bound(monkeypatch, authority, {**_row(), "generation": None}) is None


def _status_runner(monkeypatch, waits, statuses):
    rows = [SimpleNamespace(admission_id=f"a{i}", status=s) for i, s in enumerate(statuses)]
    reads = []

    class _Reads:
        def list(self, *, session_id):
            reads.append(("list", session_id))
            return rows if session_id == "root" else []

        def wait(self, *, admission_id):
            reads.append(("wait", admission_id))
            return waits.get(admission_id)
    authority = _authority(_Reads())
    monkeypatch.setattr("gateway.session_authorities.active_authority", lambda runner: authority)
    monkeypatch.setattr("gateway.session_persistence.authority_persistence", lambda a: a._store)
    return reads


def _wait(state):
    return AdmissionWait(admission_id="a0", owner_epoch=1, generation=1, reason="route_unreachable",
                         first_observed_at=0.0, deadline_at=3600.0, claim_status=state)


def _lines():
    from gateway.slash_commands_status import GatewayStatusCommandsMixin
    return lambda sid: GatewayStatusCommandsMixin._status_wait_lines(SimpleNamespace(), sid)


def test_status_reports_the_record_not_current_connectivity(monkeypatch):
    reads = _status_runner(monkeypatch, {"a0": _wait("started")}, ["started"])
    lines = _lines()("tip")
    assert len(lines) == 1 and "Network wait recorded" in lines[0] and "original limit" in lines[0]
    assert "unreachable since" not in lines[0]
    assert "restart" not in lines[0] and "resume" not in lines[0]
    assert "192.0.2" not in lines[0] and "offline" not in lines[0].lower()
    assert reads == [("list", "root"), ("wait", "a0")]


def test_status_reports_an_unresolved_turn_without_inferring_when_it_stopped(monkeypatch):
    _status_runner(monkeypatch, {"a0": _wait("unknown")}, ["unknown"])
    lines = _lines()("tip")
    assert len(lines) == 1 and "Unresolved turn" in lines[0] and "network wait recorded" in lines[0]
    assert not any(word in lines[0] for word in ("restart", "resume", "stopped during"))


def test_a_deadline_past_localtimes_range_never_breaks_status(monkeypatch):
    from dataclasses import replace
    extreme = replace(_wait("started"), first_observed_at=1_800_000_000.0, deadline_at=1_800_000_000.0 + 6e17)
    _status_runner(monkeypatch, {"a0": extreme}, ["started"])
    since = time.strftime(STATUS_STAMP, time.localtime(extreme.first_observed_at))
    assert _lines()("tip") == [t("gateway.status.network_wait", since=since, deadline="?")]
    _status_runner(monkeypatch, {"a0": replace(extreme, claim_status="unknown")}, ["unknown"])
    assert _lines()("tip") == [t("gateway.status.network_wait_interrupted", since=since)]


def test_status_shows_nothing_without_a_wait(monkeypatch):
    _status_runner(monkeypatch, {}, ["started", "queued"])
    assert _lines()("tip") == []


@pytest.mark.parametrize(("failure", "level"), [
    (RuntimeError("store down"), logging.WARNING),
    (AuthorityRefusal("storage_unavailable"), logging.WARNING),
    (FenceStale(StaleFenceKind.STALE_EPOCH, "runtime_epoch", "singleton"), logging.DEBUG),
])
def test_a_failed_store_read_shows_nothing_and_only_a_fence_refusal_is_quiet(monkeypatch, caplog, failure, level):
    class _Failing:
        def list(self, *, session_id):
            raise failure

        def wait(self, *, admission_id):
            raise AssertionError("no row was listed")
    monkeypatch.setattr("gateway.session_authorities.active_authority", lambda runner: _authority(_Failing()))
    monkeypatch.setattr("gateway.session_persistence.authority_persistence", lambda a: a._store)
    caplog.set_level(logging.DEBUG, logger="gateway.run")
    assert _lines()("tip") == []
    assert [rec.levelno for rec in caplog.records if "network wait evidence unreadable" in rec.getMessage()] == [level]


@pytest.mark.asyncio
async def test_status_reads_only_the_selected_telegram_session(monkeypatch):
    from dataclasses import replace
    from unittest.mock import AsyncMock
    from tests.gateway.test_status_command import _make_event, _runner_with_session_override

    runner = _runner_with_session_override({"model": "local", "provider": "custom"}, last_prompt_tokens=0)
    runner._resolve_route_context = AsyncMock(return_value=None)
    runner._status_egress_lines = lambda source: []
    runner._status_account_usage_lines = lambda source, provider: []
    selected = runner.session_store.get_or_create_session
    selected.return_value = replace(selected.return_value, session_id="tip")
    reads = _status_runner(monkeypatch, {"a0": _wait("started")}, ["started"])
    telegram = _make_event("/status")
    assert "Network wait recorded" in await runner._handle_status_command(telegram)
    assert reads == [("list", "root"), ("wait", "a0")]

    reads.clear()
    discord = _make_event("/status", platform=Platform.DISCORD)
    assert "Network wait recorded" not in await runner._handle_status_command(discord)
    assert not reads

    selected.return_value = replace(selected.return_value, session_id="other")
    assert "Network wait recorded" not in await runner._handle_status_command(telegram)
    assert reads == [("list", "other")]


@pytest.mark.parametrize("lang", [lang for lang in SUPPORTED_LANGUAGES if lang != "en"])
def test_every_locale_translates_both_wait_lines(lang):
    for key in ("gateway.status.network_wait", "gateway.status.network_wait_interrupted"):
        assert t(key, lang=lang) != t(key, lang="en"), (lang, key)
