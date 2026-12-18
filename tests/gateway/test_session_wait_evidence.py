"""The drain binds network-wait evidence only for a native foreground Telegram turn, under the claim's own fence,
for its own top-level agent."""
from types import SimpleNamespace

from agent.turn_wait_evidence import admission_wait
from gateway.config import Platform
from gateway import session_ingress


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
