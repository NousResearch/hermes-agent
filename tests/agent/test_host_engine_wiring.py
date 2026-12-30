"""Host→engine wiring: the host call sites deliver the producer contract metadata.

Two delivery seams of the producer contract, pinned through the real host call
sites (``_apply_context_engine_selection`` and ``_notify_context_engine_turn_complete``):

1. ``select_context(..., trusted_admission=...)`` — the admission-boundary payload the
   turn stashed on ``agent._turn_trusted_admission`` (``{"source_mode": ..., "turn_id": ...}``)
   reaches an engine that DECLARES the parameter; an absent/unknown admission (attribute
   missing or ``None``) keeps the historical call form, and a legacy ``**kwargs`` override
   never observes the new field. Delivery is per-turn supply, never a global cross-turn flag.
2. ``on_turn_complete(..., turn_status=..., turn_saved=...)`` — the host derives
   the outcome verdict from its flags with priority failed → interrupted → cancelled →
   completed (no outcome flag → ``None``), and ``turn_saved`` is the strict ``saved is True``
   proof. A declaring engine receives both plus its unchanged historical kwargs; a legacy
   ``**kwargs`` override keeps receiving exactly the historical keyword set. The producer
   schedules a job only on ``turn_status == "completed"`` together with ``turn_saved=True`` —
   every other lifecycle delivers a pair that can never qualify.

Synthetic doubles only — no real provider, no engine plugin, no network, no user data."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from agent.context_engine import ContextEngine
from agent.conversation_loop import (
    _apply_context_engine_selection,
    _notify_context_engine_turn_complete,
)

_ADMISSION = {"source_mode": "voice", "turn_id": "sess:t1:ab12cd34"}
_HISTORY = [{"role": "user", "content": "hello"}]
_SUCCESS_EXIT = "text_response(finish_reason=stop)"
# Signature default of the declaring engine's ``trusted_admission``: the ONLY value that proves
# the host omitted the keyword from the call. An explicitly delivered ``None`` stays ``None``
# and a delivered payload is the payload — three distinguishable outcomes, so "keyword absent"
# is proven, not inferred from a None-valued default.
_UNSET = object()


class _BaseEngine(ContextEngine):
    """Minimal concrete engine; the wiring probes override only the two hooks under test."""

    @property
    def name(self) -> str:
        return "wiring-probe"

    def update_from_response(self, usage: dict[str, Any]) -> None:
        pass

    def should_compress(self, prompt_tokens: int | None = None) -> bool:
        return False

    def compress(self, messages: list[dict[str, Any]], current_tokens: int | None = None,
                 focus_topic: str | None = None) -> list[dict[str, Any]]:
        return messages


class _ProducerEngine(_BaseEngine):
    """Declares the host keyword parameters explicitly, like the host producer does."""

    def __init__(self) -> None:
        self.select_admission: Any = _UNSET  # every call overwrites it
        self.outcome: dict[str, Any] = {}

    def select_context(self, request_messages: list[dict[str, Any]], *,
                       conversation_messages: list[dict[str, Any]] | None = None,
                       incoming_message: dict[str, Any] | None = None,
                       budget_tokens: int = 0,
                       trusted_admission: Any = _UNSET) -> list[dict[str, Any]] | None:
        self.select_admission = trusted_admission
        return request_messages

    def on_turn_complete(self, messages: list[dict[str, Any]], usage: dict[str, Any] | None = None,
                         turn_status: str | None = None, turn_saved: bool = False,
                         **kwargs: Any) -> None:
        self.outcome = {"turn_status": turn_status, "turn_saved": turn_saved, "kwargs": kwargs}


class _VoiceModeEngine(_ProducerEngine):
    """Declares the per-turn ``chat_voice_mode`` flag explicitly, like the host
    producer does; records the value the host delivered (``_UNSET`` proves omission)."""

    def __init__(self) -> None:
        super().__init__()
        self.select_voice_mode: Any = _UNSET

    def select_context(self, request_messages: list[dict[str, Any]], *,
                       conversation_messages: list[dict[str, Any]] | None = None,
                       incoming_message: dict[str, Any] | None = None,
                       budget_tokens: int = 0,
                       trusted_admission: Any = _UNSET,
                       chat_voice_mode: Any = _UNSET) -> list[dict[str, Any]] | None:
        self.select_voice_mode = chat_voice_mode
        return request_messages


class _ProducerWithJobGate(_BaseEngine):
    """Producer double that RUNS the job-scheduling predicate, not just records the pair.

    Encodes the producer contract (the host memory plugin's ``_record_turn_outcome``: a
    prepare-job starts only on ``turn_status == "completed"`` together with ``turn_saved is
    True``) so the test drives the real host call site through to an observable job count."""

    def __init__(self) -> None:
        self.jobs: list[tuple[Any, Any]] = []

    def on_turn_complete(self, messages: list[dict[str, Any]], usage: dict[str, Any] | None = None,
                         turn_status: str | None = None, turn_saved: bool = False,
                         **kwargs: Any) -> None:
        if turn_status == "completed" and turn_saved is True:
            self.jobs.append((turn_status, turn_saved))


class _LegacyEngine(_BaseEngine):
    """Historical override shape: absorbs extra keywords via ``**kwargs`` but declares none."""

    def __init__(self) -> None:
        self.select_kwargs: dict[str, Any] | None = None
        self.hook_kwargs: dict[str, Any] | None = None

    def select_context(self, request_messages: list[dict[str, Any]], **kwargs: Any):
        self.select_kwargs = kwargs
        return request_messages

    def on_turn_complete(self, messages: list[dict[str, Any]], usage: dict[str, Any] | None = None,
                         **kwargs: Any) -> None:
        self.hook_kwargs = kwargs


def _agent(engine: Any, **extra: Any) -> Any:
    return SimpleNamespace(context_compressor=engine, session_id="s1", **extra)


def _notify(engine: Any, agent: Any, **flags: Any) -> None:
    fields: dict[str, Any] = {
        "saved": None, "vetoed": False, "completed": False, "late_user_stop": False,
        "turn_id": "t1", "task_id": "task1", "api_call_count": 2,
        "interrupted": False, "failed": False, "turn_exit_reason": _SUCCESS_EXIT,
    }
    fields.update(flags)
    _notify_context_engine_turn_complete(
        agent, _HISTORY, usage=None, logger=SimpleNamespace(warning=lambda *a: None), **fields
    )


# ── (1) trusted_admission delivery into select_context ──────────────────────


def test_declaring_engine_receives_the_stashed_admission_payload():
    engine = _ProducerEngine()
    out = _apply_context_engine_selection(
        _agent(engine, _turn_trusted_admission=_ADMISSION), _HISTORY, None, None,
        logger=SimpleNamespace(warning=lambda *a: None),
    )
    assert out == _HISTORY
    assert engine.select_admission is not _UNSET  # the keyword WAS in the call
    assert engine.select_admission == _ADMISSION


def test_absent_attribute_keeps_the_historical_call_form():
    # The keyword must be ABSENT from the call, not delivered as ``None``: only the signature
    # default ``_UNSET`` proves omission — an explicit ``trusted_admission=None`` would land
    # as ``None`` and fail this assertion.
    engine = _ProducerEngine()
    _apply_context_engine_selection(
        _agent(engine), _HISTORY, None, None, logger=SimpleNamespace(warning=lambda *a: None),
    )
    assert engine.select_admission is _UNSET


def test_unknown_admission_none_is_not_delivered():
    # An unproven/absent admission stashes ``None`` on the agent: the host must keep the
    # keyword out of the call entirely (``_UNSET``), never pass ``trusted_admission=None``.
    engine = _ProducerEngine()
    _apply_context_engine_selection(
        _agent(engine, _turn_trusted_admission=None), _HISTORY, None, None,
        logger=SimpleNamespace(warning=lambda *a: None),
    )
    assert engine.select_admission is _UNSET


def test_legacy_kwargs_override_never_observes_trusted_admission():
    # The payload exists, but the override does not declare the parameter: the new field
    # must not leak into the historical keyword set (exact-signature overrides must not break).
    engine = _LegacyEngine()
    _apply_context_engine_selection(
        _agent(engine, _turn_trusted_admission=_ADMISSION), _HISTORY, None, None,
        logger=SimpleNamespace(warning=lambda *a: None),
    )
    assert engine.select_kwargs is not None
    assert "trusted_admission" not in engine.select_kwargs


# ── (1b) chat_voice_mode delivery into select_context ───────────────────────


@pytest.mark.parametrize("flag", [True, False])
def test_declaring_engine_receives_the_chat_voice_flag(flag):
    engine = _VoiceModeEngine()
    _apply_context_engine_selection(
        _agent(engine, _turn_chat_voice_mode=flag), _HISTORY, None, None,
        logger=SimpleNamespace(warning=lambda *a: None),
    )
    assert engine.select_voice_mode is flag  # the keyword WAS in the call, with this value


def test_absent_voice_flag_attribute_delivers_false():
    # The flag is a per-turn bool the host always knows: an agent without the stash
    # (a legacy double) delivers ``False`` — a text turn — to a declaring engine.
    engine = _VoiceModeEngine()
    _apply_context_engine_selection(
        _agent(engine), _HISTORY, None, None, logger=SimpleNamespace(warning=lambda *a: None),
    )
    assert engine.select_voice_mode is False


def test_legacy_kwargs_override_never_observes_chat_voice_mode():
    engine = _LegacyEngine()
    _apply_context_engine_selection(
        _agent(engine, _turn_chat_voice_mode=True), _HISTORY, None, None,
        logger=SimpleNamespace(warning=lambda *a: None),
    )
    assert engine.select_kwargs is not None
    assert "chat_voice_mode" not in engine.select_kwargs


def test_select_context_failure_stays_fail_open():
    class _BoomEngine(_ProducerEngine):
        def select_context(self, request_messages, **kwargs):
            raise RuntimeError("engine down")

    engine = _BoomEngine()
    logger = MagicMock()
    out = _apply_context_engine_selection(
        _agent(engine, _turn_trusted_admission=_ADMISSION), _HISTORY, None, None, logger=logger,
    )
    assert out is _HISTORY  # unmodified request, fail-open


# ── (2) host flags → turn_status ────────────────────────────────────────


def test_d_host_01_priority_mapping():
    cases = [
        # (flags, expected turn_status)
        ({"failed": True}, "failed"),
        ({"failed": True, "completed": True}, "failed"),  # failed outranks completed
        ({"failed": True, "interrupted": True}, "failed"),  # failed outranks interrupted
        ({"interrupted": True}, "interrupted"),
        ({"late_user_stop": True}, "interrupted"),
        ({"interrupted": True, "vetoed": True}, "interrupted"),  # interrupted outranks cancelled
        ({"late_user_stop": True, "completed": True}, "interrupted"),
        ({"vetoed": True}, "cancelled"),
        ({"vetoed": True, "completed": True}, "cancelled"),  # vetoed outranks completed
        ({"completed": True}, "completed"),
        ({}, None),  # no outcome flag set
    ]
    for flags, expected in cases:
        engine = _ProducerEngine()
        _notify(engine, _agent(engine), **flags)
        assert engine.outcome["turn_status"] == expected, flags


def test_strict_saved_bool_propagation():
    # Only a literal ``True`` proves the durable write; ``None``/other values stay False.
    for saved, expected in [(True, True), (False, False), (None, False), (1, False)]:
        engine = _ProducerEngine()
        _notify(engine, _agent(engine), saved=saved, completed=True)
        assert engine.outcome["turn_saved"] is expected, saved


def test_job_qualifies_only_on_completed_with_saved_true():
    # What the HOST delivers per lifecycle: the producer schedules a job only on
    # ("completed", True); every other lifecycle must deliver a pair that can never qualify —
    # including completed-but-unproven saves. (The job-count consequence is pinned by
    # test_producer_job_scheduler_runs_only_on_completed_with_saved_true below.)
    lifecycles = [
        ({"completed": True, "saved": True}, ("completed", True)),
        ({"completed": True, "saved": None}, ("completed", False)),
        ({"completed": True, "saved": False}, ("completed", False)),
        ({"completed": True, "failed": True, "saved": True}, ("failed", True)),
        ({"completed": True, "interrupted": True, "saved": True}, ("interrupted", True)),
        ({"completed": True, "vetoed": True, "saved": True}, ("cancelled", True)),
        ({"completed": True, "late_user_stop": True, "saved": True}, ("interrupted", True)),
        ({}, (None, False)),
    ]
    for flags, expected in lifecycles:
        engine = _ProducerEngine()
        _notify(engine, _agent(engine), **flags)
        assert (engine.outcome["turn_status"], engine.outcome["turn_saved"]) == expected, flags


def test_producer_job_scheduler_runs_only_on_completed_with_saved_true():
    # Behavioral coverage: the job-gating producer double runs its scheduling predicate on
    # what the host actually delivered — exactly ONE job on the clean durable lifecycle
    # (positive control), ZERO jobs on every non-completed, unsaved or unproven-saved turn.
    lifecycles = [
        ({"completed": True, "saved": True}, 1),  # positive control: durable success → one job
        ({"completed": True, "saved": None}, 0),  # unproven write → no job
        ({"completed": True, "saved": False}, 0),
        ({"completed": True, "saved": 1}, 0),  # strict bool: 1 is not True → no job
        ({"completed": True, "failed": True, "saved": True}, 0),
        ({"completed": True, "interrupted": True, "saved": True}, 0),
        ({"completed": True, "vetoed": True, "saved": True}, 0),
        ({"completed": True, "late_user_stop": True, "saved": True}, 0),
        ({"interrupted": True}, 0),
        ({}, 0),  # no outcome flag → no status, no job
    ]
    for flags, expected_jobs in lifecycles:
        engine = _ProducerWithJobGate()
        _notify(engine, _agent(engine), **flags)
        assert len(engine.jobs) == expected_jobs, flags


def test_declaring_engine_keeps_its_historical_kwargs():
    engine = _ProducerEngine()
    _notify(engine, _agent(engine), completed=True, saved=True)
    assert engine.outcome["kwargs"] == {
        "turn_id": "t1", "task_id": "task1", "api_call_count": 2,
        "interrupted": False, "failed": False, "turn_exit_reason": _SUCCESS_EXIT,
    }


def test_legacy_override_keeps_exactly_the_historical_keyword_set():
    engine = _LegacyEngine()
    _notify(engine, _agent(engine), completed=True, saved=True, vetoed=False, late_user_stop=False)
    assert engine.hook_kwargs is not None
    assert set(engine.hook_kwargs) == {"turn_id", "task_id", "api_call_count", "interrupted",
                                       "failed", "turn_exit_reason"}


def test_on_turn_complete_failure_stays_fail_open():
    class _BoomEngine(_ProducerEngine):
        def on_turn_complete(self, messages, usage=None, turn_status=None, turn_saved=False, **kwargs):
            raise RuntimeError("engine down")

    logger = MagicMock()
    _notify_context_engine_turn_complete(
        _agent(_BoomEngine()), _HISTORY, usage=None, logger=logger, completed=True, saved=True,
    )  # must not raise
