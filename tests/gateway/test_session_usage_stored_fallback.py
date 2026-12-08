"""``session.stats`` answers from the stored row when this process has no live counters.

The live counters (``agent.session_*``) start at zero on every resume and on every gateway restart,
so a viewer that opens ``/usage`` on a day-old session used to get ``api_calls: 0`` and the
empty-state line, while the session's whole history sat in ``state.db``. ``snapshot_usage`` already
falls back to the row for a resume snapshot; the verb must answer the same way.
"""

import asyncio

import pytest

from gateway.session_usage import stats

ROW = {
    "api_call_count": 7,
    "billing_provider": "custom",
    "cache_read_tokens": 900,
    "cache_write_tokens": 0,
    "input_tokens": 1000,
    "message_count": 9,
    "model": "stored-model",
    "output_tokens": 50,
    "reasoning_tokens": 20,
    "started_at": 1000.0,
}


class _LiveAgent:
    """An agent that has called the model in this process: its own counters must win."""

    _api_latency_history: list = []
    _api_output_history: list = []
    _credits_state = None
    context_compressor = None
    model = "live-model"
    provider = "custom"
    session_api_calls = 3
    session_cache_read_tokens = 5
    session_cache_write_tokens = 0
    session_completion_tokens = 2
    session_input_tokens = 10
    session_output_tokens = 2
    session_prompt_tokens = 12
    session_reasoning_tokens = 1
    session_total_tokens = 12

    def get_rate_limit_state(self):
        return None


class _RowHolder:
    def __init__(self, row):
        self._row = row

    def as_session_row(self):
        return self._row


class _SessionsNS:
    def __init__(self, row=ROW, raises=False):
        self._row = row
        self._raises = raises

    def get(self, session_id):
        if self._raises:
            raise RuntimeError("store unavailable")
        return None if self._row is None else _RowHolder(self._row)


class _Persistence:
    def __init__(self, row=ROW, raises=False):
        self.sessions = _SessionsNS(row, raises)


class _Authority:
    def __init__(self, agent=None, row=ROW, raises=False):
        self.persistence = _Persistence(row, raises)
        self.sessions = {}
        self._agent = agent

    async def resolve(self, actor, ref):
        return None

    def agent(self, ref):
        return self._agent


class _Ref:
    session_id = "s1"


class _Connection:
    def __init__(self, authority):
        self.authority = authority
        self.actor = "actor"


def _run(authority, params=None):
    return asyncio.run(stats(_Connection(authority), _Ref(), params if params is not None else {"session_id": "s1"}))


def test_idle_session_answers_from_the_stored_row():
    result = _run(_Authority())

    assert result["api_calls"] == 7
    assert result["input_tokens"] == 1000
    assert result["output_tokens"] == 50
    assert result["reasoning_tokens"] == 20
    # `_stored_stats`: the row's input excludes cache, so the prompt total adds it back.
    assert result["prompt_tokens"] == 1900
    assert result["completion_tokens"] == 50
    assert result["model"] == "stored-model"


def test_live_agent_counters_are_untouched():
    result = _run(_Authority(agent=_LiveAgent()))

    assert result["api_calls"] == 3
    assert result["input_tokens"] == 10
    assert result["model"] == "live-model"
    assert result["prompt_tokens"] == 12


def test_row_without_calls_keeps_the_empty_answer():
    result = _run(_Authority(row={"api_call_count": 0, "input_tokens": 0}))

    assert result["api_calls"] == 0
    assert result["input_tokens"] == 0


def test_missing_row_and_store_failure_never_raise():
    assert _run(_Authority(row=None))["api_calls"] == 0
    assert _run(_Authority(raises=True))["api_calls"] == 0


def test_session_labels_carry_on_both_paths():
    idle, live = _run(_Authority()), _run(_Authority(agent=_LiveAgent()))

    for result in (idle, live):
        assert result["session_started_at"] == 1000.0
        assert result["message_count"] == 9


# The registry validates every result against `SessionStats` (extra="forbid", required fields), so a
# hand-built dict that merely "has the counters" is rejected on the wire and the viewer silently keeps
# its old empty answer. Both paths must validate, not just the live one.
def test_both_answers_validate_against_the_wire_contract():
    from tui_gateway.contracts.canonical import SessionStats

    idle, live = _run(_Authority()), _run(_Authority(agent=_LiveAgent()))

    for result in (idle, live):
        SessionStats.model_validate(result)

    assert SessionStats.model_validate(_run(_Authority(row=None))).api_calls == 0
    assert SessionStats.model_validate(_run(_Authority(raises=True))).api_calls == 0


def test_unknown_params_still_refused():
    with pytest.raises(Exception, match="invalid_params"):
        _run(_Authority(), {"session_id": "s1", "bogus": 1})
