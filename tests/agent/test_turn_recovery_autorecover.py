"""Bounded post-exhaustion auto-recovery ladder (#85426, #107307): fallback first, transient
outages only, visible on every surface, interrupt cancels."""
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.error_classifier import FailoverReason, classify_api_error
from agent.interrupt_control import TurnEndSettlement
from agent.provider_outage_budget import route_for
from agent.turn_api_error import settle_unrecovered_error
from agent.turn_interrupt_exit import interruptible_backoff_sleep as _real_backoff_sleep
from agent.turn_recovery_autorecover import ladder_wait_seconds
from agent.turn_retry_state import TurnRetryState


class _Err(Exception):
    def __init__(self, status_code, message, headers=None):
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.response = SimpleNamespace(headers=headers or {})
        self.body = None


class _Agent:
    """Real seams: fallback state, the status/wait callbacks the surfaces read, the streamed-text
    gate and the interrupt flag; everything else the terminal path touches is a no-op."""
    log_prefix = ""
    verbose = False
    provider = "custom"
    base_url: str
    platform = "cli"
    _credential_pool = None
    _current_streamed_assistant_text = ""
    _interrupt_requested = False
    sleep_outcome = None  # what the (patched) interruptible wait returns

    def __init__(self, *, fallback_left=False, cycles=5, platform="cli"):
        self.statuses, self.waits, self.activated = [], [], []
        self._fallback_left = fallback_left
        self._auto_recovery_cycles = cycles
        self.platform = platform

    def _has_pending_fallback(self):
        return self._fallback_left

    def _try_activate_fallback(self, **kwargs):
        self.activated.append(True)
        return self._fallback_left

    def _try_recover_primary_transport(self, *a, **k):
        return False

    def _has_content_after_think_block(self, text):
        return bool(text.strip())

    def _emit_diagnostic_status(self, text):
        self.statuses.append(str(text))

    def _emit_diagnostic_wait(self, text):
        self.waits.append(str(text))

    def _summarize_api_error(self, error):
        return str(error)

    def _client_log_context(self):
        return ""

    def clear_interrupt(self, **kwargs):
        return False

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def _ladder_wait(agent, *args, **kwargs):
    """The ladder's wait: a pending interrupt ends it through the real interrupt exit, else ``agent.sleep_outcome``."""
    if agent._interrupt_requested is True:
        return _real_backoff_sleep(agent, *args, **kwargs)
    return agent.sleep_outcome


def _settle(agent, err, retry=None, *, retry_count=3):
    """``retry_count`` below the 3 retries takes the ordinary retry backoff (unpatched) instead of the ladder."""
    retry = retry or TurnRetryState(primary_recovery_attempted=True)
    classified = classify_api_error(err, provider=agent.provider)
    with patch("agent.conversation_loop._credential_refresh_profile", lambda a: None), \
            patch("agent.turn_interrupt_exit.interruptible_backoff_sleep", _ladder_wait), \
            patch("agent.turn_api_error.max_retries_exhausted_result", lambda *a, **k: {"failed": True}), \
            patch("agent.turn_api_error.nonretryable_client_error_result", lambda *a, **k: {"failed": True, "nonretryable": True}):
        return settle_unrecovered_error(
            agent, api_error=err, classified=classified, _retry=retry, status_code=getattr(err, "status_code", None),
            error_msg=str(err).lower(), is_context_length_error=False, is_rate_limited=False,
            _is_zai_coding_overload=False, _provider=agent.provider, _base="http://x", _model="m",
            messages=[], api_messages=[], api_kwargs=None, active_system_prompt=None,
            conversation_history=None, approx_tokens=0, retry_count=retry_count, max_retries=3,
            compression_attempts=0, api_call_count=1,
        ), retry


@pytest.mark.parametrize("status,message", [(503, "Service temporarily unavailable"), (529, "Overloaded")])
def test_transient_exhaustion_without_fallback_enters_ladder_and_retries(status, message):
    """No fallback left + 5xx/overloaded + nothing delivered -> one visible cycle, then retry from 0."""
    agent = _Agent()
    verdict, retry = _settle(agent, _Err(status, message))
    assert (verdict.action, verdict.retry_count, retry.auto_recovery_cycles_used) == ("continue", 0, 1)
    assert agent.statuses == agent.waits and len(agent.statuses) == 1
    line = agent.statuses[0]
    assert "(cycle 1/5)" in line


def test_ladder_is_bounded_and_yields_to_fallback_and_shuns_nonretryable():
    agent = _Agent()
    spent = TurnRetryState(primary_recovery_attempted=True, auto_recovery_cycles_used=5)
    verdict, _ = _settle(agent, _Err(503, "down"), retry=spent)
    assert verdict.action == "return" and verdict.result == {"failed": True}
    assert any("gave up after 5 cycles" in s for s in agent.statuses)

    # Fallback first: a remaining fallback engages and the ladder never runs.
    fb = _Agent(fallback_left=True)
    verdict, retry = _settle(fb, _Err(503, "down"))
    assert (verdict.action, fb.activated, retry.auto_recovery_cycles_used) == ("break", [True], 0)

    # Non-retryable classes never enter (401 here) and delivered text is never replayed.
    auth = _Agent()
    verdict, retry = _settle(auth, _Err(401, "Incorrect API key provided"))
    assert verdict.result.get("nonretryable") and retry.auto_recovery_cycles_used == 0
    streamed = _Agent()
    streamed._current_streamed_assistant_text = "Here is the first half of the answer"
    verdict, retry = _settle(streamed, _Err(503, "down"))
    assert (verdict.action, retry.auto_recovery_cycles_used) == ("return", 0)

    # Disabled by config.
    off = _Agent(cycles=0)
    verdict, retry = _settle(off, _Err(503, "down"))
    assert (verdict.action, retry.auto_recovery_cycles_used, off.statuses) == ("return", 0, [])


def test_ladder_schedule_honours_retry_after_and_platform_stop_hint(monkeypatch):
    from agent import retry_utils
    calls = []

    def _recording_backoff(attempt, *, base_delay, max_delay, jitter_ratio):
        calls.append((attempt, base_delay, max_delay))
        return min(base_delay * 2 ** (attempt - 1), max_delay)
    monkeypatch.setattr(retry_utils, "jittered_backoff", _recording_backoff)

    plain = _Err(503, "down")
    assert [ladder_wait_seconds(c, plain, reason=FailoverReason.server_error) for c in (1, 2, 3, 4, 5)] == [15, 30, 60, 60, 60]
    assert calls[0] == (1, 15.0, 60.0)
    assert ladder_wait_seconds(1, _Err(529, "Overloaded", {"Retry-After": "4"}), reason=FailoverReason.overloaded) == 4
    # Past the 60 s cap the provider's own cooldown is honoured, up to 120 s.
    assert ladder_wait_seconds(1, _Err(529, "Overloaded", {"Retry-After": "90"}), reason=FailoverReason.overloaded) == 90
    assert ladder_wait_seconds(1, _Err(529, "Overloaded", {"Retry-After": "900"}), reason=FailoverReason.overloaded) == 120

    tg = _Agent(platform="telegram")
    _settle(tg, plain)
    assert "send /stop to cancel" in tg.statuses[0]
    cron = _Agent(platform="cron")
    _settle(cron, plain)
    assert cron.statuses[0].endswith("(cycle 1/5)")


def test_interrupt_during_ladder_wait_returns_interrupted_result():
    agent = _Agent()
    agent.sleep_outcome = {"interrupted": True, "completed": False}
    verdict, retry = _settle(agent, _Err(503, "down"))
    assert verdict.action == "return" and verdict.result["interrupted"] is True
    assert retry.auto_recovery_cycles_used == 1


# ── the ladder spends the chat's durable outage budget ─────────────────────────────────────────

T0 = 1_800_000_000.0


class _StoredAgent(_Agent):
    """A Telegram chat's agent bound to a real store: the chat and route the outage budget keys on."""
    session_id, base_url, model = "tg-1", "http://x", "m"
    _user_stop = False

    def __init__(self, persistence):
        super().__init__(platform="telegram")
        self.persistence = persistence

    def interrupt(self, *, user_stop):
        """A pending interrupt: the person's Stop, or (``user_stop=False``) a gateway shutdown's."""
        self._interrupt_requested, self._user_stop = True, user_stop

    def _settle_turn_end_steer(self):
        stop, self._interrupt_requested, self._user_stop = self._user_stop, False, False
        return TurnEndSettlement(None, stop)


@pytest.fixture
def boot(tmp_path):
    """A fresh store handle per call on one home: each call is a gateway restart."""
    from persistence_assembly import open_persistence, profile_scope
    handles = []

    def _boot():
        while handles:
            handles.pop().close()
        handles.append(open_persistence(profile_scope(home=tmp_path), eager=True))
        return _StoredAgent(handles[0])

    yield _boot
    while handles:
        handles.pop().close()


def _record(agent):
    route = route_for(agent)
    assert route is not None
    return json.loads(agent.persistence.state_meta.get(route.key))


def test_restarted_ladder_continues_the_outage_instead_of_refilling_it(boot):
    first = boot()
    verdict, _ = _settle(first, _Err(503, "down"))
    assert verdict.action == "continue" and "(cycle 1/5)" in first.statuses[0]
    began = _record(first)["first_outage_at"]
    second = boot()  # restart: a new process, a new agent and a new per-call retry state
    verdict, retry = _settle(second, _Err(503, "down"))
    assert verdict.action == "continue" and "(cycle 2/5)" in second.statuses[0] and retry.auto_recovery_cycles_used == 1
    assert _record(second)["first_outage_at"] == began and _record(second)["remaining_attempts"] == 3


def test_ladder_at_the_deadline_surfaces_expiry_and_does_not_wait(boot, monkeypatch):
    from agent import provider_outage_budget as budget
    clock = [T0]
    monkeypatch.setattr(budget, "_now", lambda: clock[0])
    _settle(boot(), _Err(503, "down"))
    clock[0] = T0 + 1800  # a restart half an hour in: the same outage, cycle 2
    resumed = boot()
    _settle(resumed, _Err(503, "down"))
    assert "(cycle 2/5)" in resumed.statuses[0]
    agent = boot()
    clock[0] = _record(agent)["deadline_at"]
    agent.sleep_outcome = AssertionError  # never reached: no wait at or after the deadline
    verdict, retry = _settle(agent, _Err(503, "down"))
    assert verdict.action == "return" and verdict.result == {"failed": True}
    assert agent.waits == [] and "outage budget ran out" in agent.statuses[-1]
    assert _record(agent)["closed_reason"] == "expired" and retry.auto_recovery_cycles_used == 0


@pytest.mark.parametrize("user_stop,closed", [(True, "stopped"), (False, None)])
def test_only_the_persons_stop_in_the_ladder_wait_closes_the_outage(boot, user_stop, closed):
    """A hard Stop closes it for good; a shutdown's interrupt leaves it open for the next boot's step."""
    agent = boot()
    agent.interrupt(user_stop=user_stop)
    verdict, _ = _settle(agent, _Err(503, "down"))
    assert verdict.action == "return" and verdict.result["interrupted"] is True
    assert _record(agent)["closed_reason"] == closed


def test_a_stop_in_the_ordinary_retry_after_a_ladder_wait_ends_the_outage(boot):
    agent = boot()
    verdict, _ = _settle(agent, _Err(503, "down"))
    assert verdict.action == "continue"  # cycle 1/5 spent; the ordinary retries run again
    agent.interrupt(user_stop=True)
    verdict, _ = _settle(agent, _Err(503, "down"), retry_count=1)  # the Stop lands in that retry's backoff
    assert verdict.action == "return" and verdict.result["interrupted"] is True
    assert _record(agent)["closed_reason"] == "stopped"
    # The stopped turn's spent cycle does not carry into the chat's next request.
    after = boot()
    verdict, _ = _settle(after, _Err(503, "down"))
    assert "(cycle 1/5)" in after.statuses[0] and _record(after)["remaining_attempts"] == 4


def test_the_turn_end_stop_settlement_closes_the_outage(boot):
    """A Stop that cancels the retried request itself ends the turn in the finalizer's settlement, not at the
    interrupt exit."""
    from agent.turn_finalizer import _settle_leftover_steer
    agent = boot()
    verdict, _ = _settle(agent, _Err(503, "down"))
    assert verdict.action == "continue"
    agent.interrupt(user_stop=True)
    assert _settle_leftover_steer(agent, {}) is True
    assert _record(agent)["closed_reason"] == "stopped"


def test_a_connection_failure_keeps_the_per_call_ladder_and_spares_the_routes_budget(boot):
    """No HTTP answer (connection refused) may be this machine's own network: its cycles count per call and spend no
    durable budget, so a real 503 on the same chat and route afterwards still gets its full ladder."""
    agent = boot()
    retry = TurnRetryState(primary_recovery_attempted=True)
    refused = _Err(None, "[Errno 111] Connection refused")
    assert classify_api_error(refused, provider=agent.provider).error_context.get("transport") == "connection"
    for cycle in range(1, 6):
        verdict, _ = _settle(agent, refused, retry=retry)
        assert verdict.action == "continue" and f"(cycle {cycle}/5)" in agent.statuses[-1]
    verdict, _ = _settle(agent, refused, retry=retry)
    assert verdict.action == "return" and "gave up after 5 cycles" in agent.statuses[-1]
    route = route_for(agent)
    assert route is not None and agent.persistence.state_meta.get(route.key) is None
    after = boot()
    verdict, _ = _settle(after, _Err(503, "Service temporarily unavailable"))
    assert verdict.action == "continue" and "(cycle 1/5)" in after.statuses[0]
    assert _record(after)["remaining_attempts"] == 4


def test_alternating_connection_failures_and_503s_run_at_most_the_configured_cycles_per_call(boot):
    """Only the 503s charge the route's budget, and one call still runs at most ``auto_recovery_cycles`` cycles."""
    agent = boot()
    retry = TurnRetryState(primary_recovery_attempted=True)
    refused, down = _Err(None, "[Errno 111] Connection refused"), _Err(503, "Service temporarily unavailable")
    actions = [_settle(agent, refused if i % 2 == 0 else down, retry=retry)[0].action for i in range(8)]
    assert actions == ["continue"] * 5 + ["return"] * 3
    assert "gave up after 5 cycles" in agent.statuses[-1] and _record(agent)["remaining_attempts"] == 3


def test_one_call_that_spends_the_whole_budget_gives_it_up_for_an_hour_from_the_give_up(boot, monkeypatch):
    """The call's own cap stops the sixth 503 before any charge; the spent budget still closes ``exhausted`` there, so
    a later Stop does not refill it and the refusal hour runs from the give-up."""
    from agent import provider_outage_budget as budget
    from agent.turn_finalizer import _settle_leftover_steer
    clock = [T0]
    monkeypatch.setattr(budget, "_now", lambda: clock[0])
    agent = boot()
    retry = TurnRetryState(primary_recovery_attempted=True)
    for cycle in range(1, 6):
        clock[0] = T0 + 120 * (cycle - 1)
        verdict, _ = _settle(agent, _Err(503, "down"), retry=retry)
        assert verdict.action == "continue" and f"(cycle {cycle}/5)" in agent.statuses[-1]
    gave_up = clock[0] = T0 + 900
    verdict, _ = _settle(agent, _Err(503, "down"), retry=retry)
    assert verdict.action == "return" and verdict.result == {"failed": True}
    assert "gave up after 5 cycles" in agent.statuses[-1] and "(since " in agent.statuses[-1]
    assert (_record(agent)["closed_reason"], _record(agent)["closed_at"]) == ("exhausted", gave_up)
    agent.interrupt(user_stop=True)
    assert _settle_leftover_steer(agent, {}) is True
    assert _record(agent)["closed_reason"] == "exhausted"
    clock[0] = gave_up + 3599  # past the outage's own deadline, inside the hour after the give-up
    refused = boot()
    refused.sleep_outcome = AssertionError  # never reached: a given-up budget does not wait
    verdict, _ = _settle(refused, _Err(503, "down"))
    assert verdict.action == "return" and refused.waits == [] and "gave up after 5 cycles" in refused.statuses[-1]
    clock[0] = gave_up + 3600
    fresh = boot()
    verdict, _ = _settle(fresh, _Err(503, "down"))
    assert verdict.action == "continue" and "(cycle 1/5)" in fresh.statuses[0]
    assert _record(fresh)["first_outage_at"] == gave_up + 3600


def test_a_connection_failure_at_the_calls_cap_still_gives_up_a_spent_budget(boot):
    """Five 503s spend the budget; the connection refusal the cap stops charges nothing, yet the spent budget closes
    ``exhausted`` there, so a later Stop does not refill it."""
    from agent.turn_finalizer import _settle_leftover_steer
    agent = boot()
    retry = TurnRetryState(primary_recovery_attempted=True)
    for _ in range(5):
        assert _settle(agent, _Err(503, "down"), retry=retry)[0].action == "continue"
    verdict, _ = _settle(agent, _Err(None, "[Errno 111] Connection refused"), retry=retry)
    assert verdict.action == "return" and "(since " in agent.statuses[-1]
    assert (_record(agent)["closed_reason"], _record(agent)["remaining_attempts"]) == ("exhausted", 0)
    agent.interrupt(user_stop=True)
    assert _settle_leftover_steer(agent, {}) is True
    assert _record(agent)["closed_reason"] == "exhausted"


def test_a_call_whose_cap_lands_past_the_deadline_closes_the_budget_expired(boot, monkeypatch):
    """Connection cycles leave durable attempts, but the cap's 503 lands after the deadline: the budget closes
    ``expired`` at that give-up, a Stop keeps it, and the refusal hour runs from the give-up."""
    from agent import provider_outage_budget as budget
    from agent.turn_finalizer import _settle_leftover_steer
    clock = [T0]
    monkeypatch.setattr(budget, "_now", lambda: clock[0])
    agent = boot()
    retry = TurnRetryState(primary_recovery_attempted=True)
    down, refused = _Err(503, "down"), _Err(None, "[Errno 111] Connection refused")
    for err, at in ((down, T0), (down, T0 + 600), (refused, T0 + 700), (refused, T0 + 800), (refused, T0 + 900)):
        clock[0] = at
        assert _settle(agent, err, retry=retry)[0].action == "continue"
    gave_up = clock[0] = T0 + 3700
    verdict, _ = _settle(agent, down, retry=retry)
    assert verdict.action == "return" and "outage budget ran out" in agent.statuses[-1]
    assert (_record(agent)["closed_reason"], _record(agent)["closed_at"]) == ("expired", gave_up)
    assert _record(agent)["remaining_attempts"] == 3
    agent.interrupt(user_stop=True)
    assert _settle_leftover_steer(agent, {}) is True
    assert _record(agent)["closed_reason"] == "expired"
    clock[0] = gave_up + 3599
    later = boot()
    verdict, _ = _settle(later, down)
    assert verdict.action == "return" and later.waits == [] and "outage budget ran out" in later.statuses[-1]


def test_an_http_answer_naming_a_connection_failure_spends_the_routes_budget(boot):
    """A 503 whose text names a connection failure is the provider's edge answering, not this machine's network."""
    agent = boot()
    upstream = _Err(503, "upstream connect error or disconnect/reset before headers")
    assert classify_api_error(upstream, provider=agent.provider).error_context.get("transport") == "connection"
    verdict, _ = _settle(agent, upstream)
    assert verdict.action == "continue" and _record(agent)["remaining_attempts"] == 4


def _reply(content, finish_reason):
    message = SimpleNamespace(content=content, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish_reason)], model="m", usage=None)


def test_a_partial_length_answer_ends_a_spent_outage_so_the_continuation_still_recovers(tmp_path):
    """The route's HTTP 200 partial answer (``finish_reason="length"``) continues before normalization; it must still
    close the spent outage, so the continuation's 503s get a fresh ladder cycle and the answer completes."""
    from unittest.mock import MagicMock

    from agent import provider_outage_budget as budget
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent

    with patch("tools.schemas.get_tool_definitions", return_value=[]), \
            patch("tools.schemas.check_toolset_requirements", return_value={}), \
            patch("agent.process_bootstrap.OpenAI"):
        agent = AIAgent(api_key="test-key-1234567890", base_url="http://127.0.0.1:9/v1", model="m", provider="custom",
                        quiet_mode=True, skip_context_files=True, skip_memory=True)
    agent.client, agent._cached_system_prompt = MagicMock(), "You are helpful."
    agent._use_prompt_caching = agent.compression_enabled = agent.save_trajectories = False
    agent._auto_recovery_cycles, agent.session_id = 1, "tg-1"
    persistence = agent.persistence = open_persistence(profile_scope(home=tmp_path), eager=True)
    try:
        route = route_for(agent)
        assert [budget.charge(persistence.state_meta, route, total=1).verdict for _ in range(2)] == ["allowed", "exhausted"]
        calls = []

        def create(**kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                return _reply("part one. ", "length")
            if len(calls) > 2 and json.loads(persistence.state_meta.get(route.key)).get("closed_reason") is None:
                return _reply("and the ending.", "stop")  # the ladder charged a fresh outage: the route is back
            if len(calls) > 10:
                return _reply("unreachable", "stop")
            raise _Err(503, "Service temporarily unavailable")

        agent.client.chat.completions.create.side_effect = create
        no_wait = lambda *a, **k: None
        with patch.object(agent, "_persist_session"), patch.object(agent, "_save_trajectory"), \
                patch.object(agent, "_cleanup_task_resources"), \
                patch("agent.turn_api_error.interruptible_backoff_sleep", no_wait), \
                patch("agent.turn_interrupt_exit.interruptible_backoff_sleep", no_wait):
            result = agent.run_conversation("write me a long report")
        assert result["completed"] is True and result["final_response"] == "part one. and the ending."
        assert json.loads(persistence.state_meta.get(route.key))["closed_reason"] == "recovered"
    finally:
        persistence.close()


def _connect_error(port):
    """The real wire shape of a dead network: the SDK's APIConnectionError over httpx.ConnectError."""
    import httpx
    import openai
    request = httpx.Request("POST", f"http://127.0.0.1:{port}/v1/chat/completions")
    err = openai.APIConnectionError(request=request)
    err.__cause__ = httpx.ConnectError("[Errno 111] Connection refused")
    return err


def _closed_port():
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.real_retry_backoff
def test_offline_turn_waits_for_the_network_then_resumes_the_same_call(monkeypatch):
    """Retries AND every ladder cycle are spent (5 min into an outage); the route's first hop refuses
    TCP. The turn must park — no cycle spent — and resume the same call once the hop answers again,
    instead of ending in "Your request was not processed". Stop during a probe stuck in DNS wins at
    once, with no "Waiting for network" notice after it."""
    import socket
    import threading
    import time
    for var in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    port = _closed_port()
    listener = []

    class _Polling(_Agent):
        @property
        def sleep_outcome(self):  # each poll of the wait; the network comes back during the 2nd
            if len(listener) == 0 and len(self.waits) and self._polls == 1:
                srv = socket.socket()
                srv.bind(("127.0.0.1", port))
                srv.listen()
                listener.append(srv)
            self._polls += 1
            assert self._polls < 50, "wait never noticed the network came back"

    agent = _Polling()
    agent._polls = 0
    agent.base_url = f"http://127.0.0.1:{port}/v1"
    spent = TurnRetryState(primary_recovery_attempted=True, auto_recovery_cycles_used=5)
    try:
        verdict, retry = _settle(agent, _connect_error(port), retry=spent)
    finally:
        for srv in listener:
            srv.close()
    assert (verdict.action, verdict.retry_count, retry.auto_recovery_cycles_used) == ("continue", 0, 5)
    assert agent._polls == 2 and retry.offline_waited_s >= 0
    waiting = [s for s in agent.statuses if "Waiting for network" in s]
    assert len(waiting) == 1 and f"127.0.0.1:{port}" in waiting[0] and "press Esc to stop" in waiting[0]
    assert any("Network back" in s for s in agent.statuses)

    resolving, dns_down = threading.Event(), threading.Event()  # resolver hangs until released (DNS outage)
    real_getaddrinfo = socket.getaddrinfo

    def _hung_resolver(*a, **k):
        resolving.set()
        dns_down.wait(10)
        return real_getaddrinfo(*a, **k)

    class _Stopped(_Agent):
        def _settle_turn_end_steer(self):  # the person's Stop, settled by the real interrupt exit
            self._interrupt_requested = False
            return TurnEndSettlement(None, True)

    monkeypatch.setattr(socket, "getaddrinfo", _hung_resolver)
    stopped = _Stopped()
    stopped.base_url = "https://dns-down.invalid/v1"
    threading.Thread(target=lambda: resolving.wait(10) and setattr(stopped, "_interrupt_requested", True),
                     daemon=True).start()
    began = time.monotonic()
    try:
        verdict, _ = _settle(stopped, _connect_error(443), retry=TurnRetryState(
            primary_recovery_attempted=True, auto_recovery_cycles_used=5))
    finally:
        dns_down.set()
    # Stop lands while the probe is stuck in DNS: the turn ends well inside the 10 s resolver hold,
    # and never announces a wait the user already cancelled.
    assert time.monotonic() - began < 5.0 and verdict.result["interrupted"] is True
    assert not any("Waiting for network" in s for s in stopped.statuses)


def test_provider_side_errors_and_a_reachable_host_keep_the_ladder(monkeypatch):
    """Only "can't reach the first hop" waits: an HTTP status, or a hop that accepts TCP, ends the
    turn exactly as before once the ladder is spent; a 0 cap turns the wait off."""
    import socket
    for var in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    spent = lambda: TurnRetryState(primary_recovery_attempted=True, auto_recovery_cycles_used=5)
    dead = _Agent()
    dead.base_url = f"http://127.0.0.1:{_closed_port()}/v1"
    verdict, _ = _settle(dead, _Err(503, "Service temporarily unavailable"), retry=spent())
    assert verdict.result == {"failed": True} and not any("network" in s.lower() for s in dead.statuses)

    with socket.socket() as srv:
        srv.bind(("127.0.0.1", 0))
        srv.listen()
        up = _Agent()
        up.base_url = f"http://127.0.0.1:{srv.getsockname()[1]}/v1"
        verdict, _ = _settle(up, _connect_error(srv.getsockname()[1]), retry=spent())
    assert verdict.result == {"failed": True} and not any("network" in s.lower() for s in up.statuses)

    from agent.turn_recovery_autorecover import offline_wait_seconds
    from hermes_constants import get_hermes_home
    for minutes, seconds in [(2, 120.0), (0, 0.0)]:  # the real config loader, last one stays: wait off
        (get_hermes_home() / "config.yaml").write_text(f"agent:\n  offline_wait_minutes: {minutes}\n")
        assert offline_wait_seconds() == seconds
    off = _Agent()
    off.base_url = f"http://127.0.0.1:{_closed_port()}/v1"
    verdict, _ = _settle(off, _connect_error(1), retry=spent())
    assert verdict.result == {"failed": True}


def test_the_network_wait_spends_none_of_the_outage_budget_and_a_stop_in_it_ends_the_outage(boot, monkeypatch):
    """A 503 opens the chat's durable outage; the network then drops. The wait for the first hop charges no
    attempt of that budget, and the person's Stop during it closes the outage like a Stop in the ladder wait."""
    for var in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    agent = boot()
    agent.base_url = f"http://127.0.0.1:{_closed_port()}/v1"
    retry = TurnRetryState(primary_recovery_attempted=True)
    verdict, _ = _settle(agent, _Err(503, "down"), retry=retry)
    assert verdict.action == "continue" and _record(agent)["remaining_attempts"] == 4

    class _StopMidWait:
        def __get__(self, owner, cls):  # the first poll of the wait: the person presses Stop
            owner.interrupt(user_stop=True)

    monkeypatch.setattr(type(agent), "sleep_outcome", _StopMidWait(), raising=False)
    verdict, _ = _settle(agent, _connect_error(1), retry=retry)
    assert verdict.action == "return" and verdict.result["interrupted"] is True
    assert sum("Waiting for network" in s for s in agent.statuses) == 1
    assert retry.auto_recovery_cycles_used == 1
    assert (_record(agent)["closed_reason"], _record(agent)["remaining_attempts"]) == ("stopped", 4)


@pytest.fixture
def _probe_tables(monkeypatch):
    """A scripted first hop (the conftest starts each test with empty probe/reconnect tables): ``connects``
    records every TCP connect, ``hold`` keeps a connect in flight, ``up`` decides whether it succeeds."""
    import contextlib
    import threading
    from agent import turn_recovery_autorecover as ar
    state = SimpleNamespace(connects=[], hold=threading.Event(), up=threading.Event())
    state.hold.set()

    def _connect(hop, timeout=None):
        state.connects.append((hop, state.up.is_set()))
        state.hold.wait(10)
        if not state.up.is_set():
            raise ConnectionRefusedError(111, "refused")
        return contextlib.nullcontext()
    # The module's own binding: in a fresh process hermes_bootstrap swaps the process-wide
    # socket.create_connection for its racer when first_hop() runs, after a global stub would be set.
    monkeypatch.setattr(ar, "socket", SimpleNamespace(create_connection=_connect))
    yield ar, state
    state.up.set()  # a failed assertion must not leave probe or turn threads parked on these events
    state.hold.set()


def test_simultaneous_polls_share_one_probe_per_hop_and_stop_cancels_only_its_turn(_probe_tables, monkeypatch):
    """Two turns poll the same hop at once: one connect answers both. A third turn on another
    hop is never answered by it. Stop on one turn returns at once while the other still gets the
    verdict, and the shared table keeps only ``(host, port)`` — no URL, credential or profile data."""
    import threading
    from agent.turn_recovery_autorecover import first_hop
    from tests.waiting import wait_until
    ar, net = _probe_tables
    monkeypatch.setattr(ar, "_PROBE_TIMEOUT_S", 30.0)
    profile_a, profile_b, other = _Agent(), _Agent(), _Agent()
    profile_a.base_url = "https://alice:sk-a-secret@api.example.test/v1"
    profile_b.base_url = "https://bob:sk-b-secret@api.example.test/v2"
    other.base_url = "https://other.example.test/v1"
    hop, other_hop = first_hop(profile_a), first_hop(other)
    assert hop == first_hop(profile_b) == ("api.example.test", 443)
    assert other_hop == ("other.example.test", 443)

    net.hold.clear()
    verdicts = {}
    runs = [threading.Thread(target=lambda a=a, h=h, k=k: verdicts.__setitem__(k, ar.hop_reachable(a, h)), daemon=True)
            for a, h, k in ((profile_a, hop, "a"), (profile_b, hop, "b"), (other, other_hop, "other"))]
    for run in runs[1:]:
        run.start()
    wait_until(lambda: len(net.connects) == 2, timeout=5)
    worker = ar._PROBES[hop][0]
    joined = threading.Event()
    join = worker.join

    def observe_join(timeout=None):
        if threading.current_thread() is runs[0]:
            joined.set()
        return join(timeout)

    monkeypatch.setattr(worker, "join", observe_join)
    runs[0].start()
    assert joined.wait(5)
    profile_a._interrupt_requested = True  # Stop on profile A while the shared probe is still in flight
    runs[0].join(5)
    assert verdicts == {"a": None} and runs[1].is_alive()
    net.up.set()
    net.hold.set()
    for run in runs[1:]:
        run.join(5)
    assert verdicts == {"a": None, "b": True, "other": True}
    assert len(net.connects) == 2 and {h for h, _ in net.connects} == {hop, other_hop}
    assert set(ar._PROBES) <= {hop, other_hop}
    assert "secret" not in repr(ar._PROBES) and "alice" not in repr(ar._PROBES)
    # A later poll by the same turn never reuses a finished check from before its last one (a check still running is joined).
    assert ar.hop_reachable(profile_b, hop, newer_than=__import__("time").monotonic()) is True
    assert len(net.connects) == 3
    net.up.clear()
    assert ar.hop_reachable(profile_b, hop) is False


@pytest.mark.parametrize("overrun", ["poll", "probe", "stagger", "down"])
def test_a_hop_answering_at_the_wait_limit_resumes_and_a_silent_one_gives_up(monkeypatch, overrun):
    """The last poll (``poll``), a check (``probe``) or the reconnect stagger (``stagger``) ends past
    the limit: the hop's check still decides, so a hop that answers resumes the same call, and the
    spent budget sends a later connect failure to the ladder. ``down``: the check at the limit fails
    and the wait gives up without another poll."""
    from agent import turn_recovery_autorecover as ar
    now = 0.0
    probes = []

    def check(*args, **kwargs):
        nonlocal now
        probes.append(now)
        if len(probes) == 1 or overrun == "down":
            return False
        if overrun == "probe":
            now = 2.1
        return True

    def sleep(agent, seconds, retry, **kwargs):
        nonlocal now
        now = 2.1 if overrun in ("poll", "down") or now else 1.0

    monkeypatch.setattr(ar, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(ar, "offline_wait_seconds", lambda: 60.0)
    monkeypatch.setattr(ar, "first_hop", lambda agent: ("example.test", 443))
    monkeypatch.setattr(ar, "hop_reachable", check)
    monkeypatch.setattr(ar, "poll_slice", lambda polls: 1.0)
    monkeypatch.setattr(ar, "reconnect_delay", lambda hop: 0.5)
    monkeypatch.setattr("agent.turn_interrupt_exit.interruptible_backoff_sleep", sleep)
    agent, retry, err = _Agent(), TurnRetryState(offline_waited_s=58.0), _connect_error(443)
    verdict = ar.wait_for_network(agent, err, classify_api_error(err, provider="custom"), retry,
                                  messages=[], conversation_history=None, api_call_count=1)
    resumed = overrun != "down"
    assert verdict == ({"action": "continue"} if resumed else None)
    assert probes == ([0.0, 2.1] if overrun in ("poll", "down") else [0.0, 1.0])
    assert retry.offline_waited_s == 60.0
    assert any("Network back" in s for s in agent.statuses) is resumed
    assert any("wait limit reached" in s for s in agent.statuses) is not resumed


@pytest.mark.real_retry_backoff
@pytest.mark.parametrize("recovered", [True, False])
def test_final_poll_rechecks_a_peer_verdict_from_before_the_limit(_probe_tables, monkeypatch, recovered):
    """Another turn's check finishes inside the share window just before the limit, then the route
    flips. The check at the limit connects again instead of reusing that stale verdict: a hop that
    came back resumes the call, one that went down gives up."""
    ar, net = _probe_tables
    now = 0.0
    hop = ("example.test", 443)

    def sleep(agent, seconds, retry, **kwargs):
        nonlocal now
        now = seconds - 0.4
        if not recovered:
            net.up.set()
        assert ar.hop_reachable(_Agent(), hop) is not recovered  # the peer's verdict, 0.4 s before the limit
        if recovered:
            net.up.set()
        else:
            net.up.clear()
        now = seconds

    monkeypatch.setattr(ar, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(ar, "offline_wait_seconds", lambda: 60.0)
    monkeypatch.setattr(ar, "first_hop", lambda agent: hop)
    monkeypatch.setattr("agent.turn_interrupt_exit.interruptible_backoff_sleep", sleep)
    retry = TurnRetryState(offline_waited_s=58.0, auto_recovery_cycles_used=5)
    err = _connect_error(443)
    verdict = ar.auto_recover_after_exhaustion(
        _Agent(), err, classify_api_error(err, provider="custom"), retry,
        messages=[], conversation_history=None, api_call_count=1,
    )
    assert verdict == ({"action": "continue"} if recovered else None)
    assert [up for _, up in net.connects] == [False, not recovered, recovered]
    assert retry.offline_waited_s == 60.0


@pytest.mark.real_retry_backoff
def test_offline_poll_intervals_are_bounded():
    from agent.turn_recovery_autorecover import poll_slice
    for polls, (low, high) in enumerate(((4, 6), (8, 12), (12, 18), (12, 18))):
        assert low <= poll_slice(polls) <= high


@pytest.mark.real_retry_backoff
@pytest.mark.parametrize("spent", [0.0, 57.0])
def test_overlapping_waits_resume_staggered_inside_budget_and_stop_still_wins(_probe_tables, monkeypatch, spent):
    import threading
    from agent.turn_recovery_autorecover import wait_for_network
    from tests.waiting import wait_until
    ar, net = _probe_tables
    monkeypatch.setattr(ar, "time", SimpleNamespace(monotonic=lambda: 11.0 if net.up.is_set() else 10.0))
    monkeypatch.setattr(ar, "_RECONNECT_SPACING_S", 5.0)
    monkeypatch.setattr(ar, "offline_wait_seconds", lambda: 60.0)
    sleeps = []

    def _sleep(agent, seconds, _retry, **kwargs):
        if not net.up.is_set():
            sleeps.append((agent, "down", seconds))
            net.up.wait(10)
            return None
        sleeps.append((agent, "stagger", seconds))
        return agent.sleep_outcome
    monkeypatch.setattr("agent.turn_interrupt_exit.interruptible_backoff_sleep", _sleep)
    err = _connect_error(443)
    classified = classify_api_error(err, provider="custom")

    def _wait(agent, retry, out):
        msgs = [{"role": "user", "content": "hi"}, {"role": "tool", "tool_call_id": "t1", "content": "ok"}]
        before = [dict(m) for m in msgs]
        out[agent] = (wait_for_network(agent, err, classified, retry, messages=msgs,
                                       conversation_history=None, api_call_count=1), msgs == before)

    agents = [_Agent(), _Agent()]
    for agent, key in zip(agents, ("sk-a", "sk-b")):
        agent.base_url = f"https://u:{key}@api.example.test/v1"
    retries = [TurnRetryState(offline_waited_s=spent) for _ in agents]
    out = {}
    runs = [threading.Thread(target=_wait, args=(a, r, out), daemon=True) for a, r in zip(agents, retries)]
    for run in runs:
        run.start()
    wait_until(lambda: sum(1 for _, kind, _ in sleeps if kind == "down") == 2, timeout=5)
    net.up.set()
    for run in runs:
        run.join(10)
    assert set(out) == set(agents)  # both turns finished
    assert all(verdict == {"action": "continue"} and kept for verdict, kept in out.values())
    assert [up for _, up in net.connects].count(True) == 1  # one probe saw the reconnect for both
    staggered = [s for _, kind, s in sleeps if kind == "stagger"]
    if spent:
        assert staggered == []
    else:
        assert len(staggered) == 1 and 5.0 <= staggered[0] <= 10.0
    assert all(r.offline_waited_s < 60.0 for r in retries)
    assert all(sum("Waiting for network" in s for s in a.statuses) == 1 for a in agents)

    late = _Agent()
    late.base_url = "https://api.example.test/v1"
    late.sleep_outcome = {"interrupted": True}
    monkeypatch.setattr(ar, "_PROBES", {})  # a new outage: the reconnect probe above is not reused
    monkeypatch.setattr(ar, "_RELEASES", {("api.example.test", 443): (10.0, 1)})
    net.up.clear()
    t = threading.Thread(target=_wait, args=(late, TurnRetryState(), out), daemon=True)
    t.start()
    wait_until(lambda: any(a is late for a, *_ in sleeps), timeout=5)
    net.up.set()
    t.join(10)
    assert out[late] == ({"action": "return", "result": {"interrupted": True}}, True)
    assert not any("Network back" in s for s in late.statuses)


def test_a_later_arrival_continues_the_slot_count_of_its_release_window(monkeypatch):
    from agent import turn_recovery_autorecover as ar
    hop = ("api.example.test", 443)
    monkeypatch.setattr(ar, "_RELEASES", {})
    now = 100.0
    monkeypatch.setattr(ar, "time", SimpleNamespace(monotonic=lambda: now))
    assert ar.reconnect_delay(hop) == 0
    now += 6.0
    for i in range(1, 9):
        delay = ar.reconnect_delay(hop)
        assert i * ar._RECONNECT_SPACING_S <= delay <= (i + 1) * ar._RECONNECT_SPACING_S


def test_a_large_reconnect_burst_spreads_over_the_window_and_hops_stay_separate(monkeypatch):
    """Sixty turns released by one hop at once resume spread over the stagger window, not piled at its
    cap; a turn on another hop is first in its own queue."""
    from agent import turn_recovery_autorecover as ar
    monkeypatch.setattr(ar, "_RELEASES", {})
    delays = [ar.reconnect_delay(("api.example.test", 443)) for _ in range(60)]
    assert delays[0] == 0 and max(delays) <= ar._RECONNECT_STAGGER_CAP_S
    assert sum(d >= ar._RECONNECT_STAGGER_CAP_S - ar._RECONNECT_SPACING_S for d in delays) <= 3
    assert ar.reconnect_delay(("other.example.test", 443)) == 0


def test_a_short_rate_limit_waits_on_the_ladder_and_leaves_the_outage_budget_alone(boot):
    """A plain 429 parks per call on the 30/60/120 s curve; five spent cycles still leave a later 503 its full ladder."""
    agent = boot()
    retry = TurnRetryState(primary_recovery_attempted=True)
    throttled = _Err(429, "Too Many Requests")
    for cycle in range(1, 6):
        verdict, _ = _settle(agent, throttled, retry=retry)
        assert verdict.action == "continue"
        assert "Rate limited" in agent.statuses[-1] and f"(cycle {cycle}/5)" in agent.statuses[-1]
    verdict, _ = _settle(agent, throttled, retry=retry)
    assert verdict.action == "return" and "still rate limited" in agent.statuses[-1]
    verdict, _ = _settle(agent, _Err(503, "down"))
    assert verdict.action == "continue" and _record(agent)["remaining_attempts"] == 4

    with patch("agent.retry_utils.jittered_backoff", lambda n, *, base_delay, max_delay, **_: min(base_delay * 2 ** (n - 1), max_delay)):
        assert [ladder_wait_seconds(c, throttled, reason=FailoverReason.rate_limit) for c in range(1, 6)] == [30, 60, 120, 120, 120]


@pytest.mark.parametrize("cycles,headers,message,waits", [
    (5, {"Retry-After": "90"}, "Too Many Requests", True),
    (5, {"Retry-After": "550"}, "Too Many Requests", False),  # past 30+60+120+120+120 = 450 s
    (10, {"Retry-After": "700"}, "Too Many Requests", True),
    (5, {}, "Rate limit reached, resets in 2 hours", False),
    (5, {}, "This request would exceed your account's rate limit. You've hit your weekly limit · resets {date}, 3pm (UTC)", False),
])
def test_a_limit_resetting_past_the_ladders_reach_ends_the_turn_now(cycles, headers, message, waits):
    message = message.replace("{date}", f"{datetime.now(UTC) + timedelta(days=2):%b %d}")
    verdict, retry = _settle(_Agent(cycles=cycles), _Err(429, message, headers))
    assert (verdict.action, retry.auto_recovery_cycles_used) == (("continue", 1) if waits else ("return", 0))


def test_a_rate_limit_on_a_long_answers_continuation_keeps_the_part_already_shown():
    from agent.turn_recovery_autorecover import ladder_eligible
    err = _Err(429, "Too Many Requests")
    verdict = classify_api_error(err, provider="custom")
    shown = [{"role": "assistant", "content": "First half", "_length_continuation_fragment": True}]
    assert ladder_eligible(_Agent(), err, verdict, []) and not ladder_eligible(_Agent(), err, verdict, shown)


def test_an_attended_free_model_cooldown_still_ends_the_turn(monkeypatch):
    """#134049: a person on the free model is told the reset time instead of sitting through it."""
    monkeypatch.setattr("hermes_cli.anon_auth.on_free_model", lambda agent, base_url: True)
    monkeypatch.setattr("agent.session_source.is_attended", lambda agent: True)
    verdict, retry = _settle(_Agent(), _Err(429, "Too Many Requests", {"Retry-After": "300"}))
    assert (verdict.action, retry.auto_recovery_cycles_used) == ("return", 0)
