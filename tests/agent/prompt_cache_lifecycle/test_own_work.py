"""A session that ends its turn on its own background work comes back by itself: it stays warm until that work
ends, for at most thirty minutes, also when no person types into it."""

from types import SimpleNamespace

import pytest

import agent.prompt_cache_lifecycle as pcl
from agent.prompt_cache_lifecycle import own_work
from tests.agent.prompt_cache_lifecycle.test_budget_and_caps import (_REQUEST, _chat, _Client, _fire, _respond, _setup,
                                                                     _Usage)

KEY = "agent:main:local:dm:local-abc"
_MARK = {"type": "ephemeral"}
_REQUEST_5M = {**_REQUEST, "system": [{"type": "text", "text": "sys", "cache_control": _MARK}],
               "messages": [{"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": _MARK}]}]}
_WRITE_5M = SimpleNamespace(usage=SimpleNamespace(
    input_tokens=50, output_tokens=30, cache_read_input_tokens=0, cache_creation_input_tokens=119_950,
    cache_creation=SimpleNamespace(ephemeral_5m_input_tokens=119_950, ephemeral_1h_input_tokens=0)))


@pytest.fixture
def job(monkeypatch):
    """A background process of the session whose end starts a turn; set ``exited`` to end it."""
    from terminal_backends import process_registry as module

    session = module.ProcessSession(id="proc_own_work", command="ci", session_key=KEY, notify_on_complete=True)
    monkeypatch.setitem(module.process_registry._running, session.id, session)
    return session


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(pcl.warmer.time, "time", lambda: now[0])
    monkeypatch.setattr("agent.prompt_cache_clock.time.time", lambda: now[0])
    return now


def _turn_ends(**over):
    agent = _chat(**{"_gateway_session_key": KEY, "_cache_ttl": "5m", **over})
    assert _respond(agent, _REQUEST_5M, _WRITE_5M) is None
    pcl.end_turn_prompt_cache_warming(agent)
    return agent, pcl.get_prompt_cache_warmer(agent)


def _next_timer(warmer, clock):
    clock[0] = warmer._run.next_warm_at
    _fire(warmer)


@pytest.mark.parametrize("platform", ["oneshot", "cli"])
def test_a_session_is_kept_warm_until_its_own_work_ends(job, clock, platform):
    agent, warmer = _turn_ends(platform=platform)
    for _ in range(pcl.WARM_BUDGET + 2):  # more than an idle chat gets
        _next_timer(warmer, clock)
    assert warmer.waits_on_own_work
    assert warmer.edge_decision(now=clock[0]).action is None, "its cache is still warm: nothing to compact yet"
    job.exited = True
    _next_timer(warmer, clock)
    assert warmer._run is None and not warmer.waits_on_own_work
    assert len(agent._anthropic_client.calls) == pcl.WARM_BUDGET + 2
    assert warmer.edge_decision(now=clock[0]).action == ("compact" if platform == "cli" else None)


def test_the_wait_is_over_after_thirty_minutes_even_when_the_work_still_runs(job, clock):
    agent, warmer = _turn_ends(platform="oneshot")
    while warmer._run is not None:
        _next_timer(warmer, clock)
    assert 30 * 60 <= clock[0] - 1000.0 < 35 * 60
    assert len(agent._anthropic_client.calls) == 7


@pytest.mark.parametrize("platform", ["oneshot", "cli"])
def test_one_wait_never_pays_for_a_second_rewrite(job, clock, platform):
    client = _Client()
    client._create = lambda **kw: client.calls.append(kw) or SimpleNamespace(
        usage=_Usage(50, 1, 0, 119_950), content=[], stop_reason="max_tokens")
    client.messages = SimpleNamespace(create=client._create)
    _, warmer = _turn_ends(platform=platform, _anthropic_client=client)
    _next_timer(warmer, clock)
    assert warmer._run is None
    assert len(client.calls) == 1


@pytest.mark.parametrize("change", [
    {"notify_on_complete": False}, {"session_key": KEY + "d"}, {"exited": True},
    {"notify_on_complete": False, "watch_patterns": ["ready"]},
])
def test_a_machine_session_stops_at_its_turn_end_when_nothing_will_wake_it(job, change):
    for name, value in change.items():
        setattr(job, name, value)
    agent, warmer = _turn_ends(platform="oneshot")
    assert warmer._run is None
    assert agent._anthropic_client.calls == []


@pytest.mark.parametrize("origin, waits", [("", True), ("api-session", False)])
def test_a_delegation_counts_only_when_its_result_starts_a_turn(monkeypatch, origin, waits):
    from agent.subagents import background

    monkeypatch.setattr(background, "list_async_delegations", lambda: [
        {"session_key": KEY, "status": "running", "origin_session_id": origin}])
    assert own_work.awaits_own_work(_chat(_gateway_session_key=KEY)) is waits


@pytest.fixture
def card(tmp_path, monkeypatch):
    """Subscribe a card on a second board; returns ``card(status, **subscription)``."""
    from hermes_cli import kanban_db, kanban_db_boards, kanban_db_connect, kanban_db_notify

    monkeypatch.setenv("HERMES_KANBAN_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_BOARD", raising=False)
    kanban_db_boards.create_board("side-board")

    def subscribe(status, **sub):
        conn = kanban_db_connect.connect(board="side-board")
        try:
            task = kanban_db.create_task(conn, title="review", assignee="worker")
            kanban_db_notify.add_notify_sub(conn, task_id=task, **sub)
            conn.execute("UPDATE tasks SET status = ? WHERE id = ?", (status, task))
            conn.commit()
        finally:
            conn.close()

    return subscribe


def _waits(key):
    return own_work.awaits_own_work(_chat(_gateway_session_key=key))


@pytest.mark.parametrize("status, mode, waits", [
    ("running", "wake", True), ("ready", "notify+wake", True), ("running", "notify", False),
    ("blocked", "wake", False), ("done", "wake", False),
])
def test_a_card_counts_while_it_moves_and_its_end_wakes_the_session(card, status, mode, waits):
    card(status, platform="local", chat_id="local-abc", chat_type="dm", delivery_mode=mode)
    assert _waits(KEY) is waits
    assert not _waits(KEY + "d")


def test_a_card_in_a_shared_channel_counts_for_the_session_it_wakes_only(card):
    card("running", platform="slack", chat_id="C1", chat_type="group", user_id="U1", notifier_profile="ops",
         delivery_mode="notify+wake", delivery_metadata={"scope_id": "T1"})
    assert _waits("agent:ops:slack:group:T1:C1:U1")
    for other in ("agent:ops:slack:group:T1:C1:U2", "agent:main:slack:group:T1:C1:U1",
                  "agent:ops:slack:group:T1:C1:1700000000.000100"):
        assert not _waits(other), other
