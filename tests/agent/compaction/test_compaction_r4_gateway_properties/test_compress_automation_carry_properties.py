"""Zero-mock properties: compressed turn receipts and automation rows across manual compresses.

Every example opens a fresh ``HERMES_HOME`` (its own ``TemporaryDirectory``, a real ``config.yaml``, the
process home override and ``HERMES_HOME`` both pointed at it, cwd inside it) and closes its stores with
``persistence_assembly.close_stores_under``. The objects are the production ones: a full ``GatewayRunner``
with ``initialize_session_authority`` (its drains run for real), real ``AIAgent`` turns, the real
``mutate_session`` compress, the real goal judge and the real store publications.

Properties:

1. A real in-place compaction inside a turn (the post-tool pre-API compaction) stores the replacement transcript
   whole, with the runner's proven ``current_turn_user_idx`` addressing the turn's user row and every tool output
   after it kept. (The rotated receipt is the FIFO property in ``test_route_fifo_reset_properties``.)
2. ``session_rules.results.compact_result`` (pure): a compressed result (rotated or in place) keeps every row; any
   other keeps exactly the rows after the proven boundary, whatever user-role nudges follow and however the
   payload differs from the stored row (text vs parts, an image hint); in-memory turn keys never reach the stored
   copy; the live result is never mutated; idempotent.
3. An in-place manual compress leaves goal/loop/heartbeat rows byte for byte on the live session (blocker,
   evidence, newer-release fields) and the managers read them.
4. A goal verdict and a loop stop judged while manual compresses rotate the conversation ``h`` times land once on
   the live continuation (the parents keep ``cleared`` copies), or are dropped when the row changed there
   meanwhile.
5. A rotation moves each family's row per the carry rule: readable, not-cleared rows move byte for byte, unreadable
   rows stay and never block another family, an existing child row wins except a cleared heartbeat; the carry
   rolls back with its publication.

Stand-ins, each at a boundary:

* ``FakeLLMServer``: the loopback model for turns, the compression summary and the goal judge. Its
  ``prompt_tokens_fn`` reports one oversized prompt so the agent compacts mid-turn; the judge race runs its
  rotations from the server's own aux responder (the judge model is "thinking" while the compresses land).
* ``_DiscordOutbox``: the real ``DiscordAdapter`` with only ``send`` replaced by a recorder (no Discord API).
* The rotations call ``persistence.sqlite.workers._compression.publish_on_connection`` on the goals store's own
  connection: the rotation body (carry included) a manual compress and a worker receipt commit.
* The judge race's runner is ``GatewayRunner.__new__`` (the viewer only reads its goal-turn budget from config).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import sqlite3
import tempfile
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, Phase, example, given, settings
from hypothesis import strategies as st

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import SendResult
from gateway.platforms.event import MessageEvent
from hermes_cli.observability.shared_metrics_consent import OFFER_VERSION
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from persistence_assembly import close_stores_under
from session_rules.results import compact_result
from session_rules.turns import TURN_TOKEN
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, ToolCall
from tests.fixtures.storage_seed import seed_messages
from tests.waiting import async_wait_until

Row = dict[str, Any]


def _slow(examples: int) -> settings:
    """Loopback cells: no shrinking, no deadline, few examples."""
    return settings(max_examples=examples, deadline=None, phases=[Phase.explicit, Phase.reuse, Phase.generate],
                    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow])
_ACTOR_CAPS = frozenset({"session:create", "session:read", "session:submit", "session:control"})


@pytest.fixture(scope="module")
def llm():
    with FakeLLMServer() as srv:
        yield srv


# --- per-example profile -----------------------------------------------------------------------


@contextlib.contextmanager
def _env(**values: str):
    saved = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, old in saved.items():
            os.environ.pop(key, None) if old is None else os.environ.__setitem__(key, old)


@contextlib.contextmanager
def _profile(base_url: str = "http://127.0.0.1:9/v1", **sections: Any):
    """A fresh profile home with a real config.yaml (JSON is valid YAML), bound for this example only."""
    with tempfile.TemporaryDirectory(prefix="r4w3-", ignore_cleanup_errors=True) as tmp:
        home, cwd = Path(tmp) / "home", Path(tmp) / "cwd"
        home.mkdir()
        cwd.mkdir()
        config = {"model": {"provider": "custom", "base_url": base_url, "default": "fake-model",
                            "context_length": 128000},
                  "agent": {"api_max_retries": 1},
                  "telemetry": {"shared_metrics": {"enabled": False, "send": False, "offer_version": OFFER_VERSION}},
                  "auxiliary": {"title_generation": {"enabled": False}},
                  "platform_toolsets": {"discord": ["todo"], "cli": []},
                  "database": {"synchronous": "off"},  # durability is not under test; fsync is per-example cost
                  **sections}
        (home / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
        (home / ".env").write_text("OPENAI_API_KEY=sk-fake-e2e\n", encoding="utf-8")
        token, previous = set_hermes_home_override(home), os.getcwd()
        os.chdir(cwd)
        try:
            with _env(HERMES_HOME=str(home), DISCORD_ALLOWED_USERS="42"):
                yield home
        finally:
            os.chdir(previous)
            reset_hermes_home_override(token)
            close_stores_under(home)


def _runtime_cls():
    from plugins.platforms.discord.adapter import DiscordAdapter

    class _DiscordOutbox(DiscordAdapter):
        async def send(self, chat_id, content, reply_to=None, metadata=None, **_kw):
            return SendResult(success=True, message_id="1")

    return _DiscordOutbox


async def _native_runtime():
    """A full runner + session authority serving one Discord DM through the real adapter wiring."""
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority

    runner = GatewayRunner(GatewayConfig())
    adapter = _runtime_cls()(PlatformConfig(enabled=True, token="fixture-token", typing_indicator=False))
    runner.adapters = {Platform.DISCORD: adapter}
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="owner")
    runner._wire_adapter_handlers(adapter)
    return runner, authority, adapter.build_source(chat_id="42", chat_type="dm", user_id="42")


def _close(runner) -> None:
    """Stop the runner's executors and close its handles before the example's home goes away."""
    runner._shutdown_executor(drain_timeout=1)
    runner.session_store.close_all_db_handles()
    runner.close_all_session_db_handles()


async def _admit(runner, authority, event):
    from gateway.session_ingress_context import native_callback
    from hermes_constants import get_hermes_home

    with native_callback(runner, event, get_hermes_home()):
        return await authority.admit_native(event)


def _user_text(record: dict) -> str:
    users = [m for m in record["body"]["messages"] if m.get("role") == "user"]
    content = users[-1]["content"] if users else ""
    if isinstance(content, list):
        content = " ".join(part.get("text", "") for part in content if isinstance(part, dict))
    return str(content).split("\n\n[System note")[0]


def _stored(db, admission_id: str) -> dict:
    return db.admissions.settled_result(admission_id=admission_id).result["result"]


def _row_texts(messages) -> list:
    return [m.get("content") for m in messages if isinstance(m, dict)]


async def _local_chat(cwd: Path):
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor
    from gateway.session_local import create_local_session

    runner = GatewayRunner(GatewayConfig())
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="fixture")
    user = SessionActor("uid:1000", "default", _ACTOR_CAPS, "native")
    ref = create_local_session(authority, user, {"request_id": "chat", "source": "gui", "cwd": str(cwd),
                                                 "model": "fixture", "toolsets": []})
    return runner, authority, user, ref


# --- 1. a real in-place compaction inside a turn ---------------------------------------------


@_slow(2)
@example(pairs=4, tools=1)
@given(pairs=st.integers(4, 6), tools=st.integers(1, 2))
def test_turn_compacted_in_place_stores_the_whole_replacement_with_its_boundary(llm, pairs, tools):
    big = {"calls": 0}

    def tokens(body):  # the first tool round trip reports a prompt past the window: compaction mid-turn
        if not body.get("tools"):
            return 100
        big["calls"] += 1
        return 150000 if big["calls"] == 1 else 100

    script = [ToolCall("todo", {"todos": [{"id": f"t{i}", "content": f"step {i}", "status": "pending"}]})
              for i in range(tools)] + [Text("done")]
    llm.reset(script=script, prompt_tokens_fn=tokens)
    with _profile(llm.base_url, compression={"protect_first_n": 1, "protect_last_n": 2,
                                              "min_tail_user_messages": 1}):
        async def scenario():
            runner, authority, source = await _native_runtime()
            db = authority.persistence
            entry = runner.session_store.get_or_create_session(source)
            history = []
            for i in range(pairs):
                history += [{"role": "user", "content": f"HISTORY_{i} " + "lorem " * 400},
                            {"role": "assistant", "content": f"answer {i} " + "ipsum " * 400}]
            seed_messages(db, entry.session_id, *history)
            receipt = await _admit(runner, authority, MessageEvent(text="go", source=source, message_id="go"))
            await async_wait_until(
                lambda: db.admissions.get(admission_id=receipt.admission_id).status == "terminal",
                timeout=60, what="turn settled")
            stored = _stored(db, receipt.admission_id)
            assert stored["_compressed"] is True and stored["compacted_in_place"] is True
            assert stored["session_id"] == entry.session_id
            messages = stored["messages"]
            assert len(messages) < len(history) + 2 * tools + 2  # the replacement, not the old history
            assert str(messages[0]["content"]).startswith("HISTORY_0")  # cut nowhere: the head survives
            idx = stored["current_turn_user_idx"]
            assert messages[idx]["role"] == "user" and messages[idx]["content"] == "go"
            outputs = [m for m in messages[idx + 1:] if m.get("role") == "tool"]
            assert len(outputs) == tools and messages[-1]["content"] == "done"
            _close(runner)

        asyncio.run(scenario())


# --- 2. compact_result (pure) ------------------------------------------------------------------

_word = st.text(alphabet="abcdefghij ", min_size=1, max_size=12)


@st.composite
def turn_results(draw):
    kind = draw(st.sampled_from(["rotated", "in_place", "plain"]))
    rows: list[Row] = []
    if kind != "plain" or draw(st.booleans()):
        rows.append({"role": "user", "content": "[CONTEXT COMPACTION] " + draw(_word), "_compressed_summary": True})
    for i in range(draw(st.integers(0, 3))):
        rows += [{"role": "user", "content": f"old {i} {draw(_word)}"}, {"role": "assistant", "content": f"a{i}"}]
    text = draw(_word)
    rewritten = draw(st.booleans())  # the stored row differs from the payload (image hint)
    payload = draw(st.sampled_from(["str", "parts"]))
    user_message: Any = text if payload == "str" else [{"type": "text", "text": text}]
    idx = len(rows)
    rows.append({"role": "user", "content": text + ("\n[Image attached at: /x.png]" if rewritten else "")})
    for t in range(draw(st.integers(0, 3))):
        call = f"c{t}"
        rows += [{"role": "assistant", "content": "", "tool_calls": [
            {"id": call, "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
                 {"role": "tool", "tool_call_id": call, "content": f"tool-output-{t}"}]
    for flag in draw(st.lists(st.sampled_from(["_verification_stop_synthetic", "_pre_verify_synthetic"]),
                              max_size=2)):
        rows += [{"role": "user", "content": "Before finishing, verify.", flag: True},
                 {"role": "assistant", "content": "interim"}]
    rows.append({"role": "assistant", "content": "answer"})
    for i in draw(st.sets(st.integers(0, len(rows) - 1), max_size=2)):
        rows[i] = {**rows[i], TURN_TOKEN: "live"}
    value = {"messages": rows, "current_turn_user_idx": idx, "tools": [{"name": "read_file"}],
             "final_response": "answer"}
    if kind != "plain":
        value["_compressed"] = True
    return kind, value, idx, user_message


@settings(max_examples=150, deadline=None)
@example(spec=("in_place", {"messages": [
    {"role": "user", "content": "[CONTEXT COMPACTION] summary", "_compressed_summary": True},
    {"role": "user", "content": "continue"}, {"role": "assistant", "content": "compressed answer"}],
    "_compressed": True}, 1, "continue"))
@example(spec=("plain", {"messages": [
    {"role": "user", "content": "old question"},
    {"role": "user", "content": "continue\n[Image attached at: /x.png]"},
    {"role": "assistant", "content": "", "tool_calls": [
        {"id": "t1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
    {"role": "tool", "tool_call_id": "t1", "content": "tool-output-sentinel"},
    {"role": "user", "content": "Before finishing, verify.", "_verification_stop_synthetic": True},
    {"role": "assistant", "content": "answer"}], "current_turn_user_idx": 1}, 1,
    [{"type": "text", "text": "continue"}]))
@given(spec=turn_results())
def test_compact_result_keeps_the_replacement_or_the_proven_turn_suffix(spec):
    kind, value, idx, user_message = spec
    original = json.loads(json.dumps(value))
    stored = compact_result({"result": value}, user_message=user_message)["result"]
    assert value == original  # the live result is never mutated
    clean = [{k: v for k, v in m.items() if k != TURN_TOKEN} for m in original["messages"]]
    assert "tools" not in stored and all(TURN_TOKEN not in m for m in stored["messages"])
    if kind != "plain":
        assert stored["messages"] == clean  # the whole replacement: the next chained turn sends no old history
    else:
        assert stored["messages"] == clean[idx + 1:]
        assert stored["_messages_are_turn_suffix"] is True and "current_turn_user_idx" not in stored
        outputs = [m["content"] for m in clean[idx + 1:] if m["role"] == "tool"]
        assert [m["content"] for m in stored["messages"] if m["role"] == "tool"] == outputs
    assert compact_result({"result": stored}, user_message=user_message)["result"]["messages"] == stored["messages"]


# --- 3. automation rows across manual compresses -----------------------------------------------

_FAMILIES = ("goal", "loop", "heartbeat")


def _automation_rows(goal_text: str = "ship the research notes", extra: Any = True) -> dict[str, str]:
    """Command-side rows: a goal paused on the user with recorded progress, a paused loop and heartbeat, and
    a field from a newer release on every family."""
    from hermes_cli.goals.manager import NEEDS_USER_PAUSE_PREFIX, GoalState
    from session_rules.automation import HeartbeatState, LoopState

    goal = GoalState(goal=goal_text, status="paused", created_at=1.0,
                     paused_reason=NEEDS_USER_PAUSE_PREFIX + "which bucket?", last_verdict="needs_user",
                     blocker_since=123.5, blocker_seq=7, criteria_initialized=True, subgoals=["draft"],
                     evidence={"draft": ["done", "notes.md written"]})
    states = (("goal", goal), ("loop", LoopState(prompt="check CI", status="paused", interval_seconds=60.0)),
              ("heartbeat", HeartbeatState(prompt="still there?", interval_seconds=600, status="paused")))
    return {family: json.dumps(dict(json.loads(state.to_json()), added_by_a_later_release={"kept": extra}))
            for family, state in states}


def _meta(home: Path, key: str):
    with contextlib.closing(sqlite3.connect(f"file:{home / 'state.db'}?mode=ro", uri=True)) as db:
        row = db.execute("SELECT value FROM state_meta WHERE key=?", (key,)).fetchone()
    return row[0] if row else None


@_slow(2)
@example(goal_text="ship the research notes", extra=True, pairs=4)
@given(goal_text=st.sampled_from(["ship the research notes", "draft the release plan"]),
       extra=st.one_of(st.booleans(), st.integers(0, 9)), pairs=st.integers(4, 6))
def test_manual_compress_keeps_automation_on_the_live_session(llm, goal_text, extra, pairs):
    from gateway.session_ancillary import control_snapshot
    from gateway.session_mutations import mutate_session
    from hermes_cli.goals.manager import load_goal
    from hermes_cli.loops import LoopManager
    from hermes_state import SessionDB

    llm.reset()
    seeded = _automation_rows(goal_text, extra)
    with _profile(llm.base_url, compression={"protect_first_n": 1, "protect_last_n": 2,
                                              "min_tail_user_messages": 1}) as home:
        async def scenario():
            runner, authority, user, ref = await _local_chat(home.parent / "cwd")
            sid, store = ref.session_id, authority.persistence
            for i in range(pairs):
                seed_messages(store, sid, {"role": "user", "content": f"HISTORY_{i} " + "lorem " * 60},
                              {"role": "assistant", "content": f"answer {i} " + "ipsum " * 60})
            with contextlib.closing(SessionDB(home / "state.db")) as db:
                for family, value in seeded.items():
                    db.set_meta(f"{family}:{sid}", value)
            row = store.sessions.get(sid)
            result = await mutate_session(authority, user, ref, {
                "session_id": sid, "request_id": "compress", "expected_revision": row.runtime_revision,
                "expected_generation": row.runtime_generation, "operation": "compress", "payload": {}})
            control = control_snapshot(authority, ref)  # what the desktop and the goal controls read
            _close(runner)
            return sid, result, control

        sid, result, control = asyncio.run(scenario())
        assert result["target_session_id"] == result["previous_target_session_id"] == sid  # compacted in place
        assert len(llm.aux_requests()) == 1  # the summary really ran
        assert {family: _meta(home, f"{family}:{sid}") for family in _FAMILIES} == seeded  # byte for byte
        assert (control["goal"]["title"], control["goal"]["status"]) == (goal_text, "paused"), control
        assert (control["loop"]["prompt"], control["loop"]["status"]) == ("check CI", "paused"), control
        assert control["heartbeat"]["status"] == "paused", control
        goal, loop = load_goal(sid), LoopManager(sid).state
        assert (goal.goal, goal.status, goal.blocker_seq) == (goal_text, "paused", 7)
        assert (loop.prompt, loop.status) == ("check CI", "paused")


def _rotate(parent: str, child: str) -> None:
    """A manual compress's publication on the goals store's own connection (carry included)."""
    from hermes_cli.goals import manager as goals
    from persistence.sqlite.workers._compression import publish_on_connection

    holder = goals._get_session_db()._store.holder()
    with holder._lock:
        conn = holder._conn
        if not conn.in_transaction:
            conn.execute("BEGIN IMMEDIATE")
        publish_on_connection(holder, conn, parent_session_id=parent, child_session_id=child, source="cli",
                              messages=[{"role": "user", "content": "summary"}], require_compression_lease=False)
        conn.commit()


@_slow(6)
@example(hops=2, stale=False)
@example(hops=2, stale=True)
@given(hops=st.integers(1, 3), stale=st.booleans())
def test_a_judgement_racing_manual_compresses_lands_on_the_continuation(llm, hops, stale):
    """The viewer judges a turn off the session's mutation lock, so manual compresses may rotate the conversation
    mid-judge, ``hops`` times. The goal verdict and the loop's stop decision then apply exactly once to the rows
    on the live continuation; a row changed there meanwhile (a replaced goal, a paused loop) wins and the stale
    decision is dropped."""
    from gateway.run import GatewayRunner
    from gateway.session_viewer_automation import invoke
    from hermes_cli.goals import manager as goals
    from hermes_cli.loops import LoopManager
    from hermes_state import SessionDB

    chains = {kind: [f"{kind[0]}{i}" for i in range(hops + 1)] for kind in ("goal", "loop")}
    verdicts = {"goal": '{"verdict": "continue", "reason": "progress"}',
                "loop": '{"verdict": "done", "reason": "green"}'}
    rotated: list[str] = []

    def judge(record):  # the auxiliary judge model: the compresses land while it "thinks"
        prompt = json.dumps(record["body"]["messages"])
        kind = "goal" if "ship the notes" in prompt else "loop"
        if kind not in rotated:
            rotated.append(kind)
            for parent, child in pairwise(chains[kind]):
                _rotate(parent, child)
            if stale and kind == "goal":
                goals.GoalManager(chains["goal"][-1]).set("a different objective")
            elif stale:
                LoopManager(chains["loop"][-1]).pause()
        return Text(verdicts[kind])

    llm.reset()
    llm.set_aux_responder(judge)
    with _profile(llm.base_url) as home:
        with contextlib.closing(SessionDB(home / "state.db")) as db:
            for first, *_ in chains.values():
                db.create_session(first, source="cli")
                db.append_message(first, role="user", content="hello")
        goals.GoalManager("g0").set("ship the notes")
        LoopManager("l0").set("check CI", interval_seconds=300, until="CI is green")
        loop = LoopManager("l0")
        loop.state.next_due_at = 0
        assert loop.fire_tick()
        runner = GatewayRunner.__new__(GatewayRunner)
        goal = invoke(runner, "goal", "g0", "evaluate_after_turn", ["wrote the draft"], {"user_initiated": True})
        tick = invoke(runner, "loop", "l0", "complete_tick", ["CI is green"], {})
        goal, tick = goal["value"], tick["value"]
        assert rotated == ["goal", "loop"]  # each judgement really raced its rotations
        live_goal, live_loop = goals.load_goal(chains["goal"][-1]), LoopManager(chains["loop"][-1]).state
        assert [goals.load_goal(s).status for s in chains["goal"][:-1]] == ["cleared"] * hops
        assert [LoopManager(s).state.status for s in chains["loop"][:-1]] == ["cleared"] * hops
        if stale:  # the replacement and the pause stand untouched
            assert goal["verdict"] == "superseded" and not goal["should_continue"], goal
            assert live_goal.goal == "a different objective" and live_goal.turns_used == 0
            assert not tick["stopped"] and tick["reason"] == "tick claim lost", tick
            assert live_loop.status == "paused" and not live_loop.awaiting_response
        else:
            assert goal["verdict"] == "continue" and goal["should_continue"], goal
            assert (live_goal.status, live_goal.turns_used, live_goal.last_reason) == ("active", 1, "progress")
            assert tick["stopped"] and tick["status"] == "done", tick
            assert live_loop.status == "done" and not live_loop.awaiting_response and not live_loop.queued_turn
    llm.set_aux_responder(None)


_BAD = st.sampled_from(["{broken", "[]", "null", "7"])
# per family: (parent row, child row); each is absent, a readable state (active/paused/cleared) or unreadable
_SLOT = st.one_of(st.none(), st.sampled_from(["active", "paused", "cleared"]), _BAD.map(lambda b: ("bad", b)))


def _slot_value(family: str, slot, seeded: dict[str, str], tag: str):
    if slot is None or isinstance(slot, tuple):
        return None if slot is None else slot[1]
    return json.dumps(dict(json.loads(seeded[family]), status=slot, tag=tag))


@settings(max_examples=30, deadline=None)
@example(slots={"goal": (("bad", "{broken"), None), "heartbeat": ("paused", ("bad", "{broken")),
                "loop": ("paused", None)})
@example(slots={"goal": (("bad", "[]"), None), "heartbeat": ("paused", ("bad", "[]")), "loop": ("paused", None)})
@example(slots={"goal": (("bad", "null"), None), "heartbeat": ("paused", ("bad", "null")),
                "loop": ("paused", None)})
@example(slots={"goal": ("active", "cleared"), "heartbeat": ("active", "cleared"), "loop": ("paused", "paused")})
@given(slots=st.fixed_dictionaries({f: st.tuples(_SLOT, _SLOT) for f in _FAMILIES}))
def test_rotation_moves_each_family_by_the_carry_rule(slots):
    """Readable, not-cleared parent rows move byte for byte and the parent keeps a ``cleared`` copy; unreadable
    rows never move and never block another family; a child row already there wins, except a cleared
    heartbeat, which a live one replaces."""
    from hermes_state import SessionDB

    seeded = _automation_rows()
    with _profile() as home, contextlib.closing(SessionDB(home / "state.db")) as db:
        db.create_session("parent", source="cli")
        db.append_message("parent", role="user", content="hello")
        before = {}
        for family, (parent_slot, child_slot) in slots.items():
            for sid, slot in (("parent", parent_slot), ("child", child_slot)):
                if (value := _slot_value(family, slot, seeded, sid)) is not None:
                    db.set_meta(f"{family}:{sid}", value)
                before[family, sid] = value
        _rotate("parent", "child")
        assert db.get_session("child")["parent_session_id"] == "parent"
        for family, (parent_slot, child_slot) in slots.items():
            parent_raw, child_raw = before[family, "parent"], before[family, "child"]
            movable = isinstance(parent_slot, str) and parent_slot != "cleared"
            open_child = child_slot is None or (family == "heartbeat" and child_slot == "cleared")
            if movable and open_child:
                assert db.get_meta(f"{family}:child") == parent_raw
                assert json.loads(db.get_meta(f"{family}:parent")) == dict(json.loads(parent_raw), status="cleared")
            else:
                assert (db.get_meta(f"{family}:parent"), db.get_meta(f"{family}:child")) == (parent_raw, child_raw)


@settings(max_examples=10, deadline=None)
@example(families=list(_FAMILIES))
@given(families=st.lists(st.sampled_from(_FAMILIES), min_size=1, max_size=3, unique=True))
def test_rotation_carry_rolls_back_with_its_publication(families):
    """The carry rides the publication's transaction: a receipt write that fails after it leaves the rows on
    the parent, never on a child that does not exist."""
    from hermes_cli.goals import manager as goals
    from hermes_state import SessionDB
    from persistence.sqlite.workers._compression import publish_on_connection

    seeded = {f: v for f, v in _automation_rows().items() if f in families}
    with _profile() as home, contextlib.closing(SessionDB(home / "state.db")) as db:
        db.create_session("parent", source="cli")
        db.append_message("parent", role="user", content="hello")
        for family, value in seeded.items():
            db.set_meta(f"{family}:parent", value)
        holder = goals._get_session_db()._store.holder()
        with holder._lock:
            conn = holder._conn
            if not conn.in_transaction:
                conn.execute("BEGIN IMMEDIATE")
            publish_on_connection(holder, conn, parent_session_id="parent", child_session_id="child", source="cli",
                                  messages=[{"role": "user", "content": "summary"}], require_compression_lease=False)
            for family, value in seeded.items():  # carried inside the transaction ...
                row = conn.execute("SELECT value FROM state_meta WHERE key=?", (f"{family}:child",)).fetchone()
                assert row is not None and row[0] == value
            conn.rollback()  # ... and gone with it
        assert {f: db.get_meta(f"{f}:parent") for f in seeded} == seeded
        assert all(db.get_meta(f"{f}:child") is None for f in _FAMILIES)
        assert db.get_session("child") is None
