"""Hypothesis property-based & real-SQLite persistence tests for per-session Swarm Mode."""

from __future__ import annotations

from hypothesis import given, settings, strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule

from agent.swarm import (
    handle_swarm_command,
    load_state,
    toggle_session,
)
from agent.swarm.commands import _delegation_allowed_by_toolsets
from persistence.sqlite.conversation._store.compression import _CONVERSATION_MODEL_CONFIG_KEYS
from persistence.workers.vocabulary import SIDECAR_KEYS
from persistence_assembly import open_persistence, profile_scope
from session_rules.swarm_mode import (
    SWARM_COORDINATOR_TOOLS,
    SwarmRole,
    SwarmState,
    SwarmTurnKind,
    SwarmTurnSnapshot,
    begin_turn,
    complete_turn,
    decide_tool_call,
    reconcile_snapshot,
    toggle_swarm,
)
from tests.fixtures.storage_seed import seed_session

_ROLES = st.sampled_from(["standard", "swarm"])
_TURN_KINDS = st.sampled_from(["user", "worker_wake", "nudge"])
_TOOL_NAMES = st.one_of(
    st.sampled_from(sorted(SWARM_COORDINATOR_TOOLS)),
    st.sampled_from(["terminal", "read_file", "write_file", "patch", "web_search", "tool_call"]),
    st.text(min_size=1, max_size=32),
)


class SwarmStateMachine(RuleBasedStateMachine):
    """Stateful Hypothesis model checking all TLA+ Swarm Mode invariants over arbitrary traces."""

    def __init__(self) -> None:
        super().__init__()
        self.state: SwarmState = SwarmState()
        self.snapshot: SwarmTurnSnapshot | None = None
        self.compaction_gen: int = 0
        self.prev_epoch: int = 0
        self.prev_seq: int = 0

    @rule(role=_ROLES)
    def toggle(self, role: SwarmRole) -> None:
        res = toggle_swarm(self.state, role)
        if res.changed:
            assert res.state.role == role
            assert res.state.role_epoch == self.state.role_epoch + 1
            assert res.state.state_seq == self.state.state_seq + 1
        else:
            assert res.state == self.state
        self.state = res.state

    @rule()
    def compact(self) -> None:
        self.compaction_gen += 1

    @precondition(lambda self: self.snapshot is None)
    @rule(turn_kind=_TURN_KINDS)
    def start_turn(self, turn_kind: SwarmTurnKind) -> None:
        prev = self.state
        nxt, snap = begin_turn(prev, turn_kind=turn_kind, compaction_gen=self.compaction_gen)
        if prev.role == "swarm":
            assert snap.is_swarm
            assert snap.brief_injected == (prev.brief_gen != self.compaction_gen)
            assert nxt.brief_gen == self.compaction_gen
        else:
            assert not snap.is_swarm
            assert not snap.brief_injected
            assert nxt == prev
        self.state = nxt
        self.snapshot = snap

    @precondition(lambda self: self.snapshot is not None)
    @rule(tool_name=_TOOL_NAMES)
    def check_tool_gate(self, tool_name: str) -> None:
        assert self.snapshot is not None
        decision = decide_tool_call(self.snapshot, tool_name)
        if not self.snapshot.is_swarm or tool_name in SWARM_COORDINATOR_TOOLS:
            assert decision.allowed is True
            assert decision.reason is None
        else:
            assert decision.allowed is False
            assert decision.reason is not None and tool_name in decision.reason

    @precondition(lambda self: self.snapshot is not None)
    @rule(user_visible_sent=st.booleans(), interrupted_or_failed=st.booleans())
    def finish_turn(self, user_visible_sent: bool, interrupted_or_failed: bool) -> None:
        assert self.snapshot is not None
        snap = self.snapshot
        live_before = self.state
        nxt, outcome = complete_turn(
            live_before,
            snap,
            user_visible_sent=user_visible_sent,
            interrupted_or_failed=interrupted_or_failed,
        )
        still_swarm = (
            snap.is_swarm
            and live_before.role == "swarm"
            and live_before.role_epoch == snap.role_epoch
        )
        # Bounded 1-shot silence recovery: nudge turns, worker wakes, interrupts, and demoted turns
        # NEVER schedule another nudge.
        if snap.turn_kind != "user" or user_visible_sent or interrupted_or_failed or not still_swarm:
            assert outcome.schedule_nudge is False
        else:
            assert outcome.schedule_nudge is True
        if snap.turn_kind == "worker_wake":
            assert outcome.marked_unanswered is False
            assert outcome.quiet == (still_swarm and not interrupted_or_failed and not user_visible_sent)
        self.state = nxt
        self.snapshot = None

    @invariant()
    def monotonic_and_valid_roundtrip(self) -> None:
        assert self.state.role_epoch >= self.prev_epoch
        assert self.state.state_seq >= self.prev_seq
        self.prev_epoch = self.state.role_epoch
        self.prev_seq = self.state.state_seq
        if self.state.role == "standard":
            assert self.state.nudge_pending is False
            assert self.state.unanswered is False
        assert SwarmState.from_stored(self.state.to_stored()) == self.state


TestSwarmStateMachine = SwarmStateMachine.TestCase
TestSwarmStateMachine.settings = settings(max_examples=80, stateful_step_count=25, deadline=None)


@settings(max_examples=150, deadline=None)
@given(
    raw=st.one_of(
        st.none(),
        st.integers(),
        st.text(),
        st.dictionaries(
            st.sampled_from(["role", "role_epoch", "state_seq", "brief_gen", "nudge_pending", "unanswered", "extra"]),
            st.one_of(st.none(), st.booleans(), st.integers(-10, 50), st.text(max_size=12)),
            max_size=7,
        ),
    )
)
def test_from_stored_total_and_idempotent(raw) -> None:
    parsed = SwarmState.from_stored(raw)
    assert parsed.role in ("standard", "swarm")
    assert parsed.role_epoch >= 0
    assert parsed.state_seq >= 0
    if parsed.role == "standard":
        assert parsed.nudge_pending is False and parsed.unanswered is False
    assert SwarmState.from_stored(parsed.to_stored()) == parsed


@settings(max_examples=150, deadline=None)
@given(
    e1=st.integers(0, 10),
    s1=st.integers(0, 20),
    e2=st.integers(0, 10),
    s2=st.integers(0, 20),
)
def test_reconcile_snapshot_monotonic_and_idempotent(e1: int, s1: int, e2: int, s2: int) -> None:
    a = SwarmState(role="swarm", role_epoch=e1, state_seq=s1)
    b = SwarmState(role="standard", role_epoch=e2, state_seq=s2)
    chosen = reconcile_snapshot(a, b)
    assert (chosen.role_epoch, chosen.state_seq) == max((e1, s1), (e2, s2))
    assert reconcile_snapshot(chosen, chosen) == chosen


@settings(max_examples=100, deadline=None)
@given(
    enabled=st.one_of(st.none(), st.lists(st.sampled_from(["terminal", "file", "delegation", "all", "hermes-cli"]), max_size=4)),
    disabled=st.one_of(st.none(), st.lists(st.sampled_from(["terminal", "file", "delegation"]), max_size=3)),
)
def test_delegation_toolset_policy_never_allows_explicitly_disabled(enabled, disabled) -> None:
    allowed = _delegation_allowed_by_toolsets(enabled, disabled)
    if disabled and "delegation" in disabled:
        assert allowed is False
    elif enabled is not None:
        assert allowed == any(t in enabled for t in ("delegation", "all", "hermes-cli"))
    else:
        assert allowed is True


def test_real_sqlite_persistence_and_registration_contracts(tmp_path) -> None:
    """Real SQLite Persistence round-trip (no mocks) + compression/worker key registration."""
    assert "swarm_mode" in _CONVERSATION_MODEL_CONFIG_KEYS
    assert "swarm_mode" in SIDECAR_KEYS

    with open_persistence(profile_scope(home=tmp_path), eager=True) as store:
        # Missing / draft session row must refuse cleanly instead of reporting false success.
        assert "Could not save" in handle_swarm_command(store, "missing_draft_session", "on", persistence=store)

        sid = "sess_swarm_real_sqlite"
        seed_session(store, sid, "cli")
        assert load_state(store, sid, persistence=store).role == "standard"

        assert "enabled" in handle_swarm_command(store, sid, "on", persistence=store)
        assert load_state(store, sid, persistence=store).role == "swarm"
        assert "ON" in handle_swarm_command(store, sid, "status", persistence=store)

        res, saved = toggle_session(store, sid, False, persistence=store)
        assert res.changed and saved is True
        assert load_state(store, sid, persistence=store).role == "standard"
        assert "OFF" in handle_swarm_command(store, sid, "status", persistence=store)
