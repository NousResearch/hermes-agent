"""A delegated child or cache-parity fork is the same owner from construction onwards (OwnerStable).

A plugin context engine reads ``host.owner()`` in ``bind_host``, in ``on_session_start`` and after the first turn.
The builder binds the child's identity (depth, role, write origin, ...) while ``AIAgent`` is constructed, so the
owner read at bind is the owner every later read sees. These run the real builders against the fake provider.
"""

import os
import weakref
from pathlib import Path
from unittest.mock import patch

from agent.child_identity import ChildIdentity
from agent.context_engine import ContextEngine, ContextOwner, EngineHost, OwnerRole, TurnSnapshot
from tests.e2e.core.history._helpers import NO_BACKGROUND_REVIEW, OFFLINE_CONFIG
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, write_hermes_home

_PROBE_CONFIG = OFFLINE_CONFIG + NO_BACKGROUND_REVIEW + "context:\n  engine: owner-probe\n"


class _OwnerProbe(ContextEngine):
    """Records ``host.owner()`` at each point an engine may first ask who it serves."""

    def __init__(self) -> None:
        self.host: EngineHost | None = None
        self.reads: dict[str, ContextOwner] = {}

    @property
    def name(self) -> str:
        return "owner-probe"

    def update_from_response(self, usage: dict[str, object]) -> None:
        pass

    def should_compress(self, prompt_tokens: int | None = None) -> bool:
        return False

    def compress(self, messages: list[dict[str, object]], current_tokens: int | None = None,
                 focus_topic: str | None = None, force: bool = False, memory_context: str = "") -> list[dict[str, object]]:
        return messages

    def bind_host(self, host: EngineHost) -> None:
        self.host = host
        self.reads["bind"] = host.owner()

    def on_session_start(self, session_id: str, **kwargs: object) -> None:
        if self.host is not None:
            self.reads.setdefault("session_start", self.host.owner())

    def on_turn_snapshot(self, turn: TurnSnapshot) -> None:
        if self.host is not None:
            self.reads.setdefault("turn", self.host.owner())


def _probe_engines():
    engines: list[_OwnerProbe] = []

    def load(name: str) -> _OwnerProbe | None:
        if name != "owner-probe":
            return None
        engines.append(_OwnerProbe())
        return engines[-1]

    return engines, patch("plugins.context_engine.load_context_engine", side_effect=load)


def _parent(srv: FakeLLMServer, db=None):
    from run_agent import AIAgent

    return AIAgent(provider="custom", base_url=srv.base_url, api_key="sk-fake-e2e", model="fake-model",
                   session_db=db, persistence=db, session_id="parent", quiet_mode=True, platform="cli")


def _engine_of(agent, engines: list[_OwnerProbe]) -> _OwnerProbe:
    engine = agent.context_compressor
    assert isinstance(engine, _OwnerProbe) and engine in engines
    return engine


def test_spawned_child_owner_at_bind_is_its_owner_during_the_turn() -> None:
    from agent.subagents import spawn
    from persistence_assembly import open_persistence, profile_scope

    home = Path(os.environ["HERMES_HOME"])
    engines, load_patch = _probe_engines()
    children: list = []
    real_build = spawn._build_child_agent

    def keep_child(*args, **kwargs):
        children.append(real_build(*args, **kwargs))
        return children[-1]

    with FakeLLMServer([]) as srv, load_patch:
        write_hermes_home(home, srv.base_url, extra_config=_PROBE_CONFIG)
        srv.push(Text("done"))
        db = open_persistence(profile_scope(home=home))
        parent = _parent(srv, db)
        parent._ensure_db_session()
        with patch.object(spawn, "_build_child_agent", keep_child):
            spawn.delegate_task(goal="read the board", parent_agent=parent)
        parent.close()

    (child,) = children
    reads = _engine_of(child, engines).reads
    expected = ContextOwner(child.session_id, "parent", OwnerRole.SUBAGENT, 1)
    assert reads == {"bind": expected, "session_start": expected, "turn": expected}
    assert child._delegate_role == "leaf" and child._subagent_id.startswith("sa-0-")
    assert getattr(child, "_parent_subagent_id", None) is None  # a top-level parent is no subagent
    assert child._delegate_parent_ref() is parent and child._inherited_sender_id == ""
    assert child._session_init_model_config["_delegate_from"] == "parent"


def test_cache_parity_fork_owner_at_bind_is_its_owner_during_the_turn() -> None:
    from agent.background_review import build_cache_parity_fork, release_cache_parity_fork

    home = Path(os.environ["HERMES_HOME"])
    engines, load_patch = _probe_engines()
    with FakeLLMServer([]) as srv, load_patch:
        write_hermes_home(home, srv.base_url, extra_config=_PROBE_CONFIG)
        parent = _parent(srv)
        fork, _rt, routed = build_cache_parity_fork(parent, {}, max_iterations=1)
        assert routed is False
        srv.push(Text("reviewed"))
        try:
            fork.run_conversation(user_message="review this")
        finally:
            release_cache_parity_fork(parent, fork, task="background_review")
            parent.close()

    reads = _engine_of(fork, engines).reads
    assert set(reads) == {"bind", "session_start", "turn"}
    # The fork adopts its parent's session id after the build (prefix parity); who it is never changes.
    assert {(o.parent_session_id, o.role, o.delegate_depth) for o in reads.values()} == {
        ("parent", OwnerRole.BACKGROUND_REVIEW, 0)}
    assert (fork._memory_write_origin, fork._memory_write_context, fork._turn_origin) == ("background_review",) * 3


def test_identity_is_bound_by_construction_before_the_context_engine() -> None:
    """The spec is one constructor argument: every field lands on the agent before ``bind_host`` reads it."""
    from run_agent import AIAgent

    home = Path(os.environ["HERMES_HOME"])
    engines, load_patch = _probe_engines()

    class _Parent:
        pass

    owner = _Parent()

    identity = ChildIdentity(
        depth=2, role="orchestrator", subagent_id="sa-1-abc", parent_subagent_id="sa-0-def",
        conversation_id="conv-root", sender_id="ou_alice", cache_scope="gwk_scope", cache_fork_tag="review",
        write_origin="side_question", write_context="side_question", turn_origin="side_question",
        parent_ref=weakref.ref(owner), parent_epoch=7, delegated_from="parent",
    )
    with FakeLLMServer([]) as srv, load_patch:
        write_hermes_home(home, srv.base_url, extra_config=_PROBE_CONFIG)
        agent = AIAgent(provider="custom", base_url=srv.base_url, api_key="sk-fake-e2e", model="fake-model",
                        quiet_mode=True, platform="cli", parent_session_id="parent", child_identity=identity)
        try:
            assert _engine_of(agent, engines).reads["bind"] == ContextOwner(
                agent.session_id, "parent", OwnerRole.SUBAGENT, 2)
            assert (agent._delegate_depth, agent._delegate_role, agent._subagent_id, agent._parent_subagent_id) == (
                2, "orchestrator", "sa-1-abc", "sa-0-def")
            assert (agent._inherited_conversation_id, agent._inherited_sender_id, agent._inherited_cache_scope,
                    agent._prompt_cache_fork_tag) == ("conv-root", "ou_alice", "gwk_scope", "review")
            assert (agent._memory_write_origin, agent._memory_write_context, agent._turn_origin) == (
                "side_question",) * 3
            assert agent._delegate_parent_ref() is owner and agent._delegate_parent_epoch == 7
            assert agent._session_init_model_config["_delegate_from"] == "parent"
            assert agent._session_init_model_config["_subagent_id"] == "sa-1-abc"
        finally:
            agent.close()
        # No spec: a top-level agent keeps its defaults.
        plain = AIAgent(provider="custom", base_url=srv.base_url, api_key="sk-fake-e2e", model="fake-model",
                        quiet_mode=True, platform="cli")
        try:
            assert (plain._delegate_depth, plain._memory_write_origin, plain._inherited_sender_id) == (
                0, "assistant_tool", None)
            assert "_delegate_from" not in plain._session_init_model_config
        finally:
            plain.close()
