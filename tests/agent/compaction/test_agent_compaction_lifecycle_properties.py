"""Zero-mock properties for the agent-level compaction lifecycle: ``AIAgent._compress_context`` end to end.

Every example builds a real ``AIAgent`` routed to a loopback ``FakeLLMServer`` and, when the example asks for
one, a private real SQLite store opened with ``open_persistence`` inside its own ``TemporaryDirectory``. The
lifecycle under test is the production one: lease acquisition on the real store's compression lock, the
pre-compress memory handoff through a real ``MemoryManager``, the engine call, the in-place commit, and the
post-commit boundary notifications (context engine ``on_session_start``, ``session:compress`` event).

Stand-ins, each at a plugin boundary rather than inside the decision under test:

* ``RecordingEngine`` is a real ``ContextEngine`` subclass (the plugin-engine interface every bound engine
  implements). Its ``compress`` returns a generated outcome (shrink / unchanged / raise) and its
  ``on_session_start`` records the call together with the rows the store holds at that moment.
* ``RecordingProvider`` is a real ``MemoryProvider`` subclass registered on a real ``MemoryManager``; its
  ``on_pre_compress`` returns generated provider text (secrets, padding, sentinels) and records what it saw.
* A competing compression holder is a second claim on the real store's lock table, not a patched lookup.

Properties:

1. A committed compaction notifies the engine exactly once, after the rows are durable, names the same session
   as old and new, and emits one ``session:compress`` event; an unchanged result, an engine failure, or a
   missing store notifies nothing; a raising hook never changes what the compaction returns.
2. Provider pre-compress context reaches the engine strictly redacted and bounded (head and tail kept, elision
   marked) together with the caller's options; a legacy engine only gets the arguments it declares; an engine
   ``TypeError`` propagates after exactly one call.
3. The lock-skip signal tracks only the current call: across any sequence of contended and free calls it is set
   exactly on the contended ones, and a contended call leaves the transcript and the engine untouched.

The strict-redaction arm runs inside a real routed profile whose ``.env`` opts out of ordinary redaction
(``HERMES_REDACT_SECRETS=false``, bound with ``bind_profile_scope``), so the egress boundary must stay strict on
its own. Under the repo's derandomized profile every reachable cell (engine outcome x store x hook failure,
secret shape x bound x redaction policy) is a pinned ``parametrize`` case; Hypothesis varies the transcript,
token estimate, caller options and extra secret mix inside each cell.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from hypothesis import Phase, given, settings
from hypothesis import strategies as st

from agent.compaction.stubs import _COMPRESSION_MARKER_RE
from agent.context_engine import ContextEngine
from agent.memory_manager import MemoryManager
from agent.memory_provider import MemoryProvider
from hermes_logging import release_profile_log_handlers
from persistence_assembly import open_persistence, profile_scope
from tests.fakes.fake_llm_provider import FakeLLMServer, write_hermes_home
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_session

Row = dict[str, Any]

_SID = "lifecycle-session"
_MEMORY_CONTEXT_MAX_CHARS = 6_000  # the documented egress bound for provider context
# Each example builds a real agent and store, so a shrink pass would replay hundreds of them past the per-file
# timeout; a failure reports the first falsifying example unshrunk instead.
_PHASES = (Phase.explicit, Phase.reuse, Phase.generate)
_EXAMPLES = settings(max_examples=8, deadline=None, phases=_PHASES)


# -- loopback provider, shared by the module ----------------------------------------------------------------


@pytest.fixture(scope="module")
def llm() -> Iterator[FakeLLMServer]:
    with FakeLLMServer() as srv:
        yield srv


@pytest.fixture(autouse=True)
def _route_home_to_loopback(llm: FakeLLMServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The isolated ``HERMES_HOME`` config routes the main model (and auto auxiliary) to the loopback."""
    write_hermes_home(Path(os.environ["HERMES_HOME"]), llm.base_url)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))


# -- plugin-boundary implementations ---------------------------------------------------------------------------


@dataclass
class RecordingEngine(ContextEngine):
    """A real ``ContextEngine``: ``compress`` plays the generated ``outcome``; boundary calls are recorded."""

    outcome: str = "shrink"
    hook_raises: bool = False
    store: Any = None
    starts: list[tuple[tuple, dict, list[Row] | None]] = field(default_factory=list)
    compress_kwargs: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.compression_count = 0

    @property
    def name(self) -> str:
        return "recording-engine"

    def update_from_response(self, usage: dict[str, Any]) -> None:
        return None

    def should_compress(self, prompt_tokens: int | None = None) -> bool:
        return False

    def compress(self, messages, current_tokens=None, focus_topic=None, force=False, memory_context=""):
        self.compress_kwargs.append({
            "current_tokens": current_tokens, "focus_topic": focus_topic, "force": force,
            "memory_context": memory_context,
        })
        if self.outcome == "raise":
            raise RuntimeError("engine failed before commit")
        if self.outcome == "type_error":
            raise TypeError("engine implementation bug")
        if self.outcome == "unchanged":
            return messages
        self.compression_count += 1
        return [{"role": "user", "content": "[CONTEXT COMPACTION] condensed earlier turns"}, dict(messages[-1])]

    def on_session_start(self, session_id: str, **kwargs: Any) -> None:
        durable = None if self.store is None else _active_rows(self.store)
        self.starts.append(((session_id,), dict(kwargs), durable))
        if self.hook_raises and kwargs.get("boundary_reason") == "compression":
            raise RuntimeError("plugin hook exploded")


class LegacyEngine(RecordingEngine):
    """A pre-``memory_context`` engine: ``compress`` declares only ``current_tokens`` (the oldest ABC shape)."""

    def compress(self, messages, current_tokens=None):  # ty: ignore[invalid-method-override]
        self.compress_kwargs.append({"current_tokens": current_tokens})
        self.compression_count += 1
        return [dict(messages[0]), dict(messages[-1])]


class RecordingProvider(MemoryProvider):
    """A real external ``MemoryProvider`` whose pre-compress insight is the generated ``text``."""

    def __init__(self, text: str) -> None:
        super().__init__()
        self.text = text
        self.seen: list[list[Row]] = []

    @property
    def name(self) -> str:
        return "recording-memory"

    def is_available(self) -> bool:
        return True

    def initialize(self, session_id: str, **kwargs: Any) -> None:
        return None

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        return []

    def on_pre_compress(self, messages: list[Row]) -> str:
        self.seen.append([dict(m) for m in messages])
        return self.text


# -- harness ---------------------------------------------------------------------------------------------------


def _active_rows(store: Any) -> list[Row]:
    return [{"role": m["role"], "content": m.get("content")} for m in conversation(store, _SID)]


@contextmanager
def _agent(llm: FakeLLMServer, *, with_store: bool, event_log: list | None = None) -> Iterator[tuple[Any, Any]]:
    """A real ``AIAgent`` on the loopback; with a private real store (seeded session) when ``with_store``."""
    from run_agent import AIAgent

    with tempfile.TemporaryDirectory(prefix="lifecycle-store-") as tmp:
        store = open_persistence(profile_scope(home=Path(tmp))) if with_store else None
        try:
            if store is not None:
                seed_session(store, _SID, "cli")
            agent = AIAgent(
                base_url=llm.base_url, api_key="sk-fake-e2e", provider="custom", model="fake-model",
                quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"],
                session_id=_SID, persistence=store,
                event_callback=(lambda kind, ctx: event_log.append((kind, ctx))) if event_log is not None else None,
            )
            yield agent, store
        finally:
            if store is not None:
                store.close()


_WORD = st.text(alphabet="abcdefghijklmnopqrstuvwxyz ", min_size=40, max_size=400)


@st.composite
def transcripts(draw: st.DrawFn, min_pairs: int = 2, max_pairs: int = 6) -> list[Row]:
    """Completed user/assistant exchanges: the newest row is the delivered reply an engine must keep."""
    pairs = draw(st.lists(st.tuples(_WORD, _WORD), min_size=min_pairs, max_size=max_pairs))
    rows: list[Row] = []
    for i, (ask, answer) in enumerate(pairs):
        rows += [{"role": "user", "content": f"ask {i}: {ask}."}, {"role": "assistant", "content": f"answer {i}: {answer}."}]
    return rows


# -- 1. boundary notification ---------------------------------------------------------------------------------


def _compression_starts(engine: RecordingEngine) -> list[tuple[tuple, dict, list[Row] | None]]:
    return [s for s in engine.starts if s[1].get("boundary_reason") == "compression"]


def _compress_events(events: list[tuple[str, dict]]) -> list[dict]:
    return [ctx for kind, ctx in events if kind == "session:compress"]


# Every reachable (engine outcome, store, hook failure) cell is pinned, so the derandomized profile cannot
# skip one; Hypothesis varies the transcript and the token estimate inside each cell.
_BOUNDARY_CELLS = [
    pytest.param("shrink", True, False, id="committed"),
    pytest.param("shrink", True, True, id="committed-hook-raises"),
    pytest.param("shrink", False, False, id="no-store"),
    pytest.param("unchanged", True, False, id="no-progress"),
    pytest.param("raise", True, False, id="engine-raises"),
]


@pytest.mark.parametrize(("outcome", "with_store", "hook_raises"), _BOUNDARY_CELLS)
@settings(max_examples=5, deadline=None, phases=_PHASES)
@given(messages=transcripts(), approx_tokens=st.integers(min_value=100, max_value=200_000))
def test_a_committed_compaction_notifies_the_engine_once_after_the_rows_are_durable(
    llm, outcome, with_store, hook_raises, messages, approx_tokens,
):
    events: list[tuple[str, dict]] = []
    with _agent(llm, with_store=with_store, event_log=events) as (agent, store):
        engine = RecordingEngine(outcome=outcome, hook_raises=hook_raises, store=store)
        agent.context_compressor = engine
        if outcome == "raise":
            with pytest.raises(RuntimeError, match="engine failed before commit"):
                agent._compress_context(messages, "sys", approx_tokens=approx_tokens)
            assert (_compression_starts(engine), _compress_events(events)) == ([], [])
            return

        compressed, _prompt = agent._compress_context(messages, "sys", approx_tokens=approx_tokens)

        assert agent.session_id == _SID  # in place: the id never rotates
        assert len(engine.compress_kwargs) == 1
        if outcome == "unchanged":
            assert compressed is messages
            assert (_compression_starts(engine), _compress_events(events)) == ([], [])
            return

        assert [m["content"] for m in compressed] == [
            "[CONTEXT COMPACTION] condensed earlier turns", messages[-1]["content"],
        ]
        starts = _compression_starts(engine)
        if store is None:  # nothing committed, nothing announced
            assert starts == []
            return
        assert agent._last_compaction_in_place is True
        [(args, kwargs, durable)] = starts
        assert args == (_SID,) and kwargs["old_session_id"] == _SID
        # The hook saw the committed transcript already durable on the same session id.
        assert durable == [{"role": m["role"], "content": m["content"]} for m in compressed]
        assert _active_rows(store) == durable
        [ctx] = _compress_events(events)
        assert (ctx["session_id"], ctx["old_session_id"], ctx["in_place"]) == (_SID, "", True)
        assert ctx["compression_count"] == engine.compression_count == 1


# -- 2. pre-compress memory handoff ----------------------------------------------------------------------------

# (raw provider line, secret that must not reach the engine, redacted form that must)
_SECRET_SHAPES = [
    ("api key: {s}", "sk-" + "a" * 30, None),
    ("callback: https://example.test/cb?access_token={s}&state=ok", "opaqueQuerySecret", "access_token=***"),
    ("endpoint: https://user:{s}@example.test/private", "opaqueUserinfoValue", "https://***:***@example.test/private"),
    ("fragment: https://x.test/#access_token={s}&view=public", "FRAGSECRETVALUE", "#access_token=***&view=public"),
    ("relative: /resume?token={s}&view=public", "RELSECRETVALUE", "/resume?token=***&view=public"),
    ("encoded: https://x.test/cb?client%5Fsecret={s}&view=public", "ENCSECRETVALUE", "client%5Fsecret=***&view=public"),
    ("hyphen-client: /resume?client-secret={s}&view=public", "HYPHENCLIENTSECRET", "client-secret=***&view=public"),
    ("hyphen-access: /resume?Access-Token={s}&view=public", "HYPHENACCESSSECRET", "Access-Token=***&view=public"),
    ("hyphen-api: /resume?api-key={s}&view=public", "HYPHENAPISECRET", "api-key=***&view=public"),
    ("encoded-hyphen: /resume?client%2Dsecret={s}&view=public", "ENCODEDHYPHENSECRET", "client%2Dsecret=***&view=public"),
    ("network: //user:{s}@x.test/path", "NETSECRETVALUE", "//***:***@x.test/path"),
]


@contextmanager
def _redaction_policy(opted_out: bool, llm: FakeLLMServer, tmp: Path) -> Iterator[None]:
    """The real profile opt-out: a routed profile whose ``.env`` sets ``HERMES_REDACT_SECRETS=false``."""
    if not opted_out:
        yield
        return
    from agent.redact import redact_sensitive_text
    from agent.runtime_scope import bind_profile_scope

    home = write_hermes_home(tmp / "opted-out-profile", llm.base_url)
    with (home / ".env").open("a", encoding="utf-8") as env:
        env.write("HERMES_REDACT_SECRETS=false\n")
    try:
        with bind_profile_scope(home):
            probe = "api key: sk-" + "q" * 30
            assert redact_sensitive_text(probe) == probe, "precondition: ordinary redaction is off in this profile"
            yield
    finally:
        # Log lines are written on another thread, which would still write here while the directory is removed.
        release_profile_log_handlers(home)


@st.composite
def provider_texts(draw: st.DrawFn, pinned: tuple[str, str, str | None], padding: int) -> tuple[str, list]:
    extra = draw(st.lists(st.sampled_from(_SECRET_SHAPES), max_size=3, unique=True))
    shapes = [pinned, *(s for s in extra if s != pinned)]
    order = draw(st.permutations(shapes))
    body = "\n".join(template.format(s=secret) for template, secret, _ in order)
    return f"HEAD-SENTINEL\n{body}\n" + ("x" * padding) + "\nTAIL-SENTINEL", [(sec, red) for _, sec, red in order]


@pytest.mark.parametrize("pinned", _SECRET_SHAPES, ids=[t.split(":")[0] for t, _, _ in _SECRET_SHAPES])
@pytest.mark.parametrize("padding", [0, 8_000], ids=["fits", "over-bound"])
@pytest.mark.parametrize("opted_out", [False, True], ids=["redaction-on", "redaction-opted-out"])
@settings(max_examples=2, deadline=None, phases=_PHASES)
@given(
    data=st.data(),
    messages=transcripts(max_pairs=4),
    focus_topic=st.one_of(st.none(), st.sampled_from(["checkpoint continuity", "auth migration"])),
    force=st.booleans(),
    approx_tokens=st.integers(min_value=1_000, max_value=200_000),
)
def test_provider_context_reaches_the_engine_redacted_bounded_and_with_the_callers_options(
    llm, pinned, padding, opted_out, data, messages, focus_topic, force, approx_tokens,
):
    text, secrets = data.draw(provider_texts(pinned, padding))
    with tempfile.TemporaryDirectory(prefix="lifecycle-profile-") as tmp, _redaction_policy(opted_out, llm, Path(tmp)):
        with _agent(llm, with_store=False) as (agent, _store):
            provider = RecordingProvider(text)
            manager = MemoryManager()
            manager.add_provider(provider)
            manager.initialize_all(session_id=_SID)
            agent._memory_manager = manager
            engine = RecordingEngine()
            agent.context_compressor = engine

            compressed, _ = agent._compress_context(
                messages, "sys", approx_tokens=approx_tokens, focus_topic=focus_topic, force=force,
            )

    assert len(compressed) == 2
    # The provider saw the transcript it was asked to checkpoint (plain user/assistant rows pass through).
    assert [[(m["role"], m["content"]) for m in seen] for seen in provider.seen] == [
        [(m["role"], m["content"]) for m in messages],
    ]
    [call] = engine.compress_kwargs
    assert (call["current_tokens"], call["focus_topic"], call["force"]) == (approx_tokens, focus_topic, force)
    context = call["memory_context"]
    assert len(context) <= _MEMORY_CONTEXT_MAX_CHARS
    assert context.startswith("HEAD-SENTINEL")
    for secret, redacted in secrets:
        assert secret not in context, secret
        if redacted is not None and padding == 0:
            assert redacted in context, redacted
    if padding:
        assert context.endswith("TAIL-SENTINEL")
        assert _COMPRESSION_MARKER_RE.search(context)
        assert "x" * (padding - 100) not in context  # the middle was elided, not the ends


@_EXAMPLES
@given(messages=transcripts(), approx_tokens=st.integers(min_value=1_000, max_value=200_000))
def test_a_legacy_engine_gets_only_the_arguments_it_declares(llm, messages, approx_tokens):
    with _agent(llm, with_store=False) as (agent, _store):
        manager = MemoryManager()
        manager.add_provider(RecordingProvider("Checkpoint id: unsupported-by-legacy"))
        manager.initialize_all(session_id=_SID)
        agent._memory_manager = manager
        engine = LegacyEngine()
        agent.context_compressor = engine

        compressed, _ = agent._compress_context(
            messages, "sys", approx_tokens=approx_tokens, focus_topic="unsupported focus", force=True,
        )

    assert [m["content"] for m in compressed] == [messages[0]["content"], messages[-1]["content"]]
    assert engine.compress_kwargs == [{"current_tokens": approx_tokens}]


@_EXAMPLES
@given(messages=transcripts(), checkpoint=st.sampled_from(["Checkpoint id: ctx-typeerror", "ctx-42"]))
def test_an_engine_type_error_propagates_after_exactly_one_call(llm, messages, checkpoint):
    with _agent(llm, with_store=False) as (agent, _store):
        manager = MemoryManager()
        manager.add_provider(RecordingProvider(checkpoint))
        manager.initialize_all(session_id=_SID)
        agent._memory_manager = manager
        engine = RecordingEngine(outcome="type_error")
        agent.context_compressor = engine

        with pytest.raises(TypeError, match="engine implementation bug"):
            agent._compress_context(messages, "sys", approx_tokens=100_000)

    assert [c["memory_context"] for c in engine.compress_kwargs] == [checkpoint]


# -- 3. lock-skip signal ---------------------------------------------------------------------------------------


@_EXAMPLES
@given(messages=transcripts(), contended=st.lists(st.booleans(), min_size=2, max_size=5))
def test_the_lock_skip_signal_tracks_only_the_current_call(llm, messages, contended):
    rival = "pid=rival:compressing-elsewhere"
    with _agent(llm, with_store=True) as (agent, store):
        engine = RecordingEngine(store=store)
        agent.context_compressor = engine
        lock = store.coordination
        current = list(messages)
        for i, held in enumerate(contended):
            if held:
                assert lock.try_acquire_compression_lock(session_id=_SID, holder=rival, ttl_seconds=300.0)
            calls_before = len(engine.compress_kwargs)
            out, _ = agent._compress_context(current, "sys", approx_tokens=50_000, force=True)
            if held:
                assert agent._compression_skipped_due_to_lock, i
                assert out is current and len(engine.compress_kwargs) == calls_before, i
                lock.release_compression_lock(session_id=_SID, holder=rival)
            else:
                assert agent._compression_skipped_due_to_lock is None, i
                assert len(engine.compress_kwargs) == calls_before + 1, i
                current = out + [
                    {"role": "assistant", "content": f"reply {i} " + "y" * 200},
                    {"role": "user", "content": f"ask {i} " + "z" * 200},
                ]
