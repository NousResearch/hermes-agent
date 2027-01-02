"""Zero-mock properties for canonical ``session.mutate(compress)`` on messaging and LOCAL sessions.

Every example runs in a fresh profile home (its own ``config.yaml``, ``models_dev_cache.json`` and
plugins) with a real ``GatewayRunner``, ``SessionAuthority`` (``initialize_session_authority``),
``AuthorityConnection`` viewers/owners and the profile's SQLite store. The summarizer is the real
auxiliary client talking to a loopback ``FakeLLMServer``; failures are real provider faults (an
empty or unparseable summary reply, an unknown or keyless provider in ``config.yaml``).

Properties:

* the shared ``/compress`` parser: the structured client payload and the raw focus-string payload
  give the authority the same request; ``--aggressive`` is refused on both sides;
* messaging ``/compress`` (attached chat, its compression segment, a detached conversation): one
  real summary, an in-place commit, ``revision + 1``, a ``session.updated`` event equal to the
  receipt; an exact retry replays the receipt without summarizing, a reused id with another payload
  is ``admission_conflict``, a stale revision ``revision_conflict``;
* ``_persist_manual_compression`` adopts a published rotation child exactly when the route still names
  the parent, or the source is detached (owner hint, never the chat's newer route); else ``False``;
* refusals write nothing: a running turn, a settling turn, a queued/started ledger admission
  (``session_busy``), a turn lost across a restart (``unknown_execution``), a route released or
  repointed to a foreign conversation (``stale_generation``), ``--aggressive``; ``--preview`` and a short
  chat are read-only reports;
* every provider failure is ``compression_failed`` with no revision bump and the transcript intact;
  the ``str`` wrapper ``_run_manual_compression`` still answers the outcome text;
* LOCAL ``/compress``: a preview or a no-op writes no receipt, revision or event and never reaches the
  summarizer; a cold no-op prices the stored prompt and tools pin; the resident agent's memory provider
  insight reaches the summarizer; a prompt submitted while the summary runs is admitted at once but
  claimed only after the commit; a cold compress keeps a replayed summary's ``data_use`` on the wire.

Stand-ins (state seeds, no method replaced):

* ``FakeLLMServer``: the loopback model provider (network boundary).
* ``$HERMES_HOME/plugins``: a memory provider (records ``on_pre_compress``) and a model-provider
  profile shadowing ``custom`` whose ``build_extra_body`` writes the request's ``data_use`` into the
  body, so the routing requirement is observable on the wire (the only bundled profile that encodes
  it needs a Portal login).
* ``live.settling[...]`` is seeded with a marker: the mount's in-memory settling set has no public
  writer outside a running turn's settle.
"""
from __future__ import annotations

import asyncio
import contextlib
import gc
import itertools
import json
import os
import sqlite3
import tempfile
import threading
from pathlib import Path

import pytest
from hypothesis import HealthCheck, Phase, example, given, settings
from hypothesis import strategies as st

from hermes_cli.gateway_client import GatewayClientError
from hermes_cli.gateway_mutations import slash_mutation
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from persistence_assembly import close_stores_under
from tests.fakes.fake_llm_provider import FakeLLMServer, Raw, Text
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.waiting import async_wait_until

_SEQ = itertools.count()
_SLOW = settings(deadline=None, phases=[Phase.explicit, Phase.reuse, Phase.generate],
                 suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow])
_SUMMARY = "SUMMARY_RETAINED_FACTS"

_MEMORY = '''
import json, os
from agent.memory_provider import MemoryProvider

class ProbeMemory(MemoryProvider):
    name = "probemem"
    def is_available(self):
        return True
    def initialize(self, *a, **kw):
        pass
    def get_tool_schemas(self):
        return []
    def on_pre_compress(self, messages, **kw):
        home = os.environ["HERMES_HOME"]
        with open(os.path.join(home, "pre_compress.jsonl"), "a") as log:
            log.write(json.dumps([m.get("content") for m in messages]) + "\\n")
        with open(os.path.join(home, "insight.txt")) as insight:
            return insight.read()

def register(ctx):
    ctx.register_memory_provider(ProbeMemory())
'''

_WIRE = '''
from providers import register_provider
from providers.base import ProviderProfile


class DataUseOnTheWire(ProviderProfile):
    def build_extra_body(self, *, session_id=None, data_use=frozenset(), **context):
        return {"data_use_probe": sorted(data_use)}


register_provider(DataUseOnTheWire(name="custom", api_mode="chat_completions", env_vars=(), base_url="",
                                   auth_type="api_key"))
'''


@pytest.fixture(scope="module")
def llm():
    with FakeLLMServer() as srv:
        yield srv


@pytest.fixture(scope="module")
def homes():
    # Homes outlive their example: process-wide log handlers keep the first home's logs/ open.
    with tempfile.TemporaryDirectory(prefix="r4w2-") as root:
        yield Path(root)


@contextlib.contextmanager
def _env(**values):
    saved = {key: os.environ.get(key) for key in values}
    for key, value in values.items():
        os.environ.pop(key, None) if value is None else os.environ.__setitem__(key, value)
    try:
        yield
    finally:
        for key, old in saved.items():
            os.environ.pop(key, None) if old is None else os.environ.__setitem__(key, old)


@contextlib.contextmanager
def _profile(root: Path, llm: FakeLLMServer, *, provider="custom", memory=False, wire=False, protect=(1, 2)):
    home = Path(tempfile.mkdtemp(dir=root))
    (home / "logs").mkdir()
    model = {"provider": provider, "default": "original"} | ({"base_url": llm.base_url} if provider == "custom" else {})
    cfg = {"model": model, "agent": {"api_max_retries": 1},
           "gateway": {"multiplex_profiles": False, "managed_workers": False},
           "auxiliary": {"title_generation": {"enabled": False},
                         "compression": {"provider": "custom", "model": "summary", "base_url": llm.base_url}},
           "platform_toolsets": {"cli": [], "tui": [], "telegram": []},
           "compression": {"protect_first_n": protect[0], "protect_last_n": protect[1], "min_tail_user_messages": 1}}
    if memory:
        cfg["memory"] = {"provider": "probemem"}
        _plugin(home / "plugins" / "probemem", _MEMORY, "probemem\nkind: exclusive")
    if wire:
        _plugin(home / "plugins" / "model-providers" / "custom", _WIRE, "custom-wire\nkind: model-provider")
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
    (home / "models_dev_cache.json").write_text(json.dumps({"custom": {"id": "custom", "models": {
        name: {"id": name, "name": name, "limit": {"context": 1000000, "output": 4000}}
        for name in ("original", "summary")}}}), encoding="utf-8")
    token = set_hermes_home_override(home)
    try:
        with _env(HERMES_HOME=str(home), OPENAI_API_KEY="loopback-only", OPENROUTER_API_KEY=None):
            yield home
    finally:
        close_stores_under(home)
        reset_hermes_home_override(token)
        # Collect the example's agents/stores here: a collection that lands inside a later example stalls it.
        gc.collect()


def _plugin(directory: Path, code: str, manifest: str) -> None:
    directory.mkdir(parents=True)
    (directory / "__init__.py").write_text(code, encoding="utf-8")
    (directory / "plugin.yaml").write_text(f"name: {manifest}\n", encoding="utf-8")


class _Gateway:
    """A real runner + authority over the profile home; connections close with it."""

    async def open(self, home: Path):
        from gateway.config import GatewayConfig
        from gateway.run import GatewayRunner
        from gateway.session_authority import initialize_session_authority
        self.home, self.conns = home, []
        self.runner = GatewayRunner(GatewayConfig())
        self.authority = await initialize_session_authority(self.runner, profile_id=str(home), instance_id="owner")
        self.db = self.authority.persistence
        return self

    def connect(self, viewer=True):
        from gateway.session_controls import AuthorityConnection
        actor = ({"provider": "local", "user_id": "viewer", "profile_id": str(self.home), "instance_id": "owner",
                  "capabilities": ["session:read", "session:control"]} if viewer else {"user_id": "human"})
        conn = AuthorityConnection(self.authority, object(), actor)
        self.conns.append(conn)
        return conn

    async def close(self):
        for conn in self.conns:
            await conn.close()
        self.runner._shutdown_executor(drain_timeout=5)
        self.runner.session_store.close_all_db_handles()
        self.runner.close_all_session_db_handles()


def _turns(count: int, tag: str = "turn") -> list[dict]:
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": f"{tag} {i} " + "lorem ipsum " * 300}
            for i in range(count)]


def _compress(sid, fences, request_id, payload=None):
    return {"id": next(_SEQ), "method": "session.mutate", "params": {
        "session_id": sid, "request_id": request_id, "operation": "compress", "payload": payload or {},
        "expected_revision": fences["revision"], "expected_generation": fences["execution_generation"]}}


def _reason(reply) -> str | None:
    return (reply.get("error") or {}).get("data", {}).get("reason")


async def _chat(gw: _Gateway, turns: int, *, segment=False, detach=False):
    """A Telegram DM with *turns* long messages; optionally moved to a compression segment, or detached
    by ``/new`` with the viewer still holding the old conversation. Returns (source, route, root, resume id)."""
    from gateway.config import Platform
    from gateway.session import SessionSource
    from gateway.session_detached import detach as detach_live
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="5150", user_id="u-5150", chat_type="dm")
    root = gw.authority.register(source).session_id
    route = gw.runner.session_store._generate_session_key(source)
    seed_messages(gw.db, root, *_turns(turns))
    resume = root
    if segment:
        resume = f"{root}-seg"
        gw.db.lineage.publish_compression_child(root, CompressionChild(session_id=resume, source="telegram"),
                                                [NewMessage.from_live(m) for m in _turns(turns, "seg")],
                                                require_compression_lease=False)
        assert gw.runner.session_store.advance_compression_session(route, root, resume) is not None
        gw.db.routing.record_session_peer(resume, source="telegram", user_id=source.user_id, session_key=route,
                                          chat_id=source.chat_id, chat_type="dm", origin_json=json.dumps(source.to_dict()))
    if detach:
        detach_live(gw.authority, gw.authority.sessions[root], root)
        assert gw.runner.session_store.reset_session(route).session_id != root
        gw.db.sessions.reopen(root)
    return source, route, root, resume


def _is_summary(body) -> bool:
    return any("You are a summarization agent" in str(m.get("content")) for m in body.get("messages", ()))


def _state(db, sid):
    row = db.sessions.get(sid)
    return row.runtime_revision, row.runtime_generation, [m.content for m in db.messages.read_conversation(sid)]


# --- the shared parser ---------------------------------------------------------------------------

_word = st.sampled_from(["billing", "deploy", "steps", "keep", "context", "Auth", "tokens"])


@settings(max_examples=25, deadline=None)
@given(focus=st.lists(_word, max_size=3), boundary=st.one_of(st.none(), st.tuples(
       st.sampled_from(["here {}", "up to here {}", "--keep {}", "-k {}", "--keep={}", "here"]), st.integers(1, 9))),
       flags=st.lists(st.sampled_from(["--preview", "--dry-run", "--DRYRUN", "--aggressive"]), max_size=2),
       slots=st.lists(st.integers(0, 6), min_size=2, max_size=2))
@example(focus=[], boundary=None, flags=["--preview"], slots=[0, 0])
@example(focus=["billing"], boundary=None, flags=["--dry-run"], slots=[1, 1])
@example(focus=[], boundary=("here {}", 3), flags=[], slots=[0, 0])
@example(focus=["keep", "context"], boundary=None, flags=[], slots=[0, 0])
@example(focus=[], boundary=None, flags=["--aggressive"], slots=[0, 0])
def test_slash_compress_payload_round_trips_to_the_authoritys_request(focus, boundary, flags, slots):
    """A raw ``/compress`` argument (flags anywhere) and the structured payload the client sends parse to
    the same request on the authority as the raw string sent as ``{'focus': raw}`` (Ink/Desktop)."""
    from gateway.session_mutation_compress import compress_request
    from persistence.core.errors import AuthorityRefusal
    words = boundary[0].format(boundary[1]).split() if boundary else list(focus)
    for slot, flag in zip(slots, flags):
        words.insert(min(slot, len(words)), flag)
    raw = " ".join(words)
    preview = any(f.lower() in ("--preview", "--dry-run", "--dryrun") for f in flags)
    if "--aggressive" in flags:
        with pytest.raises(GatewayClientError, match="aggressive"):
            slash_mutation("/compress", raw)
        with pytest.raises(AuthorityRefusal, match="unsupported_compress_options"):
            compress_request({"focus": raw})
        return
    expected = {"preview": True} if preview else {}
    if boundary:
        expected.update(partial=True, keep_last=boundary[1] if "{}" in boundary[0] else 2)
    elif focus:
        expected["focus"] = " ".join(focus)
    assert slash_mutation("/compress", raw) == ("compress", expected)
    structured, from_raw = compress_request(expected), compress_request({"focus": raw})
    assert structured == from_raw
    assert (from_raw.preview, from_raw.partial) == (preview, bool(boundary))


# --- messaging /compress: commit, receipt fences --------------------------------------------------

_FOCUS = ["deploy steps", "billing", "auth tokens"]


@settings(_SLOW, max_examples=1)
@given(where=st.sampled_from(["attached", "segment", "detached"]), turns=st.integers(8, 11),
       focus=st.one_of(st.none(), st.sampled_from(_FOCUS)))
@example(where="segment", turns=8, focus="deploy steps")
@example(where="attached", turns=10, focus="billing")
@example(where="detached", turns=9, focus=None)
def test_messaging_compress_commits_once_behind_its_receipt(llm, homes, where, turns, focus):
    """A viewer's ``/compress`` on a messaging chat summarizes once (focus on the wire), compacts the
    conversation in place, bumps the revision, publishes the receipt, and fences every retry."""
    llm.reset(aux=lambda _r: Text(_SUMMARY))

    async def run(home):
        gw = await _Gateway().open(home)
        try:
            _source, route, root, resume = await _chat(gw, turns, segment=where == "segment", detach=where == "detached")
            newer = gw.runner.session_store.lookup_by_session_key(route).session_id
            viewer = gw.connect()
            fences = (await viewer.dispatch({"id": 1, "method": "session.resume", "params": {"session_id": resume}}))["result"]
            assert fences["session_id"] == root
            live = gw.authority.sessions[root]
            mark = live.event_stream.watermark()
            payload = {"focus": focus} if focus else {}
            result = (await viewer.dispatch(_compress(resume, fences, "cmp-1", payload)))["result"]
            target = resume if where == "segment" else root
            rows = gw.db.messages.read_conversation(target)
            assert result["status"] == "compressed" and result["session_id"] == resume
            assert result["target_session_id"] == result["previous_target_session_id"] == target
            assert result["revision"] == fences["revision"] + 1
            assert result["message_count"] == len(rows) < turns
            assert result["lines"][0] == f"🗜️ Compressed: {turns} → {len(rows)} messages"
            assert any(_SUMMARY in (m.content or "") for m in rows)
            assert [e["payload"] for e in live.event_stream.since(*mark)["events"]
                    if e["type"] == "session.updated"] == [result]
            sent = json.dumps(llm.aux_requests())
            assert len(llm.aux_requests()) == 1 and all((f in sent) == (f == focus) for f in _FOCUS)
            # Exact retry: the stored receipt, no second summary.
            assert (await viewer.dispatch(_compress(resume, fences, "cmp-1", payload)))["result"] == result
            other = {"focus": "something else"}
            assert _reason(await viewer.dispatch(_compress(resume, fences, "cmp-1", other))) == "admission_conflict"
            assert _reason(await viewer.dispatch(_compress(resume, fences, "cmp-2", other))) == "revision_conflict"
            assert len(llm.aux_requests()) == 1
            assert gw.runner.session_store.lookup_by_session_key(route).session_id == newer
        finally:
            await gw.close()

    with _profile(homes, llm) as home:
        asyncio.run(run(home))


@settings(_SLOW, max_examples=1)
@given(cell=st.sampled_from(["detached", "attached", "route_moved"]), kept=st.integers(1, 3))
@example(cell="detached", kept=2)
@example(cell="attached", kept=3)
@example(cell="route_moved", kept=1)
def test_persisting_a_rotation_child_never_takes_the_chats_newer_route(llm, homes, cell, kept):
    """``_persist_manual_compression`` with a published rotation child: a detached conversation moves to the
    child under its own key (owner hint) and leaves the chat's route alone; an attached one adopts it only
    while the route still names the parent, else answers False and moves nothing."""
    llm.reset()

    async def run(home):
        from persistence.conversation.lineage import CompressionChild
        from persistence.conversation.messages import NewMessage
        gw = await _Gateway().open(home)
        try:
            source, route, root, _ = await _chat(gw, 6, detach=cell == "detached")
            if cell == "detached":
                source = gw.authority.sessions[root].source
            entry = (await gw.runner.async_session_store.get_or_create_session(source) if cell == "detached"
                     else gw.runner.session_store.lookup_by_session_key(route))
            assert entry.session_id == root
            child = f"{root}-rot"
            compressed = [{"role": "user", "content": _SUMMARY}, *_turns(kept, "kept")]
            gw.db.lineage.publish_compression_child(root, CompressionChild(session_id=child, source="telegram"),
                                                    [NewMessage.from_live(m) for m in compressed],
                                                    require_compression_lease=False)
            if cell == "route_moved":  # a /new lands while the summary runs
                gw.runner.session_store.reset_session(route)
            newer = gw.runner.session_store.lookup_by_session_key(route).session_id
            model, runtime = gw.runner._resolve_session_agent_runtime(source=source, session_key=route)
            agent = await gw.runner._build_manual_compression_agent(child, model, runtime)
            try:
                adopted = await gw.runner._persist_manual_compression(agent, entry, source, compressed)
            finally:
                agent.close()
            hints = gw.runner.session_store._session_owner_hints
            now = gw.runner.session_store.lookup_by_session_key(route).session_id
            if cell == "detached":
                assert adopted is True and entry.session_id == child
                assert hints.get(child) == f"agent:main:detached:{root}"
                assert now == newer
                tip = await gw.runner.async_session_store.get_or_create_session(source)
                assert tip.session_id == child
            elif cell == "attached":
                assert adopted is True and entry.session_id == child and now == child
            else:
                assert adopted is False and entry.session_id == root and now == newer != child
        finally:
            await gw.close()

    with _profile(homes, llm) as home:
        asyncio.run(run(home))


# --- messaging /compress: refusals and read-only reports ------------------------------------------

_GUARDS = ["running", "settling", "queued", "started", "unknown", "released", "foreign", "aggressive",
           "preview", "short"]


@settings(_SLOW, max_examples=1)
@given(guard=st.sampled_from(_GUARDS), turns=st.integers(6, 9))
@example(guard="running", turns=6)
@example(guard="settling", turns=7)
@example(guard="queued", turns=6)
@example(guard="started", turns=8)
@example(guard="unknown", turns=6)
@example(guard="released", turns=6)
@example(guard="foreign", turns=9)
@example(guard="aggressive", turns=6)
@example(guard="preview", turns=7)
@example(guard="short", turns=6)
def test_messaging_compress_refuses_busy_or_moved_lanes_without_writing(llm, homes, guard, turns):
    """Nothing reaches the summarizer and nothing is written when the lane is busy (a running turn, a
    settling turn, a queued/started ledger admission), holds a turn lost across a restart, or its route
    was released/repointed without detaching; ``--preview`` and a short chat answer read-only reports."""
    from gateway.run import _AGENT_PENDING_SENTINEL
    llm.reset()

    async def run(home):
        gw = await _Gateway().open(home)
        try:
            _source, route, root, _ = await _chat(gw, 2 if guard == "short" else turns)
            if guard in ("queued", "started", "unknown"):
                gw.db.admissions.admit(epoch=gw.authority.epoch, principal_id="seed", session_id=root,
                                       request_id="lost", payload={"text": "lost"})
                if guard != "queued":
                    gw.db.admissions.claim(epoch=gw.authority.epoch, session_id=root)
            if guard == "unknown":  # restart: the next owner's boot marks the claimed turn unknown
                await gw.close()
                gw = await _Gateway().open(home)
            if guard == "released":
                assert gw.runner.session_store.release_route(route, root)
            if guard == "foreign":
                seed_session(gw.db, "foreign-chat", "telegram")
                assert gw.runner.session_store.adopt_compression_child(route, root, "foreign-chat")
            before = _state(gw.db, root)
            viewer = gw.connect()
            fences = (await viewer.dispatch({"id": 1, "method": "session.resume", "params": {"session_id": root}}))["result"]
            live = gw.authority.sessions[root]
            if guard == "running":
                gw.runner._running_agents[route] = _AGENT_PENDING_SENTINEL
            if guard == "settling":
                live.settling["adm-settling"] = object()
            payload = {"focus": {"preview": "--preview", "aggressive": "--aggressive"}[guard]} \
                if guard in ("preview", "aggressive") else {}
            reply = await viewer.dispatch(_compress(root, fences, f"cmp-{guard}", payload))
            expected = {"running": "session_busy", "settling": "session_busy", "queued": "session_busy",
                        "started": "session_busy", "unknown": "unknown_execution", "released": "stale_generation",
                        "foreign": "stale_generation", "aggressive": "unsupported_compress_options"}
            if guard in expected:
                assert _reason(reply) == expected[guard], reply
            elif guard == "preview":
                assert reply["result"]["status"] == "preview" and reply["result"]["message_count"] == turns
                assert reply["result"]["lines"][0].startswith("Preview"), reply
            else:
                assert reply["result"]["status"] == "noop" and reply["result"]["message_count"] == 2
                assert reply["result"]["lines"] == ["Not enough conversation to compress (need at least 4 messages)."]
            assert _state(gw.db, root) == before
            assert llm.aux_requests() == []
        finally:
            await gw.close()

    with _profile(homes, llm) as home:
        asyncio.run(run(home))


_FAILURES = ["no_provider", "unknown_provider", "empty", "unparseable"]


@settings(_SLOW, max_examples=1)
@given(failure=st.sampled_from(_FAILURES), turns=st.integers(8, 10))
@example(failure="no_provider", turns=8)
@example(failure="unknown_provider", turns=9)
@example(failure="empty", turns=10)
@example(failure="unparseable", turns=8)
def test_messaging_compress_failure_is_compression_failed_and_writes_nothing(llm, homes, failure, turns):
    """A keyless or unknown provider, an empty or unparseable summary: ``compression_failed``,
    no revision bump, transcript intact; the ``str`` wrapper answers the same outcome text."""
    from agent.i18n import t
    llm.reset(aux=lambda _r: {"empty": Text(""), "unparseable": Raw("not json")}.get(
        failure, Text(_SUMMARY)))
    provider = {"no_provider": "openrouter", "unknown_provider": "bogus-provider"}.get(failure, "custom")

    async def run(home):
        from agent.compaction.modes.manual import CompressRequest
        gw = await _Gateway().open(home)
        try:
            source, route, root, _ = await _chat(gw, turns)
            before = _state(gw.db, root)
            viewer = gw.connect()
            fences = (await viewer.dispatch({"id": 1, "method": "session.resume", "params": {"session_id": root}}))["result"]
            reply = await viewer.dispatch(_compress(root, fences, "cmp-fail"))
            assert _reason(reply) == "compression_failed", reply
            detail = reply["error"]["data"]["detail"]
            if failure == "unknown_provider":
                assert "Unknown provider 'bogus-provider'" in detail
            elif failure == "no_provider":
                assert detail == t("gateway.compress.no_provider")
                entry = gw.runner.session_store.lookup_by_session_key(route)
                text = await gw.runner._run_manual_compression(source, entry, [], CompressRequest())
                assert text == t("gateway.compress.no_provider")
            else:
                assert detail.startswith("🗜️ Compression aborted") and llm.aux_requests()
            assert _state(gw.db, root) == before
        finally:
            await gw.close()

    with _profile(homes, llm, provider=provider) as home:
        asyncio.run(run(home))


_KEY = "sk-" + "proj-" + "Ab3dE6fG9h" * 4


@pytest.mark.parametrize("fails", [False, True], ids=["commits", "fails"])
def test_messaging_compress_masks_a_key_in_what_a_viewer_reads(llm, homes, fails):
    """The focus line repeats what the user typed: a key in it is masked in the preview, the receipt, its
    replay and the event other viewers get, and so is a key in a failure's detail."""
    llm.reset(aux=lambda _r: Text(_SUMMARY))
    focus = f"deploy with {_KEY}"

    async def run(home):
        gw = await _Gateway().open(home)
        try:
            _source, _route, root, _ = await _chat(gw, 8)
            viewer = gw.connect()
            fences = (await viewer.dispatch({"id": 1, "method": "session.resume", "params": {"session_id": root}}))["result"]
            live = gw.authority.sessions[root]
            mark = live.event_stream.watermark()
            if fails:
                reply = await viewer.dispatch(_compress(root, fences, "cmp-fail"))
                assert _reason(reply) == "compression_failed" and "Unknown provider" in json.dumps(reply), reply
                assert _KEY.lower() not in json.dumps(reply).lower(), reply  # the provider name is lowercased
                return
            preview = await viewer.dispatch(_compress(root, fences, "cmp-p", {"focus": f"--preview {focus}"}))
            done = await viewer.dispatch(_compress(root, fences, "cmp-r", {"focus": focus}))
            replay = await viewer.dispatch(_compress(root, fences, "cmp-r", {"focus": focus}))
            events = [e["payload"] for e in live.event_stream.since(*mark)["events"] if e["type"] == "session.updated"]
            assert (preview["result"]["status"], done["result"]["status"], len(events)) == ("preview", "compressed", 1)
            for shown in (preview, done, replay, *events):
                assert "deploy with" in json.dumps(shown) and _KEY not in json.dumps(shown), shown
            [request] = llm.aux_requests()
            assert "deploy with" in json.dumps(request["messages"])
        finally:
            await gw.close()

    with _profile(homes, llm, provider=_KEY if fails else "custom") as home:
        asyncio.run(run(home))


# --- LOCAL /compress -------------------------------------------------------------------------------

async def _local(gw: _Gateway, messages=()):
    owner = gw.connect(viewer=False)
    created = await owner.dispatch({"id": next(_SEQ), "method": "session.create", "params": {
        "source": "tui", "request_id": f"own-{next(_SEQ)}", "toolsets": [], "model": "original"}})
    sid = created["result"]["session_id"]
    if messages:
        seed_messages(gw.db, sid, *messages)
    return owner, sid


async def _fences(conn, sid):
    return (await conn.dispatch({"id": next(_SEQ), "method": "session.resume", "params": {"session_id": sid}}))["result"]


def _admission(home: Path, request_id: str):
    with contextlib.closing(sqlite3.connect(f"file:{home / 'state.db'}?mode=ro", uri=True)) as db:
        return db.execute("SELECT status, generation FROM session_admissions WHERE request_id=?",
                          (request_id,)).fetchone()


async def _submit(conn, home, sid, input_id, text, *, wait=True):
    receipt = (await conn.dispatch({"id": next(_SEQ), "method": "prompt.submit", "params": {
        "session_id": sid, "input_id": input_id, "text": text}}))["result"]
    if wait:
        await async_wait_until(lambda: (_admission(home, input_id) or ("",))[0] == "terminal", timeout=30,
                               what=f"{input_id} terminal")
    return receipt


_PREVIEWS = ["--preview", "here 2 --preview", "billing --dry-run", "--preview --keep 1"]


@settings(_SLOW, max_examples=1)
@given(mode=st.sampled_from([*_PREVIEWS, "noop"]), turns=st.integers(4, 8),
       prompt=st.integers(0, 400), tools=st.integers(0, 3))
@example(mode="--preview", turns=8, prompt=0, tools=0)
@example(mode="here 2 --preview", turns=8, prompt=0, tools=0)
@example(mode="noop", turns=2, prompt=0, tools=0)
@example(mode="noop", turns=2, prompt=400, tools=1)
def test_local_preview_and_noop_write_nothing_and_never_summarize(llm, homes, mode, turns, prompt, tools):
    """A LOCAL ``--preview`` (parsed by the shared parser) or a compress that removes nothing is a read-only
    report: no summary request, receipt, revision/generation bump, transcript change or event; a cold no-op
    prices the stored system prompt and tools pin like main's ``/compress``; ``--aggressive`` is refused."""
    from agent.model_metadata import estimate_request_tokens_rough
    from tests.fixtures.storage_read import conversation
    llm.reset()
    count = 2 if mode == "noop" else turns
    stored = "You are Hermes. " * prompt
    schemas = [{"type": "function", "function": {"name": f"probe_{i}", "description": "Read a file. " * 50,
                                                 "parameters": {"type": "object", "properties": {}}}}
               for i in range(tools)]

    async def run(home):
        gw = await _Gateway().open(home)
        try:
            owner, sid = await _local(gw, [{"role": "user" if i % 2 == 0 else "assistant",
                                            "content": f"question {i}"} for i in range(count)])
            if stored:
                gw.db.sessions.update_system_prompt(sid, stored)
            if schemas:
                gw.db.sessions.update_tool_pin(sid, {"version": "v", "tools": schemas})
            fences = await _fences(owner, sid)
            before = _state(gw.db, sid)
            live = gw.authority.sessions[sid]
            mark = live.event_stream.watermark()
            operation, payload = slash_mutation("/compress", "" if mode == "noop" else mode)
            reply = await owner.dispatch({"id": 2, "method": "session.mutate", "params": dict(
                _compress(sid, fences, f"m-{mode}", payload)["params"], operation=operation)})
            result = reply["result"]
            if mode == "noop":
                expected = estimate_request_tokens_rough(conversation(gw.db, sid), system_prompt=stored,
                                                         tools=schemas or None)
                assert result["status"] == "noop" and result["summary"]["noop"] is True
                assert result["summary"]["headline"] == f"No changes from compression: {count} messages"
                assert result["summary"]["token_line"] == f"Approx request size: ~{expected:,} tokens (unchanged)"
            else:
                assert result["status"] == "preview" and result["lines"][0].startswith("Preview"), result
                assert result["message_count"] == count
            refused = await owner.dispatch(_compress(sid, fences, "aggressive", {"focus": "--aggressive"}))
            assert refused["error"]["message"] == "unsupported_compress_options"
            assert _state(gw.db, sid) == before
            assert not gw.db.state_meta.list_prefix("gateway.mutation.v1."), "a read-only report left a receipt"
            assert live.event_stream.since(*mark)["events"] == []
            assert llm.requests == []
        finally:
            await gw.close()

    with _profile(homes, llm) as home:
        asyncio.run(run(home))


@settings(_SLOW, max_examples=1)
@given(turns=st.integers(3, 4), nonce=st.integers(0, 10**6))
@example(turns=4, nonce=7)
def test_resident_agents_memory_insight_reaches_the_summarizer(llm, homes, turns, nonce):
    """Canonical LOCAL ``/compress`` gives the resident agent's memory provider its ``on_pre_compress``
    turn over the whole transcript, and the provider's insight reaches the summary request."""
    llm.reset(default_text="ANSWER " + "answer words " * 250, aux=lambda _r: Text(_SUMMARY))

    async def run(home):
        (home / "insight.txt").write_text(f"PROVIDER_INSIGHT_{nonce}", encoding="utf-8")
        gw = await _Gateway().open(home)
        try:
            owner, sid = await _local(gw)
            for i in range(turns):
                await _submit(owner, home, sid, f"h{i}", f"HISTORY_{i} " + "question words " * 250)
            assert gw.runner._cached_agent_for(gw.authority.sessions[sid].route) is not None
            result = (await owner.dispatch(_compress(sid, await _fences(owner, sid), "cmp")))["result"]
            assert result["summary"]["noop"] is False, result
            hooked = [json.loads(line) for line in (home / "pre_compress.jsonl").read_text().splitlines()]
            assert len(hooked) == 1 and len(hooked[0]) == 2 * turns and hooked[0][0].startswith("HISTORY_0 ")
            assert f"PROVIDER_INSIGHT_{nonce}" in json.dumps([r for r in llm.aux_requests() if _is_summary(r)])
        finally:
            await gw.close()

    with _profile(homes, llm, memory=True) as home:
        asyncio.run(run(home))


@settings(_SLOW, max_examples=1)
@given(turns=st.integers(8, 10))
@example(turns=8)
def test_input_is_admitted_during_the_summary_but_claimed_only_after_the_commit(llm, homes, turns):
    """The summary runs outside the session mutation lock: a prompt submitted meanwhile is admitted at
    once, but its turn is claimed only after the fenced commit, on the compacted transcript."""
    release, summarizing = threading.Event(), threading.Event()

    def answer(record):
        if not _is_summary(record["body"]):
            return Text("TURN_REPLY")
        summarizing.set()
        release.wait(20)
        return Text(_SUMMARY)

    llm.reset(aux=answer)

    async def run(home):
        gw = await _Gateway().open(home)
        try:
            owner, sid = await _local(gw, _turns(turns))
            compressing = asyncio.create_task(owner.dispatch(_compress(sid, await _fences(owner, sid), "compress")))
            assert await asyncio.to_thread(summarizing.wait, 15)
            receipt = await asyncio.wait_for(_submit(owner, home, sid, "during", "typed while compressing", wait=False), 2)
            assert receipt["status"] == "queued"
            await asyncio.sleep(0.3)  # health: allow HX013 -- proves the turn is NOT claimed while compress holds the gate
            assert _admission(home, "during") == ("queued", None) and len(llm.requests) == 1
            release.set()
            result = (await asyncio.wait_for(compressing, 20))["result"]
            assert result["operation"] == "compress" and result["summary"]["noop"] is False
            await async_wait_until(lambda: _admission(home, "during")[0] == "terminal", timeout=30)
            assert _admission(home, "during")[1] == result["execution_generation"] + 1
            turn = [r for r in llm.aux_requests() if not _is_summary(r)]
            assert len(turn) == 1 and _SUMMARY in json.dumps(turn[0]["messages"])
            assert "typed while compressing" in json.dumps(turn[0]["messages"])
        finally:
            release.set()
            await gw.close()

    with _profile(homes, llm) as home:
        asyncio.run(run(home))


@settings(_SLOW, max_examples=1)
@given(requires=st.sampled_from([["zero_retention"], ["no_training"], ["no_training", "zero_retention"]]),
       head=st.integers(1, 2), turns=st.integers(8, 10))
@example(requires=["zero_retention"], head=2, turns=10)
def test_cold_compress_keeps_a_replayed_summarys_data_use_on_the_wire(llm, homes, requires, head, turns):
    """A cold ``/compress`` whose window leaves an earlier handoff summary out still sends the summary
    request with that summary's ``data_use`` (session floor), and the handoff's facts reach the prompt."""
    from agent.compaction import context_compressor
    from agent.message_metadata import stamp_data_use
    llm.reset(aux=lambda _r: Text(_SUMMARY))
    history = [{"role": r, "content": f"turn {i} " + "detail " * 80} for i in range(turns) for r in ("user", "assistant")]
    history[head] = {"role": "user", "_compressed_summary": True, "content": (
        f"{context_compressor.SUMMARY_PREFIX}\nprior fact\n{context_compressor._SUMMARY_END_MARKER}")}
    stamp_data_use(history[head], requires)

    async def run(home):
        gw = await _Gateway().open(home)
        try:
            owner, sid = await _local(gw, history)
            result = (await owner.dispatch(_compress(sid, await _fences(owner, sid), "cmp")))["result"]
            assert result["summary"]["noop"] is False, result
            [request] = llm.aux_requests()
            assert request["data_use_probe"] == sorted(requires)
            assert any("prior fact" in str(m.get("content")) for m in request["messages"])
        finally:
            await gw.close()

    with _profile(homes, llm, wire=True, protect=(head, 2)) as home:
        asyncio.run(run(home))
