"""Zero-mock Hypothesis properties: the turn input is durably saved before turn-start compaction."""

# == Group F: the turn input is saved before turn-start compaction ==
#
# The summary request can take minutes. A turn that held the only copy of its input in memory during that call
# lost what the user typed when the process died, so every summary request must find the input already saved,
# the finished turn must keep exactly one copy, and a refused turn must take back only what it saved.
#
# Every example builds a real ``AIAgent`` on a loopback ``FakeLLMServer`` (one module-scoped server, reset per
# example) and a private real SQLite store (a copy of a pristine migrated ``state.db``) inside its own
# ``TemporaryDirectory``, routed through ``bind_profile_scope``. Turn-start compaction is armed the way
# production arms it: a priming turn whose provider usage reports 200k prompt tokens.
#
# Stand-ins, each at a boundary:
# * the model server and the summariser behind it (network): the summary answer, a ``Hang`` past a 1 s hard
#   ceiling (``compression.context_hard_ceiling_seconds``), a provider context-length 400;
# * a ``pre_llm_call`` plugin callback registered in the real plugin manager's hook table (plugin): it adds
#   context, vetoes the prompt, or delivers gateway mirror rows through the real ``mirror_to_session``;
# * process death: a real ``SIGUSR1`` sent to this process when the summary request arrives, whose handler (the
#   host's fatal-signal handler) raises a ``BaseException`` wherever the turn waits; a fresh store handle and
#   agent then stand for the restarted process;
# * a faulting store: a SQLite trigger installed through an independent connection that rejects the input row
#   (every time, or only in its first, bare shape);
# * the gateway owner of a managed worker: a namespace carrying only the owner's real store (process boundary).
#
# Properties:
# 1. At every summary request the input is already saved once (as typed, with the live text beside it); the
#    finished turn sends it once and stores one row carrying the plugin context; mirror deliveries that landed
#    around the early save keep their rows and uids and never reach a summary or the request; a client's own
#    unnamed history compacts in one turn-start pass; a vetoed prompt is never written.
# 2. A turn killed during the summary leaves the input saved, and the next turn sends it and the new input once.
# 3. A turn refused by the preflight timeout leaves the transcript as it was and the CLI's staged input unmarked;
#    a retry saves it once. A refusal after a committed pass keeps the input saved, so the CLI's flush adds no
#    second copy.
# 4. An input the store rejected is never summarized before it is saved, and turn start never compacts an input
#    that is not saved.
# 5. A turn that cannot tell unread rows apart never compacts them, releases the lock, defers only on a provider
#    refusal, and the next turn compacts them with the delivery sent once.
# 6. A managed worker names its refused row; the owner drops exactly that row, and nothing for a refusal without one.

from __future__ import annotations

import asyncio
import contextvars
import json
import os
import shutil
import signal
import sqlite3
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from hypothesis import Phase, example, given, settings
from hypothesis import strategies as st

from agent.message_metadata import MESSAGE_UID
from agent.runtime_scope import bind_profile_scope
from agent.turn_context import PreflightCompressionTimedOut, _withdraw_refused_input
from gateway.mirror import mirror_to_session
from gateway.session_managed_worker import _finalize_managed_refusal
from hermes_cli import plugins
from persistence.conversation.messages import ConversationRequest
from persistence_assembly import open_persistence, profile_scope
from session_rules.turns import PROVISIONAL_FINISH_REASONS, UNNAMED_DURABLE_ROWS
from tests.fakes.fake_llm_provider import Error, FakeLLMServer, Hang, Text, write_hermes_home
from tests.fixtures.storage_read import conversation, transcript_rows
from tests.fixtures.storage_seed import seed_messages, seed_session

_f_SID = "sid"
_f_LIVE = "LIVE ASK"
_f_MARK = "summarization agent creating a context checkpoint"
_f_SUMMARY = "## Goal\nSteps."
_f_IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
_f_TIMEOUT = "compression:\n  context_timeout_seconds: 0\n  context_hard_ceiling_seconds: 1\n"
# Each example runs real turns against a real store; shrinking would replay hundreds of them, so a failure
# reports the first falsifying example unshrunk. Every reachable cell is a pinned ``@example``.
_f_PHASES = (Phase.explicit, Phase.reuse, Phase.generate)
_f_FITS = [3_000] * 30  # over the 96k threshold once primed, inside the 128k window
_f_CLIENT = [16_500] * 30  # the client's copy (four rows fewer) is still over the threshold by estimate


@pytest.fixture(scope="module")
def f_llm() -> Iterator[FakeLLMServer]:
    with FakeLLMServer() as srv:
        yield srv


@pytest.fixture(scope="module")
def f_pristine() -> Iterator[Path]:
    """A freshly migrated, never-written ``state.db``; each example copies it into its own directory."""
    with tempfile.TemporaryDirectory(prefix="d6c-f-template-") as tmp:
        open_persistence(profile_scope(home=Path(tmp)), eager=True).close()
        yield Path(tmp) / "state.db"


# -- harness ---------------------------------------------------------------------------------------------------


def _f_saved(path: Path) -> list[tuple[Any, Any]]:
    """Active user rows holding the input as an independent reader of the file sees them."""
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as conn:
        return [(r[0], r[1]) for r in conn.execute(
            "SELECT content, api_content FROM messages WHERE active = 1 AND role = 'user' AND content LIKE ?",
            (f"%{_f_LIVE}%",))]


def _f_history_rows(sizes: list[int]) -> list[dict[str, Any]]:
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": f"step {i} " + "x" * n}
            for i, n in enumerate(sizes)]


@dataclass
class _f_Chat:
    srv: FakeLLMServer
    home: Path
    db: Any
    agent: Any
    plan: list[str]
    sid: str = _f_SID
    statuses: list[str] = field(default_factory=list)
    summaries: list[str] = field(default_factory=list)
    saved_at_summary: list[list[tuple[Any, Any]]] = field(default_factory=list)
    on_summary: Callable[[int], None] | None = None

    @property
    def path(self) -> Path:
        return self.home / "state.db"

    def aux(self, record: dict[str, Any]) -> Any:
        text = json.dumps(record["body"].get("messages", ""))
        if _f_MARK not in text.lower():
            return Text("A title")
        self.saved_at_summary.append(_f_saved(self.path))
        self.summaries.append(text)
        if self.on_summary is not None:
            self.on_summary(len(self.summaries))
        step = self.plan.pop(0) if len(self.plan) > 1 else self.plan[0]
        return {"hang": Hang(2), "long_hang": Hang(60)}.get(step) or Text(_f_SUMMARY)

    def history(self) -> list[dict[str, Any]]:
        return conversation(self.db, self.sid, ConversationRequest(repair_alternation=True))

    def rows(self) -> list[dict[str, Any]]:
        return transcript_rows(self.db, self.sid)

    def turn(self, content: Any, history: list[dict[str, Any]] | None = None, **kwargs: Any) -> dict[str, Any]:
        self.srv.requests.clear()
        return self.agent.run_conversation(
            content, conversation_history=self.history() if history is None else history, task_id=self.sid, **kwargs)

    def sent(self) -> list[dict[str, Any]]:
        return self.srv.main_requests()[-1]["messages"]


def _f_agent(srv: FakeLLMServer, store: Any, statuses: list[str] | None = None, sid: str = _f_SID) -> Any:
    from run_agent import AIAgent

    return AIAgent(
        base_url=srv.base_url, api_key="sk-fake-e2e", provider="custom", model="fake-model", quiet_mode=True,
        skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"], session_id=sid, persistence=store,
        status_callback=None if statuses is None else (lambda _kind, text: statuses.append(str(text))),
    )


@contextmanager
def _f_chat(srv: FakeLLMServer, pristine: Path, sizes: list[int], *, timeout: bool = False, plan: tuple[str, ...] = ("ok",),
            seed: tuple[dict[str, Any], ...] = (), sid: str = _f_SID) -> Iterator[_f_Chat]:
    """A chat whose last answer reported usage over the threshold, so its next turn compacts first."""
    srv.reset()
    # Agent log handlers may still flush into the home as it is removed.
    with tempfile.TemporaryDirectory(prefix="d6c-f-", ignore_cleanup_errors=True) as tmp:
        home = Path(tmp)
        write_hermes_home(home, srv.base_url, extra_config=(_f_TIMEOUT if timeout else "")
                          + ("" if timeout else "compression:\n") + "  prepare_ahead: false\n")
        shutil.copyfile(pristine, home / "state.db")
        with bind_profile_scope(home):
            db = open_persistence(profile_scope(home=home), eager=True)
            try:
                seed_session(db, sid, "cli")
                seed_messages(db, sid, *_f_history_rows(sizes), *seed)
                statuses: list[str] = []
                chat = _f_Chat(srv, home, db, _f_agent(srv, db, statuses, sid), list(plan), sid, statuses)
                srv.set_aux_responder(chat.aux)
                srv.push(Text("prime answer", prompt_tokens=200_000))
                chat.turn("prime")
                chat.statuses.clear()
                yield chat
                chat.agent.close()
            finally:
                db.close()


@contextmanager
def _f_pre_llm_call(callback: Callable[..., Any]) -> Iterator[None]:
    """Register ``callback`` as the only ``pre_llm_call`` plugin hook for the block."""
    hooks = plugins.get_plugin_manager()._hooks
    previous = hooks.get("pre_llm_call")
    hooks["pre_llm_call"] = [callback]
    try:
        yield
    finally:
        if previous is None:
            hooks.pop("pre_llm_call", None)
        else:
            hooks["pre_llm_call"] = previous


def _f_mirror(chat: _f_Chat, roles: list[str], uids: list[str]) -> None:
    for role in roles:
        assert mirror_to_session("telegram", "1", f"BRIEF {len(uids)}", role=role, session_id=chat.sid)
        uids.append(chat.rows()[-1]["message_uid"])


def _f_count(rows: list[dict[str, Any]], needle: str) -> int:
    return sum(needle in str(r["content"]) for r in rows)


def _f_brief_uids(rows: list[dict[str, Any]]) -> list[str]:
    return [r["message_uid"] for r in rows if "BRIEF" in str(r["content"])]


# -- 1. saved before every summary, kept once after ------------------------------------------------------------

_f_SHAPES = ["plain", "lost_names", "superseded_drafts", "client_copy"]


@settings(max_examples=1, deadline=None, phases=_f_PHASES)
@example(plugin="veto", shape="plain", image=False, override=False, before=[], during=[]).via("vetoed prompt")
@example(plugin="context", shape="lost_names", image=False, override=True, before=["user"], during=[])
@example(plugin="context", shape="superseded_drafts", image=True, override=False, before=["assistant", "user"],
         during=["user"]).via("deliveries straddling the save, mixed roles")
@example(plugin="context", shape="client_copy", image=False, override=False, before=[], during=[])
@given(plugin=st.sampled_from(["context", "veto"]), shape=st.sampled_from(_f_SHAPES), image=st.booleans(),
       override=st.booleans(),
       before=st.lists(st.sampled_from(["user", "assistant"]), max_size=2),
       during=st.lists(st.just("user"), max_size=1))
def test_f_input_is_saved_before_every_summary_and_kept_once(f_llm, f_pristine, plugin, shape, image, override, before, during):
    if shape == "client_copy":
        before, during = [], []  # a client's own copy names no rows, so nothing is a delivery
    seed: tuple[dict[str, Any], ...] = ()
    if shape == "superseded_drafts":
        draft = {"role": "assistant", "finish_reason": min(PROVISIONAL_FINISH_REASONS)}
        seed = ({"role": "user", "content": "OLD ASK"}, {**draft, "content": "DRAFT 1"},
                {**draft, "content": "DRAFT 2"}, {"role": "assistant", "content": "FINAL", "finish_reason": "stop"})
    content: Any = [{"type": "text", "text": _f_LIVE}, _f_IMAGE] if image else _f_LIVE
    kwargs = {"persist_user_message": _f_LIVE} if override and not image else {}
    if kwargs:
        content = f"[voice] {_f_LIVE}"
    with _f_chat(f_llm, f_pristine, _f_CLIENT if shape == "client_copy" else _f_FITS, seed=seed) as chat:
        loaded = chat.rows()
        uids: list[str] = []
        at_hook: list[list[tuple[Any, Any]]] = []
        scope = contextvars.copy_context()

        def hook(**_kw: Any) -> Any:
            at_hook.append(_f_saved(chat.path))
            _f_mirror(chat, before, uids)
            return {"action": "block", "message": "no"} if plugin == "veto" else {"context": "PLUGIN"}

        def deliver_during_first_summary(n: int) -> None:
            if n == 1:
                scope.run(_f_mirror, chat, during, uids)

        chat.on_summary = deliver_during_first_summary
        history = chat.history()
        if shape == "lost_names":
            for m in history[-8:-4]:
                m.pop("message_uid", None)
        if shape == "client_copy":
            history = [{"role": m["role"], "content": f"{m['content']} (client)"} for m in history[4:]]
        with _f_pre_llm_call(hook):
            result = chat.turn(content, history, **kwargs)
        rows = chat.rows()

        assert at_hook == [[]]  # the hook decides before anything is written
        if plugin == "veto":
            assert _f_count(rows, _f_LIVE) == 0 and chat.summaries == []
            return
        # Every summary request finds the input already saved, once.
        assert chat.summaries and [len(s) for s in chat.saved_at_summary] == [1] * len(chat.summaries)
        if kwargs:
            assert chat.saved_at_summary[0] == [(_f_LIVE, f"[voice] {_f_LIVE}")]
        assert not any("BRIEF" in s for s in chat.summaries)
        sent = chat.sent()
        assert json.dumps(sent).count(_f_LIVE) == 1 and "BRIEF" not in json.dumps(sent)
        ask = next(m["content"] for m in reversed(sent) if m["role"] == "user")
        assert "PLUGIN" in str(ask)
        if image:  # the loopback model has no vision: the live row, not the wire, holds the part
            assert any(_f_IMAGE in m["content"] for m in result["messages"] if isinstance(m["content"], list))
        assert chat.agent.session_id == _f_SID
        # A fresh handle (another process) reads one copy carrying the context, every delivery once, in order.
        fresh = open_persistence(profile_scope(home=chat.home))
        try:
            durable = transcript_rows(fresh, _f_SID)
        finally:
            fresh.close()
        (row,) = [r for r in durable if _f_LIVE in str(r["content"])]
        assert "PLUGIN" in str(row["api_content"] or row["content"])
        if kwargs:  # the commit stores the clean override, the sidecar keeps what was sent
            assert (row["content"], row["api_content"]) == (_f_LIVE, ask)
        assert _f_brief_uids(durable) == uids
        assert len(durable) < len(loaded) + 2 + len(uids)  # older rows were folded
        old = [r["content"] for r in durable if str(r["content"]).startswith(("step ", "DRAFT"))]
        assert len(old) == len(set(old))
        if shape == "client_copy":  # one turn-start pass, as before row names existed
            assert next(s for s in chat.statuses if "compression:" in s).startswith("📦 Preflight compression")
            assert len(chat.summaries) == 1
            assert sum(_f_SUMMARY.split("\n")[1] in str(r["content"]) for r in durable) == 1




def test_f_turn_start_commit_stores_the_persist_override_with_the_plugin_context(f_llm, f_pristine):
    """A persist override plus plugin context on a turn whose start compacts: the commit rewrites the early-saved
    row, which must stay the clean override, and the sidecar must then land on it with the sent bytes."""
    with _f_chat(f_llm, f_pristine, _f_FITS) as chat, _f_pre_llm_call(lambda **_kw: {"context": "PLUGIN"}):
        chat.turn(f"[voice] {_f_LIVE}", persist_user_message=_f_LIVE)
        assert chat.summaries and chat.saved_at_summary[0] == [(_f_LIVE, f"[voice] {_f_LIVE}")]
        ask = next(m["content"] for m in reversed(chat.sent()) if m["role"] == "user")
        assert ask == f"[voice] {_f_LIVE}\n\nPLUGIN"
        fresh = open_persistence(profile_scope(home=chat.home))
        try:
            rows = [(r["content"], r["api_content"]) for r in transcript_rows(fresh, _f_SID) if _f_LIVE in str(r["content"])]
        finally:
            fresh.close()
        assert rows == [(_f_LIVE, ask)]


@pytest.mark.parametrize("extras", [("CHECK_BUDGET",), ("CHECK_BUDGET", "PLUGIN CONTEXT", "GATEWAY NOTE", "PLUGIN NOTICE")],
                         ids=["todo_only", "todo_context_notes"])
def test_f_turn_start_commit_keeps_the_parts_an_image_turn_gained_beside_its_clean_override(f_llm, f_pristine, extras):
    """A Desktop quote-reply with an image: the clean list override replaces the framed live parts, but the parts
    the turn gained after staging (the todo snapshot the compaction folded in, plugin context, gateway and plugin
    notes) are durable and stay on the stored row; only the API-only reply note leaves it. Todo-only is written by
    the compaction commit alone; context and notes also go through the turn's multimodal backfill."""
    from agent.plugin_live_notes import queue_plugin_notice
    from gateway.run_turn_runner import _reply_context_model_message

    reply_to = {"author": "assistant", "excerpt": "QUOTED EXCERPT", "message_id": "m1"}
    live, clean = _reply_context_model_message([{"type": "text", "text": _f_LIVE}, _f_IMAGE], reply_to)
    context = {"context": "PLUGIN CONTEXT"} if "PLUGIN CONTEXT" in extras else None
    with _f_chat(f_llm, f_pristine, _f_FITS) as chat, _f_pre_llm_call(lambda **_kw: context):
        chat.agent._todo_store.write([{"id": "1", "content": "CHECK_BUDGET", "status": "in_progress"}])
        if "GATEWAY NOTE" in extras:
            chat.agent._gateway_turn_context_notes = "GATEWAY NOTE"
            queue_plugin_notice(chat.agent, "demo", "PLUGIN NOTICE")
        chat.turn(live, persist_user_message=clean)
        assert chat.summaries
        sent = json.dumps(chat.sent())
        assert [t for t in ("QUOTED EXCERPT", *extras) if t not in sent] == [], sent
        fresh = open_persistence(profile_scope(home=chat.home))
        try:
            (row,) = [r for r in transcript_rows(fresh, _f_SID) if _f_LIVE in str(r["content"])]
        finally:
            fresh.close()
        stored = str(row["content"]) + str(row["api_content"] or "")
        assert _f_IMAGE["image_url"]["url"] in stored
        for text in extras:
            assert stored.count(text) == 1, (text, stored)
        assert "QUOTED EXCERPT" not in stored


def test_f_compaction_between_turns_never_applies_the_finished_turns_override(f_llm, f_pristine):
    """A voice turn (persist override) leaves its override on the agent. A delivery that landed after its saved
    input merges into that row on read; a /compress between turns must store the merged text, not the finished
    turn's override with the rest pushed into the sidecar."""
    with _f_chat(f_llm, f_pristine, _f_FITS) as chat:
        scope = contextvars.copy_context()
        chat.on_summary = lambda n: n == 1 and scope.run(
            mirror_to_session, "telegram", "1", "LATER FOLLOWUP", role="user", session_id=chat.sid)
        chat.turn(f"[voice] {_f_LIVE}", persist_user_message=_f_LIVE)
        history = chat.history()
        assert [m["content"] for m in history[-2:]] == [f"{_f_LIVE}\n\nLATER FOLLOWUP", "ok"]
        chat.summaries.clear()
        chat.agent._compress_context(history, "sys", approx_tokens=120_000)
        assert chat.summaries
        fresh = open_persistence(profile_scope(home=chat.home))
        try:
            rows = [(r["content"], r["api_content"]) for r in transcript_rows(fresh, _f_SID) if _f_LIVE in str(r["content"])]
        finally:
            fresh.close()
        assert rows == [(f"{_f_LIVE}\n\nLATER FOLLOWUP", None)]


# -- 3. a refused turn takes back only what it saved -----------------------------------------------------------


@settings(max_examples=1, deadline=None, phases=_f_PHASES)
@example(staged=True, tail=8).via("a CLI turn whose input is staged for the close-time flush")
@given(staged=st.booleans(), tail=st.integers(min_value=6, max_value=12))
def test_f_refused_turn_leaves_no_row_and_a_retry_saves_it_once(f_llm, f_pristine, staged, tail):
    """A silent summariser past the 1 s hard ceiling on a request whose protected head alone is over the window:
    the preflight refuses the turn (typed ``context_compression_timeout``) after the summary request found the
    input saved, and the refusal withdraws exactly that row."""
    with _f_chat(f_llm, f_pristine, [200_000] * 3 + [2_000] * tail, timeout=True, plan=("hang",)) as chat:
        before = [r["id"] for r in chat.rows()]
        pending = {"role": "user", "content": _f_LIVE}
        if staged:
            chat.agent._pending_cli_user_message = pending
        result = chat.turn(_f_LIVE)

        assert chat.saved_at_summary[:1] == [[(_f_LIVE, None)]]
        assert result["turn_exit_reason"] == "context_compression_timeout"
        assert "refused_turn_boundary_row_id" not in result  # this store removed the row itself
        assert [r["id"] for r in chat.rows()] == before
        if staged:  # still owed to the CLI's own flush
            assert chat.agent._pending_cli_user_message is pending and not pending.get("_db_persisted")
        chat.plan[:] = ["ok"]
        chat.turn(_f_LIVE)
        assert len(_f_saved(chat.path)) == 1


@settings(max_examples=1, deadline=None, phases=_f_PHASES)
@given(size=st.integers(min_value=560_000, max_value=640_000))
def test_f_refusal_after_a_committed_pass_keeps_the_input_saved_and_marked(f_llm, f_pristine, size):
    """The input alone is over the window: a first pass commits (it replaced the row), the request still does
    not fit, and the turn is refused. Nothing is withdrawn, and the CLI's close-time flush adds no second copy."""
    live = f"{_f_LIVE} " + "y" * size
    with _f_chat(f_llm, f_pristine, _f_FITS, timeout=True, plan=("ok", "hang")) as chat:
        pending = {"role": "user", "content": live}
        chat.agent._pending_cli_user_message = pending
        result = chat.turn(live)
        assert result["turn_exit_reason"] == "context_compression_timeout"
        assert len(chat.summaries) >= 1 and len(_f_saved(chat.path)) == 1
        chat.agent._flush_messages_to_session_db([pending])
        assert len(_f_saved(chat.path)) == 1


# -- 2. a turn killed during the summary -----------------------------------------------------------------------


class _f_ProcessDied(BaseException):
    """What a host's fatal-signal handler raises: the process is going down mid-turn."""


@settings(max_examples=1, deadline=None, phases=_f_PHASES)
@given(note=st.sampled_from(["[voice]", "[System note: api-only]\n\n"]), follow=st.sampled_from(["FOLLOW UP", "AND THEN"]))
def test_f_input_survives_a_process_killed_during_the_summary(f_llm, f_pristine, note, follow):
    """A real ``SIGUSR1`` is delivered to this process the moment the summary request arrives, and the host's
    handler takes the process down (raises a ``BaseException``) wherever the turn is waiting. The input is
    already saved as typed with the live text beside it, and a fresh process's next turn sends it once with
    the new input once."""
    live = f"{note} {_f_LIVE}"
    # The dead turn's summary never answers; every later one does.
    # Its own session id: the dead turn's abandoned summary worker must not touch another example's session.
    with _f_chat(f_llm, f_pristine, _f_FITS, plan=("long_hang", "ok"), sid="sid-killed") as chat:
        at_death: list[list[tuple[Any, Any]]] = []

        def die(n: int) -> None:
            if n == 1:
                at_death.append(_f_saved(chat.path))
                os.kill(os.getpid(), signal.SIGUSR1)

        def fatal(_signum: int, _frame: Any) -> None:
            raise _f_ProcessDied

        chat.on_summary = die
        previous = signal.signal(signal.SIGUSR1, fatal)
        try:
            with pytest.raises(_f_ProcessDied):
                chat.turn(live, persist_user_message=_f_LIVE)
        finally:
            signal.signal(signal.SIGUSR1, previous)

        assert at_death == [[(_f_LIVE, live)]]
        restarted = open_persistence(profile_scope(home=chat.home), eager=True)
        try:
            (row,) = [r for r in transcript_rows(restarted, chat.sid) if _f_LIVE in str(r["content"])]
            assert (row["content"], row["api_content"]) == (_f_LIVE, live)
            agent = _f_agent(f_llm, restarted, sid=chat.sid)
            f_llm.requests.clear()
            agent.run_conversation(follow, task_id=chat.sid, conversation_history=conversation(
                restarted, chat.sid, ConversationRequest(repair_alternation=True)))
            sent = json.dumps(f_llm.main_requests()[-1]["messages"])
            assert sent.count(_f_LIVE) == 1 and sent.count(follow) == 1
            agent.close()
        finally:
            restarted.close()


# -- 4. an input the store rejected ----------------------------------------------------------------------------

# Installed by an independent connection, as a damaged or foreign writer would leave the file.
_f_FAULTS = {
    "bare_once": "WHEN NEW.content LIKE '%LIVE ASK%' AND NEW.api_content IS NULL",
    "always": "WHEN NEW.content LIKE '%LIVE ASK%'",
}


@pytest.mark.parametrize("fault", sorted(_f_FAULTS))
@settings(max_examples=1, deadline=None, phases=_f_PHASES)
@given(rows=st.integers(min_value=26, max_value=32))
def test_f_rejected_input_is_never_compacted_at_turn_start_nor_summarized_unsaved(f_llm, f_pristine, fault, rows):
    """``bare_once`` rejects the first save (the bare row, before the turn's context is injected); ``always``
    rejects every save of it. Turn start never compacts an unsaved input; a summary only ever runs once the
    input is saved, and the turn ends with one row carrying its context."""
    with _f_chat(f_llm, f_pristine, [3_000] * rows) as chat:
        loaded = [r["id"] for r in chat.rows()]
        with sqlite3.connect(chat.path) as conn:
            conn.execute(f"CREATE TRIGGER f_fault BEFORE INSERT ON messages {_f_FAULTS[fault]} "
                         "BEGIN SELECT RAISE(ABORT, 'disk I/O error'); END")
        with _f_pre_llm_call(lambda **_kw: {"context": "PLUGIN"}):
            chat.turn(_f_LIVE)

        assert not any(s.startswith("📦 Preflight compression") for s in chat.statuses), chat.statuses
        if fault == "always":
            assert _f_saved(chat.path) == [] and [r["id"] for r in chat.rows()] == loaded
            return
        assert chat.summaries and [len(s) for s in chat.saved_at_summary] == [1] * len(chat.summaries)
        (row,) = [r for r in chat.rows() if r["content"] == _f_LIVE]
        assert "PLUGIN" in row["api_content"]


# -- 5. rows the turn cannot tell apart ------------------------------------------------------------------------

_f_TOO_LONG = "This model's maximum context length is 1000 tokens. However, your messages resulted in 2000 tokens."


@pytest.mark.parametrize("too_long", [False, True], ids=["fits", "refused"])
@settings(max_examples=1, deadline=None, phases=_f_PHASES)
@given(rows=st.integers(min_value=26, max_value=32))
def test_f_a_turn_that_cannot_tell_unread_rows_apart_never_compacts_them(f_llm, f_pristine, too_long, rows):
    """The loaded history says rows behind it have no names while a delivery landed before the save: no pass of
    this turn compacts, the lock is released, a provider refusal ends in a deferral notice (never exhaustion),
    and the next turn compacts with the delivery sent once."""
    with _f_chat(f_llm, f_pristine, [3_000] * rows) as chat:
        loaded = [r["id"] for r in chat.rows()]
        uids: list[str] = []
        history = chat.history()
        history[-1][UNNAMED_DURABLE_ROWS] = 1
        # The answer reports usage over the threshold again (a refusal reports none), so the next turn compacts.
        chat.srv.push(*[Error(400, _f_TOO_LONG)] * 3 if too_long else [Text("answer", prompt_tokens=200_000)])
        with _f_pre_llm_call(lambda **_kw: _f_mirror(chat, ["user"], uids)):
            result = chat.turn(_f_LIVE, history)
        chat.srv.drop_unconsumed()

        assert chat.statuses[0].startswith("📦 Preflight compression"), chat.statuses
        assert chat.summaries == []
        assert chat.db.coordination.get_compression_lock_holder(session_id=_f_SID) is None
        assert chat.agent.session_id == _f_SID
        assert bool(result.get("compression_deferred")) is too_long and not result.get("compression_exhausted")
        assert result["final_response"]
        kept = chat.rows()
        assert set(loaded) <= {r["id"] for r in kept}
        assert _f_brief_uids(kept) == uids and _f_count(kept, _f_LIVE) == 1

        chat.turn("NEXT ASK")
        after = chat.rows()
        assert chat.summaries and len(after) < len(kept)
        assert _f_brief_uids(after) == uids and _f_count(after, _f_LIVE) == 1
        assert json.dumps(chat.sent()).count("BRIEF 0") == 1


# -- 6. a managed worker's refusal and its owner ---------------------------------------------------------------


@settings(max_examples=3, deadline=None, phases=_f_PHASES)
@given(prior=st.integers(min_value=0, max_value=6), uid=st.text("0123456789abcdef", min_size=1, max_size=32))
def test_f_worker_names_the_refused_row_and_the_owner_drops_only_it(f_pristine, prior, uid):
    """A managed worker's store has no row removal, so the refusal names the saved row for its owner; the owner
    drops exactly that row, and drops nothing for a refusal that names none."""
    from run_agent import AIAgent

    with tempfile.TemporaryDirectory(prefix="d6c-f-owner-", ignore_cleanup_errors=True) as tmp:
        home = Path(tmp)
        shutil.copyfile(f_pristine, home / "state.db")
        with bind_profile_scope(home), open_persistence(profile_scope(home=home), eager=True) as store:
            seed_session(store, _f_SID, "cli")
            seed_messages(store, _f_SID, *_f_history_rows([10] * prior))
            before = [r["id"] for r in transcript_rows(store, _f_SID)]
            (row_id,) = seed_messages(store, _f_SID, {"role": "user", "content": _f_LIVE})

            worker = AIAgent(base_url="http://127.0.0.1:9/v1", api_key="sk-fake-e2e", provider="custom",
                             model="fake-model", quiet_mode=True, skip_context_files=True, skip_memory=True,
                             enabled_toolsets=[], session_id=_f_SID, session_db=store)
            worker._current_turn_staged = {MESSAGE_UID: uid}
            worker._input_saved_for_compaction = (_f_SID, row_id)
            refusal = PreflightCompressionTimedOut("too large; the provider call was not sent")
            _withdraw_refused_input(worker, refusal, None)
            assert refusal.unsent_row_id == row_id
            assert [r["id"] for r in transcript_rows(store, _f_SID)] == [*before, row_id]  # the worker removed nothing

            owner = SimpleNamespace(persistence=store)
            accepted = {"turn_exit_reason": "context_compression_timeout"}
            asyncio.run(_finalize_managed_refusal(owner, _f_SID, accepted))
            assert [r["id"] for r in transcript_rows(store, _f_SID)] == [*before, row_id]
            asyncio.run(_finalize_managed_refusal(owner, _f_SID, {**accepted,
                                                                  "refused_turn_boundary_row_id": refusal.unsent_row_id}))
            assert [r["id"] for r in transcript_rows(store, _f_SID)] == before


@pytest.mark.parametrize("compacts", [False, True])
def test_f_aliased_multimodal_override_never_duplicates_plugin_context(f_llm, f_pristine, compacts):
    """When the caller passes the live multimodal list as persist_user_message, added plugin context is stored once."""
    live = [{"type": "text", "text": f"{_f_LIVE} [Audio attached]"}, _f_IMAGE]
    with _f_chat(f_llm, f_pristine, _f_FITS) as chat, _f_pre_llm_call(lambda **_kw: {"context": "PLUGIN CONTEXT"}):
        if not compacts:
            chat.agent.compression_enabled = False
        chat.turn(live, persist_user_message=live)
        with open_persistence(profile_scope(home=chat.home)) as fresh:
            (row,) = [r for r in transcript_rows(fresh, _f_SID) if _f_LIVE in str(r["content"])]
        stored = str(row["content"]) + str(row["api_content"] or "")
        assert stored.count("PLUGIN CONTEXT") == 1, stored
