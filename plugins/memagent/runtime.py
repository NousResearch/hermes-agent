"""Hook wiring and the curation pipeline of the memagent plugin.

The runtime owns three things:

* **recall** — ``pre_llm_call`` builds the bounded memory packet and rides it on the current
  turn's user message (never the system prompt, so prompt caching stays byte-stable);
* **curation** — ``post_llm_call`` claims the turn and hands it to a context-bound background
  thread, so the sub-agent call never delays the answer;
* **continuity** — ``on_session_open`` seeds a fresh conversation with the previous
  conversation's still-relevant thoughts from the same project.

Every hook is fail-open: a broken store or an unreachable sub-agent must never take a turn down.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from agent.memory_provider import spawn_context_thread
from agent.runtime_cwd import resolve_agent_cwd
from hermes_constants import get_hermes_home

from . import curator, recall, store
from .recall import Packet
from .settings import Settings
from .thoughts import apply_operations, prune
from .workspace import (
    find_project_root,
    global_book_path,
    project_book_path,
    project_dir,
    project_key,
    session_task_path,
    sessions_dir,
)

logger = logging.getLogger(__name__)

_MAX_TRACKED_THREADS = 8
_SETTINGS_TTL_SECONDS = 2.0


def text_of(value: Any) -> str:
    """Plain text from a hook payload value (string or multimodal content list)."""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        parts = []
        for item in value:
            if isinstance(item, Mapping) and item.get("type") in (None, "text"):
                parts.append(str(item.get("text") or ""))
        return "\n".join(part for part in parts if part)
    return ""


def _match_entries(entries: Sequence[Mapping[str, Any]], target: str) -> list[Mapping[str, Any]]:
    """Entries matching an id, a unique id prefix, or a case-insensitive text fragment."""
    wanted = (target or "").strip().casefold()
    if not wanted:
        return []
    exact = [item for item in entries if str(item.get("id") or "") == wanted]
    if exact:
        return exact
    prefix = [item for item in entries if str(item.get("id") or "").startswith(wanted)]
    if len(prefix) == 1:
        return prefix
    text = [
        item for item in (prefix if prefix else entries)
        if wanted in str(item.get("text") or "").casefold()
    ]
    return text


class MemAgentRuntime:
    """One instance per loaded plugin; hooks and the slash command share it."""

    def __init__(self, ctx: Any) -> None:
        self._ctx = ctx
        self._workspace_cache: dict[str, tuple[Path, str]] = {}
        self._locks_guard = threading.Lock()
        self._locks: dict[str, threading.Lock] = {}
        self._threads: list[threading.Thread] = []
        self._settings_cache: tuple[float, Settings] | None = None

    # ------------------------------------------------------------------
    # Configuration and locations
    # ------------------------------------------------------------------

    def settings(self) -> Settings:
        now = time.monotonic()
        cached = self._settings_cache
        if cached is not None and now - cached[0] < _SETTINGS_TTL_SECONDS:
            return cached[1]
        settings = Settings.load(self._ctx.get_config)
        self._settings_cache = (now, settings)
        return settings

    def _home(self) -> Path:
        return Path(get_hermes_home())

    def _workspace(self) -> tuple[Path, str]:
        cwd = str(resolve_agent_cwd())
        cached = self._workspace_cache.get(cwd)
        if cached is not None:
            return cached
        root = find_project_root(Path(cwd))
        workspace = (root, project_key(root))
        self._workspace_cache[cwd] = workspace
        return workspace

    def _lock_for(self, name: str) -> threading.Lock:
        with self._locks_guard:
            lock = self._locks.get(name)
            if lock is None:
                lock = threading.Lock()
                self._locks[name] = lock
            return lock

    def _is_active(self, book: Mapping[str, Any], settings: Settings) -> bool:
        # Tri-state: an explicit /memagent off wins over auto_enable_projects, so a project can
        # opt out without turning the feature off everywhere.
        mode = book.get("activation")
        if mode == "on":
            return True
        if mode == "off":
            return False
        return settings.auto_enable_projects

    # ------------------------------------------------------------------
    # Hooks
    # ------------------------------------------------------------------

    def on_pre_llm_call(self, *, session_id: str = "", user_message: Any = "", **_kwargs: Any) -> dict | None:
        try:
            return self._recall(session_id or "session", text_of(user_message))
        except Exception:
            logger.warning("memagent: recall failed", exc_info=True)
            return None

    def on_post_llm_call(
        self, *, session_id: str = "", turn_id: str = "", user_message: Any = "",
        assistant_response: Any = "", conversation_history: Any = None, **_kwargs: Any,
    ) -> None:
        try:
            self._schedule_curation(
                session_id or "session",
                turn_id=str(turn_id or ""),
                user_message=text_of(user_message),
                assistant_response=text_of(assistant_response),
                history=list(conversation_history or []),
            )
        except Exception:
            logger.warning("memagent: curation scheduling failed", exc_info=True)

    def on_session_open(self, *, session_id: str = "", **_kwargs: Any) -> None:
        try:
            self._open_session(session_id or "session")
        except Exception:
            logger.warning("memagent: session open failed", exc_info=True)

    # ------------------------------------------------------------------
    # Recall
    # ------------------------------------------------------------------

    def _recall(self, session_id: str, user_message: str) -> dict | None:
        settings = self.settings()
        root, key = self._workspace()
        home = self._home()
        project_path = project_book_path(home, key)
        task_path = session_task_path(home, key, session_id)
        with self._lock_for(f"book:{project_path}"):
            book = store.load_book(project_path, root=str(root))
            if not self._is_active(book, settings):
                return None
            with self._lock_for(f"task:{task_path}"):
                task = store.load_task(task_path, session_id=session_id)
                self._seed_from_previous(task, task_path, home, key, settings)
                task["turn"] = int(task.get("turn") or 0) + 1
                task["updated_at"] = store.now_epoch()
                thoughts = store.task_thoughts(task)
                global_book = self._global_book()
                packet = recall.build_packet(
                    project=key,
                    task=task,
                    thoughts=thoughts,
                    project_entries=book.get("entries") or [],
                    global_entries=(global_book.get("entries") or []) if settings.include_global else [],
                    query=user_message,
                    budget_chars=settings.budget_chars,
                )
                if self._reinforce(book, packet):
                    store.save_book(project_path, book, char_limit=settings.project_char_limit,
                                    limit=settings.max_project_entries)
                store.save_task(task_path, task, max_thoughts=settings.max_thoughts)
        return {"context": packet.text} if packet.text else None

    def _global_book(self) -> dict:
        # Always load the real book: include_global only trims the packet, and a curation pass
        # that promoted entries must never save an empty book over the shared one.
        return store.load_book(global_book_path(self._home()), kind="global")

    def _reinforce(self, book: dict, packet: Packet) -> bool:
        if not packet.project_ids:
            return False
        recall.bump_hits(book.get("entries") or [], packet.project_ids)
        return True

    def _seed_from_previous(
        self, task: dict, task_path: Path, home: Path, key: str, settings: Settings,
    ) -> None:
        if task.get("thoughts") or task.get("carried_from") or int(task.get("turn") or 0) > 0:
            return
        previous = store.load_previous_task(list(sessions_dir(home, key).glob("*.json")), exclude=task_path)
        if previous is None:
            return
        store.carry_over(
            task, previous, now=store.now_epoch(),
            max_hours=settings.carry_over_hours, limit=min(12, settings.max_thoughts),
        )

    # ------------------------------------------------------------------
    # Curation
    # ------------------------------------------------------------------

    def _schedule_curation(
        self, session_id: str, *, turn_id: str, user_message: str, assistant_response: str,
        history: Sequence[Any],
    ) -> None:
        settings = self.settings()
        root, key = self._workspace()
        home = self._home()
        project_path = project_book_path(home, key)
        book = store.load_book(project_path, root=str(root))
        if not self._is_active(book, settings):
            return
        task_path = session_task_path(home, key, session_id)
        with self._lock_for(f"task:{task_path}"):
            task = store.load_task(task_path, session_id=session_id)
            turn = int(task.get("turn") or 0)
            if turn <= 0 or turn % settings.curate_every_turns:
                return
            if len(user_message) + len(assistant_response) < settings.min_turn_chars:
                return
            if turn_id and task.get("last_curated_turn_id") == turn_id:
                return
            # Claim the turn before the worker starts: a duplicate post_llm_call must not re-curate it.
            task["last_curated_turn_id"] = turn_id
            store.save_task(task_path, task, max_thoughts=settings.max_thoughts)
        thread = spawn_context_thread(
            self._curate,
            name=f"memagent-curate-{session_id[-12:] or 'session'}",
            kwargs={
                "session_id": session_id,
                "turn": turn,
                "user_message": user_message,
                "assistant_response": assistant_response,
                "history": history,
            },
        )
        self._threads = [item for item in self._threads if item.is_alive()][-_MAX_TRACKED_THREADS:]
        self._threads.append(thread)
        thread.start()

    def _curate(
        self, *, session_id: str, turn: int, user_message: str, assistant_response: str,
        history: Sequence[Any],
    ) -> None:
        lock = self._lock_for(f"curate:{session_id}")
        if not lock.acquire(blocking=False):
            return  # the previous curation for this conversation is still running
        try:
            self._run_curation(
                session_id=session_id, turn=turn, user_message=user_message,
                assistant_response=assistant_response, history=history,
            )
        except Exception:
            logger.warning("memagent: curation failed", exc_info=True)
        finally:
            lock.release()

    def _run_curation(
        self, *, session_id: str, turn: int, user_message: str, assistant_response: str,
        history: Sequence[Any],
    ) -> None:
        settings = self.settings()
        root, key = self._workspace()
        home = self._home()
        project_path = project_book_path(home, key)
        task_path = session_task_path(home, key, session_id)
        # Snapshot for the prompt, then release every lock for the (slow) sub-agent call so the
        # next turn's recall is never blocked behind it.
        with self._lock_for(f"task:{task_path}"):
            task = store.load_task(task_path, session_id=session_id)
        with self._lock_for(f"book:{project_path}"):
            book = store.load_book(project_path, root=str(root))
        parsed = self._ask_subagent(settings, task, book, user_message, assistant_response, history)
        if not any(parsed.get(key_name) for key_name in ("add", "fold", "flush", "drop", "project", "global")):
            parsed = curator.normalize(curator.fallback_operations(user_message, assistant_response, turn=turn))
        parsed = self._scrub(parsed, settings)
        # Re-read and re-apply under the locks: turns may have arrived while the model was thinking.
        with self._lock_for(f"book:{project_path}"):
            book = store.load_book(project_path, root=str(root))
            global_book = self._global_book()
            now = store.now_epoch()
            with self._lock_for(f"task:{task_path}"):
                task = store.load_task(task_path, session_id=session_id)
                self._apply_curation(
                    settings, book, task, global_book, parsed, key=key, turn=turn, now=now)
                store.save_task(task_path, task, max_thoughts=settings.max_thoughts)
            store.save_book(project_path, book, char_limit=settings.project_char_limit,
                            limit=settings.max_project_entries)
            if parsed.get("global") or turn % settings.distill_every == 0:
                store.save_book(global_book_path(home), global_book,
                                char_limit=settings.global_char_limit, limit=settings.max_global_entries)

    def _ask_subagent(
        self, settings: Settings, task: Mapping[str, Any], book: Mapping[str, Any],
        user_message: str, assistant_response: str, history: Sequence[Any],
    ) -> dict:
        messages = curator.build_messages(
            goal=str(task.get("goal") or ""),
            thoughts=store.task_thoughts(task),
            project_entries=book.get("entries") or [],
            user_message=user_message,
            assistant_response=assistant_response,
            turn_digest=curator.digest_history(history),
        )
        try:
            result = self._ctx.llm.complete(
                messages,
                task="memagent",
                temperature=settings.llm_temperature,
                max_tokens=settings.llm_max_tokens,
            )
        except Exception:
            # Fail-open boundary: an unreachable or misconfigured auxiliary route must not hold up
            # the user's turn; the deterministic fallback below still records the step.
            logger.warning("memagent: sub-agent unavailable; keeping a deterministic thought",
                           exc_info=True)
            return {}
        return curator.normalize(curator.parse_response(getattr(result, "text", "") or ""))

    def _apply_curation(
        self, settings: Settings, book: dict, task: dict, global_book: dict,
        parsed: Mapping[str, Any], *, key: str, turn: int, now: float,
    ) -> None:
        operations = {name: parsed.get(name) for name in ("add", "fold", "flush", "drop")}
        updated, _stats = apply_operations(
            store.task_thoughts(task), operations,
            turn=turn, now=now, max_chars=settings.max_entry_chars,
        )
        task["thoughts"] = [thought.to_dict() for thought in prune(updated, settings.max_thoughts)]
        if parsed.get("goal"):
            task["goal"] = parsed["goal"]
        task["last_curated_turn"] = turn
        project_entries = parsed.get("project") or []
        if project_entries:
            store.add_entries(
                book, project_entries, now=now, max_chars=settings.max_entry_chars,
                source_session=str(task.get("session_id") or ""), limit=settings.max_project_entries,
            )
        global_entries = parsed.get("global") or []
        if global_entries:
            store.promote_explicit(
                book, global_book, global_entries, project_key=key, now=now,
                max_chars=settings.max_entry_chars,
                source_session=str(task.get("session_id") or ""),
                char_limit=settings.global_char_limit, limit=settings.max_global_entries,
            )
        if turn % settings.distill_every == 0:
            store.promote_entries(
                book, global_book, project_key=key, now=now,
                char_limit=settings.global_char_limit, limit=settings.max_global_entries,
                max_promotions=settings.max_promotions_per_turn,
            )

    def _scrub(self, parsed: Mapping[str, Any], settings: Settings) -> dict:
        """Remove credentials before anything is persisted or shown to a future model."""
        if not settings.redact_secrets:
            return dict(parsed)
        cleaned = dict(parsed)
        for group, fields in (("add", ("subproblem", "action", "outcome")),
                              ("fold", ("subproblem", "summary")),
                              ("project", ("text",)), ("global", ("text",))):
            items = []
            for item in parsed.get(group) or []:
                if not isinstance(item, Mapping):
                    continue
                copy = dict(item)
                for field in fields:
                    value = copy.get(field)
                    if value:
                        copy[field] = self._redact(str(value))
                items.append(copy)
            cleaned[group] = items
        return cleaned

    def _redact(self, text: str) -> str:
        try:
            return self._ctx.redact_text(text)
        except Exception:
            # Fail closed: unredacted text must not reach the store if the redactor itself broke.
            logger.warning("memagent: redaction failed; dropping the field instead of storing it",
                           exc_info=True)
            return ""

    def drain(self, timeout: float = 5.0) -> None:
        """Wait for in-flight curation threads (plugin unload, tests)."""
        deadline = time.monotonic() + max(0.0, timeout)
        for thread in list(self._threads):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            thread.join(remaining)
        self._threads = [thread for thread in self._threads if thread.is_alive()]

    # ------------------------------------------------------------------
    # Session continuity
    # ------------------------------------------------------------------

    def _open_session(self, session_id: str) -> None:
        settings = self.settings()
        root, key = self._workspace()
        home = self._home()
        book = store.load_book(project_book_path(home, key), root=str(root))
        if not self._is_active(book, settings) or settings.carry_over_hours <= 0:
            return
        task_path = session_task_path(home, key, session_id)
        with self._lock_for(f"task:{task_path}"):
            if task_path.exists():
                return
            previous = store.load_previous_task(
                list(sessions_dir(home, key).glob("*.json")), exclude=task_path)
            if previous is None:
                return
            task = store.empty_task(session_id, now=store.now_epoch())
            store.carry_over(
                task, previous, now=store.now_epoch(),
                max_hours=settings.carry_over_hours, limit=min(12, settings.max_thoughts),
            )
            store.save_task(task_path, task, max_thoughts=settings.max_thoughts)

    # ------------------------------------------------------------------
    # Command-facing helpers
    # ------------------------------------------------------------------

    def activate(self, enabled: bool) -> str:
        root, key = self._workspace()
        home = self._home()
        path = project_book_path(home, key)
        with self._lock_for(f"book:{path}"):
            book = store.load_book(path, root=str(root))
            book["activation"] = "on" if enabled else "off"
            book["activated_at"] = store.now_epoch() if enabled else 0.0
            store.save_book(path, book, char_limit=self.settings().project_char_limit,
                            limit=self.settings().max_project_entries)
        state = "enabled" if enabled else "disabled"
        tail = (
            "  next:  /memagent status   what it knows so far\n"
            "         /memagent show     the packet the next turn will read\n"
            "         /memagent list     all entries, numbered\n"
            "         /memagent help     every command"
            if enabled else
            "  memory stays on disk; /memagent on brings it back"
        )
        return f"memagent {state} for project {key}\n  root:  {root}\n{tail}"

    def status(self, session_id: str) -> str:
        settings = self.settings()
        root, key = self._workspace()
        home = self._home()
        book = store.load_book(project_book_path(home, key), root=str(root))
        task = store.load_task(session_task_path(home, key, session_id), session_id=session_id)
        global_book = self._global_book()
        total, open_count = store.task_summary(task)
        state = "ACTIVE" if self._is_active(book, settings) else "inactive"
        return "\n".join([
            f"memagent — {state} for project {key}",
            f"  root:      {root}",
            f"  store:     {project_dir(home, key)}",
            f"  sub-agent: {self._model_summary()}",
            f"  task:      {total} thoughts ({open_count} open), turn {task.get('turn', 0)}",
            f"  project:   {len(book.get('entries') or [])} entries",
            f"  shared:    {len(global_book.get('entries') or [])} entries",
            "  next:      /memagent show  (what the next turn reads)",
            "             /memagent list  (entries, numbered; forget <number>)",
        ])

    def list_entries(self, *, shared: bool = False) -> str:
        """Print every entry with the 1-based number ``forget`` and ``show`` refer to."""
        root, key = self._workspace()
        home = self._home()
        if shared:
            book = store.load_book(global_book_path(home), kind="global")
        else:
            book = store.load_book(project_book_path(home, key), root=str(root))
        entries = book.get("entries") or []
        where = "shared" if shared else "project"
        flag = " global" if shared else ""
        if not entries:
            return f"no {where} entries yet; they appear after a few curated turns"
        lines = [f"{len(entries)} {where} entr{'y' if len(entries) == 1 else 'ies'} "
                 f"(delete one with /memagent forget{flag} <number>):"]
        for number, entry in enumerate(entries, start=1):
            text = str(entry.get("text") or "").replace("\n", " ")
            lines.append(
                f"  {number:>2}.  [{entry.get('kind') or 'fact'}] "
                f"hits={entry.get('hits') or 0} conf={float(entry.get('confidence') or 0.0):.2f}  "
                f"{text[:160]}"
            )
        return "\n".join(lines)

    def preview(self, session_id: str, query: str = "") -> str:
        settings = self.settings()
        root, key = self._workspace()
        home = self._home()
        book = store.load_book(project_book_path(home, key), root=str(root))
        task = store.load_task(session_task_path(home, key, session_id), session_id=session_id)
        packet = recall.build_packet(
            project=key, task=task, thoughts=store.task_thoughts(task),
            project_entries=book.get("entries") or [],
            global_entries=(self._global_book().get("entries") or []) if settings.include_global else [],
            query=query or str(task.get("goal") or ""), budget_chars=settings.budget_chars,
            numbered=True,
        )
        if not packet.text:
            return "(no memory to inject yet)"
        footer = ("\n\nNumbers are this project's /memagent list positions; "
                  "delete one with /memagent forget <number>.")
        return packet.text + footer

    def distill(self) -> str:
        root, key = self._workspace()
        home = self._home()
        settings = self.settings()
        path = project_book_path(home, key)
        global_path = global_book_path(home)
        with self._lock_for(f"book:{path}"):
            book = store.load_book(path, root=str(root))
            global_book = store.load_book(global_path, kind="global")
            promoted = store.promote_entries(
                book, global_book, project_key=key, now=store.now_epoch(),
                char_limit=settings.global_char_limit, limit=settings.max_global_entries,
                max_promotions=settings.max_promotions_per_turn * 4,
            )
            store.save_book(path, book, char_limit=settings.project_char_limit,
                            limit=settings.max_project_entries)
            store.save_book(global_path, global_book, char_limit=settings.global_char_limit,
                            limit=settings.max_global_entries)
        if not promoted:
            return ("promoted 0 entries: the shared book only takes entries seen at least twice "
                    "or marked global\n  /memagent list  shows hits for each entry")
        return (f"promoted {promoted} entr{'y' if promoted == 1 else 'ies'} into the shared book\n"
                f"  /memagent list global  shows the numbered shared entries")

    def forget(self, target: str, *, shared: bool = False) -> str:
        """Delete one entry by its ``list`` number, full id, unique id prefix, or unique text fragment."""
        root, key = self._workspace()
        home = self._home()
        settings = self.settings()
        path = global_book_path(home) if shared else project_book_path(home, key)
        where = "shared" if shared else "project"
        flag = " global" if shared else ""
        with self._lock_for(f"book:{path}"):
            if shared:
                book = store.load_book(path, kind="global")
                char_limit, limit = settings.global_char_limit, settings.max_global_entries
            else:
                book = store.load_book(path, root=str(root))
                char_limit, limit = settings.project_char_limit, settings.max_project_entries
            entries = book.get("entries") or []
            wanted = (target or "").strip()
            if wanted.isdigit():
                number = int(wanted)
                if not 1 <= number <= len(entries):
                    return (f"no {where} entry number {number}; "
                            f"/memagent list{flag} shows 1-{len(entries)}")
                matches = [entries[number - 1]]
            else:
                matches = _match_entries(entries, wanted)
            if not matches:
                return (f"no {where} entry matches {target!r}\n"
                        f"  /memagent list{flag} shows the numbered entries")
            if len(matches) > 1:
                positions = {id(entry): index for index, entry in enumerate(entries, start=1)}
                listed = "\n".join(
                    f"  {positions.get(id(entry))}.  {str(entry.get('text') or '')[:80]}"
                    for entry in matches[:8])
                more = f"\n  ... and {len(matches) - 8} more" if len(matches) > 8 else ""
                return (f"{len(matches)} {where} entries match {target!r}; "
                        f"use the number instead:\n{listed}{more}")
            match_id = str(matches[0].get("id") or "")
            book["entries"] = [item for item in entries if item.get("id") != match_id]
            store.save_book(path, book, char_limit=char_limit, limit=limit)
        return f"forgot 1 {where} entry {match_id}\n  /memagent list renumbers the rest"

    def paths(self) -> str:
        settings = self.settings()
        root, key = self._workspace()
        home = self._home()
        return "\n".join([
            f"project root: {root}",
            f"project key:  {key}",
            f"store:        {project_dir(home, key)}",
            f"project book: {project_book_path(home, key)}",
            f"shared book:  {global_book_path(home)}",
            f"budget:       {settings.budget_chars} chars per turn",
            "books are plain JSON; edit or delete entries by hand only while Hermes is idle",
        ])

    def _model_summary(self) -> str:
        try:
            from hermes_cli.config import load_config_readonly

            auxiliary = (load_config_readonly() or {}).get("auxiliary") or {}
            route = auxiliary.get("memagent") or {}
            provider = route.get("provider") or "auto (main model)"
            model = route.get("model") or "-"
            base_url = route.get("base_url") or ""
        except Exception:
            logger.warning("memagent: auxiliary route unreadable", exc_info=True)
            return "auxiliary.memagent (unavailable)"
        suffix = f" @ {base_url}" if base_url else ""
        return f"{provider} / {model}{suffix}"
