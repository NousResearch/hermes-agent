"""Live, tail-able transcripts for delegated subagents.

One append-only log per child under ``<hermes_home>/cache/delegation/live/
<delegation_id>/task-<n>.log``, pre-created with a header at dispatch (so
``tail -f`` attaches immediately). Per-session Docker keeps these paths on the host;
other remote terminal backends may mount ``cache/delegation`` read-only, so
every line written here must be credential-redacted. Never raises into the
agent loop; append mode per write (close() is the flush); 7-day retention.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from agent.redaction.cut import CONTEXT_CHARS, _candidates, clean_cut, hidden_head

logger = logging.getLogger(__name__)

LIVE_RETENTION_DAYS = 7

# Per-line truncation budgets (chars): the .log is a compact operational view;
# the child's SessionDB transcript and summary spill files carry full text.
_ASSISTANT_MAX = 600
_THINKING_MAX = 300
_ARGS_MAX = 220
_RESULT_MAX = 400
_KICKOFF_MAX = 500
# Stream deltas are buffered and flushed as one assistant line when another
# event type arrives (or on completion); capped so a huge reply can't hold memory.
_STREAM_BUFFER_FLUSH_CHARS = 4000
_TIME_FMT = "%Y-%m-%d %H:%M:%S"
_WHITESPACE_RE = re.compile(r"\s+")
# A begin line with key text behind it (16 lowercase letters and slashes are a path). Looked for once the finished
# blocks are masked, so this one has no end line of its own.
_OPEN_KEY_RE = re.compile(
    r"-----BEGIN[A-Z ]*PRIVATE KEY(?: BLOCK)?-----"
    r"(?:\\[nr]|[^A-Za-z]){0,12}(?:(?![a-z/]{16})[A-Za-z0-9+/=]{16}|(?:Version|Comment|Hash|Charset|Proc-Type|DEK-Info): ).*")
_WITHHELD = "[line withheld: redaction unavailable]"
# When no cut of a whole buffer is clean, how much of its end is looked at alone for one, and how far from the end.
_BUFFER_END_CHARS, _BUFFER_END_MARGIN = 8000, 1000


def show_transcript_paths() -> bool:
    """Keep host logs for recovery even when the parent's terminal cannot read them."""
    from terminal_backends.terminal_scope import TerminalPolicyUnavailable  # health: allow PLC0415 -- avoid loading terminal backends for host log maintenance
    from terminal_backends.credential_files import to_agent_visible_cache_path  # health: allow PLC0415 -- avoid loading terminal backends for host log maintenance

    try:
        return to_agent_visible_cache_path(str(live_transcript_root())) is not None
    except TerminalPolicyUnavailable:
        return False


def live_transcript_root(home: Optional[Path] = None) -> Path:
    """Root directory for live transcripts (profile-safe, never ~/.hermes).

    Pass ``home`` when the caller holds stable parent-owned profile state
    (e.g. the parent agent's SessionDB path). Ambient ``get_hermes_home()``
    consults a ContextVar that raw ``threading.Thread`` boundaries drop, so
    in a multi-profile process an ambient resolve can land transcripts under
    whatever profile the process-wide ``HERMES_HOME`` names at that moment
    (#91996).
    """
    from hermes_constants import get_hermes_dir
    return get_hermes_dir("cache/delegation", "delegation_cache", home=home) / "live"


@contextmanager
def _best_effort(what: str):
    """Swallow and debug-log any failure: nothing here may reach the agent loop."""
    try:
        yield
    except Exception as exc:
        logger.debug("Live transcript %s failed: %s", what, exc)


def _one_line(text: Any, limit: int) -> str:
    """Collapse to a single line and truncate with an elided-chars note."""
    s = " ".join(str(text or "").split())
    if len(s) > limit:
        limit = clean_cut(s, limit, _redact, keep="head")  # the caller hides the line's secrets
        s = s[:limit] + f" …(+{len(s) - limit} chars)"
    return s


def _redact(text: str) -> str:
    """Mask credentials (``force=True``: safety boundary, even when the global
    toggle is off); if the redactor is unavailable, withhold rather than leak."""
    if not text:
        return text
    try:
        from agent.redact import redact_sensitive_text
        return redact_sensitive_text(text, force=True) or ""
    except Exception:  # pragma: no cover - core module; never leak on failure
        return _WITHHELD


def _hide_keys(text: str) -> str:
    """Mask the private key blocks of one-line *text*; one without its end line is masked up to the end of the text."""
    try:
        from agent.redact import _redact_private_key_blocks  # health: allow PLC0415 -- same late import as _redact
        return _OPEN_KEY_RE.sub("[REDACTED PRIVATE KEY]", _redact_private_key_blocks(text))
    except Exception:  # health: allow BLE001 -- as in _redact: withhold, and let the buffer drain
        return _WITHHELD


def _clean_split(text: str, at: int, before: str = "") -> int:
    """The cut nearest to *at*, in front of it if there is one, that no secret spans; 0 when there is none.
    ``clean_cut`` vouches for the side it keeps only. Both sides are written here, so masking them apart has to
    give what masking them together gives. Each is masked with *before* in front of it."""
    def masked(part: str) -> str:
        return _redact(before + _hide_keys(part)).removeprefix(before)

    whole = masked(text)
    for keep in ("head", "tail"):
        for cut in _candidates(text, at, 0, len(text), keep):
            if masked(text[:cut]) + masked(text[cut:]) == whole:
                return cut
    return 0


def _split_at(text: str, goes_on: bool) -> int:
    """Where to end the first line of *text*: at the cap, else in front of the secret there, else behind it."""
    if len(text) <= _STREAM_BUFFER_FLUSH_CHARS:
        return len(text)
    cut = _clean_split(text, _STREAM_BUFFER_FLUSH_CHARS)
    if cut or not goes_on:
        return cut or len(text)
    # What stands far apart can spoil every cut: a URL turns the masking of lowercase settings off for the whole text,
    # and a key without an end line masks all that follows it. The end of the buffer is no safe place either, a secret
    # may still be coming in there: end in front of the last key, else at a cut near the end that is clean.
    if (begin := text.rfind("-----BEGIN")) > 0:
        return begin
    # The whole buffer is tried first, a value can stand far behind the header that names it. A header that starts a
    # line masks all of it, so the text is read as the middle of one: else no cut behind the header's value is clean.
    for size in (len(text), _BUFFER_END_CHARS):
        if cut := _clean_split(text[-size:], size - _BUFFER_END_MARGIN, before="| "):
            return len(text) - size + cut
    return text.rstrip().rfind(" ") + 1 or len(text)


def _joined(*parts: str) -> str:
    return " ".join(filter(None, parts))


def _dump_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


class LiveTranscriptWriter:
    """Append-only event log for ONE subagent task. Best-effort: the first write
    failure flips ``_ok`` off and later calls become debug-logged no-ops."""

    def __init__(self, delegation_id: str, task_index: int, goal: str,
                 context: Optional[str] = None, root: Optional[Path] = None):
        self.delegation_id = delegation_id
        self.task_index = task_index
        self._ok = False
        self._lock = threading.Lock()
        # Held across a whole append or flush: an interrupted batch finalizes the log while the child still streams.
        self._stream_lock = threading.Lock()
        self._stream_buf: list[str] = []
        self._stream_len = 0
        self._stream_closed = False
        self.path: Optional[Path] = None
        with _best_effort(f"init ({delegation_id} task {task_index})"):
            goal_line = _one_line(goal, _KICKOFF_MAX)
            d = (root if root is not None else live_transcript_root()) / delegation_id
            d.mkdir(parents=True, exist_ok=True)
            path = d / f"task-{task_index}.log"
            path.write_text(
                "=== Hermes subagent live transcript ===\n"
                f"delegation: {delegation_id}   task: {task_index}\n"
                f"goal: {_redact(goal_line)}\n"  # header bypasses event(), so redact here too
                f"started: {time.strftime(_TIME_FMT)}\n"
                f"(append-only; streams while the subagent runs{' — tail -f me' if show_transcript_paths() else ''})\n"
                + "=" * 40 + "\n", encoding="utf-8")
            self.path, self._ok = path, True
            self.event("user", "kickoff: " + goal_line
                       + (f" | context: {_one_line(context, _KICKOFF_MAX)}" if context else ""))

    def event(self, role: str, text: str) -> None:
        """Append one ``HH:MM:SS role | text`` line. Single choke point: every typed
        helper funnels through here so one redaction covers everything."""
        if not self._ok or self.path is None:
            return
        line = f"{time.strftime('%H:%M:%S')} {role:<9}| {_redact(text)}\n"
        try:
            with self._lock, open(self.path, "a", encoding="utf-8") as fh:
                fh.write(line)
        except Exception as exc:
            self._ok = False
            logger.debug("Live transcript write failed (%s): %s", self.path, exc)

    def _line(self, role: str, text: str, limit: int) -> None:
        if t := _one_line(text, limit):
            self.event(role, t)

    def assistant_text(self, text: str) -> None:
        self._line("assistant", text, _ASSISTANT_MAX)

    def thinking(self, text: str) -> None:
        self._line("think", text, _THINKING_MAX)

    def tool_start(self, name: str, args_preview: Any = None) -> None:
        self.flush_stream()
        self.event("tool", f"-> {name or '?'}({_one_line(args_preview, _ARGS_MAX)})")

    def tool_result(self, name: str, result: Any = None,
                    duration: Any = None, is_error: bool = False) -> None:
        status = "ERROR" if is_error else "ok"
        try:
            dur = "" if duration is None else f" {float(duration):.1f}s"
        except (TypeError, ValueError):
            dur = ""
        self.event("result", f"{name or '?'} {status}{dur}: {_one_line(result, _RESULT_MAX)}")

    def marker(self, text: str, *, last: bool = False) -> None:
        """Lifecycle marker: start / final / error / interrupt / budget. *last*: no reply text is taken after it."""
        self.flush_stream(last=last)
        self.event("final", _one_line(text, _ASSISTANT_MAX))

    def add_stream_delta(self, delta: str) -> None:
        """Buffer streamed assistant reply text; flushed as one line."""
        if not delta or not self._ok:
            return
        with self._stream_lock:
            if self._stream_closed:
                return
            self._stream_buf.append(delta)
            self._stream_len += len(delta)
            # Text past the cap stays buffered, so a secret at the cut is seen whole before either half is written.
            if self._stream_len >= _STREAM_BUFFER_FLUSH_CHARS + CONTEXT_CHARS:
                self._write_stream(keep=_STREAM_BUFFER_FLUSH_CHARS + CONTEXT_CHARS - 1)

    def flush_stream(self, *, last: bool = False) -> None:
        with self._stream_lock:
            # An abandoned child can stream on: the rest of a secret would come without the start that gives it away.
            self._stream_closed = self._stream_closed or last
            self._write_stream(keep=0)

    def _write_stream(self, keep: int) -> None:
        """Write buffered reply text, one line per cap, until at most *keep* chars are left. A cut that would go
        through a secret moves in front of it, or behind it when the secret starts the text.
        The caller holds ``_stream_lock``."""
        # Cut the text as it is masked later, on one line: a header's value can stand on the line below its name.
        text = _WHITESPACE_RE.sub(" ", "".join(self._stream_buf))
        while len(text) > keep:
            cut = _split_at(text[:_STREAM_BUFFER_FLUSH_CHARS + CONTEXT_CHARS], goes_on=keep > 0)
            self.assistant_text(_hide_keys(text[:cut]))
            text = text[cut:]
        self._stream_buf, self._stream_len = [text] if text else [], len(text)

    def _on_complete(self, tool_name, preview, args, kwargs):
        dur = kwargs.get("duration_seconds")
        summary = kwargs.get("summary") or preview
        self.marker(_joined(
            f"status={kwargs.get('status', '?')}",
            f"duration={dur}s" if dur is not None else "",
            f"summary: {_one_line(summary, _RESULT_MAX)}" if summary else ""),
            last="subagent_id" not in kwargs)  # with an id it is one of the child's own subagents that ended

    # Event demux (the tool_progress_callback surface): handler(self, tool_name, preview, args, kwargs).
    _OBSERVERS = {
        "tool.started": lambda s, n, p, a, kw: s.tool_start(str(n or ""), p if p else a),
        "tool.completed": lambda s, n, p, a, kw: s.tool_result(
            str(n or ""), result=kw.get("result"), duration=kw.get("duration"),
            is_error=bool(kw.get("is_error"))),
        # Fired as cb("_thinking", <text>) — text rides in the tool_name slot.
        "_thinking": lambda s, n, p, a, kw: s.thinking(str(n or p or "")),
        # cb("reasoning.available", "_thinking", <text>, None)
        "reasoning.available": lambda s, n, p, a, kw: s.thinking(str(p or "")),
        "subagent.text": lambda s, n, p, a, kw: s.add_stream_delta(str(p or "")),
        "subagent.start": lambda s, n, p, a, kw: s.event("start", _one_line(p, _KICKOFF_MAX)),
        "subagent.complete": _on_complete}

    def observe(self, event_type: Any, tool_name: Any = None, preview: Any = None,
                args: Any = None, **kwargs: Any) -> None:
        """Map a child tool_progress_callback event onto transcript lines.
        Unknown events are ignored. Never raises (event() swallows I/O)."""
        handler = self._OBSERVERS.get(str(event_type or ""))
        if handler is not None:
            handler(self, tool_name, preview, args, kwargs)

    def finalize(self, entry: dict[str, Any]) -> None:
        """Terminal marker with exit-reason detail subagent.complete lacks."""
        exit_reason = entry.get("exit_reason")
        self.marker(_joined(
            f"end status={entry.get('status', '?')}",
            f"exit_reason={exit_reason}" if exit_reason else "",
            "(iteration budget exhausted)" if exit_reason == "max_iterations" else "",
            f"error: {_one_line(entry['error'], _RESULT_MAX)}" if entry.get("error") else ""), last=True)


def wrap_progress_callback(inner_cb, writer: LiveTranscriptWriter):
    """Wrap a child's tool_progress_callback (may be None) so events also land in
    the log; writer failures never propagate. Preserves the ``_flush`` contract."""

    def _cb(event_type, tool_name=None, preview=None, args=None, **kwargs):
        with _best_effort("observe"):
            writer.observe(event_type, tool_name, preview, args, **kwargs)
        if inner_cb is not None:
            inner_cb(event_type, tool_name, preview, args, **kwargs)

    def _flush():
        with _best_effort("flush"):
            writer.flush_stream()
        if callable(getattr(inner_cb, "_flush", None)):
            inner_cb._flush()

    _cb._flush = _flush
    return _cb


def create_live_transcripts(
    task_list: list[dict[str, Any]], context: Optional[str] = None,
    delegation_id: Optional[str] = None, model: Optional[str] = None,
    provider: Optional[str] = None,
    home: Optional[Path] = None,
) -> tuple[Optional[str], list[Optional[LiveTranscriptWriter]], list[str]]:
    """One pre-headered writer per task + a manifest.json; prunes stale dirs.
    Returns ``(delegation_id, writers, paths)``; on any top-level failure
    ``(None, [None]*n, [])`` so delegation proceeds untouched.

    ``home`` pins every transcript and the manifest to one explicit profile
    home instead of an ambient resolve that raw thread boundaries can strip
    of its ContextVar override (#91996). Retention pruning runs against the
    same resolved root, so pinned homes clean their own stale dirs.
    """
    n = len(task_list)
    prune_stale_live_dirs(root=live_transcript_root(home))  # best-effort; never raises
    with _best_effort("creation"):
        # Same id shape as async_delegation's so the dir name matches the handle.
        deleg_id = delegation_id or f"deleg_{uuid.uuid4().hex[:8]}"
        root = live_transcript_root(home)
        try:
            (root / deleg_id).mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            # The ID stays for the admission check; the files stay with the call that created them.
            return deleg_id, [None] * n, []
        made = [LiveTranscriptWriter(deleg_id, i, str(t.get("goal", "")),
                                     context=t.get("context") or context, root=root)
                for i, t in enumerate(task_list)]
        writers: list[Optional[LiveTranscriptWriter]] = [w if w.path is not None else None for w in made]
        paths: list[str] = [str(w.path) for w in made if w.path is not None]
        if not paths:
            return None, [None] * n, []
        _write_manifest(deleg_id, task_list, paths, model=model, provider=provider, home=home)
        return deleg_id, writers, paths
    return None, [None] * n, []


def _manifest_path(delegation_id: str, home: Optional[Path] = None) -> Path:
    return live_transcript_root(home) / delegation_id / "manifest.json"


def _write_manifest(delegation_id: str, task_list: list[dict[str, Any]],
                    paths: list[str], model: Optional[str] = None,
                    provider: Optional[str] = None, home: Optional[Path] = None) -> None:
    with _best_effort("manifest write"):
        _dump_json(_manifest_path(delegation_id, home), {
            "delegation_id": delegation_id, "started": time.strftime(_TIME_FMT),
            "task_count": len(task_list), "model": model, "provider": provider,
            "tasks": [{
                "index": i,
                # Same mounted dir as the .log files, so the goal needs the same redaction.
                "goal": hidden_head(str(t.get("goal", "")), 500, _redact),
                "log": paths[i] if i < len(paths) else None,
                "status": "running"} for i, t in enumerate(task_list)]})


def update_manifest_statuses(delegation_id: Optional[str],
                             results: list[dict[str, Any]],
                             home: Optional[Path] = None, *, completed: bool = True) -> None:
    """Best-effort per-task status update once the batch has aggregated (``completed=False``: tasks settled
    before the batch ran, e.g. ones their backend refused, while the rest still run)."""
    if not delegation_id:
        return
    with _best_effort("manifest update"):
        mp = _manifest_path(delegation_id, home)
        manifest = json.loads(mp.read_text(encoding="utf-8-sig"))
        by_index = {r.get("task_index"): r for r in results if isinstance(r, dict)}
        for task in manifest.get("tasks", []):
            r = by_index.get(task.get("index"))
            if r is not None:
                task["status"] = r.get("status", task.get("status"))
                if r.get("exit_reason"):
                    task["exit_reason"] = r["exit_reason"]
                if r.get("model"):
                    task["model"] = r["model"]
        # The dispatch-time model is only the delegation.model override (None when children inherit the parent's).
        if not manifest.get("model"):
            manifest["model"] = next((t["model"] for t in manifest.get("tasks", []) if t.get("model")), None)
        if completed:
            manifest["completed"] = time.strftime(_TIME_FMT)
        _dump_json(mp, manifest)


def prune_stale_live_dirs(max_age_days: int = LIVE_RETENTION_DAYS, root: Optional[Path] = None) -> int:
    """Remove live/<delegation_id> dirs older than the retention window. Best-effort.

    ``root`` defaults to the ambient resolve; callers that pin transcripts to an
    explicit home pass the same root so the prune sweeps where the writes actually
    land (stale dirs under other profiles' roots stay those profiles' business).
    """
    removed = 0
    with _best_effort("pruning"):
        root_dir = root if root is not None else live_transcript_root()
        if not root_dir.is_dir():
            return 0
        cutoff = time.time() - max_age_days * 86400
        for child in root_dir.iterdir():
            try:
                if child.is_dir() and child.stat().st_mtime < cutoff:
                    shutil.rmtree(child, ignore_errors=True)
                    removed += 1
            except OSError:
                continue
    return removed
