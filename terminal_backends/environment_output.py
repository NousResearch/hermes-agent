"""Process-handle plumbing for ``terminal_backends.environment``.

Bounded output capture (head/tail window + disk spill), the ``ProcessHandle``
duck type, the SDK adapter ``_ThreadedProcessHandle``, stdin piping, and the
stdout drain thread used by ``BaseEnvironment._wait_for_process``.
"""

import codecs
import os
import re
import secrets
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Callable

from agent.redaction.cut import CONTEXT_CHARS, LONG_RUN_CHARS, SPILL_CAP_NOTICE, Hide, hidden_near, join_cut, seal
from agent.redaction.exact_stream import ExactValueStreamScrubber
from agent.terminal_env_provider import ProcessHandle
from hermes_constants import get_hermes_home
from terminal_backends.environment_session_env import _cwd_fallback_path
from terminal_backends.fd_wait import open_fd_waiter
from tools.results import head_tail_split, terminal_output_limit, truncation_notice
from hermes_cli._subprocess_compat import windows_hide_flags
from utils import unlink_files_older_than

# Sentinel capacity for full-fidelity capture: large enough that the collector
# never evicts, so bounded and unbounded modes share one code path.
_UNBOUNDED_CAPTURE_CHARS = 2**63 - 1

_SPILL_MAX_AGE_S = 7 * 86400


@dataclass(frozen=True)
class RawTextWatch:
    """Messages looked for line by line in the raw stream before masking. *pattern* is searched in
    whole lines only (``^`` anchors at a real line start); every match holds one of *cues* in lower,
    upper or capitalized case, so a line without one is skipped unsearched."""
    pattern: re.Pattern[str]
    cues: tuple[str, ...]


@dataclass(frozen=True)
class OutputCut:
    """Where ``render`` left out the middle of an output, with the text next to both cuts: a secret can only be
    hidden by a reader who knows the command, and by then its other part is gone."""
    notice: str
    omitted: int
    total: int
    head_chars: int
    after_head: str
    before_tail: str
    after_spill: str = ""  # what followed the saved file's cap; never in the file

    def sealed(self, output: str, hide: Hide, *, more_follows: bool = False) -> str:
        """*output* without the part of a secret either cut went through, and the notice counting it. When
        *more_follows* its end stays as printed: masking half a secret there would leave the other half readable."""
        at = output.find(self.notice, max(0, self.head_chars - len(self.notice)))
        if at < 0:
            return output
        head, tail = output[:at], output[at + len(self.notice):]
        if not (hidden_near(head + self.after_head, len(head), hide)
                or hidden_near(self.before_tail + tail, len(self.before_tail), hide)):
            return output
        shown_head = seal("", head, self.after_head, hide)
        shown_tail = seal(self.before_tail, tail, "", hide)
        dropped = len(head) - len(shown_head) + len(tail) - len(shown_tail)
        notice = truncation_notice(self.omitted + dropped, self.total)
        if more_follows:
            return join_cut(shown_head, notice, "", True, hide) + shown_tail
        return join_cut(shown_head, notice, shown_tail, True, hide)


class _BoundedOutputCollector:
    """Retain a bounded 40/60 head-tail window of streamed text. When ``spill_path`` is set,
    the FULL stream is also teed to that file once eviction begins (up to ``_SPILL_CAP_CHARS``)
    so a truncated foreground result is recoverable without re-running."""

    # Hard ceiling on spill file size; protects disk from runaway output.
    _SPILL_CAP_CHARS = 5_000_000

    # Longest control line held back (a path); past it the prefix is plain output.
    _CONTROL_SCAN_CHARS = 4096

    # The drain stopped while a process the command left running still held the pipe.
    pipe_held = False

    def __init__(self, max_chars: int, spill_path: Path | None = None, control_marker: str = "",
                 scrubber: ExactValueStreamScrubber | None = None, trailing_markers: tuple[str, ...] = (),
                 watch: RawTextWatch | None = None):
        self.max_chars = max(1, int(max_chars))
        # The window and ``render`` cut raw text; a cut through a registered secret would leave a
        # fragment the result-time exact scrub no longer matches, so values are masked on the way in.
        self._scrubber = scrubber
        # What reads the masked text must not read data the shell printed: the closing
        # ``\n<marker>value<marker>\n`` lines (cwd, pipeline status; a 4-char password can sit in a
        # path) are held raw and cut out into ``control_lines`` (marker -> value), never stored where
        # the window could cut them, and the *watch* matches (sudo's own diagnostics, whose words a
        # password can be) are looked for in the raw text, into ``seen``.
        self._openers = tuple("\n" + marker for marker in trailing_markers if marker) if scrubber else ()
        self._trail = ""
        self._watch = watch if scrubber else None
        self._watch_cues = tuple(case(cue) for cue in watch.cues
                                 for case in (str.lower, str.upper, str.capitalize)) if self._watch else ()
        # The raw line still open at the end of the last chunk; None while skipping a line too long to search.
        self._watch_line: str | None = ""
        # match -> [first, last] start offset in the stored (masked) text, so ``seen`` counts only the
        # hits inside the head/tail window the model is shown, as a check on the rendered text would.
        self._watch_hits: dict[str, list[int]] = {}
        self._raw_chars = 0
        self._fed_chars = 0
        self.seen: set[str] = set()
        self.control_lines: dict[str, str | None] = {}
        # The ``\n<marker>value<marker>\n`` line the wrapper prints before the command runs (so it
        # leads the stream) is cut out here, before the head/tail window can truncate it.
        self._control_marker = control_marker
        self._pending: str | None = "" if control_marker else None
        self.control_value: str | None = None
        self._head_limit = int(self.max_chars * 0.4)
        self._tail_limit = self.max_chars - self._head_limit
        self._head: list[str] = []
        self._tail: deque[str] = deque()
        self._head_chars = 0
        self._tail_chars = 0
        # What the window left out right after the head and right before the tail, for ``cut``.
        self._after_head = ""
        self._before_tail: deque[str] = deque()
        self._before_tail_chars = 0
        self.cut: OutputCut | None = None
        self._total_chars = 0
        self._lock = threading.Lock()
        self._spill_path = spill_path
        self._spill_fh: IO[str] | None = None
        self._spill_chars = 0
        self._spill_capped = False
        self._after_spill: str | None = None  # collected once the cap is reached, for ``cut``
        # Held-back chunk suffix (a value prefix split at a chunk boundary); scrubbed with
        # the next chunk or on close.
        self._spill_pending = ""

    def _maybe_spill(self, text: str) -> None:
        """Tee ``text`` to the spill file (opened lazily on first overflow)."""
        if self._after_spill is not None and (missing := CONTEXT_CHARS - len(self._after_spill)) > 0:
            self._after_spill += text[:missing]
        if self._spill_path is None or self._spill_capped:
            return
        # The spill file keeps the full (pre-redaction) terminal output on disk -> scrub
        # while writing. The spill is a STREAM of several pieces (backfill when opening, one
        # per chunk after); a credential value can be split at any of these boundaries (the
        # pipe drain reads in 4096-byte pieces). So the held-back suffix of the previous
        # piece travels along and the new chunk is joined to the backfill.
        data = self._spill_pending + text
        self._spill_pending = ""
        try:
            if self._spill_fh is None:
                from utils.spill_safety import ensure_spill_dir, open_exclusive
                # Raw pre-redaction output: private perms + symlink-refusing
                # exclusive create (a planted link must fail, never redirect).
                ensure_spill_dir(self._spill_path.parent, private=True)
                self._spill_fh = open_exclusive(self._spill_path, private=True, errors="replace")
                # Backfill what's retained so the file holds the stream from byte 0.
                # The backfill is the START of the stream: it is scrubbed together with the
                # triggering chunk (otherwise the file carries a credential value from line 1
                # on, and a value on the backfill/chunk boundary would stay unrecognised).
                backlog = "".join(self._head) + "".join(self._tail)
                data = backlog + data
                self._spill_chars = 0
            try:
                from agent.credential_values import redact_credential_values as _redact_values
                data = _redact_values(data)
            except Exception:
                pass
            # Hold back an incomplete value prefix at the end: the next chunk (or
            # ``close_spill``) brings the rest and both are scrubbed together.
            try:
                from agent.credential_values import hold_suffix_length as _hold_suffix
                if not data.endswith("\n"):
                    hold = _hold_suffix(data)
                    if hold:
                        self._spill_pending = data[len(data) - hold:]
                        data = data[:len(data) - hold]
            except Exception:
                pass
            budget = self._SPILL_CAP_CHARS - self._spill_chars
            if budget <= 0 or len(data) > budget:
                budget = max(0, budget)
                self._spill_fh.write(data[:budget])
                self._spill_fh.write(SPILL_CAP_NOTICE)
                self._spill_capped = True
                self._after_spill = text[budget:budget + CONTEXT_CHARS]
            else:
                self._spill_fh.write(data)
            self._spill_chars += len(data)
        except OSError:
            # Disk trouble must never break command execution.
            self._spill_capped = True

    def close_spill(self) -> str | None:
        """Close the spill file and return its path if it was used."""
        with self._lock:
            if self._spill_fh is None:
                return None
            # Flush the held-back chunk suffix — otherwise the last piece is missing from
            # the spill (or a value prefix stays open).
            pending, self._spill_pending = self._spill_pending, ""
            if pending:
                try:
                    from agent.credential_values import redact_credential_values as _redact_values
                    pending = _redact_values(pending)
                except Exception:
                    pass
                try:
                    if self._spill_chars < self._SPILL_CAP_CHARS:
                        self._spill_fh.write(pending)
                        self._spill_chars += len(pending)
                except OSError:
                    pass
            try:
                self._spill_fh.close()
            except OSError:
                # A failed close can lose buffered tail bytes, so the file is
                # no longer guaranteed to hold the complete stream (#109757).
                self._spill_capped = True
            self._spill_fh = None
            return str(self._spill_path)

    @property
    def spill_capped(self) -> bool:
        """Whether the spill file is only a prefix of the stream (cap hit or I/O failure)."""
        with self._lock:
            return self._spill_capped

    @property
    def buffered_chars(self) -> int:
        with self._lock:
            return self._head_chars + self._tail_chars

    @property
    def total_chars(self) -> int:
        with self._lock:
            return self._total_chars

    def _take_control_line(self, final: bool) -> bool:
        """Cut a leading control line out of the held-back prefix; True once it may be released."""
        pending, opener = self._pending or "", "\n" + self._control_marker
        if not pending.startswith(opener):
            return final or not opener.startswith(pending)
        line_end = pending.find("\n", len(opener))
        if line_end == -1:
            return final or len(pending) > self._CONTROL_SCAN_CHARS
        self.control_value = _cwd_fallback_path(pending[1:line_end], self._control_marker)
        if self.control_value is None:
            return True
        self._pending = pending[line_end + 1:]
        return True

    def _release_pending(self, final: bool) -> None:
        if self._pending is not None and self._take_control_line(final):
            held, self._pending = self._pending, None
            self._append_locked(held)

    def append(self, text: str) -> None:
        if not text:
            return
        with self._lock:
            if self._pending is not None:
                self._pending += text
                self._release_pending(final=False)
                return
            self._append_locked(text)

    def _append_locked(self, text: str) -> None:
        if self._scrubber is None or not text:
            self._store_locked(text)
            return
        if self._watch:
            self._watch_raw(text, final=False)
        raw = self._trail + text
        cut = self._trailer_start(raw)
        self._trail = raw[cut:]
        if cut:
            self._fed_chars += cut
            self._store_locked(self._scrubber.feed(raw[:cut]))

    # Longest open line kept for the watch; sudo's own lines are far shorter.
    _WATCH_LINE_CHARS = 4096

    def _watch_raw(self, text: str, *, final: bool) -> None:
        """Search the lines *text* completes (all of it when *final*) for the watch pattern."""
        start = self._raw_chars - len(self._watch_line or "")
        self._raw_chars += len(text)
        if self._watch_line is None:  # inside a line too long to search: resume after its end
            skip = text.find("\n") + 1
            if not skip:
                return
            self._watch_line, text, start = "", text[skip:], start + skip
        window = self._watch_line + text
        end = len(window) if final else window.rfind("\n") + 1
        rest = window[end:]
        self._watch_line = rest if len(rest) <= self._WATCH_LINE_CHARS else None
        # Search only lines carrying a cue, so a verbose stream stays at memchr speed.
        lines = window[:end]
        if not any(cue in lines for cue in self._watch_cues):
            return
        # Raw text up to what the scrubber still holds is stored; masks only change lengths behind it.
        stored = start + self._total_chars - (self._fed_chars - len(self._scrubber.held_back()))
        for match in self._watch.pattern.finditer(lines):
            at = stored + match.start()
            hit = self._watch_hits.setdefault(match.group(), [at, at])
            hit[0], hit[1] = min(hit[0], at), max(hit[1], at)

    def _settle_seen(self, head_end: int, tail_start: int) -> None:
        """Keep the watch hits wholly inside stored ``[0, head_end)`` or ``[tail_start, total)``."""
        self.seen = {phrase for phrase, (first, last) in self._watch_hits.items()
                     if first + len(phrase) <= head_end or last >= tail_start}

    def _next_opener(self, text: str, start: int) -> int:
        found = [at for opener in self._openers if (at := text.find(opener, start)) != -1]
        return min(found, default=-1)

    def _trailer_start(self, raw: str) -> int:
        """Where the closing control lines may begin in *raw*: an opener (past the bound, it was the
        command's own output), else the longest end that is a proper prefix of one."""
        if not self._openers:
            return len(raw)
        bound = 2 * (self._CONTROL_SCAN_CHARS + 2 * max(map(len, self._openers)))
        start = self._next_opener(raw, 0)
        while start != -1 and len(raw) - start > bound:
            start = self._next_opener(raw, start + 1)
        if start != -1:
            return start
        held = 0
        for opener in self._openers:
            tail = raw[-(len(opener) - 1):]
            at = tail.find("\n")
            while at != -1 and not opener.startswith(tail[at:]):
                at = tail.find("\n", at + 1)
            held = max(held, len(tail) - at if at != -1 else 0)
        return len(raw) - held

    def _release_trail(self) -> None:
        """The stream ended: cut each marker's control line out of the held text, then scrub the
        rest. As ``_split_cwd_marker`` reads the output, only a marker's last line counts, and only a
        whole ``\\n<marker>value<marker>`` line: any other marker text is the command's own output."""
        segments, self._trail = [self._trail], ""
        for opener in self._openers:
            segments = self._cut_control_line(segments, opener)
        for at, segment in enumerate(segments):
            self._store_locked(self._scrubber.feed(segment) + (self._scrubber.flush() if at < len(segments) - 1 else ""))

    def _cut_control_line(self, segments: list[str], opener: str) -> list[str]:
        marker = opener[1:]
        for index in range(len(segments) - 1, -1, -1):
            text = segments[index]
            at = text.rfind(opener)
            while at != -1:
                line_end = text.find("\n", at + len(opener))
                line = text[at + len(opener):line_end if line_end != -1 else len(text)]
                if line.find(marker) == len(line) - len(marker) >= 0:
                    self.control_lines[marker] = line[:-len(marker)] or None  # a directory name may end in a space
                    after = text[line_end + 1:] if line_end != -1 else ""
                    return [*segments[:index], text[:at], after, *segments[index + 1:]]
                at = text.rfind(opener, 0, at)
        return segments

    def _store_locked(self, text: str) -> None:
        if not text:
            return
        text_len = len(text)
        # Spill tee activates at the first overflow, then mirrors every chunk.
        if self._spill_path is not None and (
            self._spill_fh is not None or self._total_chars + text_len > self.max_chars):
            self._maybe_spill(text)
        self._total_chars += text_len
        start = 0

        if self._head_chars < self._head_limit:
            take = min(self._head_limit - self._head_chars, text_len)
            if take:
                self._head.append(text[:take])
                self._head_chars += take
                start = take

        remaining = text_len - start
        if remaining <= 0 or self._tail_limit <= 0:
            return
        if (missing := CONTEXT_CHARS - len(self._after_head)) > 0:
            self._after_head += text[start:start + missing]
        if remaining >= self._tail_limit:
            for piece in (*self._tail, text[start:-self._tail_limit]):
                self._evict(piece)
            self._tail.clear()
            self._tail.append(text[-self._tail_limit :])
            self._tail_chars = self._tail_limit
            return

        chunk = text[start:]
        self._tail.append(chunk)
        self._tail_chars += len(chunk)
        while (excess := self._tail_chars - self._tail_limit) > 0:
            first = self._tail[0]
            if len(first) <= excess:
                self._evict(self._tail.popleft())
                self._tail_chars -= len(first)
            else:
                self._evict(first[:excess])
                self._tail[0] = first[excess:]
                self._tail_chars -= excess

    def _evict(self, text: str) -> None:
        """Remember the end of what the tail window dropped."""
        limit = CONTEXT_CHARS + LONG_RUN_CHARS
        if text := text[-limit:]:
            self._before_tail.append(text)
            self._before_tail_chars += len(text)
        while self._before_tail and self._before_tail_chars - len(self._before_tail[0]) >= limit:
            self._before_tail_chars -= len(self._before_tail.popleft())

    def render(self, *, suffix: str = "", final: bool = True) -> str:
        """Render within ``max_chars``, preserving a required status suffix. ``final=False`` (a
        snapshot of a stream that goes on) leaves a partial secret prefix held back, so a value
        that completes in a later chunk is still masked whole."""
        with self._lock:
            self._release_pending(final=True)
            if self._scrubber is not None and final:
                if self._watch and self._watch_line:
                    self._watch_raw("", final=True)
                self._release_trail()
                self._store_locked(self._scrubber.flush())
            if len(suffix) >= self.max_chars:
                if final:
                    self._settle_seen(0, self._total_chars + 1)
                return suffix[-self.max_chars :]

            head = "".join(self._head)
            tail = "".join(self._tail)
            available = self.max_chars - len(suffix)
            if self._total_chars <= available:
                if final:
                    self._settle_seen(self._total_chars, 0)
                return head + tail + suffix

            # The notice length depends on the omitted count, which depends on
            # the notice length; iterate to a fixed point (converges quickly).
            notice = ""
            for _ in range(4):
                omitted = max(0, self._total_chars - max(0, available - len(notice)))
                updated = truncation_notice(omitted, self._total_chars)
                if updated == notice:
                    break
                notice = updated

            content_budget = max(0, available - len(notice))
            head_chars, tail_chars = head_tail_split(content_budget)
            rendered_tail = tail[-tail_chars:] if tail_chars else ""
            if final:
                self._settle_seen(head_chars, self._total_chars - len(rendered_tail))
            self.cut = OutputCut(notice, omitted, self._total_chars, head_chars, head[head_chars:] + self._after_head,
                                 "".join(self._before_tail) + tail[:len(tail) - len(rendered_tail)],
                                 self._after_spill or "")
            return head[:head_chars] + notice[:available] + rendered_tail + suffix

    def held_back(self) -> str:
        """The partial secret prefix a ``final=False`` render left out (raw; '' when none)."""
        with self._lock:
            return self._scrubber.held_back() + self._trail if self._scrubber is not None else ""


def _new_output_collector(proc, bounded_capture: bool, control_marker: str = "", *,
                          trailing_markers: tuple[str, ...] = (), watch: RawTextWatch | None = None) -> _BoundedOutputCollector:
    """Build the collector for one ``_wait_for_process`` call. ``bounded_capture`` (foreground
    terminal path only) caps retention at ``terminal_output_limit()`` and tees overflow to a
    spill file under ``$HERMES_HOME/cache/terminal-output`` (created only on actual overflow;
    spills older than 7 days are pruned opportunistically). Otherwise the collector is
    effectively unbounded so internal consumers keep full-fidelity output. *trailing_markers* and
    *watch* matter only to the bounded (masking) collector: see ``_BoundedOutputCollector``."""
    if not bounded_capture:
        return _BoundedOutputCollector(_UNBOUNDED_CAPTURE_CHARS, control_marker=control_marker)
    scrubber = ExactValueStreamScrubber()  # bound to this profile here, not on the drain thread
    try:
        capture_limit = terminal_output_limit()
    except Exception:
        capture_limit = 50_000
    spill_path = None
    from tools.context import host_feature_enabled
    if not host_feature_enabled("tool_host_artifacts"):  # a hosted agent's output is never teed here
        return _BoundedOutputCollector(capture_limit, control_marker=control_marker, scrubber=scrubber,
                                       trailing_markers=trailing_markers, watch=watch)
    try:
        spill_dir = get_hermes_home() / "cache" / "terminal-output"
        spill_path = spill_dir / f"out-{int(time.time())}-{os.getpid()}-{secrets.token_hex(8)}.log"
        unlink_files_older_than(spill_dir, "out-*.log", _SPILL_MAX_AGE_S)
    except Exception:
        spill_path = None
    return _BoundedOutputCollector(capture_limit, spill_path=spill_path, control_marker=control_marker,
                                   scrubber=scrubber, trailing_markers=trailing_markers, watch=watch)


def _finalize_wait_result(collector: _BoundedOutputCollector, rendered: str, returncode: int | None) -> dict:
    """Assemble a wait result, attaching spill metadata when overflow occurred."""
    result = {"output": rendered, "returncode": returncode}
    if collector.seen:
        result["raw_signals"] = sorted(collector.seen)
    if collector.cut:
        result["cut"] = collector.cut
    if collector.control_lines:
        result["control_lines"] = dict(collector.control_lines)
    spill = collector.close_spill()
    if spill:
        result["output_total_chars"] = collector.total_chars
        result["full_output_path"] = spill
        if collector.spill_capped:
            result["full_output_capped"] = True
    return result


# --- Stdin / spawn helpers ---
def _pipe_stdin(proc: subprocess.Popen, data: str) -> None:
    """Write *data* to proc.stdin on a daemon thread to avoid pipe-buffer deadlocks.
    Writes go through ``proc.stdin.buffer`` as UTF-8 bytes we encode ourselves: Windows
    text-mode stdin would translate ``\\n`` -> ``\\r\\n`` and corrupt every write_file/patch
    payload. Encoding uses ``surrogateescape`` (exact inverse of the read-side decode);
    surrogates outside U+DC80-U+DCFF raise, the error is recorded on
    ``proc._hermes_stdin_errors`` (surfaced by ``_wait_for_process`` as ``stdin_error``) and
    stdin is still closed in ``finally`` so the child sees EOF instead of hanging.
    """
    errors: list[BaseException] = []
    proc._hermes_stdin_errors = errors

    def _write():
        if proc.stdin is None:
            errors.append(RuntimeError("process stdin unavailable"))
            return
        # Resolve the target BEFORE encoding: a failed encode must still
        # reach the finally-close, or the child hangs on EOF forever.
        target = getattr(proc.stdin, "buffer", proc.stdin)
        try:
            raw = data.encode("utf-8", "surrogateescape") if isinstance(data, str) else data
            written = target.write(raw)
            if written != len(raw):
                # A short write from a buffered writer is a real failure.
                raise RuntimeError(f"short stdin write: {written} of {len(raw)} bytes")
        except (BrokenPipeError, OSError):
            pass  # child closed stdin early — normal
        except Exception as exc:
            # Only reachable with out-of-range surrogates (e.g. literal U+D800).
            errors.append(exc)
        finally:
            try:
                target.close()
            except Exception:
                pass

    thread = threading.Thread(target=_write, daemon=True)
    proc._hermes_stdin_thread = thread
    thread.start()


def _popen_bash(cmd: list[str], stdin_data: str | None = None, **kwargs) -> subprocess.Popen:
    """Spawn a subprocess with standard stdout/stderr/stdin setup; *stdin_data* is written
    asynchronously via :func:`_pipe_stdin`. Backends with special Popen needs (e.g. local's
    ``preexec_fn``) can bypass this and call :func:`_pipe_stdin` directly."""
    kwargs.setdefault("creationflags", windows_hide_flags())
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.PIPE if stdin_data is not None else subprocess.DEVNULL,
        text=True, encoding="utf-8", errors="replace",
        **kwargs)
    if stdin_data is not None:
        _pipe_stdin(proc, stdin_data)
    return proc


class _ThreadedProcessHandle:
    """Adapter for SDK backends (Modal, Daytona) that have no real subprocess: runs a blocking
    ``exec_fn() -> (output_str, exit_code)`` on a background thread behind a ProcessHandle
    interface. ``cancel_fn`` is invoked on ``kill()`` for backend-specific cancellation."""

    def __init__(self, exec_fn: Callable[[], tuple[str, int]], cancel_fn: Callable[[], None] | None = None):
        self._cancel_fn = cancel_fn
        self._done = threading.Event()
        self._returncode: int | None = None

        # Pipe for stdout — the drain thread in _wait_for_process reads the read end.
        read_fd, write_fd = os.pipe()
        self._stdout = os.fdopen(read_fd, "r", encoding="utf-8-sig", errors="replace")
        self._write_fd = write_fd

        def _worker():
            try:
                output, exit_code = exec_fn()
                self._returncode = exit_code
                try:
                    os.write(self._write_fd, output.encode("utf-8", errors="replace"))
                except OSError:
                    pass
            except Exception:
                self._returncode = 1
            finally:
                try:
                    os.close(self._write_fd)
                except OSError:
                    pass
                self._done.set()

        threading.Thread(target=_worker, daemon=True).start()

    @property
    def stdout(self):
        return self._stdout

    @property
    def returncode(self) -> int | None:
        return self._returncode

    def poll(self) -> int | None:
        return self._returncode if self._done.is_set() else None

    def kill(self):
        if self._cancel_fn:
            try:
                self._cancel_fn()
            except Exception:
                pass

    def wait(self, timeout: float | None = None) -> int | None:
        self._done.wait(timeout=timeout)
        return self._returncode


# --- Stdout drain thread ---
def _drain_stdout(proc: ProcessHandle, output: _BoundedOutputCollector, stop: threading.Event | None = None) -> None:
    """Drain ``proc.stdout`` into *output* until EOF or shortly after exit.
    ``for line in proc.stdout`` would block on ``readline()`` until EOF, and a backgrounded
    grandchild (``cmd &``, ``setsid cmd & disown``) inherits the pipe's write end — so the
    tool would hang for the grandchild's lifetime. Instead we ``select()`` with a short poll
    and stop ~300ms after bash exits even if the pipe has not EOF'd. Raw 4096-byte ``os.read``
    chunks can split a multibyte UTF-8 sequence, so an incremental decoder with
    ``errors="replace"`` buffers partial sequences across chunks. Streams without a real
    integer ``fileno()`` (mocks, in-memory adapters) are iterated to EOF instead — otherwise
    the thread would die silently and lose all output. ``select()`` does not work on pipe fds
    on Windows, so :func:`_drain_fd_windows` polls ``PeekNamedPipe`` there instead.
    """
    stream = proc.stdout
    if stream is None:
        return
    # Non-blocking drain via select(). The old pattern — ``for line in proc.stdout`` — blocks on
    # ``readline()`` until the pipe reaches EOF. When the user's command backgrounds a process (``cmd &``,
    # ``setsid cmd & disown``, etc.), that backgrounded grandchild inherits the write-end of our stdout pipe
    # via ``fork()``. Even after ``bash`` itself exits, the pipe stays open because the grandchild still
    # holds it — so the drain thread never returns and the tool hangs for the full lifetime of the
    # grandchild (issue #8340: users reported indefinite hangs when restarting uvicorn with ``setsid ... &
    # disown``). The fix: select() with a short poll interval, and stop draining shortly after ``bash``
    # exits even if the pipe hasn't EOF'd yet. Any output the grandchild writes after that point is discarded
    # (``leftover_pipe``): closing our end would kill it on its next write. Decoding: we ``os.read()`` raw
    # bytes in fixed-size chunks (4096) so a single multibyte UTF-8 character can split across reads. An
    # incremental decoder buffers partial sequences across chunks, and ``errors="replace"`` mirrors the
    # baseline ``TextIOWrapper`` (which was constructed with ``encoding="utf-8", errors="replace"`` on
    # ``Popen``) so binary or mis-encoded output is preserved with U+FFFD substitution rather than
    # clobbering the whole buffer.
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    try:
        fd = stream.fileno()
    except Exception:  # mocks / in-memory adapters without a real descriptor
        fd = None
    try:
        if not isinstance(fd, int) or fd < 0:
            for piece in stream:
                if piece is not None:
                    output.append(decoder.decode(piece) if isinstance(piece, bytes) else str(piece))
        elif os.name == "nt":
            _drain_fd_windows(proc, fd, output, decoder, stop)
        else:
            _drain_fd_select(proc, fd, output, decoder, stop)
    except Exception:
        pass  # closed fd / broken stream: keep what was captured
    finally:
        # With errors="replace" this emits U+FFFD for a final incomplete sequence.
        try:
            tail = decoder.decode(b"", final=True)
            if tail:
                output.append(tail)
        except Exception:
            pass


def _drain_fd_select(proc, fd: int, output: _BoundedOutputCollector, decoder, stop=None) -> None:
    """POSIX drain: selector readiness (no FD_SETSIZE ceiling, #94928), stopping ~300ms after
    bash exits with the pipe idle, or when *stop* is set (the pipe is being handed to another
    reader — yield-to-background)."""
    waiter = open_fd_waiter(fd)
    if waiter is None:
        return  # fd already closed
    try:
        _drain_fd_waiter(proc, fd, waiter, output, decoder, stop)
    finally:
        waiter.close()


def _drain_fd_waiter(proc, fd: int, waiter, output: _BoundedOutputCollector, decoder, stop) -> None:
    idle_after_exit = 0
    while True:
        if stop is not None and stop.is_set():
            return
        if waiter.wait(0.1):
            try:
                chunk = os.read(fd, 4096)
            except (ValueError, OSError):
                return
            if not chunk:
                return  # true EOF — all writers closed
            output.append(decoder.decode(chunk))
            idle_after_exit = 0
        elif proc.poll() is not None:
            # bash is gone and the pipe was idle ~100ms; allow two more cycles
            # for a buffered tail, then stop (a grandchild may hold the pipe).
            idle_after_exit += 1
            if idle_after_exit >= 3:
                output.pipe_held = True
                return


def _drain_fd_windows(proc, fd: int, output: _BoundedOutputCollector, decoder, stop=None) -> None:
    """Windows drain: poll ``PeekNamedPipe`` because ``select`` cannot poll pipes.

    ``os.read`` on a Windows pipe blocks until data is available or every writer
    closes the pipe.  A backgrounded grandchild can retain a writer indefinitely,
    so use the Win32 pipe API to check availability before reading and apply the
    same post-exit idle bound as the POSIX drain.
    """
    import ctypes
    import msvcrt

    try:
        raw_handle = msvcrt.get_osfhandle(fd)
    except OSError:
        return
    if raw_handle in (-1, 0):
        return

    handle = ctypes.c_void_p(raw_handle)
    kernel32 = ctypes.windll.kernel32
    available = ctypes.c_ulong(0)
    idle_after_exit = 0
    while True:
        if stop is not None and stop.is_set():
            return
        try:
            ok = kernel32.PeekNamedPipe(handle, None, 0, None, ctypes.byref(available), None)
        except OSError:
            return
        if not ok:
            return
        if available.value:
            try:
                chunk = os.read(fd, min(int(available.value), 4096))
            except (ValueError, OSError):
                return
            if not chunk:
                return
            output.append(decoder.decode(chunk))
            idle_after_exit = 0
            continue
        if proc.poll() is not None:
            idle_after_exit += 1
            if idle_after_exit >= 3:
                output.pipe_held = True
                return
        time.sleep(0.1)


def _start_drain_thread(
        proc: ProcessHandle, output: _BoundedOutputCollector, stop: threading.Event | None = None,
) -> threading.Thread:
    """Start the daemon thread running :func:`_drain_stdout`; *stop* ends it early."""
    thread = threading.Thread(target=_drain_stdout, args=(proc, output, stop), daemon=True)
    thread.start()
    return thread
