"""Recurring in-session wakeups — the /loop command (Claude Code parity).

A loop stops when the agent ends a wakeup reply with ``LOOP_COMPLETE`` on its own line, when
``--times N`` ticks have fired, when the ``--until`` judge rules the condition met, or when the
``loops.max_ticks`` backstop pauses it. State lives in the session store's ``state_meta`` (same contract as
``hermes_cli/goals/``); CLI, gateway, and TUI all drive it through :class:`LoopManager`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import mimetypes
import os
import re
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple, cast

from hermes_cli.goals.rotation import claimed_write, live_session
from hermes_cli.heartbeat import (
    HEARTBEAT_FILE_MARKER,
    heartbeat_orders_display,
    interval_seconds as heartbeat_interval_seconds,
    load_orders,
    validate_orders_file,
)
from session_rules.automation import LoopState as _StoredLoopState

logger = logging.getLogger(__name__)


# Floor for fixed intervals. Claude Code allows 30s; anything tighter is almost always an
# accident that burns tokens polling unchanged state. Config loops.min_interval_seconds (clamped ≥ 5).
DEFAULT_MIN_INTERVAL_SECONDS = 30
# Backstop tick budget so an unattended loop can't run forever. 0 = unlimited; config loops.max_ticks.
DEFAULT_MAX_TICKS = 100
# Self-paced mode: start at the floor, double while replies are unchanged, cap at the
# ceiling, snap back to the floor on any change.
DEFAULT_SELF_PACED_FLOOR_SECONDS = 60
DEFAULT_SELF_PACED_CEILING_SECONDS = 15 * 60

# Completion sentinel the wakeup prompt teaches the agent to emit.
LOOP_COMPLETE_MARKER = "LOOP_COMPLETE"
# Marker on its own line, tolerating surrounding whitespace / trailing punctuation.
_LOOP_COMPLETE_RE = re.compile(
    r"(?im)^\s*" + re.escape(LOOP_COMPLETE_MARKER) + r"\s*[.!]?\s*$"
)
# Interval token: 30s / 5m / 2h / 1h30m (compound units allowed, at least one).
_INTERVAL_TOKEN_RE = re.compile(
    r"^(?=\d)(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?$", re.IGNORECASE
)


# References a client puts on their own lines ahead of the typed text (``@file:<path>``): they would
# otherwise hide the interval and the control words. Only a line that is nothing but one reference counts:
# ``@file:TODO.md finish the next item`` is a prompt.
_LEADING_REFS_RE = re.compile(r"""(?:@(?:file|folder|git|url):(?:`[^`\n]+`|"[^"\n]+"|'[^'\n]+'|[^\s`"']\S*)[ \t]*\n)+\n*""", re.IGNORECASE)


WAKEUP_PROMPT_TEMPLATE = (
    "[/loop wakeup #{tick}{cadence}]\n"
    "Recurring task: {prompt}\n\n"
    "This is an automatic wakeup from the /loop the user set. Perform the "
    "task now against the CURRENT state (re-check files, processes, or "
    "services fresh — do not assume anything from earlier iterations still "
    "holds). Report concisely what you found or did this iteration.\n"
    "If the task is now complete, no longer applicable, or the thing you "
    "were watching has finished, say so and end your reply with "
    f"{LOOP_COMPLETE_MARKER} on its own line — that stops the loop."
)

WAKEUP_PROMPT_WITH_UNTIL_TEMPLATE = (
    "[/loop wakeup #{tick}{cadence}]\n"
    "Recurring task: {prompt}\n\n"
    "Stop condition: {until}\n\n"
    "This is an automatic wakeup from the /loop the user set. Perform the "
    "task now against the CURRENT state (re-check files, processes, or "
    "services fresh — do not assume anything from earlier iterations still "
    "holds). Report concisely what you found or did this iteration, and "
    "show concrete evidence of the stop condition's status.\n"
    "If the stop condition is met, or the task is no longer applicable, say "
    f"so and end your reply with {LOOP_COMPLETE_MARKER} on its own line — "
    "that stops the loop."
)


def parse_interval_token(token: str) -> Optional[int]:
    """Total seconds for ``30s``/``5m``/``2h``/``1h30m``, else None.

    A bare number is NOT an interval (it collides with prompt text like ``/loop 3 things``).
    """
    m = _INTERVAL_TOKEN_RE.match(token.strip()) if token else None
    if m:
        h, mnt, s = (int(g) if g else 0 for g in m.groups())
        total = h * 3600 + mnt * 60 + s
    elif token and not any(c.isspace() for c in token.strip()) and (
            unit := heartbeat_interval_seconds(token.strip())) is not None:
        total = unit  # /heartbeat's single-unit spellings: 1.5h, 90sec, 10min, 2hours, 1d
    else:
        return None
    return total if total > 0 else None


def _parse_delay_token(tok: str) -> Optional[int]:
    """A ``--later``/``--delay`` value -> seconds from now: a duration (``3h``) or a clock time.

    A clock time may carry an explicit zone — ``22:00Z`` (UTC) or ``22:00+02:00`` / ``22:00-0500``; with
    none it is this machine's local time. A clock time at or before now means its next occurrence.
    """
    s = (tok or "").strip()
    if not s:
        return None
    secs = parse_interval_token(s)
    if secs is not None:
        return int(secs)
    m = re.fullmatch(r"(\d{1,2}):(\d{2})(Z|[+-]\d{2}:?\d{2})?", s)
    if not m:
        return None
    hh, mm, tz = int(m.group(1)), int(m.group(2)), m.group(3)
    if hh > 23 or mm > 59:
        return None
    now = time.time()
    if tz:
        off = 0 if tz == "Z" else (int(tz[1:3]) * 3600 + int(tz[-2:]) * 60) * (1 if tz[0] == "+" else -1)
        secs_today = hh * 3600 + mm * 60
        day = int((now + off) // 86400)
        tgt = day * 86400 + secs_today - off
        if tgt <= now:
            tgt += 86400
        return max(int(tgt - now), 1)
    n = time.localtime()
    tgt = time.mktime((n.tm_year, n.tm_mon, n.tm_mday, hh, mm, 0, 0, 0, n.tm_isdst))
    if tgt <= now:
        tgt += 86400
    return max(int(tgt - now), 1)


def parse_loop_args(text: str) -> dict[str, Any]:
    """Parse ``/loop [interval] <prompt> [--times N] [--until ...]`` (and ``/loop file <interval> [path]``).

    Returns ``{"interval_seconds": int|None, "prompt", "times", "until", "error"}``;
    ``interval_seconds`` None means self-paced, ``error`` is set for unusable input. File mode returns the
    orders-file marker as its prompt (``error`` ``"file_usage"`` when the interval is missing/unusable).
    """
    raw = (text or "").strip()
    result: dict[str, Any] = {"interval_seconds": None, "prompt": "", "times": 0, "until": "", "error": None,
                              "forever": False, "later": False, "grace": None, "delay": None}
    if not raw:
        return {**result, "error": "empty"}

    # --forever (no run cap) is a standalone word anywhere.
    for flag in ("forever",):
        stripped = re.sub(rf"(?:^|\s)--{flag}(?=\s|$)", " ", raw).strip()
        result[flag], raw = stripped != raw, stripped

    # Pull trailing flags first so an interval-looking token inside the --until clause can't
    # confuse the front parse. --until consumes to end-of-line (or to a following --times).
    times, until = 0, ""
    m_times = re.search(r"\s--times\s+(\S+)", raw)
    if m_times:
        try:
            times = int(m_times.group(1))
            if times < 1:
                raise ValueError
        except ValueError:
            return {**result, "error": f"--times expects a positive integer, got {m_times.group(1)!r}"}
        raw = (raw[: m_times.start()] + raw[m_times.end():]).strip()

    # --grace [<duration>]: a human message inside the window before a due
    # tick restarts the wait. Bare = the whole wait (-1); a duration = that window; absent = off (0).
    m_grace = re.search(r"(?:^|\s)--grace(?:\s+(\S+))?", raw)
    if m_grace:
        _gtok = (m_grace.group(1) or "").strip()
        if _gtok.startswith("--"):  # the value belongs to another flag: bare --grace
            m_grace = re.search(r"(?:^|\s)--grace(?=\s|$)", raw)
            _gtok = ""
        if not _gtok:
            result["grace"] = -1
        else:
            _gsecs = parse_interval_token(_gtok)
            if _gsecs is None:
                return {**result, "error": f"--grace expects a duration (e.g. 10m), got {_gtok!r}"}
            result["grace"] = int(_gsecs)
        raw = (raw[: m_grace.start()] + raw[m_grace.end():]).strip()
    # --later / --delay [<duration>|HH:MM]: hold the first fire. Two spellings of one flag — bare (either
    # name) waits one interval; with a value the first wakeup lands that duration out or at that clock time.
    for _hold in ("later", "delay"):
        m_hold = re.search(rf"(?:^|\s)--{_hold}(?:\s+(\S+))?", raw)
        if not m_hold:
            continue
        _htok = (m_hold.group(1) or "").strip()
        if _htok.startswith("--"):  # the value belongs to another flag: bare
            m_hold = re.search(rf"(?:^|\s)--{_hold}(?=\s|$)", raw)
            _htok = ""
        if not _htok:
            result["later"] = True
        else:
            _hsecs = _parse_delay_token(_htok)
            if _hsecs is None:
                return {**result, "error": f"--{_hold} expects a duration (3h) or a clock time "
                                           f"(22:00, 22:00Z, 22:00+02:00), got {_htok!r}"}
            result["delay"] = int(_hsecs)
        raw = (raw[: m_hold.start()] + raw[m_hold.end():]).strip()
    m_until = re.search(r"\s--until\s+(.+)$", raw, re.DOTALL)
    if m_until:
        until = m_until.group(1).strip()
        raw = raw[: m_until.start()].strip()

    # Leading "every" sugar: /loop every 5m <prompt>
    tokens = raw.split(None, 1)
    if tokens and tokens[0].lower() == "every" and len(tokens) > 1:
        raw = tokens[1]
        tokens = raw.split(None, 1)

    # File mode: /loop file <interval> [path] — the stored prompt is the orders-file marker, and every
    # wakeup reads that file FRESH (see hermes_cli/heartbeat.py). Delivery is the standing-orders shape:
    # first wakeup one interval out, no run cap unless --times says otherwise.
    if tokens and tokens[0].lower() == "file":
        parts = raw.split(None, 2)
        file_interval = parse_interval_token(parts[1]) if len(parts) > 1 else None
        if file_interval is None:
            return {**result, "error": "file_usage"}
        return {**result,
                "interval_seconds": file_interval,
                "prompt": HEARTBEAT_FILE_MARKER + (parts[2].strip() if len(parts) > 2 else ""),
                "times": times,
                "until": until,
                "later": result["later"] or not times,
                "forever": result["forever"] or not times}

    interval = parse_interval_token(tokens[0]) if tokens else None
    if interval is not None:
        raw = tokens[1].strip() if len(tokens) > 1 else ""

    if not raw:
        return {**result, "error": "missing prompt (usage: /loop [interval] <prompt>)"}
    return {**result, "interval_seconds": interval, "prompt": raw, "times": times, "until": until}


def _split_refs(args: str) -> tuple[list[str], str]:
    """``(leading references, the typed arguments)``."""
    args = (args or "").strip()
    refs = _LEADING_REFS_RE.match(args)
    return (refs.group().split("\n"), args[refs.end():].strip()) if refs else ([], args)


def loop_takes_files(args: str) -> bool:
    """Whether ``/loop <args>`` starts a loop whose runs an agent reads: not a control word or bad input, and
    not a loop over a command that sends the agent nothing (``/loop 10m /recap``; a skill does)."""
    _refs, arg = _split_refs(args)
    if arg.lower() in _CONTROL_COMMANDS:
        return False
    parsed = parse_loop_args(arg)
    if parsed["error"]:
        return False
    if not parsed["prompt"].startswith("/"):
        return True
    from agent.skill_commands import resolve_skill_command_key

    words = parsed["prompt"][1:].split(None, 1)
    return bool(words) and resolve_skill_command_key(words[0], interactive=True) is not None


def _file_notes(files: list[dict[str, str]]) -> str:
    """The notes that point a run's agent at the loop's files. Notes, not inline media: up to 100 runs in one
    conversation would each add the same image to it."""
    # Never ``gateway.run``: importing it moves the classic CLI's working directory (its config bridge).
    from gateway.run_inbound import GatewayInboundMixin
    from gateway.run_inbound_media import _build_document_context_note
    from gateway.session_busy_controls import steer_media_text

    media, notes = [], []
    for path, mime in ((f["path"], f["mime"]) for f in files):
        name, visible = GatewayInboundMixin._inbound_attachment_display_name(path)
        if not os.path.isfile(path):
            notes.append(f"[The file {name} the user attached to this loop is no longer available.]")
        elif mime.startswith(("image/", "audio/", "video/")):
            media.append((path, mime))
        else:
            kind = mime or mimetypes.guess_type(path)[0] or "application/octet-stream"
            notes.append(_build_document_context_note(name, visible, kind, content_inlined=False))
    if media:
        notes.insert(0, steer_media_text("", [p for p, _m in media], [m for _p, m in media]))
    return "\n\n".join(notes)


def format_interval(seconds: float) -> str:
    """Render seconds as a compact human interval (``90`` → ``1m30s``)."""
    h, rem = divmod(int(max(0, round(seconds))), 3600)
    m, s = divmod(rem, 60)
    parts = [f"{h}h"] if h else []
    if m:
        parts.append(f"{m}m")
    if s or not parts:
        parts.append(f"{s}s")
    return "".join(parts)


def _prompt_display(prompt: str) -> str:
    """How a stored loop prompt reads in output.

    A file-mode prompt (``file:<path>``) reports its orders file — ``File loaded: <basename>`` — never the
    raw marker and never an absolute path, which the message pipeline would attach as a file. Everything
    else is its own display.
    """
    return heartbeat_orders_display(prompt or "")


def _loops_config() -> dict[str, Any]:
    try:
        from hermes_cli.config import load_config

        section = (load_config() or {}).get("loops") or {}
        return section if isinstance(section, dict) else {}
    except Exception:
        return {}


def _config_int(key: str, default: int, floor: int) -> int:
    """``loops.<key>`` as an int clamped to ``floor``; ``default`` on any bad value."""
    try:
        return max(floor, int(_loops_config().get(key, default)))
    except Exception:
        return default


def min_interval_seconds() -> int:
    return _config_int("min_interval_seconds", DEFAULT_MIN_INTERVAL_SECONDS, 5)


def max_ticks_default() -> int:
    return _config_int("max_ticks", DEFAULT_MAX_TICKS, 0)


def self_paced_floor_seconds() -> int:
    return _config_int("self_paced_floor_seconds", DEFAULT_SELF_PACED_FLOOR_SECONDS, 10)


def self_paced_ceiling_seconds() -> int:
    floor = self_paced_floor_seconds()
    return _config_int("self_paced_ceiling_seconds", max(floor, DEFAULT_SELF_PACED_CEILING_SECONDS), floor)


_LAST_LOOP_FILE = "loop_last.json"  # /loop again — a file, not state_meta


def _last_loop_path():
    """``$HERMES_HOME/loop_last.json`` — the last-loop record."""
    from hermes_constants import get_hermes_home

    return get_hermes_home() / _LAST_LOOP_FILE


def _remember_last_loop(spec: dict[str, Any]) -> None:
    """Record the last loop spec for ``/loop again`` (atomic write, best-effort)."""
    try:
        path = _last_loop_path()
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)
    except Exception:
        logger.debug("loop_last record write failed", exc_info=True)


def _load_last_loop() -> Optional[dict[str, Any]]:
    """The last loop spec ``set()`` recorded, or None."""
    try:
        spec = json.loads(_last_loop_path().read_text(encoding="utf-8"))
        return spec if isinstance(spec, dict) else None
    except Exception:
        return None


_LOOPS_DIRNAME = "loops"  # saved loops: $HERMES_HOME/loops/<name>.md (one file per loop)


def _loops_dir():
    """``$HERMES_HOME/loops`` — one ``.md`` per saved loop."""
    from hermes_constants import get_hermes_home

    return get_hermes_home() / _LOOPS_DIRNAME


def _loop_file_path(name: str):
    """Resolve a loop name to ``loops/<name>.md`` (extension optional); None when unusable."""
    raw = (name or "").strip()
    if not raw:
        return None
    if not raw.lower().endswith(".md"):
        raw += ".md"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*\.md", raw):
        return None
    return _loops_dir() / raw


_PRESET_KEYS = ("interval", "times", "until", "forever", "later", "grace", "delay", "live", "orders", "prompt")


def _parse_loop_file(text: str) -> tuple[dict[str, str], str]:
    """Split a ``loops/*.md`` file into its ``key: value`` header and the body (the orders).

    A header exists only when every non-blank line above the first ``---`` is ``key: value`` with a
    known loop-file key. Anything else up there (a Markdown heading or rule, prose) means the file
    carries no header and the whole text is the orders body.
    """
    lines = text.splitlines()
    fields: dict[str, str] = {}
    sep = None
    for i, line in enumerate(lines):
        s = line.strip()
        if s == "---":
            sep = i
            break
        if not s:
            continue
        m = re.match(r"^([A-Za-z_]+)\s*:\s*(.*)$", s)
        if not m or m.group(1).lower() not in _PRESET_KEYS:
            return {}, text.strip("\n")
        fields[m.group(1).lower()] = m.group(2).strip()
    if sep is None:
        return {}, text.strip("\n")
    body = "\n".join(lines[sep + 1:]).strip("\n")
    return fields, body


def _loop_spec_from_fields(fields: dict[str, str], body: str, path) -> dict[str, Any]:
    """A parsed loop file -> a ``set()`` spec. Live loops point at the file (body re-read every wakeup).

    Raises ``ValueError`` (with the offending value) when a field cannot be read, so ``/loop load`` can
    name the fault instead of starting a loop from garbage.
    """
    def _truthy(key: str) -> bool:
        return (fields.get(key) or "").strip().lower() in {"true", "1", "yes", "on"}

    interval = (fields.get("interval") or "").strip()
    if interval.lower() in {"", "self-paced", "selfpaced", "none"}:
        iv = None
    else:
        iv = parse_interval_token(interval)
        if iv is None:
            raise ValueError(f"interval {interval!r} is not a duration like 30m (or 'self-paced')")
    grace_raw = (fields.get("grace") or "").strip().lower()
    if grace_raw in {"on", "all", "true", "yes"}:
        grace: Optional[int] = -1
    elif grace_raw:
        grace = parse_interval_token(grace_raw)
        if grace is None:
            raise ValueError(f"grace {grace_raw!r} is not a duration like 15m (or 'on')")
    else:
        grace = None
    delay_raw = (fields.get("delay") or "").strip()
    delay = _parse_delay_token(delay_raw) if delay_raw else None
    if delay_raw and delay is None:
        raise ValueError(f"delay {delay_raw!r} is not a duration like 3h or a clock time like 22:00")
    times_raw = (fields.get("times") or "").strip()
    if times_raw and not times_raw.isdigit():
        raise ValueError(f"times {times_raw!r} is not a whole number")
    live = (fields.get("live") or "true").strip().lower() not in {"false", "0", "no", "off", "static"}
    orders = (fields.get("orders") or "").strip()
    if orders:
        prompt = HEARTBEAT_FILE_MARKER + orders
    elif live and body:
        prompt = HEARTBEAT_FILE_MARKER + str(path)
    else:
        prompt = body or (fields.get("prompt") or "").strip()
    return {
        "prompt": prompt,
        "interval_seconds": int(iv) if iv else None,
        "times": int(times_raw) if times_raw.isdigit() else 0,
        "until": (fields.get("until") or "").strip(),
        "forever": _truthy("forever"),
        "later": _truthy("later"),
        "grace": grace,
        "delay": delay,
    }


def _read_loop_file(name: str) -> Optional[dict[str, Any]]:
    """Parse ``loops/<name>.md`` into a ``set()`` spec; None when the file or name is unusable."""
    path = _loop_file_path(name)
    if path is None:
        return None
    try:
        text = path.read_text(encoding="utf-8")
    except Exception:
        return None
    fields, body = _parse_loop_file(text)
    return _loop_spec_from_fields(fields, body, path)


def _save_loop_file(name: str, spec: dict[str, Any]) -> Optional[str]:
    """Write ``loops/<name>.md`` from a spec; ``"saved"``/``"replaced"`` on success, None on failure."""
    path = _loop_file_path(name)
    if path is None:
        return None
    iv = spec.get("interval_seconds")
    lines = ["interval: " + (format_interval(int(iv)) if iv else "self-paced")]
    if spec.get("times"):
        lines.append(f"times: {int(spec['times'])}")
    if spec.get("until"):
        lines.append(f"until: {spec['until']}")
    for flag in ("forever", "later"):
        if spec.get(flag):
            lines.append(f"{flag}: true")
    g = spec.get("grace")
    if g is not None and int(g) != 0:
        lines.append("grace: on" if int(g) < 0 else f"grace: {format_interval(int(g))}")
    d = spec.get("delay")
    if d:
        lines.append(f"delay: {format_interval(int(d))}")
    prompt = str(spec.get("prompt") or "")
    body = ""
    if prompt.startswith(HEARTBEAT_FILE_MARKER):
        lines.append("orders: " + prompt[len(HEARTBEAT_FILE_MARKER):])
    else:
        body = prompt
    text = "\n".join(lines) + "\n---\n" + body + ("\n" if body else "")
    existed = path.exists()
    tmp = path.with_name(path.name + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)  # atomic: a crash mid-write leaves the old file, never half of the new one
    except Exception:
        logger.debug("loop file write failed", exc_info=True)
        try:
            tmp.unlink()
        except OSError:
            pass
        return None
    return "replaced" if existed else "saved"


def _loop_save(mgr: "LoopManager", name: str) -> dict[str, Any]:
    """``/loop save [--force] <name>`` — snapshot the running loop into ``loops/<name>.md``."""
    tokens = (name or "").split()
    force = "--force" in tokens
    tokens = [tok for tok in tokens if tok != "--force"]
    name = " ".join(tokens)
    if not name:
        return {"output": "Usage: /loop save <name> — writes $HERMES_HOME/loops/<name>.md "
                          "(add --force to replace an existing file).", "created": False}
    path = _loop_file_path(name)
    if path is None:
        return {"output": f"/loop save: {name!r} is not a usable loop-file name (letters, digits, . _ - only).",
                "created": False}
    s = mgr.state
    if s is None or s.status not in {"active", "paused"}:
        return {"output": "No loop to save — start one with /loop first.", "created": False}
    if path.exists() and not force:
        return {"output": f"Loop file {path.name} already exists — /loop save --force {name} replaces it.",
                "created": False}
    # The saved spec is the loop that is running now — never the last-loop record (that one is
    # profile-wide and may be a different chat's loop with the same prompt).
    spec = {"prompt": s.prompt,
            "interval_seconds": None if s.mode == "self_paced" else int(s.interval_seconds),
            "times": s.times, "until": s.until, "forever": bool(not s.max_ticks),
            "later": False, "grace": int(getattr(s, "grace_seconds", 0) or 0), "delay": None}
    # A first wake still held (--later/--delay) is part of the loop's state — keep it in the snapshot.
    if not int(getattr(s, "ticks_fired", 0) or 0):
        _hold = float(getattr(s, "next_due_at", 0) or 0) - time.time()
        if _hold > 60:
            spec["delay"] = int(round(_hold / 60.0) * 60)  # whole minutes: a saved "1h" beats "59m59s"
    result = _save_loop_file(name, spec)
    if result is None:
        return {"output": f"/loop save: could not write {path.name} (see logs).", "created": False}
    return {"output": f"✓ {'Replaced' if result == 'replaced' else 'Saved'} loop file {path.name} — "
                      f"{_spec_report(spec)}: {_prompt_display(s.prompt)}", "created": False}


def _spec_report(spec: dict[str, Any]) -> str:
    """One line of the parameters a saved loop file carries — the after-action report ``/loop save`` prints."""
    iv = spec.get("interval_seconds")
    parts = [f"every {format_interval(int(iv))}" if iv else "self-paced"]
    g = spec.get("grace")
    if g is not None and int(g) != 0:
        parts.append("grace on" if int(g) < 0 else f"grace {format_interval(int(g))}")
    d = spec.get("delay")
    if d:
        parts.append(f"delay {format_interval(int(d))}")
    elif spec.get("later"):
        parts.append("later")
    if spec.get("times"):
        parts.append(f"times {int(spec['times'])}")
    if spec.get("forever"):
        parts.append("no limit")
    if spec.get("until"):
        parts.append(f'until "{spec["until"]}"')
    return ", ".join(parts)


def _loop_list() -> dict[str, Any]:
    """``/loop list`` — the saved loop files in ``$HERMES_HOME/loops``."""
    try:
        paths = sorted(_loops_dir().glob("*.md"))
    except Exception:
        paths = []
    if not paths:
        return {"output": "No saved loops — /loop save <name> writes $HERMES_HOME/loops/<name>.md.", "created": False}
    lines = ["Saved loops:"]
    for p in paths:
        try:
            fields, body = _parse_loop_file(p.read_text(encoding="utf-8"))
        except Exception:
            lines.append(f"  {p.name} — (unreadable)")
            continue
        iv = parse_interval_token((fields.get("interval") or "").strip())
        cadence = f"every {format_interval(int(iv))}" if iv else "self-paced"
        first = (body.splitlines() or [""])[0][:60] or (fields.get("orders") or "")
        lines.append(f"  {p.name} — {cadence} — {first}")
    lines.append("Start one with /loop load <name>.")
    return {"output": "\n".join(lines), "created": False}


def _loop_load(mgr: "LoopManager", rest: str, route: Optional[dict[str, str]] = None,
               interval: Optional[int] = None) -> dict[str, Any]:
    """``/loop load <name> [flags]`` (alias ``recall``) — start a saved loop file.

    Flags given here (and a leading interval, ``/loop 15m load deploy``) override the file's header for
    THIS start only; the file is never rewritten — that takes ``/loop save --force``.
    """
    parsed = parse_loop_args((rest or "").strip())
    if parsed["error"]:
        return {"output": f"/loop load: {parsed['error']}", "created": False}
    name = (parsed["prompt"] or "").strip()
    if not name:
        return _loop_list()
    if " " in name:
        return {"output": f"/loop load: {name!r} is not a usable loop-file name (letters, digits, . _ - only).",
                "created": False}
    try:
        spec = _read_loop_file(name)
    except ValueError as exc:
        return {"output": f"Loop file {name!r} is broken: {exc} — nothing started, the running loop was left alone.",
                "created": False}
    if spec is None:
        return {"output": f"No saved loop {name!r}. Try /loop list.", "created": False}
    if not spec.get("prompt"):
        return {"output": f"Loop file {name!r} has no orders body.", "created": False}
    if interval is not None:
        spec["interval_seconds"] = int(interval)
    if parsed["interval_seconds"] is not None:
        spec["interval_seconds"] = int(parsed["interval_seconds"])
    if parsed["grace"] is not None:
        spec["grace"] = parsed["grace"]
    if parsed["delay"] is not None:
        spec["delay"], spec["later"] = int(parsed["delay"]), False
    elif parsed["later"]:
        spec["delay"], spec["later"] = None, True
    if parsed["times"]:
        spec["times"] = int(parsed["times"])
    if parsed["forever"]:
        spec["forever"] = True
    if parsed["until"]:
        spec["until"] = parsed["until"]
    return _loop_from_spec(mgr, spec, route, f'Loaded loop "{name}"')


def _loop_from_spec(mgr: "LoopManager", spec: dict[str, Any], route: Optional[dict[str, str]] = None,
                    label: str = "Restored last loop") -> dict[str, Any]:
    """Start a loop from a stored spec (loop_last record or a loops/<name>.md file)."""
    if not spec or not spec.get("prompt"):
        return {"output": "No previous loop to restore — set one with /loop [interval] <prompt>.",
                "created": False}
    try:
        state = mgr.set(
            spec["prompt"],
            interval_seconds=spec.get("interval_seconds"),
            times=int(spec.get("times") or 0),
            until=spec.get("until") or "",
            route=route,
            forever=bool(spec.get("forever")),
            later=bool(spec.get("later")),
            grace=spec.get("grace"),
            delay=spec.get("delay"),
        )
    except ValueError as exc:
        return {"output": f"/loop: {exc}", "created": False}
    return {"output": f"▶ {label} ({state.cadence_label()}): {_prompt_display(state.prompt)}", "created": True}


class LoopState(_StoredLoopState):
    """Serializable /loop state stored per session; its fields and codec live in ``session_rules.automation``
    (the one owner, so worker compression and the store migrations round-trip every field)."""

    def cadence_label(self) -> str:
        if self.mode == "self_paced":
            live = f", currently {format_interval(self.current_delay)}" if self.current_delay else ""
            return f"self-paced{live}"
        return f"every {format_interval(self.interval_seconds)}"

    def remaining_label(self) -> str:
        if self.status != "active":
            return ""
        remaining = self.next_due_at - time.time()
        return "due now" if remaining <= 0 else f"next in {format_interval(remaining)}"


_META_PREFIX = "loop:"


def _meta_key(session_id: str) -> str:
    return f"{_META_PREFIX}{session_id}"


def _get_session_db() -> Optional[Any]:
    """The goals module's cached store handle, so goals/loops/heartbeats share one handle and
    its off-loop bootstrap (a cold cache on the loop thread never opens the store inline).

    The previous copy here did, which froze the loop for the init duration and dropped the first ``loop:*``
    write (the /goal bug class, #88965).
    """
    try:
        from hermes_cli.goals.manager import _get_session_db as _goals_db
    except Exception as exc:  # pragma: no cover
        logger.debug("LoopManager: store bootstrap failed (%s)", exc)
        return None
    return _goals_db()


def _db_op(label: str, fn, default=None):
    """Run one store call; any error is logged at debug and yields ``default``."""
    try:
        return fn()
    except Exception as exc:
        logger.debug("LoopManager: %s failed: %s", label, exc)
        return default


def _parse_state(raw: str, session_id: str = "") -> Optional[LoopState]:
    """``LoopState`` from stored JSON; None (warning when *session_id* given) on corrupt data."""
    try:
        return cast(LoopState, LoopState.from_json(raw))
    except Exception as exc:
        if session_id:
            logger.warning("LoopManager: could not parse stored loop for %s: %s", session_id, exc)
        return None


def _load_raw(session_id: str) -> tuple[Optional[LoopState], Optional[str]]:
    """``(state, stored JSON)`` for a session: the JSON is the compare-and-set token a claimed write checks."""
    db = _get_session_db() if session_id else None
    if db is None:
        return None, None
    raw = _db_op("get_meta", lambda: db.state_meta.get(_meta_key(session_id)))
    return (_parse_state(raw, session_id) if raw else None), raw


def load_loop(session_id: str) -> Optional[LoopState]:
    """Load the loop for a session, or None if none exists."""
    return _load_raw(session_id)[0]


def save_loop(session_id: str, state: LoopState) -> None:
    """Persist a loop to the session store. No-op if the store is unavailable."""
    if not session_id:
        return
    db = _get_session_db()
    if db is None:
        from hermes_cli.goals.manager import _warn_dropped_write

        _warn_dropped_write("LoopManager", "loop", session_id)
        return
    _db_op("set_meta", lambda: db.state_meta.set(_meta_key(session_id), state.to_json()))


def clear_loop(session_id: str) -> None:
    """Mark a loop cleared in the DB (preserved for audit, status=cleared)."""
    state = load_loop(session_id)
    if state is not None:
        state.status = "cleared"
        save_loop(session_id, state)


_ACTIVITY_PREFIX = "loop-activity:"


def _activity_key(session_key: str) -> str:
    return f"{_ACTIVITY_PREFIX}{session_key}"


def note_human_activity(session_key: str, ts: Optional[float] = None) -> None:
    """Record that a human just spoke in *session_key* — durably, in the session store's ``state_meta``.

    The gateway keeps the same stamp in memory (the fast path); this row is the fallback read after a
    restart, so ``--grace`` still knows how recently you spoke in the first seconds of a fresh process.
    Its prefix is separate from ``loop:*``, so no loop row is ever touched. Best-effort: a store error
    is logged at debug and the stamp is simply not persisted.
    """
    if not session_key:
        return
    db = _get_session_db()
    if db is None:
        return
    value = repr(float(ts if ts is not None else time.time()))
    _db_op("set_activity", lambda: db.state_meta.set(_activity_key(session_key), value))


def last_human_activity(session_key: str) -> Optional[float]:
    """The stored last-human-message time for *session_key*, or None (never raises)."""
    if not session_key:
        return None
    db = _get_session_db()
    if db is None:
        return None
    raw = _db_op("get_activity", lambda: db.state_meta.get(_activity_key(session_key)))
    try:
        return float(raw) if raw else None
    except (TypeError, ValueError):
        return None


def list_active_loops() -> list[tuple[str, LoopState]]:
    """``[(session_id, LoopState), ...]`` for every ACTIVE loop; ``[]`` on any DB error.

    Used by the gateway's idle wakeup watcher, which scans for due loops on a coarse tick.
    """
    db = _get_session_db()
    if db is None:
        return []
    out: list[tuple[str, LoopState]] = []
    for entry in _db_op("list_meta_prefix", lambda: db.state_meta.list_prefix(_META_PREFIX), ()):
        session_id = entry.key[len(_META_PREFIX):]
        state = _parse_state(entry.value) if session_id and entry.value else None
        if state is not None and state.status == "active":
            out.append((session_id, state))
    return out


def store_has_active_loop(db: Any) -> bool:
    """True when *db* holds an ACTIVE ``loop:*`` row — or a row that cannot be parsed (unknown, so the
    caller keeps its full scan). Unlike :func:`list_active_loops` this takes the store explicitly and
    propagates read errors, so an idle gate can tell "empty" from "unavailable"."""
    for entry in db.state_meta.list_prefix(_META_PREFIX):
        state = _parse_state(entry.value, entry.key[len(_META_PREFIX):]) if entry.value else None
        if state is None or state.status == "active":
            return True
    return False


def migrate_loop_to_session(old_session_id: str, new_session_id: str, *, reason: str = "") -> bool:
    """Carry a /loop from a parent session to its continuation. Best-effort, never raises.

    Context compression rotates ``session_id`` to a fresh child; without this the loop silently
    dies at the compaction boundary.

    Copies the loop onto the new session and archives the old row as ``cleared`` so exactly one active loop
    row exists per logical conversation. See #33618.
    """
    if not old_session_id or not new_session_id or old_session_id == new_session_id:
        return False
    try:
        state = load_loop(old_session_id)
        if state is None or state.status == "cleared" or load_loop(new_session_id) is not None:
            return False
        save_loop(new_session_id, state)
        clear_loop(old_session_id)
        logger.debug(
            "LoopManager: migrated loop %s -> %s (%s)",
            old_session_id, new_session_id, reason or "rotation",
        )
        return True
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("LoopManager: loop migration failed: %s", exc)
        return False


def _ticks_label(n: int) -> str:
    return f"{n} tick{'s' if n != 1 else ''}"


def _dash(reason: Optional[str]) -> str:
    return f" — {reason}" if reason else ""


def response_signals_complete(response: str) -> bool:
    """True when the agent ended its reply with the LOOP_COMPLETE marker."""
    return bool(response) and _LOOP_COMPLETE_RE.search(response) is not None


def _digest_response(response: str) -> str:
    """Digest for self-paced change detection; whitespace-normalized with clock/timestamp/duration
    tokens stripped so 'checked at 14:02:33' doesn't defeat the backoff."""
    text = (response or "").strip().lower()
    text = re.sub(r"\d{1,2}:\d{2}(:\d{2})?", "", text)
    text = re.sub(r"\d{4}-\d{2}-\d{2}", "", text)
    text = re.sub(r"\b\d+(\.\d+)?\s*(s|sec|secs|seconds|m|min|mins|minutes|h|hr|hrs|hours)\b", "", text)
    text = re.sub(r"\s+", " ", text)
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


class LoopManager:
    """Per-session /loop state + tick decisions.

    Drivers call ``set``/``pause``/``resume``/``clear`` for user controls, ``is_due()`` (cheap,
    in-memory), ``fire_tick()`` to claim a tick and get the wakeup message, ``complete_tick()`` to
    evaluate the finished turn, and ``status_line()``.
    """

    def __init__(self, session_id: str):
        self.session_id = session_id
        self._state: Optional[LoopState]
        self._state, self._raw = _load_raw(session_id)

    @property
    def state(self) -> Optional[LoopState]:
        return self._state

    def refresh(self) -> None:
        """Re-read state from the DB (cross-process safety for the gateway); a loop a compression moved
        on is re-read where it now lives, never as the archived parent's ``cleared`` copy."""
        self.session_id = live_session(_get_session_db(), self.session_id, _meta_key)
        self._state, self._raw = _load_raw(self.session_id)

    def is_active(self) -> bool:
        return self._state is not None and self._state.status == "active"

    def has_loop(self) -> bool:
        return self._state is not None and self._state.status in {"active", "paused"}

    def _save(self) -> LoopState:
        state = self._state
        assert state is not None
        save_loop(self.session_id, state)
        self._raw = state.to_json()
        return state

    def _save_claimed(self) -> bool:
        """Compare-and-set write for the tick lifecycle (fire, complete, abandon): it lands only while the
        stored row is still the one this manager read, so a stop, a replace or another driver's write since
        wins and this manager reloads instead of restoring the old loop. True when it wrote."""
        db = _get_session_db()
        new = self._state.to_json()
        if db is None or self._raw is None:
            return False
        # A manual compress may rotate the conversation while this tick is judged, even between the lookup and
        # the write: the identical claimed row is followed to the continuation, so the decision lands there
        # exactly once (or not at all if the row changed).
        expected = self._raw
        landed = claimed_write(db, self.session_id, _meta_key, lambda raw: raw == expected, lambda sid, raw: _db_op(
            "replace_meta", lambda: db.state_meta.replace(_meta_key(sid), raw, new), False))
        if landed:
            self.session_id, self._raw = landed, new
            return True
        self.refresh()
        return False

    def owns_tick(self, claim: str) -> bool:
        """The in-flight tick claim is *claim* (the tick's admitted turn may still run)."""
        s = self._state
        return bool(claim) and s is not None and s.status == "active" and s.awaiting_response \
            and s.queued_turn == claim

    def status_line(self) -> str:
        s = self._state
        if s is None or s.status == "cleared":
            _last = _load_last_loop()  # /loop again
            if _last and _last.get("prompt"):
                return (f"No loop set. Start one with /loop [interval] <prompt>. "
                        f"Last loop: {_prompt_display(_last['prompt'])} — /loop again to restore it.")
            return "No loop set. Start one with /loop [interval] <prompt>."
        fired = _ticks_label(s.ticks_fired)
        if s.times:
            caps = [f"{s.ticks_fired}/{s.times} runs"]
        elif s.max_ticks:
            caps = [f"{s.ticks_fired}/{s.max_ticks} budget"]
        else:
            caps = ["no limit", fired]
        if s.until:
            caps.append(f"until: {s.until}")
        meta = f"{s.cadence_label()}, {', '.join(caps)}"
        if getattr(s, "grace_seconds", 0):
            meta += ", grace on" if s.grace_seconds < 0 else f", grace {format_interval(s.grace_seconds)}"
        if s.status == "active":
            remaining = s.remaining_label()
            tail = ", wakeup running" if s.awaiting_response else (f", {remaining}" if remaining else "")
            return f"↻ Loop (active, {meta}{tail}): {_prompt_display(s.prompt)}"
        if s.status == "paused":
            return f"⏸ Loop (paused, {meta}{_dash(s.paused_reason)}): {_prompt_display(s.prompt)}"
        if s.status == "done":
            return f"✓ Loop finished ({fired}{_dash(s.last_stop_reason)}): {_prompt_display(s.prompt)}"
        return f"Loop ({s.status}, {meta}): {_prompt_display(s.prompt)}"

    def set(
        self,
        prompt: str,
        *,
        interval_seconds: Optional[int] = None,
        times: int = 0,
        until: str = "",
        route: Optional[dict[str, str]] = None,
        forever: bool = False,
        later: bool = False,
        files: Optional[list[dict[str, str]]] = None,
        grace: Optional[int] = None,  # -1 whole wait, N window seconds, None = off
        delay: Optional[int] = None,  # --delay seconds until the first fire
    ) -> LoopState:
        """Start a new loop (replaces any existing one for the session). ``forever`` drops the
        ``loops.max_ticks`` cap; ``later`` holds the first run one interval (or self-paced delay);
        ``files`` (``keep_files``' result) are named in every run."""
        prompt = (prompt or "").strip()
        if not prompt:
            raise ValueError("loop prompt is empty")
        # File mode fails fast: a missing orders file (no auto-create) or a typo'd path surfaces NOW,
        # before it replaces a running loop.
        validate_orders_file(prompt)

        now = time.time()
        self_paced = interval_seconds is None
        interval = 0.0 if self_paced else float(max(int(interval_seconds), min_interval_seconds()))
        state = LoopState(
            prompt=prompt,
            mode="self_paced" if self_paced else "interval",
            interval_seconds=interval,
            current_delay=float(self_paced_floor_seconds()) if self_paced else interval,
            times=max(0, int(times or 0)),
            until=(until or "").strip(),
            max_ticks=0 if forever else max_ticks_default(),
            created_at=now,
            next_due_at=now,
            route=dict(route or {}),
            quiet=bool(forever and later),  # the /heartbeat form keeps heartbeat's quiet delivery
            files=list(files or ()),
            grace_seconds=int(grace or 0),
        )
        if later:
            state.next_due_at = now + state.current_delay
        if delay is not None:  # --delay <duration|HH:MM>
            state.next_due_at = now + max(1, int(delay))
        self._state = state
        _saved = self._save()
        _remember_last_loop({  # /loop again
            "prompt": state.prompt,
            "interval_seconds": None if state.mode == "self_paced" else int(state.interval_seconds),
            "times": state.times,
            "until": state.until,
            "forever": bool(not state.max_ticks),
            "later": bool(later),
            "grace": grace,
            "delay": delay,
        })
        return _saved

    def keep_files(self, files: list[tuple[str, str]]) -> list[dict[str, str]]:
        """``[(path, mime)]`` -> copies the loop can still open after the originals are cleaned up."""
        from gateway.session_ingress_media import retain_files

        return retain_files(files)

    def pause(self, reason: str = "user-paused") -> Optional[LoopState]:
        s = self._state
        if not s or s.status not in {"active", "paused"}:
            return None
        s.status, s.paused_reason, s.awaiting_response, s.queued_turn = "paused", reason, False, ""
        return self._save()

    def resume(self) -> Optional[LoopState]:
        s = self._state
        if not s or s.status == "cleared":
            return None
        s.status, s.paused_reason, s.awaiting_response, s.queued_turn = "active", None, False, ""
        # Re-arm relative to now so a long pause doesn't fire instantly N times.
        delay = s.current_delay or s.interval_seconds or self_paced_floor_seconds()
        s.next_due_at = time.time() + min(delay, 5.0)
        return self._save()

    def clear(self) -> bool:
        if self._state is None or self._state.status == "cleared":
            return False
        self._state.status = "cleared"
        self._save()
        self._state = None
        return True

    def fire_now(self) -> Optional[LoopState]:
        """``/loop now`` — make the next tick due immediately (grace bypassed one-shot).

        Only an ACTIVE loop that is not mid-wakeup: a finished or cleared loop has nothing to run
        (``/loop again`` restarts it), a paused one is held by its backstop (``/loop resume``), and a
        tick already awaiting its reply IS the wakeup being asked for. Clearing the claim here would
        drop the running tick's result and let a second wakeup out behind it.
        """
        s = self._state
        if not s or s.status != "active" or getattr(s, "awaiting_response", False):
            return None
        s.next_due_at = time.time()
        s.grace_skip_once = True
        return self._save()

    def realign(self) -> Optional[LoopState]:
        """``/loop realign`` — move the next wakeup to now + the current cadence. No tick fires and
        nothing is claimed; useful after a pause or a clock jump."""
        s = self._state
        if not s or s.status == "cleared":
            return None
        wait = s.current_delay or s.interval_seconds or self_paced_floor_seconds()
        s.next_due_at = time.time() + float(wait)
        return self._save()

    def is_due(self, now: Optional[float] = None) -> bool:
        """Cheap check: active, not mid-wakeup, and the clock has passed."""
        s = self._state
        return (
            s is not None and s.status == "active" and not s.awaiting_response
            and (now if now is not None else time.time()) >= s.next_due_at
        )

    def apply_activity_grace(self, last_user_at: Optional[float] = None, now: Optional[float] = None) -> bool:
        """Defer a due tick when a human message landed inside the grace window.

        The wakeup is pushed to ``last_user_at + wait`` and saved (returns True) when the last human
        message is newer than ``next_due_at - window``; window is the stored ``grace_seconds``
        (clamped to the wait) or the whole wait when it is -1. 0 / unset keeps today's behaviour.
        """
        s = self._state
        if s is None or s.status != "active":
            return False
        if getattr(s, "grace_skip_once", False):  # /loop now — this tick ignores grace
            s.grace_skip_once = False
            self._save()
            return False
        if int(getattr(s, "ticks_fired", 0) or 0) == 0:
            return False  # a loop's FIRST wakeup is never deferred — --delay / --later stay absolute
        if not last_user_at:
            return False
        if last_user_at <= float(getattr(s, "created_at", 0) or 0):
            return False  # the arming command itself is not a message spoken while the loop runs
        g = int(getattr(s, "grace_seconds", 0) or 0)
        if g == 0:
            return False
        wait = float(s.current_delay or s.interval_seconds or self_paced_floor_seconds())
        if wait <= 0:
            return False
        window = wait if g < 0 else min(float(g), wait)
        if last_user_at <= (s.next_due_at - window):
            return False
        now = time.time() if now is None else now
        # The hold never puts the next wakeup more than one wait past the due it is deferring.
        new_due = min(max(last_user_at + wait, now + 1.0), s.next_due_at + wait)
        if new_due <= s.next_due_at or new_due <= now:
            return False
        s.next_due_at = new_due
        self._save()
        return True

    def fire_tick(self) -> Optional[str]:
        """Claim a due tick; returns the message to inject, or None.

        The message is the wakeup-framed prompt, or the raw command when the loop's prompt is
        itself a slash command (``/loop 10m /recap``). Marks ``awaiting_response`` so the tick
        can't double-fire; drivers MUST follow up with ``complete_tick`` (or ``abandon_tick``).
        The claim gets a fresh token (``queued_turn``) in the same compare-and-set write; a driver that
        admits the tick as a turn names that turn with it, so no other turn can complete the tick and a
        loop changed since this manager read it is never overwritten (None: someone else won).
        """
        s = self._state
        if s is None or not self.is_due():
            return None
        # File mode: the orders are read FRESH here, and the read happens BEFORE the claim. A blank orders
        # file is deliberate dormancy — the tick is never claimed, nothing is injected, nothing recorded;
        # the user writes orders and the next poll obeys them. A missing/unreadable file is not dormant:
        # its orders carry the loud failure, so a deleted file can never pass as blank.
        dormant, orders = load_orders(s.prompt)
        if dormant:
            return None
        s.ticks_fired += 1
        s.last_fired_at = time.time()
        s.awaiting_response, s.queued_turn = True, uuid.uuid4().hex
        # Provisional schedule from NOW: complete_tick reschedules from turn end, but if the
        # process dies mid-turn this keeps the persisted loop from being 'due' in a tight loop.
        s.next_due_at = s.last_fired_at + (s.current_delay or s.interval_seconds or self_paced_floor_seconds())
        if not self._save_claimed():
            return None

        if orders.lstrip().startswith("/"):
            text = orders.strip()
        else:
            cadence = f", {s.cadence_label()}" if s.mode == "interval" else ", self-paced"
            template = WAKEUP_PROMPT_WITH_UNTIL_TEMPLATE if s.until else WAKEUP_PROMPT_TEMPLATE
            text = template.format(tick=s.ticks_fired, cadence=cadence, prompt=orders, until=s.until)
        return f"{text}\n\n{_file_notes(s.files)}" if s.files else text

    def abandon_tick(self, *, keep_due: bool = False) -> None:
        """Roll back a fired tick whose injection failed (nothing ran); a loop changed since is left alone.
        ``keep_due``: the tick never started (held back by ``hermes pause``), so it stays due instead of
        waiting out the interval ``fire_tick`` scheduled provisionally."""
        s = self._state
        if s is None or not s.awaiting_response:
            return
        s.awaiting_response, s.queued_turn = False, ""
        s.ticks_fired = max(0, s.ticks_fired - 1)
        if keep_due:
            s.next_due_at = s.last_fired_at
        self._save_claimed()

    def _stop(self, status: str, reason: str, message: str) -> dict[str, Any]:
        """Persist a terminal (``done``) or recoverable (``paused``) stop and build the result."""
        s = self._state
        if s is None:
            return self._claim_lost()
        s.status = status
        if status == "done":
            s.last_stop_reason = reason
        else:
            s.paused_reason = reason
        if not self._save_claimed():
            return self._claim_lost()
        return {"status": status, "stopped": True, "reason": reason, "message": message}

    def _claim_lost(self) -> dict[str, Any]:
        """The row changed since the tick was claimed (stopped, replaced, paused): nothing was written."""
        s = self._state
        return {"status": s.status if s else None, "stopped": False, "reason": "tick claim lost", "message": ""}

    def judges_tick(self, last_response: str) -> bool:
        """Whether ``complete_tick(last_response)`` can call the --until judge: only then does the
        caller need the session's model route."""
        return bool(self._state is not None and self._state.until and (last_response or "").strip())

    def complete_tick(self, last_response: str) -> dict[str, Any]:
        """Evaluate the finished wakeup turn and schedule what's next.

        Returns ``{"status": "active|done|paused", "stopped": bool, "reason": str, "message": str}``;
        ``message`` is a user-visible one-liner, "" in the common still-looping case.
        """
        s = self._state
        if s is None or not s.awaiting_response:
            return {"status": s.status if s else None, "stopped": False, "reason": "no tick in flight", "message": ""}
        s.awaiting_response, s.queued_turn = False, ""
        now = time.time()
        ticks = _ticks_label(s.ticks_fired)

        # 1. Agent self-stop marker.
        if response_signals_complete(last_response):
            return self._stop("done", "agent signaled the task is complete",
                              f"✓ Loop finished after {ticks} — task complete.")

        # 2. Evidence-based --until judge (reuses the /goal judge; fail-open).
        if self.judges_tick(last_response):
            try:
                from hermes_cli.goals import judge_goal

                verdict, reason, _pf, _wait, _tf = judge_goal(s.until, last_response)
            except Exception as exc:
                verdict, reason = "continue", f"judge unavailable: {type(exc).__name__}"
            if verdict == "done":
                return self._stop("done", f"stop condition met: {reason}",
                                  f"✓ Loop finished after {ticks} — {reason}")
            if verdict in ("blocked", "needs_user", "needs_external"):
                # Unachievable (or user-gated) stop condition: pause so the user can re-scope, don't spin.
                why = f"stop condition judged unachievable: {reason}"
                return self._stop("paused", why,
                                  f"⏸ Loop paused — {why}. /loop resume to keep going, /loop stop to end it.")

        # 3. --times user cap.
        if s.times and s.ticks_fired >= s.times:
            return self._stop("done", f"completed the requested {s.times} runs",
                              f"✓ Loop finished — ran {s.times}/{s.times} times.")

        # 4. Config backstop budget → pause (recoverable), not done.
        if s.max_ticks and s.ticks_fired >= s.max_ticks:
            return self._stop(
                "paused", f"tick budget exhausted ({s.ticks_fired}/{s.max_ticks})",
                f"⏸ Loop paused — {s.ticks_fired}/{s.max_ticks} ticks used "
                "(loops.max_ticks). /loop resume to keep going, /loop stop to end it.",
            )

        # 5. Still looping — schedule the next tick from turn end.
        if s.mode == "self_paced":
            digest = _digest_response(last_response)
            floor = self_paced_floor_seconds()
            if digest and digest == s.last_response_digest:
                s.current_delay = min(max(s.current_delay, floor) * 2, self_paced_ceiling_seconds())
            else:
                s.current_delay = float(floor)
            s.last_response_digest = digest
        else:
            s.current_delay = s.interval_seconds
        s.next_due_at = now + s.current_delay
        if not self._save_claimed():
            return self._claim_lost()
        return {"status": "active", "stopped": False, "reason": "loop continues", "message": ""}


def goal_blocks_loop_tick(session_id: str, *, settle: bool = True) -> bool:
    """True when an ACTIVE, non-parked /goal should defer this session's /loop tick.

    Both features inject synthetic turns at idle boundaries; interleaving them would burn the
    goal's turn budget. Parked (waiting), paused, or done goals do NOT block the loop.

    The answer settles a satisfied barrier (``is_waiting``'s lazy auto-clear), which is the goal's own
    decision to resume: a caller that must not spend a wait the goal cannot retry skips the tick before
    asking (the gateway's idle scan does, for a goal wake it could not admit).

    ``settle=False`` reads the barrier WITHOUT clearing it (``barrier_still``): a deadline that expires
    between the goal scan and this loop scan is still the goal's wake to run, so the loop waits one tick
    for it instead of spending the barrier the goal cannot retry.
    """
    try:
        from hermes_cli.goals import GoalManager, barrier_still

        mgr = GoalManager(session_id=session_id)
        if not mgr.is_active():
            return False
        return not (mgr.is_waiting() if settle else barrier_still(session_id, mgr.state))
    except Exception:
        return False


LOOP_HELP = (
    "Usage: /loop [interval] <prompt> [--times N] [--forever] [--until <condition>] "
    "[--later [<duration>|HH:MM]] [--grace [<duration>]]  (--delay = --later)\n"
    "  /loop 5m check the deploy status      — first run now, then every 5m\n"
    "  /loop every 10m /recap                — loop a slash command\n"
    "  /loop keep fixing tests until green   — self-paced (backs off while output is unchanged)\n"
    "  /loop 2m poll CI --times 30           — stop after 30 runs (default cap: 100)\n"
    "  /loop 10m check CI --later --forever  — first run in 10m, no run limit\n"
    "  /loop 5m watch the queue --until queue is empty\n"
    "  /loop every 1.5h summarize the inbox  — 1.5h / 90min / 1d spellings work too\n"
    "  /loop file 60m [path]                 — orders read FRESH from a file on every wakeup\n"
    "        (default HEARTBEAT.md in hermes home; relative paths anchor there; a blank\n"
    "        file means idle — no wakeup fires until you write orders)\n"
    "  /loop 30m watch the deploy --grace      — a message restarts the 30m wait\n"
    "  /loop 30m watch the deploy --grace 15m  — only a message in the last 15m before a wakeup\n"
    "        restarts it\n"
    "  /loop 30m check --delay 3h           — first wakeup three hours out\n"
    "  /loop 30m check --delay 22:00        — first wakeup at 22:00 (--delay = --later)\n"
    "  /loop again                            — restore the last loop set in this profile\n"
    "  /loop save <name>                      — write the running loop to $HERMES_HOME/loops/<name>.md\n"
    "  /loop load <name>  (or recall)         — start a saved loop file (live: body re-read each tick)\n"
    "  /loop list                             — list the saved loop files\n"
    "  /loop now (or fire)                    — fire the next wakeup immediately, grace ignored\n"
    "  /loop realign                          — move the next wakeup to now + the cadence (no tick fires)\n"
    "Controls: /loop status · /loop pause · /loop resume · /loop stop (or off)\n"
    "The loop also stops itself when the agent replies with "
    f"{LOOP_COMPLETE_MARKER}."
)


def _pause_output(mgr: LoopManager) -> str:
    state = mgr.pause(reason="user-paused")
    return ("No loop set." if state is None
            else f"⏸ Loop paused: {_prompt_display(state.prompt)}\nUse /loop resume to continue.")


def _resume_output(mgr: LoopManager) -> str:
    state = mgr.resume()
    return ("No loop to resume." if state is None
            else f"▶ Loop resumed ({state.cadence_label()}): {_prompt_display(state.prompt)}")


def _fire_now_output(mgr: LoopManager) -> dict[str, Any]:
    """``/loop now`` — fire the next wakeup immediately, grace ignored.

    Refuses rather than nudging: a wakeup already running, a paused loop, or a finished one.
    """
    s = mgr.state
    if s is None or s.status == "cleared":
        return {"output": "No active loop — /loop again restarts the last loop.", "created": False}
    if s.status == "paused":
        return {"output": "Loop is paused — /loop resume first.", "created": False}
    if s.status != "active":
        return {"output": "No active loop — /loop again restarts the last loop.", "created": False}
    if getattr(s, "awaiting_response", False):
        return {"output": "Loop is already running.", "created": False}
    held_for = float(s.next_due_at or 0) - time.time()
    state = mgr.fire_now()
    if state is None:
        return {"output": "No active loop — /loop again restarts the last loop.", "created": False}
    out = f"⚡ Firing now — cadence re-anchors from this wakeup ({state.cadence_label()})."
    if held_for > 60:  # a pending --later/--delay hold is consumed by firing early
        wait = format_interval(int(round(held_for / 60.0) * 60))  # whole minutes: "30m", not "29m54s"
        out += (f"\n⚠ The scheduled wake (in {wait}) is replaced — rearm with --later {wait} "
                f"if you meant to keep it.")
    return {"output": out, "created": False}


def _realign_output(mgr: LoopManager) -> dict[str, Any]:
    """``/loop realign`` — anchor the schedule to now without firing a tick."""
    s = mgr.state
    if s is None or s.status == "cleared":
        return {"output": "No loop to realign.", "created": False}
    wait = s.current_delay or s.interval_seconds or self_paced_floor_seconds()
    state = mgr.realign()
    if state is None:
        return {"output": "No loop to realign.", "created": False}
    return {"output": f"⏭ Realigned — next wakeup in {format_interval(wait)} ({state.cadence_label()}).",
            "created": False}


# Control words -> handler returning the output text. Anything else is a new loop spec.
_CONTROL_COMMANDS = {
    **dict.fromkeys(("", "status"), lambda mgr: mgr.status_line()),
    "pause": _pause_output,
    "resume": _resume_output,
    **dict.fromkeys(("stop", "clear", "cancel", "off"),
                    lambda mgr: "✓ Loop stopped." if mgr.clear() else "No active loop."),
    **dict.fromkeys(("help", "--help", "-h"), lambda mgr: LOOP_HELP),
}

# A heartbeat saved before /heartbeat retired into ``/loop … --later --forever`` keeps its own ``heartbeat:<sid>``
# row and its drivers, which fire it uncapped as before; /loop's controls show it and act on it once the session
# has no loop.
_HEARTBEAT_CONTROLS = {
    "pause": lambda hb: (f"⏸ Loop paused: {_prompt_display(state.prompt)}\nUse /loop resume to continue."
                         if (state := hb.pause()) else "No loop set."),
    "resume": lambda hb: (f"▶ Loop resumed (every {format_interval(state.interval_seconds)}): "
                          f"{_prompt_display(state.prompt)}"
                          if (state := hb.resume()) else "No loop to resume."),
    **dict.fromkeys(("stop", "clear", "cancel", "off"),
                    lambda hb: "✓ Loop stopped." if hb.clear() else "No active loop."),
}


def _saved_heartbeat_line(hb: Any) -> str:
    """A heartbeat saved by ``/heartbeat`` (now ``/loop … --later --forever``), rendered as the loop it is."""
    every = f"every {format_interval(hb.interval_seconds)}, no limit"
    fired = f", {_ticks_label(hb.fire_count)}" if hb.fire_count else ""
    if hb.status == "active":
        next_in = max(0, int((hb.last_fired_at or hb.created_at) + hb.interval_seconds - time.time()))
        return f"↻ Loop (active, {every}{fired}, next in {format_interval(next_in)}): {_prompt_display(hb.prompt)}"
    return f"⏸ Loop ({hb.status}, {every}{fired}): {_prompt_display(hb.prompt)}"


def heartbeat_control_output(heartbeat: Any, word: str) -> str:
    """Apply ``pause | resume | stop`` to a saved heartbeat (``HeartbeatManager``) and say what happened."""
    return _HEARTBEAT_CONTROLS[word](heartbeat)


def _heartbeat_control(mgr: LoopManager, heartbeat: Any, word: str) -> Optional[dict[str, Any]]:
    """``/loop <word>`` applied to the session's heartbeat, or None when the loop row answers it."""
    if heartbeat is None or not heartbeat.has_heartbeat():
        return None
    if word in {"", "status"}:
        lines = [mgr.status_line()] if mgr.has_loop() else []
        return {"output": "\n".join([*lines, _saved_heartbeat_line(heartbeat.state)]), "created": False}
    handler = _HEARTBEAT_CONTROLS.get(word)
    # A loop row answers resume while it can be revived (paused/done); a cleared row is no loop.
    revivable = word == "resume" and mgr.state is not None and mgr.state.status != "cleared"
    if handler is None or mgr.has_loop() or revivable:
        return None
    return {"output": handler(heartbeat), "created": False, "heartbeat": word}


def _loop_again(mgr: LoopManager, route: Optional[dict[str, str]] = None) -> dict[str, Any]:
    """``/loop again`` — restore the last loop spec set in this profile."""
    return _loop_from_spec(mgr, _load_last_loop() or {}, route, "Restored last loop")


def dispatch_loop_command(
    mgr: LoopManager,
    args: str,
    *,
    route: Optional[dict[str, str]] = None,
    heartbeat: Any = None,
    files: Optional[list[tuple[str, str]]] = None,
) -> dict[str, Any]:
    """Surface-agnostic handler for ``/loop <args>`` → ``{"output": str, "created": bool}``.

    ``output`` is printed/sent verbatim by each surface. ``route`` is stored on new loops so the
    gateway's idle watcher can inject wakeups into the right chat; CLI/TUI pass None. ``heartbeat`` is the
    session's ``HeartbeatManager``: a control word that acted on it adds ``"heartbeat": <word>`` so the
    surface can (re)start or drop its heartbeat driver. ``files`` (``[(path, mime)]``) and references ahead of
    the arguments go to every run; ``files_used`` says a new loop took what the command carried.
    """
    refs, arg = _split_refs(args)
    if arg.lower() in {"again", "last"}:  # /loop again — restore the last loop spec
        return _loop_again(mgr, route=route)
    if arg.lower() == "list":  # /loop list — saved loop files
        return _loop_list()
    if arg.lower() in {"now", "fire"}:  # /loop now — fire the next wakeup now
        return _fire_now_output(mgr)
    if arg.lower() == "realign":  # /loop realign — anchor the schedule to now; no tick fires
        return _realign_output(mgr)
    _w0, _, _w1 = arg.partition(" ")
    if _w0.lower() == "save":  # /loop save <name>
        return _loop_save(mgr, arg[len(_w0):].strip())
    if _w0.lower() in {"load", "recall"}:  # /loop load <name> [flags] (alias recall)
        return _loop_load(mgr, arg[len(_w0):].strip(), route=route)
    _lead = re.match(r"^(\S+)\s+(load|recall)\s+(\S.*)$", arg, re.IGNORECASE)
    if _lead and parse_interval_token(_lead.group(1)) is not None:
        _lrest = _lead.group(3).strip()
        _lparsed = parse_loop_args(_lrest)
        # only a real load line: what follows the name must be flags, never more prompt words
        if not _lparsed["error"] and _lparsed["prompt"] and " " not in _lparsed["prompt"]:
            return _loop_load(mgr, _lrest, route=route,
                              interval=parse_interval_token(_lead.group(1)))
    control = _CONTROL_COMMANDS.get(arg.lower())
    if control is not None:
        return _heartbeat_control(mgr, heartbeat, arg.lower()) or {"output": control(mgr), "created": False}

    parsed = parse_loop_args(arg)
    if parsed["error"]:
        if parsed["error"] == "empty":
            return {"output": "Usage: /loop [interval] <prompt> — see /loop help.", "created": False}
        if parsed["error"] == "file_usage":
            from agent.i18n import t

            return {"output": t("gateway.loop.file_usage"), "created": False}
        return {"output": f"/loop: {parsed['error']}", "created": False}

    replacing = mgr.has_loop()
    takes_files = bool(files or refs) and loop_takes_files(arg)
    if refs and takes_files:
        parsed["prompt"] = " ".join([parsed["prompt"], *filter(None, refs)])
    try:
        kept = mgr.keep_files(files) if files and takes_files else []
    except (OSError, ValueError) as exc:
        return {"output": f"/loop: the attached files could not be read ({getattr(exc, 'detail', None) or exc}). "
                          "No loop was set.", "created": False}
    try:
        state = mgr.set(
            parsed["prompt"],
            interval_seconds=parsed["interval_seconds"],
            times=parsed["times"],
            until=parsed["until"],
            route=route,
            forever=parsed["forever"],
            later=parsed["later"],
            grace=parsed.get("grace"),
            delay=parsed.get("delay"),
            **({"files": kept} if kept else {}),
        )
    except ValueError as exc:
        return {"output": f"/loop: {exc}", "created": False}
    if state is None:  # the classic CLI's gateway did not answer, or refused the files
        return {"output": "/loop: the gateway did not save the loop.", "created": False}

    lines = [f"↻ Loop set ({state.cadence_label()}): {_prompt_display(state.prompt)}"]
    if state.prompt.startswith(HEARTBEAT_FILE_MARKER):
        lines.append("Orders are read FRESH from that file on every wakeup — edit it and the next wakeup "
                     "obeys the new text; a blank file means idle, no wakeup fires.")
    if replacing:
        lines.append("(replaced the previous loop for this session)")
    if kept:
        lines.append(f"Every run gets the {len(kept)} attached files." if len(kept) > 1
                     else "Every run gets the attached file.")
    if parsed["interval_seconds"] is not None and parsed["interval_seconds"] < state.interval_seconds:
        lines.append(
            f"(interval raised to the {format_interval(state.interval_seconds)} minimum — "
            "loops.min_interval_seconds)"
        )
    if state.mode == "self_paced":
        lines.append(
            f"Self-paced: first check in {format_interval(state.current_delay)}; "
            f"backs off up to {format_interval(self_paced_ceiling_seconds())} while nothing changes."
        )
    if state.times:
        lines.append(f"Runs {state.times} time{'s' if state.times != 1 else ''}, then stops.")
    if state.until:
        lines.append(f"Stops when: {state.until}")
    if not state.times and state.max_ticks:
        lines.append(f"Backstop budget: {state.max_ticks} ticks (loops.max_ticks; 0 = unlimited).")
    elif not state.times:
        lines.append("No run limit: runs until /loop stop.")
    first = ("fires now, then on the cadence above" if state.next_due_at <= state.created_at
             else f"in {format_interval(state.next_due_at - state.created_at)}")
    lines.append(f"First wakeup {first}. Controls: /loop status · pause · resume · stop.")
    return {"output": "\n".join(lines), "created": True, "files_used": takes_files}


__all__ = [
    "DEFAULT_MAX_TICKS",
    "DEFAULT_MIN_INTERVAL_SECONDS",
    "LOOP_COMPLETE_MARKER",
    "WAKEUP_PROMPT_TEMPLATE",
    "WAKEUP_PROMPT_WITH_UNTIL_TEMPLATE",
    "LoopManager",
    "LoopState",
    "clear_loop",
    "dispatch_loop_command",
    "format_interval",
    "goal_blocks_loop_tick",
    "heartbeat_control_output",
    "list_active_loops",
    "load_loop",
    "loop_takes_files",
    "migrate_loop_to_session",
    "parse_interval_token",
    "parse_loop_args",
    "response_signals_complete",
    "save_loop",
]
