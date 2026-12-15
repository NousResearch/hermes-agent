#!/usr/bin/env python3
"""Compose a short, source-linked brief from sources the user chose.

The brief-edition skill drives this helper so the reading boundary and the
output contract live in code, not in the model's judgement:

* An edition file lists at most eight sources. Each is an argv command or a
  file the user named, parsed by one of a fixed set of adapters (Gmail and
  Calendar output from the google-workspace skill, ``hermes kanban list
  --json``, a JSON item list, a plain-text watchlist). Nothing else is read:
  there is no adapter for chats or sessions.
* The trust boundary is the user's approval of the exact source list. A kind
  only names a parser; the ``run`` argv and ``file`` path are what gets read,
  so ``approve`` prints them and records their digest outside the edition file.
  Relative paths in ``file``, ``run`` and ``check`` resolve from the edition
  file's directory (commands run there), never from the shell's, and that
  directory is part of the approved digest: the same text elsewhere is a new
  list that needs its own approval.
  ``preview`` and ``snapshot`` refuse to read anything until the current list
  is approved, and any edit to a source needs a new approval.
* Source output is bounded while it is read (2 MB of output, 64 KB of error
  text). Output that is not the adapter's shape fails that source by name.
* A template is the brief's decision budget: ``max_items``, the rules that
  make an item a decision, the rules that make it urgent, exclusions (tallied
  by name), and a quiet-day sentence. Urgent items and failed sources are
  shown outside the cap; overflow is counted, never silently dropped.
* ``snapshot`` (opt-in) stores one fetch with an expiry (wall clock, never
  ``--now``) so ``rehearse`` can compare two templates on identical input
  without fetching again. Gmail and Calendar sources need a ``check`` command
  that calls the remote service without fetching the brief; it runs before the
  fetch and the digest of what it prints (the signed-in account and proof that
  the grant still reads what the brief reads) is stored with the snapshot. A
  snapshot is deleted before use when it expired, a source changed or left the
  edition, a file source is gone, or a ``check`` fails, is missing, times out
  or prints something else (another account, a narrower grant).
* ``adopt`` saves only the chosen template. Nothing here schedules a job.

Exit codes: 0 ok, 2 refused or bad input, 1 other failure.
Stdlib only; runs on Linux, macOS and Windows.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

MAX_SOURCES = 8
MAX_OUTPUT_BYTES = 2 * 1024 * 1024
MAX_ERROR_BYTES = 64 * 1024
SOURCE_TIMEOUT = 60
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,40}$")
ROLES = ("inbox", "schedule", "commitments", "interests")
# Kinds whose snapshot holds account data -> a check that asks that same service
# (google-workspace scripts) without fetching the brief again. Its output must
# name the account so a replay can tell the same grant from a replaced one.
PROTECTED_KINDS = {"gmail": "google_api.py gmail access",
                   "calendar": "google_api.py calendar access"}
DEFAULT_TEMPLATE = {
    "max_items": 5,
    "max_watch": 3,
    "decide": [{"roles": ["commitments", "schedule"]}, {"due_within_hours": 24},
               {"labels": ["IMPORTANT"]}],
    "urgent": [],
    "exclude": [{"name": "promotions", "labels": ["CATEGORY_PROMOTIONS", "CATEGORY_SOCIAL"]}],
    "quiet_day": "Quiet day: nothing needs a decision.",
}


class Refused(Exception):
    """A request the helper will not carry out (exit 2)."""


def _home() -> Path:
    val = os.environ.get("HERMES_HOME", "").strip()
    return Path(val) if val else Path.home() / ".hermes"


def _state_dir(edition: dict) -> Path:
    return _home() / "briefs" / edition["name"]


def _shown(path: Path) -> str:
    """Path for display, with the home directory folded to ``~``."""
    try:
        return "~/" + path.relative_to(Path.home()).as_posix()
    except ValueError:
        return str(path)


def _read_json(path: str | Path, what: str):
    try:
        return json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise Refused(f"cannot read {what} {path}: {exc}") from exc


# ── edition and template ──────────────────────────────────────────────────

def _argv(value, label: str) -> list[str]:
    if not (isinstance(value, list) and value and all(isinstance(p, str) for p in value)):
        raise Refused(f"{label} must be a non-empty list of strings (no shell command lines)")
    return value


def _check_source(src, seen: set) -> dict:
    if not isinstance(src, dict):
        raise Refused("each source must be an object")
    name, kind = src.get("name", ""), src.get("kind", "")
    if not NAME_RE.match(str(name)) or name in seen:
        raise Refused(f"source name {name!r} is missing, invalid or repeated")
    if kind not in ADAPTERS:
        raise Refused(f"source {name!r}: kind {kind!r} is not readable here "
                      f"(allowed: {', '.join(sorted(ADAPTERS))})")
    if ("run" in src) == ("file" in src):
        raise Refused(f"source {name!r} needs exactly one of 'run' or 'file'")
    if "run" in src:
        _argv(src["run"], f"source {name!r} run")
    if "check" in src:
        _argv(src["check"], f"source {name!r} check")
    role = src.get("role", ADAPTERS[kind][1])
    if role not in ROLES:
        raise Refused(f"source {name!r}: role must be one of {', '.join(ROLES)}")
    seen.add(name)
    return dict(src, role=role)


def _edition_name(data) -> str:
    if not isinstance(data, dict) or not NAME_RE.match(str(data.get("name", ""))):
        raise Refused("edition needs a 'name' of lowercase letters, digits, '-' or '_'")
    return data["name"]


def load_edition(path: str, *, min_sources: int = 1) -> dict:
    """Read and check an edition. ``min_sources=0`` lets a snapshot reader see
    that every source left, so it can delete the snapshot instead of refusing."""
    data = _read_json(path, "edition")
    _edition_name(data)
    sources = data.get("sources")
    if not isinstance(sources, list) or not min_sources <= len(sources) <= MAX_SOURCES:
        raise Refused(f"edition needs 1 to {MAX_SOURCES} sources")
    seen: set = set()
    return {"name": data["name"], "title": str(data.get("title") or f"{data['name']} edition"),
            "base": str(Path(path).expanduser().resolve().parent),
            "sources": [_check_source(s, seen) for s in sources]}


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_words(value) -> bool:
    return (isinstance(value, list) and bool(value)
            and all(isinstance(v, str) and v.strip() for v in value))


# rule key -> (value check, what the value must be)
RULE_VALUES = {
    "name": (lambda v: isinstance(v, str) and bool(v.strip()), "a label"),
    "sources": (_is_words, "a list of strings"),
    "roles": (_is_words, "a list of strings"),
    "kinds": (_is_words, "a list of strings"),
    "labels": (_is_words, "a list of strings"),
    "keywords": (_is_words, "a list of strings"),
    "from_contains": (_is_words, "a list of strings"),
    "due_within_hours": (lambda v: _is_number(v) and v >= 0, "a number of hours"),
    "min_priority": (lambda v: isinstance(v, int) and not isinstance(v, bool), "a whole number"),
    "urgent": (lambda v: isinstance(v, bool), "true or false"),
}


def _check_rules(rules, field: str) -> list[dict]:
    if not isinstance(rules, list) or not all(isinstance(r, dict) for r in rules):
        raise Refused(f"template '{field}' must be a list of rule objects")
    for rule in rules:
        unknown = set(rule) - set(RULE_VALUES)
        if unknown:
            raise Refused(f"template '{field}' rule has unknown keys: {', '.join(sorted(unknown))}")
        for key, value in rule.items():
            valid, want = RULE_VALUES[key]
            if not valid(value):
                raise Refused(f"template '{field}' rule '{key}' must be {want}, got {value!r}")
    return rules


def check_template(data) -> dict:
    if not isinstance(data, dict):
        raise Refused("template must be an object")
    tpl = dict(DEFAULT_TEMPLATE, **data)
    for key in ("max_items", "max_watch"):
        value = tpl[key]
        if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= 25:
            raise Refused(f"template '{key}' must be a whole number from 0 to 25")
    for key in ("decide", "urgent", "exclude"):
        _check_rules(tpl[key], key)
    if not isinstance(tpl["quiet_day"], str) or not tpl["quiet_day"].strip():
        raise Refused("template 'quiet_day' must be a sentence")
    return tpl


def load_template(path: str | None, edition: dict) -> tuple[dict, str]:
    if path:
        return check_template(_read_json(path, "template")), Path(path).name
    adopted = _state_dir(edition) / "template.json"
    if adopted.is_file():
        return check_template(_read_json(adopted, "template")), "adopted template"
    return check_template({}), "default template"


# ── fetching and adapters ─────────────────────────────────────────────────

def _last_line(text: str, *, first: bool = False) -> str:
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    return (lines[0 if first else -1] if lines else "no error output")[:200]


def _failure(returncode: int, stdout: str, stderr: str) -> str:
    # A traceback ends with the error; a tool's own message leads with it.
    text = stderr if stderr.strip() else stdout
    return f"exit {returncode}: {_last_line(text, first='Traceback' not in text)}"


class TooLarge(Exception):
    """Source output passed MAX_OUTPUT_BYTES while it was being read."""


def _pump(stream, limit: int, out: dict, key: str, proc=None) -> None:
    """Read ``stream`` keeping at most ``limit`` bytes. Past the limit, kill
    ``proc`` (source output) or keep draining and drop the rest (error text)."""
    data = bytearray()
    while chunk := stream.read(65536):
        room = limit - len(data)
        if len(chunk) > room:
            data += chunk[:max(room, 0)]
            if proc is not None:
                out["over"] = True
                proc.kill()
                break
            continue
        data += chunk
    out[key] = bytes(data).decode("utf-8", errors="replace")


def _run_argv(argv: list[str], cwd: str) -> tuple[int, str, str]:
    """Run argv in ``cwd`` (the edition's directory) with bounded output; raise
    TooLarge, OSError or TimeoutExpired. A ``~/`` argument is expanded, so an
    edition file need not embed the home path."""
    argv = [os.path.expanduser(a) if a.startswith("~/") else a for a in argv]
    proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, cwd=cwd)
    got: dict = {"stdout": "", "stderr": ""}
    pumps = [threading.Thread(target=_pump, daemon=True,
                              args=(proc.stdout, MAX_OUTPUT_BYTES, got, "stdout", proc)),
             threading.Thread(target=_pump, daemon=True,
                              args=(proc.stderr, MAX_ERROR_BYTES, got, "stderr"))]
    for t in pumps:
        t.start()
    try:
        returncode = proc.wait(timeout=SOURCE_TIMEOUT)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        raise
    finally:
        for t in pumps:
            t.join(timeout=5)
    if got.get("over"):
        raise TooLarge
    return returncode, got["stdout"], got["stderr"]


def _source_file(path: str, base: str) -> Path:
    # A relative path belongs to the edition's directory, as approved.
    return Path(base) / Path(path).expanduser()


def _read_file(path: Path) -> str:
    with path.open("rb") as fh:
        data = fh.read(MAX_OUTPUT_BYTES + 1)
    if len(data) > MAX_OUTPUT_BYTES:
        raise TooLarge
    return data.decode("utf-8")


def fetch(src: dict, base: str) -> dict:
    """Read one source; failures come back as data so the brief can name them."""
    try:
        if "file" in src:
            raw = _read_file(_source_file(src["file"], base))
        else:
            returncode, raw, err = _run_argv(src["run"], base)
            if returncode != 0:
                return {"ok": False, "error": _failure(returncode, raw, err)}
    except TooLarge:
        return {"ok": False, "error": "output larger than 2 MB"}
    except (OSError, subprocess.TimeoutExpired, UnicodeDecodeError) as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {_last_line(str(exc))}"}
    return {"ok": True, "raw": raw}


def _json_list(raw: str) -> list:
    """A JSON list of objects, or an object wrapping one under ``items``/``tasks``.
    Anything else (an API error object, a stray string row) fails the source."""
    data = json.loads(raw)
    if isinstance(data, dict):
        wrapped = [k for k in ("items", "tasks") if isinstance(data.get(k), list)]
        if not wrapped:
            keys = ", ".join(sorted(map(str, data))[:4]) or "none"
            raise ValueError(f"expected a JSON list, got an object (keys: {keys})")
        data = data[wrapped[0]]
    if not isinstance(data, list):
        raise ValueError("expected a JSON list")
    for n, row in enumerate(data, 1):
        if not isinstance(row, dict):
            raise ValueError(f"row {n} is {type(row).__name__}, not an object")
    return data


def _parse_due(value) -> dt.datetime | None:
    if not value:
        return None
    try:
        when = dt.datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return when if when.tzinfo else when.replace(tzinfo=dt.UTC)


def _gmail(raw: str) -> list[dict]:
    return [{"id": r.get("id", ""), "title": r.get("subject") or "(no subject)",
             "from": r.get("from", ""), "labels": r.get("labels") or [],
             "detail": r.get("snippet", ""),
             "url": f"https://mail.google.com/mail/u/0/#all/{r.get('threadId') or r.get('id')}"}
            for r in _json_list(raw)]


def _calendar(raw: str) -> list[dict]:
    return [{"id": r.get("id", ""), "title": r.get("summary") or "(no title)",
             "due": r.get("start"), "url": r.get("htmlLink", ""),
             "detail": r.get("location", ""),
             "labels": ["tentative"] if r.get("status") == "tentative" else []}
            for r in _json_list(raw) if r.get("status") != "cancelled"]


def _kanban(raw: str) -> list[dict]:
    return [{"id": r.get("id", ""), "title": r.get("title") or "(untitled task)",
             "priority": r.get("priority") or 0, "labels": [str(r.get("status") or "")],
             "detail": r.get("assignee") or "", "ref": f"kanban:{r.get('id', '')}"}
            for r in _json_list(raw) if r.get("status") not in ("done", "archived")]


def _items(raw: str) -> list[dict]:
    return [{"id": str(r.get("id") or i), "title": str(r.get("title") or "(untitled)"),
             "url": r.get("url", ""), "due": r.get("due"), "urgent": bool(r.get("urgent")),
             "labels": r.get("labels") or [], "priority": r.get("priority") or 0,
             "detail": r.get("note", "")}
            for i, r in enumerate(_json_list(raw), 1)]


def _lines(raw: str) -> list[dict]:
    rows = [ln.strip() for ln in raw.splitlines()]
    return [{"id": str(i), "title": ln, "ref": f"line {i}"}
            for i, ln in enumerate(rows, 1) if ln and not ln.startswith("#")]


# kind -> (parser, default role)
ADAPTERS = {
    "gmail": (_gmail, "inbox"),
    "calendar": (_calendar, "schedule"),
    "kanban": (_kanban, "commitments"),
    "items": (_items, "inbox"),
    "lines": (_lines, "interests"),
}


def _check_row(n: int, row: dict) -> dict:
    labels = row.get("labels")
    if not (isinstance(labels, list) and all(isinstance(x, str) for x in labels)):
        raise ValueError(f"row {n}: labels must be a list of strings")
    if not (isinstance(row.get("priority", 0), int) and not isinstance(row.get("priority"), bool)):
        raise ValueError(f"row {n}: priority must be a whole number")
    row["title"], row["id"] = str(row["title"]), str(row["id"])
    return row


def collect(edition: dict, fetched: dict) -> tuple[list[dict], list[dict]]:
    """Turn fetched raw output into items plus one status row per source."""
    items, status = [], []
    for order, src in enumerate(edition["sources"]):
        got = fetched[src["name"]]
        if got["ok"]:
            try:
                rows = [_check_row(n, dict({"labels": []}, **row))
                        for n, row in enumerate(ADAPTERS[src["kind"]][0](got["raw"]), 1)]
            except (ValueError, TypeError, AttributeError) as exc:
                got = {"ok": False, "error": f"unreadable {src['kind']} output: {_last_line(str(exc))}"}
        if not got["ok"]:
            status.append({"name": src["name"], "ok": False, "error": got["error"]})
            continue
        status.append({"name": src["name"], "ok": True, "count": len(rows)})
        for row in rows:
            row.update(source=src["name"], role=src["role"], kind=src["kind"], order=order,
                       due=_parse_due(row.get("due")))
            row.setdefault("ref", f"{src['name']}:{row['id']}")
            items.append(row)
    return items, status


# ── the decision budget ───────────────────────────────────────────────────

def _any_in(wanted, values) -> bool:
    have = {str(v).lower() for v in values}
    return any(str(w).lower() in have for w in wanted)


def _contains(needles, text: str) -> bool:
    text = text.lower()
    return any(str(n).lower() in text for n in needles)


RULE_TESTS = {
    "sources": lambda want, it, now: it["source"] in want,
    "roles": lambda want, it, now: it["role"] in want,
    "kinds": lambda want, it, now: it["kind"] in want,
    "labels": lambda want, it, now: _any_in(want, it.get("labels") or []),
    "keywords": lambda want, it, now: _contains(want, f"{it['title']} {it.get('detail', '')}"),
    "from_contains": lambda want, it, now: _contains(want, it.get("from", "")),
    "due_within_hours": lambda want, it, now: (
        it["due"] is not None and it["due"] <= now + dt.timedelta(hours=float(want))),
    "min_priority": lambda want, it, now: (it.get("priority") or 0) >= want,
    "urgent": lambda want, it, now: bool(it.get("urgent")) == bool(want),
}


def matches(rule: dict, item: dict, now: dt.datetime) -> bool:
    keys = [k for k in rule if k != "name"]
    return bool(keys) and all(RULE_TESTS[k](rule[k], item, now) for k in keys)


def _rank(item: dict):
    far = dt.datetime.max.replace(tzinfo=dt.UTC)
    return (not item["urgent"], item["due"] or far, item["order"])


def compose(items: list[dict], tpl: dict, now: dt.datetime) -> dict:
    decisions, watch, filtered, other = [], [], {}, 0
    for item in items:
        item["urgent"] = bool(item.get("urgent")) or any(matches(r, item, now) for r in tpl["urgent"])
        excluded = None if item["urgent"] else next(
            (r for r in tpl["exclude"] if matches(r, item, now)), None)
        if excluded is not None:
            label = excluded.get("name") or "excluded"
            filtered[label] = filtered.get(label, 0) + 1
        elif item["urgent"] or any(matches(r, item, now) for r in tpl["decide"]):
            decisions.append(item)
        elif item["role"] == "interests":
            watch.append(item)
        else:
            other += 1
    decisions.sort(key=_rank)
    cap = tpl["max_items"]
    over = decisions[cap:]
    return {"shown": decisions[:cap], "over_urgent": [d for d in over if d["urgent"]],
            "held": sum(1 for d in over if not d["urgent"]), "total": len(decisions),
            "watch": watch[:tpl["max_watch"]], "watch_held": max(0, len(watch) - tpl["max_watch"]),
            "filtered": filtered, "other": other}


# ── rendering ─────────────────────────────────────────────────────────────

def _line(item: dict) -> str:
    bits = [f"[{item['source']}] {item['title']}"]
    if item["due"] is not None:
        bits.append(item["due"].strftime("%Y-%m-%d %H:%M"))
    bits.append(item.get("url") or item["ref"])
    return " — ".join(bits)


def _filtered_text(result: dict) -> str:
    parts = [f"{n} {label}" for label, n in sorted(result["filtered"].items())]
    if result["other"]:
        parts.append(f"{result['other']} not decisions")
    return ", ".join(parts) if parts else "nothing"


def _source_text(row: dict) -> str:
    return f"{row['name']} ok ({row['count']})" if row["ok"] else f"{row['name']} FAILED ({row['error']})"


def _decision_lines(result: dict, cap: int) -> list[str]:
    out = [f"Decisions ({len(result['shown'])} of {result['total']}, limit {cap})"]
    out += [f"{i}. {'! ' if d['urgent'] else ''}{_line(d)}" for i, d in enumerate(result["shown"], 1)]
    if result["over_urgent"]:
        out.append(f"Urgent, over the limit of {cap} (shown anyway):")
        start = len(result["shown"]) + 1
        out += [f"{i}. ! {_line(d)}" for i, d in enumerate(result["over_urgent"], start)]
    if result["held"]:
        out.append(f"+{result['held']} more decisions held back by the limit of {cap}.")
    return out


def render(edition: dict, tpl: dict, result: dict, status: list[dict], now: dt.datetime) -> str:
    failed = [s for s in status if not s["ok"]]
    if not result["total"] and not result["watch"] and not failed:
        read = sum(s["count"] for s in status)
        return f"{tpl['quiet_day']} Read {read} items from {len(status)} sources; filtered {_filtered_text(result)}.\n"
    out = [f"{edition['title']} — {now.strftime('%Y-%m-%d')}",
           "Sources: " + " · ".join(_source_text(s) for s in status), ""]
    if result["total"]:
        out += _decision_lines(result, tpl["max_items"])
    elif failed:
        # Not a quiet day: a source that did not answer may hold the decisions.
        out.append(f"No decisions from the sources that answered; {len(failed)} failed "
                   "(named above), so this brief may be incomplete.")
    else:
        out.append(tpl["quiet_day"])
    if result["watch"]:
        out += ["", f"Watchlist ({len(result['watch'])})"] + [f"- {_line(w)}" for w in result["watch"]]
        if result["watch_held"]:
            out.append(f"+{result['watch_held']} more on the watchlist.")
    out += ["", f"Filtered: {_filtered_text(result)}."]
    return "\n".join(out) + "\n"


# ── snapshots ─────────────────────────────────────────────────────────────

def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()


def _snapshot_path(edition: dict) -> Path:
    return _state_dir(edition) / "snapshot.json"


def _write_private(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)


def _wall_clock() -> dt.datetime:
    # Snapshot lifetime always runs on the real clock; --now only moves due windows.
    return dt.datetime.now(dt.UTC)


def take_snapshot(edition: dict, ttl_hours: float) -> dict:
    if not 0 < ttl_hours <= 72:
        raise Refused("--ttl-hours must be more than 0 and at most 72")
    unchecked = [s for s in edition["sources"] if s["kind"] in PROTECTED_KINDS and "check" not in s]
    if unchecked:
        src = unchecked[0]
        raise Refused(f"source {src['name']!r} needs a 'check' command that asks the {src['kind']} "
                      f"service (google-workspace: {PROTECTED_KINDS[src['kind']]}) before its "
                      "data can be snapshotted")
    access = {s["name"]: None for s in edition["sources"]}
    for src in (s for s in edition["sources"] if "check" in s):
        problem, access[src["name"]] = _check_access(src, edition["base"])
        if problem:
            raise Refused(f"{problem}; nothing was snapshotted")
        if src["kind"] in PROTECTED_KINDS and not (access[src["name"]] or "").startswith("account:"):
            raise Refused(f"source {src['name']!r} check must print a JSON object naming the "
                          f"account it reads (google-workspace: {PROTECTED_KINDS[src['kind']]})")
    now = _wall_clock()
    snap = {"edition": edition["name"], "created_at": now.isoformat(),
            "expires_at": (now + dt.timedelta(hours=ttl_hours)).isoformat(),
            "sources": {s["name"]: dict(fetch(s, edition["base"]), digest=_digest([edition["base"], s]),
                                        access=access[s["name"]])
                        for s in edition["sources"]}}
    _write_private(_snapshot_path(edition), json.dumps(snap))
    return snap


def _discard(path: Path, why: str):
    path.unlink(missing_ok=True)
    raise Refused(f"{why}; the snapshot was deleted. Run `snapshot` again to rehearse.")


def _check_access(src: dict, base: str) -> tuple[str | None, str | None]:
    """Run the source's check -> (problem, digest of what it printed or None)."""
    if "file" in src and not os.access(_source_file(src["file"], base), os.R_OK):
        return f"source {src['name']!r} file is gone or unreadable", None
    if "check" not in src:
        return None, None
    try:
        returncode, out, _ = _run_argv(src["check"], base)
    except (OSError, subprocess.TimeoutExpired, TooLarge) as exc:
        return f"access to source {src['name']!r} could not be checked ({type(exc).__name__})", None
    if returncode != 0:
        return f"access to source {src['name']!r} lapsed (check exit {returncode})", None
    return None, _identity(out)


def _identity(out: str) -> str | None:
    """What a replay compares. Output that is one JSON object naming an account is
    compared as that object (Gmail/Calendar checks must print one, so changing status
    text such as a token-refresh notice can never be what is compared); any other
    non-empty output is compared as text."""
    try:
        data = json.loads(out)
    except ValueError:
        data = None
    if isinstance(data, dict) and data.get("account"):
        return "account:" + _digest(data)
    return _digest(out.strip()) if out.strip() else None


def _access_problem(src: dict, base: str, stored: dict) -> str | None:
    problem, access = _check_access(src, base)
    if problem is None and access != stored.get("access"):
        problem = (f"access to source {src['name']!r} changed since the snapshot "
                   "(another account or a different grant)")
    return problem


def _snapshot_problem(edition: dict, snap: dict) -> str | None:
    expires = _parse_due(snap.get("expires_at"))
    if expires is None or expires <= _wall_clock():
        return "the snapshot expired"
    stored = snap.get("sources") or {}
    current = {s["name"]: s for s in edition["sources"]}
    gone = sorted(set(stored) - set(current))
    if gone:
        return f"source {gone[0]!r} left the edition"
    for name, src in current.items():
        if name not in stored or stored[name].get("digest") != _digest([edition["base"], src]):
            return f"source {name!r} changed since the snapshot"
    for src in edition["sources"]:
        problem = _access_problem(src, edition["base"], stored[src["name"]])
        if problem:
            return problem
    return None


def load_snapshot(edition: dict) -> dict:
    path = _snapshot_path(edition)
    if not path.is_file():
        raise Refused("no snapshot for this edition; snapshots are opt-in, run `snapshot` first")
    try:
        snap = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        _discard(path, "the snapshot is unreadable")
    # Check current consent before an old edition can run even its access probes.
    if not _is_approved(edition):
        _discard(path, "this source list is not approved")
    problem = _snapshot_problem(edition, snap)
    if problem:
        _discard(path, problem)
    return snap


# ── approval of the source list ───────────────────────────────────────────

def _reads(edition: dict) -> list[str]:
    out = [f"  (relative paths resolve from {_shown(Path(edition['base']))})"]
    for s in edition["sources"]:
        what = f"file {s['file']}" if "file" in s else "run " + " ".join(s["run"])
        out.append(f"  {s['name']} ({s['kind']}): {what}")
        if "check" in s:
            out.append(f"    access check: {' '.join(s['check'])}")
    return out


def _sources_digest(edition: dict) -> str:
    return _digest({"base": edition["base"], "sources": edition["sources"]})


def _is_approved(edition: dict) -> bool:
    path = _state_dir(edition) / "approved.json"
    try:
        approved = json.loads(path.read_text(encoding="utf-8")).get("sources_digest")
    except (OSError, ValueError, AttributeError):
        approved = None
    return approved == _sources_digest(edition)


def require_approved(edition: dict) -> None:
    if not _is_approved(edition):
        raise Refused("this source list is not approved. Show the user what it reads, then run "
                      "`approve` once they agree:\n" + "\n".join(_reads(edition)))


# ── commands ──────────────────────────────────────────────────────────────

def _fetched(edition: dict, args) -> dict:
    if getattr(args, "from_snapshot", False):
        return load_snapshot(edition)["sources"]
    require_approved(edition)
    return {s["name"]: fetch(s, edition["base"]) for s in edition["sources"]}


def cmd_approve(args, now: dt.datetime) -> int:
    edition = load_edition(args.edition)
    target = _state_dir(edition) / "approved.json"
    if not _is_approved(edition):
        _snapshot_path(edition).unlink(missing_ok=True)
    _write_private(target, json.dumps({"sources_digest": _sources_digest(edition)}) + "\n")
    print("\n".join([f"Approved {len(edition['sources'])} sources for {edition['name']}; "
                      "only these are read:"] + _reads(edition)))
    return 0


def cmd_preview(args, now: dt.datetime) -> int:
    edition = load_edition(args.edition, min_sources=0 if args.from_snapshot else 1)
    tpl, _ = load_template(args.template, edition)
    items, status = collect(edition, _fetched(edition, args))
    sys.stdout.write(render(edition, tpl, compose(items, tpl, now), status, now))
    return 0


def cmd_snapshot(args, now: dt.datetime) -> int:
    edition = load_edition(args.edition)
    require_approved(edition)
    snap = take_snapshot(edition, args.ttl_hours)
    ok = sum(1 for s in snap["sources"].values() if s["ok"])
    print(f"Snapshot of {ok}/{len(snap['sources'])} sources saved until {snap['expires_at']} "
          f"at {_shown(_snapshot_path(edition))}.")
    return 0


def _visible(result: dict) -> list[dict]:
    return result["shown"] + result["over_urgent"]


def _key(item: dict) -> tuple[str, str]:
    # Identity is (source, id): display refs such as "line 1" repeat across sources.
    return item["source"], item["id"]


def _diff_lines(a: list[dict], b: list[dict]) -> list[str]:
    pos_a = {_key(d): i for i, d in enumerate(a, 1)}
    pos_b = {_key(d): i for i, d in enumerate(b, 1)}
    added = [d for d in b if _key(d) not in pos_a]
    dropped = [d for d in a if _key(d) not in pos_b]
    # Reranked = order changed among items both briefs show, so a drop alone moves nothing.
    common_a = {key: i for i, key in enumerate((k for k in pos_a if k in pos_b), 1)}
    common_b = {key: i for i, key in enumerate((k for k in pos_b if k in pos_a), 1)}
    moved = [d for d in b if _key(d) in common_a and common_a[_key(d)] != common_b[_key(d)]]
    out = [f"Added ({len(added)})"] + [f"+ {_line(d)}" for d in added]
    out += [f"Dropped ({len(dropped)})"] + [f"- {_line(d)}" for d in dropped]
    out += [f"Reranked ({len(moved)})"]
    out += [f"~ {_line(d)} (#{common_a[_key(d)]} -> #{common_b[_key(d)]} among shared items)" for d in moved]
    return out


def cmd_rehearse(args, now: dt.datetime) -> int:
    edition = load_edition(args.edition, min_sources=0)
    if len(args.template) != 2:
        raise Refused("rehearse compares exactly two templates: --template A --template B")
    snap = load_snapshot(edition)
    runs = []
    for path in args.template:
        tpl, label = load_template(path, edition)
        items, status = collect(edition, snap["sources"])
        runs.append((label, tpl, compose(items, tpl, now), status))
    (la, _, ra, _), (lb, tb, rb, sb) = runs
    out = [f"Rehearsal on the snapshot from {snap['created_at']} (expires {snap['expires_at']}); "
           "no source was fetched.",
           f"A: {la} — {len(_visible(ra))} decisions shown",
           f"B: {lb} — {len(_visible(rb))} decisions shown", ""]
    out += _diff_lines(_visible(ra), _visible(rb))
    out += ["", f"--- B preview ({lb}) ---", render(edition, tb, rb, sb, now)]
    sys.stdout.write("\n".join(out))
    return 0


def cmd_adopt(args, now: dt.datetime) -> int:
    edition = load_edition(args.edition)
    data = _read_json(args.template, "template")
    check_template(data)
    target = _state_dir(edition) / "template.json"
    _write_private(target, json.dumps(data, indent=2) + "\n")
    print(f"Adopted {Path(args.template).name} as the template for {edition['name']} ({_shown(target)}). "
          "No job was scheduled.")
    return 0


def cmd_forget(args, now: dt.datetime) -> int:
    # Deleting needs only the edition's name, so it works after every source is removed.
    name = args.name or _edition_name(_read_json(args.edition, "edition"))
    path = _snapshot_path({"name": _edition_name({"name": name})})
    existed = path.is_file()
    path.unlink(missing_ok=True)
    print("Snapshot deleted." if existed else "No snapshot to delete.")
    return 0


COMMANDS = {"approve": cmd_approve, "preview": cmd_preview, "snapshot": cmd_snapshot,
            "rehearse": cmd_rehearse, "adopt": cmd_adopt, "forget": cmd_forget}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in COMMANDS:
        p = sub.add_parser(name)
        if name == "forget":
            which = p.add_mutually_exclusive_group(required=True)
            which.add_argument("--edition", help="edition JSON file")
            which.add_argument("--name", help="edition name (no file needed)")
        else:
            p.add_argument("--edition", required=True, help="edition JSON file")
        p.add_argument("--now", help="ISO time for due windows (default: current time); "
                                     "snapshot expiry always uses the real clock")
        if name in ("preview", "adopt"):
            p.add_argument("--template", required=name == "adopt", help="template JSON file")
        if name == "preview":
            p.add_argument("--from-snapshot", action="store_true",
                           help="use the saved snapshot instead of fetching")
        if name == "rehearse":
            p.add_argument("--template", action="append", default=[], help="give twice: A then B")
        if name == "snapshot":
            p.add_argument("--ttl-hours", type=float, default=24.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    now = _parse_due(args.now) if args.now else dt.datetime.now(dt.UTC)
    try:
        if now is None:
            raise Refused(f"--now must be an ISO time, got {args.now!r}")
        return COMMANDS[args.command](args, now)
    except Refused as exc:
        sys.stderr.write(f"refused: {exc}\n")
        return 2


if __name__ == "__main__":
    sys.exit(main())
