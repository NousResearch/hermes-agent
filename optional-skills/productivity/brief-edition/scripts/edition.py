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
  that calls the remote service. A snapshot is deleted before use when it
  expired, a source changed or left the edition, a file source is gone, or a
  ``check`` fails, is missing or times out.
* ``adopt`` saves only the chosen template. Nothing here schedules a job.
* ``steer`` adds a topic instruction for one edition of this brief (``--once``)
  or until removed (``--keep``). Matching items count as decisions and rank
  first. ``issue`` is the edition the user actually gets: it uses a one-off
  instruction only when every source answered, so a failed draft keeps it for
  the next try. Nothing is written to memory, the template or another brief.
* ``vote`` records a thumbs up or down on one item of the last issued edition.
  Votes are kept apart from the approved source list; topic weights (an
  item's labels) are derived from them each time a brief is composed and
  printed beside it. ``feedback`` lists them, ``--undo`` drops the latest and
  ``--clear`` drops all, which returns the ordering to the baseline.
* An ``items`` row may name the kanban task or tracked goal it serves
  (``goal``, the stable id). When a goal source of the same edition (``kanban``,
  or ``goals`` reading ``hermes goals list --all --json``) reports that id done,
  archived or retired, the row is dropped and tallied, unless it asks for a
  look back (``review: true``). Matching is by id only, never by words in the
  title. ``screen`` answers the same question for goal ids before any research
  starts, and ``issue`` reads the goal sources a second time just before it
  publishes, so a goal finished while the edition was being fetched still counts.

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
# (google-workspace scripts) without fetching the brief again.
PROTECTED_KINDS = {"gmail": "google_api.py gmail labels",
                   "calendar": "setup.py --check-live (it calls Calendar)"}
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


def _goals(raw: str) -> list[dict]:
    # ``hermes goals list --all --json``: tracked goals keyed by a stable id. Open ones are commitments.
    return [{"id": r.get("id", ""), "title": r.get("title") or "(untitled goal)",
             "labels": [str(r.get("status") or "")], "detail": r.get("intent") or "",
             "ref": f"goal:{r.get('id', '')}"}
            for r in _json_list(raw) if r.get("status") == "active" and r.get("kind", "goal") == "goal"]


def _items(raw: str) -> list[dict]:
    return [{"id": str(r.get("id") or i), "title": str(r.get("title") or "(untitled)"),
             "url": r.get("url", ""), "due": r.get("due"), "urgent": bool(r.get("urgent")),
             "labels": r.get("labels") or [], "priority": r.get("priority") or 0,
             "detail": r.get("note", ""), "goal": str(r.get("goal") or ""),
             "review": bool(r.get("review"))}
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
    "goals": (_goals, "commitments"),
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


# goal source kind -> statuses that mean the goal is finished
CLOSED_STATUS = {"kanban": ("done", "archived"), "goals": ("done", "retired")}


def _goal_sources(edition: dict) -> list[dict]:
    return [s for s in edition["sources"] if s["kind"] in CLOSED_STATUS]


def goal_states(edition: dict, fetched: dict) -> dict[str, tuple[str, str]]:
    """Stable goal id -> (status, source name) from every goal source that answered."""
    states: dict[str, tuple[str, str]] = {}
    for src in _goal_sources(edition):
        got = fetched.get(src["name"])
        if not got or not got["ok"]:
            continue
        try:
            rows = _json_list(str(got["raw"]))
        except ValueError:
            continue
        for r in rows:
            if r.get("id") is not None:
                states[str(r["id"])] = (str(r.get("status") or ""), src["name"])
    return states


def _closed_goals(edition: dict, fetched: dict) -> set[str]:
    """Ids a goal source of this edition reports finished."""
    kinds = {s["name"]: s["kind"] for s in edition["sources"]}
    return {gid for gid, (status, name) in goal_states(edition, fetched).items()
            if status in CLOSED_STATUS[kinds[name]]}


def _mark_closed(items: list[dict], closed: set[str]) -> None:
    for row in items:
        row["goal_closed"] = bool(row.get("goal")) and row["goal"] in closed


def collect(edition: dict, fetched: dict) -> tuple[list[dict], list[dict]]:
    """Turn fetched raw output into items plus one status row per source. An item
    naming a ``goal`` that a kanban source reports closed is marked, by id only."""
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
    _mark_closed(items, _closed_goals(edition, fetched))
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
    return (not item["urgent"], -item.get("steered", 0), -item.get("weight", 0),
            item["due"] or far, item["order"])


def compose(items: list[dict], tpl: dict, now: dt.datetime, lean: dict | None = None) -> dict:
    decisions, watch, filtered, other = [], [], {}, 0
    lean = lean or {"steers": [], "weights": {}, "items": {}}
    for item in items:
        if item.get("goal_closed") and not item.get("review"):
            filtered["for finished goals"] = filtered.get("for finished goals", 0) + 1
            continue
        item["urgent"] = bool(item.get("urgent")) or any(matches(r, item, now) for r in tpl["urgent"])
        item["steered"] = _steer_score(item, lean["steers"])
        item["weight"] = _weight(item, lean)
        excluded = None if item["urgent"] or item["steered"] else next(
            (r for r in tpl["exclude"] if matches(r, item, now)), None)
        if excluded is not None:
            label = excluded.get("name") or "excluded"
            filtered[label] = filtered.get(label, 0) + 1
        elif item["urgent"] or item["steered"] or any(matches(r, item, now) for r in tpl["decide"]):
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


# ── steering and feedback (per brief, per profile) ────────────────────────

STEER_MODES = {"once": ("this edition only", 2), "keep": ("until removed", 1)}
STOPWORDS = {"the", "and", "for", "about", "with", "more", "less", "any", "this", "that", "only"}
MAX_STEERS = 10


def _words(text: str) -> set[str]:
    return {w.rstrip("s") for w in re.findall(r"[a-z0-9]+", text.lower())
            if len(w) >= 3 and w not in STOPWORDS}


def topics(item: dict) -> list[str]:
    """What a vote on this item says something about: its labels, else its source."""
    labels = sorted({str(x).strip().lower() for x in item.get("labels") or [] if str(x).strip()})
    return labels or [f"source:{item['source']}"]


def _steer_score(item: dict, steers: list[dict]) -> int:
    have = _words(" ".join([item["title"], str(item.get("detail", "")), str(item.get("from", "")),
                            *map(str, item.get("labels") or [])]))
    return sum(STEER_MODES[s["mode"]][1] for s in steers if _words(s["text"]) & have)


def _weight(item: dict, lean: dict) -> int:
    return (sum(lean["weights"].get(t, 0) for t in topics(item))
            + lean["items"].get(f"{item['source']}:{item['id']}", 0))


def _load_list(edition: dict, filename: str, key: str) -> list[dict]:
    path = _state_dir(edition) / filename
    if not path.is_file():
        return []
    data = _read_json(path, filename)
    rows = data.get(key) if isinstance(data, dict) else None
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise Refused(f"{_shown(path)} is malformed; delete it to start over")
    return rows


def _save_list(edition: dict, filename: str, key: str, rows: list[dict]) -> None:
    _write_private(_state_dir(edition) / filename, json.dumps({key: rows}, indent=2) + "\n")


def topic_weights(votes: list[dict]) -> dict[str, int]:
    weights: dict[str, int] = {}
    for v in votes:
        for t in v["topics"]:
            weights[t] = weights.get(t, 0) + v["vote"]
    return {t: w for t, w in weights.items() if w}


def load_lean(edition: dict) -> dict:
    votes = _load_list(edition, "feedback.json", "votes")
    return {"steers": _load_list(edition, "steering.json", "steers"), "votes": votes,
            "weights": topic_weights(votes), "items": {v["key"]: v["vote"] for v in votes}}


def _lean_lines(lean: dict) -> list[str]:
    out = []
    if lean["steers"]:
        out.append("Steered by: " + "; ".join(
            f"{s['text']} ({STEER_MODES[s['mode']][0]})" for s in lean["steers"]))
    if lean["votes"]:
        shown = ", ".join(f"{t} {w:+d}" for t, w in sorted(lean["weights"].items()))
        n = len(lean["votes"])
        out.append(f"Feedback: {shown or 'no net topic weight'} ({n} vote{'s' if n != 1 else ''}; "
                   "`feedback --clear` resets)")
    return out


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


def render(edition: dict, tpl: dict, result: dict, status: list[dict], now: dt.datetime,
           lean: dict | None = None) -> str:
    failed = [s for s in status if not s["ok"]]
    extra = _lean_lines(lean) if lean else []
    if not result["total"] and not result["watch"] and not failed:
        read = sum(s["count"] for s in status)
        quiet = f"{tpl['quiet_day']} Read {read} items from {len(status)} sources; filtered {_filtered_text(result)}."
        return "\n".join([quiet, *extra]) + "\n"
    out = [f"{edition['title']} — {now.strftime('%Y-%m-%d')}",
           "Sources: " + " · ".join(_source_text(s) for s in status), *extra, ""]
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
    now = _wall_clock()
    snap = {"edition": edition["name"], "created_at": now.isoformat(),
            "expires_at": (now + dt.timedelta(hours=ttl_hours)).isoformat(),
            "sources": {s["name"]: dict(fetch(s, edition["base"]), digest=_digest([edition["base"], s]))
                        for s in edition["sources"]}}
    _write_private(_snapshot_path(edition), json.dumps(snap))
    return snap


def _discard(path: Path, why: str):
    path.unlink(missing_ok=True)
    raise Refused(f"{why}; the snapshot was deleted. Run `snapshot` again to rehearse.")


def _access_problem(src: dict, base: str) -> str | None:
    if "file" in src and not os.access(_source_file(src["file"], base), os.R_OK):
        return f"source {src['name']!r} file is gone or unreadable"
    if "check" not in src:
        return None
    try:
        returncode, _, _ = _run_argv(src["check"], base)
    except (OSError, subprocess.TimeoutExpired, TooLarge) as exc:
        return f"access to source {src['name']!r} could not be checked ({type(exc).__name__})"
    if returncode != 0:
        return f"access to source {src['name']!r} lapsed (check exit {returncode})"
    return None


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
        problem = _access_problem(src, edition["base"])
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


def require_approved(edition: dict) -> None:
    path = _state_dir(edition) / "approved.json"
    try:
        approved = json.loads(path.read_text(encoding="utf-8")).get("sources_digest")
    except (OSError, ValueError, AttributeError):
        approved = None
    if approved != _sources_digest(edition):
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
    _write_private(target, json.dumps({"sources_digest": _sources_digest(edition)}) + "\n")
    print("\n".join([f"Approved {len(edition['sources'])} sources for {edition['name']}; "
                      "only these are read:"] + _reads(edition)))
    return 0


def cmd_preview(args, now: dt.datetime) -> int:
    edition = load_edition(args.edition, min_sources=0 if args.from_snapshot else 1)
    tpl, _ = load_template(args.template, edition)
    lean = load_lean(edition)
    items, status = collect(edition, _fetched(edition, args))
    sys.stdout.write(render(edition, tpl, compose(items, tpl, now, lean), status, now, lean))
    return 0


def cmd_issue(args, now: dt.datetime) -> int:
    """The edition the user receives. One-off steers are used up only when every
    source answered; the shown items are kept so the user can vote on them."""
    edition = load_edition(args.edition)
    tpl, _ = load_template(args.template, edition)
    lean = load_lean(edition)
    fetched = _fetched(edition, args)
    items, status = collect(edition, fetched)
    # Second goal check at publication: a goal finished while the other sources
    # were fetched (or while research ran) must not reach the delivered edition.
    recheck = {s["name"]: fetch(s, edition["base"]) for s in _goal_sources(edition)}
    _mark_closed(items, _closed_goals(edition, fetched) | _closed_goals(edition, recheck))
    result = compose(items, tpl, now, lean)
    sys.stdout.write(render(edition, tpl, result, status, now, lean))
    once = [s for s in lean["steers"] if s["mode"] == "once"]
    if not all(s["ok"] for s in status):
        if once:
            print("Not a complete edition: one-off instructions are kept for the next edition.")
        return 1
    shown = [{"key": f"{d['source']}:{d['id']}", "title": d["title"], "topics": topics(d)}
             for d in _visible(result)]
    _write_private(_state_dir(edition) / "issued.json",
                   json.dumps({"issued_at": now.isoformat(), "items": shown}, indent=2) + "\n")
    if once:
        _save_list(edition, "steering.json", "steers", [s for s in lean["steers"] if s["mode"] != "once"])
        print(f"Used {len(once)} one-off instruction{'s' if len(once) != 1 else ''}.")
    return 0


def cmd_screen(args, now: dt.datetime) -> int:
    """Before researching ideas for goals: which ids are still open. Reads only
    the edition's goal sources; a finished id is skipped unless a look back was
    asked for (``--review``). An id no goal source reports is never guessed."""
    edition = load_edition(args.edition)
    require_approved(edition)
    sources = _goal_sources(edition)
    if not sources:
        raise Refused("this edition has no goal source (kind kanban or goals) to check ids against")
    fetched = {s["name"]: fetch(s, edition["base"]) for s in sources}
    failed = [f"{s['name']} FAILED ({fetched[s['name']]['error']})" for s in sources if not fetched[s["name"]]["ok"]]
    states, kinds = goal_states(edition, fetched), {s["name"]: s["kind"] for s in sources}
    rc = 0
    for gid in args.goal:
        if gid not in states:
            if failed:
                print(f"unchecked {gid}: {'; '.join(failed)}")
                rc = 1
            else:
                print(f"unknown {gid}: no goal source reports this id")
            continue
        status, name = states[gid]
        if status not in CLOSED_STATUS[kinds[name]]:
            print(f"research {gid}: {status} ({name})")
        elif args.review:
            print(f"research {gid}: {status} ({name}), look back requested")
        else:
            print(f"skip {gid}: {status} ({name})")
    return rc


def cmd_steer(args, now: dt.datetime) -> int:
    edition = load_edition(args.edition)
    steers = _load_list(edition, "steering.json", "steers")
    text = args.once or args.keep
    if text is not None:
        if not _words(text):
            raise Refused("say what the next edition should cover, e.g. --once \"family events\"")
        if len(steers) >= MAX_STEERS:
            raise Refused(f"this brief already has {MAX_STEERS} instructions; remove one first")
        mode = "once" if args.once else "keep"
        steers.append({"id": f"st{max([int(s['id'][2:]) for s in steers] or [0]) + 1}",
                       "text": text.strip()[:200], "mode": mode, "created_at": now.isoformat()})
        _save_list(edition, "steering.json", "steers", steers)
        print(f"Saved for {edition['name']} ({STEER_MODES[mode][0]}): {text.strip()[:200]}")
        return 0
    if args.remove:
        left = [s for s in steers if s["id"] != args.remove]
        if len(left) == len(steers):
            raise Refused(f"no instruction {args.remove!r} on {edition['name']}")
        _save_list(edition, "steering.json", "steers", left)
        print(f"Removed {args.remove}.")
        return 0
    print(f"Instructions for {edition['name']}:" if steers else f"No instructions for {edition['name']}.")
    for s in steers:
        print(f"  {s['id']}: {s['text']} ({STEER_MODES[s['mode']][0]})")
    return 0


def _issued_item(edition: dict, ref: str) -> dict:
    path = _state_dir(edition) / "issued.json"
    shown = _load_list(edition, "issued.json", "items") if path.is_file() else []
    if ref.isdigit() and 1 <= int(ref) <= len(shown):
        return shown[int(ref) - 1]
    for item in shown:
        if item["key"] == ref:
            return item
    raise Refused(f"{ref!r} is not an item of the last issued edition of {edition['name']} "
                  "(use its number or source:id; run `issue` first)")


def cmd_vote(args, now: dt.datetime) -> int:
    edition = load_edition(args.edition)
    item = _issued_item(edition, args.item)
    votes = [v for v in _load_list(edition, "feedback.json", "votes") if v["key"] != item["key"]]
    votes.append(dict(item, vote=1 if args.up else -1, at=now.isoformat()))
    _save_list(edition, "feedback.json", "votes", votes)
    print(f"{'Up' if args.up else 'Down'}voted {item['title']} (topics: {', '.join(item['topics'])}). "
          "`feedback --undo` takes it back.")
    return 0


def cmd_feedback(args, now: dt.datetime) -> int:
    edition = load_edition(args.edition)
    votes = _load_list(edition, "feedback.json", "votes")
    if args.clear or args.undo:
        if not votes:
            print("No feedback to remove.")
            return 0
        left = [] if args.clear else votes[:-1]
        _save_list(edition, "feedback.json", "votes", left)
        print(f"Cleared {len(votes)} vote{'s' if len(votes) != 1 else ''}." if args.clear else f"Removed the vote on {votes[-1]['title']}.")
        return 0
    if not votes:
        print(f"No feedback on {edition['name']}.")
        return 0
    print(f"Feedback on {edition['name']} (newest last):")
    for v in votes:
        print(f"  {'up' if v['vote'] > 0 else 'down'}: {v['title']} ({v['key']}; topics {', '.join(v['topics'])})")
    weights = topic_weights(votes)
    print("Topic weights: " + (", ".join(f"{t} {w:+d}" for t, w in sorted(weights.items())) or "none"))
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
    common_a = [_key(d) for d in a if _key(d) in pos_b]
    common_b = [_key(d) for d in b if _key(d) in pos_a]
    moved = [d for d in b if _key(d) in pos_a
             and common_a.index(_key(d)) != common_b.index(_key(d))]
    out = [f"Added ({len(added)})"] + [f"+ {_line(d)}" for d in added]
    out += [f"Dropped ({len(dropped)})"] + [f"- {_line(d)}" for d in dropped]
    out += [f"Reranked ({len(moved)})"]
    out += [f"~ {_line(d)} (#{pos_a[_key(d)]} -> #{pos_b[_key(d)]})" for d in moved]
    return out


def cmd_rehearse(args, now: dt.datetime) -> int:
    edition = load_edition(args.edition, min_sources=0)
    if len(args.template) != 2:
        raise Refused("rehearse compares exactly two templates: --template A --template B")
    snap = load_snapshot(edition)
    lean = load_lean(edition)
    runs = []
    for path in args.template:
        tpl, label = load_template(path, edition)
        items, status = collect(edition, snap["sources"])
        runs.append((label, tpl, compose(items, tpl, now, lean), status))
    (la, _, ra, _), (lb, tb, rb, sb) = runs
    out = [f"Rehearsal on the snapshot from {snap['created_at']} (expires {snap['expires_at']}); "
           "no source was fetched.",
           f"A: {la} — {len(_visible(ra))} decisions shown",
           f"B: {lb} — {len(_visible(rb))} decisions shown", ""]
    out += _diff_lines(_visible(ra), _visible(rb))
    out += ["", f"--- B preview ({lb}) ---", render(edition, tb, rb, sb, now, lean)]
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
            "rehearse": cmd_rehearse, "adopt": cmd_adopt, "forget": cmd_forget,
            "issue": cmd_issue, "screen": cmd_screen, "steer": cmd_steer, "vote": cmd_vote, "feedback": cmd_feedback}


def _steer_args(p: argparse.ArgumentParser) -> None:
    what = p.add_mutually_exclusive_group()
    what.add_argument("--once", help="topic instruction for the next edition only")
    what.add_argument("--keep", help="topic instruction until removed")
    what.add_argument("--remove", help="instruction id to remove")
    what.add_argument("--list", action="store_true", help="show the instructions (default)")


def _screen_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--goal", action="append", required=True, help="stable goal id (repeat)")
    p.add_argument("--review", action="store_true", help="a look back the user asked for")


def _vote_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--item", required=True, help="number in the last issued edition, or source:id")
    way = p.add_mutually_exclusive_group(required=True)
    way.add_argument("--up", action="store_true")
    way.add_argument("--down", action="store_true")


def _feedback_args(p: argparse.ArgumentParser) -> None:
    way = p.add_mutually_exclusive_group()
    way.add_argument("--undo", action="store_true", help="remove the latest vote")
    way.add_argument("--clear", action="store_true", help="remove every vote")


LEAN_ARGS = {"steer": _steer_args, "screen": _screen_args, "vote": _vote_args, "feedback": _feedback_args}


def _add_lean_args(name: str, p: argparse.ArgumentParser) -> None:
    if name in LEAN_ARGS:
        LEAN_ARGS[name](p)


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
        if name in ("preview", "adopt", "issue"):
            p.add_argument("--template", required=name == "adopt", help="template JSON file")
        _add_lean_args(name, p)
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
