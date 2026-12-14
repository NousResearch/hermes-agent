#!/usr/bin/env python3
"""Compose a short, source-linked brief from sources the user chose.

The brief-edition skill drives this helper so the reading boundary and the
output contract live in code, not in the model's judgement:

* An edition file lists at most eight sources. Each is an argv command or a
  file the user named, parsed by one of a fixed set of adapters (Gmail and
  Calendar output from the google-workspace skill, ``hermes kanban list
  --json``, a JSON item list, a plain-text watchlist). Nothing else is read:
  there is no adapter for chats or sessions.
* A template is the brief's decision budget: ``max_items``, the rules that
  make an item a decision, the rules that make it urgent, exclusions (tallied
  by name), and a quiet-day sentence. Urgent items and failed sources are
  shown outside the cap; overflow is counted, never silently dropped.
* ``snapshot`` (opt-in) stores one fetch with an expiry so ``rehearse`` can
  compare two templates on identical input without fetching again. A snapshot
  is deleted before use when it expired, when a source changed or left the
  edition, or when a source's ``check`` command says access lapsed.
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
from pathlib import Path

MAX_SOURCES = 8
MAX_OUTPUT_BYTES = 2 * 1024 * 1024
SOURCE_TIMEOUT = 60
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,40}$")
ROLES = ("inbox", "schedule", "commitments", "interests")
RULE_KEYS = {"name", "sources", "roles", "kinds", "labels", "keywords", "from_contains",
             "due_within_hours", "min_priority", "urgent"}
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


def load_edition(path: str) -> dict:
    data = _read_json(path, "edition")
    if not isinstance(data, dict) or not NAME_RE.match(str(data.get("name", ""))):
        raise Refused("edition needs a 'name' of lowercase letters, digits, '-' or '_'")
    sources = data.get("sources")
    if not isinstance(sources, list) or not 1 <= len(sources) <= MAX_SOURCES:
        raise Refused(f"edition needs 1 to {MAX_SOURCES} sources")
    seen: set = set()
    return {"name": data["name"], "title": str(data.get("title") or f"{data['name']} edition"),
            "sources": [_check_source(s, seen) for s in sources]}


def _check_rules(rules, field: str) -> list[dict]:
    if not isinstance(rules, list) or not all(isinstance(r, dict) for r in rules):
        raise Refused(f"template '{field}' must be a list of rule objects")
    for rule in rules:
        unknown = set(rule) - RULE_KEYS
        if unknown:
            raise Refused(f"template '{field}' rule has unknown keys: {', '.join(sorted(unknown))}")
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


def _failure(proc: subprocess.CompletedProcess) -> str:
    # A traceback ends with the error; a tool's own message leads with it.
    text = proc.stderr if proc.stderr.strip() else proc.stdout
    return f"exit {proc.returncode}: {_last_line(text, first='Traceback' not in text)}"


def _run_argv(argv: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(argv, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", stdin=subprocess.DEVNULL,
                          timeout=SOURCE_TIMEOUT, check=False)


def fetch(src: dict) -> dict:
    """Read one source; failures come back as data so the brief can name them."""
    try:
        if "file" in src:
            raw = Path(src["file"]).expanduser().read_text(encoding="utf-8")
        else:
            proc = _run_argv(src["run"])
            if proc.returncode != 0:
                return {"ok": False, "error": _failure(proc)}
            raw = proc.stdout
    except (OSError, subprocess.TimeoutExpired, UnicodeDecodeError) as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {_last_line(str(exc))}"}
    if len(raw.encode("utf-8")) > MAX_OUTPUT_BYTES:
        return {"ok": False, "error": "output larger than 2 MB"}
    return {"ok": True, "raw": raw}


def _json_list(raw: str) -> list:
    data = json.loads(raw)
    if isinstance(data, dict):
        data = data.get("items") or data.get("tasks") or []
    if not isinstance(data, list):
        raise ValueError("expected a JSON list")
    return [row for row in data if isinstance(row, dict)]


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
             "priority": r.get("priority") or 0, "labels": [r.get("status", "")],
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


def collect(edition: dict, fetched: dict) -> tuple[list[dict], list[dict]]:
    """Turn fetched raw output into items plus one status row per source."""
    items, status = [], []
    for order, src in enumerate(edition["sources"]):
        got = fetched[src["name"]]
        if got["ok"]:
            try:
                rows = ADAPTERS[src["kind"]][0](got["raw"])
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
    out += _decision_lines(result, tpl["max_items"]) if result["total"] else [tpl["quiet_day"]]
    if result["watch"]:
        out += ["", f"Watchlist ({len(result['watch'])})"] + [f"- {_line(w)}" for w in result["watch"]]
        if result["watch_held"]:
            out.append(f"+{result['watch_held']} more on the watchlist.")
    out += ["", f"Filtered: {_filtered_text(result)}."]
    return "\n".join(out) + "\n"


# ── snapshots ─────────────────────────────────────────────────────────────

def _digest(src: dict) -> str:
    return hashlib.sha256(json.dumps(src, sort_keys=True).encode("utf-8")).hexdigest()


def _snapshot_path(edition: dict) -> Path:
    return _state_dir(edition) / "snapshot.json"


def _write_private(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)


def take_snapshot(edition: dict, ttl_hours: float, now: dt.datetime) -> dict:
    if not 0 < ttl_hours <= 72:
        raise Refused("--ttl-hours must be more than 0 and at most 72")
    snap = {"edition": edition["name"], "created_at": now.isoformat(),
            "expires_at": (now + dt.timedelta(hours=ttl_hours)).isoformat(),
            "sources": {s["name"]: dict(fetch(s), digest=_digest(s)) for s in edition["sources"]}}
    _write_private(_snapshot_path(edition), json.dumps(snap))
    return snap


def _discard(path: Path, why: str):
    path.unlink(missing_ok=True)
    raise Refused(f"{why}; the snapshot was deleted. Run `snapshot` again to rehearse.")


def _snapshot_problem(edition: dict, snap: dict, now: dt.datetime) -> str | None:
    expires = _parse_due(snap.get("expires_at"))
    if expires is None or expires <= now:
        return "the snapshot expired"
    stored = snap.get("sources") or {}
    current = {s["name"]: s for s in edition["sources"]}
    gone = sorted(set(stored) - set(current))
    if gone:
        return f"source {gone[0]!r} left the edition"
    for name, src in current.items():
        if name not in stored or stored[name].get("digest") != _digest(src):
            return f"source {name!r} changed since the snapshot"
    for src in edition["sources"]:
        if "check" in src:
            proc = _run_argv(src["check"])
            if proc.returncode != 0:
                return f"access to source {src['name']!r} lapsed (check exit {proc.returncode})"
    return None


def load_snapshot(edition: dict, now: dt.datetime) -> dict:
    path = _snapshot_path(edition)
    if not path.is_file():
        raise Refused("no snapshot for this edition; snapshots are opt-in, run `snapshot` first")
    try:
        snap = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        _discard(path, "the snapshot is unreadable")
    problem = _snapshot_problem(edition, snap, now)
    if problem:
        _discard(path, problem)
    return snap


# ── commands ──────────────────────────────────────────────────────────────

def _fetched(edition: dict, args, now: dt.datetime) -> dict:
    if getattr(args, "from_snapshot", False):
        return load_snapshot(edition, now)["sources"]
    return {s["name"]: fetch(s) for s in edition["sources"]}


def cmd_preview(args, now: dt.datetime) -> int:
    edition = load_edition(args.edition)
    tpl, _ = load_template(args.template, edition)
    items, status = collect(edition, _fetched(edition, args, now))
    sys.stdout.write(render(edition, tpl, compose(items, tpl, now), status, now))
    return 0


def cmd_snapshot(args, now: dt.datetime) -> int:
    edition = load_edition(args.edition)
    snap = take_snapshot(edition, args.ttl_hours, now)
    ok = sum(1 for s in snap["sources"].values() if s["ok"])
    print(f"Snapshot of {ok}/{len(snap['sources'])} sources saved until {snap['expires_at']} "
          f"at {_snapshot_path(edition)}.")
    return 0


def _visible(result: dict) -> list[dict]:
    return result["shown"] + result["over_urgent"]


def _diff_lines(a: list[dict], b: list[dict]) -> list[str]:
    pos_a = {d["ref"]: i for i, d in enumerate(a, 1)}
    pos_b = {d["ref"]: i for i, d in enumerate(b, 1)}
    added = [d for d in b if d["ref"] not in pos_a]
    dropped = [d for d in a if d["ref"] not in pos_b]
    # Reranked = order changed among items both briefs show, so a drop alone moves nothing.
    common_a = [d["ref"] for d in a if d["ref"] in pos_b]
    common_b = [d["ref"] for d in b if d["ref"] in pos_a]
    moved = [d for d in b if d["ref"] in pos_a
             and common_a.index(d["ref"]) != common_b.index(d["ref"])]
    out = [f"Added ({len(added)})"] + [f"+ {_line(d)}" for d in added]
    out += [f"Dropped ({len(dropped)})"] + [f"- {_line(d)}" for d in dropped]
    out += [f"Reranked ({len(moved)})"]
    out += [f"~ {_line(d)} (#{pos_a[d['ref']]} -> #{pos_b[d['ref']]})" for d in moved]
    return out


def cmd_rehearse(args, now: dt.datetime) -> int:
    edition = load_edition(args.edition)
    if len(args.template) != 2:
        raise Refused("rehearse compares exactly two templates: --template A --template B")
    snap = load_snapshot(edition, now)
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
    print(f"Adopted {Path(args.template).name} as the template for {edition['name']} ({target}). "
          "No job was scheduled.")
    return 0


def cmd_forget(args, now: dt.datetime) -> int:
    edition = load_edition(args.edition)
    path = _snapshot_path(edition)
    existed = path.is_file()
    path.unlink(missing_ok=True)
    print("Snapshot deleted." if existed else "No snapshot to delete.")
    return 0


COMMANDS = {"preview": cmd_preview, "snapshot": cmd_snapshot, "rehearse": cmd_rehearse,
            "adopt": cmd_adopt, "forget": cmd_forget}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in COMMANDS:
        p = sub.add_parser(name)
        p.add_argument("--edition", required=True, help="edition JSON file")
        p.add_argument("--now", help="ISO time to treat as now (default: current time)")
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
