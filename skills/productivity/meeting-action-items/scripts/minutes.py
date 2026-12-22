#!/usr/bin/env python3
"""Meeting workspace: owned sections, safe refresh, share-safe export.

A meeting workspace is a directory with separately owned files:

  notes.md       the user's own notes; refresh never opens it for writing.
                 Every line is private unless it starts with "[share]".
  sources.json   transcript/recording pointers; never exported.
  minutes.json   generated decisions, actions and questions (with sources).
  share.json     which actions the user approved for sharing, bound to the
                 action's exact outcome/owner/due.
  approval.json  one-shot export approval bound to the preview digest.

Commands: init, refresh, show, approve-action, preview, approve, export.
Stdlib only; writes only inside the workspace and to the --out file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import sys
import time
from pathlib import Path

NOTES, SOURCES, MINUTES, SHARE, APPROVAL, LOCK = (
    "notes.md", "sources.json", "minutes.json", "share.json", "approval.json", ".refresh.lock")
SHARE_MARK = "[share]"
APPROVAL_TTL_S = 15 * 60
# Fields that let a reader traverse back to private material.
PRIVATE_PATTERNS = (
    ("embedded reference", re.compile(r"[<>\r\n]|\]\s*[(:\[]|\[\[|(?:^|\s)(?:\.{1,2}/|\\\\)")),
    ("link", re.compile(r"\b[a-z][a-z0-9+.-]*://|\bwww\.", re.IGNORECASE)),
    ("file path", re.compile(r"(^|[\s(`*_[<\"'])(~/|/[^\s]|[A-Za-z]:[\\/])")),
    ("relative path", re.compile(r"(?:^|[^\w])(?:[\w.-]+[\\/])+[\w.-]+\.[a-zA-Z0-9]{1,12}\b")),
    ("transcript anchor", re.compile(r"\[\d{1,2}:\d{2}(?::\d{2})?\]|\btranscript\b|\brecording\b", re.IGNORECASE)),
    ("token", re.compile(r"\b(?:token|sig|key|secret)=|\b[A-Za-z0-9_-]{32,}\b", re.IGNORECASE)),
)


class Refused(Exception):
    """A user-visible refusal; exits 2 without changing state."""


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")


def _read_json(path: Path, default):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _write_json(path: Path, obj) -> None:
    _write_atomic(path, json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def _notes(ws: Path) -> tuple[list[str], list[str]]:
    """Return (private lines, shared lines) of the user's notes."""
    private, shared = [], []
    path = ws / NOTES
    for raw in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        line = raw.strip().lstrip("-* ").strip()
        if not line or line == "# My notes (private unless a line starts with [share])":
            continue
        if line.lower().startswith(SHARE_MARK):
            shared.append(line[len(SHARE_MARK):].strip())
        else:
            private.append(line)
    return private, shared


def _quotes_private(text: str, private: list[str]) -> bool:
    body = _norm(text)
    return any(f" {n} " in f" {body} " or (len(body) >= 12 and body in n)
               for n in map(_norm, private) if n)


def _leak_reason(text: str, private: list[str], source_refs: list[str]) -> str | None:
    for reason, pattern in PRIVATE_PATTERNS:
        if pattern.search(text):
            return reason
    if any((ref in text if len(ref) >= 4 else re.search(rf"(?<!\w){re.escape(ref)}(?!\w)", text))
           for ref in source_refs):
        return "source reference"
    if _quotes_private(text, private):
        return "private note"
    return None


def _action_fp(action: dict) -> str:
    return _sha(_canon([action.get("outcome"), action.get("owner"), action.get("due")]))[:16]


# --- init / refresh -------------------------------------------------------

def cmd_init(args) -> None:
    ws = Path(args.workspace)
    ws.mkdir(parents=True, exist_ok=True)
    if (ws / MINUTES).exists():
        raise Refused(f"{ws} is already a meeting workspace")
    _write_json(ws / MINUTES, {"title": args.title, "date": args.date, "rev": 0,
                               "generated": {"decisions": [], "actions": [], "questions": []},
                               "generated_sha": _sha(_canon({"decisions": [], "actions": [], "questions": []}))})
    if not (ws / NOTES).exists():
        _write_atomic(ws / NOTES, "# My notes (private unless a line starts with [share])\n")
    _write_json(ws / SOURCES, [])
    print(f"initialised {ws}")


def _validate_generated(gen: dict) -> dict:
    if not isinstance(gen, dict):
        raise Refused("generated minutes must be an object")
    out = {"decisions": [], "actions": [], "questions": []}
    for key, text_field in (("decisions", "text"), ("actions", "outcome"), ("questions", "text")):
        rows = gen.get(key, [])
        if not isinstance(rows, list):
            raise Refused(f"{key} must be a list")
        seen = set()
        for item in rows:
            if not isinstance(item, dict):
                raise Refused(f"{key} must contain objects")
            for field in ("id", text_field, "source", "owner", "due"):
                if field in item and not isinstance(item[field], str):
                    raise Refused(f"{key}: {field} must be text")
            if not item.get("id", "").strip() or not item.get(text_field, "").strip():
                raise Refused(f"{key} item needs id and {text_field}: {item!r}")
            if item["id"] in seen:
                raise Refused(f"duplicate {key} id: {item['id']}")
            seen.add(item["id"])
            if key != "questions" and not item.get("source", "").strip():
                raise Refused(f"{key} {item['id']} has no source reference; cite it or drop it")
            row = dict(item)
            if key == "actions":
                for field in ("owner", "due"):
                    if not row.get(field, "").strip():
                        row[field] = "unresolved"
            out[key].append(row)
    return out


def _acquire(ws: Path) -> int:
    # Keep one stable inode: the OS releases the lock even on process death.
    fd = os.open(ws / LOCK, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        os.close(fd)
        raise Refused("meeting workspace busy or lock unavailable; retry") from exc
    return fd


def _refresh_conflicts(ws: Path, cur: dict, new: dict, private: list[str]) -> list[str]:
    conflicts = []
    approved = _read_json(ws / SHARE, {}).get("approved_actions", {})
    old = {a["id"]: a for a in cur["generated"]["actions"]}
    for action in new["actions"]:
        prev = old.get(action["id"])
        if action["id"] in approved and prev and _action_fp(prev) != _action_fp(action):
            changed = ", ".join(f"{k} {prev.get(k)} -> {action[k]}" for k in ("outcome", "owner", "due")
                                if prev.get(k) != action[k])
            conflicts.append(f"{action['id']}: approved action changed ({changed}); "
                             "share approval dropped, re-approve it")
    for key, field in (("decisions", "text"), ("actions", "outcome"), ("questions", "text")):
        for item in new[key]:
            if _quotes_private(item[field], private):
                item["private_note"] = True
                conflicts.append(f"{item['id']}: repeats your private note; kept as your note, "
                                 "not an attendee statement, and never shared")
    return conflicts


def cmd_refresh(args) -> None:
    ws = Path(args.workspace)
    gen = _validate_generated(json.loads(Path(args.generated).read_text(encoding="utf-8")))
    cur = _read_json(ws / MINUTES, None)
    if cur is None:
        raise Refused(f"{ws} is not a meeting workspace (run init)")
    if args.expect_rev is not None and cur["rev"] != args.expect_rev:
        raise Refused(f"stale refresh: minutes are at rev {cur['rev']}, expected {args.expect_rev}")
    if _sha(_canon(cur["generated"])) != cur["generated_sha"] and not args.force:
        raise Refused("generated minutes were hand-edited since the last refresh; "
                      "move edits into notes.md or pass --force to discard them")
    private, _ = _notes(ws)
    conflicts = _refresh_conflicts(ws, cur, gen, private)
    share = _read_json(ws / SHARE, {"approved_actions": {}})
    fps = {a["id"]: _action_fp(a) for a in gen["actions"]}
    share["approved_actions"] = {k: v for k, v in share["approved_actions"].items() if fps.get(k) == v}
    cur.update(rev=cur["rev"] + 1, generated=gen, generated_sha=_sha(_canon(gen)))
    if args.sources:
        _write_json(ws / SOURCES, json.loads(Path(args.sources).read_text(encoding="utf-8")))
    _write_json(ws / SHARE, share)
    _write_json(ws / MINUTES, cur)
    print(f"refreshed generated minutes -> rev {cur['rev']} (notes.md untouched)")
    for line in conflicts:
        print(f"CONFLICT {line}")


# --- views ---------------------------------------------------------------

def cmd_show(args) -> None:
    ws = Path(args.workspace)
    cur = _read_json(ws / MINUTES, None)
    if cur is None:
        raise Refused(f"{ws} is not a meeting workspace")
    private, shared = _notes(ws)
    approved = _read_json(ws / SHARE, {}).get("approved_actions", {})
    print(f"# {cur['title']} ({cur['date']}) - rev {cur['rev']}  [PRIVATE VIEW]")
    print("\n## Your notes (yours; refresh never rewrites them)")
    for line in private:
        print(f"  [private] {line}")
    for line in shared:
        print(f"  [share]   {line}")
    print("\n## Generated minutes")

    def personal(row, field):
        return row.get("private_note") or _quotes_private(row[field], private)

    for d in cur["generated"]["decisions"]:
        tag = " (your note, not an attendee)" if personal(d, "text") else ""
        print(f"  {d['id']} decision: {d['text']}{tag}  <- {d['source']}")
    for a in cur["generated"]["actions"]:
        if personal(a, "outcome"):
            print(f"  {a['id']} your note, not an attendee action: {a['outcome']}")
            continue
        ok = "approved" if approved.get(a["id"]) == _action_fp(a) else "not approved"
        print(f"  {a['id']} action: {a['outcome']} | owner {a['owner']} | due {a['due']} [{ok}]  <- {a['source']}")
    for q in cur["generated"]["questions"]:
        label = "your note, not an attendee question" if personal(q, "text") else "open"
        print(f"  {q['id']} {label}: {q['text']}")
    print("\n## Transcript pointers (private)")
    for src in _read_json(ws / SOURCES, []):
        print(f"  {src}")


def cmd_approve_action(args) -> None:
    ws = Path(args.workspace)
    actions = {a["id"]: a for a in _read_json(ws / MINUTES, {"generated": {"actions": []}})["generated"]["actions"]}
    share = _read_json(ws / SHARE, {"approved_actions": {}})
    for aid in args.ids:
        if aid not in actions:
            raise Refused(f"no action {aid}")
        share["approved_actions"][aid] = _action_fp(actions[aid])
    _write_json(ws / SHARE, share)
    print(f"approved for sharing: {', '.join(args.ids)} (any later change to them drops this)")


def _source_refs(ws: Path, cur: dict) -> list[str]:
    refs = [str(v) for src in _read_json(ws / SOURCES, []) for v in (src.values() if isinstance(src, dict) else [src])]
    for key in ("decisions", "actions", "questions"):
        refs += [str(item.get("source", "")) for item in cur["generated"][key]]
    return [r.strip() for r in refs if r.strip()]


def _field_leak(fields: list[str], private: list[str], refs: list[str]) -> str | None:
    # Joining fields can hide a private substring; also catch a quote split across cells.
    for value in [*fields, " ".join(fields)]:
        if reason := _leak_reason(value, private, refs):
            return reason
    return None


def build_projection(ws: Path) -> tuple[str, list[str]]:
    """Return (export markdown, withheld reasons). Only share-safe fields survive."""
    cur = _read_json(ws / MINUTES, None)
    if cur is None:
        raise Refused(f"{ws} is not a meeting workspace")
    private, shared = _notes(ws)
    refs = _source_refs(ws, cur)
    approved = _read_json(ws / SHARE, {}).get("approved_actions", {})
    withheld = [f"{len(private)} private note line(s)", "all transcript pointers and source anchors"]
    header = f"{cur['title']} - {cur['date']}"
    if reason := _field_leak([cur["title"], cur["date"]], private, refs):
        withheld.append(f"meeting heading: {reason}")
        header = "Meeting minutes"
    lines = [f"# {header}", "", "## Decisions"]
    for d in cur["generated"]["decisions"]:
        why = "private note" if d.get("private_note") else _leak_reason(d["text"], private, refs)
        if why:
            withheld.append(f"{d['id']}: {why}")
        else:
            lines.append(f"- {d['text']}")
    lines += ["", "## Actions", "| Outcome | Owner | Due |", "|---|---|---|"]
    for a in cur["generated"]["actions"]:
        why = ("not approved" if approved.get(a["id"]) != _action_fp(a) else
               "private note" if a.get("private_note") else
               _field_leak([a["outcome"], a["owner"], a["due"]], private, refs))
        if why:
            withheld.append(f"{a['id']}: {why}")
        else:
            cells = [a[k].replace("\\", "\\\\").replace("|", r"\|") for k in ("outcome", "owner", "due")]
            lines.append("| " + " | ".join(cells) + " |")
    kept = [n for n in shared if not _leak_reason(n, private, refs)]
    withheld += [f"shared note: {_leak_reason(n, private, refs)}" for n in shared if n not in kept]
    if kept:
        lines += ["", "## Notes from the minutes owner"] + [f"- {n}" for n in kept]
    return "\n".join(lines) + "\n", withheld


def cmd_preview(args) -> None:
    text, withheld = build_projection(Path(args.workspace))
    print("SHARE PREVIEW - included fields: title, date, decision text, approved action "
          "outcome/owner/due, [share] notes")
    print("-" * 72)
    print(text, end="")
    print("-" * 72)
    for reason in withheld:
        print(f"withheld: {reason}")
    print(f"digest: {_sha(text.encode('utf-8'))}")


def cmd_approve(args) -> None:
    ws = Path(args.workspace)
    text, _ = build_projection(ws)
    digest = _sha(text.encode("utf-8"))
    if args.digest != digest:
        raise Refused("approval refused: digest does not match the current share preview; run preview again")
    _write_json(ws / APPROVAL, {"digest": digest, "nonce": secrets.token_hex(8), "at": time.time()})
    print(f"approved this exact preview for one export ({digest[:12]}...)")


def cmd_export(args) -> None:
    ws = Path(args.workspace)
    out = Path(args.out)
    claimed = ws / f".approval.{os.getpid()}.{secrets.token_hex(4)}.claimed"
    try:
        os.replace(ws / APPROVAL, claimed)  # atomic single-use claim; a racing export loses
    except FileNotFoundError:
        raise Refused("export refused: no fresh approval (run preview, then approve --digest)") from None
    try:
        approval = json.loads(claimed.read_text(encoding="utf-8"))
        text, _ = build_projection(ws)
        payload = text.encode("utf-8")
        if approval["digest"] != _sha(payload):
            raise Refused("export refused: minutes changed after approval; preview and approve again")
        if time.time() - approval["at"] > APPROVAL_TTL_S:
            raise Refused("export refused: approval expired; preview and approve again")
        with open(out, "xb") as fh:  # exclusive; no Windows newline translation
            fh.write(payload)
    except FileExistsError:
        raise Refused(f"export refused: {out} already exists") from None
    finally:
        claimed.unlink(missing_ok=True)
    print(f"exported share-safe minutes to {out} (approval consumed; nothing was sent)")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="minutes.py", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("init"); s.add_argument("workspace"); s.add_argument("--title", required=True)
    s.add_argument("--date", required=True); s.set_defaults(fn=cmd_init)
    s = sub.add_parser("refresh"); s.add_argument("workspace"); s.add_argument("--generated", required=True)
    s.add_argument("--sources"); s.add_argument("--expect-rev", type=int); s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_refresh)
    for name, fn in (("show", cmd_show), ("preview", cmd_preview)):
        s = sub.add_parser(name); s.add_argument("workspace"); s.set_defaults(fn=fn)
    s = sub.add_parser("approve-action"); s.add_argument("workspace"); s.add_argument("ids", nargs="+")
    s.set_defaults(fn=cmd_approve_action)
    s = sub.add_parser("approve"); s.add_argument("workspace"); s.add_argument("--digest", required=True)
    s.set_defaults(fn=cmd_approve)
    s = sub.add_parser("export"); s.add_argument("workspace"); s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_export)
    args = p.parse_args(argv)
    try:
        ws = Path(args.workspace)
        if args.fn is cmd_init:
            ws.mkdir(parents=True, exist_ok=True)
        if not ws.is_dir():
            raise Refused("not a meeting workspace (run init)")
        fd = _acquire(ws)
        try:
            args.fn(args)
        finally:
            os.close(fd)
    except Refused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
