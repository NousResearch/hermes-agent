#!/usr/bin/env python3
"""Read chosen notes, preview a daily entry, and append it once.

The daily-interview skill drives this helper so the safety rules live in code,
not in the model's judgement:

* ``gather`` reads ONLY the files the user named, refusing anything under a
  protected folder (symlinks resolved first) and never listing the vault.
* ``preview`` renders the exact block that would be appended and prints a
  sha256 over the resolved note path plus that block; ``append`` writes only
  when the same note and block hash to it, so an approval cannot land in
  another day's note (a retry after midnight) or another folder.
* ``append`` never rewrites the note: it opens it for appending, creates it
  when missing, skips an entry id already present, and reads the file back to
  prove the earlier bytes are unchanged. A lock on the note spans the read,
  the id check and the write, so overlapping runs append an entry once.
* A daily note that is a symlink, or an entry file inside a protected folder,
  is refused before it is opened.

Exit codes: 0 ok, 2 refused or bad input, 1 other failure.
Stdlib only; runs on Linux, macOS and Windows.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys
from pathlib import Path

MAX_SOURCE_BYTES = 64 * 1024
MARK = "hermes-daily-interview"


class Refused(Exception):
    """A request the helper will not carry out (exit 2)."""


def _resolve(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _protected_by(path: Path, protected: list[Path]) -> Path | None:
    for root in protected:
        if path == root or root in path.parents:
            return root
    return None


def _note_path(note_dir: str, date: str, protected: list[Path]) -> Path:
    try:
        dt.date.fromisoformat(date)
    except ValueError as exc:
        raise Refused(f"date must be YYYY-MM-DD, got {date!r}") from exc
    folder = _resolve(note_dir)
    note = folder / f"{date}.md"
    if note.is_symlink():
        raise Refused(f"daily note {note} is a symlink; point --note-dir at the real folder")
    root = _protected_by(note, protected)
    if root is not None:
        raise Refused(f"daily note {note} is inside protected folder {root}")
    return note


def gather(note_dir: str, date: str, sources: list[str], protected: list[Path]) -> dict:
    note = _note_path(note_dir, date, protected)
    yesterday = note.with_name(f"{dt.date.fromisoformat(date) - dt.timedelta(days=1)}.md")
    result = {
        "note": str(note),
        "note_exists": note.is_file(),
        "yesterday": str(yesterday),
        "yesterday_exists": yesterday.is_file(),
        "sources": [],
    }
    for raw in sources:
        path = _resolve(raw)
        entry = {"path": str(path)}
        root = _protected_by(path, protected)
        if root is not None:
            entry["refused"] = f"inside protected folder {root}"
        elif not path.is_file():
            entry["refused"] = "not a file"
        else:
            with path.open("rb") as handle:
                data = handle.read(MAX_SOURCE_BYTES + 1)
            entry["truncated"] = len(data) > MAX_SOURCE_BYTES
            entry["text"] = data[:MAX_SOURCE_BYTES].decode("utf-8-sig", errors="replace")
        result["sources"].append(entry)
    return result


def _load_entry(path: str, protected: list[Path]) -> dict:
    resolved = _resolve(path)
    root = _protected_by(resolved, protected)
    if root is not None:
        raise Refused(f"entry file {resolved} is inside protected folder {root}")
    entry = json.loads(resolved.read_text(encoding="utf-8-sig"))
    if not str(entry.get("id", "")).strip():
        raise Refused("entry needs a non-empty id (one per interview)")
    answers = entry.get("answers")
    if not isinstance(answers, list) or not answers:
        raise Refused("entry needs at least one answers[] item")
    return entry


def render(entry: dict) -> str:
    """The exact markdown block appended for one interview."""
    entry_id = str(entry["id"]).strip()
    lines = [f"<!-- {MARK}:{entry_id} start -->", f"## {entry.get('title') or 'Morning interview'}", ""]
    links = [f"[[{name}]]" for name in entry.get("links", [])]
    if links:
        lines += ["Linked: " + " · ".join(links), ""]
    for item in entry["answers"]:
        lines.append(f"**{item['question'].strip()}**")
        answer = item.get("answer")
        lines.append(answer if isinstance(answer, str) and answer.strip() else "_(skipped)_")
        lines.append("")
    agent = [str(text).strip() for text in entry.get("agent", []) if str(text).strip()]
    if agent:
        lines.append("> [!note] Added by Hermes")
        for text in agent:
            first, *rest = text.splitlines()
            lines.append(f"> - {first}")
            lines += [f">   {line}" if line.strip() else ">" for line in rest]
        lines.append("")
    lines.append(f"<!-- {MARK}:{entry_id} end -->")
    return "\n".join(lines) + "\n"


def _digest(note: Path, block: str) -> str:
    return hashlib.sha256(f"{note}\n{block}".encode()).hexdigest()


def preview(note_dir: str, date: str, entry: dict, protected: list[Path]) -> dict:
    note = _note_path(note_dir, date, protected)
    block = render(entry)
    return {"note": str(note), "date": date, "creates_note": not note.is_file(),
            "sha256": _digest(note, block), "block": block}


def _read_all(fd: int) -> bytes:
    os.lseek(fd, 0, os.SEEK_SET)
    chunks = []
    while chunk := os.read(fd, 1 << 16):
        chunks.append(chunk)
    return b"".join(chunks)


def _lock(fd: int) -> None:
    """Block until this process holds the note's cross-process lock."""
    if os.name == "nt":
        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        while True:
            try:
                msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
                return
            except OSError:  # LK_LOCK gives up after ~10 s; keep waiting
                continue
    import fcntl

    fcntl.flock(fd, fcntl.LOCK_EX)


def append(note_dir: str, date: str, entry: dict, protected: list[Path], confirm: str) -> dict:
    note = _note_path(note_dir, date, protected)
    block = render(entry)
    if confirm != _digest(note, block):
        raise Refused(f"entry or note {note} differs from the preview; preview again and confirm the new sha256")
    marker = f"<!-- {MARK}:{str(entry['id']).strip()} start -->".encode()
    note.parent.mkdir(parents=True, exist_ok=True)
    # O_NOFOLLOW closes the gap between the symlink check and the open; the lock
    # spans read, id check and write. O_APPEND: earlier bytes are never rewritten.
    flags = os.O_RDWR | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(note, flags, 0o644)
    try:
        _lock(fd)  # released when fd closes
        before = _read_all(fd)
        if marker in before:
            return {"note": str(note), "status": "already-appended"}
        if not before:
            payload = f"# {date}\n\n{block}".encode()
        else:
            sep = b"" if before.endswith(b"\n\n") else (b"\n" if before.endswith(b"\n") else b"\n\n")
            payload = sep + block.encode()
        os.write(fd, payload)
        after = _read_all(fd)
    finally:
        os.close(fd)
    if not after.startswith(before) or not after.endswith(block.encode()):
        raise RuntimeError(f"read-back of {note} does not match the append")
    return {"note": str(note), "status": "created" if not before else "appended"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("gather", "preview", "append"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--note-dir", required=True, help="folder holding YYYY-MM-DD.md daily notes")
        # append never defaults: it must name the date the user approved in preview
        cmd.add_argument("--date", required=name == "append", default=dt.date.today().isoformat())
        cmd.add_argument("--protect", action="append", default=[], help="folder never read or written")
        if name == "gather":
            cmd.add_argument("--source", action="append", default=[], help="a file the user chose")
        else:
            cmd.add_argument("--entry", required=True, help="interview JSON (see SKILL.md)")
        if name == "append":
            cmd.add_argument("--confirm", required=True, help="sha256 printed by preview (pass its --date too)")
    args = parser.parse_args(argv)
    protected = [_resolve(p) for p in args.protect]
    try:
        if args.command == "gather":
            out = gather(args.note_dir, args.date, args.source, protected)
        elif args.command == "preview":
            out = preview(args.note_dir, args.date, _load_entry(args.entry, protected), protected)
        else:
            out = append(args.note_dir, args.date, _load_entry(args.entry, protected), protected, args.confirm)
    except (Refused, json.JSONDecodeError, KeyError, OSError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2 if not isinstance(exc, OSError) else 1
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
