"""``hermes memory save-reference``: move a long note out of the prompt, reviewed and verified.

A reference too long for the memory store is written as a plain ``references/<slug>.md`` file of a
skill that is ALREADY installed (never a new skill, never a script), read back through
``skill_view`` and compared in full, and only then is a short pointer entry added to MEMORY.md.
Any failure before the pointer lands undoes the file, so memory never points at a missing note.
"""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

POINTER_TITLE_MAX = 80
_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _slug(title: str) -> str:
    return _SLUG_RE.sub("-", title.lower()).strip("-")[:60] or "note"


def pointer_entry(title: str, skill: str, file_path: str, size: int) -> str:
    """The one-line MEMORY.md entry: what the note is and the exact call that loads it."""
    return f"{title}: full text ({size:,} chars) in skill_view(name='{skill}', file_path='{file_path}')"


def _plan(text: str, skill: str, title: str):
    """``(file_path, pointer, None)`` or ``(None, None, error)``; reads nothing but the skill index."""
    # health: allow PLC0415 -- tool modules pull in the agent stack; keep `hermes --help` light
    from tools.skill_manager_tool import _find_skill
    title = " ".join(title.split())
    if not text.strip():
        return None, None, "The reference file is empty."
    if not title or len(title) > POINTER_TITLE_MAX:
        return None, None, f"--title must be 1-{POINTER_TITLE_MAX} characters."
    found = _find_skill(skill)
    if not found:
        return None, None, (f"No installed skill named '{skill}'. Pick an existing skill to hold the "
                            f"reference (`hermes skills list`); this command never creates skills.")
    file_path = f"references/{_slug(title)}.md"
    if (Path(found["path"]) / file_path).exists():
        return None, None, f"Skill '{skill}' already has {file_path}; choose another --title."
    return file_path, pointer_entry(title, skill, file_path, len(text)), None


def _print_review(text: str, skill: str, file_path: str, pointer: str, limit: int, used: int) -> None:
    lines = text.splitlines()
    print("\n  Review before saving")
    print(f"  Full text:  {len(text):,} chars, {len(lines)} lines, sha256 "
          f"{hashlib.sha256(text.encode('utf-8')).hexdigest()[:12]}")
    print(f"  Stored as:  skill '{skill}' -> {file_path} (loads only when asked for)")
    print(f"  Pointer:    {pointer}")
    print(f"  Memory:     {used:,}/{limit:,} chars now, about {used + len(pointer) + 3:,} after")
    print("  First lines:")
    for line in lines[:5]:
        print(f"    | {line[:100]}")
    if len(lines) > 5:
        print(f"    | ... {len(lines) - 5} more lines")


def _confirmed(args) -> bool:
    if getattr(args, "yes", False):
        return True
    if not sys.stdin.isatty():
        print("\n  Not saved: confirm interactively or pass --yes after reviewing.", file=sys.stderr)
        return False
    return input("\n  Save the reference and add the pointer? [y/N] ").strip().lower() in ("y", "yes")


def _verify(skill: str, file_path: str, text: str) -> str:
    """'' when skill_view returns exactly *text*, else why not."""
    import json

    from tools.skills_tool import skill_view
    try:
        viewed = json.loads(skill_view(skill, file_path=file_path, preprocess=False))
    except ValueError as exc:  # skill_view reports its own failures as JSON; garbage is a failed check
        return f"readback failed: {exc}"
    if not viewed.get("success"):
        return f"readback failed: {viewed.get('error', 'unknown error')}"
    if viewed.get("content") != text:
        return "readback differs from the reviewed text"
    return ""


def save_reference(args) -> int:
    from tools.memory_tool import ENTRY_DELIMITER, load_on_disk_store
    from tools.skill_manager_tool import _remove_file, _write_file

    source = Path(args.file).expanduser()
    try:
        text = source.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        print(f"  Could not read {source}: {exc}", file=sys.stderr)
        return 1
    file_path, pointer, error = _plan(text, args.skill, args.title)
    if error:
        print(f"  Not saved: {error}", file=sys.stderr)
        return 1
    store = load_on_disk_store()
    if not store.target_enabled("memory"):
        print("  Not saved: built-in memory is disabled in config.", file=sys.stderr)
        return 1
    limit, used = store._char_limit("memory"), store._char_count("memory")
    if (after := len(ENTRY_DELIMITER.join(store.memory_entries + [pointer]))) > limit:
        print(f"  Not saved: memory is at {used:,}/{limit:,} chars and the pointer needs {after - limit:,} more. "
              f"Remove a stale entry with /memory first. Nothing was written.", file=sys.stderr)
        return 1
    _print_review(text, args.skill, file_path, pointer, limit, used)
    if not _confirmed(args):
        print("  Nothing was written.")
        return 1

    try:
        written = _write_file(args.skill, file_path, text)
    except OSError as exc:  # unwritable skill dir, full disk: the file write itself raised
        written = {"success": False, "error": f"could not write {file_path} in skill '{args.skill}' "
                                              f"({exc.strerror or exc})"}
    if not written.get("success"):
        _remove_file(args.skill, file_path)  # a partial file must not survive either
        print(f"  Not saved: {written.get('error')}. Memory unchanged.", file=sys.stderr)
        return 1
    failure = _verify(args.skill, file_path, text)
    if not failure:
        added = store.add("memory", pointer)
        failure = "" if added.get("success") else f"pointer not added ({added.get('error')})"
    if failure:
        _remove_file(args.skill, file_path)
        print(f"  Not saved: {failure}. The reference file was removed; memory unchanged.", file=sys.stderr)
        return 1
    print(f"\n  Saved and verified ({len(text):,} chars). Memory now holds only the pointer;")
    print("  the full text loads next session when the agent calls the skill_view shown above.")
    return 0
