#!/usr/bin/env python3
"""Curate the built-in memory store: report what piled up, apply a reviewed plan.

P4 (the store's write rules) stops the NEXT bad entry; this script cleans up what
already piled up. Two rules make it safe to run unattended:

* It never decides what to forget. ``report`` shows the candidates -- exact
  duplicates, trivial entries, near-duplicate pairs and protected entries -- and a
  human or a reviewing agent turns those candidates into a PLAN file. Only a plan
  is applied.
* Every write is guarded. A plan may only REMOVE or REPLACE entries that already
  exist, never add one (the curator may not invent facts); a replacement may only
  use words that already appear in the entries it changes; a protected entry is
  untouchable; the store may not end up empty; the result must leave the store under
  80% of its limit; the file is snapshotted before the write; and without ``--yes``
  nothing is written at all.

Usage:
    python scripts/memory_curator.py report [--target memory|user|both] [--json]
    python scripts/memory_curator.py apply --plan PLAN.json [--yes] [--min-usage 80]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from utils import atomic_write_text

ENTRY_DELIMITER = "\n§\n"
SNAPSHOT_DIRNAME = ".snapshots"

_SCOPE_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def scope_dir(home: Path, scope: str) -> Path:
    """Memories dir for a scope: 'profile' -> <home>/memories, 'project:<slug>' ->
    <home>/projects/<slug>/memories. ValueError on anything else (no traversal)."""
    scope = (scope or "profile").strip()
    if scope == "profile":
        return Path(home) / "memories"
    if scope.startswith("project:"):
        slug = scope.split(":", 1)[1]
        if _SCOPE_SLUG_RE.match(slug):
            return Path(home) / "projects" / slug / "memories"
    raise ValueError(f"invalid scope {scope!r}: expected 'profile' or 'project:<slug>'")


def list_scopes(home: Path) -> list[str]:
    """Scopes present on disk under *home*: 'profile' plus one 'project:<slug>' per
    <home>/projects/<slug>/memories."""
    scopes = ["profile"]
    pdir = Path(home) / "projects"
    if pdir.is_dir():
        for child in sorted(pdir.iterdir()):
            if child.is_dir() and _SCOPE_SLUG_RE.match(child.name) and (child / "memories").is_dir():
                scopes.append(f"project:{child.name}")
    return scopes

# Function words carry no fact, so they are not evidence of "new content" in a
# replacement. Everything else (>= 4 letters) must already exist in the entries the
# plan changes.
STOPWORDS = frozenset("""
the and for are but not you all can had her was one our out day get has him his how
its new now old see two way who did yes use con del los las una para por que como
este esta son sus sobre entre cuando donde porque muy mas
""".split())


@dataclass(frozen=True)
class Policy:
    """The write rules the curator has to respect (the same ones config.yaml carries)."""

    max_entry_chars: int = 0
    min_entry_chars: int = 0
    protected_patterns: tuple[str, ...] = ()
    memory_char_limit: int = 2200
    user_char_limit: int = 1375


def normalize(text: str) -> str:
    """Case- and whitespace-insensitive form used to spot duplicates."""
    return " ".join(text.casefold().split())


def content_tokens(text: str) -> set[str]:
    """Content words of *text*: letters only, >= 4 chars, no function words."""
    words = re.findall(r"[^\W\d_]+", text.casefold())
    return {word for word in words if len(word) >= 4 and word not in STOPWORDS}


def protected_match(entry: str, policy: Policy) -> str | None:
    """The protected phrase *entry* matches (case-insensitive), else None."""
    folded = entry.casefold()
    for pattern in policy.protected_patterns:
        if pattern and pattern.casefold() in folded:
            return pattern
    return None


def read_entries(path: Path) -> list[str]:
    """Entries of a store file, in the store's own format (``\\n§\\n`` separated)."""
    if not Path(path).exists():
        return []
    raw = Path(path).read_text(encoding="utf-8")
    return [entry for entry in (part.strip() for part in raw.split(ENTRY_DELIMITER)) if entry]


def write_entries(path: Path, entries: list[str]) -> None:
    """Write *entries* in the store's format, atomically (readers never see a partial file)."""
    atomic_write_text(Path(path), ENTRY_DELIMITER.join(entries), tmp_prefix=".mem_")


def analyze(entries: list[str], policy: Policy) -> dict:
    """Candidates a plan could act on. Nothing here is applied; it is the report."""
    duplicate_of: dict[int, int] = {}
    first_seen: dict[str, int] = {}
    duplicates: list[int] = []
    for index, entry in enumerate(entries):
        key = normalize(entry)
        if key in first_seen:
            duplicates.append(index)
            duplicate_of[index] = first_seen[key]
        else:
            first_seen[key] = index

    per_entry = [content_tokens(entry) for entry in entries]
    near_duplicates: list[list[int]] = []
    for i in range(len(entries)):
        for j in range(i + 1, len(entries)):
            if normalize(entries[i]) == normalize(entries[j]):
                continue
            left, right = per_entry[i], per_entry[j]
            if not left or not right:
                continue
            if len(left & right) / len(left | right) >= 0.8:
                near_duplicates.append([i, j])

    return {
        "duplicates": duplicates,
        "duplicate_of": duplicate_of,
        "trivial": [i for i, e in enumerate(entries)
                    if policy.min_entry_chars and len(e) < policy.min_entry_chars],
        "protected": [i for i, e in enumerate(entries) if protected_match(e, policy)],
        "near_duplicates": near_duplicates,
    }


def validate_plan(plan: object, entries: list[str], policy: Policy, *,
                  limit: int) -> tuple[list[str] | None, str | None]:
    """``(new entries, error)``: the plan applied to *entries*, or why it may not be."""
    if not isinstance(plan, dict):
        return None, "the plan must be a JSON object"
    if plan.get("target") not in ("memory", "user"):
        return None, "the plan target must be 'memory' or 'user'"
    operations = plan.get("operations")
    if not isinstance(operations, list) or not operations:
        return None, "the plan must carry a non-empty operations list"

    removed: list[int] = []
    replaced: dict[int, str] = {}
    touched: dict[int, int] = {}
    for position, operation in enumerate(operations):
        if not isinstance(operation, dict):
            return None, f"operation {position}: must be an object"
        action = operation.get("action")
        if action == "add":
            return None, "the curator may not invent entries: 'add' is not allowed"
        if action not in ("remove", "replace"):
            return None, f"operation {position}: action must be 'remove' or 'replace'"
        old_text = operation.get("old_text")
        if not isinstance(old_text, str) or not old_text:
            return None, f"operation {position}: old_text is required"
        matches = [i for i, entry in enumerate(entries) if entry == old_text]
        if len(matches) != 1:
            return None, (f"operation {position}: old_text must match exactly one entry "
                          f"(it matched {len(matches)}) -- copy the entry verbatim")
        index = matches[0]
        if index in touched:
            return None, f"operation {position}: two operations target the same entry"
        touched[index] = position
        if protected_match(entries[index], policy):
            return None, f"operation {position}: that entry is protected and cannot be changed"
        if action == "remove":
            removed.append(index)
            continue
        content = operation.get("content")
        if not isinstance(content, str) or not content.strip():
            return None, f"operation {position}: a replace needs its content"
        replaced[index] = content.strip()

    # A replacement may only use words that already appear in the entries it changes.
    source_words = content_tokens(" ".join(entries[i] for i in list(removed) + list(replaced)))
    for index, content in replaced.items():
        if policy.min_entry_chars and len(content) < policy.min_entry_chars:
            return None, (f"operation {touched[index]}: the replacement is too short "
                          f"({len(content)} chars; minimum {policy.min_entry_chars})")
        if policy.max_entry_chars and len(content) > policy.max_entry_chars:
            return None, (f"operation {touched[index]}: the replacement is too long "
                          f"({len(content)} chars; cap {policy.max_entry_chars})")
        invented = sorted(content_tokens(content) - source_words)
        if invented:
            return None, (f"operation {touched[index]}: the replacement introduces text not present "
                          f"in the entries being changed: {', '.join(invented[:5])}")

    new_entries: list[str] = []
    for index, entry in enumerate(entries):
        if index in removed:
            continue
        new_entries.append(replaced.get(index, entry))
    if not new_entries:
        return None, "the plan would empty the store; at least one entry must remain"
    total = len(ENTRY_DELIMITER.join(new_entries))
    if limit and total > limit:
        return None, f"the plan would put the store at {total:,}/{limit:,} chars"
    return new_entries, None


def snapshot_path(path: Path) -> Path:
    """Where the pre-write copy of *path* goes."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return path.parent / SNAPSHOT_DIRNAME / f"{path.name}-{stamp}.md"


def apply_plan(plan_path: str | Path, home: Path, policy: Policy, *,
               yes: bool = False, min_usage: float = 0.0,
               max_usage: float = 80.0, scope: str = "profile") -> tuple[bool, str]:
    """Apply the plan at *plan_path* to the store under *home*.

    Returns ``(written, message)``. Nothing is written unless every guard passes AND
    *yes* is set -- without it the call is a dry-run. *max_usage* is the ceiling the
    store must end under (80% of its limit by default): a plan that leaves the store
    fuller than that is refused, because a cleanup that does not free room is not a
    cleanup.
    """
    plan_path = Path(plan_path)
    try:
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"could not read the plan: {exc}"
    target = plan.get("target") if isinstance(plan, dict) else None
    if target not in ("memory", "user"):
        return False, "the plan target must be 'memory' or 'user'"

    name = "USER.md" if target == "user" else "MEMORY.md"
    try:
        path = scope_dir(home, scope) / name
    except ValueError as exc:
        return False, str(exc)
    entries = read_entries(path)
    limit = policy.user_char_limit if target == "user" else policy.memory_char_limit
    new_entries, error = validate_plan(plan, entries, policy, limit=limit)
    if error:
        return False, error

    if min_usage:
        current = len(ENTRY_DELIMITER.join(entries))
        usage = (current / limit * 100) if limit else 0.0
        if usage < min_usage:
            return False, (f"the store is at {usage:.0f}% of its {limit:,}-char limit, below the "
                           f"{min_usage:.0f}% threshold; nothing was changed")

    if max_usage and limit:
        result_total = len(ENTRY_DELIMITER.join(new_entries))
        result_usage = result_total / limit * 100
        if result_usage >= max_usage:
            return False, (f"the plan would leave the store at {result_usage:.0f}% of its "
                           f"{limit:,}-char limit, at or above the {max_usage:.0f}% ceiling; "
                           "nothing was changed")

    if not yes:
        return False, (f"dry-run: nothing was written ({len(entries)} -> {len(new_entries)} entries). "
                       "Re-run with --yes to apply the plan.")

    snapshot = snapshot_path(path)
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        shutil.copy2(path, snapshot)
    else:
        snapshot.write_text("", encoding="utf-8")
    write_entries(path, new_entries)
    return True, (f"applied the plan to scope {scope} "
                  f"({len(entries)} -> {len(new_entries)} entries); snapshot: {snapshot}")


def _hermes_home() -> Path:
    """The active Hermes home (profile-scoped), resolved per call."""
    try:
        from hermes_constants import get_hermes_home
        return Path(get_hermes_home())
    except Exception:
        return Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes"))


def policy_from_config() -> Policy:
    """The memory section of config.yaml as a :class:`Policy` (read-only)."""
    try:
        from hermes_cli.config import load_config_readonly
        config = load_config_readonly() or {}
    except Exception:
        config = {}
    section = config.get("memory") if isinstance(config, dict) else None
    section = section if isinstance(section, dict) else {}
    patterns = section.get("protected_patterns") or ()
    if isinstance(patterns, str):
        patterns = (patterns,)
    return Policy(
        max_entry_chars=int(section.get("max_entry_chars") or 0),
        min_entry_chars=int(section.get("min_entry_chars") or 0),
        protected_patterns=tuple(str(p) for p in patterns),
        memory_char_limit=int(section.get("memory_char_limit") or 2200),
        user_char_limit=int(section.get("user_char_limit") or 1375),
    )


def _report(home: Path, policy: Policy, target: str, as_json: bool, *,
            scope: str = "profile") -> int:
    payloads = []
    for name in ("MEMORY.md", "USER.md"):
        which = "memory" if name == "MEMORY.md" else "user"
        if target not in ("both", which):
            continue
        path = scope_dir(home, scope) / name
        entries = read_entries(path)
        limit = policy.memory_char_limit if which == "memory" else policy.user_char_limit
        total = len(ENTRY_DELIMITER.join(entries))
        report = analyze(entries, policy)
        payloads.append({
            "target": which,
            "scope": scope,
            "path": str(path),
            "entries": len(entries),
            "chars": total,
            "limit": limit,
            "usage_pct": round(total / limit * 100, 1) if limit else None,
            "candidates": report,
            "candidate_text": {
                "duplicates": [entries[i] for i in report["duplicates"]],
                "trivial": [entries[i] for i in report["trivial"]],
                "protected": [entries[i] for i in report["protected"]],
                "near_duplicates": [[entries[i], entries[j]] for i, j in report["near_duplicates"]],
            },
        })
    if as_json:
        print(json.dumps(payloads, indent=2, ensure_ascii=False))
        return 0
    for payload in payloads:
        print(f"[{payload['target']}] {payload['path']}")
        print(f"  entries={payload['entries']} chars={payload['chars']:,}/{payload['limit']:,} "
              f"({payload['usage_pct']}%)")
        candidates = payload["candidates"]
        for label in ("duplicates", "trivial", "protected", "near_duplicates"):
            found = candidates[label]
            print(f"  {label}: {len(found)}")
            for item in found[:5]:
                texts = item if isinstance(item, list) else [item]
                for text in texts:
                    print(f"    - {text[:160]}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Curate the built-in memory store.")
    sub = parser.add_subparsers(dest="command", required=True)
    report = sub.add_parser("report", help="show the cleanup candidates")
    report.add_argument("--target", choices=("memory", "user", "both"), default="both")
    report.add_argument("--json", action="store_true")
    report.add_argument("--scope", default="profile",
                        help="memory scope to report: 'profile' (default) or 'project:<slug>'")
    report.add_argument("--list-scopes", action="store_true",
                        help="list the scopes present on disk and exit")
    apply_cmd = sub.add_parser("apply", help="apply a reviewed plan")
    apply_cmd.add_argument("--plan", required=True)
    apply_cmd.add_argument("--yes", action="store_true", help="write the plan (without it: dry-run)")
    apply_cmd.add_argument("--min-usage", type=float, default=0.0,
                           help="only act when the store is at least this percentage full")
    apply_cmd.add_argument("--max-usage", type=float, default=80.0,
                           help="refuse the plan unless it leaves the store under this percentage")
    apply_cmd.add_argument("--scope", default="profile",
                           help="memory scope to curate: 'profile' (default) or 'project:<slug>'; "
                                "the default never sweeps other scopes")
    args = parser.parse_args(argv)

    home = _hermes_home()
    policy = policy_from_config()
    try:
        scope_dir(home, args.scope)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.command == "report":
        if getattr(args, "list_scopes", False):
            for name in list_scopes(home):
                print(name)
            return 0
        return _report(home, policy, args.target, args.json, scope=args.scope)
    written, message = apply_plan(args.plan, home, policy, yes=args.yes,
                                  min_usage=args.min_usage, max_usage=args.max_usage,
                                  scope=args.scope)
    print(message)
    return 0 if written else 1


if __name__ == "__main__":
    sys.exit(main())
