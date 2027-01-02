"""``hermes memory share``: copy chosen "about you" entries from this profile into named profiles.

Only the USER.md entries the user picks are read for copying; the source's MEMORY.md (agent notes),
sessions and every other file are never read or sent. Each recipient is named explicitly with ``--to``
and previewed first. Its write goes through that profile's own memory store and gate: with
``memory.write_approval`` on it becomes a pending record reviewed there with ``/memory pending``,
otherwise it is saved once the user confirms here. An entry whose field label (``Timezone: ...``)
matches a different local entry is a conflict and is skipped unless the user confirms the replacement.
It is a one-time copy: nothing syncs afterwards.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal, Optional

from agent.i18n import t
from agent.runtime_scope import bind_profile_scope
from approval import write_approval as wa
from hermes_cli.curses_ui import curses_checklist
from hermes_cli.profiles import get_profile_dir, normalize_profile_name, profile_exists
from hermes_constants import get_hermes_home, profile_name_for_home
from tools.context import host_feature_enabled
from tools.memory_tool import _batch_op_line, load_on_disk_store
from tools.memory_tool_store import FAILURE_CLASS, MemoryStore

EntryStatus = Literal["add", "same", "conflict"]
_LABEL_MAX = 40


@dataclass(frozen=True)
class EntryPlan:
    entry: str
    status: EntryStatus
    local: str = ""  # the recipient's entry a conflict would replace


@dataclass(frozen=True)
class RecipientPlan:
    profile: str
    home: Path
    staged: bool  # the recipient's memory.write_approval is on
    entries: tuple[EntryPlan, ...]
    error: str = ""


@dataclass(frozen=True)
class ShareOutcome:
    profile: str
    kind: Literal["saved", "staged", "nothing", "kept", "full", "failed"]
    count: int = 0
    detail: str = ""


def field_label(entry: str) -> Optional[str]:
    """The field an entry states (``Timezone: PST`` -> ``timezone``), or None for free prose.
    Case, spaces and punctuation are ignored so ``Time zone:`` and ``timezone:`` are one field."""
    head, sep, _ = entry.strip().partition("\n")[0].partition(":")
    if not sep or not head.strip() or len(head) > _LABEL_MAX:
        return None
    return re.sub(r"[\W_]+", "", head.casefold()) or None


def classify(entry: str, local_entries: list[str]) -> EntryPlan:
    """How one shared entry lands in a recipient that holds ``local_entries``."""
    if entry in local_entries:
        return EntryPlan(entry, "same")
    label = field_label(entry)
    if label is not None:
        for local in local_entries:
            if field_label(local) == label:
                return EntryPlan(entry, "conflict", local)
    return EntryPlan(entry, "add")


def _bound(home: Path):
    return bind_profile_scope(home, hydrate_secrets=False)


def source_entries() -> list[str]:
    """The active profile's USER.md entries. Only that file is opened: MEMORY.md is never read."""
    if not host_feature_enabled("builtin_memory"):  # hosted: this home's USER.md is not the user's
        return []
    return list(dict.fromkeys(MemoryStore._read_file(MemoryStore._path_for("user"))))


def plan_recipient(profile: str, home: Path, entries: list[str]) -> RecipientPlan:
    """Preview ``entries`` against the recipient's own USER.md and gate, read inside its scope."""
    with _bound(home):
        store = load_on_disk_store()
        staged = wa.write_approval_enabled(wa.MEMORY)
        enabled, local = store.user_profile_enabled, list(store.user_entries)
    if not enabled:  # copy text resolves in the caller's language, outside the recipient's scope
        return RecipientPlan(profile, home, staged, (), t("cli.memory_share.recipient_disabled"))
    return RecipientPlan(profile, home, staged, tuple(classify(e, local) for e in entries))


def build_operations(plan: RecipientPlan, replace: set[str]) -> list[dict[str, str]]:
    """Memory-tool batch ops for one recipient: adds, plus each conflict the user confirmed
    (``replace`` holds the shared entry texts approved for replacement)."""
    ops: list[dict[str, str]] = []
    for item in plan.entries:
        if item.status == "add":
            ops.append({"action": "add", "content": item.entry})
        elif item.status == "conflict" and item.entry in replace:
            ops.append({"action": "replace", "old_text": item.local, "content": item.entry})
    return ops


def _refused(profile: str, result: dict) -> ShareOutcome:
    """A store refusal as the user should read it: a full store names its usage, not the
    consolidation advice the store writes for the model."""
    if FAILURE_CLASS.get() == "over_budget":
        return ShareOutcome(profile, "full", detail=str(result.get("usage") or ""))
    return ShareOutcome(profile, "failed", detail=str(result.get("error") or ""))


def apply_recipient(plan: RecipientPlan, ops: list[dict[str, str]], source: str) -> ShareOutcome:
    """Write ``ops`` into the recipient through its own store and memory gate."""
    if not ops:
        kept = sum(1 for item in plan.entries if item.status == "conflict")
        return ShareOutcome(plan.profile, "kept" if kept else "nothing", kept)
    with _bound(plan.home):
        store = load_on_disk_store()
        if not wa.write_approval_enabled(wa.MEMORY):
            result = store.apply_batch("user", ops)
            if not result.get("success"):
                return _refused(plan.profile, result)
            return ShareOutcome(plan.profile, "saved", len(ops))
        resolved = store.resolve_batch_entries("user", ops)
        if not resolved.get("success"):
            return _refused(plan.profile, resolved)
        pinned = [op if entry is None else {**op, "matched_entry": entry}
                  for op, entry in zip(ops, resolved["matched_entries"])]
        lines = " ".join(_batch_op_line(op) for op in ops)
        record = wa.stage_write(wa.MEMORY, {"action": "batch", "target": "user", "operations": pinned},
                                summary=f"shared from profile '{source}' to user profile: {lines}",
                                origin="foreground")
    return ShareOutcome(plan.profile, "staged", len(ops), record["id"])


# --- CLI ---

_STATUS_KEYS = {"add": "cli.memory_share.line_add", "same": "cli.memory_share.line_same",
                "conflict": "cli.memory_share.line_conflict"}
_OUTCOME_KEYS = {"saved": "cli.memory_share.saved", "staged": "cli.memory_share.staged",
                 "nothing": "cli.memory_share.nothing", "kept": "cli.memory_share.kept",
                 "full": "cli.memory_share.full", "failed": "cli.memory_share.failed"}


def _one_line(text: str, width: int = 90) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= width else flat[: width - 1] + "…"


def _resolve_recipients(names: list[str], source: str) -> tuple[list[tuple[str, Path]], str]:
    out: list[tuple[str, Path]] = []
    for raw in names:
        try:
            name = normalize_profile_name(raw)
        except ValueError:
            return [], t("cli.memory_share.unknown_profile", name=raw)
        if name == source:
            return [], t("cli.memory_share.same_profile", name=name)
        if not profile_exists(name):
            return [], t("cli.memory_share.unknown_profile", name=name)
        if name not in (n for n, _ in out):
            out.append((name, get_profile_dir(name)))
    return out, ""


def _pick_entries(entries: list[str], indexes: list[int]) -> tuple[list[str], str]:
    if indexes:
        bad = [i for i in indexes if not 1 <= i <= len(entries)]
        if bad:
            return [], t("cli.memory_share.bad_entry", index=bad[0], count=len(entries))
        return [entries[i - 1] for i in dict.fromkeys(indexes)], ""
    if not sys.stdin.isatty():
        return [], t("cli.memory_share.need_entry")
    chosen = curses_checklist(t("cli.memory_share.pick_title"), [_one_line(e, 70) for e in entries], set())
    return [entries[i] for i in sorted(chosen)], ""


def _print_preview(plan: RecipientPlan) -> None:
    gate = t("cli.memory_share.gate_staged") if plan.staged else t("cli.memory_share.gate_direct")
    print(f"\n  → {plan.profile}  ({gate})")
    if plan.error:
        print(f"      {plan.error}")
    for item in plan.entries:
        print("      " + t(_STATUS_KEYS[item.status], entry=_one_line(item.entry), local=_one_line(item.local)))


def _confirm(prompt: str) -> bool:
    try:
        return input(prompt).strip().lower() in {"y", "yes"}
    except (EOFError, KeyboardInterrupt):
        print()
        return False


def _resolve_conflicts(plans: list[RecipientPlan], replace_all: bool, ask: bool) -> dict[str, set[str]]:
    """Per recipient, the shared entries whose conflicting local value the user agreed to replace."""
    approved: dict[str, set[str]] = {}
    for plan in plans:
        keep: set[str] = set()
        for item in (i for i in plan.entries if i.status == "conflict"):
            if replace_all or (ask and _confirm("  " + t("cli.memory_share.ask_replace", profile=plan.profile,
                                                           local=_one_line(item.local),
                                                           entry=_one_line(item.entry)) + " ")):
                keep.add(item.entry)
        approved[plan.profile] = keep
    return approved


def _list_entries(entries: list[str]) -> int:
    print("\n  " + t("cli.memory_share.list_header"))
    for i, entry in enumerate(entries, 1):
        print(f"    {i}. {_one_line(entry)}")
    print()
    return 0


def run_share(args, *, confirm: Callable[[str], bool] = _confirm) -> int:
    """``hermes memory share``: returns the process exit code."""
    source = profile_name_for_home(get_hermes_home()) or "default"
    entries = source_entries()
    if not entries:
        print("\n  " + t("cli.memory_share.no_entries") + "\n")
        return 1
    if getattr(args, "list", False):
        return _list_entries(entries)
    recipients, error = _resolve_recipients(list(getattr(args, "to", None) or []), source)
    if not recipients:
        print("\n  " + (error or t("cli.memory_share.need_recipient")) + "\n", file=sys.stderr)
        return 1
    chosen, error = _pick_entries(entries, list(getattr(args, "entry", None) or []))
    if not chosen:
        print("\n  " + (error or t("cli.memory_share.cancelled")) + "\n", file=sys.stderr if error else sys.stdout)
        return 1 if error else 0
    print("\n  " + t("cli.memory_share.preview_header", count=len(chosen), source=source))
    plans = [plan_recipient(name, home, chosen) for name, home in recipients]
    for plan in plans:
        _print_preview(plan)
    print()
    assume_yes = bool(getattr(args, "yes", False))
    approved = _resolve_conflicts(plans, bool(getattr(args, "replace", False)), ask=not assume_yes and sys.stdin.isatty())
    if not assume_yes and not confirm("  " + t("cli.memory_share.ask_apply", count=len(plans)) + " "):
        print("  " + t("cli.memory_share.cancelled") + "\n")
        return 0
    failed = False
    for plan in plans:
        outcome = (ShareOutcome(plan.profile, "failed") if plan.error  # the preview already said why
                   else apply_recipient(plan, build_operations(plan, approved.get(plan.profile, set())), source))
        failed = failed or outcome.kind in {"full", "failed"}
        print("  " + t(_OUTCOME_KEYS[outcome.kind], profile=outcome.profile, count=outcome.count,
                       detail=outcome.detail))
    print("\n  " + t("cli.memory_share.no_sync") + "\n")
    return 1 if failed else 0
