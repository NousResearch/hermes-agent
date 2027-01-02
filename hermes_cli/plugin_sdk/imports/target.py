"""One profile an import writes to. Every method runs with that profile bound (`Target.bound`)."""

import shutil
import tempfile
import time
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, get_args

from hermes_cli.home_layout import HomeLayout

if TYPE_CHECKING:
    from tools.memory_tool_store import MemoryStore

_LIMITS = {"memory": ("memory_char_limit", 2200), "user": ("user_char_limit", 1375)}


def outcome(status: str, reason: str = "", backup: str = "") -> dict[str, str]:
    return {"status": status, "reason": reason, "backup": backup}


@dataclass(frozen=True)
class SkillPreview:
    """A skill a dry run has accepted: the digest of each file, and each SKILL.md by its path in the skills folder."""

    files: dict[str, str]
    manifests: dict[Path, bytes]


@dataclass(frozen=True)
class Target:
    """*home* is the profile's own folder. A profile not created yet is previewed on *source*, the profile
    it would be cloned from, and never written."""

    name: str
    home: Path
    source: Path
    exists: bool
    dry_run: bool
    previewed: dict[str, list[str]] = field(default_factory=dict, compare=False)
    """The memories a dry run has accepted so far, by store: what a real run would have saved by now."""
    previewed_skills: dict[Path, SkillPreview] = field(default_factory=dict, compare=False)
    """The skills a dry run has accepted so far, by their folder's path in the skills folder."""

    def bound(self) -> AbstractContextManager[None]:
        from hermes_cli.plugin_sdk.policy import owner_profile_scope

        return owner_profile_scope(self.source)

    def keep_copy(self, path: Path) -> str:
        """Copy *path*, a file or folder of this profile, below ``backups/imports`` and return the copy's path."""
        from hermes_constants import mkdir_under_hermes_home

        root = mkdir_under_hermes_home(HomeLayout.for_home(self.home).backups_dir / "imports")
        kept = Path(tempfile.mkdtemp(prefix=time.strftime("%Y%m%d-%H%M%S-"), dir=root)) / path.relative_to(self.home)
        kept.parent.mkdir(parents=True, exist_ok=True)
        if path.is_dir():
            shutil.copytree(path, kept, symlinks=True)
        else:
            shutil.copy2(path, kept)
        return str(kept)

    def config(self) -> dict[str, Any]:
        """The profile's effective config. An unreadable file raises instead of reading as the defaults."""
        from hermes_cli.config_backend import ConfigBackendUnavailable
        from hermes_cli.config_store import ConfigLayer, ConfigStore, OnReadError

        try:
            return ConfigStore.for_home(self.source).read(
                ConfigLayer.EFFECTIVE, on_error=OnReadError.RAISE, readonly=True, backup=False)
        except (Exception, ConfigBackendUnavailable) as exc:
            raise RuntimeError(f"Could not read the config.yaml of profile {self.name!r}: {exc}") from exc

    def working_folder(self) -> str:
        if not self.exists:
            return ""
        section = self.config().get("terminal")
        return str(section.get("cwd") or "") if isinstance(section, dict) else ""

    # -- persona ------------------------------------------------------------------------------------
    def set_persona(self, text: str, overwrite: bool, same_if_contains: str) -> dict[str, str]:
        from hermes_sdk.services import is_default_soul
        from utils import atomic_write_text

        if not text.strip():
            return outcome("refused", "The persona is empty")
        path = HomeLayout.for_home(self.source).soul_file
        try:
            current = path.read_text(encoding="utf-8-sig") if path.exists() else ""
        except (OSError, UnicodeDecodeError) as exc:
            raise RuntimeError(f"Could not read the SOUL.md of profile {self.name!r}: {exc}") from exc
        if current.strip() == text.strip() or (same_if_contains and same_if_contains in current):
            return outcome("unchanged")
        if current.strip() and not overwrite and not is_default_soul(current):
            return outcome("conflict", "The profile already has its own persona")
        backup = ""
        if not self.dry_run:
            backup = self.keep_copy(path) if current.strip() else ""
            atomic_write_text(path, text, preserve_mode=True)
        return outcome("replaced" if current.strip() else "added", backup=backup)

    # -- memories -----------------------------------------------------------------------------------
    def add_memories(self, store: str, entries: list[str]) -> dict[str, Any]:
        from hermes_sdk.services import CuratedMemory
        from tools.context import host_feature_enabled
        from tools.memory_tool import MemoryStore, get_builtin_memory_config

        if store not in get_args(CuratedMemory):
            raise ValueError(f"Unknown curated memory: {store}")
        if not host_feature_enabled("builtin_memory"):
            raise RuntimeError("Memory is not available to a hosted agent")
        key, default = _LIMITS[store]
        try:
            limit = int(get_builtin_memory_config(self.config()).get(key, default))
        except (TypeError, ValueError):
            limit = default
        memory = MemoryStore(memory_char_limit=limit, user_char_limit=limit)  # only *store* is used
        path = memory._path_for(store)
        if self.dry_run:
            raw, readable = memory._read_raw_checked(path)
            if not readable:
                raise RuntimeError(f"Could not read the {path.name} of profile {self.name!r}")
            saved = memory._parse_entries(raw)
            memory._set_entries(store, list(dict.fromkeys([*saved, *self.previewed.get(store, ())])))
            preview, merged = _merge(memory, store, entries, limit)
            self.previewed[store] = [entry for entry in merged if entry not in saved]
            return preview
        report: dict[str, Any] = {}

        def merge(_saved: list[str], budget: int) -> Any:  # under the store's lock, on what is on disk now
            found, merged = _merge(memory, store, entries, budget)
            report.update(found)
            if len(merged) == found["existing"]:
                return {"success": True}  # a dict saves nothing
            if path.exists():
                report["backup"] = self.keep_copy(path)
            return merged, ""

        answer = memory._mutate(store, merge, skip_drift=True)
        if not answer.get("success"):
            raise RuntimeError(str(answer.get("error")))
        return report


def _merge(memory: "MemoryStore", store: str, entries: list[str], limit: int) -> tuple[dict[str, Any], list[str]]:
    """The report for *entries* and the store's content with the accepted ones appended."""
    from tools.memory_tool_store import ENTRY_DELIMITER

    saved = list(memory._entries_for(store))
    merged, outcomes = list(saved), []
    for entry in entries:
        text, reason = _checked_entry(entry, memory)
        if not reason and text in merged:
            outcomes.append(outcome("unchanged"))
            continue
        if not reason and len(ENTRY_DELIMITER.join([*merged, text])) > limit:
            reason = f"It does not fit the limit of {limit:,} characters"
        if not reason:
            merged.append(text)
        outcomes.append(outcome("refused" if reason else "added", reason))
    used = len(ENTRY_DELIMITER.join(merged))
    return {"outcomes": outcomes, "existing": len(saved), "limit": limit, "used": used, "backup": ""}, merged


def _checked_entry(entry: str, memory: "MemoryStore") -> tuple[str, str]:
    """*entry* as the store saves it, and why it refuses it: the checks of one `MemoryStore.add`."""
    from tools.memory_tool_store import _disk_text, _mask_error, _scan_memory_content, _separator_error

    text = _disk_text(entry.strip())
    if not text:
        return text, "The entry is empty"
    if _separator_error([text]):
        return text, "A line holding only § separates memory entries"
    return text, _scan_memory_content(text) or _mask_error(text, "", memory._hidden) or ""
