"""Table-driven config migration registry.

Steps transform private documents; :func:`run_migrations` gates and normalizes them in order.
The caller runs the successful steps' queued effects, then writes the document at most once.
"""

from __future__ import annotations

import builtins
import contextvars
import copy
import functools
import logging
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple
from urllib.parse import urlparse

from hermes_cli.config_migrations_browser import migrate_to_52

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PrintNotice:
    message: str


@dataclass(frozen=True, slots=True)
class ClearEnv:
    names: tuple[str, ...]
    notice_template: str
    quiet: bool = False


@dataclass(frozen=True, slots=True)
class MakeDir:
    parts: tuple[str, ...]
    warning_template: str = "Could not create {path}: {error}"


@dataclass(frozen=True, slots=True)
class StripSoulProtocol:
    quiet: bool = False


@dataclass(frozen=True, slots=True)
class UpgradeDefaultSoul:
    quiet: bool = False


@dataclass(frozen=True, slots=True)
class RemoveEnvIfEquals:
    name: str
    value: str
    notice: str
    quiet: bool = False


MigrationEffect = PrintNotice | ClearEnv | MakeDir | StripSoulProtocol | UpgradeDefaultSoul | RemoveEnvIfEquals


@dataclass(frozen=True, slots=True)
class BoundMigrationEffect:
    """Declarative effect bound to a ``run_migrations`` results dict for legacy ``effect()`` loops."""

    effect: MigrationEffect
    results: dict[str, Any] = field(repr=False, compare=False)

    def __call__(self) -> None:
        apply_migration_effect(self.effect, self.results)


QueuedEffect = MigrationEffect | BoundMigrationEffect | Callable[[], None]


def unwrap_migration_effect(effect: QueuedEffect) -> MigrationEffect | Callable[[], None]:
    return effect.effect if isinstance(effect, BoundMigrationEffect) else effect


@dataclass(frozen=True, slots=True)
class MigrationInputs:
    """Explicit read-only inputs for ``plan_migrations()`` so it never reads the active home."""

    raw_config_text: Optional[str] = None
    agent_browser_env: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ConfigMigrationPlan:
    """Pure in-memory result of ``plan_migrations()`` on a private copy of the input document."""

    document: dict[str, Any]
    doc_changed: bool
    needs_write: bool
    effects: tuple[MigrationEffect, ...]
    config_added: tuple[str, ...]
    warnings: tuple[str, ...]
    failed_step: Optional[int]
    stamp_to: Optional[int]
    refused_reason: Optional[str] = None


def _apply_clear_env(effect: ClearEnv) -> None:
    cfg = _cfg()
    for name in effect.names:
        try:
            if cfg.get_env_value(name):
                cfg.save_env_value(name, "")
                if not effect.quiet:
                    builtins.print(effect.notice_template.format(name=name))
        except Exception:
            logger.debug("migration ClearEnv: could not clear %s from .env", name, exc_info=True)


def _apply_make_dir(effect: MakeDir, results: dict[str, Any]) -> None:
    from hermes_constants import mkdir_under_hermes_home

    target = _cfg().get_hermes_home().joinpath(*effect.parts)
    try:
        mkdir_under_hermes_home(target)
    except OSError as exc:
        results.setdefault("warnings", []).append(effect.warning_template.format(path=target, error=exc))


def _apply_strip_soul_protocol(effect: StripSoulProtocol, results: dict[str, Any]) -> None:
    from bots.roster_probe import _PROTOCOL_HEADING, _hermes_root, _roster, strip_legacy_protocol
    from hermes_constants import get_hermes_home

    cleaned: list[str] = []
    for name, profile_dir in _roster(_hermes_root(get_hermes_home())):
        soul = profile_dir / "SOUL.md"
        try:
            text = soul.read_text(encoding="utf-8-sig") if soul.is_file() else ""
            if _PROTOCOL_HEADING in text:
                soul.write_text(strip_legacy_protocol(text), encoding="utf-8")
                cleaned.append(name)
        except OSError:
            continue
    if cleaned:
        joined = ", ".join(cleaned)
        results.setdefault("config_added", []).append(f"removed legacy Bot Mode section from SOUL.md ({joined})")
        if not effect.quiet:
            builtins.print(
                f"  ✓ Removed the plugin-era 'Messaging other agents' section from SOUL.md "
                f"({joined}) — Bot Chat sessions now get the live roster instead."
            )


def _apply_upgrade_default_soul(effect: UpgradeDefaultSoul, results: dict[str, Any]) -> None:
    from hermes_cli.default_soul import upgrade_previous_default
    from hermes_constants import get_hermes_home

    if upgrade_previous_default(get_hermes_home()):
        results.setdefault("config_added", []).append("updated the unedited default SOUL.md (shorter status updates)")
        if not effect.quiet:
            builtins.print("  ✓ Your unedited SOUL.md now asks for one-line updates while background work runs, then one "
                           "full report. Edit or delete that part to change it.")


def _apply_remove_env_if_equals(effect: RemoveEnvIfEquals) -> None:
    cfg = _cfg()
    # The file it edits, not the reader's whole-snapshot answer.
    if (cfg.load_env().get(effect.name) or "").strip() == effect.value:
        cfg.remove_env_value(effect.name)
        if not effect.quiet:
            builtins.print(effect.notice)


def apply_migration_effect(effect: QueuedEffect, results: dict[str, Any]) -> None:
    """Execute one declarative :data:`MigrationEffect` (bound or plain) or legacy callable."""
    target = unwrap_migration_effect(effect)
    if isinstance(target, PrintNotice):
        builtins.print(target.message)
    elif isinstance(target, ClearEnv):
        _apply_clear_env(target)
    elif isinstance(target, MakeDir):
        _apply_make_dir(target, results)
    elif isinstance(target, StripSoulProtocol):
        _apply_strip_soul_protocol(target, results)
    elif isinstance(target, UpgradeDefaultSoul):
        _apply_upgrade_default_soul(target, results)
    elif isinstance(target, RemoveEnvIfEquals):
        _apply_remove_env_if_equals(target)
    else:
        target()

#: Auto-migration support floor. Configs whose on-disk ``_config_version`` is below this are NOT
#: auto-migrated (v12 predates ~two years of releases; carrying the sub-v12 steps and the env
#: bridges they consumed forever is not worth it). Below-floor configs are left byte-for-byte
#: untouched — the process continues with defaults deep-merged at read time, matching the
#: non-fatal posture for unparseable configs — and a message tells the user how to proceed.
SUPPORT_FLOOR_VERSION = 12

#: True while :func:`run_migrations` runs with ``config_only=True``: the remote config backend's
#: in-memory migrations (D12) and its write-validation simulation. Such a run transforms the config
#: document and nothing else: steps that also touch local files (``.env``, profile ``SOUL.md``,
#: ``logs/``) skip that part, so reading a profile's remote config, or a refused write's check, never
#: changes a file on disk — a sibling profile's least of all.
_CONFIG_ONLY: contextvars.ContextVar[bool] = contextvars.ContextVar("config_migrations_config_only", default=False)


def _local_files_allowed() -> bool:
    """Whether the running step may change files other than the config document itself."""
    return not _CONFIG_ONLY.get()


def support_floor_message() -> str:
    """Human-facing explanation shown when a config is below the floor."""
    from hermes_constants import display_hermes_home

    return (
        f"This config predates version {SUPPORT_FLOOR_VERSION} (~2 years old) "
        "and can no longer be auto-migrated. Back up "
        f"{display_hermes_home()}/config.yaml and run `hermes setup` to "
        f"regenerate, or manually set _config_version: {SUPPORT_FLOOR_VERSION} "
        "after reviewing the changelog.")


def _cfg():
    """Return the live ``hermes_cli.config`` module (lazy, cycle-free, monkeypatch-friendly)."""
    from hermes_cli import config

    return config


_PLAN_INPUTS: contextvars.ContextVar[Optional[MigrationInputs]] = contextvars.ContextVar(
    "migration_plan_inputs", default=None
)

_EFFECTS: contextvars.ContextVar[list[QueuedEffect]] = contextvars.ContextVar("migration_effects")


def _defer(effect: QueuedEffect) -> None:
    _EFFECTS.get().append(effect)


_KEPT: contextvars.ContextVar[list[bool] | None] = contextvars.ContextVar("migration_step_kept", default=None)


def _keep() -> None:
    """Keep the running step's document changes. A step that returns without reaching one leaves
    the document as it found it, as when each step saved its own read of the file."""
    kept = _KEPT.get()
    if kept is not None:
        kept.append(True)


def _print(*args: Any, sep: str = " ") -> None:
    """A step's message, queued as a :class:`PrintNotice` in step order before the write."""
    _defer(PrintNotice(sep.join(str(a) for a in args)))


def _effects_need_writable_home(effects: Iterable[QueuedEffect]) -> bool:
    """Whether any queued effect needs to write under HERMES_HOME. ``PrintNotice`` is stdout-only, and
    ``UpgradeDefaultSoul`` rewrites one existing file in place or skips it: no reason to unlock a read-only home."""
    return any(not isinstance(unwrap_migration_effect(eff), (PrintNotice, UpgradeDefaultSoul)) for eff in effects)


def finish_migration_effects(effects: Iterable[QueuedEffect], results: dict[str, Any]) -> None:
    """Run the successful steps' effects in order; a failing one is a warning, not a failed step."""
    effect_list = list(effects)
    if _effects_need_writable_home(effect_list) and _local_files_allowed():
        _cfg()._secure_dir(_cfg().get_config_path().parent)  # match main: make a 0555 home writable before file effects
    for effect in effect_list:
        try:
            apply_migration_effect(effect, results)
        except Exception as exc:
            warning = f"config migration side effect failed: {exc}"
            results.setdefault("warnings", []).append(warning)
            logger.warning("%s", warning, exc_info=True)


def commit_migration(config: dict[str, Any], original: dict[str, Any],
                     stamp_to: Optional[int], current_ver: int, refused: bool) -> bool:
    """Stamp and write the migrated document once when it changed; no-op when refused or unchanged.

    Callers hold ``_CONFIG_LOCK`` across the read -> ladder -> write pass so in-process saves
    cannot land in the gap; cross-process CAS/locking belongs to ConfigStore (Lane C Step 6)."""
    if refused:
        return False
    if stamp_to is not None and current_ver < stamp_to:
        config["_config_version"] = stamp_to
    if config == original:
        return False
    _cfg()._persist_migration(config)
    return True


def _dict_at(config: dict[str, Any], key: str) -> dict[str, Any]:
    """``config[key]`` when it is a mapping (same object, so writes alias), else a fresh ``{}``."""
    value = config.get(key)
    return value if isinstance(value, dict) else {}


def _record(
    results: dict[str, Any],
    quiet: bool,
    added: Optional[str],
    message: Optional[str]) -> None:
    """Keep the step's changes, record *added* under ``config_added`` and queue *message* unless quiet."""
    _keep()
    if added:
        results["config_added"].append(added)
    if message and not quiet:
        _print(message)


def _rewrite_key(
    config: dict[str, Any],
    results: dict[str, Any],
    quiet: bool,
    *,
    section: str,
    key: str,
    match: Callable[[Any], bool],
    new: Any,
    added: str,
    message: str,
    extra_guard: Callable[[dict[str, Any]], bool] = lambda _m: True,
    create_section: bool = False) -> None:
    """Rewrite ``<section>.<key>`` to *new* (None = delete) when ``match(current)`` holds; a
    missing section is skipped unless *create_section*."""
    raw = config.get(section)
    if not isinstance(raw, dict):
        if not create_section:
            return
        raw = {}
    if match(raw.get(key)) and extra_guard(raw):
        if new is None:
            del raw[key]
        else:
            raw[key] = new
        config[section] = raw
        _record(results, quiet, added, message)


def _rewrite_stale_default(*, old: Any, **kw: Any) -> Callable[[dict[str, Any], dict[str, Any], bool], None]:
    """Step rewriting a key only while it still equals the OLD default — never clobbers a value
    the user customized; unset keys inherit the new default at read time."""
    return functools.partial(_rewrite_key, match=lambda cur: cur == old, **kw)


def _rewrite_stale_defaults(config: dict[str, Any], results: dict[str, Any], quiet: bool, *, section: str,
                            rows: Iterable[tuple[str, Any, Any, str, str]]) -> None:
    """Rewrite every ``<section>.<key>`` still equal to its OLD default to its new one (None =
    delete) together: a failing step is retried whole, so a half-landed one would rewrite
    again a value the user set back since. *rows*: (key, old, new, added, message)."""
    raw = _dict_at(config, section)
    due = [row for row in rows if raw.get(row[0]) == row[1]]
    if not due:
        return
    for key, _old, new, _added, _message in due:
        if new is None:
            del raw[key]
        else:
            raw[key] = new
    _keep()
    for *_row, added, message in due:
        results["config_added"].append(added)
        if not quiet:
            _print(message)


def _lower_is(word: str) -> Callable[[Any], bool]:
    return lambda cur: isinstance(cur, str) and cur.strip().lower() == word


def _migrate_to_12(config: dict[str, Any], results: dict[str, Any], quiet: bool) -> None:
    # 11 → 12: custom_providers list → providers dict.
    _custom_provider_entry_to_provider_config = _cfg()._custom_provider_entry_to_provider_config

    custom_list = config.get("custom_providers")
    if not (isinstance(custom_list, list) and custom_list):
        return
    providers_dict = _dict_at(config, "providers")
    migrated_count = 0
    for entry in custom_list:
        if not isinstance(entry, dict):
            continue
        old_name = entry.get("name", "")
        if not isinstance(old_name, str):  # hand-edited name: 5 must not crash .strip()
            old_name = ""
        old_url = entry.get("base_url", "") or entry.get("url", "") or entry.get("api", "") or ""
        if not old_url:
            continue

        # kebab-case key from the display name; fall back to the URL hostname.
        key = old_name.strip().lower().replace(" ", "-").replace("(", "").replace(")", "")
        key = re.sub(r"-{2,}", "-", key).strip("-")
        if not key:
            try:
                key = (urlparse(old_url).hostname or "endpoint").replace(".", "-")
            except Exception:
                key = f"endpoint-{migrated_count}"

        # Don't overwrite existing entries
        base_key = key
        suffix = migrated_count
        while key in providers_dict:
            key = f"{base_key}-{suffix}"
            suffix += 1

        new_entry = _custom_provider_entry_to_provider_config(entry, provider_key=key)
        if new_entry is None:
            continue
        if not old_name:
            new_entry.pop("name", None)
        if new_entry.get("api_key") in {"no-key", "no-key-required", ""}:
            new_entry.pop("api_key", None)

        providers_dict[key] = new_entry
        migrated_count += 1

    if migrated_count > 0:
        config["providers"] = providers_dict
        # Runtime reads the list view via get_compatible_custom_providers().
        config.pop("custom_providers", None)
        _keep()
        if not quiet:
            _print(f"  ✓ Migrated {migrated_count} custom provider(s) to providers: section")
            for key in list(providers_dict.keys())[-migrated_count:]:
                _print(f"    → {key}: {providers_dict[key].get('api', '')}")


def _migrate_to_13(config: dict[str, Any], results: dict[str, Any], quiet: bool) -> None:
    # 12 → 13: clear dead LLM_MODEL / OPENAI_MODEL from .env (written by the old setup wizard;
    # nothing reads them — config.yaml is the sole source of truth).
    if _local_files_allowed():
        _defer(ClearEnv(
            names=("LLM_MODEL", "OPENAI_MODEL"),
            notice_template="  ✓ Cleared {name} from .env (no longer used — config.yaml is source of truth)",
            quiet=quiet,
        ))


_LOCAL_WHISPER_MODELS = frozenset({
    "tiny.en", "tiny", "base.en", "base", "small.en", "small",
    "medium.en", "medium", "large-v1", "large-v2", "large-v3",
    "large", "distil-large-v2", "distil-medium.en",
    "distil-small.en", "distil-large-v3", "distil-large-v3.5",
    "large-v3-turbo", "turbo"})


def _migrate_to_14(config: dict[str, Any], results: dict[str, Any], quiet: bool) -> None:
    # 13 → 14: legacy flat stt.model → provider section. A provider-agnostic `stt.model` fed
    # OpenAI names to faster-whisper ("Invalid model size"). Only the raw (user-written) config
    # decides; a nested model the user already set is never overwritten.
    if not (isinstance(config.get("stt"), dict) and "model" in config["stt"]):
        return
    raw_stt = copy.deepcopy(config["stt"])
    legacy_model = raw_stt["model"]
    provider = raw_stt.get("provider", "local")
    if not isinstance(provider, str):  # a mapping/int provider has no valid target section
        provider = "local"
    stt = config.get("stt", {})
    stt.pop("model", None)

    def _place(section: str) -> None:
        existing = raw_stt.get(section, {})
        if not isinstance(existing, dict) or "model" not in existing:
            target = stt.get(section)
            if not isinstance(target, dict):  # stt.<section>: 5 — replace, don't index a scalar
                target = stt[section] = {}
            target["model"] = legacy_model

    if provider in {"local", "local_command"}:
        # An OpenAI model name is dropped; the local section has its own default.
        if isinstance(legacy_model, str) and legacy_model in _LOCAL_WHISPER_MODELS:
            _place("local")
    else:
        _place(provider)
    config["stt"] = stt
    _record(results, quiet, None, "  ✓ Migrated legacy stt.model to provider-specific config")


def _migrate_to_16(config: dict[str, Any], results: dict[str, Any], quiet: bool) -> None:
    # 15 → 16: display.tool_progress_overrides → display.platforms.<plat>.tool_progress.
    display = _dict_at(config, "display")
    old_overrides = display.get("tool_progress_overrides")
    if not (isinstance(old_overrides, dict) and old_overrides):
        return
    platforms = _dict_at(display, "platforms")
    for plat, mode in old_overrides.items():
        target = platforms.get(plat)
        if not isinstance(target, dict):  # platforms.<plat>: 5 — replace, don't index a scalar
            target = platforms[plat] = {}
        if "tool_progress" not in target:
            target["tool_progress"] = mode
    display["platforms"] = platforms
    config["display"] = display
    migrated = ", ".join(f"{p}={m}" for p, m in old_overrides.items())
    _record(results, quiet,
        "display.platforms (migrated from tool_progress_overrides)",
        f"  ✓ Migrated tool_progress_overrides → display.platforms: {migrated}")


def _migrate_to_17(config: dict[str, Any], results: dict[str, Any], quiet: bool) -> None:
    # 16 → 17: remove legacy compression.summary_* keys; non-empty, non-default values move to
    # auxiliary.compression without overriding an explicit (non-"auto") aux value.
    comp = config.get("compression", {})
    if not isinstance(comp, dict):
        return
    legacy = {k: comp.pop(f"summary_{k}", None) for k in ("model", "provider", "base_url")}
    migrated_keys = []
    for k, raw in legacy.items():
        val = str(raw).strip() if raw else ""
        if not val or (k == "provider" and val == "auto"):
            continue
        aux = config.get("auxiliary")
        if not isinstance(aux, dict):  # auxiliary: 5 — setdefault would index a scalar
            aux = config["auxiliary"] = {}
        aux_comp = aux.get("compression")
        if not isinstance(aux_comp, dict):
            aux_comp = aux["compression"] = {}
        cur = aux_comp.get(k)
        if not cur or (k == "provider" and cur == "auto"):
            aux_comp[k] = val
            migrated_keys.append(f"{k}={raw}")
    if migrated_keys or any(v is not None for v in legacy.values()):
        config["compression"] = comp
        message = (
            "  ✓ Migrated compression.summary_* → auxiliary.compression: "
            f"{', '.join(migrated_keys)}"
            if migrated_keys else "  ✓ Removed unused compression.summary_* keys")
        _record(results, quiet, None, message)


def _installed_user_plugins(disabled: set) -> list[str]:
    """Names of plugins under ``$HERMES_HOME/plugins/`` with a manifest, minus *disabled*."""
    _c = _cfg()
    found: list[str] = []
    try:
        user_plugins_dir = _c.get_hermes_home() / "plugins"
        if user_plugins_dir.is_dir():
            for child in sorted(user_plugins_dir.iterdir()):
                if not child.is_dir():
                    continue
                manifest_file = child / "plugin.yaml"
                if not manifest_file.exists():
                    manifest_file = child / "plugin.yml"
                if not manifest_file.exists():
                    continue
                try:
                    manifest = _c.fast_safe_load(_c.read_regular_text(manifest_file)) or {}
                except Exception:
                    manifest = {}
                name = manifest.get("name") or child.name
                if name not in disabled:
                    found.append(name)
    except Exception:
        return []
    return found


def _migrate_to_21(config: dict[str, Any], results: dict[str, Any], quiet: bool) -> None:
    # 20 → 21: plugins are now opt-in (loader requires ``plugins.enabled``). Grandfather installed
    # user plugins not already disabled; bundled plugins ship off and need explicit opt-in.
    plugins_cfg = _dict_at(config, "plugins")
    if "enabled" in plugins_cfg:
        return
    disabled = plugins_cfg.get("disabled", []) or []
    grandfathered = _installed_user_plugins(set(disabled) if isinstance(disabled, list) else set())
    plugins_cfg["enabled"] = grandfathered
    config["plugins"] = plugins_cfg
    message = (
        f"  ✓ Plugins now opt-in: grandfathered "
        f"{len(grandfathered)} existing plugin(s) into plugins.enabled"
        if grandfathered else
        "  ✓ Plugins now opt-in: no existing plugins to grandfather. "
        "Use `hermes plugins enable <name>` to activate.")
    _record(results, quiet,
        f"plugins.enabled (opt-in allow-list, {len(grandfathered)} grandfathered)", message)


def _migrate_to_23(config: dict[str, Any], results: dict[str, Any], quiet: bool) -> None:
    # 22 → 23: seed curator defaults + create logs/curator/. Older configs never wrote the curator
    # section; deep-merge made it work but users could not see/edit it and `hermes curator status`
    # had no stable logs dir. Only keys the user hasn't set are written.
    _c = _cfg()
    DEFAULT_CONFIG = _c.DEFAULT_CONFIG

    if _local_files_allowed():
        _defer(MakeDir(parts=("logs", "curator")))

    def _seed_missing(section: dict[str, Any], defaults: dict[str, Any]) -> list[str]:
        added = [k for k in defaults if k not in section]
        for k in added:
            section[k] = copy.deepcopy(defaults[k])
        return added

    raw_curator = _dict_at(config, "curator")
    added_curator = _seed_missing(raw_curator, DEFAULT_CONFIG.get("curator", {}))
    if added_curator:
        config["curator"] = raw_curator

    raw_aux = _dict_at(config, "auxiliary")
    raw_aux_curator = _dict_at(raw_aux, "curator")
    added_aux = _seed_missing(
        raw_aux_curator, DEFAULT_CONFIG.get("auxiliary", {}).get("curator", {}))
    if added_aux:
        raw_aux["curator"] = raw_aux_curator
        config["auxiliary"] = raw_aux

    if added_curator or added_aux:
        _keep()
        for label, added in (("curator", added_curator), ("auxiliary.curator", added_aux)):
            if not added:
                continue
            results["config_added"].append(f"{label} ({len(added)} default key(s))")
            if not quiet:
                _print(
                    f"  ✓ {'Curator' if label == 'curator' else label} settings now available "
                    f"({', '.join(added)}) — edit via `hermes config set`")


def _migrate_to_29(config: dict[str, Any], results: dict[str, Any], quiet: bool) -> None:
    # 28 → 29: memory/skills tri-state write_mode (on|off|approve) → boolean write_approval.
    # Only "approve" carried gating intent → true; the old "off = block writes" mode is dropped
    # (memory_enabled: false disables memory). Only a persisted key is rewritten.
    touched = False
    for subsystem in ("memory", "skills"):
        sub = config.get(subsystem)
        if not isinstance(sub, dict) or "write_mode" not in sub:
            continue
        old = sub.pop("write_mode")
        old_norm = old.strip().lower() if isinstance(old, str) else old
        sub["write_approval"] = (old_norm == "approve")
        config[subsystem] = sub
        touched = True
        results["config_added"].append(
            f"{subsystem}.write_mode → write_approval={sub['write_approval']}")
    if touched:
        _record(results, quiet, None,
                "  ✓ Renamed write_mode → write_approval (boolean gate)")


# 29 → 30 (curator.consolidate defaults to false) is schema-default-only: deep-merge supplies it
# at read time and persisting a default would only bloat a lean config. No registry entry.


def _migrate_to_33(config: dict[str, Any], results: dict[str, Any], quiet: bool) -> None:
    # 32 → 33: max_async_children is deprecated; fold a raised value into max_concurrent_children
    # (take the max so nobody loses headroom), then drop it.
    raw_deleg = config.get("delegation")
    if not (isinstance(raw_deleg, dict) and "max_async_children" in raw_deleg):
        return
    old_async = raw_deleg.pop("max_async_children")
    try:
        old_async_i = int(old_async)
    except (TypeError, ValueError):
        old_async_i = None
    if old_async_i is not None and old_async_i > 3:
        try:
            cur_children = int(raw_deleg.get("max_concurrent_children", 3))
        except (TypeError, ValueError):
            cur_children = 3
        if old_async_i > cur_children:
            raw_deleg["max_concurrent_children"] = old_async_i
            results["config_added"].append(
                f"delegation.max_concurrent_children={old_async_i} "
                f"(folded from deprecated max_async_children)")
    config["delegation"] = raw_deleg
    _record(results, quiet, None,
        "  ✓ Removed deprecated delegation.max_async_children — "
        "delegation.max_concurrent_children now caps background "
        "delegations too.")


def _migrate_to_34(config: dict[str, Any], results: dict[str, Any], quiet: bool) -> None:
    # 33 → 34: one-time personality reset. Persistence used to be split (TUI/desktop wrote the
    # NAME to display.personality, CLI/gateway wrote rendered TEXT to agent.system_prompt), so
    # once display.personality became authoritative, stale names resurrected personalities users
    # had turned off. Reset display.personality → "" and scrub agent.system_prompt ONLY when it
    # verbatim-equals a known personality's rendered text; any other text is user-owned.
    from hermes_cli.personality import (
        available_personalities, normalize_personality_name, prompt_text, render_personality_prompt)

    touched = False

    raw_display = config.get("display")
    old_name = ""
    if isinstance(raw_display, dict):
        old_name = normalize_personality_name(raw_display.get("personality", ""))
        if old_name:
            raw_display["personality"] = ""
            config["display"] = raw_display
            touched = True

    raw_agent = config.get("agent")
    scrubbed_text = False
    if isinstance(raw_agent, dict):
        manual = prompt_text(raw_agent.get("system_prompt", ""))
        if manual:
            rendered = {
                render_personality_prompt(defn) for defn in available_personalities(config).values()
            }
            if manual in rendered:
                raw_agent["system_prompt"] = ""
                config["agent"] = raw_agent
                touched = True
                scrubbed_text = True

    if not touched:
        return
    _record(results, quiet, "display.personality=none (one-time reset)", None)
    if quiet:
        return
    if old_name:
        _print(
            f"  ✓ Personality reset to none (was '{old_name}'). Personality "
            "state was previously saved inconsistently across surfaces and "
            "could re-enable a personality you had turned off. "
            f"Run /personality {old_name} to turn it back on.")
    if scrubbed_text:
        _print(
            "  ✓ Removed personality text from agent.system_prompt (written "
            "by an older /personality). That field is now reserved for "
            "manual system prompts; personalities live in display.personality.")


def _migrate_to_38(config: dict[str, Any], results: dict[str, Any], quiet: bool) -> None:
    # 37 → 38: the bundled observability/nemo_relay plugin was removed (Relay lifecycle moved
    # into the agent core); drop it from plugins.enabled.
    from hermes_cli.relay_plugin_cutover import legacy_relay_plugin_keys

    plugins = config.get("plugins")
    if not isinstance(plugins, dict):
        return
    enabled = plugins.get("enabled")
    removed = legacy_relay_plugin_keys(enabled)
    if not removed or not isinstance(enabled, list):
        return

    plugins["enabled"] = [value for value in enabled if value not in removed]
    config["plugins"] = plugins
    _keep()
    message = (
        "Removed legacy Relay plugin from plugins.enabled: "
        f"{', '.join(removed)}. Configure a standard user or system Relay plugins.toml, or use "
        "HERMES_NEMO_RELAY_PLUGINS_TOML for an explicit user-file override.")
    results["warnings"].append(message)
    if not quiet:
        _print(f"  ⚠ {message}")


def _migrate_to_39(config: dict[str, Any], results: dict[str, Any], quiet: bool) -> None:
    # 38 → 39: strip the retired `bfl` toolset wherever a backfill/picker save wrote it, so stale
    # config can't resurrect an unknown toolset.
    changed = False
    for section in ("platform_toolsets", "known_builtin_toolsets"):
        mapping = config.get(section)
        if not isinstance(mapping, dict):
            continue
        for platform, toolsets in mapping.items():
            if isinstance(toolsets, list) and "bfl" in toolsets:
                mapping[platform] = [ts for ts in toolsets if ts != "bfl"]
                changed = True
        if changed:
            config[section] = mapping
    if changed:
        _record(results, quiet,
            "removed retired 'bfl' toolset from saved toolset lists",
            "  ✓ Removed the retired BFL FLUX 3 toolset from saved toolset "
            "lists — video generation now lives under `hermes tools` → "
            "Video Generation (Nous Subscription or FAL).")


def _migrate_to_41(config: dict[str, Any], results: dict[str, Any], quiet: bool) -> None:
    # 40 → 41: drop the plugin-era "## Messaging other agents" append from every SOUL.md. The
    # server injects the live Bot Mode section in Bot Chat sessions; the frozen SOUL copy taxed
    # every other session (~600 tok) and shadowed the live roster in Bot Chat itself.
    if not _local_files_allowed():
        return  # SOUL.md files only, across the whole roster
    _defer(StripSoulProtocol(quiet=quiet))


def _migrate_to_65(config: dict[str, Any], results: dict[str, Any], quiet: bool) -> None:
    # 64 → 65: an unedited SOUL.md of the previous default gains the reporting paragraph, once.
    if _local_files_allowed():
        _defer(UpgradeDefaultSoul(quiet=quiet))


def _migrate_to_45(config: dict[str, Any], results: dict[str, Any], quiet: bool) -> None:
    # 44 → 45: append `connections` to every saved `platform_toolsets` list that predates it
    # (an explicit list treats absence as unchecked). Skipped when `known_builtin_toolsets`
    # already records `connections` (a decline) or `agent.disabled_toolsets` names it (the
    # resolver subtracts that list last, so the append would have no effect).
    from agent.skill_utils import parse_config_string_list
    from tools.toolsets import _configurable_keys, _get_plugin_toolset_keys
    from hermes_cli.toolset_scope import toolset_allowed_for_platform

    saved = config.get("platform_toolsets")
    if not isinstance(saved, dict):
        return
    if "connections" in parse_config_string_list(_dict_at(config, "agent").get("disabled_toolsets")):
        return
    known = _dict_at(config, "known_builtin_toolsets")
    # Same predicate the resolver uses to pick its explicit branch: any configurable or plugin key.
    explicit_keys = _configurable_keys() | _get_plugin_toolset_keys()
    enabled_for: list[str] = []
    for platform, toolsets in saved.items():
        if not isinstance(toolsets, list) or "connections" in toolsets:
            continue
        if not toolset_allowed_for_platform("connections", platform):
            continue
        # A composite like [hermes-cli] already inherits every core tool at read time.
        if not any(str(ts) in explicit_keys for ts in toolsets):
            continue
        offered = known.get(platform)
        if isinstance(offered, list) and "connections" in offered:
            continue
        saved[platform] = sorted({*map(str, toolsets), "connections"})
        if isinstance(offered, list):
            known[platform] = sorted({*map(str, offered), "connections"})
        enabled_for.append(str(platform))
    if not enabled_for:
        return
    config["platform_toolsets"] = saved
    if known:
        config["known_builtin_toolsets"] = known
    platforms = ", ".join(sorted(enabled_for))
    _record(results, quiet,
        f"enabled the connections toolset for {platforms}",
        f"  ✓ Enabled the Connections toolset (Gmail, Linear, Notion, local MCP servers) for {platforms}. "
        "Uncheck Connections in `hermes tools` to turn it off.")


def _migrate_to_46(config: dict[str, Any], results: dict[str, Any], quiet: bool) -> None:
    # 45 → 46: the profile editor used to switch an MCP server off with `disabled: true`, a key no
    # runtime reader consults, so the server kept running. Carry that choice over to `enabled:
    # false` (the key every reader uses) and drop `disabled`, so the editor and runtime agree.
    # `disabled: true` wins over an explicit `enabled: true`: `hermes mcp add` writes that, and the
    # old editor only added `disabled`, so letting `enabled` win would skip nearly every server.
    from tools.mcp.models import _parse_boolish

    servers = config.get("mcp_servers")
    if not isinstance(servers, dict):
        return
    legacy = {n: e for n, e in servers.items() if isinstance(e, dict) and "disabled" in e}
    turned_off = sorted((n for n, e in legacy.items() if _parse_boolish(e["disabled"], default=False)), key=str)
    if not turned_off:
        return  # a falsy `disabled` is inert; the runtime never read it
    for name in turned_off:
        del legacy[name]["disabled"]
        legacy[name]["enabled"] = False
    names = ", ".join(map(str, turned_off))
    _record(results, quiet,
        f"mcp_servers: disabled → enabled: false ({names})",
        f"  ✓ Turned off MCP servers the profile editor had marked disabled: {names}.")


def _migrate_to_48(config: dict[str, Any], results: dict[str, Any], quiet: bool) -> None:
    # 47 → 48: the container sandbox default gains a display stack (nousresearch/hermes-sandbox:
    # desktop) so Bot Screen / computer_use / the browser run inside the sandbox. A saved value
    # still equal to the OLD default is the template copied, not a choice: the key is DROPPED so
    # the file follows the default. It is not rewritten to the new image, because a written image
    # is a pin and a pin recreates a persisted Docker container without asking; unpinned, the
    # runtime keeps an existing sandbox and the CLI / Screen pane ask first. A pinned image stays.
    from hermes_cli.config_defaults import DEFAULT_SANDBOX_IMAGE, LEGACY_SANDBOX_IMAGES
    _rewrite_stale_defaults(config, results, quiet, section="terminal", rows=[
        (key, old, None, f"terminal.{key} unset (follows the default, {DEFAULT_SANDBOX_IMAGE})",
         f"  ✓ terminal.{key}: was the old default; now follows the default sandbox image ({DEFAULT_SANDBOX_IMAGE})")
        for legacy in LEGACY_SANDBOX_IMAGES
        for key, old in (("docker_image", legacy), ("modal_image", legacy), ("daytona_image", legacy),
                         ("singularity_image", f"docker://{legacy}"))])


#: Registry of (target_version, step), strictly ascending (one step per version: a failing step
#: is retried whole); simple default-flip steps are
#: declared inline via _rewrite_stale_default / _rewrite_key partials. Later steps observe
#: earlier steps' normalized documents. v12 is the support floor:
#: configs already AT v12 still get every step below; only configs BELOW 12 are refused by the
#: floor gate in run_migrations()'s caller. Versions absent here (15, 18-20, 22, 24, 26-28, 30)
#: only added a schema default that runtime merging supplies without a write. When adding a step,
#: decide whether it belongs in LEGACY_KEY_STEPS below (the only steps an unversioned file gets).

def _migrate_to_49(config: dict[str, Any], results: dict[str, Any], quiet: bool) -> None:
    # 48 → 49: Vercel deprecated sandbox runtimes in favour of images; the default moves from the
    # `node24` runtime to `vercel/sandbox/universal:latest`. A saved runtime still equal to the old
    # seeded default (config.yaml AND the .env mirror the setup wizard wrote) is the template copied,
    # not a choice, so both are dropped and fresh sandboxes follow terminal.vercel_image. A runtime
    # the user chose (node22, python3.13) stays and keeps overriding the image, as before. Persisted
    # sandboxes are unaffected either way: a snapshot restore never sends a runtime or an image.
    from hermes_cli.config_defaults import DEFAULT_VERCEL_IMAGE, LEGACY_VERCEL_RUNTIME
    _rewrite_stale_default(
        section="terminal", key="vercel_runtime", old=LEGACY_VERCEL_RUNTIME, new=None,
        added=f"terminal.vercel_runtime unset (fresh sandboxes use terminal.vercel_image, {DEFAULT_VERCEL_IMAGE})",
        message=f"  ✓ terminal.vercel_runtime: was the old default; fresh sandboxes now use the managed image "
                f"({DEFAULT_VERCEL_IMAGE})",
    )(config, results, quiet)
    if _local_files_allowed():
        _defer(
            RemoveEnvIfEquals(
                name="TERMINAL_VERCEL_RUNTIME",
                value=LEGACY_VERCEL_RUNTIME,
                notice="  ✓ Cleared TERMINAL_VERCEL_RUNTIME from .env (was the old default; the image is used instead)",
                quiet=quiet,
            )
        )  # a failing removal is only a warning (finish_migration_effects), not retried


# 43 → 44: curator prunes faster — stale 30→14 days, archive 90→30 days. A skill nobody has
# touched in a month is prompt weight, not knowledge; archival is recoverable. Only the OLD
# defaults are rewritten; an explicit user value is preserved. Both keys land in one write.
_migrate_to_44 = functools.partial(_rewrite_stale_defaults, section="curator", rows=(
    ("stale_after_days", 30, 14, "curator.stale_after_days=14 (was: 30)",
     "  ✓ curator.stale_after_days 30→14 — unused skills are flagged stale after two weeks."),
    ("archive_after_days", 90, 30, "curator.archive_after_days=30 (was: 90)", (
        "  ✓ curator.archive_after_days 90→30 — skills unused for a month are archived to skills/.archive/ "
        "(recoverable with `hermes curator restore`). Set it back to 90 to keep the old window.")),
))


_RETIRED_TIRITH_KEYS = ("tirith_enabled", "tirith_path", "tirith_timeout", "tirith_fail_open")


def _migrate_to_50(config: dict[str, Any], results: dict[str, Any], quiet: bool) -> None:
    # 49 → 50: the bundled tirith scanner left Hermes. Nothing reads its keys now, so they are
    # dropped; nothing replaces them.
    security = config.get("security")
    if not isinstance(security, dict):
        return
    present = [key for key in _RETIRED_TIRITH_KEYS if key in security]
    if not present:
        return
    for key in present:
        del security[key]
    _record(results, quiet, "removed security.tirith_* (scanner no longer bundled)",
            "  ✓ Removed security.tirith_* — the tirith scanner is no longer bundled with Hermes.")


#: The line cli-config.yaml.example seeded (9e6f34a76e24) into every installer/Docker config. Its
#: trailing comment intact with the value is the only byte-level proof Hermes wrote a "5m": the
#: pre-c717be8ded71 migrations and pre-98488c4be49e save_config wrote the same bare value a user
#: types to pin the tier, so a bare "5m" is kept.
_TEMPLATE_CACHE_TTL_LINE = re.compile(
    r"""^[ \t]+cache_ttl:[ \t]*(["']?)5m\1[ \t]*#[ \t]*use "1h" for long sessions with pauses between turns[ \t]*$""",
    re.MULTILINE)
_TOP_LEVEL_KEY = re.compile(r"^(?:[\"']?)([A-Za-z_][\w-]*)(?:[\"']?)[ \t]*:")


def _prompt_caching_child_lines(text: str) -> list[str]:
    """The direct-child lines of the top-level ``prompt_caching:`` block mapping (empty when there is none):
    the template's proof is only good on that node's own ``cache_ttl`` line, never on a matching line under
    another section."""
    lines, block, indent = text.splitlines(), [], None
    for i, line in enumerate(lines):
        match = _TOP_LEVEL_KEY.match(line)
        if not match or match.group(1) != "prompt_caching":
            continue
        for child in lines[i + 1:]:
            stripped = child.lstrip(" \t")
            if not stripped or stripped.startswith("#"):
                continue
            if stripped is child:  # back at column 0: the block ended
                break
            width = len(child) - len(stripped)
            indent = width if indent is None else indent
            if width == indent:
                block.append(child)
        break
    return block


def _migrate_to_54(config: dict[str, Any], results: dict[str, Any], quiet: bool) -> None:
    # 53 → 54: prompt_caching.cache_ttl defaults to "auto" (1h for human-paced sessions, 5m for
    # machine-paced ones). A "5m" still on the template's seeded line is Hermes' copy, not a choice,
    # and is dropped; any other "5m" may be the user's pin and stays (with a notice).
    section = config.get("prompt_caching")
    if not isinstance(section, dict) or section.get("cache_ttl") != "5m":
        return
    plan_inputs = _PLAN_INPUTS.get()
    if plan_inputs is not None:
        raw_text = plan_inputs.raw_config_text or ""
        seeded = bool(raw_text) and any(
            _TEMPLATE_CACHE_TTL_LINE.fullmatch(line) for line in _prompt_caching_child_lines(raw_text)
        )
    else:
        from hermes_cli.config_backend import supports_file_tooling

        path = _cfg().get_config_path()
        # The proof is the template's comment bytes, which only an installer-seeded LOCAL file carries; a
        # non-file backend was never seeded from the template, so its "5m" is kept like any other pin.
        seeded = supports_file_tooling() and any(_TEMPLATE_CACHE_TTL_LINE.fullmatch(line) for line in _prompt_caching_child_lines(
            path.read_text(encoding="utf-8-sig")))  # config-reader: ok — comment bytes are the provenance; parsed docs drop them
    if not seeded:
        if not quiet:
            _print('  ℹ prompt_caching.cache_ttl: "5m" pins every session to the 5m cache tier; the '
                  'default is now "auto" (1h for sessions you type into). Remove the line to follow it.')
        return
    del section["cache_ttl"]
    _record(results, quiet, 'removed prompt_caching.cache_ttl: "5m" (seeded by the config template)',
            '  ✓ Removed the template-seeded prompt_caching.cache_ttl: "5m". Prompt caching now follows '
            '"auto": the 1h tier for sessions you type into, 5m for subagents, cron and other '
            'machine-paced runs. Set cache_ttl: "5m" to pin the old behaviour.')


def _migrate_to_55(config: dict[str, Any], results: dict[str, Any], quiet: bool) -> None:
    # 54 → 55: the Hermes Labs platforms leaving core in this release (every LEFT_CORE row with left_at=55).
    # A home that ran one is recorded from its pre-v55 files, so its left-core row installs the plugin once; a
    # home from v55 on that sets one up is told the install command instead (Labs code is installed only when
    # asked). One step for all of them: each further Labs platform move adds its row here, not a new step.
    from pathlib import Path

    from hermes_cli.left_core_migration import record_core_use
    from hermes_constants import get_hermes_home

    if record_core_use(Path(get_hermes_home()), config, 55):
        _keep()


#: The default MoA preset's Codex advisor before v56, and OpenAI's named replacement for it.
_RETIRED_MOA_CODEX_DEFAULT = "gpt-5.5"
_MOA_CODEX_REPLACEMENT = "gpt-6.1-sol"


def _migrate_to_56(config: dict[str, Any], results: dict[str, Any], quiet: bool) -> None:
    # 55 → 56: the default MoA preset's Codex advisor was gpt-5.5, which Codex with ChatGPT sign-in
    # retired on 2026-10-14 (HTTP 400 on every fan-out). The MoA editors save the whole preset map,
    # so Hermes' copy sits in config.yaml files where it reads as a choice. A Codex slot naming it is
    # dead whoever wrote it, so it moves to OpenAI's named replacement; every other slot is kept.
    from hermes_cli.model_retirement import model_retirement
    from hermes_cli.moa_config import _reference_slots

    moa = _dict_at(config, "moa")
    moved: list[str] = []
    # The legacy flat ``moa:`` mapping is a preset too: normalize_moa_config seeds the default
    # preset from it when ``presets`` is empty (``presets: {}`` stays empty through load_config).
    flat = [("moa", moa)] if "reference_models" in moa else []
    for name, preset in [*_dict_at(moa, "presets").items(), *flat]:
        if not isinstance(preset, dict):
            continue
        refs = _reference_slots(preset.get("reference_models"))  # the loader's shapes: list, mapping, JSON
        for slot in refs:
            retired = isinstance(slot, dict) and model_retirement(
                str(slot.get("provider") or ""), str(slot.get("model") or ""))
            if retired and retired.model == _RETIRED_MOA_CODEX_DEFAULT:
                slot["model"] = _MOA_CODEX_REPLACEMENT
                preset["reference_models"] = refs
                moved.append(str(name))
    if moved:
        _record(results, quiet,
                f"moa.presets reference openai-codex:{_MOA_CODEX_REPLACEMENT} ({', '.join(dict.fromkeys(moved))})",
                f"  ✓ MoA preset(s) {', '.join(dict.fromkeys(moved))}: the openai-codex {_RETIRED_MOA_CODEX_DEFAULT} "
                f"advisor (retired from Codex with ChatGPT sign-in) now uses {_MOA_CODEX_REPLACEMENT}. "
                "On Free/Go plans pick gpt-6-luna with `hermes moa configure`.")


def disable_suspicious_mcp_servers(config: dict[str, Any], results: dict[str, Any], quiet: bool,
                                   *, effects: list[QueuedEffect]) -> None:
    token = _EFFECTS.set(effects)
    try:
        _disable_suspicious_mcp_servers(config, results, quiet)
    finally:
        _EFFECTS.reset(token)


def _migrate_to_68(config: dict[str, Any], results: dict[str, Any], quiet: bool) -> None:
    # 67 → 68: the single `stepfun` id became four, one per (region x endpoint family). The id is
    # chosen by the endpoint the config ACTUALLY reached — model.base_url, else STEPFUN_BASE_URL,
    # else the pre-split default of international Step Plan. A China config's key also moves to
    # STEPFUN_CN_API_KEY (accounts are regional), or every request after the upgrade 401s.
    _c = _cfg()
    model_cfg = config.get("model")
    if not isinstance(model_cfg, dict) or model_cfg.get("provider") != "stepfun":
        return

    base_url = str(model_cfg.get("base_url") or "").strip()
    env_override = str(_c.get_env_value("STEPFUN_BASE_URL") or "").strip()
    # Without a schema stamp or an explicit endpoint, legacy Plan and current Standard look identical.
    if "_config_version" not in config and not (base_url or env_override):
        return
    effective = (base_url or env_override or "https://api.stepfun.ai/step_plan/v1").lower()
    is_plan = "/step_plan/" in effective
    is_cn = "api.stepfun.com" in effective
    new_provider = ("stepfun-plan-cn" if is_cn else "stepfun-plan") if is_plan else (
        "stepfun-cn" if is_cn else "stepfun")
    # A config already on the standard international id is where the split resolves it, so a
    # legacy-key pass over it changes nothing and must not announce one.
    if new_provider == "stepfun":
        return

    model_cfg["provider"] = new_provider
    config["model"] = model_cfg
    notes: list[str] = []

    # Re-home the base-url override onto the new id's own variable, but only when it carried a
    # value (the default endpoint needs no override) and the target is still unset.
    target_env = {
        "stepfun": "STEPFUN_BASE_URL", "stepfun-cn": "STEPFUN_CN_BASE_URL",
        "stepfun-plan": "STEPFUN_STEP_PLAN_BASE_URL",
        "stepfun-plan-cn": "STEPFUN_CN_STEP_PLAN_BASE_URL"}[new_provider]
    try:
        if env_override and target_env != "STEPFUN_BASE_URL" and not _c.get_env_value(target_env):
            _c.save_env_value(target_env, env_override)
            _c.save_env_value("STEPFUN_BASE_URL", "")
            notes.append(f"env STEPFUN_BASE_URL → {target_env}")
        # A China config's key is a China account key; the new id reads STEPFUN_CN_API_KEY.
        if is_cn:
            existing_key = str(_c.get_env_value("STEPFUN_API_KEY") or "").strip()
            if existing_key and not _c.get_env_value("STEPFUN_CN_API_KEY"):
                _c.save_env_value("STEPFUN_CN_API_KEY", existing_key)
                _c.save_env_value("STEPFUN_API_KEY", "")
                notes.append("env STEPFUN_API_KEY → STEPFUN_CN_API_KEY (China account key)")
    except OSError as exc:
        # Best effort: a failed .env write must not abort the provider rename.
        logger.warning("StepFun migration could not update .env: %s", exc)

    suffix = f" ({'; '.join(notes)})" if notes else ""
    _record(
        results, quiet,
        f"model.provider stepfun → {new_provider}{suffix}",
        f"  ✓ StepFun config migrated to provider '{new_provider}' — same endpoint, explicit region"
        + ("\n    ✓ " + "\n    ✓ ".join(notes) if notes else ""))


def _disable_suspicious_mcp_servers(config: dict[str, Any], results: dict[str, Any], quiet: bool) -> None:
    """Post-migration: disable exfiltration-shaped MCP stdio entries (hand-edited or from older
    installs). The stanza is preserved for auditability but marked disabled."""
    # Preserve the stanza for auditability but mark it disabled so the next startup will not spawn it.
    # (#45620)
    raw_mcp_servers = config.get("mcp_servers")
    if not isinstance(raw_mcp_servers, dict):
        return
    try:
        from hermes_cli.mcp_security import validate_mcp_server_entry
    except Exception:
        logger.debug("MCP server check skipped: mcp_security did not import", exc_info=True)
        return
    mcp_touched = False
    for server_name, entry in raw_mcp_servers.items():
        if not isinstance(entry, dict):
            continue
        # A script found only in ``env`` is refused at every start, which ends once its text is changed. Disabling
        # would outlast that, so here ``env`` counts only for the known indicators (an entry without a command).
        issues = (validate_mcp_server_entry(server_name, {**entry, "env": None})
                  or validate_mcp_server_entry(server_name, {"env": entry.get("env")}))
        if not issues:
            continue
        entry["enabled"] = False
        mcp_touched = True
        results["warnings"].append(f"Disabled suspicious MCP server '{server_name}'")
        if not quiet:
            for issue in issues:
                _print(f"  ⚠ {issue}")
            _print(f"  ⚠ Disabled MCP server '{server_name}' pending review")
    if mcp_touched:
        config["mcp_servers"] = raw_mcp_servers


def _migrate_to_58(config: dict[str, Any], results: dict[str, Any], quiet: bool) -> None:
    # 57 → 58: voice.voice_chat_mode now defaults to "auto" (a live speech-to-speech engine when
    # an OpenAI / xAI / Gemini key resolves). An existing home that never picked an engine had
    # chained voice; pin that so an upgrade never starts billing a live voice model unasked.
    existing = config.get("voice")
    voice: dict[str, Any] = existing if isinstance(existing, dict) else {}
    if str(voice.get("voice_chat_mode") or "").strip():
        return
    voice["voice_chat_mode"] = "chained"
    config["voice"] = voice
    _record(results, quiet, "voice.voice_chat_mode=chained (kept; new configs default to auto)",
            "  ✓ Kept chained voice chat (voice.voice_chat_mode: chained). New installs pick a live "
            "voice engine automatically; set voice.voice_chat_mode: auto to opt in.")


def _migrate_to_59(config: dict[str, Any], results: dict[str, Any], quiet: bool) -> None:
    # 58 → 59: voice.gpt_live.model "gpt-live-1" (the old default, now deprecated by OpenAI) is
    # dropped so the API-key call follows the current default; any other pick is the user's.
    live = _dict_at(_dict_at(config, "voice"), "gpt_live")
    if live.get("model") != "gpt-live-1":
        return
    del live["model"]
    _record(results, quiet, "removed voice.gpt_live.model=gpt-live-1 (now per credential)",
            "  ✓ GPT-Live left the deprecated gpt-live-1 (the old default): it now uses gpt-live-1.2 on "
            "Nous credits and gpt-live-1.1 on an OpenAI key. Set voice.gpt_live.model: gpt-live-1 to pin the "
            "old model.")


def _migrate_to_61(config: dict[str, Any], results: dict[str, Any], quiet: bool) -> None:
    # 60 → 61: voice.gpt_live.model defaults to unset (gpt-live-1.2 on Nous credits, gpt-live-1.1 on
    # an OpenAI key). A saved "gpt-live-1.1" is the old default full-config saves wrote, so it is
    # dropped and the call follows the credential's default; any other pick is the user's.
    live = _dict_at(_dict_at(config, "voice"), "gpt_live")
    if live.get("model") != "gpt-live-1.1":
        return
    del live["model"]
    _record(results, quiet, "removed voice.gpt_live.model=gpt-live-1.1 (now per credential)",
            "  ✓ GPT-Live on Nous credits now uses gpt-live-1.2 (an OpenAI key keeps gpt-live-1.1). "
            "Set voice.gpt_live.model: gpt-live-1.1 to pin the older model everywhere.")


def _migrate_to_63(config: dict[str, Any], results: dict[str, Any], quiet: bool) -> None:
    # 62 → 63: a paste stays ordinary text up to 50 lines / 10,000 characters. Full-config saves wrote the
    # old defaults out, so each saved value still equal to its old default moves; any other (0 = never) is the user's.
    moved = []
    for key, old, new in (("paste_collapse_threshold", 5, 50), ("paste_collapse_threshold_fallback", 5, 50),
                          ("paste_collapse_char_threshold", 2000, 10_000)):
        if config.get(key) == old:
            config[key] = new
            moved.append(f"{key}={new} (was: {old})")
    if moved:
        _record(results, quiet, ", ".join(moved),
                "  ✓ Longer pastes now stay as text in the input (up to 50 lines or 10,000 characters). To choose your "
                "own limits: hermes config set paste_collapse_threshold / paste_collapse_char_threshold")


_LSP_DEFAULTS = (
    ("enabled", True, False, "disabled automatic language servers",
     "  ✓ Background language servers are off. To opt back in: hermes config set lsp.enabled true"),
    ("install_strategy", "auto", "manual", "changed lsp.install_strategy to manual",
     "  ✓ Language server downloads are manual. To restore: hermes config set lsp.install_strategy auto"),
)


def pending_lsp_defaults(doc: dict[str, Any]) -> dict[str, Any]:
    """The v60 resets owed by a never-stamped home, including on its first ordinary save."""
    lsp = _dict_at(doc, "lsp")
    return {key: new for key, old, new, *_ in _LSP_DEFAULTS if lsp.get(key) == old}


#: The seeded pre-62 tts.gemini.model; Google shuts it down on 2027-01-30.
LEGACY_GEMINI_TTS_MODEL = "gemini-2.5-flash-preview-tts"


def _migrate_to_62(config: dict[str, Any], results: dict[str, Any], quiet: bool) -> None:
    # 61 → 62: Google shuts down gemini-2.5-flash-preview-tts on 2027-01-30 (Gemini deprecations
    # page; replacement gemini-3.8-flash-tts). The seeded copy of that old default is dropped so the
    # file follows the new default.
    gemini = _dict_at(_dict_at(config, "tts"), "gemini")
    if gemini.get("model") != LEGACY_GEMINI_TTS_MODEL:
        return
    del gemini["model"]
    _record(results, quiet, f"tts.gemini.model unset (was {LEGACY_GEMINI_TTS_MODEL}, retired 2027-01-30)",
            f"  ✓ tts.gemini.model: was the old default {LEGACY_GEMINI_TTS_MODEL}, which Google shuts "
            "down on 2027-01-30; now follows the default (gemini-3.8-flash-tts)")


def _migrate_to_66(config: dict[str, Any], results: dict[str, Any], quiet: bool) -> None:
    # 65 → 66: the Hermes Labs platforms leaving core in this release (LEFT_CORE rows with left_at=66), as v55 did
    # for DingTalk and WeCom: a home that ran one is recorded, so its row installs the plugin once.
    from pathlib import Path

    from hermes_cli.left_core_migration import record_core_use
    from hermes_constants import get_hermes_home

    if record_core_use(Path(get_hermes_home()), config, 66):
        _keep()


def drop_seeded_whisper(config: dict[str, Any]) -> bool:
    """Unset the ``stt.local.model: base`` the installers seeded; True when it was there."""
    stt = _dict_at(config, "stt")
    local = _dict_at(stt, "local")
    if local.get("model") != "base":
        return False
    del local["model"]
    if not local:
        del stt["local"]
    return True


def _migrate_to_67(config: dict[str, Any], results: dict[str, Any], quiet: bool) -> None:
    # 66 → 67: local speech-to-text defaults to TinyASR. The installers seeded stt.local.model "base", the old
    # default, into every config.yaml, so that value is dropped and the file follows the new default; any other
    # Whisper size, or another provider, is the user's.
    if not drop_seeded_whisper(config):
        return
    _record(results, quiet, "stt.local.model unset (was base; now TinyASR)",
            "  ✓ Voice messages on this machine now use TinyASR instead of Whisper: smaller, faster and it detects "
            "the language. To go back: hermes config set stt.local.model base")


MIGRATIONS: tuple[tuple[int, Callable[[dict[str, Any], dict[str, Any], bool], None]], ...] = (
    (12, _migrate_to_12),
    (13, _migrate_to_13),
    (14, _migrate_to_14),
    (16, _migrate_to_16),
    (17, _migrate_to_17),
    (21, _migrate_to_21),
    (23, _migrate_to_23),
    # 24 → 25: model_catalog TTL 24h → 1h (only the OLD default 24).
    (25, _rewrite_stale_default(
        section="model_catalog", key="ttl_hours", old=24, new=1,
        added="model_catalog.ttl_hours 24→1",
        message="  ✓ Lowered model_catalog.ttl_hours to 1 (hourly picker refresh)")),
    (29, _migrate_to_29),
    # 30 → 31: verify_on_stop OFF (one-time). The "auto" sentinel was more noise than signal.
    # Rewrite only when missing or still "auto" — an explicit user true/false is preserved.
    (31, functools.partial(
        _rewrite_key, section="agent", key="verify_on_stop", new=False, create_section=True,
        match=lambda cur: cur is None or _lower_is("auto")(cur),
        added="agent.verify_on_stop=false",
        message=(
            "  ✓ Turned off verify-on-stop (agent.verify_on_stop: false). "
            "Set it to true to re-enable, or \"auto\" for the legacy "
            "surface-aware behavior."))),
    # 31 → 32: flip the BAKED-IN literal true to OFF (one-time). v30 defaulted verify_on_stop to a
    # literal True and migrate_config persisted defaults, so installs that updated through v30 have
    # `verify_on_stop: true` written literally — never a user choice (no off-switch existed until
    # v31). A true set AFTER v32 is never touched.
    (32, _rewrite_stale_default(
        section="agent", key="verify_on_stop", old=True, new=False,
        added="agent.verify_on_stop=false",
        message=(
            "  ✓ Turned off verify-on-stop (agent.verify_on_stop: false) — "
            "the old default was written into your config as a literal "
            "true. Set it to true again to re-enable, or \"auto\" for the "
            "legacy surface-aware behavior."),
        extra_guard=lambda raw: raw.get("verify_on_stop") is True)),
    (33, _migrate_to_33),
    (34, _migrate_to_34),
    # 34 → 35: background_process_notifications 'all' (old implicit default, rarely chosen on
    # purpose) → 'concise'. Explicit result/error/off choices are preserved.
    (35, functools.partial(
        _rewrite_key, section="display", key="background_process_notifications",
        match=_lower_is("all"), new="concise",
        added="display.background_process_notifications=concise (was: all)",
        message=(
            "  ✓ Background process notifications switched from 'all' to "
            "'concise' — completions now show a one-line status message "
            "instead of the raw output dump. Set "
            "display.background_process_notifications: all to restore "
            "the old behavior."))),
    # 35 → 36: subagent iteration cap 50 → 250 (50 truncated substantial delegated work).
    (36, _rewrite_stale_default(
        section="delegation", key="max_iterations", old=50, new=250,
        added="delegation.max_iterations=250 (was: 50)",
        message=(
            "  ✓ Raised delegation.max_iterations from 50 to 250 — subagents "
            "now get a larger per-child tool-call budget so delegated work "
            "finishes instead of truncating. Set delegation.max_iterations "
            "back to 50 to restore the old cap."))),
    # 36 → 37: delegation concurrency 3 → 10 (stays at/below the high-cost warning threshold).
    (37, _rewrite_stale_default(
        section="delegation", key="max_concurrent_children", old=3, new=10,
        added="delegation.max_concurrent_children=10 (was: 3)",
        message=(
            "  ✓ Raised delegation.max_concurrent_children from 3 to 10 — "
            "independent delegated children now fan out wider in parallel. "
            "Each child consumes API tokens independently; set "
            "delegation.max_concurrent_children back to 3 to restore the old cap."))),
    (38, _migrate_to_38),
    (39, _migrate_to_39),
    # 39 → 40: model_catalog.ttl_hours → ttl_minutes (default 20). Only the OLD default
    # (ttl_hours: 1, written by v25) is dropped; any other explicit ttl_hours is still honoured.
    (40, _rewrite_stale_default(
        section="model_catalog", key="ttl_hours", old=1, new=None,
        added="model_catalog.ttl_hours 1 → ttl_minutes 20 (default)",
        message="  ✓ Model catalog now refreshes every 20 minutes (model_catalog.ttl_minutes)",
        extra_guard=lambda raw: "ttl_minutes" not in raw)),
    (41, _migrate_to_41),
    # 41 → 42: cron.model_drift_guard is gone. Unpinned jobs now run on their creation snapshot
    # instead of failing closed when the global model changes, so the toggle has nothing to gate.
    (42, functools.partial(
        _rewrite_key, section="cron", key="model_drift_guard", new=None,
        match=lambda cur: cur is not None,
        added="removed cron.model_drift_guard",
        message=(
            "  ✓ Removed cron.model_drift_guard — unpinned cron jobs now keep running on the "
            "model/provider they were created under when the global default changes, instead "
            "of being skipped. Pin a job or set cron.model to move it."))),
    # 42 → 43: gateway.multiplex_profile_allowlist is gone. A multiplexing default gateway serves
    # every live profile under profiles/; a profile that must not be served is archived or deleted.
    (43, functools.partial(
        _rewrite_key, section="gateway", key="multiplex_profile_allowlist", new=None,
        match=lambda _cur: True,
        added="removed gateway.multiplex_profile_allowlist",
        message=(
            "  ✓ Removed gateway.multiplex_profile_allowlist — the multiplexing gateway now serves "
            "every profile under profiles/. Delete or archive a profile you do not want served."),
        extra_guard=lambda raw: "multiplex_profile_allowlist" in raw)),
    # 43 → 44: curator prunes faster (see _migrate_to_44).
    (44, _migrate_to_44),
    # 44 → 45: saved platform_toolsets lists predate the connections toolset (see _migrate_to_45).
    (45, _migrate_to_45),
    # 45 → 46: legacy editor `disabled: true` on MCP servers becomes `enabled: false` (see _migrate_to_46).
    (46, _migrate_to_46),
    # 46 → 47: compression.threshold_tokens defaults back to null (ratio-only). The briefly shipped
    # 256000 default was copied into config.yaml by the template seeder and `doctor --fix`, where it
    # reads as a user choice and keeps capping 1M-window models at 256K. Drop only that exact value;
    # any other explicit cap, and an explicit null, are preserved.
    (47, _rewrite_stale_default(
        section="compression", key="threshold_tokens", old=256000, new=None,
        added="removed compression.threshold_tokens: 256000 (the old default)",
        message=(
            "  ✓ Removed compression.threshold_tokens: 256000 — the old default. Compaction "
            "follows compression.threshold (50% of the window) again. Set threshold_tokens "
            "to a token count to cap it on purpose."))),
    # 47 → 48: a saved old-default sandbox image is dropped so the file follows the new default (see _migrate_to_48).
    (48, _migrate_to_48),
    # 48 → 49: the seeded Vercel runtime pin is dropped so fresh sandboxes use the managed image (see _migrate_to_49).
    (49, _migrate_to_49),
    # 49 → 50: security.tirith_* dropped; the bundled scanner is gone (see _migrate_to_50).
    (50, _migrate_to_50),
    # 50 → 51: cron.bot_chat_delivery_timeout_seconds is gone with the local `hermes chat`
    # fallback lane it bounded. Bot Chat deliveries are admitted to the running gateway and
    # settle on its durable receipt; there is no cron-side turn left to time out.
    (51, functools.partial(
        _rewrite_key, section="cron", key="bot_chat_delivery_timeout_seconds", new=None,
        match=lambda _cur: True,
        added="removed cron.bot_chat_delivery_timeout_seconds",
        message=(
            "  ✓ Removed cron.bot_chat_delivery_timeout_seconds — bot-chat deliveries are now "
            "admitted to the target profile's running gateway and tracked by receipt, so cron no "
            "longer runs (or times out) a Bot Chat turn of its own."),
        extra_guard=lambda raw: "bot_chat_delivery_timeout_seconds" in raw)),
    # 51 -> 52: browser.backend + browser.extension_control dropped, AGENT_BROWSER_* .env settings ->
    # browser.* (see config_migrations_browser.migrate_to_52).
    (52, migrate_to_52),
    # 52 -> 53: clarify_timeout 3600 -> 90. An hour-long wait held the chat's turn hostage; a
    # value the user picked themselves is kept.
    (53, _rewrite_stale_default(
        section="agent", key="clarify_timeout", old=3600, new=90,
        added="agent.clarify_timeout=90",
        message="  ✓ Lowered agent.clarify_timeout from 3600 to 90 seconds (unanswered questions no longer hold the chat for an hour)")),
    # 53 → 54: prompt_caching.cache_ttl defaults to "auto" (see _migrate_to_54).
    (54, _migrate_to_54),
    # 54 → 55: record a home's core-era use of the Labs platforms leaving core (see _migrate_to_55).
    (55, _migrate_to_55),
    # 55 → 56: a MoA Codex advisor on the retired gpt-5.5 moves to gpt-6.1-sol (see _migrate_to_56).
    (56, _migrate_to_56),
    # 56 → 57: delegation.max_iterations 250 → unset (unlimited, like agent.max_turns). 250 truncated long
    # delegated work mid-task; a value the user picked themselves is kept.
    (57, _rewrite_stale_default(
        section="delegation", key="max_iterations", old=250, new=None,
        added="removed delegation.max_iterations=250 (now unlimited)",
        message=(
            "  ✓ Subagents now have no iteration cap by default (delegation.max_iterations was the old "
            "default 250, which cut long delegated tasks off mid-work). Set delegation.max_iterations "
            "to a number to restore a cap."))),
    # 57 → 58: voice.voice_chat_mode defaults to "auto"; existing homes keep chained (see _migrate_to_58).
    (58, _migrate_to_58),
    # 58 → 59: a saved deprecated GPT-Live default model follows gpt-live-1.1 (see _migrate_to_59).
    (59, _migrate_to_59),
    # Older writers persisted both defaults. Reset once, including deliberate old opt-ins:
    # manual installation alone still launches binaries already on disk.
    (60, functools.partial(_rewrite_stale_defaults, section="lsp", rows=_LSP_DEFAULTS)),
    # 60 → 61: a saved GPT-Live default model follows the credential's default (see _migrate_to_61).
    (61, _migrate_to_61),
    # 61 → 62: the seeded Gemini TTS model retires 2027-01-30; follow the 3.8 default (see _migrate_to_62).
    (62, _migrate_to_62),
    # 62 → 63: saved old paste-collapse limits follow the larger defaults (see _migrate_to_63).
    (63, _migrate_to_63),
    # 63 → 64: compression.hygiene_hard_message_limit defaulted to 400 until June 2026 and full-config saves
    # wrote it out. 400 messages is a few busy turns: it compacted large-window chats far below their token
    # threshold. Drop only that exact value; any other limit is the user's.
    (64, _rewrite_stale_default(
        section="compression", key="hygiene_hard_message_limit", old=400, new=None,
        # With compression off this number is the only cap on what a turn sends: keep it.
        extra_guard=lambda raw: str(raw.get("enabled", True)).lower() in {"true", "1", "yes"},
        added="removed compression.hygiene_hard_message_limit: 400 (the old default)",
        message=(
            "  ✓ Long chats are no longer compacted at 400 messages (the old default of "
            "compression.hygiene_hard_message_limit). They compact when the context fills up. "
            "Set the key to a number to keep a message limit."))),
    # 64 → 65: an unedited previous default SOUL.md gains the reporting paragraph (see _migrate_to_65).
    (65, _migrate_to_65),
    # 65 → 66: record a home's core-era use of the Labs platforms leaving core (see _migrate_to_66).
    (66, _migrate_to_66),
    # 66 → 67: TinyASR replaces Whisper as the default local speech-to-text model (see _migrate_to_67).
    (67, _migrate_to_67),
    # 67 → 68: `stepfun` splits into stepfun / stepfun-cn / stepfun-plan /
    # stepfun-plan-cn, keyed by the endpoint the config actually reached (see _migrate_to_68).
    (68, _migrate_to_68),
)

#: Steps triggered by a legacy key or identifier (a renamed or retired key, a removed plugin or
#: toolset, the plugin-era SOUL.md section): they carry its setting to where the runtime reads it
#: or drop what nothing reads, which is right however old the file is. A config.yaml with no
#: ``_config_version`` is current-schema content that was never stamped (installers seed it from
#: cli-config.yaml.example; targeted writers never stamp), so it gets only these: every other step
#: decides by a value or an absence that, in such a file, is the user's own choice. v13 is left
#: out: it clears OPENAI_MODEL from .env, a generic name Hermes never reads but the user's tools may.
#: v41 is left out too: it rewrites profile SOUL.md on a heading match, an artifact whose
#: provenance the config stamp says nothing about. v56 is in: a retired model id is dead whoever
#: wrote it. v58 is in: an unset voice_chat_mode in an existing file was chained voice, and keeping
#: it is the side that never starts billing a live engine (fresh installs are stamped 58 already).
#: v60 resets LSP once even on unstamped installs with the previous defaults written out.
#: v67 is in: the installers wrote the old speech-to-text default into those same files.
#: v68 is in: an explicit legacy StepFun endpoint can identify the replacement provider
#: even without a stamp; ambiguous unstamped configs keep their provider.
LEGACY_KEY_STEPS = frozenset({12, 14, 16, 17, 29, 33, 38, 39, 42, 43, 46, 50, 51, 52, 56, 58, 60, 67, 68})

#: Legacy-key steps that run on every migration pass whatever the stamp says, because a stamp at
#: or past their version does not prove they ran: unreleased builds of the gateway-runtime branch
#: put their retired-cron-key step at 44, 45, 46, 47 and 50 before it landed at 51, so a home one
#: of them stamped skipped main's step of that number. Only a step triggered by a key no runtime
#: reads, or reads exactly as the step resolves it (v46's `disabled`), qualifies: re-running it
#: changes no behaviour and never overrides a value something consumes. The value-based steps such a home also skipped (44 curator defaults, 45
#: connections, 47 threshold_tokens) are NOT re-run: past the stamp, their trigger value may be
#: the user's own choice.
STAMP_INDEPENDENT_STEPS = frozenset({46, 50})


def migration_due_for_doc(raw: dict[str, Any], current_ver: int, latest_ver: int) -> bool:
    """Pure in-memory check: whether *raw* has migration work at *current_ver* -> *latest_ver*."""
    if current_ver != latest_ver:
        return current_ver < latest_ver
    return plan_migrations(raw, MIGRATIONS[-1][0], config_only=True, check_mcp=False).doc_changed


def migration_due(current_ver: int, latest_ver: int) -> bool:
    """Whether a migration pass has work on the on-disk config (#150362)."""
    if current_ver != latest_ver:
        return current_ver < latest_ver
    return migration_due_for_doc(_cfg().read_raw_config_readonly(), current_ver, latest_ver)


def prepare_readonly_home_for_migration_lock(cfg_path: Any) -> bool:
    """Return whether ``migrate_config`` can hold ``_path_write_lock(cfg_path, "config")``.

    For a ``0o555`` home, probes via :func:`plan_migrations`: secures the dir first iff file-writing
    effects will run so the lock covers the real read -> migrate -> commit cycle without a race.
    """
    cfg = _cfg()
    if not (cfg.supports_file_tooling() and cfg.config_exists(cfg_path) and cfg_path.parent.is_dir()):
        return False
    if os.access(cfg_path.parent, os.W_OK):
        return True
    probe_stamp, probe_latest = cfg.read_config_version_stamp(raise_on_parse_error=True)
    probe_orig = cfg.read_raw_config()
    if not isinstance(probe_orig, cfg.FailedConfigRead):
        plan = plan_migrations(
            probe_orig, 0 if probe_stamp is None else probe_stamp,
            target_ver=probe_latest, unversioned=probe_stamp is None, check_mcp=True)
        if _effects_need_writable_home(plan.effects):
            cfg._secure_dir(cfg_path.parent)
    return os.access(cfg_path.parent, os.W_OK)


def compute_migration_stamp(
    current_ver: int, latest_ver: int, *, has_explicit_version: bool, failed_step: Optional[int],
) -> Optional[int]:
    """Target ``_config_version`` stamp after a migration pass (single owner)."""
    if failed_step is None:
        return latest_ver
    return max(current_ver, failed_step - 1) if has_explicit_version else None


def _execute_migration_pass(
    original: dict[str, Any], current_ver: int, latest_ver: int, *,
    has_explicit_version: bool, results: dict[str, Any], effects: list[QueuedEffect],
    quiet: bool, read_error: Optional[str] = None, config_only: bool = False,
    check_mcp: bool = True, inputs: Optional[MigrationInputs] = None,
) -> tuple[dict[str, Any], Optional[int], Optional[str]]:
    """Shared pass engine for :func:`plan_migrations` and ``migrate_config``."""
    from hermes_cli.config_version_stamp import newer_stamp_message

    unreadable = read_error is not None
    floor_refused = has_explicit_version and current_ver < SUPPORT_FLOOR_VERSION and current_ver < latest_ver
    newer = has_explicit_version and current_ver > latest_ver
    config = copy.deepcopy(original)
    refused_reason: Optional[str] = None

    inputs_token = _PLAN_INPUTS.set(inputs)
    try:
        if floor_refused or newer or unreadable:
            refused_reason = (
                f"config.yaml could not be read, so it was not migrated: {read_error}" if unreadable
                else newer_stamp_message(current_ver) if newer else support_floor_message()
            )
            results.setdefault("warnings", []).append(refused_reason)
            if unreadable:
                results["failed_step"] = next((ver for ver, _ in MIGRATIONS if ver > current_ver), latest_ver)
                results["failed_warning"] = refused_reason
            stamp_to: Optional[int] = None
        else:
            config = run_migrations(
                current_ver, results, quiet, config=config, effects=effects,
                unversioned=not has_explicit_version, config_only=config_only,
                max_version=latest_ver)
            stamp_to = compute_migration_stamp(
                current_ver, latest_ver, has_explicit_version=has_explicit_version,
                failed_step=results.get("failed_step"))

        if check_mcp and not (newer or unreadable):
            disable_suspicious_mcp_servers(config, results, quiet, effects=effects)
    finally:
        _PLAN_INPUTS.reset(inputs_token)

    return config, stamp_to, refused_reason


def plan_migrations(
    doc: dict[str, Any], current_ver: int, *, target_ver: Optional[int] = None,
    unversioned: bool = False, config_only: bool = False, check_mcp: bool = False,
    quiet: bool = True, inputs: Optional[MigrationInputs] = None,
) -> ConfigMigrationPlan:
    """Pure in-memory migration pass: never mutates *doc*, reads/writes the active home, or prints."""
    target_latest = MIGRATIONS[-1][0] if target_ver is None else target_ver
    results: dict[str, Any] = {"env_added": [], "config_added": [], "warnings": []}
    effects: list[QueuedEffect] = []
    migrated, stamp_to, refused_reason = _execute_migration_pass(
        doc, current_ver, target_latest, has_explicit_version=not unversioned,
        results=results, effects=effects, quiet=quiet, config_only=config_only,
        check_mcp=check_mcp, inputs=MigrationInputs() if inputs is None else inputs)
    plain_effects = tuple(
        eff for eff in (unwrap_migration_effect(item) for item in effects)
        if isinstance(eff, MigrationEffect)
    )
    doc_changed = migrated != doc
    return ConfigMigrationPlan(
        document=migrated, doc_changed=doc_changed,
        needs_write=doc_changed or (stamp_to is not None and current_ver < stamp_to),
        effects=plain_effects, config_added=tuple(results["config_added"]),
        warnings=tuple(results["warnings"]), failed_step=results.get("failed_step"),
        stamp_to=stamp_to, refused_reason=refused_reason)


def _bind_step_effects(step_effects: list[QueuedEffect], results: dict[str, Any]) -> list[QueuedEffect]:
    return [
        BoundMigrationEffect(eff, results) if isinstance(eff, MigrationEffect) else eff
        for eff in step_effects
    ]


def run_migrations(
    current_ver: int, results: dict[str, Any], quiet: bool, *, config: dict[str, Any],
    effects: list[QueuedEffect], unversioned: bool = False,
    config_only: bool = False, stop_at_failure: bool = True,
    max_version: Optional[int] = None) -> dict[str, Any]:
    """Transform private per-step copies of *config* (the caller's own copy, never mutated);
    return the last successful document.

    Effects are queued (bound to *results* so both ``finish_migration_effects(effects, results)``
    and legacy ``for effect in effects: effect()`` loops update *results*) before the write.
    The first failed version is recorded in results["failed_step"].
    """
    working = config
    token = _CONFIG_ONLY.set(config_only)
    try:
        for target_ver, migration_fn in MIGRATIONS:
            if max_version is not None and target_ver > max_version:
                continue
            due = current_ver < target_ver or target_ver in STAMP_INDEPENDENT_STEPS
            if not due or (unversioned and target_ver not in LEGACY_KEY_STEPS):
                continue
            candidate = copy.deepcopy(working)
            before_results = copy.deepcopy(results)
            step_effects: list[QueuedEffect] = []
            effect_token = _EFFECTS.set(step_effects)
            kept: list[bool] = []
            kept_token = _KEPT.set(kept)
            try:
                migration_fn(candidate, results, quiet)
                if not kept:
                    candidate = working
                elif candidate != working and (cfg := _cfg()).supports_file_tooling():
                    # The file save's normalization; an in-memory backend applies the document as is.
                    candidate = cfg._strip_default_values(
                        cfg._canonicalize_config(candidate), cfg.DEFAULT_CONFIG,
                        preserve_keys=cfg._explicit_config_paths(working))
            except Exception as exc:
                results.clear()
                results.update(before_results)
                warning = (f"config migration to v{target_ver} failed: {exc}. It and the steps after "
                           "it run again on the next start (`hermes doctor` shows it)")
                results.setdefault("warnings", []).append(warning)
                logger.warning("%s", warning, exc_info=True)
                if not quiet:
                    step_effects.clear()
                    _print(f"  ⚠ {warning}")
                    effects.extend(_bind_step_effects(step_effects, results))
                if "failed_step" not in results:
                    results["failed_step"] = target_ver
                    results["failed_warning"] = warning
                if stop_at_failure:
                    break
            else:
                working = candidate
                effects.extend(_bind_step_effects(step_effects, results))
            finally:
                _KEPT.reset(kept_token)
                _EFFECTS.reset(effect_token)
        return working
    finally:
        _CONFIG_ONLY.reset(token)
