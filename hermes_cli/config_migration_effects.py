"""Declarative migration effects and pure migration plan records (#151791 Step 8)."""

from __future__ import annotations

import builtins
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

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
class RemoveEnvIfEquals:
    name: str
    value: str
    notice: str
    quiet: bool = False


MigrationEffect = PrintNotice | ClearEnv | MakeDir | StripSoulProtocol | RemoveEnvIfEquals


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


def _cfg():
    from hermes_cli import config

    return config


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


def _apply_remove_env_if_equals(effect: RemoveEnvIfEquals) -> None:
    cfg = _cfg()
    if (cfg.get_env_value_prefer_dotenv(effect.name) or "").strip() == effect.value:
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
    elif isinstance(target, RemoveEnvIfEquals):
        _apply_remove_env_if_equals(target)
    else:
        target()
