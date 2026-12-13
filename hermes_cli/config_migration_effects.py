"""Declarative migration effects and pure migration plan records (#151791 Step 8).

Instead of queuing opaque closures inside migration steps, each step emits frozen, inspectable
:data:`MigrationEffect` data values. Pure callers (:func:`hermes_cli.config_migrations.plan_migrations`)
can dry-run, inspect, and test the entire ladder in memory without touching disk or stdout; live
callers (:func:`apply_migration_effect`) execute each effect idempotently before committing the
migrated document once.
"""

from __future__ import annotations

import builtins
import logging
from dataclasses import dataclass
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


class _ExecutableEffect:
    """Mixin keeping typed declarative effects directly callable for ``run_migrations`` callers."""

    __slots__ = ()

    def __call__(self, results: Optional[dict[str, Any]] = None) -> None:
        apply_migration_effect(self, {} if results is None else results)  # type: ignore[arg-type]


@dataclass(frozen=True, slots=True)
class PrintNotice(_ExecutableEffect):
    """Emit a single user-facing line in step order."""

    message: str


@dataclass(frozen=True, slots=True)
class ClearEnv(_ExecutableEffect):
    """Clear legacy environment variable(s) from ``.env`` when non-empty (v13)."""

    names: tuple[str, ...]
    notice_template: str
    quiet: bool = False


@dataclass(frozen=True, slots=True)
class MakeDir(_ExecutableEffect):
    """Create ``<HERMES_HOME>/<parts...>`` with parents; record a warning on ``OSError`` (v23)."""

    parts: tuple[str, ...]
    warning_template: str = "Could not create {path}: {error}"


@dataclass(frozen=True, slots=True)
class StripSoulProtocol(_ExecutableEffect):
    """Strip the retired plugin-era Bot Mode section from every roster profile's ``SOUL.md`` (v41)."""

    quiet: bool = False


@dataclass(frozen=True, slots=True)
class RemoveEnvIfEquals(_ExecutableEffect):
    """Remove *name* from ``.env`` when its value equals *value* (v49)."""

    name: str
    value: str
    notice: str
    quiet: bool = False


MigrationEffect = PrintNotice | ClearEnv | MakeDir | StripSoulProtocol | RemoveEnvIfEquals
QueuedEffect = MigrationEffect | Callable[[], None]


@dataclass(frozen=True, slots=True)
class MigrationPlan:
    """Result of running the migration ladder purely in memory on a private document copy."""

    document: dict[str, Any]
    changed: bool
    effects: tuple[QueuedEffect, ...]
    config_added: tuple[str, ...]
    env_added: tuple[str, ...]
    warnings: tuple[str, ...]
    failed_step: Optional[int]
    failed_warning: Optional[str]
    stamp_to: Optional[int]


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
    target = _cfg().get_hermes_home().joinpath(*effect.parts)
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        results.setdefault("warnings", []).append(
            effect.warning_template.format(path=target, error=exc)
        )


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
        results.setdefault("config_added", []).append(
            f"removed legacy Bot Mode section from SOUL.md ({joined})"
        )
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
    """Execute one declarative :data:`MigrationEffect` (or legacy zero-arg callable)."""
    if isinstance(effect, PrintNotice):
        builtins.print(effect.message)
    elif isinstance(effect, ClearEnv):
        _apply_clear_env(effect)
    elif isinstance(effect, MakeDir):
        _apply_make_dir(effect, results)
    elif isinstance(effect, StripSoulProtocol):
        _apply_strip_soul_protocol(effect, results)
    elif isinstance(effect, RemoveEnvIfEquals):
        _apply_remove_env_if_equals(effect)
    else:
        effect()
