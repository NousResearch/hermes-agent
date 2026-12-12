"""Pluggable whole-turn runtime provider contract and registry.

Plugins register a :class:`TurnRuntimeProvider` via
:meth:`hermes_cli.plugins.PluginContext.register_turn_runtime_provider`. When a profile sets
``model.turn_runtime: <name>`` in ``config.yaml``, :func:`run_configured_turn_runtime` intercepts
the turn before the generic LLM loop (mirroring ``codex_app_server``) and hands the provider a
narrow :class:`TurnRuntimeContext` instead of private ``AIAgent`` / loop internals.
"""

from __future__ import annotations

import abc
from collections.abc import Callable, Mapping
from dataclasses import dataclass
import logging
import os
from pathlib import Path
from typing import Any, Optional

from agent.provider_base import ProviderBase
from agent.provider_registry import ProviderRegistry, is_available_safe, lower_key
from hermes_cli.config import load_config_readonly

logger = logging.getLogger(__name__)

BUILTIN_RUNTIMES: frozenset[str] = frozenset({"default", "codex_app_server"})


@dataclass(frozen=True)
class TurnRuntimeContext:
    """Narrow public contract passed to a whole-turn runtime plugin."""

    user_message: Any
    cwd: str
    session_id: str
    task_id: str
    profile_name: str
    is_subagent: bool
    config: Mapping[str, Any]
    emit_delta: Callable[[str], None]
    emit_tool_progress: Callable[..., None]
    drain_steer: Callable[[], Optional[str]]
    is_interrupted: Callable[[], bool]


@dataclass(frozen=True)
class TurnRuntimeResult:
    """Normalized outcome returned by :meth:`TurnRuntimeProvider.run_turn`."""

    response: str
    exit_reason: str = ""
    failed: bool = False
    interrupted: bool = False


class TurnRuntimeProvider(ProviderBase):
    """Whole-turn external runtime (e.g. a native ACP agent session)."""

    def is_available(self) -> bool:
        """Return True when this runtime can execute turns in the current environment."""
        return True

    @abc.abstractmethod
    def run_turn(self, ctx: TurnRuntimeContext) -> TurnRuntimeResult:
        """Execute one complete user turn and return its final response."""


def _warn_builtin_collision(name: str) -> None:
    logger.warning("Ignoring turn runtime provider '%s': conflicts with a built-in runtime.", name)


_registry: ProviderRegistry[TurnRuntimeProvider] = ProviderRegistry(
    label="TurnRuntime",
    provider_cls=TurnRuntimeProvider,
    logger=logger,
    normalize=lower_key,
    builtin_names=BUILTIN_RUNTIMES,
    on_builtin_collision=_warn_builtin_collision,
)
_registry.export(globals())


def configured_turn_runtime(config: Optional[Mapping[str, Any]] = None) -> tuple[str, dict[str, Any]]:
    """Return ``(runtime_name, runtime_settings)`` from ``model.turn_runtime``, or ``("", {})``."""
    if config is None:
        config = load_config_readonly() or {}
    model_cfg = config.get("model") if isinstance(config, Mapping) else None
    if not isinstance(model_cfg, Mapping):
        return "", {}
    raw = model_cfg.get("turn_runtime")
    name = raw.strip().lower() if isinstance(raw, str) else ""
    if not name or name in BUILTIN_RUNTIMES:
        return "", {}
    runtimes = model_cfg.get("turn_runtimes")
    settings: Any = None
    if isinstance(runtimes, Mapping):
        settings = next(
            (v for k, v in runtimes.items() if isinstance(k, str) and k.strip().lower() == name),
            None,
        )
    return name, dict(settings) if isinstance(settings, Mapping) else {}


def _resolve_provider(name: str) -> tuple[Optional[TurnRuntimeProvider], str]:
    provider = _registry.get_provider(name)
    if provider is None:
        from hermes_cli.plugins import discover_plugins  # health: allow PLC0415 -- avoid agent<->plugins import cycle

        discover_plugins()
        provider = _registry.get_provider(name)
    if provider is None:
        return None, (
            f"Turn runtime '{name}' is not installed or not enabled in this profile. "
            "Install/enable the plugin providing it, or remove `model.turn_runtime` from config.yaml."
        )
    if not is_available_safe(provider, logger, "turn runtime provider %s.is_available() raised %s"):
        return None, (
            f"Turn runtime '{name}' is unavailable in this environment. "
            "Check its plugin configuration or remove `model.turn_runtime` from config.yaml."
        )
    return provider, ""


def _build_context(agent: Any, s: Any, settings: Mapping[str, Any]) -> TurnRuntimeContext:
    from tools.terminal_tool import get_session_cwd  # health: allow PLC0415 -- avoid agent<->tools startup import

    raw_cwd = getattr(agent, "session_cwd", None) or get_session_cwd(s.effective_task_id) or ""
    delegate_home = getattr(agent, "_delegate_profile_home", None)
    delegate_name = Path(delegate_home).name if isinstance(delegate_home, (str, os.PathLike)) else getattr(delegate_home, "name", None)
    profile_name = str(delegate_name or getattr(agent, "_profile_name", None) or "default")
    is_subagent = bool(getattr(agent, "is_subagent", False) or delegate_home is not None)

    def _emit_delta(text: str) -> None:
        if text:
            agent._fire_stream_delta(text)

    def _emit_tool_progress(
        event: str, tool_name: str, preview: str = "", args: Optional[dict[str, Any]] = None, *, is_error: bool = False
    ) -> None:
        cb = getattr(agent, "tool_progress_callback", None)
        if cb:
            cb(event, tool_name, preview, args or {}, is_error=is_error)

    return TurnRuntimeContext(
        user_message=s.original_user_message,
        cwd=str(raw_cwd),
        session_id=str(getattr(agent, "session_id", None) or ""),
        task_id=str(s.effective_task_id or ""),
        profile_name=profile_name,
        is_subagent=is_subagent,
        config=settings,
        emit_delta=_emit_delta,
        emit_tool_progress=_emit_tool_progress,
        drain_steer=lambda: agent._drain_pending_steer(),
        is_interrupted=lambda: bool(getattr(agent, "_interrupt_requested", False)),
    )


def run_configured_turn_runtime(agent: Any, s: Any) -> bool:
    """Run the profile's configured plugin turn runtime if set; return True when handled."""
    name, settings = configured_turn_runtime()
    if not name:
        return False
    provider, error = _resolve_provider(name)
    if provider is None:
        s.failed = True
        s._turn_exit_reason = f"turn_runtime_unavailable({name})"
        s.final_response = error
        return True
    try:
        result = provider.run_turn(_build_context(agent, s, settings))
        if not isinstance(result, TurnRuntimeResult):
            raise TypeError(
                f"Turn runtime '{name}' returned {type(result).__name__}, expected TurnRuntimeResult"
            )
    except InterruptedError:
        s.interrupted = True
        s._turn_exit_reason = "interrupted"
        return True
    except Exception as exc:
        logger.exception("Turn runtime '%s' failed", name)
        s.failed = True
        s._turn_exit_reason = f"turn_runtime_failed({name})"
        s.final_response = f"Turn runtime '{name}' failed: {type(exc).__name__}: {exc}"
        return True
    s.final_response = result.response
    s.failed = bool(result.failed)
    s.interrupted = bool(result.interrupted)
    s._turn_exit_reason = result.exit_reason or (
        "interrupted" if result.interrupted else f"turn_runtime_failed({name})" if result.failed else f"text_response({name})"
    )
    return True
