"""Bind authenticated event identity and a routed privacy snapshot for MCP dispatch."""

import dataclasses
import logging
from contextvars import ContextVar

from gateway.session import SessionContext

logger = logging.getLogger(__name__)


def _load_redact_pii_policy() -> bool:
    # Strict read: no last-good fallback and no fail-open {} (the normal gateway loader swallows
    # policy I/O/parse errors). Same pipeline as the gateway: ${VAR} expansion, managed overlay.
    from gateway.run import _gateway_config_home
    from hermes_cli.config_effective import load_user_config_effective

    raw = load_user_config_effective(_gateway_config_home() / "config.yaml", fail_closed=True, backup=False)
    privacy = raw.get("privacy")
    if privacy is None:
        privacy = {}
    if not isinstance(privacy, dict):
        raise ValueError("privacy must be a YAML mapping")
    value = privacy.get("redact_pii", False)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = value.strip().casefold()
        if text in {"true", "1", "yes", "on"}:
            return True
        if text in {"false", "0", "no", "off"}:
            return False
    raise ValueError("privacy.redact_pii must be true or false")


def bind_session_context_for_turn(runner, context: SessionContext) -> tuple[list, bool | None]:
    from gateway.run import _profile_runtime_scope

    try:
        if getattr(runner.config, "multiplex_profiles", False):
            profile_home = runner._resolve_profile_home_for_source(context.source, strict=True)
            with _profile_runtime_scope(profile_home):
                redact_pii = _load_redact_pii_policy()
        else:
            redact_pii = _load_redact_pii_policy()
    except Exception:
        # Do not log raw identifiers or config values while handling a privacy failure.
        logger.warning("Session privacy policy unavailable; omitting external MCP session metadata")
        redact_pii = None
    from gateway.session_context import _SESSION_REDACT_PII
    tokens = runner._set_session_env(context)
    _SESSION_REDACT_PII.set(redact_pii)
    return tokens, redact_pii


def source_with_trigger_message_id(event, source=None):
    source = source if source is not None else event.source
    message_id = str(getattr(event, "message_id", None) or "").strip()
    if message_id and dataclasses.is_dataclass(source) and message_id != getattr(source, "message_id", None):
        source = dataclasses.replace(source, message_id=message_id)
        event.source = source
    return source


def bind_followup_event_context(runner, event, *, session_key: str, session_id: str):
    # Recursive queued turns execute in the original task, so they must replace
    # its identity before starting any work for the next authenticated event.
    source = source_with_trigger_message_id(event)
    context = SessionContext(source=source, connected_platforms=[], home_channels={},
                             session_key=session_key, session_id=session_id, turn_event=event)
    try:
        bind_session_context_for_turn(runner, context)
    except Exception:
        # The opener's identity must not ride into this turn: withhold external metadata instead.
        from gateway.session_context import _SESSION_REDACT_PII
        logger.warning("Queued follow-up identity could not be bound; omitting external MCP session metadata")
        _SESSION_REDACT_PII.set(None)
    return source


def _session_context_vars() -> list[ContextVar]:
    from gateway import session_context

    found = {id(v): v for v in vars(session_context).values() if isinstance(v, ContextVar)}
    found.update({id(v): v for v in session_context._VAR_MAP.values()})
    return list(found.values())


def snapshot_session_binding() -> list[tuple[ContextVar, object]]:
    """Every gateway session context variable with its current value (identity, actor, privacy)."""
    return [(var, var.get()) for var in _session_context_vars()]


def restore_session_binding(snapshot: list[tuple[ContextVar, object]]) -> None:
    for var, value in snapshot:
        var.set(value)
