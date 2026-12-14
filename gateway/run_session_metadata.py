"""Bind authenticated event identity and a routed privacy snapshot for MCP dispatch."""

import dataclasses
import logging
from contextlib import contextmanager

from agent.runtime_cwd import reset_session_cwd, scoped_session_cwd, set_session_cwd
from gateway.session import SessionContext
from gateway.session_context import _SESSION_REDACT_PII
from gateway.session_identity import replace_source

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
    except Exception:  # health: allow BLE001 -- parser errors can contain raw secrets, including in tracebacks
        logger.warning("Session privacy policy unavailable; omitting external MCP session metadata")
        redact_pii = None
    tokens = runner._set_session_env(context)
    _SESSION_REDACT_PII.set(redact_pii)
    return tokens, redact_pii


def source_with_trigger_message_id(event, source=None):
    source = source if source is not None else event.source
    message_id = str(getattr(event, "message_id", None) or "").strip()
    if message_id and dataclasses.is_dataclass(source) and message_id != getattr(source, "message_id", None):
        return replace_source(source, message_id=message_id)
    return source


@contextmanager
def scoped_followup_session(runner, event, session_key: str | None, session_id: str | None):
    """Rebind the queued event in the opener's task, then restore the opener even on cancellation."""
    policy = _SESSION_REDACT_PII.set(None)
    tokens = []
    cwd = set_session_cwd(scoped_session_cwd())
    try:
        if session_key and session_id and getattr(event, "source", None) is not None:
            context = SessionContext(source=source_with_trigger_message_id(event), connected_platforms=[],
                                     home_channels={}, session_key=session_key, session_id=session_id, turn_event=event)
            try:
                tokens, _ = bind_session_context_for_turn(runner, context)
            except (AttributeError, TypeError, ValueError):
                logger.warning("Queued identity unavailable; omitting external MCP session metadata")
        yield
    finally:
        for token in reversed(tokens or ()):
            token.var.reset(token)
        reset_session_cwd(cwd)
        _SESSION_REDACT_PII.reset(policy)
