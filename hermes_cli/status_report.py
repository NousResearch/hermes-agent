"""The one field set behind ``/status`` on every surface.

The CLI (``cli_session_mixin._show_session_status``), the messaging gateway
(``gateway/slash_commands_status._handle_status_command``) and the TUI backend
(``tui_gateway/methods_session`` ``session.status``) all report the same session facts —
id, home path, title, model route, created / last-activity stamps, lifetime tokens, running
flag. Each used to derive them independently (three ``getattr(agent, "model")`` fallback
chains, three ``updated_at`` candidate scans, three timestamp formats to keep aligned).
They now all call :func:`build_status_fields`; a surface only adds its own header, labels
(the gateway translates through ``t("gateway.status.*")``) and surface-specific extras.
The reasoning and ``/fast`` lines go through :func:`reasoning_status` / :func:`fast_status`, fed
the level and tier each surface's next turn resolves.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

STATUS_STAMP = "%Y-%m-%d %H:%M"

UNKNOWN_MODEL = "(unknown)"
UNKNOWN_PROVIDER = "unknown"

# Newest-first: a row carries at most one of these, depending on which writer last touched it.
_LAST_ACTIVITY_FIELDS = ("updated_at", "last_updated_at", "last_activity_at")

# English labels shared by the CLI and TUI renderers (the gateway has its own i18n catalog).
STATUS_LABELS = {
    "session_id": "Session ID",
    "path": "Path",
    "title": "Title",
    "model": "Model",
    "reasoning": "Reasoning",
    "fast": "Fast mode",
    "created": "Created",
    "last_activity": "Last Activity",
    "tokens": "Tokens",
    "agent_running": "Agent Running",
}

# The TUI's session lines after Path/Project, in order: its sidecar's ``session.status`` and a TUI session
# on the shared owner (``gateway/session_tui_reads.py``) print the same lines.
TUI_STATUS_KEYS = ("title", "model", "reasoning", "fast", "created", "last_activity", "tokens", "agent_running")

# The words ``reasoning_status`` / ``fast_status`` print; the gateway and CLI pass their catalog's.
# ``unavailable`` names a tier the route does not carry, so the line never reads as Fast being on.
EFFORT_WORDS = {
    "reasoning_default": "default",
    "reasoning_off": "off",
    "normal": "normal",
    "unavailable": "{mode} (not available on this route)",
}


def timestamp_or(value: Any, default: datetime | None) -> datetime | None:
    """``datetime.fromtimestamp(value)`` or *default* when the value is missing/unparseable."""
    if not value:
        return default
    try:
        return datetime.fromtimestamp(float(value))
    except (TypeError, ValueError, OverflowError, OSError):
        return default


def session_timestamps(meta: dict, created_fallback: datetime | None = None) -> tuple[datetime, datetime]:
    """``(created, last_activity)`` from a SessionDB row; last activity falls back to created."""
    created = timestamp_or(meta.get("started_at"), created_fallback) or datetime.now()
    updated = next(
        (stamp for stamp in (timestamp_or(meta.get(f), None) for f in _LAST_ACTIVITY_FIELDS) if stamp),
        created,
    )
    return created, updated


def build_status_fields(
    session_id: str,
    agent: Any,
    meta: dict | None,
    *,
    title: str | None = None,
    model: str | None = None,
    provider: str | None = None,
    created: datetime | None = None,
    last_activity: datetime | None = None,
    created_fallback: datetime | None = None,
    tokens: int | None = None,
    agent_running: bool = False,
    home: str | Path | None = None,
) -> dict[str, Any]:
    """Common ``/status`` facts, pre-formatted for display.

    ``agent`` wins for model / provider / tokens; the keyword values are the surface's fallback
    (CLI ``self.model``, TUI metadata mirror, gateway's resolved route) and are also what a
    surface passes when it has no live agent. ``created`` / ``last_activity`` override the
    ``meta`` row scan for surfaces whose session store is authoritative (gateway SessionEntry).
    ``home`` is an explicit owning-profile path for multiplexed surfaces; omitted callers keep
    the process/current-profile lookup.
    """
    from hermes_constants import display_hermes_home

    meta = meta or {}
    if created is None or last_activity is None:
        row_created, row_updated = session_timestamps(meta, created_fallback)
        created = created or row_created
        last_activity = last_activity or row_updated
    if tokens is None:
        tokens = getattr(agent, "session_total_tokens", 0) or 0
    row_title = meta.get("title") if title is None else title
    return {
        "session_id": str(session_id or ""),
        "path": display_hermes_home(Path(home) if home else None),
        "title": (row_title or "").strip(),
        "model": getattr(agent, "model", None) or model or "",
        "provider": getattr(agent, "provider", None) or provider or "",
        "created": created.strftime(STATUS_STAMP),
        "last_activity": last_activity.strftime(STATUS_STAMP),
        "tokens": f"{int(tokens or 0):,}",
        "agent_running": bool(agent_running),
    }


def reasoning_status(
    config: Any, provider: str | None = None, model: str | None = None, api_mode: str | None = None,
    base_url: str | None = None, *, words: Mapping[str, str] = EFFORT_WORDS,
) -> str:
    """The reasoning level the session's next turn asks for. No level set reads ``default`` (the
    provider picks, which is not always medium); a disabled config reads ``off``; a level reads as the
    route sends it (``effort_display_label``, e.g. ``ultra (sends max on this route)``)."""
    from agent.reasoning_effort import effort_display_label

    config = config if isinstance(config, dict) else {}
    if config.get("enabled") is False:
        return words["reasoning_off"]
    effort = str(config.get("effort") or "").strip()
    return effort_display_label(effort, provider, model, api_mode, base_url) if effort else words["reasoning_default"]


def fast_status(
    tier: Any, model: str | None, provider: str | None = None, base_url: str | None = None, *,
    words: Mapping[str, str] = EFFORT_WORDS,
) -> str:
    """The session's ``/fast`` mode. A tier the route does not carry (a profile-wide ``service_tier``
    on a local model or a proxy) is named as unavailable: the turn's gate sends nothing for it."""
    from agent.fast_mode import STATIC_TIERS, service_tier_word
    from hermes_cli.models import resolve_fast_mode_overrides

    if not tier:
        return words["normal"]
    word = service_tier_word(tier)
    mode = words.get(word, word)
    try:
        # auto / cold open windows of the plain fast override, so they need the route's base support.
        carried = resolve_fast_mode_overrides(model, provider=provider or None, base_url=base_url or None,
                                              tier=tier if tier in STATIC_TIERS else None) is not None
    except Exception:  # health: allow BLE001 -- the turn's gate reads a failed lookup as no fast overrides
        carried = False
    return mode if carried else words["unavailable"].format(mode=mode)


def account_usage_status_lines(provider: str) -> list[str]:
    """The provider's account usage as a ``/status`` section, only when its
    ``account_usage_policy()`` opts in with ``show_in_status``."""
    from agent.account_usage import account_limit_lines, declared_account_usage_policy

    policy = declared_account_usage_policy(provider)
    if not policy or not policy["show_in_status"]:
        return []
    lines = account_limit_lines(provider)
    return ["", *lines] if lines else []


def status_sections(provider: str) -> list[str]:
    """Trailing ``/status`` sections: opted-in account usage, then the egress proxy."""
    return account_usage_status_lines(provider) + egress_status_lines()


def egress_status_lines() -> list[str]:
    """The Docker egress proxy status, as a trailing ``/status`` section (blank line first); empty unless the
    egress proxy is enabled in config or has been set up, so users without it see no extra noise."""
    from hermes_cli.proxy_cli import egress_status_section
    text = egress_status_section()
    return ["", *text.splitlines()] if text else []


def status_lines(fields: dict[str, Any], *keys: str) -> list[str]:
    """``Label: value`` lines for *keys* in order (English surfaces). An empty title is skipped;
    an unresolved model/provider shows a placeholder rather than an empty parenthesis."""
    lines: list[str] = []
    for key in keys:
        value = fields[key]
        if key == "title" and not value:
            continue
        if key == "model":
            value = f"{fields['model'] or UNKNOWN_MODEL} ({fields['provider'] or UNKNOWN_PROVIDER})"
        elif key == "agent_running":
            value = "Yes" if value else "No"
        lines.append(f"{STATUS_LABELS[key]}: {value}")
    return lines
