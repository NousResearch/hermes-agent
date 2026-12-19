"""Whether a session transcript may leave this machine (trace upload), and who decided it can't.

Two inputs, both restriction-only:

- ``privacy.trace_upload`` (``allow`` | ``private`` | ``off``). A managed-scope pin wins over the user's
  ``config.yaml`` for this key like any other managed key, so a personal ``allow`` or a per-run ``--public`` /
  ``--no-redact`` cannot weaken an administrator's ``private`` or ``off``. A managed file that exists but cannot be
  read or parsed blocks remote sharing (fail closed); reading and exporting sessions locally never consult it.
- The per-session ``local_only`` mark (``hermes sessions local-only``). It covers the marked session and every
  session descending from it (branches, compression continuations, delegated children), because the check walks
  ``parent_session_id`` up to the root at upload time instead of copying a flag onto each new row.

Separately, ``privacy.restricted_inference`` (``allow`` | ``local``, default ``allow``) is an opt-in rule for model
requests: under ``local`` a local-only session's transcript is only dispatched to a loopback endpoint or a host listed
in ``privacy.restricted_destinations``. It is checked on every attempt the turn builds (fallback routes included).
A managed pin wins over the user's value and its destination list replaces the user's; an unreadable managed file
blocks local-only sessions from non-loopback endpoints. Unmarked sessions and local reads are never affected.
"""
from __future__ import annotations

import ipaddress
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlsplit

from persistence.conversation.sessions import LOCAL_ONLY_KEY

#: ``privacy.trace_upload`` values, least to most restrictive.
TRACE_UPLOAD_MODES = ("allow", "private", "off")

# YAML 1.1 reads a bare ``off`` / ``no`` as False and ``on`` / ``yes`` as True.
_BOOL_MODES = {False: "off", True: "allow"}


def _configured_mode(doc: Any) -> Any:
    privacy = doc.get("privacy") if isinstance(doc, dict) else None
    return privacy.get("trace_upload") if isinstance(privacy, dict) else None


def _normalize_mode(raw: Any) -> Optional[str]:
    """The mode a configured value names; ``None`` for an unknown value (callers fail closed on it)."""
    if isinstance(raw, bool):
        return _BOOL_MODES[raw]
    mode = str(raw).strip().lower()
    return mode if mode in TRACE_UPLOAD_MODES else None


def _policy_refusal(mode: str, owner: str, raw: Any, *, public: bool, redact: bool) -> Optional[str]:
    if _normalize_mode(raw) is None:
        return (f"Trace upload is blocked: privacy.trace_upload has an unknown value {raw!r} ({owner}). "
                f"Use one of: {', '.join(TRACE_UPLOAD_MODES)}.")
    if mode == "off":
        return f"Trace upload is turned off (privacy.trace_upload: off, {owner}). Local export still works."
    if mode == "private" and (public or not redact):
        flags = " and ".join(f for f, on in (("--public", public), ("--no-redact", not redact)) if on)
        return (f"Trace upload refused: only redacted uploads to a private dataset are allowed "
                f"(privacy.trace_upload: private, {owner}). Drop {flags} to upload.")
    return None


def policy_refusal(*, public: bool, redact: bool) -> Optional[str]:
    """The user-facing reason this upload is not allowed by ``privacy.trace_upload``, else ``None``."""
    from hermes_cli.config_effective import load_user_config_effective
    from hermes_cli.managed_scope import get_managed_dir, load_managed_config
    from hermes_constants import display_hermes_home

    managed_dir = get_managed_dir()
    try:
        managed = load_managed_config(strict=True)
    except Exception as exc:  # health: allow BLE001 -- any unreadable managed policy blocks the transfer
        return (f"Trace upload is blocked: your organization's policy in {managed_dir or 'the managed directory'} "
                f"could not be read ({type(exc).__name__}). Ask your administrator to fix it; "
                f"reading and exporting sessions locally still work.")
    pinned = _configured_mode(managed)
    if pinned is not None:
        owner = f"set by your organization in {managed_dir}/config.yaml"
        raw = pinned
    else:
        owner = f"set in {display_hermes_home()}/config.yaml"
        raw = _configured_mode(load_user_config_effective())
        raw = "allow" if raw is None else raw
    return _policy_refusal(_normalize_mode(raw) or "off", owner, raw, public=public, redact=redact)


def local_only_source(sessions, session_id: str) -> Optional[str]:
    """The id of the session whose ``local_only`` mark covers *session_id* (itself or an ancestor), else ``None``."""
    seen: set[str] = set()
    current: Optional[str] = session_id
    while current and current not in seen:
        seen.add(current)
        record = sessions.get(current)
        if record is None:
            return None
        if record.model_config.get(LOCAL_ONLY_KEY):
            return current
        current = record.parent_session_id
    return None


def local_only_refusal(session_id: str, db_path: Optional[Path] = None) -> Optional[str]:
    """The user-facing reason *session_id* may not be uploaded because it is local-only, else ``None``."""
    from persistence_assembly import open_persistence, profile_scope

    scope = profile_scope(home=Path(db_path).parent) if db_path else profile_scope()
    with open_persistence(scope) as persistence:
        resolved = persistence.sessions.resolve_id(session_id) or session_id
        source = local_only_source(persistence.sessions, resolved)
    if source is None:
        return None
    via = "" if source == resolved else f" (it continues local-only session '{source}')"
    return (f"Session '{resolved}' is local-only{via}, so it is never uploaded. Export it to a file instead, "
            f"or clear the mark with: hermes sessions local-only {source} --off")


#: ``privacy.restricted_inference`` values: ``allow`` (today's behaviour) or ``local``.
RESTRICTED_INFERENCE_MODES = ("allow", "local")


def _privacy(doc: Any) -> dict:
    privacy = doc.get("privacy") if isinstance(doc, dict) else None
    return privacy if isinstance(privacy, dict) else {}


def restricted_inference_rule() -> tuple[str, frozenset[str], str]:
    """``(mode, allowed destinations, owner)`` for ``privacy.restricted_inference``. A managed pin wins and its
    ``restricted_destinations`` replace the user's, so a personal setting can only add restriction. An unknown value
    reads as ``local``. Raises when a managed ``config.yaml`` exists but cannot be read (callers fail closed)."""
    from hermes_cli.config_effective import load_user_config_effective
    from hermes_cli.managed_scope import get_managed_dir, load_managed_config
    from hermes_constants import display_hermes_home

    managed = _privacy(load_managed_config(strict=True))
    if managed.get("restricted_inference") is not None:
        layer, owner = managed, f"set by your organization in {get_managed_dir()}/config.yaml"
    else:
        layer, owner = _privacy(load_user_config_effective()), f"set in {display_hermes_home()}/config.yaml"
    raw = layer.get("restricted_inference", "allow")
    mode = "allow" if raw is True or str(raw).strip().lower() == "allow" else "local"
    dests = layer.get("restricted_destinations") or []
    allowed = frozenset(str(d).strip().lower() for d in (dests if isinstance(dests, list) else [dests]) if str(d).strip())
    return mode, allowed, owner


def _destination(base_url: str) -> tuple[str, str]:
    """``(host, host:port)`` of *base_url*, lower-cased; empty strings when it names no network host."""
    try:
        parts = urlsplit(str(base_url or ""))
        host = (parts.hostname or "").lower()
        port = parts.port or {"http": 80, "https": 443}.get(parts.scheme, "")
    except ValueError:
        return "", ""
    return host, f"{host}:{port}" if host else ""


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def is_loopback_url(base_url: str) -> bool:
    """True when *base_url* names this machine's loopback interface."""
    return _is_loopback(_destination(base_url)[0])


def restricted_destination_refusal(base_url: str, session_id: str, sessions: Any) -> Optional[str]:
    """Why a model request for *session_id* may not go to *base_url*, else ``None``.

    Only a session covered by a ``local_only`` mark (itself or an ancestor) is ever refused, and only when
    ``privacy.restricted_inference`` is ``local`` or the managed policy is unreadable. Loopback endpoints and
    ``privacy.restricted_destinations`` stay allowed; the session lookup is skipped for them."""
    host, host_port = _destination(base_url)
    loopback = _is_loopback(host)
    try:
        mode, allowed, owner = restricted_inference_rule()
    except Exception as exc:  # health: allow BLE001 -- an unreadable managed policy blocks protected transfers
        if loopback:
            return None
        mode, allowed = "local", frozenset()
        owner = f"your organization's policy could not be read ({type(exc).__name__}), so only this machine is allowed"
    if mode == "allow" or loopback or (host and (host in allowed or host_port in allowed)):
        return None
    source = local_only_source(sessions, session_id) if sessions is not None and session_id else None
    if source is None:
        return None
    via = "" if source == session_id else f" (it continues local-only session '{source}')"
    return (f"Model request refused: session '{session_id}' is local-only{via} and privacy.restricted_inference "
            f"keeps it on this machine ({owner}); {host_port or base_url or 'this route'} is not an allowed "
            f"destination. Nothing was sent.")
