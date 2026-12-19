"""Whether a session transcript may leave this machine (trace upload), and who decided it can't.

Two inputs, both restriction-only:

- ``privacy.trace_upload`` (``allow`` | ``private`` | ``off``). A managed-scope pin wins over the user's
  ``config.yaml`` for this key like any other managed key, so a personal ``allow`` or a per-run ``--public`` /
  ``--no-redact`` cannot weaken an administrator's ``private`` or ``off``. A managed file that exists but cannot be
  read or parsed blocks remote sharing (fail closed); reading and exporting sessions locally never consult it.
- The per-session ``local_only`` mark (``hermes sessions local-only``). It covers the marked session and every
  session descending from it (branches, compression continuations, delegated children), because the check walks
  ``parent_session_id`` up to the root at upload time instead of copying a flag onto each new row.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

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
