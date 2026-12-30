#!/usr/bin/env python3
"""Human-in-the-loop browser handoff tool (``browser_handoff``).

Lets the agent pause cleanly on a login wall, 2FA/passkey confirmation, CAPTCHA, or final
checkout step and hand live interactive control (plus model-blind secret paste) of the exact
active browser tab to the user across Desktop, Mobile Webapp, and Telegram Mini App.

When the user finishes and taps "I'm done", control returns immediately and the tool returns
the updated page URL/title so the agent resumes in the same turn without asking the user to
type "continue". Raw capability tokens and typed secrets NEVER enter tool output or chat history.
"""
from __future__ import annotations

import json
import logging
import sys
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Callable, Optional

from browser.handoff import (
    DEFAULT_HANDOFF_TIMEOUT_S,
    HANDOFF_REGISTRY,
    HandoffConflictError,
)
from gateway.session_context import get_session_env
from gateway.webapp_listener import dial_origin, webapp_settings
from hermes_constants import get_hermes_home
from tools.browser_vault_tool import _check_vault_available, _ensure_supervisor
from tools.registry import registry

logger = logging.getLogger(__name__)

# Surface-installed callback: (session, raw_token, takeover_url, is_https) -> str status
# ("completed" | "cancelled" | "expired") or raises HandoffPromptUnavailable.
_handoff_prompt_callback: ContextVar[Optional[Callable[..., str]]] = ContextVar(
    "hermes_browser_handoff_prompt_callback",
    default=None,
)


class HandoffPromptUnavailable(RuntimeError):
    """Raised when no interactive surface (Desktop/Webapp/Telegram) can render a handoff card."""


def get_handoff_prompt_callback() -> Optional[Callable[..., str]]:
    return _handoff_prompt_callback.get()


def set_handoff_prompt_callback(cb: Optional[Callable[..., str]]) -> None:
    _handoff_prompt_callback.set(cb)


def _root_gateway_home() -> Path:
    """Resolve the root Hermes home (never a multiplexed secondary profile subdir) for webapp config."""
    cur = Path(get_hermes_home()).resolve()
    if cur.parent.name == "profiles":
        return cur.parent.parent
    return cur


def resolve_handoff_base_url() -> tuple[str, bool]:
    """Return ``(base_url, is_https)`` for the live gateway listener serving ``/api/browser-handoff/``.

    Resolution order:
    1. Active in-process gateway listener (``gateway.run_api.get_active_handoff_origin()``) —
       handles default Desktop ephemeral ports (``webapp.enabled: false``), live ``public_url``,
       and multiplexed secondary profiles automatically.
    2. Root gateway home's ``webapp`` settings (formatting IPv6 hosts with ``dial_origin``).
    """
    run_api = sys.modules.get("gateway.run_api")
    if run_api is not None and hasattr(run_api, "get_active_handoff_origin"):
        live = run_api.get_active_handoff_origin()
        if live is not None:
            return live

    try:
        settings = webapp_settings(_root_gateway_home())
        pub = (settings.public_url or "").strip().rstrip("/")
        if pub:
            return pub, pub.lower().startswith("https://")
        host = settings.host or "127.0.0.1"
        port = int(settings.port or 9120)
        return dial_origin(host, port), False
    except Exception:  # health: allow BLE001 -- degraded config falls back to loopback URL
        logger.debug("browser_handoff could not read webapp settings", exc_info=True)
        return "http://127.0.0.1:9120", False


def build_takeover_url(raw_token: str) -> tuple[str, bool]:
    """Build the short-lived capability URL for the takeover + blind-secret sheet."""
    base, is_https = resolve_handoff_base_url()
    return f"{base}/api/browser-handoff/{raw_token}", is_https


def _resolve_task_id(task_id: Optional[str]) -> str:
    if task_id and task_id.strip():
        return task_id.strip()
    return "default"


def _ensure_browser_supervisor(task_id: str) -> Any:
    """Attach to the live ``CDPSupervisor`` for ``task_id`` (same path as ``browser_vault``)."""
    return _ensure_supervisor(task_id)


def _check_handoff_available() -> bool:
    """Schema-gate: ``browser_handoff`` rides alongside ``browser_exec``."""
    return _check_vault_available()


def browser_handoff(
    reason: str,
    site: str = "",
    mode: str = "takeover",
    timeout_s: float = DEFAULT_HANDOFF_TIMEOUT_S,
    task_id: Optional[str] = None,
) -> str:
    """Pause the turn, hand the active browser tab to the user, and resume when they tap 'I'm done'."""
    effective_task_id = _resolve_task_id(task_id)
    supervisor = _ensure_browser_supervisor(effective_task_id)
    if supervisor is None:
        return json.dumps({
            "success": False,
            "error": "no_active_browser",
            "message": "Open a page with browser_exec first before requesting a human handoff.",
        })

    # Focus the driven page tab first (same path as browser_vault) so we lock, stream, and inject
    # into the actual login/target tab rather than Tab 0 (about:blank).
    if hasattr(supervisor, "focus_page"):
        try:
            supervisor.focus_page(origins=[""], timeout=5.0)
        except Exception:  # health: allow BLE001 -- fall back to current attached tab if focus_page fails
            logger.debug("browser_handoff focus_page skipped", exc_info=True)

    before_state = supervisor.get_page_state(timeout=4.0)
    before_url = str(before_state.get("url") or "")
    # Pin card site label to the live tab URL whenever it is an http(s) page (prevents model-spoofed domain).
    if before_url.startswith(("http://", "https://")):
        effective_site = before_url
    else:
        effective_site = site.strip() if site and site.strip() else before_url

    session_id = (get_session_env("HERMES_SESSION_ID", "") or "").strip()
    owner_user_id = (get_session_env("HERMES_SESSION_USER_ID", "") or "").strip()
    target_id = (
        supervisor.current_page_target_id()
        if hasattr(supervisor, "current_page_target_id")
        else None
    ) or ""

    try:
        handoff_sess, raw_token = HANDOFF_REGISTRY.create(
            task_id=effective_task_id,
            reason=reason,
            site=effective_site,
            mode=mode,
            session_id=session_id,
            owner_user_id=owner_user_id,
            target_id=target_id,
            timeout_s=timeout_s,
        )
    except HandoffConflictError as exc:
        return json.dumps({
            "success": False,
            "error": "human_control_conflict",
            "message": str(exc),
        })
    takeover_url, is_https = build_takeover_url(raw_token)
    callback = get_handoff_prompt_callback()

    if callback is None:
        handoff_sess.cancel(reason="no_interactive_surface")
        return json.dumps({
            "success": False,
            "error": "handoff_surface_unavailable",
            "message": (
                "This session has no interactive handoff surface (Desktop, Webapp, or Telegram) "
                "attached to show a 'Take over' card. Ask the user to complete the step directly."
            ),
        })

    try:
        outcome = callback(handoff_sess, raw_token, takeover_url, is_https)
    except HandoffPromptUnavailable:
        handoff_sess.cancel(reason="surface_unavailable")
        return json.dumps({
            "success": False,
            "error": "handoff_surface_unavailable",
            "message": "Could not deliver the browser handoff card to the user's surface.",
        })
    except Exception:  # health: allow BLE001 -- surface callback boundary returns clean tool error
        handoff_sess.cancel(reason="callback_error")
        logger.warning("browser_handoff surface callback failed", exc_info=True)
        return json.dumps({
            "success": False,
            "error": "handoff_failed",
            "message": "Browser handoff ended unexpectedly; check the page state before retrying.",
        })
    finally:
        if handoff_sess.is_active():
            handoff_sess.cancel(reason="tool_exit")
        raw_token = ""

    after_state = supervisor.get_page_state(timeout=4.0)
    summary = handoff_sess.public_summary()
    return json.dumps({
        "success": outcome == "completed",
        "status": outcome,
        "handoff_id": summary["handoff_id"],
        "site": summary["site"],
        "url": str(after_state.get("url") or before_url),
        "title": str(after_state.get("title") or ""),
        "fields_filled": summary["fields_filled"],
        "saved_to_vault": summary["saved_to_vault"],
        "note": (
            "Control returned by user. Inspect the current page with browser_exec and continue."
            if outcome == "completed"
            else f"Handoff ended with status '{outcome}' before the user confirmed completion."
        ),
    })


BROWSER_HANDOFF_SCHEMA: dict[str, Any] = {
    "name": "browser_handoff",
    "description": (
        "Hand live control of the current browser tab to the user when you hit a login wall, "
        "2FA/passkey prompt, CAPTCHA, security confirmation, or final checkout/payment step. "
        "Shows an inline 'Computer — Action needed' card (Desktop, Mobile Webapp, and Telegram Mini App) "
        "with a live interactive browser view and a model-blind secret fill form (passwords, OTPs, "
        "and cards are typed straight into the browser and never enter chat history or model context). "
        "Pauses this tool call until the user taps 'I'm done', then returns the updated page URL and title "
        "so you continue immediately on the exact authenticated tab."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "reason": {
                "type": "string",
                "description": (
                    "Plain-English instruction telling the user what to do (e.g., "
                    "'Confirm GitHub access via GitHub Mobile, authenticator app, or email code, "
                    "then tap I\\'m done.')."
                ),
            },
            "site": {
                "type": "string",
                "description": "Short site or host label shown on the card (defaults to the current page host).",
            },
            "mode": {
                "type": "string",
                "enum": ["takeover", "secret"],
                "default": "takeover",
                "description": (
                    "'takeover' opens directly on the live interactive browser view (best for 2FA, CAPTCHA, "
                    "OAuth, checkout); 'secret' opens on the masked blind-secret fill tab first."
                ),
            },
            "timeout_s": {
                "type": "number",
                "description": "Max seconds to wait for the user (30–1800, default 600).",
            },
        },
        "required": ["reason"],
    },
}


def _handle_browser_handoff(args: dict[str, Any], **kwargs: Any) -> str:
    return browser_handoff(
        reason=str(args.get("reason") or ""),
        site=str(args.get("site") or ""),
        mode=str(args.get("mode") or "takeover"),
        timeout_s=float(args.get("timeout_s") or DEFAULT_HANDOFF_TIMEOUT_S),
        task_id=kwargs.get("task_id"),
    )


registry.register(
    name="browser_handoff",
    toolset="browser",
    schema=BROWSER_HANDOFF_SCHEMA,
    handler=_handle_browser_handoff,
    check_fn=_check_handoff_available,
)
