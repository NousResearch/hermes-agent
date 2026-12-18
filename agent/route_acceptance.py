"""Opt-in consent before a route that may bill per request is used (``auth.require_paid_route_acceptance``).

With the setting on, a primary, delegation worker or fallback route whose billing class may spend
money (``METERED`` or ``UNKNOWN`` in ``agent.route_billing``) is refused until its payer was accepted
with ``hermes usage --routes --accept``. Acceptance is bound to the payer the preview showed: the
credential's digest (an API key or a seat's account label), else provider + endpoint. A swapped key,
a new account or a new endpoint is a new payer and is refused again; nothing is ever sent first.
Plan-included and local routes never ask. The setting defaults off: behaviour is unchanged until a
user turns it on.

The accepted set lives in ``<HERMES_HOME>/paid_route_acceptance.json`` (digests and labels only,
never a credential), so it is per profile like every other account setting.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Iterable, Optional

from agent.route_billing import (
    PAID_CLASSES, RouteBilling, RoutePreviewRow, bind_url_secrets, client_url, credential_digest, payer_key,
    route_billing, row_payer_key,
)

_STORE_NAME = "paid_route_acceptance.json"


class PaidRouteNotAccepted(RuntimeError):
    """A paid route was about to be used without the payer's acceptance."""


def _store_path() -> Path:
    from hermes_constants import get_hermes_home
    return get_hermes_home() / _STORE_NAME


def acceptance_required(config: Optional[dict[str, Any]] = None) -> bool:
    if config is None:
        from hermes_cli.config import load_config_readonly
        config = load_config_readonly()
    auth = config.get("auth") if isinstance(config, dict) else None
    return bool(isinstance(auth, dict) and auth.get("require_paid_route_acceptance"))


def accepted_payers() -> dict[str, Any]:
    import json
    try:
        data = json.loads(_store_path().read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    accepted = data.get("accepted") if isinstance(data, dict) else None
    return accepted if isinstance(accepted, dict) else {}


def accept_rows(rows: Iterable[RoutePreviewRow]) -> list[RoutePreviewRow]:
    """Record every ready route that may bill as accepted; returns the rows newly accepted."""
    from utils import atomic_json_write
    accepted = dict(accepted_payers())
    added = []
    for row in rows:
        key = row_payer_key(row)
        if row.available and row.billing in PAID_CLASSES and key and key not in accepted:
            accepted[key] = {"provider": row.provider, "account": row.account, "billing": row.billing.value,
                             "endpoint": row.endpoint, "accepted_at": int(time.time())}
            added.append(row)
    if added:
        atomic_json_write(_store_path(), {"version": 1, "accepted": accepted})
    return added


def row_accepted(row: RoutePreviewRow, accepted: Optional[dict[str, Any]] = None) -> bool:
    if row.billing not in PAID_CLASSES:
        return True
    key = row_payer_key(row)
    return bool(key) and key in (accepted_payers() if accepted is None else accepted)


def refusal(*, role: str, provider: str, model: str, base_url: str, credential: Any,
            api_mode: str = "", config: Optional[dict[str, Any]] = None) -> Optional[str]:
    """Why this route may not be used yet, or None. Reads stored state only; sends nothing."""
    import hashlib
    from hermes_cli.route_identity import normalize_route_base_url

    if not acceptance_required(config):
        return None
    if api_mode == "codex_app_server":
        billing, seat = RouteBilling.UNKNOWN, "codex-app-server"
    else:
        billing, seat = route_billing(provider, model, base_url, credential), ""
    if billing not in PAID_CLASSES:
        return None
    digest = credential_digest(credential) or (hashlib.sha256(seat.encode("utf-8")).hexdigest() if seat else "")
    key = payer_key(provider, bind_url_secrets(digest, base_url), normalize_route_base_url(base_url))
    if key in accepted_payers():
        return None
    how = "per token" if billing is RouteBilling.METERED else "on terms Hermes cannot see"
    return (f"The {role} route {provider} / {model} bills {how} to an account you have not accepted, and "
            f"auth.require_paid_route_acceptance is on, so no model request was sent. {_accept_hint(key, config)}")


def _accept_hint(key: str, config: Optional[dict[str, Any]]) -> str:
    """The exact command that accepts this payer: the configured preview's fingerprint when a ready row
    of that preview is this payer. A fingerprint is a digest, never a credential."""
    from agent.route_billing import build_route_preview, preview_fingerprint
    if config is None:
        from hermes_cli.config import load_config_readonly
        config = load_config_readonly()
    try:
        rows = build_route_preview(config)
    except Exception:  # health: allow BLE001 -- a hint must never replace the refusal it explains
        logging.getLogger(__name__).debug("route preview for the accept hint failed", exc_info=True)
        rows = []
    if any(row.available and row_payer_key(row) == key for row in rows):
        return (f"Review it with `hermes usage --routes`; if those accounts are right, accept them with "
                f"`hermes usage --routes --accept {preview_fingerprint(rows)}`.")
    return ("Its account is not one the configured routes in `hermes usage --routes` would use (a key, URL or "
            "provider set elsewhere), so accepting that preview does not cover it: configure the route, review "
            "it there, then accept the fingerprint it shows.")


def enforce(*, role: str, provider: str, model: str, base_url: str, credential: Any, api_mode: str = "",
            agent: Any = None) -> None:
    """Raise ``PaidRouteNotAccepted`` for a refused route; with ``agent`` (a fallback switch), also show
    the refusal the way every fallback notice is shown."""
    message = refusal(role=role, provider=provider, model=model, base_url=base_url, credential=credential,
                      api_mode=api_mode)
    if message:
        if agent is not None:
            _announce(agent, message)
        raise PaidRouteNotAccepted(message)


def _announce(agent: Any, message: str) -> None:
    """Show a refusal on the status rail and keep it for a driver whose rail is off (``hermes chat -Q``),
    where the turn would otherwise end on the primary's own error alone."""
    from agent.fallback_notice import announce_fallback_switch
    announce_fallback_switch(agent, f"⚠️ {message}")
    agent._paid_route_refusals = [*(getattr(agent, "_paid_route_refusals", None) or ()), message]


def stamp_refusals(agent: Any, result: dict[str, Any]) -> None:
    """Move the refusals this turn showed onto its result (``paid_route_refusals``), each once, in order.
    The result is what crosses to a driver whose status rail is off, a gateway-hosted turn included."""
    notes = list(dict.fromkeys(getattr(agent, "_paid_route_refusals", None) or ()))
    agent._paid_route_refusals = []
    if notes:
        result["paid_route_refusals"] = notes


def enforce_auxiliary(client: Any, *, provider: Optional[str], model: Optional[str], api_mode: Optional[str] = "") -> None:
    """The check before an auxiliary request (compression, titles, vision, web extraction) is sent on
    ``client``: every attempt, fallback rung and retry goes through it, so none bills an unaccepted payer."""
    if not acceptance_required():
        return
    api_mode = str(api_mode or "")
    query = None if api_mode == "anthropic_messages" else getattr(client, "default_query", None)
    enforce(role="auxiliary", provider=str(provider or ""), model=str(model or ""), api_mode=api_mode,
            base_url=client_url(str(getattr(client, "base_url", "") or ""), query),
            credential=getattr(client, "api_key", None) or getattr(client, "auth_token", None))


def rotation_refused(agent: Any, entry: Any) -> bool:
    """A pool rotation is a new payer: check the entry's key before the client is rebuilt with it.
    True (and the refusal shown) when the rotation must not happen."""
    if not acceptance_required():
        return False
    from hermes_cli.runtime_provider import _pool_entry_api_key, _pool_entry_base_url
    message = refusal(role="rotated credential", provider=str(agent.provider or ""), model=str(agent.model or ""),
                      base_url=_pool_entry_base_url(entry) or _agent_url(agent),
                      credential=_pool_entry_api_key(entry), api_mode=str(agent.api_mode or ""))
    if message:
        _announce(agent, message)
    return bool(message)


def enforce_agent_route(agent: Any) -> None:
    """The check on the route an agent was just built with (a session's primary or a delegation worker)."""
    if not acceptance_required():
        return
    enforce(role="model", provider=str(agent.provider or ""), model=str(agent.model or ""),
            base_url=_agent_url(agent), credential=agent.api_key, api_mode=str(agent.api_mode or ""))


def _agent_url(agent: Any) -> str:
    """The URL the agent's client sends to: the client builders keep a ``?key=`` in ``default_query``."""
    kwargs = getattr(agent, "_client_kwargs", None)
    return client_url(str(agent.base_url or ""), kwargs.get("default_query") if isinstance(kwargs, dict) else None)
