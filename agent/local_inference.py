"""Local inference only: ``privacy.local_inference_only`` keeps every model request on this machine.

One rule for every seam that can hand conversation content to a model: the main loop before each
attempt (``turn_api_call.local_inference_guard``), the fallback and per-turn route swap
(``route_binding.bind_route_entry``), every auxiliary attempt (vision, compression, titles, memory
and the rest, ``auxiliary_client`` relay seams) and a delegated child's routes before launch
(``subagents.routes``). Each one checks the endpoint it is about to call, so a route that changes
mid-session (``/model``, a fallback, an edited auxiliary pin) is judged when it is used.

"Local" is the address, read by ``process_transport.is_local_server``: loopback, LAN, container
and Tailscale hosts. A hosted model behind a child process (``process://``) and a mixture-of-agents
preset (it fans out to its own reference models) are not local. A local proxy that forwards to a
cloud model is still a local address: the lock cannot see past it.

The lock belongs to the session id, not to an agent object (``latch``): a session that ran a turn
under it stays locked in this process when the setting is turned off, through a gateway agent rebuild,
a compression rotation (``carry``) and in helper calls made for it (auxiliary calls read the current
session from ``gateway.session_context``). A new session (``/new``) takes the setting as it is now;
turning the setting on applies at once.
"""

from __future__ import annotations

import threading
from typing import Any, Optional
from urllib.parse import urlparse

from agent.auxiliary_task_config import _get_auxiliary_task_config
from agent.i18n import t
from agent.process_transport import is_local_server
from gateway.session_context import get_session_env
from hermes_cli.config import load_config_readonly
from hermes_cli.fallback_config import fallback_entry_runtime_kwargs
from hermes_cli.runtime_provider import resolve_runtime_provider


class LocalInferenceRefused(RuntimeError):
    """A request the lock refused before anything was sent. Not a provider failure: never retried,
    never a reason to move to another provider."""


def configured() -> bool:
    """The active profile's ``privacy.local_inference_only``."""
    privacy = (load_config_readonly() or {}).get("privacy")
    return isinstance(privacy, dict) and privacy.get("local_inference_only") is True


_locked_sessions: set[str] = set()
_locked_sessions_guard = threading.Lock()


def session_locked(session_id: Any) -> bool:
    with _locked_sessions_guard:
        return bool(session_id) and str(session_id) in _locked_sessions


def _hold(session_id: Any) -> None:
    if session_id:
        with _locked_sessions_guard:
            _locked_sessions.add(str(session_id))


def lock_active(agent: Any = None) -> bool:
    """True while the profile has the lock on, or the session (``agent``'s, else the one this
    context is serving) holds it."""
    session_id = getattr(agent, "session_id", None) if agent is not None else get_session_env("HERMES_SESSION_ID")
    return configured() or session_locked(session_id)


def latch(agent: Any, parent: Any = None) -> None:
    """Hold the lock for the rest of ``agent``'s session when it is on now (or ``parent`` holds it)."""
    if lock_active(parent) if parent is not None else configured():
        _hold(agent.session_id)


def carry(old_session_id: Any, new_session_id: Any) -> None:
    """A session continued under a new id (compression) keeps the old one's lock."""
    if session_locked(old_session_id):
        _hold(new_session_id)


def route_is_local(provider: Any, base_url: Any) -> bool:
    if str(provider or "").strip().lower() == "moa":
        return False
    return is_local_server(base_url, provider)


def _host(base_url: Any) -> str:
    """Host only: a base URL can carry a key in its path or query."""
    try:
        return urlparse(str(base_url or "")).hostname or "unknown host"
    except ValueError:
        return "unknown host"


def refusal(provider: Any, model: Any, base_url: Any, key: str = "shared.local_inference.refused",
            **extra: Any) -> str:
    return t(key, model=str(model or "?"), provider=str(provider or "?"), host=_host(base_url), **extra)


def check_route(provider: Any, model: Any, base_url: Any, *, agent: Any = None,
                key: str = "shared.local_inference.refused", **extra: Any) -> None:
    """Raise :class:`LocalInferenceRefused` when the lock is on and the route leaves this machine."""
    if route_is_local(provider, base_url) or not lock_active(agent):
        return
    raise LocalInferenceRefused(refusal(provider, model, base_url, key, **extra))


def _entry_endpoint(entry: dict[str, Any]) -> Optional[str]:
    """Where a fallback-shaped entry (``provider``/``model``/``base_url``/key) would send requests; None
    when it does not resolve (it can never be bound then, and binding checks again)."""
    if entry.get("base_url"):
        return str(entry["base_url"])
    try:
        return str(resolve_runtime_provider(**fallback_entry_runtime_kwargs(entry)).get("base_url") or "")
    except Exception:  # health: allow BLE001 -- an unresolvable entry is refused where it would bind
        return None


def _pinned_route(task: str) -> Optional[dict[str, Any]]:
    """``auxiliary.<task>`` when it names its own route (an unset or ``auto`` provider follows
    the main model, which is checked as that model)."""
    cfg = _get_auxiliary_task_config(task)
    provider = str(cfg.get("provider") or "").strip().lower()
    if cfg.get("base_url") or provider not in ("", "auto", "main"):
        return {**cfg, "provider": provider or "custom"}
    return None


def _pinned_compression_route() -> Optional[dict[str, Any]]:
    return _pinned_route("compression")


def _auxiliary_tasks() -> list[str]:
    """Every ``auxiliary.<task>`` block the profile can route: built-in slots and any the user added."""
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    names = set()
    for aux in (DEFAULT_CONFIG.get("auxiliary"), (load_config_readonly() or {}).get("auxiliary")):
        if isinstance(aux, dict):
            names.update(name for name, block in aux.items() if isinstance(block, dict))
    return sorted(names)


def _off_machine(task: str) -> Optional[tuple[Any, Any, str]]:
    """``(provider, model, host)`` when ``auxiliary.<task>`` is pinned to a route off this machine."""
    cfg = _pinned_route(task)
    endpoint = _entry_endpoint(cfg) if cfg is not None else None
    if endpoint is None or route_is_local(cfg.get("provider"), endpoint):
        return None
    return cfg.get("provider"), cfg.get("model") or "?", _host(endpoint)


def disabled_routes(agent: Any = None) -> list[str]:
    """One plain line per configured route the lock turns off for ``agent``'s session: pinned
    auxiliary tasks and fallback entries that resolve off this machine. Empty when the lock is off."""
    if not lock_active(agent):
        return []
    lines = [t("shared.local_inference.route_line", route=f"auxiliary.{task}", model=str(model),
               provider=str(provider), host=host)
             for task in _auxiliary_tasks() if (off := _off_machine(task)) is not None
             for provider, model, host in [off]]
    for entry in getattr(agent, "_fallback_chain", None) or []:
        endpoint = _entry_endpoint(entry) if isinstance(entry, dict) else None
        if endpoint is not None and not route_is_local(entry.get("provider"), endpoint):
            lines.append(t("shared.local_inference.route_line", route="fallback_model",
                           model=str(entry.get("model") or "?"), provider=str(entry.get("provider") or "?"),
                           host=_host(endpoint)))
    return lines


_announced_sessions: set[str] = set()


def announce_disabled_routes(agent: Any) -> None:
    """Once per session, before its first request under the lock: warn which configured routes are
    off, so a pinned vision or compression model failing later is not a surprise."""
    session_id = str(getattr(agent, "session_id", "") or "")
    with _locked_sessions_guard:
        if not session_id or session_id in _announced_sessions:
            return
        _announced_sessions.add(session_id)
    if lines := disabled_routes(agent):
        agent._emit_warning(t("shared.local_inference.preflight", routes="; ".join(lines)))


def image_local_option() -> Optional[str]:
    """Under the lock with ``auxiliary.vision`` pinned off this machine: what to do instead (the
    pinned model is refused), else None."""
    if not lock_active() or (off := _off_machine("vision")) is None:
        return None
    provider, model, host = off
    return t("shared.local_inference.image_local_option", model=str(model), provider=str(provider), host=host)


def child_route_refusal(runtime: dict[str, Any], parent: Any) -> Optional[str]:
    """Why a delegated child built from ``runtime`` (its resolved model route plus ``fallback_model``
    chain) would send work off this machine under the lock, else None. Checked before the child is
    built, on spawn and on continue; every leg is checked again when it is used."""
    if not lock_active(parent):
        return None
    legs = [("model", runtime.get("provider"), runtime.get("model"), runtime.get("base_url"))]
    chain = runtime.get("fallback_model")
    legs += [("fallback", e.get("provider"), e.get("model"), _entry_endpoint(e))
             for e in (chain if isinstance(chain, list) else []) if isinstance(e, dict)]
    if (compression := _pinned_compression_route()) is not None:
        legs.append(("compression", compression.get("provider"), compression.get("model"), _entry_endpoint(compression)))
    for leg, provider, model, base_url in legs:
        if base_url is not None and not route_is_local(provider, base_url):
            return refusal(provider, model, base_url, "shared.local_inference.refused_child",
                           leg=t(f"shared.local_inference.leg_{leg}"))
    return None


_REDIRECT_START = "hermes_local_inference_start"


def refuse_offmachine_redirect(request: Any) -> None:
    """httpx request hook: under the lock, a redirect hop to an address off this machine is refused
    before it is sent. httpx runs request hooks for every hop and copies the first request's
    extensions onto each redirect, so the first request marks where the call started. The first hop
    itself was already checked against the route (``check_route``/``check_client``); unlocked calls
    and local hops pass untouched."""
    first = request.extensions.setdefault(_REDIRECT_START, request)
    if first is request or route_is_local("", str(request.url)) or not lock_active():
        return
    raise LocalInferenceRefused(t("shared.local_inference.redirect_refused", origin=_host(str(first.url)),
                                  host=_host(str(request.url))))


async def refuse_offmachine_redirect_async(request: Any) -> None:
    refuse_offmachine_redirect(request)


def guard_redirects(http_client: Any, *, async_mode: bool = False) -> Any:
    """Install :func:`refuse_offmachine_redirect` on one inference ``httpx`` client (no global patch)."""
    hooks = http_client.event_hooks
    hook = refuse_offmachine_redirect_async if async_mode else refuse_offmachine_redirect
    http_client.event_hooks = {**hooks, "request": [*hooks.get("request", ()), hook]}
    return http_client


def locked_sdk_http_client(*, async_mode: bool = False) -> Any:
    """When the keepalive client cannot be built, callers fall back to the SDK's own default client,
    which follows redirects. Under the lock that fallback gets the same SDK client with the redirect
    guard; unlocked it stays None (the SDK default, unchanged)."""
    if not lock_active():
        return None
    from openai import DefaultAsyncHttpxClient, DefaultHttpxClient

    client = DefaultAsyncHttpxClient() if async_mode else DefaultHttpxClient()
    return guard_redirects(client, async_mode=async_mode)


def check_agent_route(agent: Any) -> None:
    """:func:`check_route` for ``agent``'s current main route, latching the lock onto its session
    first (the lock on at a session's first request holds until the session ends)."""
    latch(agent)
    check_route(agent.provider, agent.model, agent.base_url, agent=agent)


def check_client(client: Any, provider: Any, model: Any, *, task: Optional[str] = None) -> None:
    """:func:`check_route` for an auxiliary client about to be called (its ``base_url`` is where the
    request goes, whatever the task's config named)."""
    check_route(provider, model, getattr(client, "base_url", ""), key="shared.local_inference.refused_aux",
                task=str(task or "auxiliary"))
