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

Local with exceptions (``privacy.cloud_escalation: ask``): a main-model route the lock would refuse is
offered to the user as one question (Allow once / Keep local) instead. Allow once is a grant for this
turn and this exact destination (provider, model, host), held on the agent in memory: it ends with the
turn, a different destination asks again, and it is never written anywhere. No answer (a timeout, a
headless run, a surface that cannot ask) keeps the turn local and sends nothing. Helper tasks and
subagents never ask: they stay refused.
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


def escalation_asks() -> bool:
    """The active profile's ``privacy.cloud_escalation`` is ``ask`` (Local with exceptions)."""
    privacy = (load_config_readonly() or {}).get("privacy")
    return isinstance(privacy, dict) and str(privacy.get("cloud_escalation") or "").strip().lower() == "ask"


_ESCALATION_QID = "cloud_escalation"


def open_escalation_turn(agent: Any) -> None:
    """A turn starts: no grant yet, nothing declined."""
    agent._cloud_escalation = {}


def close_escalation_turn(agent: Any) -> None:
    """The turn ended: its grant (if any) is gone. Outside a turn nothing is ever asked or allowed."""
    agent._cloud_escalation = None


def _escalation_allowed(agent: Any, provider: Any, model: Any, base_url: Any) -> bool:
    """True when this turn holds (or the user now grants) a one-turn exception for exactly this
    destination. Asks at most until the user keeps the turn local; any non-answer keeps it local."""
    state = getattr(agent, "_cloud_escalation", None) if agent is not None else None
    if not isinstance(state, dict) or not escalation_asks():
        return False
    destination = (str(getattr(agent, "session_id", "") or ""), str(provider or ""), str(model or ""), _host(base_url))
    if state.get("grant") == destination:
        return True
    callback = getattr(agent, "clarify_callback", None)
    if state.get("declined") or not callable(callback):
        state["declined"] = True
        return False
    allow, keep = t("shared.local_inference.escalation_allow"), t("shared.local_inference.escalation_keep")
    question = t("shared.local_inference.escalation_question", model=destination[2] or "?",
                 provider=destination[1] or "?", host=destination[3])
    try:
        reply = callback([{"qid": _ESCALATION_QID, "question": question, "choices": [allow, keep],
                           "multi_select": False}])
    except Exception:  # health: allow BLE001 -- a surface that cannot ask keeps the turn local
        reply = None
    answered = isinstance(reply, dict) and reply.get("outcome", "submitted") == "submitted"
    if answered and (reply.get("answers") or {}).get(_ESCALATION_QID) == allow:
        state["grant"] = destination
        return True
    state["declined"] = True
    return False


def check_route(provider: Any, model: Any, base_url: Any, *, agent: Any = None,
                key: str = "shared.local_inference.refused", **extra: Any) -> None:
    """Raise :class:`LocalInferenceRefused` when the lock is on and the route leaves this machine,
    unless ``agent``'s turn holds a one-turn exception for this destination (``cloud_escalation``)."""
    if route_is_local(provider, base_url) or not lock_active(agent):
        return
    if _escalation_allowed(agent, provider, model, base_url):
        return
    state = getattr(agent, "_cloud_escalation", None) if agent is not None else None
    if isinstance(state, dict) and state.get("declined") and key == "shared.local_inference.refused":
        key = "shared.local_inference.kept_local"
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


def _pinned_compression_route() -> Optional[dict[str, Any]]:
    """``auxiliary.compression`` when it names its own route (an unset or ``auto`` provider follows
    the model being compressed, which is checked as that model)."""
    cfg = _get_auxiliary_task_config("compression")
    provider = str(cfg.get("provider") or "").strip().lower()
    if cfg.get("base_url") or provider not in ("", "auto", "main"):
        return {**cfg, "provider": provider or "custom"}
    return None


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
