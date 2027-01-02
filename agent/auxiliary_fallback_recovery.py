"""Parameter-rejection and credential recovery for auxiliary fallback candidates.

The primary auxiliary request runs the full recovery ladder in ``auxiliary_client``; a fallback
candidate (per-task chain, main fallback chain, discovery) used to get a single shot, so a fallback
model that rejects ``temperature``, ``max_tokens`` or a reasoning field failed the whole task even
though the same parameter rungs would have recovered it on the primary path (#78273, #72351).
This module runs those rungs around a candidate's request, then refreshes or rotates its credential
(``candidate_ladder``): a candidate with several saved logins tries each of them before the next fallback (#1113).
"""
import logging
from typing import Any, Awaitable, Callable, Dict, Optional

from agent import auxiliary_error_policy as aux_errors
from agent.backend_identity import client_credential, client_route_url

logger = logging.getLogger("agent.auxiliary_client")


def reapply_repairs(kwargs: dict[str, Any], repairs: tuple) -> dict[str, Any]:
    """A rebuilt request with the parameter rungs' strips the failed one already carried (a strip returns None
    when its field is already gone)."""
    for strip in repairs:
        kwargs = strip(kwargs) or kwargs
    return kwargs


def _parameter_ladder(first_err: Exception, client: Any, kwargs: dict[str, Any], *,
                      task: Optional[str], tag: str, provider: str, base_url: str):
    """Returns ``(response, None, repairs)`` or ``(None, failure, repairs)``: ``repairs``, the strips that ran."""
    from agent.auxiliary_client import _failure, _LadderRoute, _ladder_parameter_rungs
    # Keyword construction: the route tuple grows with every new ladder rung (a positional 13-tuple
    # broke the moment a sibling PR added ``timeout``); fields this ladder never reads stay None.
    route = _LadderRoute(**{**dict.fromkeys(_LadderRoute._fields), "client": client, "task": task,
                            "tag": tag, "async_mode": bool(tag), "resolved_provider": provider,
                            "final_model": kwargs.get("model"),
                            "base_info": base_url or str(getattr(client, "base_url", "") or "")})
    max_tokens = kwargs.get("max_tokens") or kwargs.get("max_completion_tokens")
    repair = yield from _ladder_parameter_rungs(_failure(route, first_err), route, kwargs, max_tokens)
    return repair.response, repair.failure, repair.repairs


def send_with_parameter_rungs(
    send: Callable[[Any, dict[str, Any]], Any], client: Any, kwargs: dict[str, Any], *, task: Optional[str],
    provider: str = "", base_url: str = "",
) -> Any:
    """``send(client, kwargs)``; on a parameter 400, retry through the parameter rungs. Returns
    ``(response, None, repairs)`` or ``(None, failure, repairs)`` for the caller's own handling; ``repairs`` are the
    strips that ran, so a rebuilt request can carry them and a failure after them is judged as after a spent rung."""
    from agent.auxiliary_client import _drive_ladder, _outcome
    resp, first_err = _outcome(send, client, kwargs)
    if first_err is None:
        return resp, None, ()
    ladder = _parameter_ladder(first_err, client, kwargs, task=task, tag="", provider=provider, base_url=base_url)
    return _drive_ladder(ladder, lambda step: send(*step.args))


async def send_with_parameter_rungs_async(
    send: Callable[[Any, dict[str, Any]], Awaitable[Any]], client: Any, kwargs: dict[str, Any], *,
    task: Optional[str], provider: str = "", base_url: str = "",
) -> Any:
    """Async twin of :func:`send_with_parameter_rungs`."""
    from agent.auxiliary_client import _aoutcome, _drive_ladder_async
    resp, first_err = await _aoutcome(send(client, kwargs))
    if first_err is None:
        return resp, None, ()
    ladder = _parameter_ladder(first_err, client, kwargs, task=task, tag=" (async)", provider=provider,
                               base_url=base_url)
    return await _drive_ladder_async(ladder, lambda step: send(*step.args))


def _spare_login_pool(route: Any, failure: aux_errors.Failure) -> tuple[str, str]:
    """``(pool provider, refused login)`` when *failure* refused a saved login whose pool holds another one, else
    ``("", "")``: a single login, or a key the pool does not know, leaves the candidate to the next fallback."""
    from agent import auxiliary_client as aux
    from agent.credential_pool_plugin import client_login
    provider = aux._failure_pool(route, failure)[0] if failure.verdict.should_rotate_credential else None
    if not provider:
        return "", ""
    sender = aux._failure_sender(route, failure)
    try:
        pool = aux.pool_for_aux_provider(
            provider, aux._normalize_aux_provider(provider), aux.load_pool, str(getattr(sender, "base_url", "") or ""))
        logins = {entry.runtime_api_key for entry in pool.entries()} if pool else set()
        spare = {entry.runtime_api_key for entry in pool.candidates()} if pool else set()
    except Exception as exc:  # health: allow BLE001 -- an unreadable pool: the refusal itself stays the error handled
        logger.debug("Auxiliary client: could not load pool for %s fallback recovery: %s", provider, exc)
        return "", ""
    login = client_login(sender)
    return (provider, login) if isinstance(login, str) and login in logins and spare - {login} else ("", "")


def _zai_vision_plan_url(provider: str, base_url: Optional[str]) -> Optional[str]:
    """ZAI Messages rejects multimodal max_tokens (1210); the general endpoint bills separately."""
    from urllib.parse import urlparse
    from utils import base_url_hostname

    if provider == "zai" and base_url and (host := base_url_hostname(base_url)) in ("api.z.ai", "open.bigmodel.cn"):
        if urlparse(base_url).path.rstrip("/").endswith(("/anthropic", "/anthropic/v1")):
            return f"https://{host}/api/coding/paas/v4"
    return None


def _skip_vision_sender(skip: Callable[..., bool], failed_api: str, provider: str, model: Optional[str],
                        client: Any, task: Optional[str] = "vision") -> bool:
    """Check the actual deployment and login after resolving a vision fallback's defaults."""
    if task != "vision":
        return False
    from agent.auxiliary_client import _is_provider_unhealthy

    api = getattr(client, "_hermes_aux_wire_api", "chat_completions")
    url, account = client_route_url(client), client_credential(client)
    if failed_api and failed_api in ("*", api) and skip(provider, model, url, account):
        return True
    # Quarantine keeps the configured URL. The SDK sends the same path for /v1?x and /v1/?x.
    base, sep, query = url.partition("?")
    urls = (url, f"{base}/?{query}") if sep and not base.endswith("/") else (url,)
    return any(_is_provider_unhealthy(provider, candidate, model, account, wire_api=api) for candidate in urls)


def entry_pins(entry: Optional[dict[str, Any]]) -> tuple[str, bool]:
    """``(endpoint, whether it names its own key)`` a fallback entry pins. A pinned key is the user's choice of
    account, so it is never swapped for a saved login."""
    from agent.auxiliary_client import _fallback_entry_api_key
    entry = entry or {}
    return str(entry.get("base_url") or "").strip(), bool(_fallback_entry_api_key(entry))


def pooled_fallback_in_use(route: Any, failure: aux_errors.Failure) -> str:
    """The fallback label the request itself ran on because the first provider was signed out, when *failure* refused
    one of that fallback's several logins; else ""."""
    from agent import auxiliary_client as aux
    label = route.resolved_provider or "auto"
    pins = getattr(route.client, "_hermes_fallback_pins", None)
    if label == "auto" and isinstance(pins, tuple):
        label = aux._effective_provider_for_client(route.client, label)
    elif aux._fallback_provider_from_label(label) != label:
        pins = entry_pins(aux._fallback_chain_entry(route.task, label))
    else:
        return ""  # the first provider, not a fallback
    named = route._replace(resolved_provider=aux._fallback_provider_from_label(label))
    if pins[1] or not _spare_login_pool(named, failure)[0]:
        return ""
    if label != route.resolved_provider:
        aux._evict_cached_clients("auto")  # the cached auto client would keep sending the refused login
    return label


def _rebuilt_request(provider: str, destination: Any, rebuild: Callable[..., Any], *, async_mode: bool,
                     base_url: Optional[str], is_vision: bool = False) -> Optional[tuple[Any, dict[str, Any], Any]]:
    """``(client, kwargs, destination)`` for the candidate on its current credential, or None."""
    from agent.auxiliary_client import _get_cached_client
    client, model = _get_cached_client(
        provider, destination.model, async_mode=async_mode, base_url=base_url or None, api_mode=destination.api_mode,
        is_vision=is_vision)
    if client is None:
        return None
    retry_destination, kwargs = rebuild(provider, client, model, base_url or str(getattr(client, "base_url", "") or ""))
    return client, kwargs, retry_destination


def candidate_ladder(
    client: Any, kwargs: dict[str, Any], destination: Any, rebuild: Callable[..., Any], *, task: Optional[str],
    fb_label: str, async_mode: bool, provider: str, pins: Optional[tuple[str, bool]] = None, refused: tuple = (),
):
    """One fallback candidate, shared by the sync and async helpers. An auth error refreshes the login that was sent
    and retries once; a refusal that is about the login rests it and moves to the pool's next one, so each login gets
    one turn. A candidate still failing with something another one could avoid is quarantined and returns None so the
    ordered chain advances (#106367); other errors raise. ``provider``: the backend its failures classify on (a
    discovery label names none). ``pins``: its entry's ``entry_pins``. ``refused``: ``(failure, repairs)`` of a request
    already sent on this candidate."""
    from agent import auxiliary_client as aux
    from agent.credential_pool_plugin import client_login
    tag = " (async)" if async_mode else ""
    base_url, key_pinned = pins if isinstance(pins, tuple) else entry_pins(aux._fallback_chain_entry(task, fb_label))
    if refused:
        failure, repairs = refused
    else:
        resp, failure, repairs = yield aux._LadderStep("attempt", (client, kwargs, destination))
        if failure is None:
            return resp
    fb_provider, may_refresh = destination.provider, True
    tried: set[str] = set()
    unset: dict[str, Any] = dict.fromkeys(aux._LadderRoute._fields)  # fields pool recovery never reads stay None
    blank = aux._LadderRoute(**unset)
    while True:
        retry = None
        if may_refresh and aux_errors.auth_refresh(failure.verdict):
            may_refresh = False
            fb_provider = aux._auth_refresh_provider_for_route(destination.provider, destination.base_url)
            refresh_kwargs = {"failed_api_key": getattr(client, "api_key", "")} if fb_provider == "anthropic" else {}
            if fb_provider not in {"auto", "", None} and aux._refresh_provider_credentials(fb_provider, **refresh_kwargs):
                retry = _rebuilt_request(
                    fb_provider, destination, rebuild, async_mode=async_mode, base_url=destination.base_url)
        if retry is None and not key_pinned:
            route = blank._replace(client=client, resolved_provider=provider)
            pool_provider, login = _spare_login_pool(route, failure)
            if login and login not in tried:
                tried.add(login)
                if aux._recover_failure_pool(route, failure):
                    retry = _rebuilt_request(pool_provider, destination, rebuild, async_mode=async_mode,
                                             base_url=base_url, is_vision=(task == "vision"))
                if retry is not None and client_login(retry[0]) in tried:
                    retry = None
                if retry is not None:
                    may_refresh = True
                    logger.info("Auxiliary %s%s: fallback candidate %s moves to its next login after %s",
                                task or "call", tag, fb_label, type(failure.error).__name__)
        if retry is None:
            break
        client, kwargs, destination = retry  # a failure from here is the rebuilt destination's
        # Re-apply the earlier strips; a failure after any strip is after a spent rung.
        resp, failure, more = yield aux._LadderStep("attempt", (client, reapply_repairs(kwargs, repairs), destination))
        if failure is None:
            return resp
        repairs = (*repairs, *more)
    stale = aux_errors.auth_refresh(failure.verdict)
    reason = None if stale else aux_errors.fallback_label(failure, rung_spent=bool(repairs))
    if reason is None and not stale:
        raise failure.error
    # Transient rate limits and model refusals can be specific to one API on a relay.
    # Auth, payment (including exhausted quota) and connection failures stay shared.
    wire_api = ""
    if task == "vision" and reason in {"rate limit", "provider overloaded", "request timed out",
                                       "invalid provider response", aux_errors.MODEL_NOT_FOUND, aux_errors.MODEL_INCOMPATIBLE}:
        wire_api = getattr(client, "_hermes_aux_wire_api", "chat_completions")
    aux._quarantine_fallback_candidate(
        task, fb_label, fb_provider, failure.error, base_url=destination.base_url, tag=tag, reason=reason,
        model=failure.verdict.model or destination.model, credential=client_credential(client), wire_api=wire_api)
    return None
