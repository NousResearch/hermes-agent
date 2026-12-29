"""Recover auxiliary streams before user-visible output.

``call_llm(stream=True)`` (the MoA aggregator) hands the caller a raw stream, so the recovery
ladder that refreshes or rotates a pooled credential for complete-response calls never ran there,
and the caller's own retry loop is bound to the virtual ``moa`` provider's empty pool. Opening the
stream is the one point where nothing has been delivered yet, so a refusal there runs the ladder's
own credential rungs (OAuth refresh of the failed key, same-key wait for a plain rate limit, pool
rotation, one re-send on the rebuilt client) with a stream opener as the performer. Parameter
strips and the provider-fallback chain stay out: they assume a complete response. Only a call
whose key the auxiliary layer selected itself is recovered: a caller-pinned key is the caller's
account decision, and a rebuilt client would carry the same key anyway.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger("agent.auxiliary_client")


def _open(aux: Any, client: Any, kwargs: dict[str, Any], req: Any, task: str | None) -> Any:
    if task == "moa_aggregator" and isinstance(client, aux.CodexAuxiliaryClient):
        # Responses-shim clients consume the stream internally and return a completed
        # object Relay's managed stream would iterate; the MoA facade wraps it as one chunk.
        return client.chat.completions.create(**kwargs)
    return aux._relay_sync_stream(client, kwargs, provider=req.request_provider, api_mode=req.resolved_api_mode)


def _performer(aux: Any, req: Any, retry_kwargs: dict[str, Any], task: str | None):
    """Ladder step → stream open: a ``call`` re-sends on its client, a ``retry`` on the rebuilt one."""
    def perform(step: Any) -> Any:
        kind, args, kw = aux._ladder_step_call(step, req, retry_kwargs, {})
        if kind == "call":
            return _open(aux, args[0], args[1], req, task)
        if kind != "retry":
            raise RuntimeError(f"auxiliary stream recovery cannot perform a {kind!r} step")
        client, kwargs, provider = aux._prepare_same_provider_retry(async_mode=False, **kw)
        kwargs.update({key: req.kwargs[key] for key in ("stream", "stream_options") if key in req.kwargs})
        try:
            return _open(aux, client, kwargs, req._replace(request_provider=provider), task)
        except Exception as exc:  # health: allow BLE001 -- classified on the rebuilt client and handed back to the rung
            raise aux._ClassifiedAttempt(aux._classify_failure(exc, kw["resolved_provider"], client, kwargs.get("model"))) from exc
    return perform


def _credential_ladder(aux: Any, failure: Any, route: Any, kwargs: dict[str, Any]):
    client_is_nous = (route.resolved_provider == "nous"
                      or aux.base_url_host_matches(route.base_info, "inference-api.nousresearch.com"))
    resp, failure = yield from aux._ladder_credential_rungs(failure, route, kwargs, client_is_nous)
    if failure is None:
        return resp
    raise failure.error


def open_stream_with_pool_recovery(req: Any, retry_kwargs: dict[str, Any], *, task: str | None) -> Any:
    """Open ``req``'s stream; a credential refusal before delivery runs the ladder's credential rungs."""
    from agent import auxiliary_client as aux

    try:
        return _open(aux, req.client, req.kwargs, req, task)
    except Exception as exc:  # health: allow BLE001 -- classified below, re-raised unless a credential rung re-opens it
        failure = aux._primary_failure(req, exc)
    if req.resolved_api_key:
        raise failure.error
    route = aux._LadderRoute(
        req.client, task, "", False, req.base_info, req.resolved_provider, req.resolved_model,
        req.resolved_base_url, req.resolved_api_key, req.resolved_api_mode, req.final_model,
        retry_kwargs["main_runtime"], None, req.kwargs.get("timeout"))
    return aux._drive_ladder(_credential_ladder(aux, failure, route, req.kwargs),
                             _performer(aux, req, retry_kwargs, task))


def _fresh_codex_retry_client(
    client: Any, req: Any, task: Optional[str],
    main_runtime: Optional[dict[str, Any]],
) -> Any:
    """Reacquire a closed Codex transport without changing the retry route."""
    from agent import auxiliary_client as aux

    if (task == "vision" or not isinstance(client, (aux.CodexAuxiliaryClient, aux.AsyncCodexAuxiliaryClient))
            or not client._real_client.is_closed()):
        return client
    aux._evict_cached_client_instance(client._real_client)
    try:
        fresh, _ = aux._get_cached_client(
            req.resolved_provider, req.resolved_model,
            async_mode=isinstance(client, aux.AsyncCodexAuxiliaryClient), base_url=req.resolved_base_url,
            api_key=req.resolved_api_key, api_mode=req.resolved_api_mode, main_runtime=main_runtime, task=task,
        )
    except Exception:
        logger.debug("Auxiliary %s: could not reacquire Codex client for retry", task or "call", exc_info=True)
        return client
    return fresh if isinstance(fresh, type(client)) else client
