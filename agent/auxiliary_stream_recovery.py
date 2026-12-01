"""Credential recovery for an auxiliary stream that fails before its first chunk.

``call_llm(stream=True)`` (the MoA aggregator) hands the caller a raw stream, so the recovery
ladder that rotates a pooled credential for complete-response calls never runs there, and the
caller's own retry loop is bound to the virtual ``moa`` provider's empty pool. Opening the
stream is the one point where nothing has been delivered yet: a refusal there is recovered the
way the ladder's credential rungs recover it (same-key wait for a plain rate limit, then
refresh-or-rotate in the provider's own pool and one re-send on the rebuilt client).
Only a call whose key the auxiliary layer selected itself is rotated: a caller-pinned key is
the caller's account decision, and a rebuilt client would carry the same key anyway.
"""

from __future__ import annotations

import logging
import time
from typing import Any

logger = logging.getLogger(__name__)


def _open(aux: Any, client: Any, kwargs: dict[str, Any], req: Any, task: str | None) -> Any:
    if task == "moa_aggregator" and isinstance(client, aux.CodexAuxiliaryClient):
        # Responses-shim clients consume the stream internally and return a completed
        # object Relay's managed stream would iterate; the MoA facade wraps it as one chunk.
        return client.chat.completions.create(**kwargs)
    return aux._relay_sync_stream(client, kwargs, provider=req.request_provider, api_mode=req.resolved_api_mode)


def _same_key_retry(aux: Any, failure: Any, req: Any, task: str | None) -> tuple[Any, Any]:
    """One bounded same-credential re-send for a plain per-key rate limit, as the ladder does."""
    from agent import auxiliary_error_policy as aux_errors
    from agent.auxiliary_rate_limit_backoff import rate_limit_wait

    wait = rate_limit_wait(failure.error, 1) if aux_errors.same_key_retry(failure.verdict) else None
    if wait is None:
        return None, failure
    time.sleep(wait)
    try:
        return _open(aux, req.client, req.kwargs, req, task), None
    except Exception as exc:  # health: allow BLE001 -- classified and either recovered or re-raised by the caller
        return None, aux._primary_failure(req, exc)


def open_stream_with_pool_recovery(req: Any, retry_kwargs: dict[str, Any], *, task: str | None) -> Any:
    """Open ``req``'s stream; on a credential refusal rotate the provider pool and re-open once."""
    from agent import auxiliary_client as aux

    try:
        return _open(aux, req.client, req.kwargs, req, task)
    except Exception as exc:  # health: allow BLE001 -- classified below, re-raised unless a rotated key re-opens it
        failure = aux._primary_failure(req, exc)
    pool_provider = None if req.resolved_api_key else aux._recoverable_pool_provider(
        req.resolved_provider, req.client, main_runtime=retry_kwargs["main_runtime"])
    if not pool_provider or not failure.verdict.should_rotate_credential:
        raise failure.error
    stream, failure = _same_key_retry(aux, failure, req, task)
    if failure is None:
        return stream
    failed_key = str(getattr(req.client, "api_key", "") or "")
    if not (failure.verdict.should_rotate_credential and aux._recover_provider_pool(
            pool_provider, failure.error, failed_api_key=failed_key, verdict=failure.verdict,
            base_url=str(getattr(req.client, "base_url", "") or ""))):
        raise failure.error
    logger.info("Auxiliary %s: recovered %s via credential-pool rotation after %s; re-opening the stream",
                task or "call", pool_provider, type(failure.error).__name__)
    client, kwargs = aux._prepare_same_provider_retry(
        resolved_provider=req.resolved_provider, resolved_model=req.resolved_model, async_mode=False, **retry_kwargs)
    kwargs.update({key: req.kwargs[key] for key in ("stream", "stream_options") if key in req.kwargs})
    try:
        return _open(aux, client, kwargs, req, task)
    except Exception as retry_exc:  # health: allow BLE001 -- re-raised after benching the rotated key too
        retry_failure = aux._classify_failure(retry_exc, req.resolved_provider, client, kwargs.get("model"))
        if retry_failure.verdict.should_rotate_credential:
            # The rotated key also hit a wall: mark it now so the next call skips it.
            aux._recover_provider_pool(pool_provider, retry_exc, failed_api_key=str(getattr(client, "api_key", "") or ""),
                                       verdict=retry_failure.verdict, base_url=str(getattr(client, "base_url", "") or ""))
        raise
