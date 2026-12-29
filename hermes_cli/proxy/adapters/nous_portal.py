"""Nous Portal upstream adapter."""

from __future__ import annotations

import logging
import threading
from typing import Any, Dict, FrozenSet, Optional

from hermes_cli.anon_challenge import background_caller
from hermes_cli.auth import (
    DEFAULT_NOUS_INFERENCE_URL,
    _load_auth_store,
    _load_provider_state,
    _auth_store_lock,
    _nous_inference_env_override,
    _validate_nous_inference_url_from_network,
    resolve_nous_runtime_credentials,
)
from hermes_cli.proxy.adapters.base import UpstreamAdapter, UpstreamCredential

logger = logging.getLogger(__name__)

# Endpoints inference-api.nousresearch.com actually serves; anything else is a 404 so stray
# clients cannot leak odd requests upstream.
_ALLOWED_PATHS: frozenset[str] = frozenset({"/chat/completions", "/completions", "/embeddings", "/models"})


class NousPortalAdapter(UpstreamAdapter):
    """Proxy upstream for the Nous Portal inference API."""

    def __init__(self) -> None:
        # In-process serialization; cross-process refresh/persistence is resolve_nous_runtime_credentials().
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return "nous"

    @property
    def display_name(self) -> str:
        return "Nous Portal"

    @property
    def allowed_paths(self) -> frozenset[str]:
        return _ALLOWED_PATHS

    def is_authenticated(self) -> bool:
        # Usable inference JWT, OR refresh_token + access_token to recover via the refresh helper.
        state = self._read_state() or {}
        return bool(state.get("agent_key") or (state.get("refresh_token") and state.get("access_token")))

    def get_credential(self) -> UpstreamCredential:
        return self._get_credential()

    def get_retry_credential(
        self, *, failed_credential: UpstreamCredential, status_code: int
    ) -> Optional[UpstreamCredential]:
        if status_code != 401:
            return None
        logger.info("proxy: Nous upstream rejected bearer; force-refreshing invoke JWT")
        return self._get_credential(force_refresh=True, stale_access_token=failed_credential.bearer)

    def _get_credential(
        self, *, force_refresh: bool = False, stale_access_token: Optional[str] = None
    ) -> UpstreamCredential:
        with self._lock:
            if self._read_state() is None:
                raise RuntimeError("Not logged into Nous Portal. Run `hermes auth add nous` first.")
            try:
                # Every proxied request queues on self._lock: a free-tier browser challenge is
                # announced and raised, never waited on while holding it.
                with background_caller():
                    refreshed = resolve_nous_runtime_credentials(
                        force_refresh=force_refresh, stale_access_token=stale_access_token or None
                    )
            except Exception as exc:
                # A terminal refresh failure was already quarantined by the resolver, inside the
                # store transaction that owns the grant. Writing *state* back here would replace a
                # sign-in that landed since with this pre-refresh snapshot.
                raise RuntimeError(f"Failed to refresh Nous Portal credentials: {exc}") from exc
            runtime_key = refreshed.get("api_key")
            if not runtime_key:
                raise RuntimeError(
                    "Nous Portal refresh did not return a usable inference JWT. "
                    "Try `hermes auth add nous` to re-authenticate."
                )
            # The returned base_url already honors the NOUS_INFERENCE_BASE_URL override (documented
            # dev/staging hatch); validating it against the prod allowlist would reject a legit
            # staging URL. So: env override wins, else network-validate the returned URL, else the
            # production default (defense-in-depth against a future source-layer bypass).
            base_url = (
                _nous_inference_env_override()
                or _validate_nous_inference_url_from_network(refreshed.get("base_url"))
                or DEFAULT_NOUS_INFERENCE_URL
            ).rstrip("/")
            return UpstreamCredential(bearer=runtime_key, base_url=base_url, expires_at=refreshed.get("expires_at"))

    # auth.json access — kept local so hermes_cli.auth's public surface does not grow.

    def _read_state(self) -> Optional[dict[str, Any]]:
        """Nous state from the profile's own store, else the global root it borrows (the #100339
        heal drops a profile's cloned grant on purpose, #98098)."""
        try:
            with _auth_store_lock():
                state = _load_provider_state(_load_auth_store(), "nous")
        except Exception as exc:
            logger.warning("proxy: failed to load auth store: %s", exc)
            return None
        return dict(state) if isinstance(state, dict) else None


__all__ = ["NousPortalAdapter"]
