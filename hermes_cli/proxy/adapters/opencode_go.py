"""OpenCode Go upstream adapter (API-key provider)."""

from __future__ import annotations

import logging
import uuid
from typing import FrozenSet, Optional

from hermes_cli.auth import resolve_api_key_provider_credentials
from hermes_cli.proxy.adapters.base import UpstreamAdapter, UpstreamCredential

logger = logging.getLogger(__name__)

_PROVIDER_ID = "opencode-go"
_SESSION_HEADER = "x-opencode-session"

# Surfaces the Go relay actually serves (hermes_cli.models._OPENCODE_API_MODE_PREFIXES):
# OpenAI chat completions, Responses (gpt-/grok-/muse-spark) and Anthropic Messages
# (claude-/minimax-/qwen/union-alpha), plus the model list.
_ALLOWED_PATHS: frozenset[str] = frozenset(
    {"/chat/completions", "/messages", "/responses", "/models"}
)


class OpenCodeGoAdapter(UpstreamAdapter):
    """Proxy upstream for the OpenCode Go subscription (static API key)."""

    auth_hint = "hermes model   # pick OpenCode Go, or set OPENCODE_GO_API_KEY in ~/.hermes/.env"

    @property
    def name(self) -> str:
        return _PROVIDER_ID

    @property
    def display_name(self) -> str:
        return "OpenCode Go"

    @property
    def allowed_paths(self) -> frozenset[str]:
        return _ALLOWED_PATHS

    def _resolve(self) -> dict:
        """Resolve the key/base URL exactly like the Hermes runtime does for this provider.

        Honors OPENCODE_GO_API_KEY / OPENCODE_GO_BASE_URL from the profile's .env (preferred
        over the process environment), the model-level key pointer the Desktop saves, and
        the credential pool fallback (see hermes_cli.auth._resolve_api_key_provider_secret).
        """
        return resolve_api_key_provider_credentials(_PROVIDER_ID)

    def is_authenticated(self) -> bool:
        try:
            creds = self._resolve()
        except Exception as exc:
            logger.debug("proxy: OpenCode Go credential check failed: %s", exc, exc_info=True)
            return False
        return bool(
            str(creds.get("api_key") or "").strip()
            and str(creds.get("base_url") or "").strip()
        )

    def get_credential(self) -> UpstreamCredential:
        try:
            creds = self._resolve()
        except Exception as exc:
            raise RuntimeError(f"OpenCode Go credential resolution failed: {exc}") from exc
        api_key = str(creds.get("api_key") or "").strip()
        if not api_key:
            raise RuntimeError(
                "No OpenCode Go API key found. Set OPENCODE_GO_API_KEY in ~/.hermes/.env "
                "or run `hermes model` and pick OpenCode Go."
            )
        base_url = str(creds.get("base_url") or "").strip().rstrip("/")
        if not base_url:
            raise RuntimeError(
                "OpenCode Go base URL is empty. Unset OPENCODE_GO_BASE_URL or set it to a URL."
            )
        # OpenCode Go rejects any request without x-opencode-session (HTTP 400
        # MissingSessionID). The proxy forwards client headers verbatim and only adds an
        # extra_headers entry when the caller did not send it, so a client that has its own
        # conversation id (for prompt-cache affinity) keeps it; everyone else gets an
        # ephemeral oneshot id, the same fallback the Hermes runtime uses (#105841).
        # The Anthropic Messages surface (/messages) reads the key from x-api-key (the
        # proxy strips the caller's x-api-key and sets Authorization: Bearer itself), so
        # attach the real key there too; the OpenAI chat surface accepts both headers.
        extra_headers = (
            (_SESSION_HEADER, f"oneshot-{uuid.uuid4().hex[:16]}"),
            ("x-api-key", api_key),
        )
        return UpstreamCredential(bearer=api_key, base_url=base_url, extra_headers=extra_headers)


__all__ = ["OpenCodeGoAdapter"]
