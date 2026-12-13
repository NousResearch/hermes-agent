"""Native Anthropic provider profile."""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import urllib.request
    from hermes_cli.urllib_security import open_credentialed_url

from providers import register_provider
from providers.base import ProviderProfile

logger = logging.getLogger(__name__)


def _open_credentialed_url():
    fn = globals().get("open_credentialed_url")
    if fn is None:
        from hermes_cli.urllib_security import open_credentialed_url as fn  # health: allow PLC0415 -- defer urllib.request off provider discovery
        globals()["open_credentialed_url"] = fn
    return fn


def __getattr__(name: str) -> Any:
    if name == "open_credentialed_url":
        return _open_credentialed_url()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class AnthropicProfile(ProviderProfile):
    """Native Anthropic — uses x-api-key header, not Bearer."""

    def fetch_models(
        self, *, api_key: str | None = None, base_url: str | None = None, timeout: float = 8.0
    ) -> list[str] | None:
        """Anthropic uses x-api-key header and anthropic-version. ``/v1/models`` is cursor-paginated
        (default page 20, smaller than the live catalog), so follow ``has_more``/``last_id``."""
        if not api_key:
            return None
        import urllib.request  # health: allow PLC0415 -- defer urllib.request (~5 ms) until fetch_models
        from hermes_cli.models import _ANTHROPIC_MODELS_MAX_PAGES, _anthropic_models_url, _anthropic_next_cursor

        opener = _open_credentialed_url()

        def _page(after_id: str | None):
            req = urllib.request.Request(_anthropic_models_url(base_url, after_id=after_id))
            for k, v in headers.items():
                req.add_header(k, v)
            with opener(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode())

        try:
            from hermes_cli.config import get_custom_provider_extra_headers

            headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01", "Accept": "application/json"}
            headers.update(get_custom_provider_extra_headers(base_url or self.base_url))
            models: list[str] = []
            seen_cursors: set[str] = set()
            cursor: str | None = None
            for _ in range(_ANTHROPIC_MODELS_MAX_PAGES):
                data = _page(cursor)
                models.extend(m["id"] for m in data.get("data", []) if isinstance(m, dict) and "id" in m)
                cursor = _anthropic_next_cursor(data, seen_cursors)
                if cursor is None:
                    break
            return list(dict.fromkeys(models))
        except Exception as exc:
            logger.debug("fetch_models(anthropic) failed (%s)", type(exc).__name__)
            return None


anthropic = AnthropicProfile(
    name="anthropic", aliases=("claude", "claude-oauth", "claude-code"), api_mode="anthropic_messages",
    env_vars=("ANTHROPIC_API_KEY", "ANTHROPIC_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN"),
    base_url="https://api.anthropic.com", auth_type="api_key", default_aux_model="claude-haiku-4-5-20251001",
    relay_aware_catalog=True,  # _anthropic_catalog lists a configured model.base_url itself
)

register_provider(anthropic)
