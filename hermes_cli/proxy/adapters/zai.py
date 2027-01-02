"""Z.AI / GLM upstream adapter."""

from __future__ import annotations

import logging
import threading
from typing import FrozenSet, Optional

from agent.credential_pool import CredentialPool, get_env_prefer_dotenv, load_pool
from hermes_cli.auth_declared_providers import resolve_provider_base_url
from hermes_cli.proxy.adapters.base import UpstreamAdapter, UpstreamCredential

logger = logging.getLogger(__name__)

_POOL_PROVIDER = "zai"
# GLM_BASE_URL is PROVIDER_REGISTRY["zai"]'s base_url_env_var; `hermes auth add zai` writes it.
_BASE_URL_ENV_VAR = "GLM_BASE_URL"
# Last resort only, and value-identical to the agent main path's registry default: reached
# when neither GLM_BASE_URL nor a cached/detected endpoint exists for the key — the same
# conditions under which the agent resolves the same key to the same default (#62076,
# #91846, #61563: a Coding Plan key authenticates only on /api/coding/paas/v4 and bills
# the wallet on the metered endpoint).
_DEFAULT_BASE_URL = "https://api.z.ai/api/paas/v4"

# Same OpenAI-compatible surface z.ai serves as the other adapters' upstreams.
_ALLOWED_PATHS: frozenset[str] = frozenset({"/chat/completions", "/completions", "/embeddings", "/models"})


class ZaiAdapter(UpstreamAdapter):
    """Proxy upstream for Z.AI / GLM via the Hermes-managed zai credential pool.

    The credential comes from ``pool.select()`` — the same active entry (priority,
    status) the agent main path resolves, so proxy and agent never split one account
    across different keys. The base URL deliberately does NOT come from the pool row:
    rows can carry a stamped registry default (the #91846 bug class). It resolves
    through the same chain the agent's env-seeding uses (``resolve_provider_base_url``
    over the bundled zai profile): the ``GLM_BASE_URL`` override — read with the same
    dotenv-preferring helper as the chain — else the shared coding-first detection
    cache, else the shared registry default.
    """

    auth_hint = "hermes auth add zai"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pool: Optional[CredentialPool] = None

    @property
    def name(self) -> str:
        return "zai"

    @property
    def display_name(self) -> str:
        return "Z.AI / GLM"

    @property
    def allowed_paths(self) -> frozenset[str]:
        return _ALLOWED_PATHS

    def is_authenticated(self) -> bool:
        # Pool availability, not a network auth check. Network-free for auth.json pool
        # entries; an env-seeded key without GLM_BASE_URL and without a cached detection
        # resolves its base URL through the same chain as the agent's env-seeding
        # (load_pool -> resolve_provider_base_url), which may probe endpoint candidates —
        # so `proxy start`'s up-front gate and `/health` can block on that detection, the
        # same way the agent main path can when it resolves the same key.
        pool = self._load_pool()
        return bool(pool and pool.has_available())

    def get_credential(self) -> UpstreamCredential:
        with self._lock:
            pool = self._load_pool()
            entry = pool.select() if pool is not None else None
            if entry is None:
                raise RuntimeError(
                    "No available Z.AI / GLM credentials found. Run `hermes auth add zai` first."
                )
            self._pool = pool
        bearer = entry.runtime_api_key.strip()
        if not bearer:
            raise RuntimeError(
                "Z.AI / GLM credential pool entry did not contain an API key. "
                "Re-add it with `hermes auth add zai`."
            )
        return UpstreamCredential(bearer=bearer, base_url=self._base_url(bearer))

    # Static API keys: nothing to refresh, and pool rotation on 401/429 is the
    # #62076 cascade-marking surface — an upstream 401/429 flows to the client
    # (the server retries once only when an adapter hands it an alternate credential).

    def _load_pool(self) -> Optional[CredentialPool]:
        try:
            return load_pool(_POOL_PROVIDER)
        except Exception as exc:
            logger.warning("proxy: failed to load zai credential pool: %s", exc, exc_info=True)
            return None

    def _base_url(self, api_key: str) -> str:
        # The env-seeding chain's exact composition (agent/credential_pool._seed_from_env
        # -> resolve_provider_base_url over the bundled profile), so one key resolves to
        # one endpoint in both processes. GLM_BASE_URL is read with the chain's own
        # dotenv-preferring helper: a deliberate ~/.hermes/.env edit beats a stale value
        # inherited from a parent shell, same as the agent. The bundled profile returns
        # the override network-free when set; otherwise a cache hit never probes while a
        # miss may probe and persist to providers.zai.detected_endpoint keyed by
        # sha256(key)[:16] — the shared cache the agent's main path reads; with neither
        # override nor detection it lands on the shared registry default.
        env_url = (get_env_prefer_dotenv(_BASE_URL_ENV_VAR) or "").strip().rstrip("/")
        return resolve_provider_base_url(
            _POOL_PROVIDER, api_key, _DEFAULT_BASE_URL, env_url, bundled_only=True
        ).rstrip("/")


__all__ = ["ZaiAdapter"]
