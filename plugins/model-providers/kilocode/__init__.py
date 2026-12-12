"""Kilo Code provider profile."""

from providers import register_provider
from providers.base import ProviderProfile

from .oauth import (  # ty: ignore[import-not-found]
    GATEWAY, auth_handler, classify_api_error, create_client, disconnect_account, oauth_bearer_claims, refresh_credential,
)


class KiloCode(ProviderProfile):
    def create_client(self, **client_kwargs):
        return create_client(**client_kwargs)

    is_stale_oauth_bearer = staticmethod(oauth_bearer_claims)


kilocode = KiloCode(
    name="kilocode", aliases=("kilo-code", "kilo", "kilo-gateway"), env_vars=("KILOCODE_API_KEY",),
    base_url="https://api.kilo.ai/api/gateway", default_aux_model="google/gemini-3.6-flash",
    auth_handler=auth_handler, refresh_credential=refresh_credential, disconnect_account=disconnect_account,
    single_use_refresh_token=True, strict_refresh_fence=True, oauth_base_url=GATEWAY, strict_client=True,
    classify_api_error=classify_api_error,
)

register_provider(kilocode)
