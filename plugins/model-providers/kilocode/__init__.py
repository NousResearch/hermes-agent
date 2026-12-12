"""Kilo Code provider profile."""

from providers import register_provider
from providers.base import ProviderProfile

from .oauth import GATEWAY, auth_handler, classify_api_error, disconnect_account, refresh_credential  # ty: ignore[import-not-found]
from .setup import model_setup  # ty: ignore[import-not-found]

kilocode = ProviderProfile(
    name="kilocode", aliases=("kilo-code", "kilo", "kilo-gateway"), env_vars=("KILOCODE_API_KEY",),
    base_url="https://api.kilo.ai/api/gateway", default_aux_model="google/gemini-3.6-flash",
    auth_handler=auth_handler, refresh_credential=refresh_credential, disconnect_account=disconnect_account,
    model_setup_flow=model_setup, single_use_refresh_token=True, strict_refresh_fence=True, owns_logout=True,
    oauth_base_url=GATEWAY, oauth_stripped_headers=("X-KiloCode-OrganizationId",),
    classify_api_error=classify_api_error,
)

register_provider(kilocode)
