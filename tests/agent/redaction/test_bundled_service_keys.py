"""Keys of services Hermes ships support for (Browser Use, Vercel, Daytona), AWS temporary key IDs and Supabase
management tokens are masked as bare tokens."""

import pytest

from agent.redact import redact_sensitive_text, redact_terminal_output

_BODY = "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6"
# Built by concatenation: GitHub push protection blocks literals in these shapes.
KEYS = {
    "browser-use-us": "bu_" + "us_" + _BODY + "_" + "a1B2c3",
    "browser-use-eu": "bu_" + "eu_" + _BODY + "_" + "a1B2c3",
    "browser-use-older": "bu_" + _BODY,
    "browser-use-older-base64url": "bu_" + "aB3-dE_fG7-hI" * 3,
    "vercel-ai-gateway": "vck_" + _BODY,
    "vercel-ai-gateway-separators": "vck_" + "aB3-dE_fG7-hI" * 3,
    "vercel-access-token": "vcp_" + _BODY,
    "daytona": "dtn_" + "0a1b2c3d" * 8,
    "aws-sts-key-id": "ASIA" + "T3STFAKE0KEY1D2X",
    "supabase-management": "sbp_" + "0a1b2c3d4e" * 4,
    "supabase-management-oauth": "sbp_" + "oauth_" + "0a1b2c3d4e" * 4,
    "webhook-signing-stripe": "whsec_" + _BODY,
    "webhook-signing-stripe-cli": "whsec_" + "0a1b2c3d" * 8,
    "webhook-signing-standard": "whsec_" + "aB3+dE/fG7hI" * 3 + "aB3+dE/=",
}
SURROUNDINGS = ["{}", "the key is {} in prose", "| key | {} |", '"{}"', "`{}`", "Authorization failed for {}."]


@pytest.mark.parametrize("key", KEYS.values(), ids=KEYS.keys())
@pytest.mark.parametrize("surrounding", SURROUNDINGS)
def test_bare_key_is_masked_on_every_surface(key, surrounding):
    text = surrounding.format(key)
    for result in (
        redact_sensitive_text(text, force=True),
        redact_sensitive_text(text, force=True, file_read=True),
        redact_terminal_output(text, "some-cli whoami", force=True),
    ):
        assert key not in result
        assert key[10:-6] not in result
        assert result.startswith(surrounding.split("{}")[0]) and result.endswith(surrounding.split("{}")[1])


@pytest.mark.parametrize("text", [
    "bu_your_key_here",
    "export BROWSER_USE_API_KEY=bu_...",
    "bu_session_manager_for_remote_browsers = 1",
    "menu_us_A1b2C3d4E5f6G7h8I9j0K1l2",
    "vck_short vcp_short dtn_short",
    "dtn_sandbox_status_from_last_poll",
    "vcp_region_name_of_this_deployment",
    "ASIAIOSFODNN is four characters short",
    "sbp_" + "0a1b2c3d4e" * 3 + " is ten characters short",
    "sbp_user_authenticationprovider",
    "sbp_internationalization_settings",
    "STRIPE_ENDPOINT = whsec_your_signing_secret_goes_here",
    "whsec_...",
    "whsec_yourwebhooksigningsecret_goes_here",
    "whsec_YourWebhookSigningSecret_goes_here",
    "whsec_YOURWEBHOOKSIGNINGSECRET_GOES_HERE",
    "whsec_yourwebhooksigningsecretgoeshere",
])
def test_names_and_placeholders_stay_whole(text):
    assert redact_sensitive_text(text, force=True, code_file=True) == text


@pytest.mark.parametrize("slash", ["/", "%2F", "%2f"])
def test_pre_signed_link_made_with_a_temporary_key_stays_whole(slash):
    """A SigV4 link names its key ID in front of the scope; masking it there breaks the link."""
    scope = slash.join([KEYS["aws-sts-key-id"], "20261229", "us-east-1", "s3", "aws4_request"])
    link = ("https://bucket.s3.amazonaws.com/report.txt?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=" + scope
            + "&X-Amz-Date=20261229T000000Z&X-Amz-Expires=3600&X-Amz-SignedHeaders=host&X-Amz-Signature=" + "0a1b2c3d" * 8)
    assert redact_sensitive_text(link, force=True) == link
    assert redact_terminal_output(link, "aws s3 presign s3://bucket/report.txt", force=True) == link
