"""Keys of services Hermes ships support for (Browser Use, Vercel, Daytona) are masked as bare tokens."""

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
])
def test_names_and_placeholders_stay_whole(text):
    assert redact_sensitive_text(text, force=True, code_file=True) == text
