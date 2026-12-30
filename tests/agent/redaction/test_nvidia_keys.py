"""NVIDIA NIM API keys (``nvapi-`` and 64 characters) are masked wherever they are printed."""

import pytest

from agent.redact import redact_for_egress, redact_sensitive_text, redact_terminal_output

KEY = "nvapi-" + "Zz9_aB3-kQ" * 6 + "x7Lm"


@pytest.mark.parametrize("text", [f"401 for key {KEY}", f'{{"note": "{KEY}"}}', f"NVIDIA_API_KEY={KEY}"])
def test_an_nvidia_key_is_masked(text):
    for out in (
        redact_sensitive_text(text, force=True),
        redact_sensitive_text(text, force=True, file_read=True),
        redact_terminal_output(text, "python check_key.py", force=True),
        redact_for_egress(text),
    ):
        assert KEY[8:-6] not in out, out


def test_names_that_start_like_a_key_stay():
    text = "NVIDIA keys start with nvapi-; see the nvapi-endpoint docs and nvapi-rate-limits"
    assert redact_sensitive_text(text, force=True) == text
