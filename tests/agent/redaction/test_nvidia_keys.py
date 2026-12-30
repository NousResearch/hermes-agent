"""NVIDIA NIM API keys (``nvapi-`` and 64 characters) are masked wherever they are printed."""

import json

import pytest

from agent.redact import contains_secret_prefix, redact_for_egress, redact_sensitive_text, redact_terminal_output
from agent.redaction.url import url_carries_secret

KEY = "nvapi-" + "Zz9_aB3-kQ" * 6 + "x7Lm"
MASK, SENTINEL = "nvapi-...x7Lm", "«redacted:nvapi-…»"


def _outputs(text):
    """``text`` as every surface shows it: display, file read, terminal, chat."""
    return (
        redact_sensitive_text(text, force=True),
        redact_sensitive_text(text, force=True, file_read=True),
        redact_terminal_output(text, "python check_key.py", force=True),
        redact_for_egress(text),
    )


@pytest.mark.parametrize("cut", ["", "\n", "\t", "\x1b[0m"])
def test_only_the_key_is_replaced(cut):
    key = KEY[:30] + cut + KEY[30:]
    assert _outputs(f"401 for key {key} (retry 1)") == tuple(
        f"401 for key {shown} (retry 1)" for shown in (MASK, SENTINEL, MASK, MASK))


def test_a_json_document_stays_valid():
    shown = [json.loads(out) for out in _outputs(json.dumps({"note": KEY, "n": 1}))]
    assert shown == [{"note": mask, "n": 1} for mask in (MASK, SENTINEL, MASK, MASK)]


def test_an_assignment_is_masked():
    for out in _outputs(f"NVIDIA_API_KEY={KEY}"):
        assert out.startswith("NVIDIA_API_KEY=") and KEY[8:-6] not in out, out


PACKAGES = ["nvapi-wrapper", "nvidia-container-toolkit-config", "README", "libnvidia-compute-535", "nvidia-driver-utils"]


@pytest.mark.parametrize("text", [
    "NVIDIA keys start with nvapi-; see the nvapi-endpoint docs and nvapi-rate-limits",
    "\n".join(PACKAGES) + "\n",
    "\t".join(PACKAGES) + "\n",
    "\n".join(["nvapi-wrapper", "Assets", "Documents", "Images", "Samples", "Source", "Tests", "DriverSettings", "ThirdParty"]),
])
def test_names_that_start_like_a_key_stay(text):
    assert _outputs(text) == (text,) * 4


@pytest.mark.parametrize("slug", [
    "nvapi-dll-is-missing-after-driver-update",
    "nvapi-initialize-returns-library-not-found-after-updating-the-nvidia-display-driver",
])
def test_a_link_to_a_page_about_the_library_can_be_opened(slug):
    url = f"https://forum.example.com/t/{slug}/12345"
    assert _outputs(url) == (url,) * 4
    assert not contains_secret_prefix(url) and not url_carries_secret(url)


def test_a_link_that_holds_a_key_is_refused():
    url = f"https://forum.example.com/t/{KEY}/12345"
    assert contains_secret_prefix(url) and url_carries_secret(url)
