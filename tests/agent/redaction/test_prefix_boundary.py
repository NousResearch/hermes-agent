"""A known key prefix is masked after an escaped separator (``%22``, ``\\u0022``, ``\\n``), not after an escaped letter."""
import json

import pytest

from agent.redact import contains_secret_prefix, redact_sensitive_text


@pytest.mark.parametrize("left", ["%22", "%0A", "%3D", "%2F", r"\u0022", r"\u201c", r"\U00000022", r"\n", r"\x22"])
@pytest.mark.parametrize("token", ["ghp_" + "FAKEfake0000" * 3, "hf_" + "QwErTy123456" * 3, "glpat-" + "AbCdEfGhIjKlMnOpQrSt"])
def test_encoded_left_neighbor_is_a_prefix_boundary(left, token):
    result = redact_sensitive_text(left + token, force=True)
    assert contains_secret_prefix(left + token)
    assert result.startswith(left) and token not in result
    assert token not in redact_sensitive_text(json.dumps({"t": "a\n" + token}), force=True, file_read=True)


@pytest.mark.parametrize("left", ["x", "abc", "%2", "%41", "%5F", r"\x41", r"\u0144", "%C5%84"])
def test_prefix_glued_to_letters_is_not_a_boundary(left):
    text = left + "ghp_" + "FAKEfake0000" * 3
    assert not contains_secret_prefix(text)
    assert redact_sensitive_text(text, force=True) == text


@pytest.mark.parametrize("city", ["Gdańsk-Wrzeszcz-station", "Mińsk-Mazowiecki-station", "Słupsk-Glowny-station"])
def test_encoded_non_ascii_letter_before_sk_is_not_a_key(city):
    text = json.dumps({"city": city})
    assert redact_sensitive_text(text, force=True) == text
