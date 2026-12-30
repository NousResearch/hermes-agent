"""A Zhipu key is masked when a full stop follows it, and a file name of the same shape is not."""

import pytest

from agent.redact import redact_sensitive_text

SECRET = "ZpSh99AbCdEfGh12"
KEY = f"50aaed1234567890abcdef1234567890.{SECRET}"


@pytest.mark.parametrize("text", ["my key is {}.", "my key is {}. Next sentence", "keys: {}.\n", "({}.)", "{}..."])
@pytest.mark.parametrize("file_read", [False, True])
def test_a_key_before_a_full_stop_is_masked(text, file_read):
    assert SECRET not in redact_sensitive_text(text.format(KEY), force=True, file_read=file_read)


@pytest.mark.parametrize("name", [f"{KEY}.png", f"{KEY}._x", f"{KEY}-old", f"{KEY}.-"])
def test_a_longer_name_stays(name):
    assert redact_sensitive_text(name, force=True) == name
