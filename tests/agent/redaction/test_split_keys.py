"""A key NAME split by invisible format characters (``PASS\\u200bWORD=``) must still mask its value."""

import pytest

from agent.redact import redact_sensitive_text

_SECRET = "hunter2hunter2hunter2hunter2"


@pytest.mark.parametrize("text", [
    f"DATABASE_PASS\u200bWORD={_SECRET}",  # ZWSP, ENV pass
    f"db_pass\u200cword={_SECRET}",  # ZWNJ, lowercase ENV pass
    f'{{"api\u200b_key": "{_SECRET}"}}',  # JSON pass
    f"pass\u200bword: {_SECRET}",  # YAML pass
    f"{{'API\u200b_KEY': '{_SECRET}'}}",  # Python-repr pass
    f"PASS\u202eWORD={_SECRET}",  # BiDi override
    f"PASS\u00adWORD={_SECRET}",  # soft hyphen
    f"PASS\U000e0041WORD={_SECRET}",  # TAG character
    f"S\u200bE\u200bC\u200bR\u200bE\u200bT={_SECRET}",
    f"PASSWORD\u200b={_SECRET}",  # between the name and the separator
])
def test_invisible_split_key_masks_value(text):
    assert _SECRET not in redact_sensitive_text(text, force=True)


def test_non_secret_text_keeps_every_byte():
    # ZWJ emoji sequences, a split non-secret key and a newline between identifiers are untouched.
    for text in ("family=\U0001f468\u200d\U0001f469\u200d\U0001f467 ok",
                 "MAX\u200bTOKENS=100", "FOO\nBAR=baz", "a\u200bb hello"):
        assert redact_sensitive_text(text, force=True) == text
