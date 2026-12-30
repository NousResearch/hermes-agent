"""Long secret values: matching them must not cost a multiple of their size in memory, nor change what is hidden."""
import random
import tracemalloc

import pytest

from agent import redact
from agent.redact_control_split import _CONTROL_CHARS_RE, _CSI_SEQ_RE, _strip_shadow

BODY = "Q7wE9rT2" * 25_000
FORCE = {"force": True}


@pytest.mark.parametrize("text, kwargs", [
    ('{"X-Api-Key": "%s"}', FORCE), ('{"X-Api-Key": "%s', FORCE), ('{"Cookie": "sid=%s"}', FORCE),
    ('{"Cookie": "sid=%s', FORCE), ('curl -H "X-Api-Key: %s" https://x.y', FORCE),
    ("curl -H X-Api-Key:%s https://x.y", FORCE), ('curl -H "Cookie: sid=%s" https://x.y', FORCE),
    ("curl -H Cookie:sid=%s https://x.y", FORCE), ('cookie="%s"', FORCE), ("cookie=%s", FORCE),
    ('api_key: "%s"', FORCE), ("api_key: '%s'", FORCE), ("sk-%s", FORCE),
    ("machine h login u password %s\n", {"force": True, "secret_file": True}),
    ('machine h login u password "%s"\n', {"force": True, "secret_file": True}),
])
def test_a_long_value_is_hidden_without_storing_state_per_character(text, kwargs):
    text %= BODY
    redact.redact_sensitive_text(text[:200], **kwargs)
    tracemalloc.start()
    try:
        out = redact.redact_sensitive_text(text, **kwargs)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert BODY[:40] not in out
    assert peak < 20 * len(text)  # 100 to 300 bytes per character before


@pytest.mark.parametrize("key", ["access_token", "access_token[]"])
def test_a_long_url_value_with_apostrophes_is_hidden_without_storing_state_per_character(key):
    text = f"https://x.test/?{key}=" + "a'" * 100_000 + "a&view=1"
    tracemalloc.start()
    try:
        out = redact.redact_sensitive_text(text, force=True, redact_url_credentials=True)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert out == f"https://x.test/?{key}=***&view=1"
    assert peak < 20 * len(text)


def test_a_doubled_quote_can_still_end_a_yaml_value():
    """``'a''`` holds no closing quote after the pair, so the value ends at the pair's first quote."""
    assert redact.redact_sensitive_text("api_key: 'hunter2hunter2'' # note", force=True) == "api_key: '***'' # note"


def test_the_shadow_maps_every_kept_character_to_its_place():
    rng = random.Random(1)
    parts = ["a", "sk-", "\x1b", "\x1b[", "\x9b", "\x1b[0m", "\n", "\r", "\u200b", "\x00", " ", "3", "m", ";", "é"]
    for _ in range(3000):
        text = "".join(rng.choices(parts, k=rng.randint(0, 12)))
        kept, i = [], 0
        while i < len(text):
            csi = _CSI_SEQ_RE.match(text, i)
            if not csi and not _CONTROL_CHARS_RE.match(text[i]):
                kept.append(i)
            i = csi.end() if csi else i + 1
        shadow, noise, index = _strip_shadow(text)
        assert (shadow, list(index)) == ("".join(text[k] for k in kept), kept)
        assert [k for k in range(len(text)) if not noise[k]] == kept


@pytest.mark.parametrize("value", ["/ab${V", "~/ab${V", "$(/ab${V-"])
def test_a_secret_with_an_unclosed_reference_is_hidden(value):
    """It is no path or variable. CPython 3.11.3 took it for one while the whole group was possessive."""
    assert value not in redact.redact_sensitive_text(f"API_SECRET={value}", force=True)
