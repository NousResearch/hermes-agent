"""Provider egress redaction: text that merely starts with ``data:`` is scrubbed; real inline media is not."""

from __future__ import annotations

import base64

import pytest

from agent.memory_manager import _redact_for_provider

KEY = "sk-" + "proj-" + "A" * 30


@pytest.mark.parametrize(
    "text",
    [
        f"data: export OPENAI_API_KEY={KEY} why does auth fail",
        f"data:export OPENAI_API_KEY={KEY}",
        f"DATA: OPENAI_API_KEY={KEY}",
        f"data:text/plain,OPENAI_API_KEY={KEY}",  # a data URL, but not base64 media: its text is readable
    ],
)
def test_text_that_only_starts_with_data_is_scrubbed(text: str) -> None:
    masked = _redact_for_provider(text)
    assert KEY not in masked


def test_the_same_text_is_scrubbed_inside_containers_and_beside_other_values() -> None:
    text = f"data: export OPENAI_API_KEY={KEY}"
    user, reply, messages = _redact_for_provider(text, "Checking.", [{"role": "user", "content": text}])
    assert KEY not in user and KEY not in messages[0]["content"]
    assert reply == "Checking."


def test_a_key_in_a_media_url_parameter_is_scrubbed_and_the_payload_kept() -> None:
    payload = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"pixels" * 40).decode()
    url = f"data:image/png;note={KEY};base64,{payload}"
    alone = _redact_for_provider(url)
    assert KEY not in alone and alone.endswith(f";base64,{payload}")
    # The same text with a sender prefix (as a shared-session turn carries it) must not differ in what it hides.
    prefixed, bare = _redact_for_provider(f"[Alice] {url}", url)
    assert KEY not in prefixed and KEY not in bare


def test_real_inline_media_passes_through_untouched() -> None:
    payload = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"pixels" * 40).decode()
    for url in (f"data:image/png;base64,{payload}", f"data:audio/ogg;codecs=opus;base64,{payload}"):
        assert _redact_for_provider(url) is url
        nested = ["before", {"url": url}]
        assert _redact_for_provider(nested) is nested
