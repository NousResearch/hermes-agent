"""Provider egress redaction: text that merely starts with ``data:`` is scrubbed; real inline media is not."""

from __future__ import annotations

import base64

import pytest

from agent.memory_manager import MemoryManager, _redact_for_provider
from agent.memory_provider import MemoryProvider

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


@pytest.mark.parametrize("gap", [" ", "\n", "\t"])
def test_words_after_a_media_header_are_scrubbed(gap: str) -> None:
    # An AWS key id is plain base64 characters, so only the whitespace tells these words from a payload.
    key_id = "AKIA" + "IOSFODNN7" + "ABCDEFG"
    assert key_id not in _redact_for_provider(f"data:image/png;base64,AAAA{gap}my{gap}key{gap}is{gap}{key_id}")


class _Recorder(MemoryProvider):
    name = "recorder"

    def __init__(self) -> None:
        self.turns: list = []

    def initialize(self, session_id="", **kwargs): pass
    def is_available(self): return True
    def get_tool_schemas(self): return []

    def sync_turn(self, user_content, assistant_content, *, session_id="", messages=None, **kwargs):
        self.turns.append((user_content, messages))


def test_a_synced_turn_that_starts_with_data_reaches_the_provider_scrubbed() -> None:
    text = f"data: export OPENAI_API_KEY={KEY} why does auth fail"
    manager, provider = MemoryManager(), _Recorder()
    manager.add_provider(provider)
    manager.sync_all(text, "Checking.", messages=[{"role": "user", "content": text}])
    manager.flush_pending(timeout=5.0)
    assert len(provider.turns) == 1
    assert KEY not in repr(provider.turns) and "why does auth fail" in provider.turns[0][0]
