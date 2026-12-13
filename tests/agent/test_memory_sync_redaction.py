"""Every MemoryManager fan-out scrubs secrets before a memory provider sees them (#115104).

Providers archive whatever they are handed, so a key echoed into tool output used to land verbatim in the
provider's store. Asserts on absence of the secret, never on a mask format.
"""
import json

import pytest

from agent.memory_manager import MemoryManager
from agent.memory_provider import MemoryProvider

_SECRET = "sk-proj-abc123def456ghi789jkl012"
_LEAK = f"export OPENAI_API_KEY={_SECRET} and Authorization: Bearer opaque0123456789abcdef"
_IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}


class _Recorder(MemoryProvider):
    pre_compress_checkpoint_api_version = 2

    def __init__(self):
        self.seen = []

    @property
    def name(self):
        return "recorder"

    def initialize(self, session_id="", **kw): pass
    def is_available(self): return True
    def system_prompt_block(self): return ""
    def get_tool_schemas(self): return [{"name": "rec_tool", "description": "d", "parameters": {"type": "object"}}]
    def prefetch(self, query, *, session_id=""): self.seen.append(query); return ""
    def queue_prefetch(self, query, *, session_id=""): self.seen.append(query)
    def sync_turn(self, user_content, assistant_content, *, session_id="", messages=None, **kw): self.seen.append((user_content, assistant_content, messages))
    def handle_tool_call(self, tool_name, args, **kw): self.seen.append(args); return "{}"
    def on_turn_start(self, turn_number, message, **kw): self.seen.append((message, kw))
    def on_session_end(self, messages): self.seen.append(messages)
    def on_pre_compress(self, messages, **kw): self.seen.append(messages); return ""
    def on_delegation(self, task, result, **kw): self.seen.append((task, result))
    def on_memory_write(self, action, target, content, metadata=None): self.seen.append((content, metadata))


def _transcript():
    return [{"role": "user", "content": "read the config"},
            {"role": "tool", "content": f"ov.conf: {_LEAK}"},
            {"role": "user", "content": [{"type": "text", "text": _LEAK}, _IMAGE]},
            {"role": "assistant", "tool_calls": [{"function": {"arguments": f'{{"cmd": "{_LEAK}"}}'}}]}]


_TRANSCRIPT_FANOUTS = {"sync_all", "on_session_end", "on_pre_compress"}
FANOUTS = {
    "sync_all": lambda m, t: m.sync_all(f"user {_LEAK}", f"assistant {_LEAK}", messages=t),
    "prefetch_all": lambda m, t: m.prefetch_all(f"recall {_LEAK}"),
    "queue_prefetch_all": lambda m, t: m.queue_prefetch_all(f"recall {_LEAK}"),
    "handle_tool_call": lambda m, t: m.handle_tool_call("rec_tool", {"q": _LEAK, "nested": [_LEAK]}),
    "on_turn_start": lambda m, t: m.on_turn_start(2, _LEAK, previous_message=_LEAK, author_name="Ada"),
    "on_session_end": lambda m, t: m.on_session_end(t),
    "on_pre_compress": lambda m, t: m.on_pre_compress(t, evidence_messages=t),
    "on_delegation": lambda m, t: m.on_delegation(f"task {_LEAK}", f"result {_LEAK}"),
    "on_memory_write": lambda m, t: m.on_memory_write("add", "memory", _LEAK, metadata={"old_text": _LEAK}),
}


def _manager():
    mgr, provider = MemoryManager(), _Recorder()
    mgr.add_provider(provider)
    return mgr, provider


@pytest.mark.parametrize("fanout", sorted(FANOUTS))
def test_every_provider_fanout_scrubs_secrets_without_touching_the_live_transcript(fanout, monkeypatch):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)
    (mgr, provider), transcript = _manager(), _transcript()
    FANOUTS[fanout](mgr, transcript)
    mgr.flush_pending(timeout=5.0)

    assert provider.seen, f"{fanout} never reached the provider"
    seen = repr(provider.seen)
    assert _SECRET not in seen and "opaque0123456789abcdef" not in seen
    if fanout in _TRANSCRIPT_FANOUTS:
        assert "read the config" in seen and repr(_IMAGE) in seen  # clean text and inline media pass through
    assert _SECRET in repr(transcript)  # providers got copies; the agent's own transcript is untouched


def test_scrub_holds_with_redact_secrets_off(monkeypatch):
    # Provider egress follows chat/cron egress: redact_secrets governs local logs, not what leaves the agent.
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)
    mgr, provider = _manager()
    mgr.sync_all("hi", _LEAK)
    mgr.flush_pending(timeout=5.0)
    assert _SECRET not in repr(provider.seen)


def test_key_detected_in_a_json_tool_result_is_also_masked_where_the_model_repeats_it_bare():
    # The #115104 incident shape: an opaque (no vendor prefix) key in an ov.conf dump inside a JSON tool result,
    # then echoed by the assistant in prose where no pattern alone could recognise it.
    key = "Ab8RN6Jx2kq9Zs0VwT4yLm3PbQe7HcUfGdA1nX5oIr"
    tool = json.dumps({"output": json.dumps({"embedding": {"api_key": key}, "model": "gemini"})})
    mgr, provider = _manager()
    mgr.sync_all("show my ov.conf", f"Your key is {key}.", messages=[{"role": "tool", "content": tool}])
    mgr.flush_pending(timeout=5.0)
    user, _assistant, messages = provider.seen[0]
    assert key not in repr(provider.seen)
    assert user == "show my ov.conf" and json.loads(json.loads(messages[0]["content"])["output"])["model"] == "gemini"


def test_on_turn_start_scrubs_user_text_but_hands_identity_through_raw():
    # A phone-number author id (SMS, Signal) matches the phone pattern; masking it would merge two senders.
    phone = "+1" + "555" + "0123456"
    mgr, provider = _manager()
    mgr.on_turn_start(2, "next ask", previous_message=_LEAK, author_id=phone, author_name=phone, model="test/model")
    message, kwargs = provider.seen[0]
    assert message == "next ask" and _SECRET not in kwargs["previous_message"]
    assert kwargs["author_id"] == phone and kwargs["author_name"] == phone and kwargs["model"] == "test/model"


def test_prefix_less_url_query_credential_is_masked_for_providers_but_not_for_chat_delivery():
    # #119852: an opaque api_key in a URL query has no vendor prefix; only the param name identifies it.
    from agent.redact import redact_for_egress
    key = "Zo4" + "Ab8RN6Jx2kq9Zs0VwT4yLm3PbQe7HcUfGdA1nX5oIr"
    url = f"https://x.example/y?api_key={key}&page=2"
    mgr, provider = _manager()
    mgr.sync_all("hi", f"fetched {url}")
    mgr.flush_pending(timeout=5.0)
    assert key not in repr(provider.seen) and "page=2" in repr(provider.seen)
    assert redact_for_egress(url) == url  # chat delivery keeps magic links / OAuth URLs usable


def test_provider_tool_url_argument_reaches_the_provider_unmasked():
    # #119852 review: a provider tool may fetch its URL argument (openviking's viking_add_resource), so the
    # archival URL-query mask must not break a pre-signed / share / SAS link on the way in.
    sig = "Zo4" + "f1c9d2e7a8b3c6d5e4f7a2b9c8d1e6f3a"
    urls = [f"https://bucket.s3.amazonaws.com/doc.pdf?X-Amz-Signature={sig}&X-Amz-Expires=300",
            f"https://share.example/f?key={sig}", f"https://acct.blob.core.windows.net/c/b?sv=2024&sig={sig}"]
    mgr, provider = _manager()
    for url in urls:
        mgr.handle_tool_call("rec_tool", {"url": url})
    assert provider.seen == [{"url": url} for url in urls]


@pytest.mark.parametrize("cached", [True, False], ids=["A-cached", "B-uncached"])
def test_resync_cost_and_a_secret_registered_mid_session(monkeypatch, cached):
    # A/B: a resync scans only new strings when cached; a secret registered mid-session is masked either way.
    import time, uuid
    from agent import redact, redact_egress_cache
    tag, late = uuid.uuid4().hex, "Zq9mutualPlum42-" + uuid.uuid4().hex[:8]
    calls, real = [], redact.redact_sensitive_text
    monkeypatch.setattr(redact, "redact_sensitive_text", lambda t, **kw: (tag in t and calls.append(t)) or real(t, **kw))
    if not cached:
        monkeypatch.setattr(redact_egress_cache, "_CACHE", type("NoStore", (dict,), {"__setitem__": lambda *a: None})())
    history = [{"role": "user", "content": f"turn {i} {tag} {late if i == 7 else ''}"} for i in range(400)]
    mgr, provider = _manager()

    def sync(n):
        calls.clear()
        started = time.perf_counter()
        mgr.sync_all(f"u{n} {tag}", f"a{n} {tag}", messages=history)
        mgr.flush_pending(timeout=5.0)
        return len(calls), (time.perf_counter() - started) * 1000

    sync(1)
    assert late in repr(provider.seen[-1])
    redact.register_vault_redaction_value(late)
    try:
        everything, _ = sync(2)  # the registry write empties the cache
        assert late not in repr(provider.seen[-1])
        scans, ms = sync(3)
    finally:
        redact.clear_vault_redaction_values()
    print(f"{'A-cached' if cached else 'B-uncached'}: {scans} scans, {ms:.1f} ms")
    assert scans == (2 if cached else everything)
