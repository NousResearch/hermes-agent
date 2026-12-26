"""Reuse stable pattern matches within a search without freezing the masking rules."""

import json

import pytest

from agent import redact
from agent.redaction.derived import DerivedTextCache
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import storage_handle
from tools.session_search_tool import session_search


def _search(db, **kwargs):
    return json.loads(session_search(db=db, persistence=db, **kwargs))


@pytest.fixture
def redacted(monkeypatch):
    """Every text passed to the expensive pattern scan."""
    seen, real = [], redact.redact_credential_shapes

    def spy(text, **kwargs):
        seen.append(text)
        return real(text, **kwargs)

    monkeypatch.setattr(redact, "redact_credential_shapes", spy)
    return seen


def test_match_is_redacted_once_per_search(tmp_path, redacted):
    db = storage_handle(tmp_path)
    seed_session(db, "s_one", "cli")
    body = "needleword " + "plain filler text " * 400
    seed_messages(db, "s_one", {"role": "user", "content": body}, {"role": "assistant", "content": "ok"})
    first = _search(db, query="needleword")
    assert first["results"][0]["snippet"].startswith(">>>needleword<<<")
    assert redacted.count(body) == 1
    assert _search(db, query="needleword") == first
    assert redacted.count(body) == 2  # nothing is kept between searches


def test_neighbouring_matches_redact_shared_rows_once(tmp_path, redacted):
    db = storage_handle(tmp_path)
    seed_session(db, "s_near", "cli")
    bodies = [f"needleword entry {i} " + "filler " * 50 for i in range(8)]
    seed_messages(db, "s_near", *({"role": "user", "content": b} for b in bodies))
    out = _search(db, query="needleword", session_id="s_near", limit=8, detail="full")
    assert len(out["results"]) == 8
    assert [redacted.count(b) for b in bodies] == [1] * 8


def test_similar_messages_keep_their_own_text(tmp_path):
    db = storage_handle(tmp_path)
    seed_session(db, "s_twin", "cli")
    lead = "needleword " + "same opening words " * 30
    token = "ghp_" + "A1b2C3d4E5f6G7h8I9j0" + "K1l2M3n4O5p6Q7r8"
    seed_messages(db, "s_twin", {"role": "user", "content": f"{lead} first ending"},
                  {"role": "user", "content": f"{lead} token {token} second ending"},
                  {"role": "user", "content": f"\x1b[1m{lead}\x1b[0m third ending"})
    out = _search(db, query="needleword", session_id="s_twin", limit=3, detail="full")
    for hit in out["results"]:
        endings = [next(e for e in ("first", "second", "third") if f"{e} ending" in m["content"]) for m in hit["messages"]]
        assert endings == ["first", "second", "third"]
    assert token not in json.dumps(out)

@pytest.mark.parametrize("session", [None, "s_change"])
@pytest.mark.parametrize("registry", ["vault", "source", "plugin"])
@pytest.mark.parametrize("adding", [True, False])
def test_masking_refresh_between_snippet_and_message(tmp_path, monkeypatch, session, registry, adding):
    from agent.redact_secret_sources import publish_secret_source_values
    from hermes_constants import get_hermes_home
    from tools import session_search_tool as search

    sample = "samplebird-abcdefghijklmnopqrstuvw"
    db = storage_handle(tmp_path)
    seed_session(db, "s_change", "cli")
    seed_messages(db, "s_change", {"role": "user", "content": "needleword " + sample})

    def set_rule(enabled):
        if registry == "source":
            publish_secret_source_values(get_hermes_home(), {"PASSWORD": sample} if enabled else {}, origin="test")
        elif registry == "vault":
            if enabled:
                redact.register_vault_redaction_value(sample)
            else:
                redact.clear_vault_redaction_values()
        elif enabled:
            assert redact.register_redaction_patterns([r"samplebird-[a-z]{20,}"]) == 1
        else:
            redact._reset_plugin_redaction_patterns()

    snippet = search._derived_snippet

    def refresh(*args, **kwargs):
        result = snippet(*args, **kwargs)
        set_rule(adding)
        return result

    monkeypatch.setattr(search, "_derived_snippet", refresh)
    try:
        set_rule(not adding)
        hit = _search(db, query="needleword", session_id=session, detail="full")["results"][0]
        assert (sample in hit["snippet"]) == adding
        assert (sample in hit["messages"][0]["content"]) != adding
    finally:
        set_rule(False)


def test_large_and_distinct_messages_cannot_exhaust_memory(redacted):
    mask = DerivedTextCache()
    large = "z" * 1_000_001
    for _ in range(2):
        assert mask(large) == large
    assert redacted.count(large) == 2
    for i in range(12):
        mask(str(i) + "z" * 100_000)
    assert sum(len(k) + (0 if k is v else len(v)) for k, v in mask._entries.items()) <= 1_000_000
