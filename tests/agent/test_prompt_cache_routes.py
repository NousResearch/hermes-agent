"""Hermes learns how each route really caches, from the usage it already receives (no probes).

Invariants: (a) never read back after two attempts -> no-cache: no keep-alives, and an explicit route
stops sending markers; (b) two hits that re-wrote the prefix -> no keep-alives; (c) two early misses ->
keep-alives on the learned lifetime (never past the tier), or none when that is under a minute; (d) an
automatic cache that dies early while the explicit one reads -> prefer markers; (e) a read that found only
the stable system + tools prefix (other chats keep it warm after this chat's own part expired) is neither
a hit nor a miss at its gap, so it never blocks a shorter learned lifetime (regression for #173806); a chat
whose own part is under ~5% of what its previous request cached cannot be told from that and stays a hit.
One stray miss never downgrades; facts expire after seven days; each profile learns on its own."""

import itertools
from types import SimpleNamespace

import pytest

import agent.prompt_cache_routes as routes
from agent.prompt_cache_lifecycle import learned_window

_NOUS = "https://inference-api.nousresearch.com/v1"
_T0 = 1_000_000.0


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "a"))
    return tmp_path


_SESSIONS = itertools.count()


def _obs(model, *, explicit=True, read=0, write=0, gap=10.0, tier=3600.0, at=_T0, replay=False, session=None,
         prefix=None, prev=None):
    """One response's usage; each sample comes from its own chat unless ``session`` names one. ``prefix`` is
    the request's stable-prefix estimate, ``prev`` what the previous touch cached (None: unknown)."""
    routes.observe(provider="nous", base_url=_NOUS, model=model, explicit=explicit, read=read, write=write,
                   gap_s=gap, tier_s=tier, now=at, replay=replay, session_id=session or f"chat-{next(_SESSIONS)}",
                   prefix_tokens=prefix, previous_cached=prev)


def _implicit(model):
    return routes._entry(routes.route_key("nous", _NOUS, model, False), _T0)


def _agent(model):
    return SimpleNamespace(provider="nous", base_url=_NOUS, model=model)


def test_a_a_route_that_never_reads_back_is_learned_no_cache_and_loses_its_markers(home, monkeypatch):
    monkeypatch.setattr(routes.time, "time", lambda: _T0)
    _obs("openai/gpt-5.6-luna", write=6013)  # write, read back 2 s later: wrote again
    assert routes.rule_for("nous", _NOUS, "openai/gpt-5.6-luna", True) is None  # one sample decides nothing
    _obs("openai/gpt-5.6-luna", write=6013)
    assert routes.rule_for("nous", _NOUS, "openai/gpt-5.6-luna", True) == "no-cache"
    assert learned_window(_agent("openai/gpt-5.6-luna"), (_T0 + 3600, 3600.0), True) == (None, "no-cache")
    assert routes.marker_preference("nous", _NOUS, "openai/gpt-5.6-luna") is False
    # its requests now go without markers; that automatic cache is not warmed until it reads back
    assert learned_window(_agent("openai/gpt-5.6-luna"), (_T0 + 1800, 1800.0), False) == (None, "no-cache")
    assert (home / "a" / "cache" / "prompt_cache_routes.json").is_file()
    _obs("openai/gpt-5.6-luna", explicit=False, read=6000, tier=1800)  # ...until it reads back
    assert learned_window(_agent("openai/gpt-5.6-luna"), (_T0 + 1800, 1800.0), False) == ((_T0 + 1800, 1800.0), None)


def test_b_a_route_that_rewrites_on_every_hit_gets_no_keep_alives(home, monkeypatch):
    monkeypatch.setattr(routes.time, "time", lambda: _T0)
    for _ in range(2):  # ordinary tool rounds that read the prefix and appended as much: proves nothing
        _obs("openai/gpt-6", read=8582, write=8582)
    assert routes.rule_for("nous", _NOUS, "openai/gpt-6", True) is None
    for _ in range(2):  # keep-alives re-sent the prefix unchanged and it was written again
        _obs("google/gemini-3.5-flash", read=8582, write=8582, replay=True)
    assert learned_window(_agent("google/gemini-3.5-flash"), (_T0 + 3600, 3600.0), True) == (None, "write-on-hit")
    _obs("qwen/qwen3.7-max", read=30_597, write=14)  # a normal hit writes only the new tail
    _obs("qwen/qwen3.7-max", read=30_597, write=14)
    assert routes.rule_for("nous", _NOUS, "qwen/qwen3.7-max", True) is None


def test_c_two_early_misses_move_keep_alives_onto_the_learned_lifetime(home, monkeypatch):
    monkeypatch.setattr(routes.time, "time", lambda: _T0)
    _obs("qwen/qwen3.7-max", explicit=False, read=28_800, gap=2, tier=1800)
    _obs("qwen/qwen3.7-max", explicit=False, write=0, gap=240, tier=1800)
    _obs("qwen/qwen3.7-max", explicit=False, write=0, gap=300, tier=1800)
    deadline = _T0 + 1800
    window, rule = learned_window(_agent("qwen/qwen3.7-max"), (deadline, 1800.0), False)
    assert rule == "lifetime:240" and window == (deadline - 1560, 240.0)  # fires at 5/6 of 240 s, not 25 min

    _obs("qwen/qwen3.5-397b", explicit=False, read=20_000, gap=2, tier=1800)
    for gap in (40, 45):  # a lifetime whose keep-alive would be due in under a minute is not warmed
        _obs("qwen/qwen3.5-397b", explicit=False, write=0, gap=gap, tier=1800)
    assert learned_window(_agent("qwen/qwen3.5-397b"), (deadline, 1800.0), False) == (None, "short-lived")


def test_d_an_early_dying_automatic_cache_with_a_reading_explicit_one_prefers_markers(home, monkeypatch):
    monkeypatch.setattr(routes.time, "time", lambda: _T0)
    for gap in (240, 260):
        _obs("qwen/qwen3.7-plus", explicit=False, gap=gap, tier=1800)
    assert routes.marker_preference("nous", _NOUS, "qwen/qwen3.7-plus") is None  # explicit not proven yet
    _obs("qwen/qwen3.7-plus", explicit=True, read=8785, write=14, gap=780)
    assert routes.marker_preference("nous", _NOUS, "qwen/qwen3.7-plus") is True


def test_a_single_miss_never_downgrades_a_route(home, monkeypatch):
    monkeypatch.setattr(routes.time, "time", lambda: _T0)
    _obs("qwen/qwen3.7-plus", read=8585, gap=2)
    _obs("qwen/qwen3.7-plus", write=8585, gap=2)  # one stray miss at 2 s (routing)
    _obs("qwen/qwen3.7-plus", read=8585, gap=200)
    assert routes.rule_for("nous", _NOUS, "qwen/qwen3.7-plus", True, tier_s=3600) is None
    assert learned_window(_agent("qwen/qwen3.7-plus"), (_T0 + 3600, 3600.0), True) == ((_T0 + 3600, 3600.0), None)


def test_a_two_session_rule_survives_one_session_that_keeps_missing(home, monkeypatch):
    """A full sample list drops the oldest sample of a session that has another one: a chat that keeps
    missing cannot push out the second session's only sample (the rule would vanish with no evidence)."""
    monkeypatch.setattr(routes.time, "time", lambda: _T0)
    for session in ["s1", *["s2"] * (routes._GAPS_KEPT + 4)]:
        _obs("openai/gpt-5.6-luna", write=6013, session=session)
    assert routes.rule_for("nous", _NOUS, "openai/gpt-5.6-luna", True) == "no-cache"
    for i in range(routes._GAPS_KEPT + 3):  # all sessions unique: still the oldest goes
        _obs("openai/gpt-6", write=6013, session=f"c{i}")
    entry = routes._entry(routes.route_key("nous", _NOUS, "openai/gpt-6", True), _T0)
    assert entry["miss_gaps_sessions"] == [f"c{i}" for i in range(3, routes._GAPS_KEPT + 3)]


def test_learned_facts_expire_after_seven_days(home, monkeypatch):
    for _ in range(2):
        _obs("openai/gpt-5.6-luna", write=6013)
    monkeypatch.setattr(routes.time, "time", lambda: _T0 + routes.EXPIRY_SECONDS - 1)
    assert routes.rule_for("nous", _NOUS, "openai/gpt-5.6-luna", True) == "no-cache"
    monkeypatch.setattr(routes.time, "time", lambda: _T0 + routes.EXPIRY_SECONDS + 1)
    assert routes.rule_for("nous", _NOUS, "openai/gpt-5.6-luna", True) is None


def test_each_profile_learns_on_its_own(home, monkeypatch):
    monkeypatch.setattr(routes.time, "time", lambda: _T0)
    for _ in range(2):
        _obs("openai/gpt-5.6-luna", write=6013)
    assert routes.rule_for("nous", _NOUS, "openai/gpt-5.6-luna", True) == "no-cache"
    monkeypatch.setenv("HERMES_HOME", str(home / "b"))  # another profile, same process
    assert routes.rule_for("nous", _NOUS, "openai/gpt-5.6-luna", True) is None
    assert not (home / "b" / "cache" / "prompt_cache_routes.json").exists()


def test_the_clock_feeds_the_store_from_real_responses(home, monkeypatch):
    """Real loop responses on a never-reading explicit route in two chats: the clock folds each and the
    store learns from each chat's second (the first is a write with nothing before it)."""
    from agent.prompt_cache_clock import record_cache_response
    from agent.usage_pricing import CanonicalUsage

    agent = SimpleNamespace(provider="nous", base_url=_NOUS, model="openai/gpt-5.6-luna", api_mode="chat_completions",
                            session_id="s", _session_db=None, _prompt_cache_clock_restored=True,
                            context_compressor=SimpleNamespace(compression_count=0))
    for session in ("s1", "s2"):  # two chats, each a write then a miss
        agent.session_id, agent._prompt_cache_clock = session, None
        for at in (_T0, _T0 + 5):
            agent._prompt_cache_attempt = {"sent_at": at, "marker_ttl": "1h"}
            record_cache_response(agent, CanonicalUsage(input_tokens=3, cache_write_tokens=6013), model=agent.model,
                                  provider="nous", base_url=_NOUS, api_mode="chat_completions")
    monkeypatch.setattr(routes.time, "time", lambda: _T0 + 20)
    assert routes.rule_for("nous", _NOUS, "openai/gpt-5.6-luna", True) == "no-cache"


# The #173806 chat: a ~30K shared system + tools prefix and ~3K of its own history, so its previous
# request cached ~33K; resumed 55,234.8 s later it read only the 30,208 other chats kept warm.
_PREFIX, _PREV, _SHARED_READ, _PAUSE = 30_000, 33_000, 30_208, 55_234.8


def test_e_a_prefix_only_read_is_neither_a_hit_nor_a_miss_at_its_gap(home, monkeypatch):
    monkeypatch.setattr(routes.time, "time", lambda: _T0)
    _obs("qwen/qwen3.7-max", explicit=False, read=32_900, gap=2, tier=1800, prefix=_PREFIX, prev=_PREV)
    _obs("qwen/qwen3.7-max", explicit=False, read=_SHARED_READ, write=2_800, gap=1200, tier=1800,
         prefix=_PREFIX, prev=_PREV)  # the chat's own part expired; the shared prefix was still warm
    entry = _implicit("qwen/qwen3.7-max")
    assert entry["longest_hit"] == 2.0 and entry["hit_gaps"] == [2.0]
    assert 1200 not in entry.get("miss_gaps", []) and not entry.get("attempts")
    assert entry["reads"] == 2  # still a read: the route does cache, so it is never no-cache


@pytest.mark.parametrize("read, prev, prefix", [
    (85_000, 90_000, _PREFIX),  # far past the prefix
    (30_500, 30_500, _PREFIX),  # short chats: within the estimate's allowance, but all the previous cached
    (30_400, 30_500, _PREFIX),
    (24_000, 24_000, 20_000),
])
def test_e_a_read_past_the_prefix_or_of_most_of_the_previous_touch_is_a_hit(home, monkeypatch, read, prev, prefix):
    monkeypatch.setattr(routes.time, "time", lambda: _T0)
    _obs("qwen/qwen3.7-max", explicit=False, read=read, gap=1200, tier=1800, prefix=prefix, prev=prev)
    assert _implicit("qwen/qwen3.7-max")["longest_hit"] == 1200.0


def test_e_a_chat_whose_own_part_is_under_the_share_still_counts_as_a_hit(home, monkeypatch):
    """The known limit: ~800 tokens of its own on a 30K prefix (under 5% of the 31K cached) cannot be told
    from a read of the shared prefix alone, so the read stays a hit."""
    monkeypatch.setattr(routes.time, "time", lambda: _T0)
    _obs("qwen/qwen3.7-max", explicit=False, read=_SHARED_READ, gap=1200, tier=1800, prefix=_PREFIX, prev=31_000)
    assert _implicit("qwen/qwen3.7-max")["longest_hit"] == 1200.0


def test_e_a_zero_read_is_still_a_miss_with_the_prefix_known(home, monkeypatch):
    monkeypatch.setattr(routes.time, "time", lambda: _T0)
    _obs("qwen/qwen3.7-max", explicit=False, write=_PREV, gap=240, tier=1800, prefix=_PREFIX, prev=_PREV)
    entry = _implicit("qwen/qwen3.7-max")
    assert entry["attempts"] == 1 and entry["miss_gaps"] == [240.0] and not entry.get("reads")


@pytest.mark.parametrize("prefix, prev", [(None, _PREV), (_PREFIX, None), (None, None)])
def test_e_without_both_sizes_any_read_is_a_hit_as_before(home, monkeypatch, prefix, prev):
    monkeypatch.setattr(routes.time, "time", lambda: _T0)
    _obs("qwen/qwen3.7-max", explicit=False, read=_SHARED_READ, gap=1200, tier=1800, prefix=prefix, prev=prev)
    assert _implicit("qwen/qwen3.7-max")["longest_hit"] == 1200.0


@pytest.mark.parametrize("prefix", [_PREFIX, 25_000])  # the estimate, and one that undercounts it
def test_e_a_route_resumed_after_a_pause_still_learns_a_shorter_lifetime(home, monkeypatch, prefix):
    """#173806: one chat resumed after a long pause read only the shared prefix; two other chats then
    missed at 240 s and 300 s. That read must not stand as the route's longest hit."""
    monkeypatch.setattr(routes.time, "time", lambda: _T0)
    _obs("qwen/qwen3.7-max", explicit=False, read=_SHARED_READ, write=2_800, gap=_PAUSE, tier=1800,
         prefix=prefix, prev=_PREV)
    for gap in (240, 300):
        _obs("qwen/qwen3.7-max", explicit=False, write=_PREV, gap=gap, tier=1800, prefix=prefix, prev=_PREV)
    assert routes.rule_for("nous", _NOUS, "qwen/qwen3.7-max", False, tier_s=1800) == "lifetime:240"


def _claude_agent():
    return SimpleNamespace(provider="nous", base_url=_NOUS, model="anthropic/claude-sonnet-5.5",
                           api_mode="anthropic_messages", session_id="s1", _session_db=None,
                           _prompt_cache_clock=None, _prompt_cache_clock_restored=True,
                           context_compressor=SimpleNamespace(compression_count=0))


def _loop_replies(agent, system_chars, replies):
    """Real loop responses through ``attempt_facts`` and ``record_cache_response``: ``replies`` are
    ``(seconds after _T0, cache read, cache write)``. Returns the route's store entry."""
    from agent.prompt_cache_clock import attempt_facts, record_cache_response
    from agent.usage_pricing import CanonicalUsage

    system = [{"type": "text", "text": "x" * system_chars, "cache_control": {"type": "ephemeral", "ttl": "1h"}}]
    payload = {"system": system, "messages": [{"role": "user", "content": "hi"}]}
    for after, read, write in replies:
        agent._prompt_cache_attempt = dict(attempt_facts(payload) or {}, sent_at=_T0 + after)
        record_cache_response(agent, CanonicalUsage(input_tokens=3, cache_read_tokens=read, cache_write_tokens=write),
                              model=agent.model, provider="nous", base_url=_NOUS, api_mode="anthropic_messages")
    return routes._entry(routes.route_key("nous", _NOUS, agent.model, True), _T0 + replies[-1][0])


def test_the_clock_tells_a_prefix_only_read_from_a_hit(home, monkeypatch):
    """The attempt carries the payload's stable-prefix size and the clock passes what the previous touch
    cached, so the #173806 chat's prefix-only read leaves the longest hit alone."""
    entry = _loop_replies(_claude_agent(), 120_000, [(0, 0, _PREV), (_PAUSE, _SHARED_READ, 2_800)])
    assert entry["reads"] == 1 and "longest_hit" not in entry and not entry.get("hit_gaps")


def test_the_clock_counts_a_rewritten_read_once_in_what_was_cached(home, monkeypatch):
    """A route that re-writes what it reads (8,582 read and 8,582 written) cached 8,582, not twice that:
    its next full read is a hit."""
    entry = _loop_replies(_claude_agent(), 32_000, [(0, 0, 8_582), (5, 8_582, 8_582), (600, 8_582, 8_582)])
    assert entry["longest_hit"] == 595.0  # since the 5 s reply
