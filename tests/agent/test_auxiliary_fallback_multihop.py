"""Auxiliary ``provider: auto`` fallback walk is multi-hop (#106367).

When a ``fallback_providers`` candidate itself fails with a quota/rate-limit/payment/capacity
error, the walk must advance to the next configured entry instead of letting the candidate's
exception escape after a single hop. Every lane is attempted at most once; when the whole chain
is exhausted the primary (narrowed) error still surfaces as a controlled failure. Sync and async
share the walk. A quarantined candidate is hidden for a TTL that matches its failure class: seconds
for a transient 429 / dropped connection, the long payment hold only for depleted credit.
"""
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent import auxiliary_client as ac
from agent.auxiliary_client import async_call_llm, call_llm


@pytest.fixture(autouse=True)
def _fresh_unhealthy_cache():
    ac._reset_aux_unhealthy_cache()
    yield
    ac._reset_aux_unhealthy_cache()


def _quota_429(lane: str) -> Exception:
    exc = Exception(
        f"Error code: 429 - {{'error': {{'message': 'Weekly usage limit reached', "
        f"'type': 'usage_limit_reached', 'code': 'rate_limit_exceeded', 'lane': '{lane}'}}}}"
    )
    exc.status_code = 429
    return exc


def _plain_429(lane: str) -> Exception:
    exc = Exception(f"Error code: 429 - {{'error': {{'message': 'Rate limit exceeded, retry in 20s', 'lane': '{lane}'}}}}")
    exc.status_code = 429
    return exc


def _payment_402(lane: str) -> Exception:
    exc = Exception(f"Error code: 402 - {{'error': {{'message': 'Insufficient credits', 'lane': '{lane}'}}}}")
    exc.status_code = 402
    return exc


def _quarantine_remaining(base_url: str, model: str = "") -> float:
    key = ac._unhealthy_cache_key("custom", base_url, model or None)
    return ac._aux_unhealthy_until[key] - time.time()


def _client(base_url: str, create):
    client = MagicMock()
    client.base_url = base_url
    client.chat.completions.create = create
    return client


def _ok_response(text: str):
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = text
    resp.choices[0].message.tool_calls = None
    return resp


def _walk_patches(primary, main_chain_selections):
    """``provider: auto`` primary; per-task chain empty; main ``fallback_providers`` hands out the
    given (client, model, label) tuples in order and then reports exhaustion; discovery is empty."""
    return (
        patch("agent.auxiliary_client._resolve_task_provider_model",
              return_value=("auto", None, None, None, None)),
        patch("agent.auxiliary_client._get_cached_client", return_value=(primary, "modelA")),
        patch("agent.auxiliary_client._try_configured_fallback_chain", return_value=(None, None, "")),
        patch("agent.auxiliary_client._try_main_fallback_chain",
              side_effect=list(main_chain_selections) + [(None, None, "")]),
        patch("agent.auxiliary_client._try_payment_fallback", return_value=(None, None, "")),
    )


def test_sync_walk_advances_past_quota_limited_candidate_to_next_configured_entry():
    """T3: primary 429 → fallback_providers[0] 429 → fallback_providers[1] serves."""
    primary = _client("http://127.0.0.1:1/v1", MagicMock(side_effect=_quota_429("A")))
    lane_b = _client("http://127.0.0.1:2/v1", MagicMock(side_effect=_quota_429("B")))
    lane_c = _client("http://127.0.0.1:3/v1", MagicMock(return_value=_ok_response("OK")))

    patches = _walk_patches(primary, [(lane_b, "modelB", "custom"), (lane_c, "modelC", "custom")])
    with patches[0], patches[1], patches[2], patches[3], patches[4]:
        result = call_llm(task="title_generation", messages=[{"role": "user", "content": "Reply OK"}])

    assert result.choices[0].message.content == "OK"
    assert lane_b.chat.completions.create.call_count == 1
    assert lane_c.chat.completions.create.call_count == 1
    # The quota-limited candidate is really quarantined (per endpoint) so the ordered re-walk skips it.
    assert ac._is_provider_unhealthy("custom", "http://127.0.0.1:2/v1")
    assert not ac._is_provider_unhealthy("custom", "http://127.0.0.1:3/v1")


@pytest.mark.asyncio
async def test_async_walk_exhausts_every_configured_lane_once_then_raises_primary_error():
    """T4: primary 429 → fallback[0] 429 → fallback[1] 429 → controlled exhaustion; each lane once;
    the primary's own error is what surfaces."""
    primary = _client("http://127.0.0.1:1/v1", AsyncMock(side_effect=_quota_429("A")))
    lane_b = _client("http://127.0.0.1:2/v1", AsyncMock(side_effect=_quota_429("B")))
    lane_c = _client("http://127.0.0.1:3/v1", AsyncMock(side_effect=_quota_429("C")))

    patches = _walk_patches(primary, [(lane_b, "modelB", "custom"), (lane_c, "modelC", "custom")])
    with patches[0], patches[1], patches[2], patches[3] as main_chain, patches[4] as discovery, \
            patch("agent.auxiliary_client._to_async_client", side_effect=lambda c, m, **kw: (c, m)):
        with pytest.raises(Exception, match="'lane': 'A'"):
            await async_call_llm(task="compression", messages=[{"role": "user", "content": "summarize"}])

    assert lane_b.chat.completions.create.call_count == 1
    assert lane_c.chat.completions.create.call_count == 1
    # Walk stopped once the configured chain reported exhaustion — no lane was re-tried.
    assert main_chain.call_count == 3
    # Exhaustion is controlled: discovery was consulted and found nothing, no fourth lane appended.
    assert discovery.call_count >= 1


def test_rate_limited_model_does_not_hide_its_sibling_on_the_same_router_endpoint():
    """A 429 on one model of a multi-model ``custom`` router quarantines that model, not the
    endpoint: the next ``fallback_chain`` entry, a healthy sibling on the same ``base_url``, serves."""
    endpoint = "http://127.0.0.1:9/v1"
    chain = [
        {"provider": "custom", "base_url": endpoint, "model": "modelB"},
        {"provider": "custom", "base_url": endpoint, "model": "modelC"},
    ]

    def create(**kwargs):
        if kwargs.get("model") == "modelB":
            raise _plain_429("B")
        return _ok_response("OK")

    shared_lane = _client(endpoint, MagicMock(side_effect=create))
    primary = _client("http://127.0.0.1:1/v1", MagicMock(side_effect=_quota_429("A")))

    with patch("agent.auxiliary_client._resolve_task_provider_model",
               return_value=("auto", None, None, None, None)), \
            patch("agent.auxiliary_client._get_cached_client", return_value=(primary, "modelA")), \
            patch("agent.auxiliary_client._get_auxiliary_task_config",
                  return_value={"fallback_chain": chain}), \
            patch("agent.auxiliary_client._resolve_fallback_entry",
                  side_effect=lambda entry: (shared_lane, entry["model"])), \
            patch("agent.auxiliary_client._try_main_fallback_chain", return_value=(None, None, "")), \
            patch("agent.auxiliary_client._try_payment_fallback", return_value=(None, None, "")):
        result = call_llm(task="title_generation", messages=[{"role": "user", "content": "Reply OK"}])

    assert result.choices[0].message.content == "OK"
    assert ac._is_provider_unhealthy("custom", endpoint, "modelB")
    assert not ac._is_provider_unhealthy("custom", endpoint, "modelC")


def test_a_rate_limited_plain_provider_still_hides_the_whole_endpoint():
    """No custom ``base_url``: a 429 is the account's limit, so every model of that provider is
    skipped exactly as before the per-model scoping."""
    ac._quarantine_fallback_candidate(
        "title_generation", "fallback_chain[0](openai)", "openai", _plain_429("A"),
        reason="rate limit", model="gpt-5-mini")

    assert ac._is_provider_unhealthy("openai")
    assert ac._is_provider_unhealthy("openai", None, "another-model")


@pytest.mark.parametrize(("reason", "model", "endpoint_wide"), [
    (None, "modelB", True),                                   # dead credential: the token is the unit
    ("auth error", "modelB", True),
    ("payment error", "modelB", True),                        # depleted credit belongs to the account
    ("rate limit", "modelB", False),                          # a router limit names one deployment
    ("model not found", "modelB", False),
    ("model incompatible with route", "modelB", False),
    ("server error", "modelB", False),
    ("rate limit", "", True),                                 # no model known: the endpoint is all we have
])
def test_quarantine_scope_follows_the_reason_on_a_custom_endpoint(reason, model, endpoint_wide):
    """One contract for the whole table: which reasons may hide siblings on a multi-model router."""
    endpoint = "http://127.0.0.1:7/v1"

    ac._quarantine_fallback_candidate(
        "title_generation", "fallback_chain[0](custom)", "custom", _plain_429("A"),
        base_url=endpoint, reason=reason, model=model)

    assert ac._is_provider_unhealthy("custom", endpoint, model or None)
    assert ac._is_provider_unhealthy("custom", endpoint) is endpoint_wide
    assert ac._is_provider_unhealthy("custom", endpoint, "another-model") is endpoint_wide


def test_candidate_quarantine_ttl_is_short_for_transient_429_and_long_for_payment(caplog):
    """A per-minute 429 on a candidate hides the lane for seconds, not the 10-minute payment hold,
    and the warning names the real class; a 402 candidate still gets the long hold."""
    caplog.set_level("WARNING", logger="agent.auxiliary_client")
    primary = _client("http://127.0.0.1:1/v1", MagicMock(side_effect=_plain_429("A")))
    lane_b = _client("http://127.0.0.1:2/v1", MagicMock(side_effect=_plain_429("B")))
    lane_c = _client("http://127.0.0.1:3/v1", MagicMock(side_effect=_payment_402("C")))
    lane_d = _client("http://127.0.0.1:4/v1", MagicMock(return_value=_ok_response("OK")))

    patches = _walk_patches(
        primary, [(lane_b, "modelB", "custom"), (lane_c, "modelC", "custom"), (lane_d, "modelD", "custom")])
    with patches[0], patches[1], patches[2], patches[3], patches[4]:
        result = call_llm(task="title_generation", messages=[{"role": "user", "content": "Reply OK"}])

    assert result.choices[0].message.content == "OK"
    # The rate-limited model is hidden for seconds; its siblings on that endpoint are not.
    assert 0 < _quarantine_remaining("http://127.0.0.1:2/v1", "modelB") <= 60
    assert not ac._is_provider_unhealthy("custom", "http://127.0.0.1:2/v1", "modelC")
    # Depleted credit belongs to the account: the whole endpoint takes the long hold.
    assert _quarantine_remaining("http://127.0.0.1:3/v1") > 60
    marks = [r.getMessage() for r in caplog.records if "marking local/custom" in r.getMessage()]
    rate_marks = [m for m in marks if "rate limit" in m]
    assert rate_marks and "model modelB" in rate_marks[0] and "for 60s" in rate_marks[0]
    assert any("payment error" in m and "for 600s" in m for m in marks)