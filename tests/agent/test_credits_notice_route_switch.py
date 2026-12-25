"""A Nous credits line belongs to the Nous route: a ``/model`` switch off Nous clears it (in place, or through the
agent the switch rebuilt), a switch between Nous models keeps it."""

import time
from unittest.mock import MagicMock, patch

import pytest

from agent.credits_tracker import CreditsState
from agent.usage_gauges import SCOPE_ALL, WindowGauge
from tests.agent.test_primary_runtime_restore import _make_agent

NOUS_URL = "https://inference-api.nousresearch.com/v1"


@pytest.fixture
def depleted_nous_agent():
    agent = _make_agent(provider="nous", base_url=NOUS_URL)
    shown, cleared = [], []
    agent.notice_callback, agent.notice_clear_callback = shown.append, cleared.append
    agent._credits_notices_enabled_cache = True
    agent._credits_state = CreditsState(version=1, paid_access=False, captured_at=time.time(), from_header=True)
    with patch("agent.credits_tracker.is_free_tier_model", return_value=False), \
            patch("agent.credits_tracker.rewarm_pricing_before_depleted_notice", return_value=False):
        agent._emit_credits_notices()
        assert [n.key for n in shown] == ["credits.depleted"]
        yield agent, shown, cleared


def _switch(agent, model, provider, base_url):
    with patch("agent.model_metadata.get_model_context_length", return_value=131_072), \
            patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):
        agent.switch_model(model, provider, api_key="sk-x", base_url=base_url)


def test_switch_off_nous_clears_the_credits_line_and_forgets_the_account_state(depleted_nous_agent):
    agent, shown, cleared = depleted_nous_agent
    _switch(agent, "other-model", "custom", "https://other.example/v1")
    assert cleared == ["credits.depleted"]
    assert agent.get_credits_state() is None
    agent._emit_credits_notices()  # the next turn on the new route has nothing to show
    assert [n.key for n in shown] == ["credits.depleted"]


def test_the_off_route_clear_is_scoped_to_the_session_that_left_nous(depleted_nous_agent):
    """Another session of the same viewer may still be on Nous and still need the line: the clear says it is this
    session's (a one-argument callback still gets the plain clear: the test above)."""
    agent, _shown, plain = depleted_nous_agent
    scoped = []
    agent.notice_clear_callback = lambda key, scope=None: scoped.append((key, scope))
    _switch(agent, "other-model", "custom", "https://other.example/v1")
    assert scoped == [("credits.depleted", "session")] and plain == []


def test_switch_between_nous_models_keeps_the_credits_line(depleted_nous_agent):
    agent, _shown, cleared = depleted_nous_agent
    _switch(agent, "Hermes-4-405B", "nous", NOUS_URL)
    assert cleared == [] and agent.get_credits_state().depleted


def test_an_agent_rebuilt_off_nous_clears_the_line_its_predecessor_showed():
    """The gateway retires the agent on ``/model``; the viewer still shows the old agent's line until the new
    agent's first turn clears it."""
    from agent.credits_tracker import seed_credits_at_session_start
    with patch("agent.credits_tracker.is_free_tier_model", return_value=False), \
            patch("agent.credits_tracker.rewarm_pricing_before_depleted_notice", return_value=False):
        retired = _make_agent(provider="nous", base_url=NOUS_URL)
        retired.notice_callback, retired.notice_clear_callback = (lambda _n: None), (lambda _k: None)
        retired._credits_notices_enabled_cache = True
        retired._credits_state = CreditsState(version=1, paid_access=False, captured_at=time.time(), from_header=True)
        retired._emit_credits_notices()
    agent = _make_agent(provider="custom", base_url="https://other.example/v1")
    agent.session_id = retired.session_id
    cleared = []
    agent.notice_callback, agent.notice_clear_callback = (lambda _n: None), cleared.append
    seed_credits_at_session_start(agent)
    seed_credits_at_session_start(agent)  # every turn calls it; the clear goes out once
    assert cleared == ["credits.depleted"]


def test_a_line_survives_a_rebuilt_nous_agent_that_does_not_reshow_it():
    """Nous agent A shows the line; rebuilt Nous agent B (fresh latch) re-evaluates without re-showing it; agent C
    off Nous still clears it, because only an explicit clear forgets a shown line."""
    from agent.credits_tracker import seed_credits_at_session_start
    depleted = CreditsState(version=1, paid_access=False, captured_at=time.time(), from_header=True)
    with patch("agent.credits_tracker.rewarm_pricing_before_depleted_notice", return_value=False):
        sid = None
        for free in (False, True):  # A: paid model shows it; B: a free model, so the policy stays silent
            with patch("agent.credits_tracker.is_free_tier_model", return_value=free):
                nous = _make_agent(provider="nous", base_url=NOUS_URL)
                nous.session_id = sid = sid or nous.session_id
                nous.notice_callback, nous.notice_clear_callback = (lambda _n: None), (lambda _k: None)
                nous._credits_notices_enabled_cache = True
                nous._credits_state = depleted
                nous._emit_credits_notices()
    off = _make_agent(provider="custom", base_url="https://other.example/v1")
    off.session_id = sid
    cleared = []
    off.notice_callback, off.notice_clear_callback = (lambda _n: None), cleared.append
    seed_credits_at_session_start(off)
    assert cleared == ["credits.depleted"]


@pytest.mark.parametrize("usage_window", [False, True])
def test_rebuilt_grant_agent_clears_depleted_once_after_top_up(depleted_nous_agent, usage_window):
    """The viewer outlives the agent. A top-up on the same session ends the account-wide warning."""
    retired, _, _ = depleted_nous_agent
    agent = _make_agent(provider="nous", base_url=NOUS_URL)
    agent._credits_notices_enabled_cache = True
    now = time.time()
    agent._credits_state = CreditsState(
        version=1, paid_access=True, captured_at=now, from_header=True,
        denominator_kind="usage_window" if usage_window else "subscription_cap",
        gauges=(WindowGauge("day", SCOPE_ALL, "Today", 1200, int(now * 1000) + 3600000),) if usage_window else (),
    )
    shown, cleared = _recording(agent)
    agent.session_id = retired.session_id + "-other"
    agent._emit_credits_notices()
    assert not shown and not cleared

    agent.session_id = retired.session_id
    agent._emit_credits_notices()
    agent._emit_credits_notices()
    assert cleared == [("credits.depleted", "account")]
    assert [n.key for n in shown] == ["credits.restored"]


def test_a_replaced_line_is_still_remembered_as_shown():
    """A band change clears and re-shows ``credits.usage`` in one pass; the viewer still shows it afterwards."""
    from agent.credits_tracker import forget_session_notices, remember_shown_notices
    remember_shown_notices("sid-replace", ["credits.usage"], [])
    remember_shown_notices("sid-replace", ["credits.usage"], ["credits.usage"])
    assert forget_session_notices("sid-replace") == {"credits.usage"}


# ── what a clear ended (NotificationClearPayload.scope) ─────────────────────────────────────────────────────


def _recording(agent):
    shown, cleared = [], []
    agent.notice_callback = shown.append
    agent.notice_clear_callback = lambda key, scope=None: cleared.append((key, scope))
    return shown, cleared


def test_a_free_model_hides_depleted_for_this_session_only_and_recovery_ends_it_for_the_account(depleted_nous_agent):
    """A free Nous model lifts the depleted line here, but another session on a paid model still needs it; a
    paid-access flip back is the account recovering."""
    agent, _shown, _plain = depleted_nous_agent
    _new_shown, cleared = _recording(agent)
    with patch("agent.credits_tracker.is_free_tier_model", return_value=True):
        agent._emit_credits_notices()
    assert cleared == [("credits.depleted", "session")]

    with patch("agent.credits_tracker.is_free_tier_model", return_value=False), \
            patch("agent.credits_tracker.rewarm_pricing_before_depleted_notice", return_value=False):
        agent._emit_credits_notices()  # back on a paid model: the line returns
        agent._credits_state = CreditsState(version=1, paid_access=True, captured_at=time.time(), from_header=True)
        agent._emit_credits_notices()
    assert cleared[-1] == ("credits.depleted", "account")


def _cap_state(used_fraction):
    limit = 10_000_000
    return CreditsState(version=1, paid_access=True, denominator_kind="subscription_cap",
                        subscription_limit_micros=limit, subscription_micros=int(limit * (1 - used_fraction)),
                        captured_at=time.time(), from_header=True)


def test_a_usage_band_change_replaces_the_line_without_clearing_it():
    """A clear would end every session's claim on the shared line; the re-show of the same key replaces it."""
    agent = _make_agent(provider="nous", base_url=NOUS_URL)
    agent._credits_notices_enabled_cache = True
    shown, cleared = _recording(agent)
    with patch("agent.credits_tracker.is_free_tier_model", return_value=False):
        for used in (0.2, 0.6, 0.8):
            agent._credits_state = _cap_state(used)
            agent._emit_credits_notices()
    assert [n.key for n in shown] == ["credits.usage", "credits.usage"] and cleared == []


def test_a_legacy_one_argument_clear_callback_gets_every_clear_once():
    from types import SimpleNamespace
    from hermes_cli.gateway_agent import GatewayAgent
    keys = []
    relay = SimpleNamespace(notice_clear_callback=keys.append)
    GatewayAgent._on_notice_clear(relay, {"key": "credits.depleted", "scope": "session"}, None, None)
    agent = _make_agent(provider="nous", base_url=NOUS_URL)
    agent.notice_clear_callback = keys.append
    agent._emit_notice_clear("credits.usage", scope="account")
    assert keys == ["credits.depleted", "credits.usage"]


def test_a_scope_aware_callback_that_raises_is_not_called_again_without_scope():
    calls = []

    def on_clear(key, scope=None):
        calls.append((key, scope))
        raise TypeError("a bug inside the driver")

    agent = _make_agent(provider="nous", base_url=NOUS_URL)
    agent.notice_clear_callback = on_clear
    agent._emit_notice_clear("credits.depleted", scope="session")
    assert calls == [("credits.depleted", "session")]


def test_shown_lines_are_remembered_per_profile_home(tmp_path, monkeypatch):
    """Two profiles served by one process can hold the same session id: B leaving Nous must not take A's lines."""
    from agent.credits_tracker import forget_session_notices, remember_shown_notices
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "a"))
    remember_shown_notices("same-sid", ["credits.depleted"], [])
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "b"))
    assert forget_session_notices("same-sid") == set()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "a"))
    assert forget_session_notices("same-sid") == {"credits.depleted"}
