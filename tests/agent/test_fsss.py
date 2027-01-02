"""Tests for agent/fsss.py — Fallback Server Sticky Session (FSSS).

Covers: the persisted state machine (count → arm → expire/reset), config schema
registration (``fallback.sticky_session.*``), ``hermes config set`` key validation, and the
turn hooks in ``agent_runtime_helpers`` / ``chat_completion_helpers`` / ``model_switch``.
"""

from __future__ import annotations

import json
import time

import pytest

from agent import fsss

ENTRY = {"provider": "custom", "model": "qwen-local", "base_url": "http://127.0.0.1:8080/v1"}
# Wall-clock base captured at import: injected-``now`` tests stay deterministic relative to it,
# and hook paths that read the real clock still see windows (hours long) as open.
T0 = time.time()


@pytest.fixture()
def state_file(tmp_path, monkeypatch):
    """Isolate the FSSS state file under tmp_path."""
    path = tmp_path / "fsss_state.json"
    monkeypatch.setattr(fsss, "_state_path", lambda: path)
    return path


def _set_config(monkeypatch, *, enabled=True, trigger=3, hours=12.0):
    monkeypatch.setattr(
        fsss,
        "load_fsss_config",
        lambda: fsss.FsssConfig(enabled=enabled, trigger_failures=trigger, duration_hours=hours),
    )


def _read(state_file):
    return json.loads(state_file.read_text(encoding="utf-8"))


# ---- availability classification -----------------------------------------------------------


class TestAvailabilityReasons:
    def test_transient_transport_family_counts(self):
        from agent.error_classifier import FailoverReason

        assert fsss.is_availability_reason(FailoverReason.timeout)
        assert fsss.is_availability_reason(FailoverReason.overloaded)
        assert fsss.is_availability_reason(FailoverReason.server_error)

    def test_policy_billing_auth_never_counts(self):
        from agent.error_classifier import FailoverReason

        for reason in (
            FailoverReason.billing,
            FailoverReason.auth,
            FailoverReason.content_policy_blocked,
            FailoverReason.guardrail_blocked,
            FailoverReason.model_not_found,
            FailoverReason.rate_limit,
            None,
        ):
            assert not fsss.is_availability_reason(reason), reason


# ---- state machine ---------------------------------------------------------------------------


class TestStateMachine:
    def test_disabled_is_inert(self, state_file, monkeypatch):
        _set_config(monkeypatch, enabled=False)
        event = fsss.record_availability_failure(ENTRY, now=T0)
        assert event["counted"] is False
        assert not fsss.is_active(now=T0)
        assert not state_file.exists()

    def test_count_below_threshold_does_not_arm(self, state_file, monkeypatch):
        _set_config(monkeypatch, trigger=3)
        first = fsss.record_availability_failure(ENTRY, now=T0)
        second = fsss.record_availability_failure(ENTRY, now=T0 + 60)
        assert (first["counted"], first["armed"], first["count"]) == (True, False, 1)
        assert (second["counted"], second["armed"], second["count"]) == (True, False, 2)
        assert not fsss.is_active(now=T0 + 120)

    def test_arms_at_threshold_with_route_and_deadline(self, state_file, monkeypatch):
        _set_config(monkeypatch, trigger=3, hours=12.0)
        for i in range(2):
            fsss.record_availability_failure(ENTRY, now=T0 + i * 60)
        third = fsss.record_availability_failure(ENTRY, now=T0 + 120)
        assert third["armed"] is True
        assert third["count"] == 3
        assert third["sticky_until"] == pytest.approx(T0 + 120 + 12 * 3600)
        assert third["sticky_route"] == {"provider": "custom", "model": "qwen-local",
                                         "base_url": "http://127.0.0.1:8080/v1"}
        assert fsss.is_active(now=T0 + 121)
        assert fsss.remaining_seconds(now=T0 + 121) == pytest.approx(12 * 3600 - 1, abs=2)
        persisted = _read(state_file)
        assert persisted["sticky_route"]["provider"] == "custom"
        assert persisted["armed_at"] == T0 + 120

    def test_base_url_trailing_slash_normalized_in_route(self, state_file, monkeypatch):
        _set_config(monkeypatch, trigger=1, hours=1.0)
        event = fsss.record_availability_failure(
            {"provider": "Custom", "model": "m", "base_url": "http://h:1/v1/"}, now=T0)
        assert event["sticky_route"] == {"provider": "custom", "model": "m", "base_url": "http://h:1/v1"}

    def test_window_holds_then_lazily_expires_and_resets_counter(self, state_file, monkeypatch):
        _set_config(monkeypatch, trigger=2, hours=1.0)
        fsss.record_availability_failure(ENTRY, now=T0)
        fsss.record_availability_failure(ENTRY, now=T0 + 30)
        assert fsss.is_active(now=T0 + 60)
        later = T0 + 30 + 3600 + 1  # past the deadline (armed at T0+30 for 1h)
        assert fsss.is_active(now=later) is False
        persisted = _read(state_file)
        assert persisted["sticky_until"] == 0.0
        assert persisted["consecutive_failures"] == 0  # expiry starts a fresh streak
        assert "expired_at" in persisted

    def test_open_window_is_never_extended(self, state_file, monkeypatch):
        _set_config(monkeypatch, trigger=2, hours=1.0)
        fsss.record_availability_failure(ENTRY, now=T0)
        fsss.record_availability_failure(ENTRY, now=T0 + 30)
        again = fsss.record_availability_failure(ENTRY, now=T0 + 60)
        assert again["armed"] is False
        assert again["window_open"] is True
        assert again["sticky_until"] == 0.0  # event does not report the held deadline

    def test_primary_success_breaks_streak(self, state_file, monkeypatch):
        _set_config(monkeypatch, trigger=3)
        fsss.record_availability_failure(ENTRY, now=T0)
        fsss.record_availability_failure(ENTRY, now=T0 + 60)
        assert fsss.record_primary_success(now=T0 + 120) is True
        after = fsss.record_availability_failure(ENTRY, now=T0 + 180)
        assert after["count"] == 1  # not 3: the success reset the streak

    def test_success_is_noop_while_window_open(self, state_file, monkeypatch):
        _set_config(monkeypatch, trigger=1, hours=2.0)
        fsss.record_availability_failure(ENTRY, now=T0)
        assert fsss.record_primary_success(now=T0 + 10) is False  # frozen during the window
        assert fsss.is_active(now=T0 + 10)

    def test_success_without_streak_writes_nothing(self, state_file, monkeypatch):
        _set_config(monkeypatch)
        assert fsss.record_primary_success(now=T0) is False
        assert not state_file.exists()

    def test_deactivate_clears_window_and_counter(self, state_file, monkeypatch):
        _set_config(monkeypatch, trigger=1, hours=5.0)
        fsss.record_availability_failure(ENTRY, now=T0)
        fsss.deactivate(reason="manual", now=T0 + 1)
        assert not fsss.is_active(now=T0 + 2)
        persisted = _read(state_file)
        assert persisted["sticky_until"] == 0.0
        assert persisted["consecutive_failures"] == 0
        assert persisted["deactivated_reason"] == "manual"

    def test_disabling_config_clears_a_stored_window(self, state_file, monkeypatch):
        _set_config(monkeypatch, trigger=1, hours=5.0, enabled=True)
        fsss.record_availability_failure(ENTRY, now=T0)
        _set_config(monkeypatch, enabled=False)
        assert fsss.is_active(now=T0 + 1) is False
        assert _read(state_file)["sticky_until"] == 0.0

    def test_corrupt_state_file_treated_as_empty(self, state_file, monkeypatch):
        state_file.write_text("{not json", encoding="utf-8")
        _set_config(monkeypatch, trigger=1, hours=1.0)
        event = fsss.record_availability_failure(ENTRY, now=T0)
        assert event["armed"] is True
        assert isinstance(_read(state_file), dict)

    def test_status_shape(self, state_file, monkeypatch):
        _set_config(monkeypatch, trigger=4, hours=6.0)
        status = fsss.status(now=T0)
        assert status["enabled"] is True
        assert status["active"] is False
        assert status["trigger_failures"] == 4
        assert status["duration_hours"] == 6.0
        assert status["consecutive_failures"] == 0
        assert status["state_file"].endswith("fsss_state.json")


class TestFindChainEntry:
    def test_exact_match(self):
        chain = [ENTRY, {"provider": "openai", "model": "gpt"}]
        assert fsss.find_chain_entry(chain, fsss._route_of(ENTRY)) is ENTRY

    def test_base_url_slash_and_provider_case_insensitive(self):
        chain = [{"provider": "custom", "model": "m", "base_url": "http://h:1/v1"}]
        route = {"provider": "CUSTOM", "model": "m", "base_url": "http://h:1/v1/"}
        assert fsss.find_chain_entry(chain, route) is chain[0]

    def test_no_match_returns_none(self):
        chain = [{"provider": "custom", "model": "other"}]
        assert fsss.find_chain_entry(chain, fsss._route_of(ENTRY)) is None
        assert fsss.find_chain_entry(chain, None) is None
        assert fsss.find_chain_entry(None, fsss._route_of(ENTRY)) is None


class TestFormatRemaining:
    def test_human_units(self):
        assert fsss.format_remaining(5 * 3600 + 23 * 60) == "5h 23m"
        assert fsss.format_remaining(48 * 60 + 5) == "48m 05s"
        assert fsss.format_remaining(50) == "50s"
        assert fsss.format_remaining(-5) == "0s"


# ---- config schema + `hermes config set` integration ------------------------------------------


class TestSchemaRegistration:
    def test_section_parses_valid_nested_config(self):
        from hermes_cli.config_schema import StickySessionSection

        section = StickySessionSection.from_config(
            {"fallback": {"sticky_session": {"enabled": True, "trigger_failures": 5, "duration_hours": 6}}}
        )
        assert (section.enabled, section.trigger_failures, section.duration_hours) == (True, 5, 6.0)
        assert section.problems == ()

    def test_defaults_are_off_and_safe(self):
        from hermes_cli.config_schema import StickySessionSection

        section = StickySessionSection.from_config({})
        assert section.enabled is False
        assert section.trigger_failures == 3
        assert section.duration_hours == 12.0

    def test_invalid_values_fall_back_with_problems(self):
        from hermes_cli.config_schema import StickySessionSection

        section = StickySessionSection.from_config(
            {"fallback": {"sticky_session": {"trigger_failures": 0, "duration_hours": -2}}}
        )
        assert section.trigger_failures == 3  # min_value=1 violated -> default
        assert section.duration_hours == 12.0  # min_value=0.1 violated -> default
        assert len(section.problems) == 2

    def test_default_config_carries_nested_sticky_session(self):
        from hermes_cli.config_defaults import DEFAULT_CONFIG

        sticky = DEFAULT_CONFIG["fallback"]["sticky_session"]
        assert sticky == {"enabled": False, "trigger_failures": 3, "duration_hours": 12.0}
        # The pre-existing flat key must survive the nesting change.
        assert DEFAULT_CONFIG["fallback"]["min_switch_reset_seconds"] == 0

    def test_config_set_keys_are_known_and_coerced(self):
        from hermes_cli.config import _coerce_config_set_value, _default_value_for_key, _validate_config_key

        for key, expected in (
            ("fallback.sticky_session.enabled", False),
            ("fallback.sticky_session.trigger_failures", 3),
            ("fallback.sticky_session.duration_hours", 12.0),
        ):
            assert _validate_config_key(key)[0] is True, key
            assert _default_value_for_key(key) == expected, key
        assert _coerce_config_set_value("fallback.sticky_session.enabled", "true") is True
        assert _coerce_config_set_value("fallback.sticky_session.trigger_failures", "5") == 5
        assert _coerce_config_set_value("fallback.sticky_session.duration_hours", "6") == 6.0


# ---- turn hooks -------------------------------------------------------------------------------


class _FakeAgent:
    """The minimal attribute surface the FSSS hooks touch."""

    def __init__(self, **kwargs):
        self._fallback_activated = False
        self._fallback_index = 0
        self._fallback_chain = []
        self._primary_runtime = {}
        self._user_turn_count = 0
        self.model = "primary-model"
        self.provider = "paoying"
        self.base_url = "http://paoying.local:8080/v1"
        self._turn_display_kind = None
        self.status_kinds = []
        for key, value in kwargs.items():
            setattr(self, key, value)

    def _emit_status_kind(self, kind, text, origin=None):
        self.status_kinds.append((kind, str(text), origin))


class TestTurnStartHook:
    def test_fresh_agent_does_not_reset_global_streak(self, state_file, monkeypatch):
        from agent import agent_runtime_helpers as helpers

        _set_config(monkeypatch, trigger=5)
        fsss.record_availability_failure(ENTRY, now=T0)
        fsss.record_availability_failure(ENTRY, now=T0 + 60)
        agent = _FakeAgent(_user_turn_count=0)
        helpers._fsss_turn_start(agent)
        assert fsss.status(now=T0 + 120)["consecutive_failures"] == 2

    def test_agent_with_history_breaks_streak(self, state_file, monkeypatch):
        from agent import agent_runtime_helpers as helpers

        _set_config(monkeypatch, trigger=5)
        fsss.record_availability_failure(ENTRY, now=T0)
        agent = _FakeAgent(_user_turn_count=3)
        helpers._fsss_turn_start(agent)
        assert fsss.status(now=T0 + 60)["consecutive_failures"] == 0

    def test_prebind_moves_primary_agent_to_sticky_route(self, state_file, monkeypatch):
        from agent import agent_runtime_helpers as helpers
        import agent.fallback_cooldown as cooldown
        import agent.fallback_notice as notice
        import agent.route_binding as binding

        _set_config(monkeypatch, trigger=1, hours=2.0)
        fsss.record_availability_failure(ENTRY, now=T0)  # arms; route = ENTRY
        monkeypatch.setattr(cooldown, "_on_primary_route", lambda agent: True)
        binds = []

        def fake_bind(agent, entry, provider, model):
            binds.append((entry, provider, model))
            agent.model, agent.provider = "qwen-local", "custom"
            return ("primary-model", "paoying")

        announced = []
        monkeypatch.setattr(binding, "bind_route_entry", fake_bind)
        monkeypatch.setattr(notice, "announce_fallback_switch", lambda agent, text: announced.append(text))
        agent = _FakeAgent(_fallback_chain=[ENTRY, {"provider": "other", "model": "x"}])
        helpers._fsss_prebind_sticky_route(agent)
        assert binds == [(ENTRY, "custom", "qwen-local")]
        assert announced and "FSSS window open" in announced[0]

    def test_prebind_skips_when_route_left_chain(self, state_file, monkeypatch):
        from agent import agent_runtime_helpers as helpers
        import agent.fallback_cooldown as cooldown
        import agent.route_binding as binding

        _set_config(monkeypatch, trigger=1, hours=2.0)
        fsss.record_availability_failure(ENTRY, now=T0)
        monkeypatch.setattr(cooldown, "_on_primary_route", lambda agent: True)

        def explode(*args, **kwargs):
            raise AssertionError("bind_route_entry must not run for a stale route")

        monkeypatch.setattr(binding, "bind_route_entry", explode)
        agent = _FakeAgent(_fallback_chain=[{"provider": "different", "model": "entry"}])
        helpers._fsss_prebind_sticky_route(agent)  # returns without binding

    def test_hold_gate_blocks_restore_while_window_open(self, state_file, monkeypatch):
        from agent import agent_runtime_helpers as helpers

        _set_config(monkeypatch, trigger=1, hours=2.0)
        fsss.record_availability_failure(ENTRY, now=T0)
        agent = _FakeAgent(
            _fallback_activated=True,
            _primary_runtime={"provider": "paoying", "model": "", "base_url": ""},
        )
        assert helpers._fsss_holds_route(agent) is True
        # Empty primary model skips the entitlement block; the FSSS gate must return False
        # (stay on fallback) before any restore machinery runs.
        assert helpers.restore_primary_runtime(agent) is False


class TestFailureCountHook:
    def _hook(self):
        from agent.chat_completion_helpers import _fsss_count_availability_failure

        return _fsss_count_availability_failure

    def test_availability_reason_counts_and_announces_on_arm(self, state_file, monkeypatch):
        from agent.error_classifier import FailoverReason
        import agent.fallback_notice as notice

        _set_config(monkeypatch, trigger=2, hours=6.0)
        announced = []
        monkeypatch.setattr(notice, "announce_fallback_switch", lambda agent, text: announced.append(text))
        hook = self._hook()
        agent = _FakeAgent()
        hook(agent, ENTRY, FailoverReason.timeout, "Qwen4-35B-A3B", "paoying", "qwen-local", "custom")
        assert announced == []  # first failure: counted, not armed
        hook(agent, ENTRY, FailoverReason.timeout, "Qwen4-35B-A3B", "paoying", "qwen-local", "custom")
        assert len(announced) == 1
        assert "FSSS armed" in announced[0]
        assert "qwen-local" in announced[0] and "6h" in announced[0]
        assert _read(state_file)["consecutive_failures"] == 2
        assert _read(state_file)["sticky_until"] > time.time()

    def test_non_availability_reason_never_counts(self, state_file, monkeypatch):
        from agent.error_classifier import FailoverReason

        _set_config(monkeypatch, trigger=1)
        hook = self._hook()
        hook(_FakeAgent(), ENTRY, FailoverReason.billing, "m", "p", "fb", "custom")
        hook(_FakeAgent(), ENTRY, FailoverReason.content_policy_blocked, "m", "p", "fb", "custom")
        assert not state_file.exists()

    def test_disabled_feature_counts_nothing(self, state_file, monkeypatch):
        from agent.error_classifier import FailoverReason

        _set_config(monkeypatch, enabled=False)
        self._hook()(_FakeAgent(), ENTRY, FailoverReason.timeout, "m", "p", "fb", "custom")
        assert not state_file.exists()


class TestManualSwitchDeactivation:
    def test_active_window_is_cleared(self, state_file, monkeypatch):
        from hermes_cli.model_switch import _fsss_deactivate_on_manual_switch

        _set_config(monkeypatch, trigger=1, hours=5.0)
        fsss.record_availability_failure(ENTRY, now=T0)
        assert fsss.is_active(now=T0 + 1)
        _fsss_deactivate_on_manual_switch()
        assert not fsss.is_active(now=T0 + 2)

    def test_inactive_window_untouched(self, state_file, monkeypatch):
        from hermes_cli.model_switch import _fsss_deactivate_on_manual_switch

        _set_config(monkeypatch)
        _fsss_deactivate_on_manual_switch()
        assert not state_file.exists()  # no pointless state write when nothing is armed