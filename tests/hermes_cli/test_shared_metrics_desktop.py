"""v5 desktop: hermes.desktop.{feature_use,friction,onboarding,dislike,mode_use,action_use}.

Every value the Desktop sends collapses onto a closed code-defined set, the backend latches again (durably,
in the profile's store, for feature use and the daily report) so a replay, a second window or a backend
restart cannot inflate a row, and a disabled profile writes nothing (not even a latch file)."""

from __future__ import annotations

import json
import sqlite3
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli.observability import relay_shared_metrics
from hermes_cli.observability import shared_metrics_contract as contract
from hermes_cli.observability import shared_metrics_desktop as desktop
from hermes_cli.observability.shared_metrics import SharedMetricsStore
from tui_gateway import server

TODAY = "2026-09-27"


@pytest.fixture
def marks(tmp_path, monkeypatch):
    captured: list[tuple[str, dict]] = []
    policy = {"on": True}
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(relay_shared_metrics, "enabled", lambda: policy["on"])
    monkeypatch.setattr(relay_shared_metrics, "record_process_mark", lambda mark, data: captured.append((mark, data)))
    store = {"saves": True}

    def saved(rows):
        if not policy["on"]:
            return len(rows)
        if store["saves"]:
            captured.extend(rows)
        return len(rows) if store["saves"] else 0

    monkeypatch.setattr(relay_shared_metrics, "record_process_marks_saved", saved, raising=False)
    monkeypatch.setattr(desktop, "_daily", {})
    monkeypatch.setattr(desktop, "_utc_day", lambda: TODAY)
    yield SimpleNamespace(rows=captured, policy=policy, home=home, store=store)


def _stored(metric: str) -> list[tuple[str, dict, int]]:
    """``(period_start, dimensions, value)`` rows the profile's store holds for one metric."""
    return [(r["period_start"], r["dimensions"], r["value"])
            for r in SharedMetricsStore().counter_snapshot() if r["metric_name"] == metric]


def _rpc(method: str, **params) -> dict:
    return server.handle_request({"jsonrpc": "2.0", "id": "r1", "method": method, "params": params})


def _assert_valid(rows) -> None:
    for mark, data in rows:
        assert contract.counter_dimensions_are_valid(contract._DECISION_MARK_METRICS[mark], data), (mark, data)


def test_feature_use_counts_each_area_once_per_day_and_collapses_unknown_areas(marks):
    for area in ("terminal_pane", "terminal_pane", "settings_config_voice", "settings_brand_new_tab", "/Users/x"):
        assert _rpc("shared_metrics.desktop_feature_use", area=area)["result"] == {"ok": True}

    assert sorted((dims["area"], value) for _, dims, value in _stored(contract.DESKTOP_FEATURE_USE_METRIC)) == [
        ("other", 1), ("settings_config_voice", 1), ("settings_other", 1), ("terminal_pane", 1)]


def test_appearance_and_interface_mode_states_count_once_per_day_and_stay_closed(marks):
    areas = ("appearance_mode_dark", "appearance_art_custom", "interface_mode_simple")
    for _ in range(20):
        for area in areas:
            assert _rpc("shared_metrics.desktop_feature_use", area=area)["result"] == {"ok": True}
    _rpc("shared_metrics.desktop_feature_use", area="appearance_mode_sepia")  # not a mode: other
    _rpc("shared_metrics.desktop_feature_use", area="interface_mode_medium")  # not a mode: other

    assert sorted((dims["area"], value) for _, dims, value in _stored(contract.DESKTOP_FEATURE_USE_METRIC)) == [
        ("appearance_art_custom", 1), ("appearance_mode_dark", 1), ("interface_mode_simple", 1), ("other", 1)]
    assert {"appearance_mode_auto", "appearance_mode_light", "appearance_mode_dark",
            "appearance_art_default", "appearance_art_custom", "appearance_art_none",
            "interface_mode_simple", "interface_mode_advanced"} <= contract.DESKTOP_FEATURE_AREAS


def test_theme_and_mode_picks_are_closed_action_ids(marks):
    actions = ["ia.theme_pick.mode_auto", "ia.theme_pick.art_default", "ia.theme_pick.art_custom",
               "ia.theme_pick.art_none", "ia.interface_mode.simple", "ia.interface_mode.advanced"]
    assert _rpc("shared_metrics.desktop_daily", day="2026-09-26",
                actions=[{"action": action, "via": "click", "count": 1} for action in actions]
                + [{"action": "ia.theme_pick.mode_sepia", "via": "click", "count": 1}])["result"] == {"recorded": True}

    assert sorted(dims["action"] for _, dims, _ in _stored(contract.DESKTOP_ACTION_USE_METRIC)) == sorted(
        [*actions, "other"])
    assert set(actions) <= contract.DESKTOP_ACTION_IDS
    _assert_valid(marks.rows)


def test_sidebar_messaging_states_count_once_per_day_and_stay_closed(marks):
    areas = ("sidebar_messaging_eligible", "sidebar_messaging_hidden", "sidebar_messaging_tooltip_shown")
    for _ in range(10):
        for area in areas:
            assert _rpc("shared_metrics.desktop_feature_use", area=area)["result"] == {"ok": True}
    # Free-form chat/channel/account strings must collapse to `other`.
    _rpc("shared_metrics.desktop_feature_use", area="telegram:@alice_chat_12345")

    assert sorted((dims["area"], value) for _, dims, value in _stored(contract.DESKTOP_FEATURE_USE_METRIC)) == [
        ("other", 1),
        ("sidebar_messaging_eligible", 1),
        ("sidebar_messaging_hidden", 1),
        ("sidebar_messaging_tooltip_shown", 1),
    ]
    assert set(areas) <= contract.DESKTOP_FEATURE_AREAS
    _assert_valid(marks.rows)


def test_sidebar_messaging_filter_actions_are_closed_and_schema_valid(marks):
    actions = [
        ("ia.messaging_filter.hidden", "menu"),
        ("ia.messaging_filter.shown", "click"),
        ("ia.messaging_filter.tooltip_shown", "state"),
    ]
    assert _rpc(
        "shared_metrics.desktop_daily",
        day="2026-09-26",
        actions=[{"action": action, "via": via, "count": 1} for action, via in actions]
        + [{"action": "ia.messaging_filter.chat_secret_title", "via": "menu", "count": 1}],
    )["result"] == {"recorded": True}

    assert sorted(dims["action"] for _, dims, _ in _stored(contract.DESKTOP_ACTION_USE_METRIC)) == sorted(
        [*(a for a, _ in actions), "other"]
    )
    assert {a for a, _ in actions} <= contract.DESKTOP_ACTION_IDS
    _assert_valid(marks.rows)


def test_friction_detail_is_checked_against_its_own_kind_and_capped_per_day(marks):
    _rpc("shared_metrics.desktop_friction", kind="renderer_crash", detail="oom")
    _rpc("shared_metrics.desktop_friction", kind="renderer_crash", detail="network")  # a disconnect word
    _rpc("shared_metrics.desktop_friction", kind="error_toast", detail="ENOSPC: /home/alice/.hermes is full")
    _rpc("shared_metrics.desktop_friction", kind="made_up", detail="crash")
    for _ in range(desktop.FRICTION_DAILY_CAP + 5):
        _rpc("shared_metrics.desktop_friction", kind="slow_frame", detail="1s_to_5s")

    rows = [(d["kind"], d["detail"]) for _, d in marks.rows]
    assert rows[:3] == [("renderer_crash", "oom"), ("renderer_crash", "other"), ("error_toast", "other")]
    assert rows.count(("slow_frame", "1s_to_5s")) == desktop.FRICTION_DAILY_CAP
    _assert_valid(marks.rows)


def test_free_plan_impression_and_click_keep_only_closed_dimensions(marks):
    _rpc("shared_metrics.desktop_friction", kind="limit_card_shown", detail="free_plan_limit")
    _rpc("shared_metrics.desktop_daily", day="2026-09-26",
         actions=[{"action": "view_plans", "via": "click", "count": 1}])

    assert marks.rows == [(contract.DESKTOP_FRICTION_MARK, {"kind": "limit_card_shown", "detail": "free_plan_limit"})]
    assert [dims["action"] for _, dims, _ in _stored(contract.DESKTOP_ACTION_USE_METRIC)] == ["view_plans"]
    _assert_valid(marks.rows)


def _onboarding_rows() -> list[tuple[str, str, int]]:
    return sorted((d["step"], d["event"], v) for _, d, v in _stored(contract.DESKTOP_ONBOARDING_METRIC))


def test_onboarding_is_once_per_step_event_across_processes(marks, monkeypatch):
    # An older build's latch file: that row was already counted, so it settles without a second one.
    legacy = marks.home / "telemetry" / "shared_metrics" / desktop.ONBOARDING_LATCH_DIRNAME
    legacy.mkdir(parents=True)
    (legacy / "guide.reached").touch()
    _rpc("shared_metrics.desktop_onboarding", step="provider_setup", event="reached")
    monkeypatch.setattr(desktop, "_daily", {})  # a fresh backend process: only the store's claim remains
    replies = [_rpc("shared_metrics.desktop_onboarding", step=step, event=event)["result"] for step, event in (
        ("provider_setup", "reached"), ("provider_setup", "abandoned"), ("not_a_step", "reached"), ("guide", "reached"))]

    assert all(reply == {"ok": True, "recorded": True} for reply in replies)  # all settled: never resent
    assert _onboarding_rows() == [("provider_setup", "abandoned", 1), ("provider_setup", "reached", 1)]


def test_onboarding_claim_commits_with_its_row_so_a_failed_write_is_retried(marks, monkeypatch):
    real = SharedMetricsStore._record_counter_in_transaction
    fail = {"once": True}

    def flaky(*args, **kwargs):
        if fail.pop("once", False):
            raise sqlite3.OperationalError("database is locked")
        return real(*args, **kwargs)

    monkeypatch.setattr(SharedMetricsStore, "_record_counter_in_transaction", staticmethod(flaky))
    first = _rpc("shared_metrics.desktop_onboarding", step="guide", event="reached")["result"]
    assert first["recorded"] is False and _onboarding_rows() == []  # no claim left behind without its row

    for _ in range(2):  # the client's retry lands once; a duplicate resend is acknowledged, not re-counted
        assert _rpc("shared_metrics.desktop_onboarding", step="guide", event="reached")["result"]["recorded"] is True
    assert _onboarding_rows() == [("guide", "reached", 1)]


def test_turning_collection_off_drops_the_onboarding_latches(marks):
    _rpc("shared_metrics.desktop_onboarding", step="guide", event="reached")
    legacy = marks.home / "telemetry" / "shared_metrics" / desktop.ONBOARDING_LATCH_DIRNAME
    legacy.mkdir(parents=True)
    assert SharedMetricsStore()._latched(desktop.ONBOARDING_STATE_PREFIX) == {"guide.reached"}

    assert _rpc("shared_metrics.set", enabled=False)["result"]["enabled"] is False
    assert not legacy.exists()
    assert SharedMetricsStore()._latched(desktop.ONBOARDING_STATE_PREFIX) == frozenset()


def test_disabled_profile_records_nothing_and_leaves_no_latch(marks):
    marks.policy["on"] = False
    _rpc("shared_metrics.desktop_feature_use", area="projects")
    _rpc("shared_metrics.desktop_friction", kind="renderer_crash", detail="crash")
    _rpc("shared_metrics.desktop_onboarding", step="consent", event="completed")
    _rpc("shared_metrics.desktop_dislike", signal="quick_close", target="terminal_pane")
    daily = _rpc("shared_metrics.desktop_daily", day="2026-09-26",
                 modes=[{"mode": "sessions", "active_ms": 60_000, "messages_sent": 3}])
    frames = _rpc("shared_metrics.desktop_long_frames", day="2026-09-26",
                  frames=[{"bucket": "100ms_to_250ms", "count": 300}], visible_ms=60_000)
    connections = _rpc("shared_metrics.desktop_connections", day="2026-09-26", used_kinds=["ssh"], used_count=1)

    assert daily["result"] == frames["result"] == connections["result"] == {"recorded": False}  # never "settled" into another profile's off switch
    assert marks.rows == []
    assert desktop._daily == {}
    assert not (marks.home / "telemetry").exists()
    assert _stored(contract.DESKTOP_LONG_FRAMES_METRIC) == []

    marks.policy["on"] = True  # the earlier calls claimed nothing, so opting in later still counts
    _rpc("shared_metrics.desktop_feature_use", area="projects")
    assert [dims["area"] for _, dims, _ in _stored(contract.DESKTOP_FEATURE_USE_METRIC)] == ["projects"]


def test_daily_report_records_used_modes_and_bucketed_actions_once_per_day(marks):
    params = {
        "day": "2026-09-26", "bot_count": 4,
        "modes": [
            {"mode": "sessions", "active_ms": 45 * 60_000, "messages_sent": 12},
            {"mode": "bots", "active_ms": 0, "messages_sent": 0},  # not used that day: no row
        ],
        "actions": [
            {"action": "view.toggleSidebar", "via": "shortcut", "count": 30},
            {"action": "view.toggleSidebar", "via": "click", "count": 2},
            {"action": "plugin.someContributedThing", "via": "palette", "count": 1},
        ],
    }
    assert _rpc("shared_metrics.desktop_daily", **params)["result"] == {"recorded": True}
    assert _rpc("shared_metrics.desktop_daily", **params)["result"] == {"recorded": True}  # replay: no rows

    assert _stored(contract.DESKTOP_MODE_USE_METRIC) == [
        ("2026-09-26", {"active_minutes_bucket": "30m_to_2h", "bot_count_bucket": "3_to_5",
                        "messages_sent_bucket": "11_to_25", "mode": "sessions"}, 1)]
    assert _stored(contract.DESKTOP_ACTION_USE_METRIC) == [
        ("2026-09-26", {"action": "other", "count_bucket": "1", "via": "palette"}, 1),
        ("2026-09-26", {"action": "view.toggleSidebar", "count_bucket": "2", "via": "click"}, 1),
        ("2026-09-26", {"action": "view.toggleSidebar", "count_bucket": "26_to_100", "via": "shortcut"}, 1),
    ]


def test_a_day_and_an_area_count_once_across_windows_and_backend_restarts_in_the_usage_days_period(marks, monkeypatch):
    day = {"day": "2026-09-20", "modes": [{"mode": "sessions", "active_ms": 60_000, "messages_sent": 3}],
           "actions": [{"action": "composer.send", "count": 4, "via": "shortcut"}]}
    for _ in range(2):  # two windows / a restarted backend: nothing of the first process survives
        monkeypatch.setattr(desktop, "_daily", {})
        assert _rpc("shared_metrics.desktop_daily", **day)["result"] == {"recorded": True}
        _rpc("shared_metrics.desktop_feature_use", area="terminal_pane")

    assert [(p, v) for p, _, v in _stored(contract.DESKTOP_ACTION_USE_METRIC)] == [("2026-09-20", 1)]
    assert [(p, v) for p, _, v in _stored(contract.DESKTOP_MODE_USE_METRIC)] == [("2026-09-20", 1)]
    assert [v for _, _, v in _stored(contract.DESKTOP_FEATURE_USE_METRIC)] == [1]


def test_daily_report_that_the_store_refuses_stays_with_the_client(marks, monkeypatch):
    real = SharedMetricsStore.update_rollup_state
    monkeypatch.setattr(SharedMetricsStore, "update_rollup_state",
                        lambda self, *a: (_ for _ in ()).throw(sqlite3.OperationalError("database is locked")))
    params = {"day": "2026-09-26", "modes": [{"mode": "bots", "active_ms": 1, "messages_sent": 0}]}
    assert _rpc("shared_metrics.desktop_daily", **params)["result"] == {"recorded": False}
    monkeypatch.setattr(SharedMetricsStore, "update_rollup_state", real)
    assert _rpc("shared_metrics.desktop_daily", **params)["result"] == {"recorded": True}
    assert [d["active_minutes_bucket"] for _, d, _ in _stored(contract.DESKTOP_MODE_USE_METRIC)] == ["lt_5m"]


def test_dislike_targets_are_closed_per_signal(marks):
    _rpc("shared_metrics.desktop_dislike", signal="quick_close", target="browser_pane")
    _rpc("shared_metrics.desktop_dislike", signal="cancelled", target="model_picker")
    _rpc("shared_metrics.desktop_dislike", signal="rage_click", target="composer.send")
    _rpc("shared_metrics.desktop_dislike", signal="undo", target="restored_draft")
    _rpc("shared_metrics.desktop_dislike", signal="feature_disabled", target="tips")
    _rpc("shared_metrics.desktop_dislike", signal="quick_close", target="keybind_capture")  # a flow, not an area
    _rpc("shared_metrics.desktop_dislike", signal="loathing", target="tips")

    assert [(d["signal"], d["target"]) for _, d in marks.rows] == [
        ("quick_close", "browser_pane"), ("cancelled", "model_picker"), ("rage_click", "composer.send"),
        ("undo", "restored_draft"), ("feature_disabled", "tips"), ("quick_close", "other")]
    assert {(d["setting"], d["direction"]) for _, d in marks.rows} == {("none", "none")}
    _assert_valid(marks.rows)


def test_setting_change_sends_only_the_schema_key_and_the_backend_decides_the_direction(marks):
    config = marks.home / "config.yaml"
    config.write_text("display:\n  compact: true\n  skin: default\n")
    _rpc("shared_metrics.desktop_dislike", signal="setting_off_default", setting="display.compact")
    _rpc("shared_metrics.desktop_dislike", signal="setting_off_default", setting="display.skin")
    _rpc("shared_metrics.desktop_dislike", signal="setting_off_default", setting="providers.my-secret-box.api_key")

    assert [(d["target"], d["setting"], d["direction"]) for _, d in marks.rows] == [
        ("setting", "display.compact", "away_from_default"), ("setting", "display.skin", "to_default"),
        ("setting", "other", "none")]
    _assert_valid(marks.rows)


def test_v3_schema_accepts_exactly_the_desktop_contract_values():
    from hermes_cli import observability

    schema = json.loads((Path(observability.__file__).parent / "schemas/hermes.shared_metrics.v4.schema.json").read_text())
    by_name = {d["properties"]["name"]["const"]: d for d in schema["$defs"].values() if "properties" in d}
    for metric in (contract.DESKTOP_FEATURE_USE_METRIC, contract.DESKTOP_FRICTION_METRIC,
                   contract.DESKTOP_ONBOARDING_METRIC, contract.DESKTOP_MODE_USE_METRIC,
                   contract.DESKTOP_ACTION_USE_METRIC, contract.DESKTOP_DISLIKE_METRIC,
                   contract.DESKTOP_LONG_FRAMES_METRIC, desktop.DESKTOP_CONNECTIONS_METRIC,
                   desktop.DESKTOP_CONNECTION_SWITCH_METRIC):
        dims = by_name[metric]["properties"]["dimensions"]["properties"]
        assert {f: set(spec["enum"]) for f, spec in dims.items() if "enum" in spec} == {
            f: set(values) for f, values in contract._COUNTER_DIMENSION_VALUES[metric].items()}


def test_simplified_sidebar_metrics_keep_consent_and_closed_reason_codes(marks):
    _rpc("shared_metrics.desktop_feature_use", area="simplified_sidebar")
    _rpc("shared_metrics.desktop_feature_use", area="simplified_sidebar")
    assert [d["area"] for _, d, _ in _stored(contract.DESKTOP_FEATURE_USE_METRIC)] == ["simplified_sidebar"]
    _rpc("shared_metrics.desktop_dislike", signal="feature_disabled", target="simplified_sidebar")
    _rpc("shared_metrics.desktop_dislike", signal="sidebar_disabled_reason", target="missing_chats")
    _rpc("shared_metrics.desktop_dislike", signal="sidebar_disabled_reason", target="private free text")
    assert [(d["signal"], d["target"]) for _, d in marks.rows] == [
        ("feature_disabled", "simplified_sidebar"),
        ("sidebar_disabled_reason", "missing_chats"),
        ("sidebar_disabled_reason", "other"),
    ]
    _assert_valid(marks.rows)
    marks.policy["on"] = False
    _rpc("shared_metrics.desktop_dislike", signal="sidebar_disabled_reason", target="prefer_classic")
    _rpc("shared_metrics.desktop_feature_use", area="classic_sidebar")
    assert len(marks.rows) == 3
    assert len(_stored(contract.DESKTOP_FEATURE_USE_METRIC)) == 1


def test_ia_daily_counters_preserve_closed_codes_consent_and_replay(marks):
    params = {
        "day": "2026-09-26",
        "actions": [
            {"action": "ia.pin.pinned", "via": "state", "count": 2},
            {"action": "ia.transition.chat_to_capabilities", "via": "state", "count": 1},
            {"action": "ia.rail.plugin", "via": "click", "count": 1},
            {"action": "ia.rail.private-plugin-name", "via": "click", "count": 1},
        ],
    }
    marks.policy["on"] = False
    assert _rpc("shared_metrics.desktop_daily", **params)["result"] == {"recorded": False}
    assert _stored(contract.DESKTOP_ACTION_USE_METRIC) == []
    marks.policy["on"] = True
    assert _rpc("shared_metrics.desktop_daily", **params)["result"] == {"recorded": True}
    rows = _stored(contract.DESKTOP_ACTION_USE_METRIC)
    assert {d["action"] for _, d, _ in rows} == {
        "ia.pin.pinned", "ia.transition.chat_to_capabilities", "ia.rail.plugin", "other",
    }
    assert all(d["via"] == "state" for _, d, _ in rows if d["action"].startswith("ia.pin"))
    assert "private-plugin" not in json.dumps(rows)
    assert _rpc("shared_metrics.desktop_daily", **params)["result"] == {"recorded": True}
    assert _stored(contract.DESKTOP_ACTION_USE_METRIC) == rows


def test_discovery_counters_keep_their_codes_and_collapse_anything_else(marks):
    """The rename splash and the palette's old-word search report closed codes only: a code outside
    the contract (a row or a word the client invented) is ``other``, never its own row."""
    params = {
        "day": "2026-09-26",
        "actions": [
            {"action": "ia.splash.rename_shown", "via": "state", "count": 1},
            {"action": "ia.splash.rename_dismissed_nav", "via": "click", "count": 1},
            {"action": "ia.splash_row.rename_library", "via": "state", "count": 1},
            {"action": "ia.alias_search.cron", "via": "palette", "count": 2},
            {"action": "ia.alias_search.my secret query", "via": "palette", "count": 1},
            {"action": "ia.splash_row.rename_private-row", "via": "state", "count": 1},
        ],
    }
    assert _rpc("shared_metrics.desktop_daily", **params)["result"] == {"recorded": True}
    rows = _stored(contract.DESKTOP_ACTION_USE_METRIC)
    assert {d["action"] for _, d, _ in rows} == {
        "ia.splash.rename_shown", "ia.splash.rename_dismissed_nav", "ia.splash_row.rename_library",
        "ia.alias_search.cron", "other",
    }
    assert "secret" not in json.dumps(rows) and "private" not in json.dumps(rows)


def test_first_time_counters_keep_their_codes_and_collapse_anything_else(marks):
    """The first-time splash, starter ideas, sign up and theme picks report closed codes only: a chip,
    a colour or an entry point the client invented is ``other``, never its own row or its text."""
    params = {
        "day": "2026-09-27",
        "actions": [
            {"action": "ia.splash.first_time_shown", "via": "state", "count": 1},
            {"action": "ia.splash.first_time_closed_signup", "via": "click", "count": 1},
            {"action": "ia.splash_row.first_time_theme", "via": "state", "count": 1},
            {"action": "ia.starter_chip.clean_inbox", "via": "click", "count": 1},
            {"action": "ia.starter_chips.hidden_auto", "via": "state", "count": 1},
            {"action": "ia.sign_up.chat", "via": "click", "count": 1},
            {"action": "ia.theme_pick.color_green", "via": "click", "count": 1},
            {"action": "ia.theme_pick.color_cyan", "via": "click", "count": 1},
            {"action": "ia.sign_up.sidebar", "via": "click", "count": 1},
            {"action": "ia.sign_up.recovery", "via": "click", "count": 1},
            {"action": "ia.check_in.could_be_better", "via": "click", "count": 1},
            {"action": "ia.developer_view.accepted", "via": "click", "count": 1},
            {"action": "ia.check_in.I hate it because", "via": "click", "count": 1},
            {"action": "ia.starter_chip.Plan my trip to Lisbon", "via": "click", "count": 1},
            {"action": "ia.theme_pick.color_teal", "via": "click", "count": 1},
        ],
    }
    assert _rpc("shared_metrics.desktop_daily", **params)["result"] == {"recorded": True}
    rows = _stored(contract.DESKTOP_ACTION_USE_METRIC)
    assert {d["action"] for _, d, _ in rows} == {
        "ia.splash.first_time_shown", "ia.splash.first_time_closed_signup", "ia.splash_row.first_time_theme",
        "ia.starter_chip.clean_inbox", "ia.starter_chips.hidden_auto", "ia.sign_up.chat",
        "ia.theme_pick.color_green", "ia.theme_pick.color_cyan", "ia.sign_up.sidebar", "ia.sign_up.recovery", "ia.check_in.could_be_better",
        "ia.developer_view.accepted", "other",
    }
    assert "Lisbon" not in json.dumps(rows) and "teal" not in json.dumps(rows) and "hate" not in json.dumps(rows)


def test_milestone_counters_keep_their_codes_and_collapse_anything_else(marks):
    """Sign in, first result, sticking and update counters report closed codes only: a failure
    reason, a skill name or an email the client invented is ``other``, never its own row or text."""
    params = {
        "day": "2026-09-26",
        "actions": [
            {"action": "ia.sign_in.shown", "via": "state", "count": 1},
            {"action": "ia.sign_in.failed_timed_out", "via": "state", "count": 1},
            {"action": "ia.first_result.proactive", "via": "state", "count": 1},
            {"action": "ia.sticking.first_skill", "via": "state", "count": 1},
            {"action": "ia.update.started", "via": "state", "count": 2},
            {"action": "ia.update.web_refresh", "via": "click", "count": 1},
            {"action": "ia.sign_in.failed_private@example.com", "via": "state", "count": 1},
            {"action": "ia.sticking.first_skill_my-secret-skill", "via": "state", "count": 1},
        ],
    }
    assert _rpc("shared_metrics.desktop_daily", **params)["result"] == {"recorded": True}
    rows = _stored(contract.DESKTOP_ACTION_USE_METRIC)
    assert {d["action"] for _, d, _ in rows} == {
        "ia.sign_in.shown", "ia.sign_in.failed_timed_out", "ia.first_result.proactive", "ia.sticking.first_skill",
        "ia.update.started", "ia.update.web_refresh", "other",
    }
    assert "example.com" not in json.dumps(rows) and "secret" not in json.dumps(rows)


def test_chat_plugin_card_codes_stay_closed(marks):
    """The plugin install card's three counters are closed codes; a card, plugin name or session
    id the client invented collapses to ``other`` and is never stored."""
    params = {
        "day": "2026-09-27",
        "actions": [
            {"action": "ia.chat_plugin_card.offered", "via": "state", "count": 1},
            {"action": "ia.chat_plugin_card.install_clicked", "via": "click", "count": 1},
            {"action": "ia.chat_plugin_card.declined", "via": "click", "count": 1},
            {"action": "ia.chat_plugin_card.offered_nvidia-app", "via": "state", "count": 1},
            {"action": "ia.chat_plugin_card.session-secret-42", "via": "click", "count": 1},
        ],
    }
    assert _rpc("shared_metrics.desktop_daily", **params)["result"] == {"recorded": True}
    rows = _stored(contract.DESKTOP_ACTION_USE_METRIC)
    assert {d["action"] for _, d, _ in rows} == {
        "ia.chat_plugin_card.offered", "ia.chat_plugin_card.install_clicked",
        "ia.chat_plugin_card.declined", "other",
    }
    assert "nvidia-app" not in json.dumps(rows) and "secret" not in json.dumps(rows)
    _assert_valid(marks.rows)


def test_long_frames_are_counted_uncapped_per_bucket_with_the_days_visible_time(marks):
    params = {"day": "2026-09-26", "visible_ms": 3 * 3_600_000, "frames": [
        {"bucket": "50ms_to_100ms", "count": 1200}, {"bucket": "100ms_to_250ms", "count": 300},
        {"bucket": "gte_5s", "count": 0},
    ]}
    assert _rpc("shared_metrics.desktop_long_frames", **params)["result"] == {"recorded": True}
    assert _rpc("shared_metrics.desktop_long_frames", **params)["result"] == {"recorded": True}  # replay: no rows

    assert sorted(_stored(contract.DESKTOP_LONG_FRAMES_METRIC), key=lambda r: r[2]) == [
        ("2026-09-26", {"frame_bucket": "100ms_to_250ms", "visible_minutes_bucket": "2h_to_6h"}, 300),
        ("2026-09-26", {"frame_bucket": "50ms_to_100ms", "visible_minutes_bucket": "2h_to_6h"}, 1200),
    ]


def test_a_visible_day_without_long_frames_still_counts_toward_the_rate(marks):
    _rpc("shared_metrics.desktop_long_frames", day="2026-09-26", visible_ms=10 * 60_000)
    assert _stored(contract.DESKTOP_LONG_FRAMES_METRIC) == [
        ("2026-09-26", {"frame_bucket": "none", "visible_minutes_bucket": "5m_to_30m"}, 1)]


def test_long_frame_rows_name_the_windows_os_not_the_backends(marks, monkeypatch):
    """#165875: a Windows window driving a Linux backend reports its stutter as Windows. The resource keeps
    the backend's OS; a value outside the closed set is left off the row, never recorded as sent."""
    from hermes_cli.observability import shared_metrics_install

    monkeypatch.setattr(shared_metrics_install, "client_os_name", lambda: "Linux")
    frames = [{"bucket": "100ms_to_250ms", "count": 4}]
    _rpc("shared_metrics.desktop_long_frames", day="2026-09-25", visible_ms=60_000, frames=frames, desktop_os="windows")
    # The wire model refuses junk; the recorder is the privacy boundary, so feed it directly.
    assert desktop.record_desktop_long_frames(day="2026-09-26", visible_ms=60_000, frames=frames, desktop_os="Windows 11 Pro")

    rows = [r for r in SharedMetricsStore().counter_snapshot() if r["metric_name"] == contract.DESKTOP_LONG_FRAMES_METRIC]
    assert [(r["period_start"], r["dimensions"].get("desktop_os"), r["resource"]["os_family"]) for r in rows] == [
        ("2026-09-25", "windows", "linux"), ("2026-09-26", None, "linux")]
    assert all(contract.counter_dimensions_are_valid(r["metric_name"], r["dimensions"]) for r in rows)


def test_layout_is_a_separate_closed_snapshot_under_the_connections_day_latch(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    layout = {"sidebar_style": "slim", "portal_density": "compact",
              "session_list_density": "detailed", "shell": "redesign"}
    today = date.fromisoformat(desktop._utc_day())
    days = [(today - timedelta(days=i)).isoformat() for i in range(1, 5)]
    method = "shared_metrics.desktop_connections"
    assert _rpc(method, day=days[0], inventory=layout)["result"] == {"recorded": False}
    assert not (tmp_path / "telemetry").exists()
    (tmp_path / "config.yaml").write_text("telemetry:\n  shared_metrics:\n    enabled: true\n", encoding="utf-8")
    for day, inventory in [(days[0], layout), (days[0], {**layout, "shell": "classic"}),
                           (days[1], {}), (days[1], layout), (days[2], {"sidebar_style": "cards"})]:
        assert _rpc(method, day=day, inventory=inventory)["result"] == {"recorded": True}
    # Bypass the wire model: invalid layout must not lose the rest of the day's report.
    assert desktop.record_desktop_connections(
        day=days[3], inventory=dict(layout, sidebar_style="private.example"),
        used_kinds=[], used_count=0, switches=[])
    assert _stored("hermes.desktop.layout") == [(days[0], layout, 1)]
    assert [(day, n) for day, _, n in _stored(desktop.DESKTOP_CONNECTIONS_METRIC)] == [
        (day, 1) for day in sorted(days)]
    assert "private.example" not in json.dumps(SharedMetricsStore().counter_snapshot())


def test_connection_day_lands_once_as_bucketed_counts_and_closed_outcomes(marks):
    params = {
        "day": "2026-09-26", "used_kinds": ["local", "ssh"], "used_count": 3,
        "inventory": {"saved_ssh": 2, "saved_remote": 1, "saved_cloud": 4, "distinct_backends": 7,
                      "primary_kind": "ssh", "launch_mode": "last_used", "token_auth": 1, "oauth_auth": 4,
                      "cloud_synced": 3, "cloud_manual": 1, "access_headers": 1},
        "switches": [{"kind": "ssh", "trigger": "switch", "outcome": "ok", "count": 4},
                     {"kind": "ssh", "trigger": "launch", "outcome": "failed_dial", "count": 1}],
    }
    assert _rpc("shared_metrics.desktop_connections", **params)["result"] == {"recorded": True}
    assert _rpc("shared_metrics.desktop_connections", **params)["result"] == {"recorded": True}  # replay: no rows

    assert _stored(desktop.DESKTOP_CONNECTIONS_METRIC) == [("2026-09-26", {
        "saved_total_bucket": "6_to_10", "saved_ssh_bucket": "2", "saved_remote_bucket": "1", "saved_cloud_bucket": "3_to_5",
        "distinct_backends_bucket": "6_to_10", "used_count_bucket": "3_to_5",
        "used_cloud": "no", "used_local": "yes", "used_remote": "no", "used_ssh": "yes",
        "primary_kind": "ssh", "launch_mode": "last_used", "remote_auth": "mixed", "cloud_source": "mixed",
        "access_headers": "yes"}, 1)]
    assert sorted(dims["outcome"] + "/" + dims["count_bucket"] + "/" + dims["trigger"]
                  for _, dims, _ in _stored(desktop.DESKTOP_CONNECTION_SWITCH_METRIC)) == [
        "failed_dial/1/launch", "ok/3_to_5/switch"]
    # A host name or label reaching the recorder past the wire model collapses, never recorded.
    assert desktop.record_desktop_connections(
        day="2026-09-25", inventory={"primary_kind": "homelab.example.com", "launch_mode": "my-box"},
        used_kinds=["homelab.example.com"], used_count=1,
        switches=[{"kind": "homelab.example.com", "trigger": "switch", "outcome": "ok", "count": 1}])
    assert ("2026-09-25", "unknown", "unknown") in [
        (day, dims["primary_kind"], dims["launch_mode"]) for day, dims, _ in _stored(desktop.DESKTOP_CONNECTIONS_METRIC)]
    assert "example.com" not in json.dumps(SharedMetricsStore().counter_snapshot())


def test_hadesk_378_voice_areas_actions_toggles_keep_closed_codes(marks):
    """The simplified composer's voice loop: adoption areas, button presses, and the two toggles.

    Every id it sends must land as itself (or as ``other`` when unknown), never invent a dimension:
    the client and the backend share the same closed tables, and a replay latches once."""
    for area in (
        "voice_wake_word_on", "voice_wake_word_fired", "voice_read_aloud_on",
        "voice_read_aloud_played", "voice_dictation", "voice_conversation",
        "voice_made_up_area",
    ):
        assert _rpc("shared_metrics.desktop_feature_use", area=area)["result"] == {"ok": True}

    assert sorted((dims["area"], value) for _, dims, value in _stored(contract.DESKTOP_FEATURE_USE_METRIC)) == [
        ("other", 1), ("voice_conversation", 1), ("voice_dictation", 1),
        ("voice_read_aloud_on", 1), ("voice_read_aloud_played", 1),
        ("voice_wake_word_fired", 1), ("voice_wake_word_on", 1)]

    actions = [
        ("composer.voice_options", "click"), ("composer.dictate", "click"),
        ("voice.wake_word.on", "menu"), ("voice.wake_word.off", "menu"),
        ("voice.read_aloud.on", "menu"), ("voice.read_aloud.off", "menu"),
        ("composer.voice", "click"), ("composer.attach", "click"),
        ("composer.send", "click"), ("composer.cancel", "click"),
        ("composer.made_up_action", "click"),
    ]
    assert _rpc(
        "shared_metrics.desktop_daily", day=TODAY,
        actions=[{"action": action, "via": via, "count": 1} for action, via in actions],
    )["result"] == {"recorded": True}

    stored = {(dims["action"], dims["via"]) for _, dims, _ in _stored(contract.DESKTOP_ACTION_USE_METRIC)}
    assert ("composer.voice_options", "click") in stored
    assert ("composer.dictate", "click") in stored
    assert ("voice.wake_word.on", "menu") in stored
    assert ("voice.read_aloud.off", "menu") in stored
    assert ("other", "click") in stored
    assert ("composer.made_up_action", "click") not in stored

    # Flipping either quick toggle off reports a feature_disabled dislike with its closed target.
    _rpc("shared_metrics.desktop_dislike", signal="feature_disabled", target="wake_word")
    _rpc("shared_metrics.desktop_dislike", signal="feature_disabled", target="read_aloud")
    _rpc("shared_metrics.desktop_dislike", signal="feature_disabled", target="made_up_toggle")

    assert [(d["signal"], d["target"]) for _, d in marks.rows][-3:] == [
        ("feature_disabled", "wake_word"), ("feature_disabled", "read_aloud"), ("feature_disabled", "other")]
    _assert_valid(marks.rows)
