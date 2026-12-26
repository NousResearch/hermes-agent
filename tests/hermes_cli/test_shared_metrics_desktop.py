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


def test_grant_events_only_count_known_surfaces_and_levels_with_consent(marks):
    def report(area):
        _rpc("shared_metrics.desktop_feature_use", area=area)

    report("desktop.agents.grants.opened:agent:read")
    report("desktop.agents.grants.given:sheet:full")
    report("desktop.agents.grants.given:sheet:a@example.org")
    report("desktop.agents.grants.changed:private:read")
    report("desktop.agents.grants.private:sheet:read")
    marks.policy["on"] = False
    report("desktop.agents.grants.changed:agent:full")
    assert marks.rows == [
        ("hermes.desktop.agents.grants.opened", {"surface": "agent", "level": "read"}),
        ("hermes.desktop.agents.grants.given", {"surface": "sheet", "level": "full"}),
    ]
    _assert_valid(marks.rows)


def test_feature_use_counts_each_area_once_per_day_and_collapses_unknown_areas(marks):
    for area in ("terminal_pane", "terminal_pane", "settings_config_voice", "settings_brand_new_tab", "/Users/x"):
        assert _rpc("shared_metrics.desktop_feature_use", area=area)["result"] == {"ok": True}

    assert sorted((dims["area"], value) for _, dims, value in _stored(contract.DESKTOP_FEATURE_USE_METRIC)) == [
        ("other", 1), ("settings_config_voice", 1), ("settings_other", 1), ("terminal_pane", 1)]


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
    for metric in (*contract.DESKTOP_GRANT_METRICS, contract.DESKTOP_FEATURE_USE_METRIC, contract.DESKTOP_FRICTION_METRIC,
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
