"""The Desktop's watch switch and Awareness panel answer from the CLI's own consent and status code.

``awareness.watch.set`` must write main Hermes's ``tools.connectors.watch`` (and only that
profile's) and create the same watcher job ``hermes connectors watch`` creates; ``awareness.status``
must list it with what Hermes learned and fixed (nothing in the panel is a setting).
"""

from __future__ import annotations

from pathlib import Path
import pytest

from hermes_cli.config_backend import get_config_backend
from tui_gateway import server


def _read(home: Path) -> dict:
    """The profile's user config layer, through the config backend (never raw YAML)."""
    backend = get_config_backend()
    return dict(backend.read_user_doc(home) or {}) if backend.exists(home) else {}


@pytest.fixture
def homes(tmp_path, monkeypatch):
    """The gateway serves main Hermes (the launch home, the default profile) and a named profile
    ``worker`` (a bot). Only main Hermes watches; a bot's switch is refused."""
    from tui_gateway import launch_profile_policy

    launch = tmp_path / "launch"
    worker = launch / "profiles" / "worker"
    for home in (launch, worker):
        home.mkdir(parents=True)
        (home / "config.yaml").write_text("model:\n  default: test\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.setattr(launch_profile_policy, "_snapshot", None)
    monkeypatch.setattr(server, "_hermes_home", str(launch))
    monkeypatch.setattr(server, "_served_profile_homes", set())
    monkeypatch.setattr(server, "_cfg_cache", None)
    monkeypatch.setattr(server, "_cfg_sig", None)
    monkeypatch.setattr(server, "_cfg_path", None)
    return launch, worker


def _call(method: str, profile: str | None = None, **params):
    """The Desktop routes a named profile by its ``profile`` param; main Hermes is the launch home."""
    return server._methods[method]("rid", {**({"profile": profile} if profile else {}), **params})


def _watched(home: Path) -> list:
    return ((_read(home).get("tools") or {}).get("connectors") or {}).get("watch") or []


def test_watch_switch_writes_main_hermes_and_status_lists_it(homes):
    launch, worker = homes

    answer = _call("awareness.watch.set", account="mcp:mailfeed", on=True)

    assert answer["result"] == {"key": "mcp:mailfeed", "label": "mcp:mailfeed", "watching": True,
                                "changed": True, "warning": None, "portal": None}
    assert _watched(launch) == ["mcp:mailfeed"]
    assert _watched(worker) == []
    status = _call("awareness.status")["result"]
    assert [a["key"] for a in status["accounts"]] == ["mcp:mailfeed"]
    assert status["held_by_cap_today"] == 0 and status["wakes_today"] == 0
    assert "max_wakes_per_day" not in status  # a budget guard, not a number the panel shows
    assert status["quiet_start"] == "22:00" and status["digest_at"] == "08:00"
    assert status["next_digest_at"]  # watching created the digest job
    assert _call("awareness.status")["result"]["accounts"][0]["broken"] is None

    off = _call("awareness.watch.set", account="mcp:mailfeed", on=False)["result"]
    assert off["watching"] is False and off["changed"] is True
    assert off["portal"] == "withdrawn"  # nothing was held at the Portal for a local server
    assert _watched(launch) == []
    assert _call("awareness.status")["result"]["accounts"] == []


def test_a_named_profile_is_refused_and_nothing_is_written(homes):
    """Only main Hermes watches: the switch in a bot's profile is refused with one line, and that
    profile's status says so up front, so the Desktop never offers a switch that cannot work."""
    launch, worker = homes

    answer = _call("awareness.watch.set", profile="worker", account="mcp:mailfeed", on=True)

    assert "error" in answer and "Only your main Hermes" in answer["error"]["message"], answer
    assert _watched(launch) == [] and _watched(worker) == []
    assert _call("awareness.status", profile="worker")["result"]["watch_refusal"] == answer["error"]["message"]
    assert _call("awareness.status")["result"]["watch_refusal"] == ""


def test_an_unknown_app_is_refused_and_nothing_is_written(homes):
    launch, _worker = homes

    answer = _call("awareness.watch.set", account="notanapp", on=True)

    assert answer["error"]["code"] == 4000 and "cannot read notanapp" in answer["error"]["message"]
    assert _watched(launch) == []


def test_nothing_in_the_panel_is_a_setting_and_status_shows_what_was_learned(homes):
    """Nothing to configure: the panel's old settings are no longer config.set keys (nothing is
    written), and status shows the digest time read-only, with where the time came from."""
    launch, worker = homes

    for key, value in (("awareness.max_wakes_per_day", "4"), ("awareness.digest_at", "09:30"),
                       ("awareness.quiet_hours.start", "07:30")):
        assert "error" in _call("config.set", key=key, value=value)
    assert "awareness" not in _read(worker) and "awareness" not in _read(launch)
    status = _call("awareness.status")["result"]
    assert status["held_by_cap_today"] == 0 and status["digest_at"] == "08:00"
    assert status["digest_source"] == "default" and status["digest_label"].startswith("8am (the default")


def test_status_carries_the_model_the_people_and_how_quiet_hours_were_decided(homes, monkeypatch):
    """What the Desktop panel shows read-only: the model the last sorting ran on, the people Hermes
    treats as important (with reason codes it can translate), and where the quiet hours came from."""
    from awareness import queue
    from awareness.people import PersonStatus

    _call("awareness.watch.set", account="mcp:mailfeed", on=True)
    dana = PersonStatus(name="Dana Lee", person_id="dana@acme.example", reason="you reply within an hour",
                        choice="", reasons=("reply_hour",), sent=14)
    monkeypatch.setattr("awareness.status.people_status", lambda **_: [dana])
    with monkeypatch.context() as patch:
        patch.setenv("HERMES_HOME", str(homes[0]))
        queue.write_state(queue.STATE_TRIAGE_MODEL, "anthropic/claude-haiku-5.5")

    status = _call("awareness.status")["result"]
    assert status["triage_model"] == "anthropic/claude-haiku-5.5"
    assert status["people"] == [{"name": "Dana Lee", "reason": "you reply within an hour",
                                 "reasons": ["reply_hour"], "sent": 14}]
    assert status["quiet_source"] in {"activity", "default"} and status["quiet_label"]


def test_the_panel_shows_the_learned_digest_time_and_counts_mail_sorted_in_code(homes, monkeypatch):
    """"Next 8:00 AM" next to a learned 7:30: the next digest is read from the time in force, the
    one the scheduler moves the job to, before the job itself has moved. Machine mail the filter
    dropped before triage counts among the items sorted."""
    from datetime import datetime, timedelta

    from awareness import queue
    from awareness.rhythm import add_activity
    from hermes_time import now as hermes_now

    _call("awareness.watch.set", account="mcp:mailfeed", on=True)
    day = hermes_now().replace(hour=0, minute=15, second=0, microsecond=0) - timedelta(days=20)
    with monkeypatch.context() as patch:
        patch.setenv("HERMES_HOME", str(homes[0]))
        add_activity([(day + timedelta(days=d, hours=h), "mail") for d in range(14) for h in range(7, 22)])  # up at 7
        queue.record_event(queue.EVENT_SORTED_IN_CODE, account="mcp:mailfeed", items=3)
    status = _call("awareness.status")["result"]
    assert status["digest_at"] == "07:30" and status["digest_source"] == "activity"
    assert datetime.fromisoformat(status["next_digest_at"]).strftime("%H:%M") == "07:30"
    assert status["triaged_today"] == 3


@pytest.mark.parametrize(("raised", "portal", "stopping"), [
    ("watch_cleanup_pending", "cleanup_pending", []),
    ("GATEWAY_ERROR", "unconfirmed", [{"connection_id": "conn_1", "app": None, "state": "unconfirmed"}]),
])
def test_stopping_a_hosted_watch_reports_what_the_portal_answered(homes, monkeypatch, raised, portal, stopping):
    """Off answers what the Portal said, never a confirmed cleanup it did not give: cleanup_pending
    (the Portal ended the watch, the app's cleanup still runs) or unconfirmed (status keeps listing it)."""
    from awareness import push
    from awareness.consent import WatchAccount, set_watching
    from tools.connectors.gateway.errors import ToolGatewayError

    class Portal:
        def watch_account(self, connection_id, *, on):
            raise ToolGatewayError("Portal answered", code=raised, status=502)

    monkeypatch.setattr(push, "_client", lambda: Portal())
    account = WatchAccount.parse("gmail@conn_1")
    set_watching(account, True)
    push.write_state(push._mirrored_key(account.key), "webhook")  # the Portal had taken the watch

    off = _call("awareness.watch.set", account="gmail@conn_1", on=False)["result"]

    assert off["watching"] is False and off["portal"] == portal
    assert _call("awareness.status")["result"]["stopping"] == stopping
