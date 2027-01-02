"""``notify-subscribe`` auto-stamps the room's ``profile_routes`` pin.

Worker processes commonly run as the ``default`` profile, so the historical
``--notifier-profile or calling-profile`` default mis-stamps every routed room's
subscription — the notifier's fail-closed route gate then skips it every tick.
Omitting ``--notifier-profile`` must stamp the pinned profile; an explicit
conflicting stamp must warn on stderr while still being honored.
"""
import argparse

import pytest

from hermes_cli import kanban as kc
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_notify as kbn

ROUTED = "!routedroom:example.org"
UNROUTED = "!plainroom:example.org"

_CONFIG = {
    "gateway": {
        "profile_routes": [
            {"name": "routed", "platform": "matrix", "chat_id": ROUTED, "profile": "team-ops"},
        ],
    },
}


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    import pathlib
    monkeypatch.setattr(pathlib.Path, "home", lambda: tmp_path)
    kb.init_db()
    with kbc.connect() as conn:
        return kb.create_task(conn, title="pin card", assignee="worker")


@pytest.fixture
def routed_config(monkeypatch):
    import hermes_cli.config as cfg_mod
    monkeypatch.setattr(cfg_mod, "load_config", lambda: _CONFIG)


def _subscribe(*argv):
    parser = argparse.ArgumentParser()
    kc.build_parser(parser.add_subparsers(dest="command"))
    assert kc.kanban_command(parser.parse_args(["kanban", "notify-subscribe", *argv])) == 0


def _row(task):
    with kbc.connect() as conn:
        return kbn.list_notify_subs(conn, task)[0]


def test_pinned_profile_resolves_from_profile_routes(kanban_home, routed_config):
    assert kc._pinned_notifier_profile("matrix", ROUTED) == "team-ops"
    assert kc._pinned_notifier_profile("matrix", UNROUTED) is None


def test_pinned_profile_is_none_when_config_unreadable(kanban_home, monkeypatch):
    import hermes_cli.config as cfg_mod

    def boom():
        raise RuntimeError("no config")

    monkeypatch.setattr(cfg_mod, "load_config", boom)
    assert kc._pinned_notifier_profile("matrix", ROUTED) is None


def test_omitted_profile_stamps_the_pin_not_the_caller(kanban_home, routed_config, monkeypatch):
    monkeypatch.setenv("HERMES_PROFILE", "default")
    _subscribe(kanban_home, "--platform", "matrix", "--chat-id", ROUTED, "--chat-type", "channel")
    assert _row(kanban_home)["notifier_profile"] == "team-ops"


def test_unrouted_room_falls_back_to_the_calling_profile(kanban_home, routed_config, monkeypatch):
    monkeypatch.setenv("HERMES_PROFILE", "solo")
    _subscribe(kanban_home, "--platform", "matrix", "--chat-id", UNROUTED)
    assert _row(kanban_home)["notifier_profile"] == "solo"


def test_explicit_conflicting_stamp_warns_but_is_honored(kanban_home, routed_config, capsys):
    _subscribe(kanban_home, "--platform", "matrix", "--chat-id", ROUTED, "--notifier-profile", "wrong")
    row = _row(kanban_home)
    assert row["notifier_profile"] == "wrong"
    assert "profile_routes entry pins" in capsys.readouterr().err


def test_resubscribing_heals_a_mis_stamped_row(kanban_home, routed_config):
    """The old upsert kept a stale stamp forever; a re-subscribe must heal it."""
    _subscribe(kanban_home, "--platform", "matrix", "--chat-id", ROUTED, "--notifier-profile", "default")
    assert _row(kanban_home)["notifier_profile"] == "default"
    _subscribe(kanban_home, "--platform", "matrix", "--chat-id", ROUTED)  # omitted → pin wins
    assert _row(kanban_home)["notifier_profile"] == "team-ops"
