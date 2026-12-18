"""#121095: a named browser_exec session's harness daemon detaches with no idle exit, so it stops when the
session's own browser is released, and never under a call that is reusing it."""
from unittest.mock import patch

import pytest

from browser import launcher
from browser import session as bs
from browser import session_lifecycle as lifecycle
from tools import browser_use_cli as bu_cli


@pytest.fixture
def isolated_sessions(monkeypatch):
    for name in ("_active_sessions", "_session_last_activity", "_session_owner_homes", "_cleanup_failures"):
        monkeypatch.setattr(bs, name, {})
    monkeypatch.setattr(launcher, "_browsers", {})
    monkeypatch.setattr(lifecycle, "start_cleanup_thread", lambda: None)
    return bs._active_sessions


class TestPrivateSessionDaemonTeardown:
    def test_janitor_stops_the_named_daemon_of_a_browser_it_closes(self, isolated_sessions, monkeypatch):
        """#121095: a named session's harness daemon detaches with no idle exit. When the janitor closes the
        session's own browser (private Chromium, a cloud browser) in an owner that stays up, its daemon stops
        too; a race loser released while the winner holds the key, and a live session, keep theirs."""
        daemons = {name: ("/rt", "1", "/tmp-x", "1", name) for name in ("priv", "cloud", "live")}
        reloaded: list = []
        monkeypatch.setattr(bu_cli, "_driven_daemons", {d: "home1" for d in daemons.values()})
        monkeypatch.setattr(bu_cli, "_reload_daemons", lambda ds: reloaded.extend(ds))
        monkeypatch.setattr(bs, "BROWSER_SESSION_INACTIVITY_TIMEOUT", 60)
        private = {"session_name": "p", "launcher_key": "bu-named-priv", "features": {"local": True},
                   "home_key": "home1"}
        cloud = {"session_name": "c", "features": {}, "home_key": "home1"}
        records = {"bu-named-priv": private, "bu-named-cloud": cloud,
                   "bu-named-live": {"session_name": "l", "launcher_key": "bu-named-live", "features": {"local": True},
                                     "home_key": "home1"}}
        isolated_sessions.update(records)
        bs._session_last_activity.update({"bu-named-priv": 1.0, "bu-named-cloud": 1.0, "bu-named-live": 9e12})

        with patch("browser.launcher.stop_browser") as stop_browser:
            lifecycle.release_session_backend("bu-named-cloud", dict(cloud))  # unpublished race loser
            assert reloaded == []
            lifecycle.cleanup_inactive_sessions()

        assert sorted(reloaded) == sorted([daemons["priv"], daemons["cloud"]])
        assert list(bu_cli._driven_daemons) == [daemons["live"]]
        stop_browser.assert_called_once_with("bu-named-priv")


def test_a_call_reusing_the_daemon_during_teardown_keeps_it(isolated_sessions, monkeypatch):
    """The teardown untracks the daemon, then stops it outside ``_cleanup_lock``; a call that publishes the
    session again and registers the daemon in that gap keeps it running."""
    daemon = ("/rt", "1", "/tmp-x", "1", "topic")
    reloaded: list = []
    monkeypatch.setattr(bu_cli, "_driven_daemons", {daemon: "home1"})
    monkeypatch.setattr(bu_cli, "_reload_daemons", lambda ds: reloaded.extend(ds))
    stop = bu_cli.stop_released_daemons

    def new_call_in_the_gap(ds):
        bu_cli.register_driven_daemon(daemon)
        stop(ds)

    monkeypatch.setattr(bu_cli, "stop_released_daemons", new_call_in_the_gap)
    info = {"session_name": "c", "features": {}, "home_key": "home1"}

    lifecycle.release_session_backend("bu-named-topic", info)

    assert reloaded == []
    assert daemon in bu_cli._driven_daemons
