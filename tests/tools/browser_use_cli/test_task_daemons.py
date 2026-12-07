"""Unnamed ``browser_exec`` calls drive their task's own harness daemon (#141692).

The harness names a daemon by ``BU_NAME`` alone and an unnamed call used to leave it unset, so every
concurrent conversation of one profile drove the same ``default`` daemon: it latched the first task's
browser, and the other task read and acted on that task's page. The fake CLI below mimics harness 0.1.13:
one daemon per ``BU_NAME`` latches the endpoint and page of the call that started it; a non-default daemon
opens a dedicated tab, which ``--reload`` closes when it stops the daemon.
"""
import json
import re
import stat
import time
from types import SimpleNamespace

import pytest

import tools.browser_use_cli as bu_cli
from browser import session as bs
from browser import session_cloud as bs_cloud
from browser.session_lifecycle import cleanup_browser, cleanup_inactive_sessions

pytestmark = pytest.mark.platforms("posix")  # the fake harness is a #!/bin/sh script


def _local_session(key, **extra):
    """The local route's session for ``key``: one packaged Chromium per key (never a real launch)."""
    info = bs._active_sessions.setdefault(key, {
        "cdp_url": f"ws://127.0.0.1:47000/devtools/browser/{key}", "features": {"local": True}, **extra})
    bs._session_last_activity[key] = time.time()
    return info


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    for var in ("BU_NAME", "BU_AUTOSPAWN", "BU_CDP_WS", "BU_CDP_URL", "BROWSER_USE_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(bu_cli, "_driven_daemons", {})
    monkeypatch.setattr(bu_cli, "_task_daemons", {})
    monkeypatch.setattr(bu_cli, "_stopping_daemons", set())
    monkeypatch.setattr(bu_cli, "_idle_sweep", {})
    monkeypatch.setattr(bs, "_active_sessions", {})
    monkeypatch.setattr(bs, "_session_last_activity", {})
    monkeypatch.setattr(bs, "BROWSER_SESSION_INACTIVITY_TIMEOUT", 120)
    monkeypatch.setattr(bs_cloud, "get_cloud_provider", lambda: None)
    monkeypatch.setattr("browser.session_cdp.get_cdp_override", lambda: "")
    monkeypatch.setattr("browser.session_cdp.resolve_cdp_override", lambda url: url)
    monkeypatch.setattr(bs, "get_session_info", _local_session)
    monkeypatch.setattr(bu_cli, "_attach_vault_supervisor", lambda env, task_id: None)
    monkeypatch.setattr(bu_cli, "_record_driven_tab", lambda env, task_id: None)
    bs_cloud.reset_caches()
    yield
    if sweep := bu_cli._idle_sweep.pop("handle", None):
        sweep.cancel()
    bs_cloud.reset_caches()


@pytest.fixture
def harness(tmp_path, monkeypatch):
    """A fake harness: ``daemon-<BU_NAME>`` latches the first call's endpoint and page (the last code
    line); every call prints the daemon it drove and what that daemon latched. ``tabs`` lists the open
    tabs the daemons created."""
    script = tmp_path / "browser-use"
    script.write_text(f'''#!/bin/sh
name="${{BU_NAME:-default}}"
latch="{tmp_path}/daemon-$name"
tabs="{tmp_path}/tabs"
touch "$tabs"
if [ "${{1:-}}" = "--reload" ]; then
  echo "$name" >> "{tmp_path}/reloaded"; rm -f "$latch"
  grep -vx "dedicated-$name" "$tabs" > "$tabs.new"; mv "$tabs.new" "$tabs"; exit 0
fi
code=$(cat)
if [ ! -f "$latch" ]; then
  printf '%s %s\\n' "$BU_CDP_WS$BU_CDP_URL" "$(printf '%s\\n' "$code" | tail -n 1)" > "$latch"
  [ "$name" = default ] || echo "dedicated-$name" >> "$tabs"
fi
case "$code" in *Target.createTarget*) echo "preamble-$name" >> "$tabs" ;; esac
echo "daemon=$name"
cat "$latch"
''', encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(bu_cli, "_find_cli", lambda: [str(script)])
    return tmp_path


def _exec(code, **kw):
    result = json.loads(bu_cli.browser_exec(code, **kw))
    assert result["success"] is True, result
    return result["output"]


def _daemon(output):
    return output.splitlines()[0].removeprefix("daemon=")


def _page(output):
    return output.splitlines()[1].split(" ", 1)[-1]


def _tabs(harness):
    return (harness / "tabs").read_text().split()


def _reloaded(harness):
    path = harness / "reloaded"
    return path.read_text().split() if path.exists() else []


SHARED_CDP = "http://127.0.0.1:9222"


def test_concurrent_tasks_never_drive_each_others_browser(harness):
    """Local Chromium: each task has its own browser, and now its own daemon attached to it."""
    out_a = _exec("print('page-A')", task_id="chat-a")
    out_b = _exec("print('page-B')", task_id="chat-b")

    assert out_a.splitlines()[1] == "ws://127.0.0.1:47000/devtools/browser/chat-a print('page-A')"
    assert out_b.splitlines()[1] == "ws://127.0.0.1:47000/devtools/browser/chat-b print('page-B')"
    assert _daemon(out_a) != _daemon(out_b)
    # Stable within a task and a valid harness BU_NAME, but outside the `session` namespace, so no model
    # chosen session can name another task's daemon; named and task-less calls keep theirs.
    assert _daemon(_exec("print('again')", task_id="chat-a")) == _daemon(out_a)
    assert re.fullmatch(r"[A-Za-z0-9_-]{1,64}", _daemon(out_a))
    assert not bu_cli._SESSION_RE.match(_daemon(out_a))
    assert _daemon(_exec("print(1)", session="r7k2", task_id="chat-a")) == "r7k2"
    assert _daemon(_exec("print(1)")) == "default"


def test_shared_browser_gives_each_task_its_own_tab(harness, monkeypatch):
    """One /browser connect browser for everyone: distinct daemons, each on the dedicated tab the harness
    opens for it. The own-tab preamble would open a second tab that no daemon stop ever closes."""
    monkeypatch.setattr("browser.session_cdp.get_cdp_override", lambda: SHARED_CDP)
    out_a = _exec("print('page-A')", task_id="chat-a")
    out_b = _exec("print('page-B')", task_id="chat-b")

    assert (_page(out_a), _page(out_b)) == ("print('page-A')", "print('page-B')")
    assert sorted(_tabs(harness)) == sorted([f"dedicated-{_daemon(out_a)}", f"dedicated-{_daemon(out_b)}"])


@pytest.mark.parametrize("shared_profile", [False, True], ids=["fresh_profile", "persistent_profile"])
def test_cleanup_browser_stops_only_that_tasks_daemon(harness, monkeypatch, shared_profile):
    """Per-turn cleanup releases the task's browser and stops its daemon with it, so daemons do not pile
    up one per conversation."""
    monkeypatch.setattr(bs, "get_session_info", lambda key: _local_session(key, shared_profile=shared_profile))
    daemon_a = _daemon(_exec("print('page-A')", task_id="chat-a"))
    daemon_b = _daemon(_exec("print('page-B')", task_id="chat-b"))

    cleanup_browser("chat-a")
    cleanup_browser("chat-a")  # idempotent: nothing left to stop

    assert _reloaded(harness) == [daemon_a]
    assert _tabs(harness) == [f"dedicated-{daemon_b}"]
    # The next turn of the same conversation starts a fresh daemon on its browser.
    assert _page(_exec("print('page-A2')", task_id="chat-a")) == "print('page-A2')"


def test_headed_mode_stops_the_daemon_once_the_janitor_reaps_its_browser(harness, monkeypatch):
    """Headed mode skips per-turn cleanup and leaves idle browsers to the inactivity janitor: when it reaps
    the task's browser (the Bot Desktop one included), the sweep stops the daemon and closes its tab, instead
    of keeping one daemon per conversation the gateway served."""
    monkeypatch.setattr(bs_cloud, "is_headed_mode", lambda: True)
    monkeypatch.setattr(bs, "get_session_info", lambda key: _local_session(key, shared_profile=True))
    daemon = _daemon(_exec("print('page-1')", task_id="chat-a"))

    bu_cli._stop_idle_task_daemons()
    assert _reloaded(harness) == []  # its browser is still up
    bs._session_last_activity["chat-a"] -= 121
    cleanup_inactive_sessions()
    bu_cli._stop_idle_task_daemons()

    assert _reloaded(harness) == [daemon]
    assert _tabs(harness) == []
    assert bu_cli._idle_sweep == {}  # nothing left to sweep: the sweep retires


@pytest.fixture(params=["operator_endpoint", "cdp_override", "real_profile", "browser_use_cloud"])
def outliving_browser(request, monkeypatch):
    """A browser that per-turn cleanup leaves up: an operator BU_CDP_* or /browser connect endpoint, the
    real-profile browser, or the Browser Use cloud browser the daemon itself owns (BU_AUTOSPAWN)."""
    if request.param == "operator_endpoint":
        monkeypatch.setenv("BU_CDP_URL", SHARED_CDP)
    elif request.param == "cdp_override":
        monkeypatch.setattr("browser.session_cdp.get_cdp_override", lambda: SHARED_CDP)
    elif request.param == "real_profile":
        monkeypatch.setattr(bs, "get_session_info", lambda key: _local_session(
            key, shared_profile=True, features={"local": True, "real_profile": True}))
    else:
        monkeypatch.setenv("BROWSER_USE_API_KEY", "bu-key")
        monkeypatch.setattr(bs_cloud, "get_cloud_provider", lambda: SimpleNamespace(name="browser-use"))
    return request.param


def test_outliving_browser_keeps_the_page_until_idle_after_the_turn(harness, outliving_browser):
    """The task's daemon keeps its page across turns, never stops mid-turn however long the turn runs, and
    stops (closing its tab, or its cloud browser) once browser.inactivity_timeout passes after the turn with
    no call, so a long-running gateway keeps no daemon per conversation it ever served."""
    daemon = _daemon(_exec("print('page-1')", task_id="chat-a"))
    bu_cli._stop_idle_task_daemons(now=time.monotonic() + 10**6)  # mid-turn: the turn has not released it
    cleanup_browser("chat-a")
    assert _page(_exec("print('page-2')", task_id="chat-a")) == "print('page-1')"
    cleanup_browser("chat-a")

    bu_cli._stop_idle_task_daemons(now=time.monotonic() + 60)
    assert _reloaded(harness) == []
    bu_cli._stop_idle_task_daemons(now=time.monotonic() + 121)
    assert _reloaded(harness) == [daemon]
    assert _tabs(harness) == []
    assert bu_cli._idle_sweep == {}
    # The next turn starts a fresh daemon.
    assert _page(_exec("print('page-3')", task_id="chat-a")) == "print('page-3')"
