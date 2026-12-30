"""#121095: a named browser_exec session's harness daemon detaches with no idle exit, so it stops when the
session's own browser is released, and never under a call that is reusing it."""
import os
from pathlib import Path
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


def test_turn_cleanup_keeps_the_same_task_in_another_profile(isolated_sessions, monkeypatch, tmp_path):
    import json
    import subprocess
    from browser import session_cloud
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    monkeypatch.setattr(session_cloud, "get_cloud_provider", lambda: None)
    monkeypatch.setattr(bs, "_create_engine_session", lambda key: {
        "cdp_url": "ws://127.0.0.1:47001/devtools/browser/test", "features": {"local": True}})
    monkeypatch.setattr(bu_cli, "_attach_vault_supervisor", lambda *args: None)
    monkeypatch.setattr(bu_cli, "_find_cli", lambda: ["stand-in"])
    monkeypatch.setattr(bu_cli, "_driven_daemons", {})
    stops = []

    def run(cmd, code, env, timeout):
        if "--reload" in cmd:
            stops.append(env["BH_RUNTIME_DIR"])
        return subprocess.CompletedProcess([], 0, env["BH_RUNTIME_DIR"], "")

    monkeypatch.setattr(bu_cli, "_run_cli_killing_process_group", run)

    def in_profile(profile, cleanup=False):
        home = tmp_path / profile
        home.mkdir(exist_ok=True)
        token = set_hermes_home_override(str(home))
        try:
            if cleanup:
                return lifecycle.cleanup_browser("same")
            return json.loads(bu_cli.browser_exec("print(1)", task_id="same"))["output"]
        finally:
            reset_hermes_home_override(token)

    a, b = in_profile("one"), in_profile("two")
    assert a != b
    in_profile("one", cleanup=True)
    assert stops == [a] and len(isolated_sessions) == 1
    in_profile("two", cleanup=True)
    assert stops == [a, b] and not isolated_sessions


def test_task_session_survives_cleanup_during_a_call(isolated_sessions, monkeypatch):
    """Neither an idle sweep nor a concurrent turn cleanup should interrupt a running call."""
    import json
    import subprocess
    from browser import session_cloud

    monkeypatch.setattr(session_cloud, "get_cloud_provider", lambda: None)
    monkeypatch.setattr(bs, "_create_engine_session", lambda key: {
        "cdp_url": "ws://127.0.0.1:47001/devtools/browser/test", "features": {"local": True}})
    monkeypatch.setattr(bu_cli, "_find_cli", lambda: ["stand-in"])
    monkeypatch.setattr(bu_cli, "_attach_vault_supervisor", lambda *args: None)
    monkeypatch.setattr(bu_cli, "_driven_daemons", {})
    stopped = []
    monkeypatch.setattr(bu_cli, "_reload_daemons", stopped.extend)

    def during_call(*args):
        bs._session_last_activity["task"] = 0
        lifecycle.cleanup_inactive_sessions()
        lifecycle.cleanup_browser("task")
        assert not stopped and "task" in isolated_sessions
        return subprocess.CompletedProcess([], 0, "ok", "")

    monkeypatch.setattr(bu_cli, "_run_cli_killing_process_group", during_call)
    assert json.loads(bu_cli.browser_exec("print(1)", task_id="task"))["success"]
    lifecycle.cleanup_inactive_sessions()  # idle time starts when the long call finishes
    assert not stopped and "task" in isolated_sessions
    bs._session_last_activity["task"] = 0
    lifecycle.cleanup_inactive_sessions()
    assert len(stopped) == 1 and not isolated_sessions


def test_a_call_reusing_the_daemon_during_teardown_keeps_it(isolated_sessions, monkeypatch, tmp_path):
    """browser_exec registers the daemon it drives; teardown untracks it, then stops it outside
    ``_cleanup_lock``. A browser_exec call on that session in that gap keeps it running."""
    import json
    import sys

    from browser import supervisor as browser_supervisor

    class _NoSupervisor:
        def get_or_start(self, *a, **kw):
            return None

        def get(self, task_id):
            return None

    monkeypatch.setattr(bs, "get_session_info", lambda key: {
        "cdp_url": "ws://127.0.0.1:47000/devtools/browser/x", "features": {"local": True}})
    monkeypatch.setattr(browser_supervisor, "SUPERVISOR_REGISTRY", _NoSupervisor())
    monkeypatch.setattr("hermes_cli.config_effective.load_user_config_effective", lambda: {"browser": {}})
    monkeypatch.setattr("browser.session_cdp.resolve_cdp_override", lambda url: url)
    cli = tmp_path / "harness_stand_in.py"
    cli.write_text("import sys\nsys.stdin.read()\nprint('ok')\n", encoding="utf-8")
    monkeypatch.setattr(bu_cli, "_find_cli", lambda: [sys.executable, str(cli)])
    monkeypatch.setattr(bu_cli, "_driven_daemons", {})
    reloaded: list = []
    monkeypatch.setattr(bu_cli, "_reload_daemons", lambda ds: reloaded.extend(ds))

    def call() -> None:
        assert json.loads(bu_cli.browser_exec("print(1)", session="topic", task_id="t-gap"))["success"] is True

    call()
    [daemon] = bu_cli._driven_daemons  # registered by the call's dispatch
    stop = bu_cli.stop_released_daemons
    gap: list = []

    def new_call_in_the_gap(ds):
        gap.append(list(ds))
        call()
        stop(ds)

    monkeypatch.setattr(bu_cli, "stop_released_daemons", new_call_in_the_gap)
    info = {"session_name": "c", "features": {}, "home_key": bu_cli.hermes_home_key()}

    lifecycle.release_session_backend(bu_cli._backend_cache_key("t-gap", "topic"), info)

    assert gap == [[daemon]] and reloaded == []
    assert daemon in bu_cli._driven_daemons


def test_janitor_stops_idle_named_daemons_on_routes_without_a_session_record(isolated_sessions, monkeypatch,
                                                                              tmp_path):
    """An operator ``BU_CDP_URL`` (like ``/browser connect`` or Browser Use native cloud) creates no session
    record, so no teardown ever stops its named daemons: the janitor stops the ones idle past the inactivity
    timeout. A daemon a call is driving, the shared unnamed one, and a name a live record maps to stay."""
    import json
    import sys
    import threading

    from tests.waiting import wait_until

    monkeypatch.setenv("BU_CDP_URL", "http://127.0.0.1:47001")
    monkeypatch.setattr("hermes_cli.config_effective.load_user_config_effective", lambda: {"browser": {}})
    cli = tmp_path / "harness_stand_in.py"
    gate = tmp_path / "gate"
    cli.write_text("import os, sys, time\nsys.stdin.read()\n"
                   f"while os.environ.get('BU_NAME') == 'busy' and not os.path.exists({str(gate)!r}):\n"
                   "    time.sleep(0.05)\nprint('ok')\n", encoding="utf-8")
    monkeypatch.setattr(bu_cli, "_find_cli", lambda: [sys.executable, str(cli)])
    for name in ("_driven_daemons", "_daemon_calls_in_flight", "_daemon_last_use"):
        monkeypatch.setattr(bu_cli, name, {}, raising=False)
    from hermes_constants import get_hermes_home
    reloaded: list = []  # (daemon name, the Hermes home the stop ran under)
    monkeypatch.setattr(bu_cli, "_reload_daemons",
                        lambda ds: reloaded.extend((d[-1], str(get_hermes_home())) for d in ds))
    # Each owner's own browser.inactivity_timeout decides, never the process-wide value (0 here).
    monkeypatch.setattr(bs, "BROWSER_SESSION_INACTIVITY_TIMEOUT", 0)
    other_home = str(tmp_path / "profile-b")
    here_timeout = [3600]
    monkeypatch.setattr(bs, "_get_session_inactivity_timeout",
                        lambda: 0 if str(get_hermes_home()) == other_home else here_timeout[0])

    def call(session: str) -> None:
        assert json.loads(bu_cli.browser_exec("print(1)", session=session, task_id="t-idle"))["success"] is True

    for session in ("research", "kept", "quiet", ""):
        call(session)
    busy = threading.Thread(target=call, args=("busy",))
    busy.start()
    def busy_registered() -> bool:
        with bu_cli._driven_daemons_lock:
            return any(d[-1] == "busy" for d in bu_cli._driven_daemons)

    assert wait_until(busy_registered, timeout=30)
    here = bu_cli.hermes_home_key()
    (tmp_path / "profile-b").mkdir()
    with bu_cli._driven_daemons_lock:  # "research" belongs to another profile; the janitor runs in this one
        [research] = [d for d in bu_cli._driven_daemons if d[-1] == "research"]
        bu_cli._driven_daemons[research] = other_home
    isolated_sessions[bu_cli._backend_cache_key("t-idle", "kept")] = {"features": {}, "home_key": here}
    # A live "research" record in THIS profile does not keep the other profile's idle daemon.
    isolated_sessions[bu_cli._backend_cache_key("t-idle", "research")] = {"features": {}, "home_key": here}
    from hermes_cli.config_backend import ConfigBackendUnavailable
    scope = lifecycle._session_owner_scope

    def other_profile_down(key, *, home=None):
        if home == other_home:
            raise ConfigBackendUnavailable("profile-b's config backend is down")
        return scope(key, home=home)

    try:
        with patch.object(lifecycle, "_session_owner_scope", other_profile_down):
            lifecycle.cleanup_inactive_sessions()  # a profile that cannot be entered keeps its daemon tracked
        assert reloaded == [] and research in bu_cli._driven_daemons
        lifecycle.cleanup_inactive_sessions()
    finally:
        gate.write_text("")
        busy.join(timeout=30)

    assert reloaded == [("research", other_home)]  # stopped under its own profile, on its own timeout
    assert sorted(d[-1] for d in bu_cli._driven_daemons) == ["busy", "default", "kept", "quiet"]
    here_timeout[0] = 0  # this profile's timeout passes too, and the busy call has ended
    lifecycle.cleanup_inactive_sessions()
    assert sorted(name for name, _home in reloaded) == ["busy", "quiet", "research"]


_LEASE_IO_SITES = ("gate open", "gate lock", "lease open", "lease lock", "stamp write", "lease read", "scandir",
                   "stamp read")


def _open_fds():
    """Open descriptors of this process (None where /proc is unavailable)."""
    return len(os.listdir("/proc/self/fd")) if os.path.isdir("/proc/self/fd") else None


def _lease_io_fault(site):
    """Patch tools.browser_harness_lease so the I/O call at *site* raises OSError (every other call is real)."""
    import contextlib
    import errno

    from tools import browser_harness_lease as lease

    kinds: dict = {}
    real_open, real_lock, real_scandir, real_stat, real_utime = os.open, lease.lock_fd, os.scandir, os.stat, os.utime

    def kind_of(path):
        path = str(path)
        return "gate" if path.endswith(".expiry") else "lease" if ".lease-" in path else "other"

    def os_open(path, flags, *args, **kwargs):
        kind = kind_of(path)
        if site == f"{kind} open":
            raise OSError(errno.EMFILE, "too many open files")
        if site == "lease read" and kind == "lease" and not flags & os.O_CREAT:
            raise PermissionError(errno.EACCES, "permission denied")
        fd = real_open(path, flags, *args, **kwargs)
        kinds[fd] = kind
        return fd

    def lock(fd, *args, **kwargs):
        if site == f"{kinds.get(fd)} lock":
            raise OSError(errno.ENOLCK, "no locks available")
        return real_lock(fd, *args, **kwargs)

    def scandir(path):
        if site == "scandir":
            raise OSError(errno.EIO, "input/output error")
        return real_scandir(path)

    def stat(path, *args, **kwargs):
        if site == "stamp read" and str(path).endswith(".activity"):
            raise PermissionError(errno.EACCES, "permission denied")
        return real_stat(path, *args, **kwargs)

    def utime(path, *args, **kwargs):
        if site == "stamp write" and str(path).endswith(".activity"):
            raise OSError(errno.EIO, "input/output error")
        return real_utime(path, *args, **kwargs)

    stack = contextlib.ExitStack()
    for name, fake in (("_os_open", os_open), ("lock_fd", lock), ("_scandir", scandir), ("_stat", stat),
                       ("_utime", utime)):
        stack.enter_context(patch.object(lease, name, fake, create=True))
    return stack


def _assert_every_lease_io_error_fails_closed(tmp_path, side):
    """Generated over every I/O call site of tools.browser_harness_lease: *side* "expiry" never reads a
    daemon as idle on an injected error (with a stale lease and an old stamp, which do read as idle without
    one); *side* "acquire" raises GateBusy. Neither leaks a descriptor."""
    import time

    from tools import browser_harness_lease as lease

    pid_file = tmp_path / f"lease-io-{side}" / "bu-x.pid"
    pid_file.parent.mkdir()
    def age_stamp():
        old = time.time() - 3600
        os.utime(f"{pid_file}.activity", (old, old))

    # acquire reads neither other leases, the directory nor the stamp: its sites are the gate's, its lease's and
    # its start stamp
    for site in _LEASE_IO_SITES if side == "expiry" else _LEASE_IO_SITES[:5]:
        if side == "expiry":
            stale = lease.acquire(pid_file)  # a call that died: its lease file is left behind, unlocked
            os.close(stale.fd)
            age_stamp()
            before = _open_fds()
            with _lease_io_fault(site), lease.expiry_window(pid_file, 60) as idle:
                assert idle is False, f"expiry read the daemon as idle with {site} failing"
            assert _open_fds() == before, f"{site}: descriptor leaked"
            with lease.expiry_window(pid_file, 60) as idle:  # no fault: the residue is reclaimed, and its
                assert idle is False, site                 # call's end counts as use (activity refreshed)
            assert not list(pid_file.parent.glob("bu-x.pid.lease-*")), site
            age_stamp()
            with lease.expiry_window(pid_file, 60) as idle:  # the same daemon, unused since: idle
                assert idle is True, site
        else:
            before = _open_fds()
            with _lease_io_fault(site), pytest.raises(lease.GateBusy):
                lease.acquire(pid_file)
            assert _open_fds() == before, f"{site}: descriptor leaked"
            assert not list(pid_file.parent.glob("bu-x.pid.lease-*")), f"{site}: lease file left behind"
    if side == "expiry":  # a call whose END stamp fails: its start stamp is old, it must still count as just used
        call = lease.acquire(pid_file)
        age_stamp()
        with _lease_io_fault("stamp write"):
            lease.release(call)
        assert len(list(pid_file.parent.glob("bu-x.pid.lease-*"))) == 1, "the unstamped call left no residue"
        with lease.expiry_window(pid_file, 60) as idle:
            assert idle is False, "a daemon used a moment ago was read as idle (its end stamp had failed)"
    elif hasattr(os, "fchmod"):  # every file is owner-reopenable whatever the umask: a fresh name through
        fresh = pid_file.parent / "bu-fresh.pid"  # acquire, release, a crashed call's reclaim and a retry
        mask = os.umask(0o777)
        try:
            call = lease.acquire(fresh)
            assert os.stat(call.path).st_mode & 0o600 == 0o600
            lease.release(call)
            for name in ("expiry", "activity"):
                assert os.stat(f"{fresh}.{name}").st_mode & 0o600 == 0o600, name
            crashed = lease.acquire(fresh)
            os.close(crashed.fd)  # its process died holding it
            with lease.expiry_window(fresh, 60) as idle:  # reclaimed, its end counted as use
                assert idle is False
            assert not list(fresh.parent.glob("bu-fresh.pid.lease-*"))
            lease.release(lease.acquire(fresh))  # the retry reopens every file
        finally:
            os.umask(mask)


def test_idle_expiry_keeps_a_daemon_another_process_is_using(isolated_sessions, monkeypatch, tmp_path):
    """#121095: a named daemon is shared by every Hermes process on the profile. While a call in ANOTHER
    process holds the daemon's lease it is never stopped, and after that call it waits out the timeout from
    the shared activity stamp, not from this process's own last use."""
    import json
    import subprocess
    import sys

    monkeypatch.setenv("BU_CDP_URL", "http://127.0.0.1:47001")
    monkeypatch.setattr("hermes_cli.config_effective.load_user_config_effective", lambda: {"browser": {}})
    cli = tmp_path / "harness_stand_in.py"
    cli.write_text("import sys\nsys.stdin.read()\nprint('ok')\n", encoding="utf-8")
    monkeypatch.setattr(bu_cli, "_find_cli", lambda: [sys.executable, str(cli)])
    for name in ("_driven_daemons", "_daemon_calls_in_flight", "_daemon_last_use"):
        monkeypatch.setattr(bu_cli, name, {}, raising=False)
    reloaded: list = []
    monkeypatch.setattr(bu_cli, "_reload_daemons", lambda ds: reloaded.extend(d[-1] for d in ds))
    timeout = [0]
    monkeypatch.setattr(bs, "BROWSER_SESSION_INACTIVITY_TIMEOUT", 0)
    monkeypatch.setattr(bs, "_get_session_inactivity_timeout", lambda: timeout[0])
    assert json.loads(bu_cli.browser_exec("print(1)", session="shared", task_id="t-x"))["success"] is True
    [daemon] = list(bu_cli._driven_daemons)
    pid_file = bu_cli.harness_pid_file(bu_cli.daemon_env(bu_cli._base_subprocess_env(), daemon))
    other = subprocess.Popen(  # a second Hermes process mid-call on the same daemon
        [sys.executable, "-c", "import sys; from pathlib import Path; from tools import browser_harness_lease as l\n"
         f"lease = l.acquire(Path({str(pid_file)!r})); print('held', flush=True); sys.stdin.read(); l.release(lease)"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=str(Path(bu_cli.__file__).parents[1]))
    try:
        assert other.stdout.readline().strip() == "held"
        lifecycle.cleanup_inactive_sessions()
        assert reloaded == []  # the other process is driving it
    finally:
        other.communicate("", timeout=30)
    import time
    with bu_cli._driven_daemons_lock:  # this process last used it long ago; the other process just did
        bu_cli._daemon_last_use[daemon] = time.monotonic() - 100
    timeout[0] = 50
    lifecycle.cleanup_inactive_sessions()
    assert reloaded == []  # the shared activity stamp is fresh
    timeout[0] = 0
    lifecycle.cleanup_inactive_sessions()
    assert reloaded == ["shared"]
    _assert_every_lease_io_error_fails_closed(tmp_path, "expiry")


def test_a_call_never_starts_beside_an_expiry_stop_in_another_process(isolated_sessions, monkeypatch, tmp_path):
    """#121095: another Hermes process is stopping the daemon (it holds the expiry gate through its --reload).
    A call that cannot get the gate in time returns a retryable error and never runs; once the stop is
    over the same call runs."""
    import json
    import subprocess
    import sys

    from tools import browser_harness_lease

    monkeypatch.setenv("BU_CDP_URL", "http://127.0.0.1:47001")
    monkeypatch.setattr("hermes_cli.config_effective.load_user_config_effective", lambda: {"browser": {}})
    ran = tmp_path / "ran"
    cli = tmp_path / "harness_stand_in.py"
    cli.write_text(f"import sys\nsys.stdin.read()\nopen({str(ran)!r}, 'a').write('x')\nprint('ok')\n",
                   encoding="utf-8")
    monkeypatch.setattr(bu_cli, "_find_cli", lambda: [sys.executable, str(cli)])
    for name in ("_driven_daemons", "_daemon_calls_in_flight", "_daemon_last_use"):
        monkeypatch.setattr(bu_cli, name, {}, raising=False)
    monkeypatch.setattr(browser_harness_lease, "_GATE_WAIT_S", 0.5)
    assert json.loads(bu_cli.browser_exec("print(1)", session="shared", task_id="t-x"))["success"] is True
    [daemon] = list(bu_cli._driven_daemons)
    ran.unlink()
    pid_file = bu_cli.harness_pid_file(bu_cli.daemon_env(bu_cli._base_subprocess_env(), daemon))
    stopper = subprocess.Popen(  # a second Hermes process inside its expiry window, mid-stop
        [sys.executable, "-c", "import sys; from pathlib import Path; from tools import browser_harness_lease as l\n"
         f"with l.expiry_window(Path({str(pid_file)!r}), 0) as idle:\n    print(idle, flush=True); sys.stdin.read()"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=str(Path(bu_cli.__file__).parents[1]))
    try:
        assert stopper.stdout.readline().strip() == "True"
        result = json.loads(bu_cli.browser_exec("print(1)", session="shared", task_id="t-x"))
        assert result.get("retryable") is True and "Retry" in result["error"]
        assert not ran.exists(), "the call ran beside the stop"
        # This process cannot open the gate file, persistently (EACCES) or for a moment (EMFILE, descriptor
        # exhaustion): that proves nothing about the other process's hold, so the call is refused too.
        import errno
        real_open = browser_harness_lease._open_lock
        for code in (errno.EACCES, errno.EMFILE):
            def failing_open(path, code=code):
                if str(path).endswith(".expiry"):
                    raise OSError(code, os.strerror(code))
                return real_open(path)
            with patch.object(browser_harness_lease, "_open_lock", failing_open):
                result = json.loads(bu_cli.browser_exec("print(1)", session="shared", task_id="t-x"))
            assert result.get("retryable") is True and "cannot be opened" in result["error"], result
            assert not ran.exists(), "a call whose gate could not be opened ran beside the stop"
    finally:
        stopper.communicate("", timeout=30)
    assert json.loads(bu_cli.browser_exec("print(1)", session="shared", task_id="t-x"))["success"] is True
    assert ran.exists()
    _assert_every_lease_io_error_fails_closed(tmp_path, "acquire")


def test_failed_reload_keeps_daemon_tracked_for_retry(isolated_sessions, monkeypatch, tmp_path):
    """#121095: a failed --reload while the pid file still exists (or cannot be stat'd) keeps the daemon
    tracked and backs off so a later eligible janitor sweep retries instead of leaking it; ENOENT or a
    later successful --reload untracks it cleanly."""
    import sys
    import time

    from tools import browser_harness_lease as hl

    for attr in ("_driven_daemons", "_daemon_calls_in_flight", "_daemon_last_use"):
        monkeypatch.setattr(bu_cli, attr, {}, raising=False)

    pid_file = tmp_path / "rt" / "retry-me.pid"
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    pid_file.write_text("12345", encoding="utf-8")
    hl.release(hl.acquire(pid_file))
    os.utime(f"{pid_file}.activity", (time.time() - 120, time.time() - 120))

    daemon = (str(pid_file.parent), "retry-me")
    monkeypatch.setattr(bu_cli, "harness_pid_file", lambda env: pid_file)
    with bu_cli._driven_daemons_lock:
        bu_cli._driven_daemons[daemon] = bu_cli.hermes_home_key()
        bu_cli._daemon_last_use[daemon] = 0.0

    # Real failing CLI subprocess (nonzero exit) while pid_file still exists must keep tracking.
    bad_cli = tmp_path / "bad_cli.py"
    bad_cli.write_text("import sys\nsys.exit(1)\n", encoding="utf-8")
    with monkeypatch.context() as mp:
        mp.setattr(bu_cli, "_find_cli", lambda: [sys.executable, str(bad_cli)])
        assert bu_cli.expire_idle_daemon(daemon, 10.0) is False
        assert daemon in bu_cli._driven_daemons
        # Backoff: _daemon_last_use was pushed forward so an immediate retry skips --reload altogether.
        assert bu_cli._daemon_last_use[daemon] > 0.0
        mp.setattr(bu_cli, "_reload_daemons", lambda ds: (_ for _ in ()).throw(AssertionError("backoff skipped")))
        assert bu_cli.expire_idle_daemon(daemon, 10.0) is False

    # Non-ENOENT OSError on pid_file.stat() after a failed --reload must also keep tracking and back off.
    with bu_cli._driven_daemons_lock:
        bu_cli._daemon_last_use[daemon] = 0.0
    real_stat = Path.stat
    with monkeypatch.context() as mp:
        mp.setattr(bu_cli, "_reload_daemons", lambda ds: False)
        mp.setattr(
            Path,
            "stat",
            lambda self, *a, **kw: (_ for _ in ()).throw(PermissionError("denied"))
            if self == pid_file
            else real_stat(self, *a, **kw),
        )
        assert bu_cli.expire_idle_daemon(daemon, 10.0) is False
        assert daemon in bu_cli._driven_daemons
        assert bu_cli._daemon_last_use[daemon] > 0.0

    # Once idle_s elapses and --reload succeeds on the retry sweep, the daemon is untracked.
    with bu_cli._driven_daemons_lock:
        bu_cli._daemon_last_use[daemon] = 0.0
    good_cli = tmp_path / "good_cli.py"
    good_cli.write_text("import sys\nsys.exit(0)\n", encoding="utf-8")
    with monkeypatch.context() as mp:
        mp.setattr(bu_cli, "_find_cli", lambda: [sys.executable, str(good_cli)])
        assert bu_cli.expire_idle_daemon(daemon, 10.0) is True
        assert daemon not in bu_cli._driven_daemons

    # If --reload fails but pid_file is already ENOENT, the daemon is gone and untracks cleanly.
    pid_file.unlink()
    with bu_cli._driven_daemons_lock:
        bu_cli._driven_daemons[daemon] = bu_cli.hermes_home_key()
        bu_cli._daemon_last_use[daemon] = 0.0
    with monkeypatch.context() as mp:
        mp.setattr(bu_cli, "_reload_daemons", lambda ds: False)
        assert bu_cli.expire_idle_daemon(daemon, 10.0) is True
        assert daemon not in bu_cli._driven_daemons


def test_expiry_window_sees_concurrent_owner_case_variant_lease(isolated_sessions, monkeypatch, tmp_path):
    """#121095: a concurrent process holding a case-variant lease (e.g. Demo vs demo on a case-insensitive
    volume where both share the same .expiry gate inode) blocks idle expiry, while distinct gates stay
    isolated and non-ENOENT samefile errors fail closed."""
    import subprocess
    import sys
    import time

    from tools import browser_harness_lease as hl

    # 1. Case-variant lease: blocks only if the gates share an inode; distinct gates stay isolated.
    rt_distinct = tmp_path / "distinct"
    rt_distinct.mkdir(parents=True, exist_ok=True)
    lower_pid = rt_distinct / "demo.pid"
    upper_pid = rt_distinct / "Demo.pid"
    hl.release(hl.acquire(lower_pid))
    other = subprocess.Popen(
        [sys.executable, "-c",
         "import sys; from pathlib import Path; from tools import browser_harness_lease as l\n"
         f"lease = l.acquire(Path({str(upper_pid)!r})); print('held', flush=True); sys.stdin.read(); l.release(lease)"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=str(Path(bu_cli.__file__).parents[1]),
    )
    try:
        assert other.stdout is not None
        assert other.stdout.readline().strip() == "held"
        # Age after acquire() so on case-insensitive volumes a False result proves lease matching, not fresh activity.
        os.utime(f"{lower_pid}.activity", (time.time() - 120, time.time() - 120))
        same_fs = False
        try:
            same_fs = os.path.samefile(Path(f"{lower_pid}.expiry"), Path(f"{upper_pid}.expiry"))
        except OSError:
            same_fs = False
        with hl.expiry_window(lower_pid, 10.0) as idle:
            assert idle is (not same_fs)
        # Non-ENOENT samefile error on a case-variant lease must fail closed.
        with monkeypatch.context() as mp:
            mp.setattr(hl, "_samefile", lambda *a, **kw: (_ for _ in ()).throw(PermissionError("denied")))
            with hl.expiry_window(lower_pid, 10.0) as idle:
                assert idle is False
    finally:
        other.communicate("", timeout=30)

    # 2. Shared expiry gate inode (case-insensitive FS / hardlinked gate): concurrent Demo blocks demo.
    rt_shared = tmp_path / "shared"
    rt_shared.mkdir(parents=True, exist_ok=True)
    s_lower = rt_shared / "demo.pid"
    s_upper = rt_shared / "Demo.pid"
    lower_gate, upper_gate = Path(f"{s_lower}.expiry"), Path(f"{s_upper}.expiry")
    lower_act, upper_act = Path(f"{s_lower}.activity"), Path(f"{s_upper}.activity")
    lower_gate.touch()
    lower_act.touch()
    if not upper_gate.exists():
        os.link(lower_gate, upper_gate)
    if not upper_act.exists():
        os.link(lower_act, upper_act)
    holder = subprocess.Popen(
        [sys.executable, "-c",
         "import sys; from pathlib import Path; from tools import browser_harness_lease as l\n"
         f"lease = l.acquire(Path({str(s_upper)!r})); print('held', flush=True); sys.stdin.read(); l.release(lease)"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=str(Path(bu_cli.__file__).parents[1]),
    )
    try:
        assert holder.stdout is not None
        assert holder.stdout.readline().strip() == "held"
        os.utime(lower_act, (time.time() - 120, time.time() - 120))
        with hl.expiry_window(s_lower, 10.0) as idle:
            assert idle is False, "missed concurrent owner's case-variant lease on shared gate inode"
    finally:
        holder.communicate("", timeout=30)
    os.utime(lower_act, (time.time() - 120, time.time() - 120))
    with hl.expiry_window(s_lower, 10.0) as idle:
        assert idle is True
