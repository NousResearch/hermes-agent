"""Browser Use harness daemons die with the Hermes process that drove them.

The harness detaches its daemon on purpose (``start_new_session``) so a session persists across
``browser_exec`` calls; that also made it outlive a SIGKILLed / OOM-killed Hermes forever (#121095).
browser_exec now hands the daemon's process group to the per-process owner-death supervisor. These
tests drive the real registration seam against a real detached stand-in daemon.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from hermes_cli import process_identity
from tests.waiting import wait_until
from tools import browser_use_cli


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)  # windows-footgun: ok — posix-marked test
    except (ProcessLookupError, PermissionError):  # macOS: EPERM for a group left with only zombies
        return False
    return True

pytestmark = pytest.mark.platforms("posix")

# A stand-in harness daemon: the real module name on argv (the identity check reads argv), detached
# into its own session exactly like browser_harness._ipc.spawn_kwargs() does.
_DAEMON_PKG = "browser_harness_standin"


def _spawn_daemon(tmp_path: Path, tag: dict) -> subprocess.Popen:
    """Start the stand-in and return once its exec has finished. Popen can return while the kernel is
    still setting up the new image (a vfork parent resumes at exec), and /proc/<pid>/cmdline reads
    empty until then: the identity check rightly answers "nothing to own yet". A real harness daemon
    publishes its own pid file from inside the running module, so it never hits that window."""
    import psutil

    proc = subprocess.Popen([sys.executable, "-m", "browser_harness.daemon"], cwd=str(tmp_path / "pkgroot"),
                            stdin=subprocess.DEVNULL, start_new_session=True, env={**os.environ, **tag})
    try:
        wait_until(lambda: "browser_harness.daemon" in psutil.Process(proc.pid).cmdline(), what="the daemon's exec")
    except BaseException:
        proc.kill()  # no caller ever sees proc, so nothing else would reap the detached stand-in
        proc.wait()
        raise
    return proc


@pytest.fixture
def fake_daemon(tmp_path):
    pkg = tmp_path / "pkgroot" / "browser_harness"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "daemon.py").write_text("import time\ntime.sleep(300)\n", encoding="utf-8")
    proc = _spawn_daemon(tmp_path, process_identity.spawn_env("browser-harness-daemon"))
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    yield proc, runtime
    if proc.poll() is None:
        proc.kill()
    proc.wait(timeout=10)


@pytest.fixture
def registered(monkeypatch):
    calls = []
    monkeypatch.setattr(browser_use_cli, "release_process_group_once_empty",
                        lambda pgid, **kw: calls.append(("unregister", [pgid])))
    for verb, name in (("register", "own_process_groups"),):
        monkeypatch.setattr(browser_use_cli, name, lambda pgids, verb=verb: calls.append((verb, list(pgids))))
    monkeypatch.setattr(browser_use_cli, "register_child", lambda pid, purpose: None)
    monkeypatch.setattr(browser_use_cli, "_owned_daemon_groups", {})
    return calls


def _publish(runtime: Path, stem: str, pid: int, json_record: bool = True) -> None:
    body = json.dumps({"pid": pid, "started": 1}) if json_record else str(pid)
    (runtime / f"{stem}.pid").write_text(body, encoding="utf-8")


@pytest.mark.parametrize("json_record", [True, False])
def test_the_driven_daemon_is_handed_to_the_supervisor_once(fake_daemon, registered, json_record):
    proc, runtime = fake_daemon
    _publish(runtime, "bu", proc.pid, json_record)  # BH_RUNTIME_DIR isolates one daemon: stem "bu"
    env = {"BH_RUNTIME_DIR": str(runtime), "BU_NAME": "work"}

    browser_use_cli._own_harness_daemon(env)
    browser_use_cli._own_harness_daemon(env)  # every browser_exec call re-checks; register once

    assert registered == [("register", [proc.pid])]


def test_a_daemon_the_pinned_harness_launcher_starts_is_still_owned(tmp_path, registered, monkeypatch):
    """browser_exec's harness launcher starts the daemon through its own bootstrap, which holds it to the approved
    workspace .env (browser/harness_launcher.py). The argv keeps ``-m browser_harness.daemon``, so the identity
    check still hands that daemon to the supervisor."""
    import psutil

    from browser import harness_launcher

    pkg = tmp_path / "pkgroot" / "browser_harness"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "paths.py").write_text(f"import pathlib\ndef workspace_dir():\n    return pathlib.Path({str(tmp_path)!r})\n",
                                  encoding="utf-8")
    (pkg / "daemon.py").write_text("import time\ntime.sleep(300)\n", encoding="utf-8")
    monkeypatch.setattr(subprocess, "Popen", subprocess.Popen)  # the launcher replaces it; restored after the test
    harness_launcher._pin_daemon({".env": None})
    proc = _spawn_daemon(tmp_path, process_identity.spawn_env("browser-harness-daemon"))
    try:
        assert "-c" in psutil.Process(proc.pid).cmdline()  # started through the launcher's bootstrap
        runtime = tmp_path / "runtime"
        runtime.mkdir()
        _publish(runtime, "bu", proc.pid)
        assert browser_use_cli._own_harness_daemon({"BH_RUNTIME_DIR": str(runtime), "BU_NAME": "work"}) is True
        assert registered == [("register", [proc.pid])]
    finally:
        proc.kill()
        proc.wait(timeout=10)


def test_an_owned_harness_daemon_is_not_re_verified_and_a_replacement_releases_the_old_group(
        fake_daemon, registered, monkeypatch):
    proc, runtime = fake_daemon
    _publish(runtime, "bu", proc.pid)
    env = {"BH_RUNTIME_DIR": str(runtime), "BU_NAME": "work"}
    browser_use_cli._own_harness_daemon(env)

    def _never(*_a):
        raise AssertionError("an already-owned daemon was re-verified")
    monkeypatch.setattr(browser_use_cli, "spawned_by_this_process", _never)
    browser_use_cli._own_harness_daemon(env)  # steady state: one pid-file read
    assert registered == [("register", [proc.pid])]

    earlier = subprocess.Popen([sys.executable, "-c", ""], stdin=subprocess.DEVNULL, start_new_session=True)
    earlier.wait(timeout=10)  # an earlier daemon of this identity, gone: its group is empty
    browser_use_cli._owned_daemon_groups[browser_use_cli.daemon_identity(env)] = earlier.pid
    monkeypatch.setattr(browser_use_cli, "spawned_by_this_process", lambda pid: True)
    browser_use_cli._own_harness_daemon(env)
    assert registered[1:] == [("register", [proc.pid]), ("unregister", [earlier.pid])]


def test_a_pid_file_naming_something_else_is_never_registered(tmp_path, registered):
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    # A live process of ours that is NOT a harness daemon (and not a session leader): a stale or
    # planted pid file must never hand its group to the supervisor.
    stranger = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], stdin=subprocess.DEVNULL)
    try:
        _publish(runtime, "bu-default", stranger.pid)
        browser_use_cli._own_harness_daemon({"XDG_CONFIG_HOME": str(tmp_path / "x"), "BH_HOME": str(runtime.parent)})
        browser_use_cli._own_harness_daemon({"BH_RUNTIME_DIR": str(runtime), "BH_RUNTIME_DIR_SHARED": "1"})
    finally:
        stranger.kill()
        stranger.wait(timeout=10)
    assert registered == []


def test_stopping_the_daemons_releases_their_groups(monkeypatch, registered):
    daemon = browser_use_cli.daemon_identity({"BU_NAME": "work"})
    browser_use_cli._owned_daemon_groups.update({daemon: 4242})
    monkeypatch.setattr(browser_use_cli, "_driven_daemons", {daemon: "home"})
    monkeypatch.setattr(browser_use_cli, "_find_cli", lambda: ["browser-harness"])
    monkeypatch.setattr(browser_use_cli, "_base_subprocess_env", dict)
    monkeypatch.setattr(browser_use_cli, "_run_cli_killing_process_group", lambda *a: None)

    browser_use_cli.stop_harness_daemons()

    assert registered == [("unregister", [4242])]
    assert browser_use_cli._owned_daemon_groups == {}


def _shared_runtime(tmp_path) -> tuple[Path, dict]:
    """A runtime dir shared between names (``bu-<BU_NAME>.pid``) and the env naming it, so a daemon
    identity built from that env carries the dir."""
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    return runtime, {"BH_RUNTIME_DIR": str(runtime), "BH_RUNTIME_DIR_SHARED": "1"}


_PUBLISHING_DAEMON = (  # publishes its own pid file from inside the running module, as the real harness does
    "import json, os, sys, time\n"
    "tmp = sys.argv[1] + '.tmp'\n"
    "open(tmp, 'w', encoding='utf-8').write(json.dumps({'pid': os.getpid()}))\n"  # windows-footgun: ok — a write
    "os.replace(tmp, sys.argv[1])\n"
    "time.sleep(300)\n"
)


def _start_owner(tmp_path: Path, daemon_body: str, ready_s: float) -> tuple[subprocess.Popen, int]:
    """A Hermes stand-in that starts a detached harness daemon and owns it once the daemon is ready;
    returns the owner and the daemon pid. The pid comes first, so the test can reap the daemon
    whatever happens next. Readiness is the daemon's own pid file plus the real identity check
    passing: before its exec the daemon's argv reads empty and there is nothing to own yet. A setup
    that never gets there kills and reaps the daemon before failing, so it never outlives the owner."""
    pkg = tmp_path / "pkgroot" / "browser_harness"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "daemon.py").write_text(daemon_body, encoding="utf-8")
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    owner_src = (
        "import subprocess, sys, time\n"
        "from tools import browser_use_cli\n"
        f"d = subprocess.Popen([sys.executable, '-m', 'browser_harness.daemon', {str(runtime / 'bu.pid')!r}],"
        f" cwd={str(tmp_path / 'pkgroot')!r}, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,"
        # The real daemon imports from the harness's site dir on PYTHONPATH: PYTHONSAFEPATH keeps cwd off sys.path.
        f" start_new_session=True, env={{**browser_use_cli._base_subprocess_env(), 'PYTHONPATH': {str(tmp_path / 'pkgroot')!r}}})\n"
        "print(d.pid, flush=True)\n"
        "try:\n"
        f"    deadline = time.monotonic() + {ready_s!r}\n"
        f"    while browser_use_cli._own_harness_daemon({{'BH_RUNTIME_DIR': {str(runtime)!r}}}) is not True:\n"
        "        if d.poll() is not None or time.monotonic() > deadline:\n"
        "            raise SystemExit('the harness daemon never became ownable')\n"
        "        time.sleep(0.01)\n"
        "except BaseException:\n"
        "    d.kill()\n"
        "    d.wait()\n"
        "    raise\n"
        "print('owned', flush=True)\n"
        "time.sleep(300)\n"
    )
    env = dict(os.environ, HERMES_HOME=str(tmp_path / "home"), PYTHONPATH=str(Path(__file__).resolve().parents[2]))
    owner = subprocess.Popen([sys.executable, "-c", owner_src], env=env, stdin=subprocess.DEVNULL,
                             stdout=subprocess.PIPE, text=True)
    try:
        return owner, int(owner.stdout.readline())
    except BaseException:
        owner.kill()
        owner.wait(timeout=10)
        raise


def _reap(owner: subprocess.Popen, daemon_pid: int) -> None:
    try:
        os.killpg(daemon_pid, 9)  # windows-footgun: ok — posix-marked test
    except (ProcessLookupError, PermissionError):
        pass
    if owner.poll() is None:
        owner.kill()
    owner.wait(timeout=10)
    process_identity._supervised_pgids.clear()


@pytest.mark.live_system_guard_bypass
def test_a_sigkilled_owner_takes_its_harness_daemon_with_it(tmp_path):
    """End to end through the real supervisor: the owner registers its detached daemon, then dies
    by SIGKILL (no Python cleanup runs), and the daemon must go with it."""
    owner, daemon_pid = _start_owner(tmp_path, _PUBLISHING_DAEMON, ready_s=60)
    try:
        assert owner.stdout.readline().strip() == "owned"
        owner.kill()
        owner.wait(timeout=10)
        wait_until(lambda: not _group_alive(daemon_pid), timeout=15,
                   what="the harness daemon to die with the kill -9'd Hermes process that drove it")
    finally:
        _reap(owner, daemon_pid)


@pytest.mark.live_system_guard_bypass
def test_a_daemon_that_never_becomes_ownable_is_reaped_by_the_failed_setup(tmp_path):
    """The other side of waiting for readiness: a daemon that never publishes its pid must not be
    left running detached when the owner gives up on it."""
    owner, daemon_pid = _start_owner(tmp_path, "import time\ntime.sleep(300)\n", ready_s=0.5)
    try:
        assert owner.wait(timeout=30) != 0 and owner.stdout.read() == ""  # failed, never owned
        assert not _group_alive(daemon_pid), "the failed setup left its harness daemon running"
    finally:
        _reap(owner, daemon_pid)


def test_a_daemon_another_live_hermes_started_on_the_same_name_is_never_registered(tmp_path, registered):
    """Two Hermes processes on the default BU_NAME read the same bu-default.pid. The daemon belongs
    to the one whose CLI started it: the other must not hand it to its supervisor, or that Hermes
    dying would kill a browser session the first still uses."""
    pkg = tmp_path / "pkgroot" / "browser_harness"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "daemon.py").write_text("import time\ntime.sleep(300)\n", encoding="utf-8")
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    other_hermes = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE)
    daemon = None
    try:
        tag = process_identity.spawn_env("browser-harness-daemon")
        tag[process_identity.SPAWN_ENV_VAR] = tag[process_identity.SPAWN_ENV_VAR].replace(
            f":{os.getpid()}:", f":{other_hermes.pid}:")
        daemon = _spawn_daemon(tmp_path, tag)
        _publish(runtime, "bu-default", daemon.pid)
        # The in-call check stops too, instead of re-checking a daemon that is never ours every tick.
        assert browser_use_cli._own_harness_daemon_until_owned({"BH_HOME": str(runtime.parent)}) is False
        assert registered == []
    finally:
        if daemon is not None:
            daemon.kill()
            daemon.wait(timeout=10)
        other_hermes.stdin.close()
        other_hermes.wait(timeout=10)


def test_a_long_first_browser_exec_owns_its_daemon_before_the_call_returns(monkeypatch):
    """The first call starts the daemon and may run for minutes (navigation, user code). Its daemon
    must reach the supervisor during the call, or a Hermes killed mid-call leaves it running."""
    import threading

    owned_during_call = threading.Event()
    running = threading.Event()
    monkeypatch.setattr(browser_use_cli, "_own_harness_daemon",
                        lambda env: running.is_set() and owned_during_call.set())

    def run_cli(*_args):
        running.set()
        owned_during_call.wait(10)  # the CLI is still "running" until the daemon was owned
        running.clear()
        return subprocess.CompletedProcess([], 0, "ok", "")

    monkeypatch.setattr(browser_use_cli, "_find_cli", lambda: ["browser-use"])
    monkeypatch.setattr(browser_use_cli, "_base_subprocess_env", dict)
    monkeypatch.setattr(browser_use_cli, "_route_exec_current",
                        lambda env, *_a: ({**env, "BU_CDP_URL": "http://127.0.0.1:9222"}, None, False, 0))
    monkeypatch.setattr(browser_use_cli, "_run_cli_killing_process_group", run_cli)
    monkeypatch.setattr(browser_use_cli, "_driven_daemons", {})

    browser_use_cli.browser_exec("print(page_info())", task_id="long-first-call")
    assert owned_during_call.is_set(), "the daemon was only owned after the CLI call returned"


def test_a_managed_worker_never_owns_its_harness_daemon(fake_daemon, registered, monkeypatch):
    """A managed per-turn worker keeps its browser between turns (agent/managed_worker.py); owning
    the daemon would kill it with every turn's worker, as _owns_job already avoids for jobs."""
    from agent import runtime_session_store
    proc, runtime = fake_daemon
    _publish(runtime, "bu", proc.pid)
    monkeypatch.setattr(runtime_session_store, "_worker_process", True)

    env = {"BH_RUNTIME_DIR": str(runtime), "BU_NAME": "work"}
    assert browser_use_cli._own_harness_daemon_until_owned(env) is False  # and the in-call check stops

    assert registered == []
