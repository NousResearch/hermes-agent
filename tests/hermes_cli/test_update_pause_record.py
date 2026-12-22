"""Paused-gateway record and update-claim adoption, with real processes and a real checkout."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from hermes_cli import update_pause_record as pause_record
from datetime import UTC

REPO = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals; Windows cells live in wine2e")


# Every child (and its children) locks a private file for THIS repo's checkout, like the
# conftest fixture does in-process: the real one lives in the git common dir that parallel test
# files and, from a linked worktree, the live install's `hermes update` share. A held one reads
# as "another update is live" and recovery correctly defers to it.
_PRIVATE_CHECKOUT_LOCK = """
import os
from pathlib import Path
from hermes_cli import update_lock as _lock
_repo, _real = Path(_lock.__file__).resolve().parents[1], _lock.checkout_lock_path
def checkout_lock_path(install_root=None):
    root = Path(install_root) if install_root else _repo
    return Path(os.environ["HERMES_TEST_CHECKOUT_LOCK"]) if root.resolve() == _repo else _real(install_root)
_lock.checkout_lock_path = checkout_lock_path
"""


_SPAWNED: list[subprocess.Popen] = []


@pytest.fixture(autouse=True)
def _reap_children():
    """A failed assert skips a test's own release, and a draining gateway ignores SIGTERM and
    polls for its flag forever: SIGKILL every child still alive once the test is over."""
    yield
    while _SPAWNED:
        child = _SPAWNED.pop()
        if child.poll() is None:
            child.kill()  # windows-footgun: ok — module skips on Windows
            child.wait(timeout=10)


def _child(code: str, *argv: str, env: dict) -> subprocess.Popen:
    shim = Path(env["HERMES_HOME"]) / "checkout-lock-shim"
    shim.mkdir(exist_ok=True)
    (shim / "sitecustomize.py").write_text(_PRIVATE_CHECKOUT_LOCK, encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join((str(shim), str(REPO))),
           "HERMES_TEST_CHECKOUT_LOCK": str(shim / "hermes-update.lock"), **env}
    child = subprocess.Popen([sys.executable, "-c", textwrap.dedent(code), *argv], cwd=REPO,
                             stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True, env=env)
    _SPAWNED.append(child)
    return child


def _orphaned_profiles(home: Path) -> dict | None:
    """The first orphan's profiles, read by a fresh process (the liveness probe reads the checkout's git dir)."""
    probe = _child("""
        import json
        from hermes_cli import update_pause_record as r
        found = r.orphans()
        print(json.dumps(found[0][1]["token"]["profiles"] if found else None))
    """, env={"HERMES_HOME": str(home)})
    out, _ = probe.communicate(timeout=60)
    return json.loads(out.strip().splitlines()[-1])


def test_record_written_by_a_killed_updater_is_orphaned_only_after_its_death(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    owner = _child("""
        import sys, time
        from hermes_cli import update_pause_record as r
        r.write(r.stamp_tree({"resume_needed": True, "profiles": {"default": 4242}}), owner=r.identity())
        print("written", flush=True)
        time.sleep(120)
    """, env={"HERMES_HOME": str(tmp_path)})
    try:
        assert owner.stdout.readline().strip() == "written"
        body = pause_record.read()
        assert body["owner"]["pid"] == owner.pid and body["owner"]["ct"].startswith("ct:")
        assert body["token"]["profiles"] == {"default": 4242}
        assert _orphaned_profiles(tmp_path) is None  # live owner: its own resume owns the set
    finally:
        owner.send_signal(signal.SIGKILL)  # windows-footgun: ok — module skips on Windows
        owner.wait(timeout=10)
    assert _orphaned_profiles(tmp_path) == {"default": 4242}


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True, encoding="utf-8",
                          env={**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
                               "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}).stdout.strip()


def test_resume_waits_for_a_whole_tree(tmp_path):
    root = tmp_path / "checkout"
    root.mkdir()
    _git(root, "init", "-q")
    for name in ("a.py", "b.py", "local.txt"):
        (root / name).write_text("v1\n", encoding="utf-8")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "v1")
    (root / "local.txt").write_text("user edit\n", encoding="utf-8")  # dirty before the update: not git's doing
    token = pause_record.stamp_tree({"resume_needed": True}, root)
    assert pause_record.tree_is_whole(token, root) == (True, "")

    (root / "a.py").write_text("v2\n", encoding="utf-8")  # git wrote a.py, then died before b.py and HEAD
    whole, why = pause_record.tree_is_whole(token, root)
    assert not whole and "a.py" in why

    (root / "a.py").write_text("v1\n", encoding="utf-8")
    marker = root / ".git" / "hermes-update-pull"
    marker.write_text("pid\n", encoding="utf-8")
    assert pause_record.tree_is_whole(token, root)[0] is False
    marker.unlink()

    _git(root, "commit", "-qam", "v2")  # HEAD moved: judged on its dependencies alone
    (root / "b.py").write_text("rewritten by a build step\n", encoding="utf-8")
    # A committed update: a tracked file the build rewrote must not keep the gateways stopped on
    # every later launch, and on a checkout whose launches never sync dependencies (this one has
    # no install stamp) waiting for them would never end either (review 5411136378).
    assert pause_record.tree_is_whole(token, root) == (True, "")


def test_a_set_paused_on_an_already_unreadable_head_resumes_until_a_move_is_bound(tmp_path):
    """A .git git rejects (HEAD lost) before the pause: the gateways were serving this exact tree
    and nothing the update did could write it, so the set resumes instead of waiting for a repair
    no update can make. A bound move, or a HEAD that was readable at the pause, still holds it."""
    root = tmp_path / "checkout"
    root.mkdir()
    _git(root, "init", "-q")
    (root / "a.py").write_text("v1\n", encoding="utf-8")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "v1")
    readable_at_pause = pause_record.stamp_tree({"resume_needed": True}, root)
    (root / ".git" / "HEAD").unlink()

    token = pause_record.stamp_tree({"resume_needed": True}, root)
    assert pause_record.tree_is_whole(token, root) == (True, "")
    token["baselines"][0]["move_targets"] = ["0" * 40]
    assert pause_record.tree_is_whole(token, root) == (False, "the checkout HEAD is unreadable")
    assert pause_record.tree_is_whole(readable_at_pause, root) == (False, "the checkout HEAD is unreadable")


def test_an_update_adopting_an_orphan_never_certifies_the_tree_it_left_torn(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    root.mkdir()
    _git(root, "init", "-q")
    (root / "a.py").write_text("v1\n", encoding="utf-8")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "v1")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(pause_record, "install_root", lambda: root)
    pause_record.write(pause_record.stamp_tree({"resume_needed": True, "profiles": {"default": 4242}}),
                       owner=pause_record.UNOWNED)
    (root / "a.py").write_text("half-written\n", encoding="utf-8")  # the killed update's git died mid-checkout
    assert not pause_record.tree_is_whole(pause_record.read()["token"], root)[0], "premise: the orphan's gate refuses"

    adopted, claims = pause_record.adopt_orphans()
    token = pause_record.record_pause({"resume_needed": True, "profiles": {"beta": 99}}, adopted, claims)
    whole, why = pause_record.tree_is_whole(token, root)
    assert not whole and "a.py" in why, "adoption certified the torn tree as the pre-update baseline"


def test_an_adopted_baseline_never_replaces_this_runs_own(tmp_path, monkeypatch):
    """Review W1: the killed run moved HEAD X->Y; this run starts at Y and its git dies mid-checkout
    without moving HEAD. The orphan's X baseline says nothing about Y — this run's own must still gate."""
    root = tmp_path / "checkout"
    root.mkdir()
    _git(root, "init", "-q")
    (root / "a.py").write_text("v1\n", encoding="utf-8")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "X")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(pause_record, "install_root", lambda: root)
    pause_record.write(pause_record.stamp_tree({"resume_needed": True, "profiles": {"default": 4242}}),
                       owner=pause_record.UNOWNED)
    (root / "a.py").write_text("v2\n", encoding="utf-8")
    _git(root, "commit", "-qam", "Y")  # the killed update moved HEAD, synced Y's dependencies, then died
    monkeypatch.setattr(pause_record, "_deps_hold_resume", lambda root: False)

    adopted, claims = pause_record.adopt_orphans()
    token = pause_record.record_pause({"resume_needed": True, "profiles": {"beta": 99}}, adopted, claims)
    assert pause_record.tree_is_whole(token, root) == (True, ""), "a clean tree at this run's own HEAD must pass"
    (root / "a.py").write_text("half-written\n", encoding="utf-8")  # this run's git died at HEAD Y
    whole, why = pause_record.tree_is_whole(pause_record.read()["token"], root)
    assert not whole and "a.py" in why, "this run's own baseline was dropped for the adopted one"


def _orphan(tmp_path: Path, profiles: dict) -> None:
    """A record whose owner — a real ``hermes update`` stand-in — was SIGKILLed after writing it."""
    owner = _child(f"""
        import time
        from hermes_cli import update_pause_record as r
        r.write(r.stamp_tree({{"resume_needed": True, "profiles": {profiles!r}}}), owner=r.identity())
        print("written", flush=True)
        time.sleep(120)
    """, env={"HERMES_HOME": str(tmp_path)})
    assert owner.stdout.readline().strip() == "written"
    owner.send_signal(signal.SIGKILL)  # windows-footgun: ok — module skips on Windows
    owner.wait(timeout=10)


# The Windows resume cannot run here: the stand-in for it prints the set it was handed (on the real
# stdout: recovery points sys.stdout at stderr) and (mode "hang") parks like a resume waiting on
# relaunch verification.
_RECOVER = """
    import sys, time
    import hermes_cli.update_cmd_windows as w
    def resume(token):
        print("resume", sorted(token.get("profiles") or {}), file=sys.__stdout__, flush=True)  # recovery sends stdout to stderr
        if sys.argv[1] == "hang":
            time.sleep(120)
        token["resume_needed"] = False
    w._resume_windows_gateways_after_update = resume
    from hermes_cli import update_pause_record as r
    r.recover(["status"])
    print("done", flush=True)
"""


@pytest.mark.live_system_guard_bypass
def test_a_launch_killed_mid_recovery_leaves_the_set_to_the_next_launch(tmp_path):
    _orphan(tmp_path, {"default": 4242})
    env = {"HERMES_HOME": str(tmp_path)}
    first = _child(_RECOVER, "hang", env=env)
    try:
        assert first.stdout.readline().strip() == "resume ['default']"
    finally:
        first.send_signal(signal.SIGKILL)  # windows-footgun: ok — taskkill / console close mid-resume
        first.wait(timeout=10)
    second = _child(_RECOVER, "ok", env=env)
    out, _ = second.communicate(timeout=60)
    assert out.splitlines()[:1] == ["resume ['default']"], out
    third = _child(_RECOVER, "ok", env=env)
    out, _ = third.communicate(timeout=60)
    assert out.strip() == "done", f"a resumed set was resumed again: {out}"


# An update takes the checkout right after this launch claimed the set (the race window).
_UPDATE_AFTER_CLAIM = """
    import subprocess, sys
    from hermes_cli import update_pause_record as r
    hold = ("import time; from hermes_cli import update_lock as l; from hermes_cli.update_pause_record import install_root;"
            "print(l.UpdateLock().acquire_checkout(install_root()), flush=True); time.sleep(120)")
    real_claim, updates = r.claim, []
    def claim(src):
        won = real_claim(src)
        updates.append(subprocess.Popen([sys.executable, "-c", hold], stdout=subprocess.PIPE, text=True))
        assert updates[-1].stdout.readline().strip() == "True"
        return won
    r.claim = claim
""" + _RECOVER + """
    for update in updates:
        update.kill()
        update.wait()
"""


@pytest.mark.live_system_guard_bypass
def test_recovery_never_starts_gateways_under_an_update_that_took_the_checkout(tmp_path):
    _orphan(tmp_path, {"default": 4242})
    env = {"HERMES_HOME": str(tmp_path)}
    out, _ = _child(_UPDATE_AFTER_CLAIM, "ok", env=env).communicate(timeout=60)
    assert out.strip() == "done", f"gateways restarted while an update owned the checkout: {out}"
    out, _ = _child(_RECOVER, "ok", env=env).communicate(timeout=60)
    assert out.splitlines()[:1] == ["resume ['default']"], f"the handed-back set was stranded: {out}"


@pytest.mark.live_system_guard_bypass
@pytest.mark.parametrize("argv, recovers", [
    (["--resume", "update", "--version"], True),  # "update" is a session name here, not the command
    (["update", "--help"], False),  # the update adopts the set itself
])
def test_startup_recovery_follows_the_parsed_command_not_raw_argv(tmp_path, argv, recovers):
    _orphan(tmp_path, {})  # nothing to start: a recovering launch just retires it
    # ``--version`` runs the passive update check, which asks the real git remote (2-40 s, and off
    # this machine); the check's own opt-out keeps the child local.
    (tmp_path / "config.yaml").write_text("updates:\n  check: false\n", encoding="utf-8")
    cli = _child("""
        import sys
        from hermes_cli.main import main
        sys.argv = ["hermes", *sys.argv[1:]]
        try:
            main()
        except SystemExit:
            pass
    """, *argv, env={"HERMES_HOME": str(tmp_path), "HOME": str(tmp_path / "home")})
    out, _ = cli.communicate(timeout=120)
    assert (_record_files(tmp_path) == []) is recovers, out


_HOLDER = """
    import subprocess, sys, time
    from hermes_cli.update_lock import UpdateLock
    lock = UpdateLock()
    assert lock.acquire() and lock.acquired
    host = subprocess.Popen([sys.executable, *sys.argv[1:]], stdout=subprocess.PIPE, text=True)
    print(host.stdout.read().strip(), flush=True)
    host.wait()
"""
# A stand-in for the host the update relaunched: its argv names the host command, and the
# ``hermes update`` its agent starts is its child.
_HOST = """
import subprocess, sys
probe = "from hermes_cli.update_lock import UpdateLock; l = UpdateLock(); print(l.acquire(), l.holder is not None)"
print(subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True).stdout.strip())
"""


# The intermediate is a stand-in script, not a real gateway/update: nothing touches the checkout.
@pytest.mark.live_system_guard_bypass
@pytest.mark.parametrize("host_argv, adopts", [
    (("hermes_cli.main", "gateway", "run"), False),
    (("hermes_cli.main", "--profile", "work", "gateway", "run"), False),
    (("/opt/hermes/hermes_cli/main.py", "-p", "work", "gateway", "run"), False),
    (("-m", "hermes_cli.main", "--profile", "work", "dashboard"), False),
    (("hermes_cli.main", "status"), True),
])
def test_update_started_from_a_relaunched_gateway_does_not_share_the_claim(tmp_path, host_argv, adopts):
    script = tmp_path / "host.py"
    script.write_text(_HOST, encoding="utf-8")
    holder = _child(_HOLDER, str(script), *host_argv, env={"HERMES_HOME": str(tmp_path)})
    out, _ = holder.communicate(timeout=60)
    assert holder.returncode == 0, out
    assert out.strip() == ("True False" if adopts else "False True"), out


# --- R7: restart debt is conserved across custody transfers ------------------------------------
# A child stops ITSELF at the named line of the real module (settrace), so a kill or a rival lands
# exactly on the transfer boundary; nothing in the module under test is replaced.
_AT_LINE = """
    import inspect, json, os, sys, time
    from pathlib import Path
    from hermes_cli import update_pause_record as r
    def stop_at(fn, text, action, flag=None):
        lines, start = inspect.getsourcelines(fn)
        line = start + next(i for i, t in enumerate(lines) if text in t)
        def trace(frame, event, arg):  # traces only fn's own frames: the rest runs at full speed
            if frame.f_code is not fn.__code__:
                return None
            if event == "line" and frame.f_lineno == line:
                if action == "kill":
                    os._exit(71)
                print("paused", flush=True)
                while not Path(flag).exists():
                    time.sleep(0.01)
            return trace
        sys.settrace(trace)
"""
_RESUMES = """
    import hermes_cli.update_cmd_windows as w
    def resume(token):
        print("resume", sorted(token.get("profiles") or {}), file=sys.__stdout__, flush=True)  # recovery sends stdout to stderr
        token["resume_needed"] = False
    w._resume_windows_gateways_after_update = resume
    r.recover(["status"])
    print("done", flush=True)
"""


def _launches(tmp_path: Path, n: int) -> list[list[str]]:
    """What each of *n* successive fresh launches resumed."""
    seen = []
    for _ in range(n):
        out, _ = _child(_AT_LINE + _RESUMES, env={"HERMES_HOME": str(tmp_path)}).communicate(timeout=60)
        seen.append([line for line in out.splitlines() if line.startswith("resume")])
    return seen


def _record_files(tmp_path: Path) -> list[str]:
    return sorted(p.name for p in tmp_path.iterdir() if p.name.startswith(pause_record.RECORD_STEM)
                  and p.suffix in (".json", ".claim"))


@pytest.mark.live_system_guard_bypass
def test_a_claim_in_transfer_cannot_be_taken_by_a_second_launch(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    # Each rival waits out the paused child's record mutex. ``_mutex`` binds its 10 s default at import,
    # so patching ``_MUTEX_WAIT_S`` never reached it: shorten only the default, so callers passing their
    # own wait (positionally, as gateway/status.py does) keep it.
    real_mutex = pause_record._mutex
    monkeypatch.setattr(pause_record, "_mutex", lambda wait_s=0.5: real_mutex(wait_s))
    _orphan(tmp_path, {"default": 4242})
    src = pause_record.record_path()
    flag = tmp_path / "go"
    first = _child(_AT_LINE + """
    stop_at(r.claim, "src.unlink()", "pause", sys.argv[2])
    won = r.claim(Path(sys.argv[1]))
    sys.settrace(None)
    print(json.dumps(won and str(won[0])), flush=True)
    """, str(src), str(flag), env={"HERMES_HOME": str(tmp_path)})
    try:
        assert first.stdout.readline().strip() == "paused"
        rivals = [pause_record.claim(p) for p in (src, *pause_record._claims(src))]
        assert rivals == [None] * len(rivals), "a second launch took a claim whose transfer was in flight"
    finally:
        flag.touch()
    won = json.loads(first.stdout.readline())
    first.wait(timeout=30)
    assert _record_files(tmp_path) == [Path(won).name], "the paused set is now carried by two files"


@pytest.mark.live_system_guard_bypass
def test_a_launch_killed_between_claim_and_retire_resumes_the_set_once(tmp_path):
    _orphan(tmp_path, {"default": 4242})
    killed = _child(_AT_LINE + """
    stop_at(r.claim, "src.unlink()", "kill")
    r.recover(["status"])
    """, env={"HERMES_HOME": str(tmp_path)})
    killed.wait(timeout=60)
    assert killed.returncode == 71 and len(_record_files(tmp_path)) == 2, "premise: killed after publishing the claim"
    assert _launches(tmp_path, 2) == [["resume ['default']"], []]
    assert _record_files(tmp_path) == []


@pytest.mark.live_system_guard_bypass
def test_an_update_killed_after_publishing_its_record_never_restarts_a_set_twice(tmp_path):
    _orphan(tmp_path, {"default": 4242})
    killed = _child(_AT_LINE + """
    adopted, claims = r.adopt_orphans()
    stop_at(r.record_pause, "release_claims(claims)", "kill")
    r.record_pause({"resume_needed": True, "profiles": {"beta": 99}}, adopted, claims)
    """, env={"HERMES_HOME": str(tmp_path)})
    killed.wait(timeout=60)
    assert killed.returncode == 71 and len(_record_files(tmp_path)) == 2, "premise: killed before retiring the claim"
    assert _launches(tmp_path, 2) == [["resume ['beta', 'default']"], []]
    assert _record_files(tmp_path) == []


_DRAINING = """
    import os, signal, sys, time
    from pathlib import Path
    flag = Path(sys.argv[1])
    def stop(*_):
        print("stopping", flush=True)  # acknowledged; drains until the flag appears
        while not flag.exists():
            time.sleep(0.01)
        sys.exit(0)
    signal.signal(signal.SIGTERM, stop)
    print("up", flush=True)
    while True:
        time.sleep(0.1)
"""


@pytest.mark.live_system_guard_bypass
def test_a_gateway_draining_after_the_stop_request_keeps_its_restart_debt(tmp_path):
    flag = tmp_path / "drained"
    gateway = _child(_DRAINING, str(flag), env={"HERMES_HOME": str(tmp_path)})
    assert gateway.stdout.readline().strip() == "up"
    updater = _child(_AT_LINE + """
    pid = int(sys.argv[1])
    token = r.record_pause({"resume_needed": True, "profiles": {"default": pid},
                            "identities": {str(pid): r.identity(pid)["ct"]}}, None, [])
    r.mark_stop_requested(token, [pid])
    r.mark_stop_sent(token, pid)
    os.kill(pid, 15)
    print("asked", flush=True)
    time.sleep(120)
    """, str(gateway.pid), env={"HERMES_HOME": str(tmp_path)})
    try:
        assert updater.stdout.readline().strip() == "asked"
        assert gateway.stdout.readline().strip() == "stopping"
    finally:
        updater.send_signal(signal.SIGKILL)  # windows-footgun: ok — module skips on Windows
        updater.wait(timeout=10)
    try:
        assert gateway.poll() is None, "premise: the gateway is still draining"
        assert _launches(tmp_path, 1) == [[]], "a draining gateway was restarted before it exited"
        assert len(_record_files(tmp_path)) == 1, "a draining gateway's restart debt was dropped"
    finally:
        flag.touch()
        gateway.wait(timeout=10)
    assert _launches(tmp_path, 2) == [["resume ['default']"], []]


@pytest.mark.live_system_guard_bypass
def test_a_gateway_never_asked_to_stop_is_not_restarted(tmp_path):
    gateway = _child(_DRAINING, str(tmp_path / "unused"), env={"HERMES_HOME": str(tmp_path)})
    assert gateway.stdout.readline().strip() == "up"
    updater = _child(_AT_LINE + """
    pid = int(sys.argv[1])
    r.record_pause({"resume_needed": True, "profiles": {"default": pid},
                    "identities": {str(pid): r.identity(pid)["ct"]}}, None, [])
    print("recorded", flush=True)
    time.sleep(120)
    """, str(gateway.pid), env={"HERMES_HOME": str(tmp_path)})
    try:
        assert updater.stdout.readline().strip() == "recorded"
        updater.send_signal(signal.SIGKILL)  # windows-footgun: ok — killed before its first stop request
        updater.wait(timeout=10)
        assert _launches(tmp_path, 1) == [[]]
        assert _record_files(tmp_path) == [], "a still-serving gateway's entry stayed owed"
    finally:
        gateway.kill()
        gateway.wait(timeout=10)


@pytest.mark.live_system_guard_bypass
def test_a_stop_intended_but_never_issued_leaves_a_serving_gateway_alone_and_a_later_user_stop_final(tmp_path):
    """The updater recorded its intent, then died before the request (N1): the gateway was never
    asked, keeps serving and owes nothing; when the user stops it later, no launch restarts it."""
    gateway = _child(_DRAINING, str(tmp_path / "unused"), env={"HERMES_HOME": str(tmp_path)})
    assert gateway.stdout.readline().strip() == "up"
    updater = _child(_AT_LINE + """
    pid = int(sys.argv[1])
    token = r.record_pause({"resume_needed": True, "profiles": {"default": pid},
                            "identities": {str(pid): r.identity(pid)["ct"]}}, None, [])
    r.mark_stop_requested(token, [pid])
    print("intended", flush=True)
    time.sleep(120)
    """, str(gateway.pid), env={"HERMES_HOME": str(tmp_path)})
    try:
        assert updater.stdout.readline().strip() == "intended"
        updater.send_signal(signal.SIGKILL)  # windows-footgun: ok — killed between the intent and the request
        updater.wait(timeout=10)
        assert _launches(tmp_path, 1) == [[]]
        assert _record_files(tmp_path) == [], "a gateway never asked to stop is held as draining"
    finally:
        gateway.kill()  # the user's stop, after the update's obligation was retired
        gateway.wait(timeout=10)
    assert _launches(tmp_path, 1) == [[]], "a gateway the user stopped was restarted for an update that never stopped it"


@pytest.mark.live_system_guard_bypass
def test_a_request_on_disk_is_owed_even_before_it_is_recorded_sent(tmp_path):
    """Killed after writing the planned-stop marker (the request), before recording it sent: the
    gateway acts on it, so it is owed; a marker the USER's stop wrote is no evidence."""
    marker = tmp_path / "profile" / ".gateway-planned-stop.json"
    marker.parent.mkdir()
    gateway = _child(_DRAINING, str(tmp_path / "unused"), env={"HERMES_HOME": str(tmp_path)})
    assert gateway.stdout.readline().strip() == "up"
    updater = _child(_AT_LINE + """
    pid, marker = int(sys.argv[1]), Path(sys.argv[2])
    token = r.record_pause({"resume_needed": True, "profiles": {"default": pid},
                            "identities": {str(pid): r.identity(pid)["ct"]}}, None, [])
    r.mark_stop_requested(token, [pid], markers={pid: marker})
    from hermes_cli.update_cmd_windows import _write_update_planned_stop_marker
    assert _write_update_planned_stop_marker(marker.parent, pid)
    print("requested", flush=True)
    time.sleep(120)
    """, str(gateway.pid), str(marker), env={"HERMES_HOME": str(tmp_path)})
    try:
        assert updater.stdout.readline().strip() == "requested"
        updater.send_signal(signal.SIGKILL)  # windows-footgun: ok — killed before mark_stop_sent
        updater.wait(timeout=10)
        assert _launches(tmp_path, 1) == [[]] and len(_record_files(tmp_path)) == 1, "an issued request lost its debt"
        marker.write_text(json.dumps({"target_pid": gateway.pid, "stopper_pid": 1}), encoding="utf-8")  # a user's stop replaced it
        assert _launches(tmp_path, 1) == [[]] and len(_record_files(tmp_path)) == 1, "resolved evidence was re-judged"
    finally:
        gateway.kill()
        gateway.wait(timeout=10)
    assert _launches(tmp_path, 2) == [["resume ['default']"], []]


# --- R13: a checkout sharing the home never takes another checkout's paused set --------------
def _checkout_copy(root: Path) -> Path:
    """A second checkout: the real module file under another install root."""
    (root / "hermes_cli").mkdir(parents=True)
    (root / "hermes_cli" / "update_pause_record.py").write_bytes(Path(pause_record.__file__).read_bytes())
    _git(root, "init", "-q")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "b")
    return root


@pytest.mark.live_system_guard_bypass
def test_another_checkouts_writer_never_imports_or_relabels_this_checkouts_debt(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _orphan(tmp_path, {"alpha": 4242})
    other = _checkout_copy(tmp_path / "other")
    writer = _child("""
        import importlib.util, json, sys
        spec = importlib.util.spec_from_file_location("other_pause", sys.argv[1])
        b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
        b.write(b.stamp_tree({"resume_needed": True, "profiles": {"beta": 1}}), owner=b.UNOWNED)
        print(json.dumps([len(b.orphans()), b.read()]), flush=True)
    """, str(other / "hermes_cli" / "update_pause_record.py"), env={"HERMES_HOME": str(tmp_path)})
    out, _ = writer.communicate(timeout=60)
    seen, theirs = json.loads(out.strip().splitlines()[-1])
    assert seen == 1 and sorted(theirs["token"]["profiles"]) == ["beta"], f"imported this checkout's set: {theirs}"
    ours = pause_record.read()
    assert ours["install_root"] == str(REPO) and sorted(ours["token"]["profiles"]) == ["alpha"], ours


# --- R12: the pause reader judges incarnations by the update marker's rule ---------------------
def test_our_own_pid_is_ours_only_at_our_exact_creation_time():
    """A record left by a killed update whose pid this launch now has (fresh pid namespace) is dead."""
    me = pause_record.identity()
    assert me["ct"].startswith("ct:") and pause_record.identity_is_live(me)
    created = float(me["ct"][3:])
    # Half a second earlier is inside the cross-writer skew. When we started at exactly X.500 that
    # lands on a whole second, which the macOS `ps -o lstart` rule rightly calls ours (1 run in 100
    # on Linux's 10 ms clock), so step a further quarter second off it.
    earlier = created - 0.5 if not (created - 0.5).is_integer() else created - 0.75
    reused = {"pid": os.getpid(), "ct": f"ct:{earlier:.3f}"}
    assert not pause_record.identity_is_live(reused), "a killed update's record became ours by pid reuse"


def test_a_record_naming_our_pid_without_a_creation_time_is_a_previous_incarnation():
    assert not pause_record.identity_is_live({"pid": os.getpid(), "ct": None})


# --- R9: the retired list never fails open ------------------------------------------------------
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads a mode-000 file")
def test_an_unreadable_retired_list_claims_nothing_and_forgets_nothing(tmp_path, monkeypatch):
    """Mode 000 on the real list stands in for a Windows read refusal (a sharing violation, an AV
    scanner): which obligations are complete is then unknown, never "none"."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    src = pause_record.record_path()
    retired = src.with_suffix(".retired")
    done = "a" * 32  # completed earlier; Windows kept its record file
    pause_record.write({"pause_id": done, "resume_needed": True, "profiles": {"default": 4242}},
                       owner=pause_record.UNOWNED)
    pause_record._atomic_write(retired, {"schema": 1, "ids": [done]})
    assert pause_record.orphans() == []
    other = src.with_name(f"{src.name}.999.deadbeef.claim")  # an obligation completing meanwhile
    pause_record._atomic_write(other, {"install_root": str(REPO), "claimer": pause_record.UNOWNED,
                                       "token": {"pause_id": "b" * 32}})

    def owed() -> list[str]:
        try:
            return [body["token"]["pause_id"] for _src, body in pause_record.orphans()]
        except OSError:  # unknown: recovery reports it and claims nothing
            return []

    retired.chmod(0)
    try:
        assert done not in owed(), "a completed obligation is owed again while its list is unreadable"
        assert pause_record.claim(src) is None, "a completed obligation was claimed again"
        with pytest.raises(OSError), pause_record._mutex():
            pause_record._retire(src, [(other, json.loads(other.read_text(encoding="utf-8-sig")))])
        assert other.exists(), "a retirement that could not be recorded deleted its carrier"
    finally:
        retired.chmod(0o644)
    assert json.loads(retired.read_text(encoding="utf-8-sig"))["ids"] == [done], "the history was rewritten"
    assert done not in owed()



# --- Review A: a carrier that cannot be read is unknown, never absent ---------------------------
def _unreadable(path: Path, how: str) -> None:
    if how == "malformed":
        path.write_text("{trunc", encoding="utf-8")
    else:
        path.chmod(0)  # stands in for a Windows read refusal (sharing violation, AV scanner)


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads a mode-000 file")
@pytest.mark.parametrize("how", ["refused", "malformed"])
def test_an_unreadable_newer_carrier_never_lets_its_older_copy_execute(tmp_path, monkeypatch, how):
    """Partial progress left the newer claim owing only beta beside an older alpha+beta copy of the
    same obligation (its unlink was refused). That claim becoming unreadable must not resurrect alpha."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    src = pause_record.record_path()
    pause_id = "d" * 32
    pause_record.write({"pause_id": pause_id, "resume_needed": True, "profiles": {"alpha": 11, "beta": 12}},
                       owner=pause_record.UNOWNED)
    newer = src.with_name(f"{src.name}.999.deadbeef.claim")
    pause_record._atomic_write(newer, {"install_root": str(REPO), "claimer": pause_record.UNOWNED, "rev": 1,
                                       "token": {"pause_id": pause_id, "resume_needed": True, "profiles": {"beta": 12}}})

    def owed() -> list[dict]:
        try:
            return [body["token"]["profiles"] for _src, body in pause_record.orphans()]
        except OSError:  # unknown: recovery reports it and claims nothing
            return []

    assert owed() == [{"beta": 12}], "premise: the furthest-progressed copy executes"
    _unreadable(newer, how)
    try:
        assert {"alpha": 11, "beta": 12} not in owed(), "completed alpha would be restarted again"
        assert pause_record.claim(src) is None, "the older copy was claimed past an unreadable newer one"
    finally:
        newer.chmod(0o644)
    assert src.exists() and newer.exists(), "a carrier was deleted while its state was unknown"


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads a mode-000 file")
@pytest.mark.parametrize("how", ["refused", "malformed"])
def test_an_unreadable_orphan_is_never_overwritten_by_a_new_pause(tmp_path, monkeypatch, how):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    src = pause_record.record_path()
    pause_record.write({"pause_id": "e" * 32, "resume_needed": True, "profiles": {"alpha": 11}}, owner=pause_record.UNOWNED)
    saved = src.read_bytes()
    _unreadable(src, how)
    try:
        with pytest.raises(OSError):
            pause_record.write({"pause_id": "f" * 32, "resume_needed": True, "profiles": {"beta": 12}},
                               owner=pause_record.identity())
    finally:
        src.chmod(0o644)
    if how == "refused":
        assert src.read_bytes() == saved, "alpha's saved restart obligation was replaced"
    else:
        assert src.read_text(encoding="utf-8") == "{trunc", "an unknown record was replaced"
    src.write_bytes(saved)  # readable control: the new pause folds the orphan in
    token = {"pause_id": "f" * 32, "resume_needed": True, "profiles": {"beta": 12}}
    pause_record.write(token, owner=pause_record.identity())
    assert pause_record.read()["token"]["profiles"] == {"alpha": 11, "beta": 12}


# --- Review B: an accepted stop stays owed for the whole drain -----------------------------------
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root writes a read-only directory")
@pytest.mark.parametrize("consumed", [True, False])
def test_an_accepted_stop_the_record_could_not_checkpoint_outlives_the_request_ttl(tmp_path, monkeypatch, consumed):
    """Producer and consumer checkpoints both refused (a read-only record directory stands in for
    a Windows replace refusal), the updater gone, the gateway (this process) still draining past the
    request's TTL: recovery keeps it owed. A request nobody consumed still expires (control)."""
    from datetime import datetime, timedelta, timezone

    from gateway import status
    root, home = tmp_path / "root", tmp_path / "root" / "profiles" / "p"
    home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    pid = os.getpid()
    marker = status._get_planned_stop_marker_path()
    token = pause_record.record_pause({"resume_needed": True, "profiles": {"p": pid},
                                       "identities": {str(pid): pause_record.identity(pid)["ct"]}}, None, [])
    pause_record.mark_stop_requested(token, [pid], markers={pid: marker})
    assert status.write_planned_stop_marker(pid)
    root.chmod(0o555)
    try:
        pause_record.mark_stop_sent(token, pid)  # refused: best effort
        if consumed:
            assert status.consume_planned_stop_marker_for_self() is True
    finally:
        root.chmod(0o755)
    saved = pause_record.read()["token"]
    assert saved["stop_sent"] == [], "premise: no checkpoint landed"
    body = json.loads(marker.read_text(encoding="utf-8"))
    body["written_at"] = (datetime.now(UTC) - timedelta(seconds=120)).isoformat()  # past the TTL
    marker.write_text(json.dumps(body), encoding="utf-8")
    owed = pause_record.drop_never_stopped(dict(saved))["profiles"]
    assert owed == ({"p": pid} if consumed else {}), "a gateway draining an accepted stop lost its restart debt"


# --- Review W3: record hygiene --------------------------------------------------------------------
def test_a_refused_publish_leaves_no_temp_beside_the_record(tmp_path, monkeypatch):
    target = tmp_path / "records" / "record.json"

    def refuse(src, dst):
        raise PermissionError(13, "Access is denied", str(dst))  # a reader without FILE_SHARE_DELETE

    monkeypatch.setattr(pause_record.os, "replace", refuse)
    with pytest.raises(PermissionError):
        pause_record._atomic_write(target, {"schema": 1})
    assert sorted(p.name for p in target.parent.iterdir()) == [], "the half-published temp was left behind"


def test_the_record_mutex_excludes_other_threads_of_this_process(tmp_path, monkeypatch):
    import threading

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    held, release = threading.Event(), threading.Event()

    def holder():
        with pause_record._mutex():
            held.set()
            release.wait(30)

    thread = threading.Thread(target=holder)
    thread.start()
    try:
        assert held.wait(30)
        with pytest.raises(pause_record.RecordBusy), pause_record._mutex(wait_s=0.3):
            pass  # rode on the other thread's hold
    finally:
        release.set()
        thread.join(30)
    with pause_record._mutex(), pause_record._mutex():  # re-entry on one thread still works
        pass


def test_a_malformed_retired_list_is_set_aside_only_when_nothing_refers_to_it(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    retired = pause_record._retired_path(pause_record.record_path())
    retired.write_text("{trunc", encoding="utf-8")
    assert pause_record.adopt_orphans() == (None, []), "a corrupt history aborted the update"
    assert not retired.exists() and retired.with_suffix(".corrupt").read_text(encoding="utf-8-sig") == "{trunc"

    # With a record on disk the list may be the only proof it was completed: still unknown.
    pause_record.write({"pause_id": "c" * 32, "resume_needed": True, "profiles": {"default": 4242}},
                       owner=pause_record.UNOWNED)
    retired.write_text("{trunc", encoding="utf-8")
    with pytest.raises(pause_record.RetiredUnknown):
        pause_record.orphans()
    assert retired.read_text(encoding="utf-8-sig") == "{trunc"


def test_a_host_without_psutil_records_an_identity_the_liveness_rule_can_prove(monkeypatch):
    """Review 5411136378 fix 2: the record's creation time comes from the same probe the reader
    judges with, so a psutil-less host never writes ``ct=None`` (unprovable, so never orphaned)."""
    from hermes_cli import update_lock
    monkeypatch.setitem(sys.modules, "psutil", None)  # `import psutil` raises ImportError
    # Our own creation time is cached per process; one an earlier test read with psutil differs
    # from the stdlib probe by its resolution (macOS `ps -o lstart`: 1 s). Judge with one probe.
    monkeypatch.setattr(update_lock, "_OWN_CT", {})
    ident = pause_record.identity()
    assert ident["ct"] is not None, "no creation time without psutil"
    assert update_lock.incarnation_live(ident["pid"], ident["ct"]) is True


def test_the_tree_gate_finds_pm_git_and_runs_it_in_the_updaters_custody(tmp_path, monkeypatch):
    """Review 5411136378 fix 3: on an install whose only git is PM's staged copy (no git on PATH),
    a bare ``git`` made ``head_sha`` None, so ``tree_is_whole`` refused forever."""
    import shutil
    from types import SimpleNamespace

    import pm
    from hermes_cli import update_custody
    root = tmp_path / "checkout"
    root.mkdir()
    _git(root, "init", "-q")
    (root / "a.py").write_text("v1\n", encoding="utf-8")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "v1")
    head, pm_git = _git(root, "rev-parse", "HEAD"), shutil.which("git")
    ran, real_run_git = [], update_custody.run_git
    monkeypatch.setattr(update_custody, "run_git", lambda cmd, args, **kw: ran.append(cmd[0]) or real_run_git(cmd, args, **kw))
    monkeypatch.setattr(pm, "installed_package",
                        lambda name, allow_outdated=False: SimpleNamespace(binary=Path(pm_git)) if name == "git" else None)
    (tmp_path / "no-git").mkdir()
    monkeypatch.setenv("PATH", str(tmp_path / "no-git"))
    assert pause_record.head_sha(root) == head
    assert ran == [pm_git], "the gate's git bypassed update_custody.run_git"


@pytest.mark.parametrize("mechanism, probe, holds", [
    ("self", lambda **kw: False, True),  # the next launch syncs first: deferring converges
    ("self", lambda **kw: True, False),
    ("self", lambda **kw: (_ for _ in ()).throw(ValueError("invalid recorded dependency state")), False),
    (None, lambda **kw: False, False),  # nothing a launch does makes them current: main resumed
])
def test_a_moved_head_holds_gateways_for_dependencies_only_where_a_launch_syncs_them(
        tmp_path, monkeypatch, mechanism, probe, holds):
    """Review 5411136378 decision (moved HEAD): stale dependencies defer the resume only where the
    next launch makes them current; an unknown currency never strands a committed update's set."""
    import pm
    from hermes_cli import steward
    root = tmp_path / "checkout"
    root.mkdir()
    _git(root, "init", "-q")
    (root / "pyproject.toml").write_text("[project]\nname = 'x'\n", encoding="utf-8")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "v1")
    token = pause_record.stamp_tree({"resume_needed": True}, root)
    _git(root, "commit", "-q", "--allow-empty", "-m", "v2")  # the update moved HEAD
    monkeypatch.delenv("HERMES_DISABLE_LAZY_INSTALLS", raising=False)
    monkeypatch.setattr(steward, "read_install_stamp", lambda r: {"updateMechanism": mechanism} if mechanism else {})
    monkeypatch.setattr(pm, "venv_is_current", probe)
    whole, why = pause_record.tree_is_whole(token, root)
    assert whole is not holds, why
    assert not holds or "dependencies" in why


def _fail_update_dependency_step(root: Path) -> None:
    """The completion bootstrap's PM step, run as the update runs it after the tree moved."""
    from hermes_cli import update_completion
    request = {"source": str(root), "receipt": {"update_id": "u1"}, "bytecode_cache": str(root / "bc")}
    update_completion._prepare(request, root / "request.json", root / "result.json")


def _fail_launch_dependency_sync(root: Path) -> None:
    """A later launch's own sync (``hermes_bootstrap`` runs ``prepare_launch`` before anything)."""
    from hermes_cli import venv_sync
    venv_sync.prepare_launch(root, ["status"])


@pytest.mark.parametrize("fail_sync", [_fail_update_dependency_step, _fail_launch_dependency_sync],
                         ids=["the update's dependency step", "a later launch's sync"])
def test_a_failed_dependency_sync_does_not_keep_paused_gateways_stopped(tmp_path, monkeypatch, capsys, fail_sync):
    """#145470: the update's dependency step failed after the code swap (a timed-out download, a
    misdetected libc). The update exits 0 (C3) and the hold left the paused gateways stopped until
    another `hermes` command; on a cron/messaging host none comes. Every launch whose sync fails
    runs on the previous dependency generation (a failed sync commits nothing), so the paused set
    resumes on it too instead of waiting for a retry that may fail the same way."""
    import pm
    from pm import client, receipt
    from hermes_cli import gitlock
    root = tmp_path / "checkout"
    root.mkdir()
    _git(root, "init", "-q")
    (root / "pyproject.toml").write_text("[project]\nname = 'x'\n", encoding="utf-8")
    (root / ".gitignore").write_text("install-stamp.json\nbc/\n*.json\n", encoding="utf-8")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "v1")
    (root / "install-stamp.json").write_text(json.dumps({"updateMechanism": "self"}), encoding="utf-8")
    token = pause_record.stamp_tree({"resume_needed": True}, root)
    _git(root, "commit", "-q", "--allow-empty", "-m", "v2")  # the update moved HEAD
    monkeypatch.delenv("HERMES_DISABLE_LAZY_INSTALLS", raising=False)
    monkeypatch.setattr(pm, "venv_is_current", lambda **kw: False)  # the failed sync committed nothing
    monkeypatch.setattr(client, "ensure_tools_for_sync", lambda *, verify=False: None)
    monkeypatch.setattr(pm, "sync_venv", lambda *a, **kw: (_ for _ in ()).throw(
        RuntimeError("Failed to download `pydantic==2.14.1`: operation timed out")))
    monkeypatch.setattr(gitlock, "convert_treeless_checkout_first", lambda root: None)
    monkeypatch.setattr(receipt, "last_for_update", lambda update_id: None)
    assert pause_record.tree_is_whole(token, root)[0] is False, "premise: stale dependencies hold the set"

    with pytest.raises(RuntimeError, match="timed out"):
        fail_sync(root)
    assert pause_record.tree_is_whole(token, root) == (True, "")
    # The resume says which dependencies they run on and how to finish the sync.
    from hermes_cli import update_cmd_windows
    monkeypatch.setattr(pause_record, "install_root", lambda: root)
    monkeypatch.setattr(update_cmd_windows, "_resume_paused_set", lambda token: token.update(resume_needed=False))
    update_cmd_windows._resume_unless_torn(dict(token))
    out = capsys.readouterr().out
    assert "left stopped" not in out
    assert "run on the previous dependencies" in out and "`hermes gateway restart`" in out

    def partial(token):  # one gateway restarted, another did not
        print("  ▶ Restarted paused gateway(s): hermes-gateway.service")
        raise RuntimeError("Could not restart every paused gateway: gateway PID 7")
    monkeypatch.setattr(update_cmd_windows, "_resume_paused_set", partial)
    with pytest.raises(RuntimeError, match="Could not restart"):
        update_cmd_windows._resume_unless_torn(dict(token))
    assert "run on the previous dependencies" in capsys.readouterr().out
    monkeypatch.setattr(update_cmd_windows, "_resume_paused_set", lambda token: token.update(resume_needed=False))
    # The next update's sync succeeded and the tail has not cleared the record yet: no notice.
    monkeypatch.setattr(pm, "venv_is_current", lambda **kw: True)
    update_cmd_windows._resume_unless_torn(dict(token))
    assert "previous dependencies" not in capsys.readouterr().out
    monkeypatch.setattr(pm, "venv_is_current", lambda **kw: False)

    # A later update brings other dependency inputs: the old failure is no reason to skip their sync.
    (root / "pyproject.toml").write_text("[project]\nname = 'x'\nversion = '2'\n", encoding="utf-8")
    _git(root, "commit", "-qam", "v3")
    assert pause_record.tree_is_whole(token, root)[0] is False


def test_an_unmoved_head_holds_gateways_only_for_paths_the_updates_move_could_write(tmp_path):
    """Review 5411136378 decision (same HEAD): a tracked file a build/sync step rewrote is not git's
    half-written checkout; holding the set for it kept gateways stopped on every later launch."""
    origin, root = tmp_path / "origin", tmp_path / "checkout"
    origin.mkdir()
    _git(origin, "init", "-q")
    for name in ("a.py", "b.lock"):
        (origin / name).write_text("v1\n", encoding="utf-8")
    _git(origin, "add", ".")
    _git(origin, "commit", "-qm", "v1")
    _git(tmp_path, "clone", "-q", str(origin), str(root))
    (origin / "a.py").write_text("v2\n", encoding="utf-8")
    _git(origin, "commit", "-qam", "v2")  # the update's target changes a.py only
    token = pause_record.stamp_tree({"resume_needed": True}, root)
    _git(root, "fetch", "-q", "origin")

    (root / "b.lock").write_text("rewritten by the dependency sync\n", encoding="utf-8")
    assert pause_record.tree_is_whole(token, root) == (True, ""), "a build rewrite held the set"
    (root / "a.py").write_text("v2 half\n", encoding="utf-8")  # git wrote a path of the move, died before HEAD
    whole, why = pause_record.tree_is_whole(token, root)
    assert not whole and "a.py" in why, why

    # A no-op update (HEAD already at the target) that ran its build: nothing git could write.
    _git(root, "checkout", "-q", "--", "a.py", "b.lock")
    _git(root, "merge", "-q", "--ff-only", "origin/HEAD")
    token = pause_record.stamp_tree({"resume_needed": True}, root)
    (root / "b.lock").write_text("rewritten by the dependency sync\n", encoding="utf-8")
    assert pause_record.tree_is_whole(token, root) == (True, "")


def _cloned_checkout(tmp_path: Path) -> tuple[Path, Path]:
    origin, root = tmp_path / "origin", tmp_path / "checkout"
    origin.mkdir()
    _git(origin, "init", "-q")
    for name in ("a.py", "b.py"):
        (origin / name).write_text("v1\n", encoding="utf-8")
    _git(origin, "add", ".")
    _git(origin, "commit", "-qm", "X")
    _git(tmp_path, "clone", "-q", str(origin), str(root))
    (origin / "a.py").write_text("v2\n", encoding="utf-8")
    _git(origin, "commit", "-qam", "B")  # the update's target changes a.py
    return origin, root


def test_a_later_fetch_never_certifies_bytes_an_earlier_recorded_move_left(tmp_path, monkeypatch):
    """Review D: the move's target goes on the record before git writes; a later fetch whose refs
    no longer touch a.py must not turn the gate from false to true on the same partial bytes."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    origin, root = _cloned_checkout(tmp_path)
    token = pause_record.stamp_tree({"resume_needed": True, "profiles": {"default": 4242}}, root)
    _git(root, "fetch", "-q", "origin")
    pause_record.mark_move(token, _git(root, "rev-parse", "origin/HEAD"))
    (root / "a.py").write_text("v2 half\n", encoding="utf-8")  # git wrote a.py, died before HEAD
    assert not pause_record.tree_is_whole(token, root)[0], "premise: the torn path holds the set"

    (origin / "a.py").write_text("v1\n", encoding="utf-8")
    (origin / "b.py").write_text("v2\n", encoding="utf-8")
    _git(origin, "commit", "-qam", "C")  # a.py back to X's bytes: no fetched ref touches it now
    _git(root, "fetch", "-q", "origin")
    saved = pause_record.read()["token"]
    for judged in (token, saved):
        whole, why = pause_record.tree_is_whole(judged, root)
        assert not whole and "a.py" in why, "a later fetch certified the earlier move's partial bytes"


def test_an_autostashed_edit_vouches_only_for_its_own_bytes(tmp_path, monkeypatch):
    """Review D / F3: a.py was dirty at pause, the update stashed it and its move wrote a.py partly.
    The pathname alone no longer admits the different bytes; the restored edit itself still passes."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    _origin, root = _cloned_checkout(tmp_path)
    (root / "a.py").write_text("user edit\n", encoding="utf-8")
    token = pause_record.stamp_tree({"resume_needed": True, "profiles": {"default": 4242}}, root)
    _git(root, "stash", "-q")
    _git(root, "fetch", "-q", "origin")
    pause_record.mark_move(token, _git(root, "rev-parse", "origin/HEAD"))
    (root / "a.py").write_text("v2 half\n", encoding="utf-8")
    whole, why = pause_record.tree_is_whole(token, root)
    assert not whole and "a.py" in why, "the dirty pathname admitted git's half-written bytes"
    _git(root, "checkout", "-q", "--", "a.py")
    _git(root, "stash", "pop", "-q")  # the user's own edit back, byte for byte
    assert pause_record.tree_is_whole(token, root) == (True, "")


def test_resume_deferred_keys_scope_backoff_and_strip_on_persist(tmp_path, monkeypatch):
    import hermes_cli.update_cmd_windows as win

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(pause_record, "_live_update_elsewhere", lambda: False)
    empty_held: dict = {"profiles": {}, "unmapped": [], "posix_units": []}

    iso = {"pid": 500, "ct": 1, "home": "/h/a", "argv": ["hermes", "--iso"]}
    other_pid = {"pid": 501, "ct": 1, "home": "/h/a", "argv": ["hermes", "--p"]}
    same_pid_ct = {"pid": 500, "ct": 2, "home": "/h/a", "argv": ["hermes", "--sib"]}
    same_pid_none_a = {"pid": 500, "ct": None, "home": "/h/a", "argv": ["hermes", "--na"]}
    same_pid_none_b = {"pid": 500, "ct": None, "home": "/h/b", "argv": ["hermes", "--nb"]}
    u_user = {"kind": "systemd", "scope": "user", "unit": "gw.service", "pid": 10, "ct": 1}
    u_user_other = {"kind": "systemd", "scope": "user", "unit": "gw2.service", "pid": 10, "ct": 1}
    u_sys = {"kind": "systemd", "scope": "system", "unit": "gw.service", "pid": 10, "ct": 1}
    u_user_new = {"kind": "systemd", "scope": "user", "unit": "gw.service", "pid": 11, "ct": 1}
    u_user_ct = {"kind": "systemd", "scope": "user", "unit": "gw.service", "pid": 10, "ct": 2}
    u_launchd_a = {"kind": "launchd", "domain": "gui/501", "label": "ai.hermes.gw", "pid": 20, "ct": 1}
    u_launchd_b = {"kind": "launchd", "domain": "user/501", "label": "ai.hermes.gw", "pid": 20, "ct": 1}
    u_launchd_other = {"kind": "launchd", "domain": "gui/501", "label": "ai.hermes.gw2", "pid": 20, "ct": 1}
    ok_entry = {"pid": 600, "ct": 1, "home": "/h/ok", "argv": ["hermes", "--ok"]}

    def _key(bucket: str, entry: dict) -> str:
        return next(iter(pause_record._relaunch_keys({bucket: [entry]})))

    def _read_token(path=None) -> dict:
        loaded = pause_record.read(path)
        assert loaded is not None
        return loaded["token"]

    k_iso = _key("unmapped", iso)
    k_sib = _key("unmapped", same_pid_ct)
    k_ok = _key("unmapped", ok_entry)
    unmapped_keys = [_key("unmapped", e) for e in (iso, other_pid, same_pid_ct, same_pid_none_a, same_pid_none_b)]
    unit_keys = [_key("posix_units", e) for e in (
        u_user, u_user_other, u_sys, u_user_new, u_user_ct, u_launchd_a, u_launchd_b, u_launchd_other,
    )]

    # 1. Per-entry deferral backs off failed sibling, clears succeeded entry, and keeps deferred key untouched.
    prior_iso = {"attempts": 1, "next_at": 0}
    tok: dict = {
        "profiles": {},
        "unmapped": [dict(iso), dict(same_pid_ct)],
        "posix_units": [],
        "resume_deferred": "gateway pause not confirmed",
        "resume_deferred_keys": [k_iso],
        "relaunch_retry": {k_iso: dict(prior_iso), k_ok: {"attempts": 2, "next_at": 0}},
    }
    pause_record._back_off_unready(tok, {k_iso, k_sib, k_ok}, empty_held)
    assert len(set(unmapped_keys)) == 5
    assert len(set(unit_keys)) == 8
    assert tok["relaunch_retry"][k_sib]["attempts"] == 1
    assert tok["relaunch_retry"][k_iso] == prior_iso
    assert k_ok not in tok["relaunch_retry"]

    # 2. Whole-token deferral (resume_deferred_keys absent) skips backoff for every entry.
    tok_whole: dict = {"profiles": {"alpha": 99}, "unmapped": [dict(same_pid_ct)], "posix_units": [dict(u_user)],
                       "resume_deferred": "the checkout is mid-pull",
                       "relaunch_retry": {"profile:alpha": {"attempts": 1, "next_at": 0}}}
    pause_record._back_off_unready(tok_whole, {"profile:alpha", k_sib, _key("posix_units", u_user)}, empty_held)
    assert tok_whole["relaunch_retry"] == {"profile:alpha": {"attempts": 1, "next_at": 0}}

    # 3. Empty resume_deferred_keys (e.g. argv-less deferred entry) still backs off failed sibling.
    tok_empty_keys: dict = {"profiles": {}, "unmapped": [dict(same_pid_ct)], "posix_units": [],
                            "resume_deferred": "gateway pause not confirmed", "resume_deferred_keys": []}
    pause_record._back_off_unready(tok_empty_keys, {k_sib}, empty_held)
    assert tok_empty_keys["relaunch_retry"][k_sib]["attempts"] == 1

    # 4. Stray resume_deferred_keys without truthy resume_deferred does not suppress backoff.
    tok_stray: dict = {"profiles": {}, "unmapped": [dict(iso)], "posix_units": [], "resume_deferred_keys": [k_iso]}
    pause_record._back_off_unready(tok_stray, {k_iso}, empty_held)
    assert tok_stray["relaunch_retry"][k_iso]["attempts"] == 1

    # 5. _hold_backing_off holds only the matching incarnation/scope, not a recycled-PID or same-unit peer.
    future = time.time() + 600
    tok_hold: dict = {"profiles": {}, "unmapped": [dict(iso), dict(same_pid_ct)], "posix_units": [dict(u_user), dict(u_sys)],
                      "relaunch_retry": {k_sib: {"attempts": 1, "next_at": future},
                                         _key("posix_units", u_sys): {"attempts": 1, "next_at": future}}}
    held: dict = {"profiles": {}, "unmapped": [], "posix_units": []}
    pause_record._hold_backing_off(tok_hold, held)
    assert tok_hold["unmapped"] == [iso] and held["unmapped"] == [same_pid_ct]
    assert tok_hold["posix_units"] == [u_user] and held["posix_units"] == [u_sys]

    # 6. sync, _hand_back, and merge_into never persist or carry resume_deferred_keys.
    tok_sync: dict = {"pause_id": "p-sync", "resume_needed": False, "resume_deferred": "why",
                      "resume_deferred_keys": [k_iso], "profiles": {}, "unmapped": [dict(iso)], "posix_units": []}
    pause_record.sync(tok_sync)
    assert tok_sync["resume_deferred_keys"] == [k_iso]
    saved_sync = _read_token()
    assert saved_sync["resume_needed"] is True
    assert "resume_deferred" not in saved_sync and "resume_deferred_keys" not in saved_sync
    merged = pause_record.merge_into(None, tok_sync)
    assert "resume_deferred" not in merged and "resume_deferred_keys" not in merged

    # 7. _resume_fenced clears stale on-disk resume_deferred / resume_deferred_keys before running resume.
    claim = pause_record.record_path().with_name(f"{pause_record.record_path().name}.1.stale.claim")
    base_tok = {"pause_id": "p-stale", "resume_needed": True, "profiles": {}, "unmapped": [dict(same_pid_ct)],
                "posix_units": [], "identities": {"500": "ct:0"}}
    body = {"schema": 1, "owner": pause_record.UNOWNED, "claimer": pause_record.UNOWNED,
            "install_root": str(pause_record.install_root()), "token": {**base_tok, "resume_deferred": "old"}}
    pause_record._atomic_write(claim, body)
    monkeypatch.setattr(win, "_resume_windows_gateways_after_update",
                        lambda _t: (_ for _ in ()).throw(RuntimeError("fail")))
    pause_record._resume_fenced(claim, body)
    after_stale_flag = _read_token(claim)
    assert after_stale_flag["relaunch_retry"][k_sib]["attempts"] == 1
    assert "resume_deferred" not in after_stale_flag and "recovery" not in after_stale_flag

    body2 = {**body, "token": {**base_tok, "resume_deferred_keys": []}}
    pause_record._atomic_write(claim, body2)
    monkeypatch.setattr(win, "_resume_windows_gateways_after_update",
                        lambda t: t.update(resume_deferred="the checkout is mid-pull"))
    pause_record._resume_fenced(claim, body2)
    after_whole = _read_token(claim)
    assert after_whole.get("relaunch_retry") == {}
    assert "resume_deferred" not in after_whole and "resume_deferred_keys" not in after_whole

    body3 = {**body, "token": {**base_tok, "unmapped": [dict(iso), dict(same_pid_ct)]}}
    pause_record._atomic_write(claim, body3)
    monkeypatch.setattr(win, "_resume_windows_gateways_after_update",
                        lambda t: t.update(resume_needed=False, resume_deferred="why", resume_deferred_keys=[k_iso]))
    pause_record._resume_fenced(claim, body3)
    after_scoped = _read_token(claim)
    assert after_scoped["relaunch_retry"][k_sib]["attempts"] == 1 and k_iso not in after_scoped["relaunch_retry"]
    assert "resume_deferred" not in after_scoped and "resume_deferred_keys" not in after_scoped
