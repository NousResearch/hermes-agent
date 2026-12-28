"""The install/update E2E leg wrapper retries a leg a network fault failed once, from a clean workroot.

Any other failure is not retried: a retry of a deterministic red only doubles the time to it.

Drives tests/install/e2e-assets/leg_retry.py as the workflows do, with a fake phase
driver standing in for windows-e2e.ps1 / macos-desktop-e2e.sh / installer-script-e2e.sh.
The fake's update phase is called "upgrade": the live-system guard refuses any child argv
that pairs a hermes path with an ``update`` word.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest

ROOT = Path(__file__).resolve().parents[3]
LEG_RETRY = ROOT / "tests" / "install" / "e2e-assets" / "leg_retry.py"

# One phase of a fake leg. It counts its runs, logs into the evidence dir, and passes, fails on
# a network fault ("flake", printing the release CDN's expired-redirect error the canaries hit),
# fails on an assertion ("fail"), or classifies a known failure, as FAKE_PLAN says for this run
# of this phase. A first failure leaves a process behind, as a crashed install leaves its
# gateway; its command line names nothing of the leg, so only the phase's own process tree
# identifies it.
DRIVER = r'''
import json, os, subprocess, sys
from pathlib import Path
phase = sys.argv[1]
work, logs = Path(os.environ["FAKE_WORK"]), Path(os.environ["FAKE_LOGS"])
counts = Path(os.environ["FAKE_COUNTS"])
seen = json.loads(counts.read_text()) if counts.exists() else {}
seen[phase] = seen.get(phase, 0) + 1
counts.write_text(json.dumps(seen))
outcome = (json.loads(os.environ["FAKE_PLAN"]).get(phase, []) + ["pass"] * 9)[seen[phase] - 1]
work.mkdir(parents=True, exist_ok=True)
(logs / f"{phase}-{seen[phase]}.log").write_text(outcome)
with open(os.environ["GITHUB_OUTPUT"], "a") as out:
    out.write(f"{phase}_run={seen[phase]}\n")
    if outcome == "known":
        out.write("known_failure=fixture-known\n")
if outcome in ("fail", "flake") and seen[phase] == 1:
    gateway = subprocess.Popen([sys.executable, "-c", "import threading; threading.Event().wait()"],
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    (work / "gateway.pid").write_text(str(gateway.pid))
if outcome == "hang":
    print("phase", phase, "hangs", flush=True)
    import threading; threading.Event().wait()
if outcome == "flake":
    print("HTTPError: Response code 618 (jwt:expired) for https://release-assets.githubusercontent.com/kit.zip")
elif outcome == "fail":
    print("E2E ASSERTION FAILED: the fixture's own check")
elif outcome == "fail-after-survived-faults":
    # A download that hit a fault and was retried, then a fault far above the last lines.
    print("curl: (22) The requested URL returned error: 503")
    for n in range(700):
        print(f"build output {n}")
    print("::warning::download of https://x failed (Error 618 jwt:expired); retrying in 10s")
    print("E2E ASSERTION FAILED: the fixture's own check")
print("phase", phase, "ends", outcome, flush=True)
sys.exit(1 if outcome in ("fail", "flake", "fail-after-survived-faults") else 0)
'''


def _leg(tmp_path: Path, plan: dict, *, driver_source: str = DRIVER, extra: tuple[str, ...] = (),
         env: dict | None = None, prepare=None) -> tuple[subprocess.CompletedProcess, dict]:
    driver = tmp_path / "driver.py"
    driver.write_text(driver_source, encoding="utf-8")
    work, logs = tmp_path / "work", tmp_path / "logs"
    logs.mkdir()
    paths = {"work": work, "logs": logs, "output": tmp_path / "output", "summary": tmp_path / "summary",
             "counts": tmp_path / "counts.json"}
    env = {**(env or os.environ), "FAKE_WORK": str(work), "FAKE_LOGS": str(logs),
           "FAKE_COUNTS": str(paths["counts"]), "FAKE_PLAN": json.dumps(plan), "GITHUB_OUTPUT": str(paths["output"]),
           "GITHUB_STEP_SUMMARY": str(paths["summary"])}
    if prepare is None:
        (logs / "recording.mkv").write_text("frames", encoding="utf-8")
    else:
        prepare(logs, env)
    result = subprocess.run(
        [sys.executable, str(LEG_RETRY), "--archive", f"{logs}={logs / 'attempt-1'}",
         "--keep", "recording.mkv", *extra, "--phase", "stage", "--phase", "install", "--phase", "upgrade",
         "--phase", "verify-stamp", "--", sys.executable, str(driver), "{phase}"],
        env=env, capture_output=True, text=True, encoding="utf-8", timeout=120, check=False)
    return result, paths


def _alive(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def _flaky_leg_stops_only_its_own_processes(tmp_path: Path):
    # Not the leg's, though its command line names the leg's workroot.
    outsider = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)", str(tmp_path / "work")],
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        result, paths = _leg(tmp_path, {"upgrade": ["flake", "pass"]})
        assert result.returncode == 0, result.stdout + result.stderr
        # The phases' console output still reaches the job log, and the retry names its cause.
        assert "phase upgrade ends flake" in result.stdout and "phase upgrade ends pass" in result.stdout
        assert "on a network fault: HTTPError: Response code 618 (jwt:expired)" in result.stdout
        assert not _alive(int((paths["work"] / "gateway.pid").read_text(encoding="utf-8-sig"))), \
            "the failed pass's leftover process survived into the retry"
        assert _alive(outsider.pid), "the cleanup killed a process the leg never started"
    finally:
        outsider.kill()
        outsider.wait()
    return result, paths


@pytest.mark.platforms("windows")
def test_a_failed_windows_pass_stops_the_processes_its_phases_started(tmp_path):
    _flaky_leg_stops_only_its_own_processes(tmp_path)


@pytest.mark.platforms("posix")
def test_a_leg_that_fails_once_reruns_every_phase_from_a_clean_workroot_and_is_flagged_flaky(tmp_path):
    result, paths = _flaky_leg_stops_only_its_own_processes(tmp_path)
    counts = json.loads(paths["counts"].read_text(encoding="utf-8-sig"))
    # The retry starts over at stage: the phases share state, so nothing is resumed.
    assert counts == {"stage": 2, "install": 2, "upgrade": 2, "verify-stamp": 1}
    # Both passes' evidence ships; the running recording stays where its recorder writes it.
    assert sorted(p.name for p in (paths["logs"] / "attempt-1").iterdir()) == [
        "install-1.log", "stage-1.log", "upgrade-1.log"]
    assert (paths["logs"] / "recording.mkv").exists() and (paths["logs"] / "upgrade-2.log").exists()
    assert "FLAKY" in paths["summary"].read_text(encoding="utf-8-sig") and "::warning title=FLAKY" in result.stdout
    # Only the deciding pass's step outputs reach GITHUB_OUTPUT.
    outputs = paths["output"].read_text(encoding="utf-8-sig").splitlines()
    assert "upgrade_run=2" in outputs and "upgrade_run=1" not in outputs and "flaky=true" in outputs


@pytest.mark.platforms("posix")
def test_a_leg_that_fails_twice_fails_and_a_known_failure_is_never_retried(tmp_path):
    (tmp_path / "red").mkdir()
    red, paths = _leg(tmp_path / "red", {"install": ["flake", "flake"]})
    assert red.returncode == 1
    assert json.loads(paths["counts"].read_text(encoding="utf-8-sig")) == {"stage": 2, "install": 2}
    assert "FLAKY" not in paths["summary"].read_text(encoding="utf-8-sig") and "failed on both attempts" in red.stdout

    (tmp_path / "known").mkdir()
    known, paths = _leg(tmp_path / "known", {"upgrade": ["known"]})
    assert known.returncode == 0
    # One pass only, and the stamp check after a known failure is skipped as before.
    assert json.loads(paths["counts"].read_text(encoding="utf-8-sig")) == {"stage": 1, "install": 1, "upgrade": 1}
    assert "known_failure=fixture-known" in paths["output"].read_text(encoding="utf-8-sig").splitlines()
    assert not (paths["logs"] / "attempt-1").exists()


@pytest.mark.platforms("posix")
def test_a_leg_that_fails_on_anything_but_a_network_fault_fails_at_once_without_a_retry(tmp_path):
    result, paths = _leg(tmp_path, {"install": ["fail", "pass"]})
    assert result.returncode == 1, result.stdout + result.stderr
    # The pass that would have gone green never ran: the failure was not a network fault.
    assert json.loads(paths["counts"].read_text(encoding="utf-8-sig")) == {"stage": 1, "install": 1}
    assert "not retried" in result.stdout and "E2E ASSERTION FAILED: the fixture's own check" in result.stdout
    assert "not retried" in paths["summary"].read_text(encoding="utf-8-sig")
    assert not (paths["logs"] / "attempt-1").exists() and "FLAKY" not in result.stdout
    assert not _alive(int((paths["work"] / "gateway.pid").read_text(encoding="utf-8-sig"))), \
        "the failed phase's leftover process outlived the leg"


@pytest.mark.platforms("posix")
def test_only_a_fault_in_the_last_lines_that_was_not_retried_away_earns_a_retry(tmp_path):
    result, paths = _leg(tmp_path, {"install": ["fail-after-survived-faults", "pass"]})
    assert result.returncode == 1, result.stdout + result.stderr
    assert json.loads(paths["counts"].read_text(encoding="utf-8-sig")) == {"stage": 1, "install": 1}
    assert "not retried" in result.stdout


@pytest.mark.platforms("posix")
def test_a_hung_pass_is_stopped_at_its_pass_timeout_and_fails_without_a_retry(tmp_path):
    began = time.monotonic()
    result, paths = _leg(tmp_path, {"install": ["hang", "pass"]}, extra=("--pass-timeout", "3"))
    # The fixture never ends by itself: the leg dies on its own clock, not the job's.
    assert time.monotonic() - began < 60
    assert result.returncode == 124, result.stdout + result.stderr
    assert json.loads(paths["counts"].read_text(encoding="utf-8-sig")) == {"stage": 1, "install": 1}
    assert "timed out" in result.stdout and "not retried" in result.stdout


def test_a_network_fault_is_not_retried_when_the_budget_cannot_hold_another_pass(tmp_path, monkeypatch, capsys):
    leg_retry = _leg_retry_module()
    console = tmp_path / "console"
    console.write_text("HTTPError: Response code 618 (jwt:expired) for https://example.test/kit.zip\n")
    passes = []

    def failed_pass(command, phases, scratch, owners, deadline=None):
        passes.append(deadline)
        clock.now += 700  # the failed pass took 700 s of the 1000 s budget
        return 1, "install", scratch / "outputs", [], console

    clock = type("Clock", (), {"now": 0.0, "monotonic": lambda self: self.now, "time": lambda self: 0.0})()
    monkeypatch.setattr(leg_retry, "time", clock)
    monkeypatch.setattr(leg_retry, "run_pass", failed_pass)
    assert leg_retry.main(["--budget", "1000", "--", "leg"]) == 1
    assert passes == [1000.0]
    out = capsys.readouterr().out
    assert "on a network fault" in out and "--budget leaves 300s, less than the 700s" in out


def test_the_job_deadline_cuts_the_budget_to_the_time_setup_left(monkeypatch):
    leg_retry = _leg_retry_module()
    monkeypatch.setattr(leg_retry.time, "time", lambda: 10_000.0)
    # A 30 min job whose setup took 20 min leaves the leg 7 min (3 min kept for evidence upload).
    assert leg_retry._parse(["--budget", "1320", "--job-deadline", "10420", "--", "leg"]).budget == 420
    assert leg_retry._parse(["--budget", "300", "--job-deadline", "10420", "--", "leg"]).budget == 300


@pytest.mark.platforms("posix")
def test_a_runner_that_lost_its_network_earns_the_leg_a_retry(tmp_path):
    # tonight's macOS miss: install.sh's pinned uv download never connected.
    driver = DRIVER.replace(
        'print("HTTPError: Response code 618 (jwt:expired) for https://release-assets.githubusercontent.com/kit.zip")',
        'print("[+03:46]     curl: (28) Failed to connect to releases.astral.sh port 443 after 225015 ms: '
        'Couldn\'t connect to server")')
    result, _paths = _leg(tmp_path, {"install": ["flake", "pass"]}, driver_source=driver)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "on a network fault: [+03:46]     curl: (28) Failed to connect to releases.astral.sh" in result.stdout


def test_a_progress_meter_redrawn_with_bare_carriage_returns_stays_one_judged_line(tmp_path):
    console = tmp_path / "console"
    console.write_bytes(b"curl: (22) The requested URL returned error: 503\n"
                        + b"".join(b"\r %3d%%" % (n % 100) for n in range(1000)) + b"\nE2E step failed\n")
    assert _leg_retry_module().transient_signature(console) == "curl: (22) The requested URL returned error: 503"


ASSETS = ROOT / "tests" / "install" / "e2e-assets"
# ffmpeg and ffprobe stand-ins for record-start.sh / record-stop.sh: the shim records until it
# reads the quit key on its live stdin, which record-start.sh feeds from its control FIFO.
FFMPEG = """#!/usr/bin/env bash
out="${@: -1}"
printf frames > "$out"
while IFS= read -r -t 60 -n1 key; do [ "$key" = q ] && exit 0; done
"""


@pytest.mark.platforms("posix")
def test_a_retried_leg_keeps_the_running_recorders_state_so_the_recording_still_stops(tmp_path):
    shims = tmp_path / "bin"
    shims.mkdir()
    for name, body in (("ffmpeg", FFMPEG), ("ffprobe", "#!/usr/bin/env bash\necho 2.5\n")):
        (shims / name).write_text(body, encoding="utf-8")
        (shims / name).chmod(0o755)
    env = {**os.environ, "PATH": f"{shims}{os.pathsep}{os.environ['PATH']}"}

    def start_recorder(logs: Path, leg_env: dict) -> None:
        # The action's start step, as the workflows run it before the leg.
        subprocess.run(["bash", str(ASSETS / "record-start.sh"), str(logs / "recording.mkv"), "-f", "lavfi"],
                       # The recorder outlives the script: a captured pipe would never close.
                       env=leg_env, check=True, timeout=30, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    try:
        result, paths = _leg(tmp_path, {"install": ["flake", "pass"]}, env=env, prepare=start_recorder)
        assert result.returncode == 0, result.stdout + result.stderr
        # The action's stop step after the passing retry.
        stop = subprocess.run(["bash", str(ASSETS / "record-stop.sh"), str(paths["logs"] / "recording.mkv")],
                              env=env, capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
        assert stop.returncode == 0, stop.stdout + stop.stderr
        assert (paths["logs"] / "attempt-1" / "install-1.log").exists()
    finally:
        # A recorder the stop step never reached quits on the key, wherever its FIFO was moved.
        for control in tmp_path.rglob("recording.mkv.ctl"):
            try:
                descriptor = os.open(control, os.O_WRONLY | os.O_NONBLOCK)
            except OSError:
                continue
            os.write(descriptor, b"q")
            os.close(descriptor)


# A first failing pass leaves a gateway that detached into its own session (out of the phase's
# process group), listening and recorded in HERMES_HOME/gateway.pid as gateway.status writes it.
# A retry that finds it still listening has reused the first pass's runtime.
GATEWAY_DRIVER = r'''
import json, os, socket, subprocess, sys
from pathlib import Path
sys.path.insert(0, os.environ["FAKE_ROOT"])
from gateway.status import get_process_start_time
from tests.waiting import wait_until
phase = sys.argv[1]
work, logs = Path(os.environ["FAKE_WORK"]), Path(os.environ["FAKE_LOGS"])
counts = Path(os.environ["FAKE_COUNTS"])
seen = json.loads(counts.read_text()) if counts.exists() else {}
seen[phase] = seen.get(phase, 0) + 1
counts.write_text(json.dumps(seen))
port_file = Path(os.environ["FAKE_PORT"])
if phase == "stage" and port_file.exists():
    try:
        socket.create_connection(("127.0.0.1", int(port_file.read_text())), timeout=2).close()
        print("the retry reached the first pass's gateway")
        sys.exit(1)
    except OSError:
        pass
(logs / f"{phase}-{seen[phase]}.log").write_text("ran")
home = work / "home" / ".hermes"
home.mkdir(parents=True, exist_ok=True)
if phase == "install" and seen[phase] == 1:
    gateway = subprocess.Popen([sys.executable, "-c", (
        "import os, socket, sys, time; s = socket.socket(); s.bind(('127.0.0.1', 0)); s.listen();"
        "open(sys.argv[1], 'w').write(str(s.getsockname()[1]));"
        "deadline = time.monotonic() + 120\n"
        "while time.monotonic() < deadline and not os.path.exists(sys.argv[1] + '.stop'): time.sleep(0.05)"),
        str(port_file)],
        start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    wait_until(lambda: port_file.exists() or gateway.poll() is not None, timeout=30,
               what="the fake gateway to listen")
    if not port_file.exists():
        sys.exit(f"the fake gateway exited {gateway.returncode} before it listened")
    start = get_process_start_time(gateway.pid) + int(os.environ.get("FAKE_START_SKEW", "0"))
    (home / "gateway.pid").write_text(json.dumps({"pid": gateway.pid, "start_time": start}))
    print("curl: (22) The requested URL returned error: 503")
    sys.exit(1)
'''


@pytest.mark.platforms("posix")
def test_a_retry_stops_the_first_pass_gateway_by_its_recorded_identity_and_starts_from_a_fresh_workroot(tmp_path):
    def leg(name: str, skew: int):
        root = tmp_path / name
        root.mkdir()
        env = {**os.environ, "FAKE_ROOT": str(ROOT), "FAKE_PORT": str(root / "port"), "FAKE_START_SKEW": str(skew)}
        work = root / "work"
        result, paths = _leg(root, {}, driver_source=GATEWAY_DRIVER, env=env,
                             extra=("--gateway-home", str(work / "home" / ".hermes"),
                                    "--archive", f"{work}={root / 'work-attempt-1'}"))
        record = root / "work-attempt-1" / "home" / ".hermes" / "gateway.pid"
        pid = json.loads((record if record.exists() else work / "home" / ".hermes" / "gateway.pid").read_text(encoding="utf-8-sig"))["pid"]
        return result, paths, root, pid

    pids, roots = [], []
    try:
        result, paths, root, pid = leg("proven", 0)
        pids.append(pid)
        roots.append(root)
        assert result.returncode == 0, result.stdout + result.stderr
        assert not _alive(pid), "the first pass's gateway survived into the retry"
        # The retry ran in a fresh workroot; the first pass's whole workroot is kept aside.
        assert (root / "work-attempt-1" / "home" / ".hermes" / "gateway.pid").exists()
        assert not (paths["work"] / "home" / ".hermes" / "gateway.pid").exists()

        # A live process whose start time is not the recorded one is never killed, and the leg is
        # not retried with it still running.
        result, paths, root, pid = leg("unproven", 10_000)
        pids.append(pid)
        roots.append(root)
        assert result.returncode == 1 and "not retried" in result.stdout, result.stdout + result.stderr
        assert _alive(pid)
        assert json.loads(paths["counts"].read_text(encoding="utf-8-sig")) == {"stage": 1, "install": 1}
    finally:
        # The detached gateway is not this test's child: it stops itself on its stop file.
        for root in roots:
            (root / "port.stop").write_text("", encoding="utf-8")
        deadline = time.monotonic() + 10
        while any(map(_alive, pids)) and time.monotonic() < deadline:
            time.sleep(0.05)


def _leg_retry_module():
    spec = importlib.util.spec_from_file_location("leg_retry_under_test", LEG_RETRY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("failing", ["OpenProcess", "AssignProcessToJobObject", "NtResumeProcess"])
def test_a_windows_phase_that_cannot_join_its_job_is_killed_and_every_handle_closed(monkeypatch, failing):
    leg_retry = _leg_retry_module()
    calls: list[tuple] = []

    class Kernel32:
        def __getattr__(self, name):
            results = {"CreateJobObjectW": 11, "OpenProcess": 22, "AssignProcessToJobObject": 1,
                       "TerminateJobObject": 1, "CloseHandle": 1}

            def call(*args):
                calls.append((name, *args))
                return 0 if name == failing else results[name]
            return call

    class Ntdll:
        def NtResumeProcess(self, handle):
            calls.append(("NtResumeProcess", handle))
            return 0xC0000001 if failing == "NtResumeProcess" else 0

    class Ctypes:
        @staticmethod
        def get_last_error():
            return 5

        @staticmethod
        def WinError(code):
            return OSError(code, "injected")

    class Child:
        pid = 4242

        def kill(self):
            calls.append(("kill",))

        def wait(self):
            calls.append(("wait",))
            return 1

    monkeypatch.setattr(leg_retry.subprocess, "Popen", lambda *args, **kwargs: Child())
    owners = leg_retry._WindowsJobs.__new__(leg_retry._WindowsJobs)
    owners._ctypes, owners._kernel32, owners._ntdll = Ctypes(), Kernel32(), Ntdll()

    with pytest.raises(OSError):
        owners.start(["phase"], {}, None)
    names = [call[0] for call in calls]
    # The suspended child never made it into the job, so nothing else would ever stop it.
    assert "kill" in names and names.index("kill") < names.index("wait"), names
    assert ("TerminateJobObject", 11, 1) in calls and ("CloseHandle", 11) in calls
    assert (("CloseHandle", 22) in calls) == (failing != "OpenProcess")
