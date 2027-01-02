"""The Startup-folder login item relaunches a gateway that exits 75 (#156780).

The Scheduled Task fallback writes a Startup-folder ``.vbs`` that chained the home's launcher once and
returned. Nothing then restarted a gateway that exited 75 (loop-liveness watchdog, lost host lock), so
it stayed down until the next logon. The chainer now relaunches 75 under a rolling cap every logon
shares, gives up when ``hermes gateway stop`` ran, and stays off an install a live update owns.

Both tests drive the production ``_install_startup_entry`` under a temp APPDATA and run the entry it
wrote with the real wscript.exe, so on origin/main they exercise the old entry.
"""

import os
import subprocess
import time
from pathlib import Path

import pytest

from hermes_cli import gateway_windows, update_lock
from tests.waiting import wait_until


def _fast(monkeypatch, delay_ms: int) -> None:
    try:
        from hermes_cli import gateway_windows_startup as startup
    except ImportError:  # origin/main renders its one-shot entry: no pause to shorten
        return
    monkeypatch.setattr(startup, "RESTART_DELAY_MS", delay_ms, raising=False)
    monkeypatch.setattr(startup, "UPDATE_POLL_MS", 200, raising=False)


def _install_entry(tmp_path, monkeypatch, exits_75: int, before_exit: str = "") -> tuple[Path, Path]:
    """The production entry for a temp home, chaining a stub launcher that logs each run and quits
    75 for its first ``exits_75`` runs, 0 after (running ``before_exit`` VBS first)."""
    monkeypatch.setenv("APPDATA", str(tmp_path / "AppData" / "Roaming"))
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    script_path = gateway_windows._write_task_script()  # the launchers an install writes, then a stub gateway
    runs = tmp_path / "runs.log"
    q = gateway_windows._quote_vbs_string
    stub = "\r\n".join([
        'Set fso = CreateObject("Scripting.FileSystemObject")',
        "n = 0",
        f"If fso.FileExists({q(str(runs))}) Then",
        f"  Set r = fso.OpenTextFile({q(str(runs))}, 1)",
        "  Do Until r.AtEndOfStream",
        "    r.ReadLine",
        "    n = n + 1",
        "  Loop",
        "  r.Close",
        "End If",
        f"Set f = fso.OpenTextFile({q(str(runs))}, 8, True)",
        'f.WriteLine "run"',
        "f.Close",
        before_exit,
        f"If n < {exits_75} Then WScript.Quit 75 Else WScript.Quit 0",
    ]) + "\r\n"
    script_path.with_suffix(".vbs").write_text(stub, encoding="utf-16", newline="")
    return gateway_windows._install_startup_entry(script_path), runs


def _runs(log: Path) -> list[str]:
    return log.read_text(encoding="ascii").split() if log.exists() else []


def _chainer(entry: Path) -> subprocess.Popen:
    wscript = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "wscript.exe"
    return subprocess.Popen([str(wscript), "//B", "//Nologo", str(entry)], stdin=subprocess.DEVNULL)


_UNKNOWN_READS = ("absent", "unreadable", "directory", "damaged")


def _logon_generation_property(monkeypatch, script: Path, marker: Path, live: str) -> None:
    """The entry's copy, the first question and the polls, over every shape a read can take: Hermes
    stops iff some successful read exceeds an earlier successful one (a stop only increments the
    record); absent, unreadable, directory and damaged reads count for nothing; otherwise it launches."""
    import shutil

    from hypothesis import HealthCheck, given, settings
    from hypothesis import strategies as hs

    from hermes_cli import gateway_windows_startup as st

    record = script.with_suffix(".relaunch-generation")
    real_read = Path.read_bytes
    unreadable = []
    monkeypatch.setattr(Path, "read_bytes", lambda self: (
        (_ for _ in ()).throw(PermissionError(13, "denied", str(self))) if unreadable and self == record
        else real_read(self)))
    stop, launch = st.STOP, st.LAUNCH
    base = vars(st).get("WAIT_KNOWN") or vars(st)["WAIT_BASE"]  # the waits the entry carries forward

    def put(read) -> None:
        unreadable.clear()
        if record.is_dir():
            shutil.rmtree(record)
        record.unlink(missing_ok=True)
        if read == "directory":
            record.mkdir()
        elif read == "damaged":
            record.write_bytes(b"\xff\xfe x")
        elif isinstance(read, int):
            record.write_bytes(f"{read}\r\n".encode())
        elif read == "unreadable":
            record.write_bytes(b"5\r\n")
            unreadable.append(True)

    def copy_of(read) -> str:  # what the entry passes for the record it read at logon
        return {"absent": "", "unreadable": "=?", "directory": "=?", "damaged": "=\xff x"}.get(read, f"={read}")

    a_read = hs.one_of(hs.sampled_from(_UNKNOWN_READS), hs.integers(min_value=1, max_value=12))

    @settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
    @given(copy=a_read, reads=hs.lists(a_read, min_size=1, max_size=6))
    def check(copy, reads) -> None:
        good = [r for r in (copy, *reads) if isinstance(r, int)]
        should_stop = any(later > earlier for i, earlier in enumerate(good) for later in good[i + 1:])
        phase, answer = "logon", None
        for index, read in enumerate(reads):
            put(read)
            if index == len(reads) - 1:
                marker.unlink(missing_ok=True)  # the update ends: the last question decides
            else:
                marker.write_text(live, encoding="ascii", newline="")
            answer = st.decide(script, copy_of(copy), phase)
            if answer in (stop, launch) or index == len(reads) - 1:
                break
            phase = f"wait:{answer - base}" if answer >= base else "wait:"  # what the entry passes back
        assert answer in (stop, launch) and (answer == stop) == should_stop, (copy, reads, answer)

    check()


def _marker_body(ct_offset: float) -> str:
    """A claim naming this test process as the updater, the way update_lock writes one."""
    ct = update_lock.process_create_time() + ct_offset
    return f"{os.getpid()}\n{int(time.time())}\nct:{ct:.3f}\n"


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("exits_75, logons, damage, runs_expected, codes", [
    (1, 1, None, 2, [0]),          # one restart request: relaunched once, then a clean exit ends it
    (99, 2, None, 7, [75, 75]),    # failing every start: 1 + 5 relaunches; the next logon's 75 finds
                                   # the rolling hour spent, so it gets its own launch and no relaunch
    (99, 2, "clock forward", 7, [75, 75]),  # the wall clock jumping an hour ahead frees no slot
    (1, 1, "x\r\n" * 5, 1, [75]),  # history it cannot read counts as the cap reached, never as zero
    (1, 1, "nan nan\r\n" * 5, 1, [75]),
    (1, 1, "", 1, [75]),           # an existing, empty ledger too
    (1, 1, "broken decision launcher", 1, [75]),  # no answer: main's one launch, no relaunch
])
def test_startup_entry_relaunches_75_under_a_rolling_cap_every_logon_shares(
        tmp_path, monkeypatch, exits_75, logons, damage, runs_expected, codes):
    _fast(monkeypatch, 200)
    entry, runs = _install_entry(tmp_path, monkeypatch, exits_75)
    script = gateway_windows.get_task_script_path()
    ledger = script.with_suffix(".relaunches")
    if damage == "broken decision launcher":
        script.with_name(script.stem + ".decide.vbs").write_text("this is not VBScript\r\n", encoding="utf-16")
    elif damage is not None and damage != "clock forward":
        ledger.write_text(damage, encoding="ascii", newline="")  # the rows as written, CRLF and all

    done = [_chainer(entry).wait(timeout=90)]
    if damage == "clock forward":  # every recorded wall time an hour and more back, as after the jump
        rows = ledger.read_text(encoding="ascii").splitlines()
        assert len(rows) == 5 and all(rows)  # the five relaunches, one clean row each
        ledger.write_text("".join(f"{float(row.split()[0]) - 3700:.3f} {' '.join(row.split()[1:])}\r\n"
                                  for row in rows), encoding="ascii", newline="")
    done += [_chainer(entry).wait(timeout=90) for _ in range(logons - 1)]

    assert _runs(runs) == ["run"] * runs_expected
    assert done == codes


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("case", ["update-at-logon", "delegated-update-at-logon", "stale-update-at-logon",
                                  "update-during-run", "stop-during-pause", "stop-over-a-damaged-generation",
                                  "stop-when-the-login-item-lookup-fails", "stop-during-the-update-wait",
                                  "logon-generation-reads"])
def test_startup_entry_stays_off_a_stopped_gateway_and_a_live_update(tmp_path, monkeypatch, case):
    """``pause-for-update`` drains to 75 too, and a stop leaves no PID to drain in the pause after a
    75: neither may be undone by a relaunch. The marker is the one ``update_lock`` names for this
    home, judged by its rule: a claim whose creation time does not match is a dead updater's."""
    _fast(monkeypatch, 8_000 if case.startswith("stop") else 200)
    live, stale = _marker_body(0.0), _marker_body(-100.0)
    if case == "delegated-update-at-logon":  # a dead owner handed over; an unusable delegate line first
        ct = update_lock.process_create_time()
        live = f"{stale}delegate:4294967296 ct:{ct:.3f}\ndelegate:{os.getpid()} ct:{ct:.3f}\n"
    assert update_lock.judge_marker(live.encode())[0] != "dead"  # this process: a running updater
    assert update_lock.judge_marker(stale.encode())[0] == "dead"  # pid reused since the claim
    source = tmp_path / "marker.src"
    source.write_text(live, encoding="ascii", newline="")
    q = gateway_windows._quote_vbs_string
    root_marker = tmp_path / "hermes" / ".hermes-update-in-progress"
    entry, runs = _install_entry(
        tmp_path, monkeypatch, exits_75=0 if case.endswith("update-at-logon") and "stale" not in case else 1,
        before_exit=(f'CreateObject("Scripting.FileSystemObject").CopyFile {q(str(source))}, {q(str(root_marker))}'
                     if case == "update-during-run" else ""))
    marker = update_lock.update_marker_path()
    assert marker == root_marker  # the entry watches the marker the updater writes for this home
    generation = gateway_windows.get_task_script_path().with_suffix(".relaunch-generation")
    if case == "stop-when-the-login-item-lookup-fails":  # e.g. gateway-service is a file: still drains
        reached = []
        monkeypatch.setattr(gateway_windows, "get_task_script_path", lambda: (_ for _ in ()).throw(
            NotADirectoryError(20, "Not a directory", "gateway-service")))
        monkeypatch.setattr(gateway_windows, "_collect_gateway_stop_pids", lambda pid=None: reached.append(pid) or [])
        gateway_windows.stop()
        assert reached, "the stop never reached PID discovery"  # (called once per discovery pass)
        return
    if case == "logon-generation-reads":  # every sequence of reads at logon, through decide()
        _logon_generation_property(monkeypatch, gateway_windows.get_task_script_path(), marker, live)
        return
    if case == "stop-during-the-update-wait":  # a real stop, with the real entry waiting on an update
        generation.write_bytes(b"5\r\n")
        marker.write_text(live, encoding="ascii", newline="")
        chainer = _chainer(entry)
        time.sleep(2)  # health: allow HX013 -- the entry must be waiting on the update; nothing signals it
        gateway_windows.stop()  # 5 -> 6: two successful reads, increased
        marker.unlink()
        assert chainer.wait(timeout=90) == 0
        assert _runs(runs) == [], "launched after a stop during the update wait"
        return
    if case == "stop-over-a-damaged-generation":  # never aborts the stop; read as no generation
        generation.write_bytes(b"\xff\xfe" + b"9" * 40)
    logon_update = case in ("update-at-logon", "delegated-update-at-logon")
    if logon_update or case == "stale-update-at-logon":
        marker.write_text(live if logon_update else stale, encoding="ascii", newline="")
    chainer = _chainer(entry)
    if logon_update:
        time.sleep(3)  # health: allow HX013 -- the entry must stay off for this long: nothing signals "not launched"
        assert _runs(runs) == [], "launched into a live update"
        marker.unlink()  # the update finished: the logon's launch follows
        expected, code = ["run"], 0
    elif case == "stale-update-at-logon":
        expected, code = ["run", "run"], 0  # a dead updater's claim holds nothing off
    elif case == "update-during-run":
        expected, code = ["run"], 75  # the update relaunches it after the swap
    else:
        wait_until(lambda: _runs(runs), timeout=30)
        gateway_windows.stop()  # the production stop, while the entry waits to relaunch
        expected, code = ["run"], 75

    assert chainer.wait(timeout=90) == code
    assert _runs(runs) == expected
