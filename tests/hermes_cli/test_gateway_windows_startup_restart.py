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
                                  "logon-over-two-generation-lines", "logon-over-a-tab-prefixed-generation",
                                  "stop-when-the-login-item-lookup-fails",
                                  "stop-during-an-update-wait-over-a-damaged-generation",
                                  "generation-directory-update-at-logon", "record-unreadable-during-the-update-wait"])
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
    if case.startswith("logon-over"):  # damaged, never bumped: the entry and Hermes must read it alike
        generation.write_bytes(b"1\r\n2\r\n" if "lines" in case else b"\t5\r\n")
    if case == "stop-during-an-update-wait-over-a-damaged-generation":
        generation.write_bytes(b"\xff\xfe")
        marker.write_text(live, encoding="ascii", newline="")
        chainer = _chainer(entry)
        time.sleep(2)  # health: allow HX013 -- the entry must be waiting on the update; nothing signals it
        gateway_windows.stop()  # rewrites the damaged record: this logon must not launch afterwards
        marker.unlink()
        assert chainer.wait(timeout=90) == 0
        assert _runs(runs) == [], "launched after a stop during the update wait"
        return

    if case == "stop-over-a-damaged-generation":  # never aborts the stop; read as no generation
        gateway_windows.get_task_script_path().with_suffix(".relaunch-generation").write_bytes(b"\xff\xfe" + b"9" * 40)
    if case == "record-unreadable-during-the-update-wait":  # a read that fails is no stop: keep waiting
        generation.write_bytes(b"5\r\n")
        marker.write_text(live, encoding="ascii", newline="")
        chainer = _chainer(entry)
        time.sleep(2)  # health: allow HX013 -- the entry must be waiting on the update; nothing signals it
        generation.unlink()
        generation.mkdir()  # unreadable from here on
        time.sleep(1)  # health: allow HX013 -- at least one poll must read the unreadable record
        marker.unlink()
        assert chainer.wait(timeout=90) == 75  # launched; its 75 then meets the still-unreadable record
        assert _runs(runs) == ["run"], "an unreadable record during the wait was taken for a stop"
        return
    if case == "generation-directory-update-at-logon":  # damaged as Hermes reads it: never a stop
        generation.mkdir()
    logon_update = case in ("update-at-logon", "delegated-update-at-logon", "generation-directory-update-at-logon")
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
    elif case.startswith("logon-over"):
        expected, code = ["run", "run"], 0  # launched and relaunched: no stop ever happened
    elif case == "update-during-run":
        expected, code = ["run"], 75  # the update relaunches it after the swap
    else:
        wait_until(lambda: _runs(runs), timeout=30)
        gateway_windows.stop()  # the production stop, while the entry waits to relaunch
        expected, code = ["run"], 75

    assert chainer.wait(timeout=90) == code
    assert _runs(runs) == expected
