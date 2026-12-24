"""Post-commit outcomes (contract C3) on the real Windows hand-off script.

A real ``windows.ps1`` drives a real published launcher whose ``hermes``
application is a scripted stand-in: once ``hermes update`` exits 0 the install
is on the new version, so nothing afterwards may report "still on the previous
version", and the hand-off's own supervision (watchdog, probes, marker
release) must not turn healthy work into a failure.
"""
from __future__ import annotations

from datetime import datetime
import json
import os
from contextlib import ExitStack
from pathlib import Path
import subprocess
import time

import pytest

from hermes_cli.update_lock import _try_lock
from tests.installation_launcher_fixture import publish_fixture_launcher
from tests.scripts.desktop_update.windows_handoff_support import _log
from tests.waiting import wait_until

ROOT = Path(__file__).resolve().parent.parent.parent.parent
SCRIPT = ROOT / 'scripts/desktop-update/windows.ps1'
CLI = """
import ctypes, json, os, subprocess, sys, time
from pathlib import Path
def main():
    if '--version' in sys.argv:
        print('Install directory: ' + str(Path(__file__).resolve().parents[1])); return 0
    if '--help' in sys.argv:
        if os.environ.get('HANDOFF_HELP_HANG'):
            time.sleep(600)
        print('--keep-stash'); return 0
    with Path(os.environ['HANDOFF_CALLS']).open('a') as stream:
        stream.write(json.dumps(sys.argv[1:]) + '\\n')
    if sys.argv[1:2] != ['update']:
        return 0
    busy = float(os.environ.get('HANDOFF_BUSY_SECONDS', '0'))
    end = time.monotonic() + busy
    while time.monotonic() < end:   # pipe-silent, CPU-busy (download/extract shape)
        pass
    if os.environ.get('HANDOFF_DELEGATE'):
        # Leave a live process running under the claim, named on line 4.
        child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'],
                                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        Path(os.environ['HANDOFF_DELEGATE']).write_text(str(child.pid))
        # update_lock's delegate line: pid + creation time (GetProcessTimes, limited rights).
        k32 = ctypes.windll.kernel32
        k32.OpenProcess.restype = ctypes.c_void_p
        handle = ctypes.c_void_p(k32.OpenProcess(0x1000, False, child.pid))
        times = [ctypes.c_ulonglong() for _ in range(4)]
        k32.GetProcessTimes(handle, *[ctypes.byref(t) for t in times])
        k32.CloseHandle(handle)
        ct = times[0].value / 1e7 - 11644473600
        marker = Path(os.environ['HERMES_HOME']) / '.hermes-update-in-progress'
        head = marker.read_bytes().decode().split('\\n')[:3]
        marker.write_bytes(('\\n'.join(head) + '\\ndelegate:%d ct:%.3f\\n' % (child.pid, ct)).encode())
    if os.environ.get('HANDOFF_HANG'):
        print(os.environ['HANDOFF_HANG'], flush=True)
        time.sleep(300)
        # ASCII only: the hand-off runs this child as `python -I`, which ignores PYTHONIOENCODING, so a
        # piped stdout is cp1252 on Windows and a check mark would raise UnicodeEncodeError before the hang.
    stamp = os.environ.get('HANDOFF_LOG_THEN_HANG')   # one update.log write, the banner, then silence
    if stamp:
        log = Path(os.environ['HERMES_HOME']) / 'logs' / 'update.log'
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text('Code updated!\\n', encoding='utf-8')
        Path(stamp).write_text(repr(time.time()), encoding='utf-8')
        print('Code updated!', flush=True)
        time.sleep(300)
    receipt = os.environ.get('HANDOFF_RECEIPT')   # this run's finalized receipt: outcome[,correlation]
    if receipt:
        outcome, correlation = (receipt.split(',') + [''])[:2]
        receipt_dir = Path(os.environ['HERMES_HOME']) / 'logs' / 'update_receipts'
        receipt_dir.mkdir(parents=True, exist_ok=True)
        record = json.dumps({'correlation_id': correlation or os.environ.get('HERMES_UPDATE_CORRELATION_ID'),
                             'outcome': outcome, 'finished_at': '2026-10-05T12:00:00+00:00'}, indent=2)
        if os.environ.get('HANDOFF_PM_OVERWRITES_LATEST'):
            (receipt_dir / 'latest-update.json').write_text(record, encoding='utf-8')
            (receipt_dir / 'latest.json').write_text(
                json.dumps({'kind': 'sync', 'outcome': 'ok', 'finished_at': '2026-10-05T12:00:01+00:00'}, indent=2),
                encoding='utf-8',
            )
        elif os.environ.get('HANDOFF_OLD_PARENT_CLOSED'):   # new child left it open; a pre-PMF-01 parent closed it
            open_copy = json.loads(record)
            open_copy.update(outcome='running', finished_at=None)
            (receipt_dir / 'latest-update.json').write_text(json.dumps(open_copy, indent=2), encoding='utf-8')
            (receipt_dir / 'latest.json').write_text(record, encoding='utf-8')
        else:
            (receipt_dir / 'latest.json').write_text(record, encoding='utf-8')
        return int(os.environ.get('HANDOFF_EXIT', '0'))
    print('Update complete!', flush=True)
    return 0
if __name__ == '__main__':
    sys.exit(main())
"""


def _handoff(tmp_path: Path, *args: str, verify: str = 'pass\n', timeout: int = 150, prepare=None, after_start=None, **env: str):
    install = tmp_path / 'checkout'
    publish_fixture_launcher(install, CLI)
    (install / 'hermes_cli/desktop_update_verify.py').write_text(verify, encoding='utf-8')
    home = tmp_path / 'home'; home.mkdir()
    if prepare is not None:
        prepare(home, install)
    calls = tmp_path / 'calls.jsonl'
    proc = subprocess.Popen(
        ['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(SCRIPT),
         '-InstallRoot', str(install), '-NoUi', *args],
        cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        env={**os.environ, 'HERMES_HOME': str(home), 'HERMES_RUNTIME_DIR': str(tmp_path / 'empty-store'),
             'HANDOFF_CALLS': str(calls), 'PYTHONIOENCODING': 'utf-8', **env},
    )
    try:
        if after_start is not None:
            after_start(home, proc)
        out, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        subprocess.run(['taskkill', '/T', '/F', '/PID', str(proc.pid)], capture_output=True, check=False)
        out, _ = proc.communicate()
        pytest.fail(f'hand-off did not finish within {timeout}s: {out}')
    finally:
        if proc.poll() is None:
            subprocess.run(['taskkill', '/T', '/F', '/PID', str(proc.pid)], capture_output=True, check=False)
            proc.communicate()
    argv = [json.loads(line) for line in calls.read_text(encoding='utf-8-sig').splitlines()] if calls.exists() else []
    result_path = home / '.hermes-update-result.json'
    result = json.loads(result_path.read_text(encoding='utf-8-sig')) if result_path.is_file() else None
    return proc.returncode, out, argv, result, home


@pytest.mark.platforms('windows')
def test_verify_failure_after_a_committed_update_is_ok_with_warnings(tmp_path: Path) -> None:
    code, out, argv, result, _ = _handoff(tmp_path, verify='raise SystemExit(3)\n')
    assert code == 0, out
    assert (result['ok'], result['exit_code'], result['manual']) == (True, 0, True), result
    assert [w.split(':')[0] for w in result['warnings']] == ['verify'], result
    assert result['message'].startswith('Hermes was updated, but'), result
    assert 'previous version' not in result['message']
    # The fleet the Desktop stopped is still brought back.
    assert argv[-1] == ['gateway', 'start', '--all'], argv


@pytest.mark.platforms('windows')
def test_result_is_atomic_json_carrying_started_at_and_warnings(tmp_path: Path) -> None:
    started = int(time.time()) - 5
    code, out, _, result, home = _handoff(tmp_path, HERMES_UPDATE_STARTED_AT=str(started))
    assert code == 0, out
    assert (result['ok'], result['started_at'], result['warnings']) == (True, started, []), result
    assert not list(home.glob('.hermes-update-result.json.*.tmp'))


@pytest.mark.platforms('windows')
def test_a_result_that_cannot_be_published_leaves_no_tmp_file(tmp_path: Path) -> None:
    # Write-Result's Move/Replace fail (the result path is a directory): its <result>.<pid>.tmp
    # must not be left beside it, one per hand-off, forever.
    code, out, _, result, home = _handoff(
        tmp_path, '-NoGateway', prepare=lambda home, _install: (home / '.hermes-update-result.json').mkdir())
    assert code == 0, out
    assert result is None
    assert not list(home.glob('.hermes-update-result.json.*.tmp')), list(home.iterdir())


@pytest.mark.platforms('windows')
@pytest.mark.parametrize(('receipt', 'ok'), [('interrupted', True), ('partial', True), ('interrupted,another-run', False),
                                             ('failed', False)])
def test_nonzero_exit_after_the_commit_point_is_installed_with_a_followup(tmp_path: Path, receipt: str, ok: bool) -> None:
    # Contract C3: `hermes update` exits 130 / 1 AFTER its commit point (Ctrl-C after the code
    # moved, a parked autostash). Its own receipt (matched by the correlation id) says so: the
    # result must report the update installed with an owed follow-up, never "update failed".
    code, out, argv, result, _ = _handoff(tmp_path, HANDOFF_RECEIPT=receipt, HANDOFF_EXIT='130')
    if ok:
        assert code == 0, out
        assert (result['ok'], result['exit_code'], result['manual']) == (True, 0, True), result
        assert result['message'].startswith('Hermes was updated, but'), result
        assert [w.split(':')[0] for w in result['warnings']] == ['update'], result
        assert argv[-1] == ['gateway', 'start', '--all'], argv   # the post-commit steps still run
    else:
        assert code == 130, out
        assert (result['ok'], result['exit_code']) == (False, 130), result


@pytest.mark.platforms('windows')
def test_committed_receipt_survives_intervening_pm_sync_in_latest_json(tmp_path: Path) -> None:
    """PMF-01: a PM sync overwriting ``latest.json`` must not blind ``windows.ps1`` to a committed
    update recorded in ``latest-update.json``."""
    code, out, argv, result, _ = _handoff(
        tmp_path, HANDOFF_RECEIPT='interrupted', HANDOFF_EXIT='130', HANDOFF_PM_OVERWRITES_LATEST='1',
    )
    assert code == 0, out
    assert (result['ok'], result['exit_code'], result['manual']) == (True, 0, True), result
    assert result['message'].startswith('Hermes was updated, but'), result
    assert argv[-1] == ['gateway', 'start', '--all'], argv


@pytest.mark.platforms('windows')
def test_run_left_open_in_latest_update_but_closed_by_pre_pmf01_parent_is_committed(tmp_path: Path) -> None:
    """Updating FROM a pre-PMF-01 release: the new completion child's open copy stays in
    ``latest-update.json`` when the old parent, Ctrl-C'd after the commit point, closes the run
    in ``latest.json`` only. The hand-off still sees the commit."""
    code, out, argv, result, _ = _handoff(
        tmp_path, HANDOFF_RECEIPT='interrupted', HANDOFF_EXIT='130', HANDOFF_OLD_PARENT_CLOSED='1',
    )
    assert code == 0, out
    assert (result['ok'], result['exit_code'], result['manual']) == (True, 0, True), result
    assert result['message'].startswith('Hermes was updated, but'), result
    assert argv[-1] == ['gateway', 'start', '--all'], argv


@pytest.mark.platforms('windows')
def test_result_finished_at_is_stamped_after_the_r6_release_wait(tmp_path: Path) -> None:
    released_at = 0
    with ExitStack() as held:
        def hold_checkout(_home: Path, install: Path) -> None:
            lock = held.enter_context((install / '.hermes-update.lock').open('w+b'))
            assert _try_lock(lock.fileno())

        def release_after_wait(home: Path, proc: subprocess.Popen) -> None:
            nonlocal released_at
            wait_until(lambda: 'keeping the update marker' in _log(home) or proc.poll() is not None,
                       timeout=90, what='hand-off to observe the held checkout lock')
            assert 'keeping the update marker' in _log(home), _log(home)
            # Write-Result precedes the R6 wait. Hold into a distinct Unix second so
            # a missing second publication cannot pass by timestamp coincidence.
            result_path = home / '.hermes-update-result.json'
            initial = json.loads(result_path.read_text(encoding='utf-8-sig'))['finished_at']
            wait_until(lambda: int(time.time()) > initial, what='a distinct release timestamp')
            released_at = int(time.time())
            held.close()

        code, out, _, result, _ = _handoff(
            tmp_path, '-NoGateway', prepare=hold_checkout, after_start=release_after_wait,
        )
    assert code == 0, out
    assert result is not None and result['ok'] is True and result['finished_at'] >= released_at, result


@pytest.mark.platforms('windows')
def test_marker_with_a_live_delegate_is_handed_to_it_at_finish(tmp_path: Path) -> None:
    # A7 release rule: the owner deletes its claim unless a delegate still runs; then that
    # delegate becomes the owner (canonical body, started_at kept, no delegate line).
    pid_file = tmp_path / 'delegate.pid'
    try:
        code, out, _, _result, home = _handoff(tmp_path, HANDOFF_DELEGATE=str(pid_file))
        assert code == 0, out
        marker = (home / '.hermes-update-in-progress').read_bytes().decode().split('\n')
        assert marker[0] == pid_file.read_text(encoding='utf-8-sig'), marker
        assert marker[2].startswith('ct:') and marker[3:] == [''], marker
    finally:
        if pid_file.exists():
            subprocess.run(['taskkill', '/F', '/PID', pid_file.read_text(encoding='utf-8-sig')], capture_output=True, check=False)


@pytest.mark.platforms('windows')
def test_watchdog_remap_after_banner_reports_interrupted_followups(tmp_path: Path) -> None:
    code, out, _argv, result, _ = _handoff(
        tmp_path, '-NoGateway', HANDOFF_HANG='Update complete! (v1.0.0)',
        HERMES_UPDATE_STEP_IDLE_SECONDS='3',
    )
    assert code == 0, out
    assert (result['ok'], result['manual']) == (True, True), result
    assert any('interrupted' in w for w in result['warnings']), result


@pytest.mark.platforms('windows')
def test_cpu_busy_pipe_silent_update_is_not_killed_by_the_idle_watchdog(tmp_path: Path) -> None:
    code, out, _argv, result, _ = _handoff(
        tmp_path, '-NoGateway', HANDOFF_BUSY_SECONDS='15', HERMES_UPDATE_STEP_IDLE_SECONDS='4',
    )
    assert code == 0, out
    assert (result['ok'], result['warnings']) == (True, []), result


@pytest.mark.platforms('windows')
def test_hanging_update_help_probe_is_bounded(tmp_path: Path) -> None:
    code, out, argv, _result, _ = _handoff(
        tmp_path, '-NoGateway', '-ProbeTimeoutSeconds', '10', timeout=120, HANDOFF_HELP_HANG='1',
    )
    assert code == 0, out
    assert argv[0][:2] == ['update', '--yes'] and '--keep-stash' not in argv[0], argv


@pytest.mark.platforms('windows')
def test_watchdog_remaps_a_hang_after_the_code_updated_banner(tmp_path: Path) -> None:
    """#156217: the restart/verify phase parks after "Code updated!", before "Update complete!"."""
    code, out, _argv, result, _ = _handoff(
        tmp_path, '-NoGateway', HANDOFF_HANG='Code updated!',
        HERMES_UPDATE_STEP_IDLE_SECONDS='3',
    )
    assert code == 0, out
    assert (result['ok'], result['manual']) == (True, True), result
    assert any('interrupted' in w for w in result['warnings']), result


@pytest.mark.platforms('windows')
def test_idle_ceiling_runs_from_the_last_update_log_write_not_a_second_window(tmp_path: Path) -> None:
    """A step that wrote update.log once and then went silent is cancelled one window later.

    The ceiling used to compare update.log with the fingerprint from the step's start only
    when it was reached, so that single early write bought a second full window (#156217).
    """
    idle = 12
    stamp = tmp_path / 'update-log-written-at'
    code, out, _argv, _result, home = _handoff(
        tmp_path, '-NoGateway', HANDOFF_LOG_THEN_HANG=str(stamp),
        HERMES_UPDATE_STEP_IDLE_SECONDS=str(idle), timeout=170,
    )
    assert code == 0, out
    log = (home / 'logs/desktop-update-handoff.log').read_text(encoding='utf-8-sig')
    stalled = [line for line in log.splitlines() if 'step stalled' in line]
    assert stalled, log
    cancelled_at = datetime.fromisoformat(stalled[0].split(' ', 1)[0]).timestamp()
    waited = cancelled_at - float(stamp.read_text(encoding='utf-8-sig'))
    # One window plus scheduling slack; a second window would land past 2 * idle.
    assert idle - 2 <= waited < idle * 1.5, f'cancelled {waited:.1f}s after the last update.log write (window {idle}s)\n{log}'
