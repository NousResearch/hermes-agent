"""Real-installer D7a activation, downgrade refusal, dependency change, locking, and cleanup (HACORE-893).

Runs inside the PM bwrap sandbox using HEAD's own ``scripts/install.sh``, a local bare origin, and
real ``hermes update`` / ``hermes update --check-state-compat`` subprocesses. Covers:

* compatible upgrade activation with live ``state.db`` preservation and staging cleanup;
* changed-dependency generation switching (distinct ``environments/<gen>``);
* incompatible downgrade refusal when an active ``state_compat.feature.v1.*`` marker is unknown to
  the older target (``HEAD``, selected generation, and ``state.db`` bytes/mtime preserved);
* exclusive SQLite ``state.db`` lock and held checkout lock blocking cleanly without corrupting
  saved state or leaving stray staging/rollback artifacts.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path

import psutil
import pytest

from gateway.status import live_gateway_pid_for_home
from tests.e2e.core.upgrade import _helpers as H
from tests.e2e.core.upgrade import _install_helpers as I
from tests.e2e.core.upgrade.pm import _pm as P
from tests.fakes.fake_llm_provider import FakeLLMServer

pytestmark = [
    pytest.mark.platforms("linux"),
    pytest.mark.live_system_guard_bypass,
    pytest.mark.skipif(H.sandbox_required_reason() is not None, reason=str(H.sandbox_required_reason())),
    pytest.mark.skipif(shutil.which("git") is None, reason="git required"),
    pytest.mark.skipif(I.real_uv() is None, reason="uv required"),
]


def _fingerprint(path: Path) -> tuple[bytes, int]:
    st = path.stat()
    return hashlib.sha256(path.read_bytes()).digest(), st.st_mtime_ns


def _assert_clean_install(sb: I.Sandbox) -> None:
    assert not P.pending_marker(sb).exists(), P.diagnostics(sb)
    checkout_stray = [
        p.name
        for p in sb.checkout.iterdir()
        if p.name.endswith((".hermes-update-staging", ".hermes-update-old", ".tmp"))
        or p.name == ".rollback-requested"
    ]
    assert checkout_stray == [], f"stray checkout artifacts: {checkout_stray}"
    home_claims = list(sb.hermes_home.glob(".hermes-update-paused-gateways*.claim"))
    assert home_claims == [], f"orphan pause claims: {home_claims}"
    assert not (sb.checkout / ".git" / "hermes-update-pull").exists()


def _stop_sandbox_gateway(sb: I.Sandbox, *, timeout: float = 30.0) -> None:
    """Stop any client-auto-started gateway lingering under ``sb.hermes_home`` when bwrap is absent.

    ``hermes -z`` auto-starts a detached gateway for ``gateway.unmanaged_idle_exit_seconds``; bwrap
    reaps its PID namespace on exit, whereas bwrap-less runs leave that daemon holding ``state.db``
    open in WAL mode and blocking ``PRAGMA journal_mode=DELETE``.
    """
    if H.BWRAP_OK:
        return
    pid = live_gateway_pid_for_home(sb.hermes_home)
    if pid is None:
        return
    try:
        proc = psutil.Process(pid)
        if live_gateway_pid_for_home(sb.hermes_home) != pid:
            return
        proc.terminate()
        try:
            proc.wait(timeout=timeout)
        except psutil.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10.0)
    except psutil.NoSuchProcess:
        return


def _leave_wal(db: Path) -> None:
    """Switch ``db`` to rollback-journal mode once the last sandbox's gateway has let go of it.

    bwrap returns before the kernel has killed what is left in its PID namespace, and SQLite refuses
    to leave WAL, without waiting, while another process has the database open.
    """

    def switched() -> bool:
        with closing(sqlite3.connect(db)) as conn:
            try:
                return conn.execute("PRAGMA journal_mode=DELETE").fetchone() == ("delete",)
            except sqlite3.OperationalError as exc:
                if exc.sqlite_errorcode & 0xFF != sqlite3.SQLITE_BUSY:
                    raise
                return False

    H.wait_for(switched, timeout=30.0, what="the sandboxed gateway to release state.db")


def _turn_and_quiesce(sb: I.Sandbox, provider: FakeLLMServer, marker: str) -> None:
    try:
        P.turn(sb, provider, marker)
    finally:
        _stop_sandbox_gateway(sb)


def _format_listener_result(data: dict) -> str:
    summary = {k: v for k, v in data.items() if k not in ("before", "after", "stdout", "stderr", "gw_log", "error")}
    stdout = data.get("stdout") or ""
    stderr = data.get("stderr") or ""
    gw_log = data.get("gw_log") or ""
    error = data.get("error") or ""
    err_block = f"--- driver error ---\n{error}\n" if error else ""
    return (
        f"{err_block}"
        f"summary={json.dumps(summary, indent=2, sort_keys=True)}\n"
        f"before={json.dumps(data.get('before'), indent=2, sort_keys=True)}\n"
        f"after={json.dumps(data.get('after'), indent=2, sort_keys=True)}\n"
        f"--- update stdout ({len(stdout)} chars) ---\n{stdout}\n"
        f"--- update stderr ({len(stderr)} chars) ---\n{stderr}\n"
        f"--- gateway log ({len(gw_log)} chars) ---\n{gw_log}"
    )


@pytest.fixture(scope="module")
def provider():
    with FakeLLMServer(default_text="fake reply for d7a installer activation") as srv:
        yield srv


@pytest.fixture(scope="module")
def installed(tmp_path_factory, provider):
    root = tmp_path_factory.mktemp("pm-d7a-activation")
    sb, origin = P.install_head(root)
    try:
        P.configure(sb, provider.base_url)
        _turn_and_quiesce(sb, provider, "seed initial session state")
        db = sb.hermes_home / "state.db"
        assert db.is_file(), f"installer turn did not create state.db\n{P.diagnostics(sb)}"
        yield {"sb": sb, "origin": origin, "root": root, "provider": provider, "initial_sha": I.git("rev-parse", "HEAD", cwd=sb.checkout)}
    finally:
        _stop_sandbox_gateway(sb)


def test_compatible_upgrade_with_changed_dependencies_preserves_state_and_cleans_up(installed):
    sb, origin, root, provider = installed["sb"], installed["origin"], installed["root"], installed["provider"]
    db = sb.hermes_home / "state.db"
    before_gen = P.selected_generation(sb)
    probe_before = P.ok(sb.cli("update", "--check-state-compat"), "initial --check-state-compat failed")
    assert json.loads(probe_before.stdout)["compatible"] is True

    with closing(sqlite3.connect(db)) as conn:
        writer_before = conn.execute(
            "SELECT value FROM state_meta WHERE key = 'state_compat.writer.v1'"
        ).fetchone()
    assert writer_before is not None

    target = P.publish_dependency_release(origin, root, 101)
    up = P.update(sb, env=P.lazy_env(sb))
    P.ok(up, "dependency-changing upgrade failed")
    assert I.git("rev-parse", "HEAD", cwd=sb.checkout) == target
    after_gen = P.selected_generation(sb)
    assert after_gen != before_gen, f"expected distinct generation after uv.lock change: {before_gen}"
    assert (after_gen / "venv" / "bin" / "python").exists()
    with closing(sqlite3.connect(db)) as conn:
        writer_after = conn.execute(
            "SELECT value FROM state_meta WHERE key = 'state_compat.writer.v1'"
        ).fetchone()
    assert writer_after is not None
    _turn_and_quiesce(sb, provider, "post-upgrade turn preserves active state")
    _assert_clean_install(sb)


def test_incompatible_downgrade_refuses_before_swap_and_preserves_state_db(installed):
    sb, origin = installed["sb"], installed["origin"]
    db = sb.hermes_home / "state.db"
    if I.git("rev-parse", "HEAD", cwd=sb.checkout) == installed["initial_sha"]:
        target = P.publish_dependency_release(origin, installed["root"], 100)
        P.ok(P.update(sb, env=P.lazy_env(sb)), "setup upgrade before downgrade refusal failed")
        _stop_sandbox_gateway(sb)
        assert I.git("rev-parse", "HEAD", cwd=sb.checkout) == target
    current_sha = I.git("rev-parse", "HEAD", cwd=sb.checkout)
    assert current_sha != installed["initial_sha"]
    current_gen = P.selected_generation(sb)
    marker_key = "state_compat.feature.v1.d7a_e2e_only_marker"
    _leave_wal(db)
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("INSERT OR REPLACE INTO state_meta(key, value) VALUES (?, '{}')", (marker_key,))
        conn.commit()
    try:
        fp_before = _fingerprint(db)
        I.git("update-ref", "refs/heads/main", installed["initial_sha"], cwd=origin)
        cp = P.update(sb, env=P.lazy_env(sb))
        assert cp.returncode != 0, f"incompatible downgrade unexpectedly succeeded\n{P.diagnostics(sb, cp)}"
        output = (cp.stdout or "") + (cp.stderr or "")
        assert "d7a_e2e_only_marker" in output, P.diagnostics(sb, cp)
        assert I.git("rev-parse", "HEAD", cwd=sb.checkout) == current_sha
        assert P.selected_generation(sb) == current_gen
        assert _fingerprint(db) == fp_before
        _assert_clean_install(sb)
    finally:
        I.git("update-ref", "refs/heads/main", current_sha, cwd=origin)
        with closing(sqlite3.connect(db)) as conn:
            conn.execute("DELETE FROM state_meta WHERE key = ?", (marker_key,))
            conn.commit()
            conn.execute("PRAGMA journal_mode=WAL")


def test_exclusive_state_db_lock_blocks_state_compat_probe_and_update_cleanly(installed):
    sb = installed["sb"]
    db = sb.hermes_home / "state.db"
    lock_ready = sb.root / "d7a-sqlite-locked"
    lock_ready.unlink(missing_ok=True)
    _leave_wal(db)
    locker = subprocess.Popen(
        [
            sb.python, "-c",
            "import pathlib, signal, sqlite3, sys\n"
            "c = sqlite3.connect(sys.argv[1], isolation_level=None)\n"
            "c.execute('BEGIN EXCLUSIVE')\n"
            "pathlib.Path(sys.argv[2]).write_text('1')\n"
            "signal.pause()\n",
            str(db), str(lock_ready),
        ],
        env={**sb.env, "HERMES_STATE_DB_GUARD_BYPASS": "1"},
        stdin=subprocess.DEVNULL,
    )
    current_sha = I.git("rev-parse", "HEAD", cwd=sb.checkout)
    try:
        H.wait_for(lock_ready.is_file, timeout=30.0, what="exclusive sqlite lock")
        cp = sb.cli("update", "--check-state-compat", timeout=60)
        assert cp.returncode == 4, I.describe(cp)
        payload = json.loads(cp.stdout)
        assert payload["compatible"] is False
        P.publish_dependency_release(installed["origin"], installed["root"], 102)
        up = P.update(sb, env=P.lazy_env(sb))
        assert up.returncode != 0, f"update succeeded under exclusive sqlite lock\n{P.diagnostics(sb, up)}"
        assert I.git("rev-parse", "HEAD", cwd=sb.checkout) == current_sha
    finally:
        I.git("update-ref", "refs/heads/main", current_sha, cwd=installed["origin"])
        locker.terminate()
        locker.wait(timeout=15)
        lock_ready.unlink(missing_ok=True)
        with closing(sqlite3.connect(db)) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
    _assert_clean_install(sb)

    lock_driver = sb.root / "d7a-checkout-lock-driver.py"
    lock_driver.write_text(
        "import pathlib, subprocess, sys\n"
        "checkout, hermes = pathlib.Path(sys.argv[1]), sys.argv[2]\n"
        "sys.path.insert(0, str(checkout))\n"
        "from hermes_cli.update_lock import UpdateLock\n"
        "lock = UpdateLock()\n"
        "assert lock.acquire_checkout(checkout), 'failed to acquire checkout lock'\n"
        "try:\n"
        "    cp = subprocess.run([hermes, 'update', '--yes', '--branch', 'main'], capture_output=True, text=True)\n"
        "    sys.stdout.write(cp.stdout)\n"
        "    sys.stderr.write(cp.stderr)\n"
        "    sys.exit(0 if cp.returncode != 0 else 1)\n"
        "finally:\n"
        "    lock.release()\n",
        encoding="utf-8",
    )
    current_sha = I.git("rev-parse", "HEAD", cwd=sb.checkout)
    up = P.run_env(sb, [sb.python, str(lock_driver), str(sb.checkout), sb.hermes], P.lazy_env(sb), timeout=300)
    assert up.returncode == 0, f"update succeeded under held checkout lock\n{P.diagnostics(sb, up)}"
    assert I.git("rev-parse", "HEAD", cwd=sb.checkout) == current_sha
    _assert_clean_install(sb)


def test_corrupt_writer_stamp_refuses_before_swap_and_preserves_state_db(installed):
    sb, origin = installed["sb"], installed["origin"]
    db = sb.hermes_home / "state.db"
    current_sha = I.git("rev-parse", "HEAD", cwd=sb.checkout)
    current_gen = P.selected_generation(sb)
    _leave_wal(db)
    with closing(sqlite3.connect(db)) as conn:
        original = conn.execute(
            "SELECT value FROM state_meta WHERE key = 'state_compat.writer.v1'"
        ).fetchone()[0]
        conn.execute("UPDATE state_meta SET value = '{corrupt-json' WHERE key = 'state_compat.writer.v1'")
        conn.commit()
    try:
        fp_before = _fingerprint(db)
        I.publish_commit(origin, installed["root"], "release: corrupt writer probe", {"README.md": "probe\n"})
        cp = P.update(sb, env=P.lazy_env(sb))
        assert cp.returncode != 0, f"update succeeded with corrupt writer stamp\n{P.diagnostics(sb, cp)}"
        assert I.git("rev-parse", "HEAD", cwd=sb.checkout) == current_sha
        assert P.selected_generation(sb) == current_gen
        assert _fingerprint(db) == fp_before
        _assert_clean_install(sb)
    finally:
        I.git("update-ref", "refs/heads/main", current_sha, cwd=origin)
        with closing(sqlite3.connect(db)) as conn:
            conn.execute("UPDATE state_meta SET value = ? WHERE key = 'state_compat.writer.v1'", (original,))
            conn.commit()
            conn.execute("PRAGMA journal_mode=WAL")


def test_live_isolated_listener_switches_on_accept_only_update_and_preserves_connection(installed):
    import socket

    sb, origin, root = installed["sb"], installed["origin"], installed["root"]
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    cfg_path = sb.hermes_home / "config.yaml"
    original_cfg = cfg_path.read_text(encoding="utf-8")
    cfg_path.write_text(
        original_cfg.rstrip() + f"\nwebapp:\n  enabled: true\n  host: 127.0.0.1\n  port: {port}\n  isolate_listener: true\n",
        encoding="utf-8",
    )
    accept_src = I.git("show", "main:gateway/listener/accept.py", cwd=origin) + "\n# e2e accept-only\n"
    target = I.publish_commit(origin, root, "feat: e2e accept-only bump", {"gateway/listener/accept.py": accept_src})
    driver = sb.root / "d7a-live-listener-driver.py"
    driver.write_text(
        "import contextlib, http.client, json, pathlib, subprocess, sys, time, traceback\n"
        "checkout, home, hermes, port = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])\n"
        "sys.path.insert(0, str(checkout))\n"
        "from gateway.control_socket import identify_gateway\n"
        "from gateway.webapp_listener import browser_session_token\n"
        "from hermes_cli import update_host_obligation, update_pause_record as pause_record\n"
        "log = (home / 'd7a-e2e-gw.log').open('w', encoding='utf-8')\n"
        "up_out = home / 'd7a-e2e-up.out'\n"
        "up_err = home / 'd7a-e2e-up.err'\n"
        "up_out.unlink(missing_ok=True); up_err.unlink(missing_ok=True)\n"
        "gw = subprocess.Popen([hermes, 'gateway', 'run'], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)\n"
        "conn = up = before = after = rc = r_final = obligation = rec_str = gw_poll = error = None\n"
        "models_before = models_after = None\n"
        "pings = 0; rec_exists = False; claims = []\n"
        "def _ping(c, expected_port, expected_fd):\n"
        "    assert c.sock is not None, 'keep-alive socket closed'\n"
        "    c.request('GET', '/api/health', headers={'Connection': 'keep-alive'})\n"
        "    resp = c.getresponse(); body = resp.read()\n"
        "    assert resp.status == 200, f'/api/health failed: {resp.status} {body[:200]!r}'\n"
        "    assert c.sock is not None and c.sock.getsockname()[1] == expected_port and c.sock.fileno() == expected_fd\n"
        "    return resp.status\n"
        "def _model_options():\n"
        "    with contextlib.closing(http.client.HTTPConnection('127.0.0.1', port, timeout=60.0)) as c:\n"
        "        c.request('GET', '/api/model/options', headers={'X-Hermes-Session-Token': browser_session_token(home)})\n"
        "        resp = c.getresponse()\n"
        "        return [resp.status, resp.read(300).decode('utf-8', 'replace')]\n"
        "def _read_opt(path):\n"
        "    return path.read_text(encoding='utf-8', errors='replace') if path.is_file() else ''\n"
        "try:\n"
        "    deadline = time.monotonic() + 180.0\n"
        "    while time.monotonic() < deadline:\n"
        "        assert gw.poll() is None, f'gateway exited rc={gw.returncode}'\n"
        "        ident = identify_gateway(home)\n"
        "        if isinstance(ident, dict) and ident.get('state') == 'ready' and isinstance(ident.get('listener_pid'), int):\n"
        "            before = ident\n"
        "            break\n"
        "        time.sleep(0.25)\n"
        "    assert before is not None, 'isolated gateway never became ready'\n"
        "    models_before = _model_options()  # before conn: the server closes a connection left idle for 5 s\n"
        "    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10.0)\n"
        "    conn.connect()\n"
        "    conn.auto_open = 0\n"
        "    local_port = conn.sock.getsockname()[1]\n"
        "    sock_fd = conn.sock.fileno()\n"
        "    _ping(conn, local_port, sock_fd); pings += 1\n"
        "    with up_out.open('w', encoding='utf-8') as fout, up_err.open('w', encoding='utf-8') as ferr:\n"
        "        up = subprocess.Popen([hermes, 'update', '--yes', '--branch', 'main'], stdout=fout, stderr=ferr)\n"
        "        up_deadline = time.monotonic() + 600.0\n"
        "        while up.poll() is None:\n"
        "            assert time.monotonic() < up_deadline, 'hermes update timed out'\n"
        "            time.sleep(1.0)\n"
        "            _ping(conn, local_port, sock_fd); pings += 1\n"
        "        rc = up.wait(timeout=30)\n"
        "    after = identify_gateway(home)\n"
        "    r_final = _ping(conn, local_port, sock_fd); pings += 1\n"
        "    models_after = _model_options()\n"
        "    rec = pause_record.record_path()\n"
        "    rec_str = str(rec); rec_exists = rec.exists()\n"
        "    claims = [p.name for p in rec.parent.glob(f'{pause_record.RECORD_STEM}*.claim')]\n"
        "    obligation = update_host_obligation.read_host_obligation()\n"
        "    gw_poll = gw.poll()\n"
        "except BaseException:\n"
        "    error = traceback.format_exc()\n"
        "finally:\n"
        "    if gw_poll is None:\n"
        "        gw_poll = gw.poll()\n"
        "    if after is None:\n"
        "        with contextlib.suppress(Exception):\n"
        "            after = identify_gateway(home)\n"
        "    if rec_str is None:\n"
        "        with contextlib.suppress(Exception):\n"
        "            rec = pause_record.record_path()\n"
        "            rec_str = str(rec); rec_exists = rec.exists()\n"
        "            claims = [p.name for p in rec.parent.glob(f'{pause_record.RECORD_STEM}*.claim')]\n"
        "    if obligation is None:\n"
        "        with contextlib.suppress(Exception):\n"
        "            obligation = update_host_obligation.read_host_obligation()\n"
        "    if up is not None and up.poll() is None:\n"
        "        up.terminate()\n"
        "        try:\n"
        "            up.wait(timeout=15)\n"
        "        except subprocess.TimeoutExpired:\n"
        "            up.kill(); up.wait(timeout=10)\n"
        "    if conn is not None:\n"
        "        with contextlib.suppress(Exception):\n"
        "            conn.close()\n"
        "    if gw.poll() is None:\n"
        "        gw.terminate()\n"
        "        try:\n"
        "            gw.wait(timeout=30)\n"
        "        except subprocess.TimeoutExpired:\n"
        "            gw.kill(); gw.wait(timeout=10)\n"
        "    log.flush()\n"
        "    print('D7A_DRIVER_JSON:' + json.dumps({\n"
        "        'error': error, 'rc': rc, 'stdout': _read_opt(up_out), 'stderr': _read_opt(up_err),\n"
        "        'gw_log': _read_opt(home / 'd7a-e2e-gw.log'), 'before': before, 'after': after,\n"
        "        'gw_poll': gw_poll, 'r_final': r_final, 'pings': pings, 'obligation': obligation,\n"
        "        'models_before': models_before, 'models_after': models_after,\n"
        "        'pause_record': rec_str, 'pause_record_exists': rec_exists, 'pause_claims': claims,\n"
        "    }))\n"
        "    log.close()\n"
        "sys.exit(1 if error is not None else 0)\n",
        encoding="utf-8",
    )
    _stop_sandbox_gateway(sb)
    try:
        cp = P.run_env(sb, [sb.python, str(driver), str(sb.checkout), str(sb.hermes_home), sb.hermes, str(port)],
                       P.lazy_env(sb), timeout=P.UPDATE_TIMEOUT)
        raw_out, raw_err = cp.stdout or "", cp.stderr or ""
        marker = "D7A_DRIVER_JSON:"
        payload_line = next((line[len(marker):] for line in reversed(raw_out.splitlines()) if line.startswith(marker)), None)
        if payload_line is None:
            gw_log_path = sb.hermes_home / "d7a-e2e-gw.log"
            gw_log = gw_log_path.read_text(encoding="utf-8", errors="replace") if gw_log_path.is_file() else ""
            raise AssertionError(
                f"live isolated listener driver exited rc={cp.returncode} without JSON payload\n"
                f"--- driver stdout ({len(raw_out)} chars) ---\n{raw_out}\n"
                f"--- driver stderr ({len(raw_err)} chars) ---\n{raw_err}\n"
                f"--- gateway log ({len(gw_log)} chars) ---\n{gw_log}"
            )
        data = json.loads(payload_line)
        before, after = data["before"], data["after"]
        diag = _format_listener_result(data) + (
            f"\n--- driver stderr ({len(raw_err)} chars) ---\n{raw_err}" if raw_err else ""
        )
        assert cp.returncode == 0 and data.get("error") is None, diag
        assert P.TRACEBACK not in raw_err + (data.get("stdout") or "") + (data.get("stderr") or ""), diag
        assert data["rc"] == 0, diag
        assert I.git("rev-parse", "HEAD", cwd=sb.checkout) == target, diag
        assert data["gw_poll"] is None, diag
        assert isinstance(after, dict) and after["pid"] == before["pid"], diag
        assert after["instance_id"] == before["instance_id"], diag
        assert after["listener_pid"] != before["listener_pid"], diag
        assert data["r_final"] == 200 and data["pings"] >= 2, diag
        assert data["models_before"][0] == 200, diag
        assert data["models_after"][0] == 200, diag
        assert isinstance(data["obligation"], dict), diag
        assert data["obligation"].get("expected_sha") == target, diag
        assert not data["obligation"].get("restarted"), diag
        assert data["pause_record_exists"] is False, diag
        assert data["pause_claims"] == [], diag
    finally:
        _stop_sandbox_gateway(sb)
        cfg_path.write_text(original_cfg, encoding="utf-8")
        _assert_clean_install(sb)
