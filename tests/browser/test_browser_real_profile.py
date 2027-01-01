"""Tests for real-profile browsing: resolvers, snapshot, launch routing, consent.

The consent path never drives the live default profile: it snapshots into
``~/.hermes/browser-profile/<browser>/`` and launches the user's real binary
on the copy with a devtools port (see hermes_cli.browser_connect). These tests
exercise the real functions with real file I/O wherever possible — the mocks
are limited to OS detection and process launch.
"""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from bots.desktop import placement
from browser import launcher
from browser import lightpanda as browser_lightpanda
from browser import session as bs
from browser import session_cloud as bs_cloud
from browser import session_real_profile as rp


@pytest.fixture(autouse=True)
def _no_running_real_profile_browser(monkeypatch):
    """Each test starts with no launched/attached browser; whatever a test registers is dropped after it
    (never stopped: the registered pids are fakes)."""
    monkeypatch.setattr(launcher, "_browsers", {})
    monkeypatch.setattr(launcher, "_procs", {})
    monkeypatch.setattr(rp, "_running", {})


def _fresh_local_launch(monkeypatch) -> list:
    """The session layer's fresh-browser path with the launcher stubbed; returns ``(key, kwargs)`` per launch."""
    launches: list = []
    monkeypatch.setattr("bots.desktop.runtime.tool_placement", lambda: placement.GATEWAY)  # host browser
    monkeypatch.setattr(bs, "ensure_screen_for_headed_chromium", lambda: None)
    monkeypatch.setattr(browser_lightpanda, "using_lightpanda_engine", lambda: False)
    monkeypatch.setattr(launcher, "launch_chromium", lambda key, **kw: launches.append((key, kw)) or (
        SimpleNamespace(cdp_url="ws://127.0.0.1:41999/devtools/browser/fresh", pid=4242), None))
    return launches


def _auth_db(path, value=None):
    """Store/read a marker in a real auth DB so snapshot fixtures exercise SQLite."""
    import sqlite3
    from contextlib import closing

    with closing(sqlite3.connect(path)) as conn, conn:
        if value is not None:
            conn.execute("create table if not exists marker(value)")
            conn.execute("delete from marker")
            conn.execute("insert into marker values(?)", (value,))
        return conn.execute("select value from marker").fetchone()[0]


class TestSnapshotRealProfile:
    """Real file I/O: the snapshot copier against a synthetic profile tree."""

    def _make_profile(self, root):
        """Build a minimal real-looking Chromium user-data-dir."""
        (root / "Default" / "Network").mkdir(parents=True)
        (root / "Default" / "Cache" / "Cache_Data").mkdir(parents=True)
        (root / "Code Cache" / "js").mkdir(parents=True)
        (root / "Crashpad").mkdir()
        (root / "Local State").write_text('{"os_crypt": {}}', encoding="utf-8")
        _auth_db((root / "Default" / "Cookies"), "sqlite-cookies")
        _auth_db((root / "Default" / "Network" / "Cookies"), "sqlite-net-cookies")
        _auth_db((root / "Default" / "Login Data"), "sqlite-logins")
        (root / "Default" / "Preferences").write_text("{}", encoding="utf-8")
        (root / "Default" / "Cache" / "Cache_Data" / "big").write_text("x" * 1000, encoding="utf-8")
        (root / "Code Cache" / "js" / "blob").write_text("y" * 1000, encoding="utf-8")
        (root / "Crashpad" / "dump").write_text("z", encoding="utf-8")
        # Live-instance leftovers that must never reach the copy
        os.symlink("dead-target-1", root / "SingletonLock")
        return root

    def test_fresh_snapshot_copies_auth_and_skips_caches(self, tmp_path, monkeypatch):
        import hermes_cli.browser_connect as bc
        src = self._make_profile(tmp_path / "real")
        home = tmp_path / "hermes-home"
        monkeypatch.setattr(bc, "get_hermes_home", lambda: home)

        dst, err = bc.snapshot_real_profile("chrome", src=str(src))
        assert err is None
        assert dst == str(home / "browser-profile" / "chrome@Default")
        # Auth files present
        assert _auth_db(home / "browser-profile" / "chrome@Default" / "Default" / "Cookies") == "sqlite-cookies"
        assert (home / "browser-profile" / "chrome@Default" / "Default" / "Network" / "Cookies").exists()
        assert (home / "browser-profile" / "chrome@Default" / "Default" / "Login Data").exists()
        assert (home / "browser-profile" / "chrome@Default" / "Local State").exists()
        # Caches, crash dirs, singleton leftovers excluded
        assert not (home / "browser-profile" / "chrome@Default" / "Default" / "Cache").exists()
        assert not (home / "browser-profile" / "chrome@Default" / "Code Cache").exists()
        assert not (home / "browser-profile" / "chrome@Default" / "Crashpad").exists()
        assert not (home / "browser-profile" / "chrome@Default" / "SingletonLock").exists()

    def test_existing_snapshot_refreshes_auth_files_only(self, tmp_path, monkeypatch):
        import hermes_cli.browser_connect as bc
        src = self._make_profile(tmp_path / "real")
        home = tmp_path / "hermes-home"
        monkeypatch.setattr(bc, "get_hermes_home", lambda: home)

        dst, err = bc.snapshot_real_profile("chrome", src=str(src))
        assert err is None
        # Simulate: user logs into a new site in their own browser, and the
        # copy has drifted state that must survive (History not in refresh set).
        _auth_db((src / "Default" / "Cookies"), "sqlite-cookies-v2")
        copy_history = home / "browser-profile" / "chrome@Default" / "Default" / "History"
        copy_history.write_text("agent-session-history", encoding="utf-8")

        dst2, err2 = bc.snapshot_real_profile("chrome", src=str(src))
        assert err2 is None and dst2 == dst
        assert _auth_db(home / "browser-profile" / "chrome@Default" / "Default" / "Cookies") == "sqlite-cookies-v2"
        assert copy_history.read_text(encoding="utf-8-sig") == "agent-session-history"

    def test_missing_source_fails_closed(self, tmp_path, monkeypatch):
        import hermes_cli.browser_connect as bc
        monkeypatch.setattr(bc, "get_hermes_home", lambda: tmp_path / "hh")
        dst, err = bc.snapshot_real_profile("chrome", src=str(tmp_path / "nope"))
        assert dst is None
        assert err

    def test_snapshot_files_are_owner_only(self, tmp_path, monkeypatch):
        """Every copied file must be 0600 and every dir 0700 (#96729).

        copy2 preserves Chrome's 0644 source modes and sqlite-backup files
        land umask-wide, so without explicit reconciliation the user's
        session-cookie copies are group/world-readable.
        """
        import stat

        import hermes_cli.browser_connect as bc
        src = self._make_profile(tmp_path / "real")
        home = tmp_path / "hermes-home"
        monkeypatch.setattr(bc, "get_hermes_home", lambda: home)
        old_umask = os.umask(0o022)  # the common default that produced 0644
        try:
            dst, err = bc.snapshot_real_profile("chrome", src=str(src))
        finally:
            os.umask(old_umask)
        assert err is None and dst
        offenders = []
        for root, dirs, files in os.walk(dst):
            for d in dirs:
                mode = stat.S_IMODE(os.stat(os.path.join(root, d)).st_mode)
                if mode & 0o077:
                    offenders.append((os.path.join(root, d), oct(mode)))
            for f in files:
                mode = stat.S_IMODE(os.stat(os.path.join(root, f)).st_mode)
                if mode & 0o077:
                    offenders.append((os.path.join(root, f), oct(mode)))
        assert not offenders, f"group/world-accessible snapshot entries: {offenders}"

    def test_existing_lax_snapshot_heals_on_refresh(self, tmp_path, monkeypatch):
        """A snapshot left 0644 by an older build tightens on the next pass."""
        import stat

        import hermes_cli.browser_connect as bc
        src = self._make_profile(tmp_path / "real")
        home = tmp_path / "hermes-home"
        monkeypatch.setattr(bc, "get_hermes_home", lambda: home)
        dst, err = bc.snapshot_real_profile("chrome", src=str(src))
        assert err is None and dst
        cookies = os.path.join(dst, "Default", "Cookies")
        os.chmod(cookies, 0o644)  # simulate the pre-fix on-disk state
        dst2, err2 = bc.snapshot_real_profile("chrome", src=str(src))
        assert err2 is None and dst2 == dst
        assert stat.S_IMODE(os.stat(cookies).st_mode) == 0o600


# A stand-in browser process for the argv scan. The base interpreter, not a venv's: a Windows venv launcher
# re-spawns it with the same argv, which would put two processes on the dir.
_SLEEPER = [getattr(sys, "_base_executable", sys.executable), "-c", "import time; time.sleep(60)"]


class TestRealProfileCdpLaunch:
    """The launcher-based real-profile browser in browser_session_real_profile.real_profile_cdp."""

    @pytest.fixture(autouse=True)
    def _users_browser(self, tmp_path_factory, monkeypatch):
        """Never the machine's own browser: a CI runner's Chrome may have no profile yet, which is refused."""
        src = tmp_path_factory.mktemp("users-browser")
        (src / "Default").mkdir()
        monkeypatch.setattr("hermes_cli.browser_connect.real_profile_data_dir", lambda *_a, **_k: str(src))

    def test_non_chromium_default_fails_closed(self):
        with patch.object(bs_cloud, "browser_section", return_value={"use_real_profile": True}), \
             patch("hermes_cli.browser_connect.detect_default_chromium", return_value=None):
            cdp, err = rp.real_profile_cdp()
        assert cdp is None
        assert err

    def test_snapshot_failure_fails_closed(self):
        with patch.object(bs_cloud, "browser_section", return_value={"use_real_profile": True}), \
             patch("hermes_cli.browser_connect.detect_default_chromium", return_value="chrome"), \
             patch("hermes_cli.browser_connect.chromium_executable", return_value="/usr/bin/chrome"), \
             patch("hermes_cli.browser_connect.snapshot_real_profile", return_value=(None, "boom")):
            cdp, err = rp.real_profile_cdp()
        assert cdp is None
        assert err and "boom" in err

    @staticmethod
    def _resolve_in(home, result: dict):
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override
        token = set_hermes_home_override(str(home))
        try:
            result[str(home)] = rp.real_profile_cdp()
        finally:
            reset_hermes_home_override(token)

    @pytest.mark.parametrize("second", ["same-profile", "other-profile"])
    def test_a_held_launch_only_makes_its_own_profile_wait(self, tmp_path, monkeypatch, second):
        """A launch stuck in an expensive step (an abandoned worker) fails its own profile's next call fast
        with a clear error, and never holds up another profile's launch."""
        import threading
        from hermes_constants import get_hermes_home

        monkeypatch.setattr(rp, "_LOCK_TIMEOUT_S", 0.5)
        home_a, home_b = tmp_path / "a", tmp_path / "b"
        inside_a, release_a = threading.Event(), threading.Event()

        def detect_default_chromium(system=None):  # returns None (no Chromium default): answers right after the lock
            if get_hermes_home() == home_a and not inside_a.is_set():
                inside_a.set()
                release_a.wait(timeout=10)

        result: dict = {}
        with patch.object(bs_cloud, "browser_section", return_value={"use_real_profile": True}), \
             patch.object(browser_lightpanda, "using_lightpanda_engine", return_value=False), \
             patch("hermes_cli.browser_connect.detect_default_chromium", side_effect=detect_default_chromium):
            held = threading.Thread(target=self._resolve_in, args=(home_a, result), daemon=True)
            held.start()
            try:
                assert inside_a.wait(timeout=5), "profile A's launch never started"
                other: dict = {}
                self._resolve_in(home_a if second == "same-profile" else home_b, other)
            finally:
                release_a.set()
                held.join(timeout=5)

        cdp, err = next(iter(other.values()))
        assert cdp is None
        if second == "same-profile":
            assert err and "already being prepared" in err
        else:
            assert err and "not a supported Chromium browser" in err

    def test_launch_is_headless_on_the_real_binary_and_keeps_the_keychain(self, tmp_path, monkeypatch):
        """Real-profile browsing runs headless (no focus-stealing window) on the user's REAL binary, on the
        profile COPY, through the launcher.

        ``--headless=new`` shares the profile's normal cookie store (unlike legacy ``--headless``), and
        cookie decryption is unaffected by headless — the drop we avoid comes from ``--use-mock-keychain`` /
        ``--password-store=basic``, so neither may reach this launch: the copied auth/login state still
        loads. The copy is persistent: the launch must never wipe it like an ephemeral profile. The user's
        own browser is never started without its sandbox, even where the packaged Chromium needs the
        bypass (root / Docker / AppArmor userns).
        """
        copy_dir = tmp_path / "copy"
        (copy_dir / "Default").mkdir(parents=True)
        (copy_dir / "Default" / "Cookies").write_text("copied-cookies", encoding="utf-8")
        (copy_dir / ".hermes-snapshot-complete").write_text("Default", encoding="utf-8")
        records = tmp_path / "records"
        records.mkdir()
        monkeypatch.setattr(launcher, "_records_dir", lambda _home: records)
        monkeypatch.setattr(launcher, "_start_time", lambda pid: None)
        monkeypatch.setattr("browser.session_cloud.chromium_args", list)
        monkeypatch.setattr(launcher, "needs_chromium_sandbox_bypass", lambda: True)
        captured = {}

        class FakeChrome:
            pid = 2147483000

            def poll(self):
                return None

            def wait(self, timeout=None):
                return 0

        def fake_spawn(argv, env, user_data_dir):
            captured["argv"] = argv
            (copy_dir / "DevToolsActivePort").write_text("41000\n/devtools/browser/x\n", encoding="utf-8")
            return FakeChrome()

        with patch.object(bs_cloud, "browser_section", return_value={"use_real_profile": True}), \
             patch("hermes_cli.browser_connect.detect_default_chromium", return_value="chrome"), \
             patch("hermes_cli.browser_connect.real_profile_copy_dir", return_value=str(copy_dir)), \
             patch("hermes_cli.browser_connect.snapshot_real_profile", return_value=(str(copy_dir), None)), \
             patch("hermes_cli.browser_connect.chromium_executable", return_value="/usr/bin/chrome"), \
             patch.object(launcher, "_spawn", side_effect=fake_spawn), \
             patch.object(bs_cloud, "is_headed_mode", return_value=False):
            cdp, err = rp.real_profile_cdp()
        assert (cdp, err) == ("ws://127.0.0.1:41000/devtools/browser/x", None)
        argv = captured["argv"]
        assert argv[0] == "/usr/bin/chrome"  # the user's real binary, not the packaged Chromium
        assert f"--user-data-dir={copy_dir}" in argv
        # The chrome launch itself is headless (no window, no focus steal).
        assert "--headless=new" in argv
        assert "--password-store=basic" not in argv and "--use-mock-keychain" not in argv
        # Chrome >= 158 (macOS) deletes the snapshot's cookies unless the per-user-data-dir keychain key is off.
        # Chrome honours only the LAST --disable-features, so there is one and it keeps Translate.
        features = [a for a in argv if a.startswith("--disable-features=")]
        assert [f.split("=", 1)[1].split(",") for f in features] == [
            ["Translate", "KeychainKeyProviderUserDataDirProtection"]]
        assert not set(launcher.CHROMIUM_SANDBOX_BYPASS_ARGS) & set(argv)
        assert (copy_dir / "Default" / "Cookies").read_text(encoding="utf-8") == "copied-cookies"
        running = launcher.get_browser(rp.real_profile_key())
        assert running is not None and running.owned and not running.ephemeral

    @pytest.mark.parametrize(("survivors", "purged"), [(0, True), (20, False)])
    def test_a_copy_whose_cookies_chrome_deleted_reports_signed_out(self, tmp_path, monkeypatch,
                                                                    survivors, purged):
        """Chrome deletes every cookie it cannot decrypt when it starts on the copy (Windows app-bound
        encryption, a per-folder keychain key). The launch then answers with an error, so the agent gets a
        fresh browser plus ``real_profile_unavailable`` instead of a copy that reads as signed in, and the
        purged copy loses its done marker (a later locked launch must not reuse it). A copy that kept its
        cookies is served as before. The launched browser's jar is read over a real CDP socket."""
        import sqlite3
        import threading
        import time
        from contextlib import closing
        from websockets.sync.server import serve

        copy_dir = tmp_path / "copy"
        (copy_dir / "Default" / "Network").mkdir(parents=True)
        (copy_dir / ".hermes-snapshot-complete").write_text("Default", encoding="utf-8")
        future = int((time.time() + 11644473600 + 86400) * 1_000_000)
        with closing(sqlite3.connect(copy_dir / "Default" / "Network" / "Cookies")) as con, con:
            con.execute("CREATE TABLE cookies (host_key TEXT, name TEXT, expires_utc INTEGER)")
            con.executemany("INSERT INTO cookies VALUES (?, ?, ?)",
                            [(f".site{i}.example", "auth", future) for i in range(20)] + [(".old.example", "x", 1)])

        def devtools(ws):
            for raw in ws:
                msg = json.loads(raw)
                if msg.get("method") == "Storage.getCookies":
                    ws.send(json.dumps({"id": msg["id"], "result": {
                        "cookies": [{"name": "auth", "domain": f".site{i}.example"} for i in range(survivors)]}}))

        server = serve(devtools, "127.0.0.1", 0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port = server.socket.getsockname()[1]
        records = tmp_path / "records"
        records.mkdir()
        monkeypatch.setattr(launcher, "_records_dir", lambda _home: records)
        monkeypatch.setattr(launcher, "_start_time", lambda pid: None)
        monkeypatch.setattr("browser.session_cloud.chromium_args", list)
        stopped = []
        monkeypatch.setattr(launcher, "_terminate", lambda pid, start, proc: stopped.append(pid))

        class FakeChrome:
            pid = 2147483000

            def poll(self):
                return None

            def wait(self, timeout=None):
                return 0

        def fake_spawn(argv, env, user_data_dir):
            (copy_dir / "DevToolsActivePort").write_text(f"{port}\n/devtools/browser/x\n", encoding="utf-8")
            return FakeChrome()

        try:
            with patch.object(bs_cloud, "browser_section", return_value={"use_real_profile": True}), \
                 patch("hermes_cli.browser_connect.detect_default_chromium", return_value="chrome"), \
                 patch("hermes_cli.browser_connect.real_profile_copy_dir", return_value=str(copy_dir)), \
                 patch("hermes_cli.browser_connect.snapshot_real_profile", return_value=(str(copy_dir), None)), \
                 patch("hermes_cli.browser_connect.chromium_executable", return_value="/usr/bin/chrome"), \
                 patch.object(launcher, "_spawn", side_effect=fake_spawn), \
                 patch.object(bs_cloud, "is_headed_mode", return_value=False):
                cdp, err = rp.real_profile_cdp()
        finally:
            server.shutdown()
        running = launcher.get_browser(rp.real_profile_key())
        if purged:
            assert cdp is None and err and "deleted the copied cookies" in err and "0 of 20 left" in err
            assert running is None and stopped == [FakeChrome.pid]
            assert not (copy_dir / ".hermes-snapshot-complete").exists()
        else:
            assert (cdp, err) == (f"ws://127.0.0.1:{port}/devtools/browser/x", None)
            assert running is not None and not stopped
            assert (copy_dir / ".hermes-snapshot-complete").exists()

    @pytest.mark.parametrize(("survivors", "other_holder"), [(0, False), (20, False), (0, True)])
    def test_attaching_to_a_copy_whose_cookies_chrome_deleted_reports_signed_out(
            self, tmp_path, monkeypatch, survivors, other_holder):
        """A copy-browser that outlived the Hermes process that started it is checked on attach too, against the
        cookie count saved beside the copy when it was made (this process never ran the snapshot). A purged copy
        is refused and loses its done marker; one that kept its cookies is served. A browser another live Hermes
        process holds is refused to this process but left running."""
        import subprocess
        import sqlite3
        import threading
        import time
        from contextlib import closing
        from websockets.sync.server import serve

        copy_dir = tmp_path / "copy"
        (copy_dir / "Default" / "Network").mkdir(parents=True)
        (copy_dir / ".hermes-snapshot-complete").write_text("Default", encoding="utf-8")
        (copy_dir / ".hermes-copied-cookies").write_text("20", encoding="utf-8")
        (copy_dir / "DevToolsActivePort").write_text("41000\n/devtools/browser/x\n", encoding="utf-8")
        future = int((time.time() + 11644473600 + 86400) * 1_000_000)
        with closing(sqlite3.connect(copy_dir / "Default" / "Network" / "Cookies")) as con, con:
            con.execute("CREATE TABLE cookies (host_key TEXT, name TEXT, expires_utc INTEGER)")
            con.executemany("INSERT INTO cookies VALUES (?, ?, ?)",
                            [(f".site{i}.example", "auth", future) for i in range(3)])  # a different count: the saved one rules

        def devtools(ws):
            for raw in ws:
                msg = json.loads(raw)
                if msg.get("method") == "Storage.getCookies":
                    ws.send(json.dumps({"id": msg["id"], "result": {
                        "cookies": [{"name": "auth", "domain": f".site{i}.example"} for i in range(survivors)]}}))

        server = serve(devtools, "127.0.0.1", 0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port = server.socket.getsockname()[1]
        (copy_dir / "DevToolsActivePort").write_text(f"{port}\n/devtools/browser/x\n", encoding="utf-8")
        from browser import launcher_holders as holders

        records = tmp_path / "records"
        records.mkdir()
        monkeypatch.setattr(launcher, "_shared_state_dir", lambda _udd: records)
        stopped = []
        monkeypatch.setattr(launcher, "_terminate", lambda pid, start, proc: stopped.append(pid))
        chrome = subprocess.Popen([*_SLEEPER, f"--user-data-dir={copy_dir}"])  # the survivor holding the copy
        version = Mock()
        version.json.return_value = {"webSocketDebuggerUrl": f"ws://127.0.0.1:{port}/devtools/browser/x"}
        try:
            if os.name == "posix":
                import socket
                os.symlink(f"{socket.gethostname()}-{chrome.pid}", copy_dir / "SingletonLock")
            browser = launcher._make_browser(rp.real_profile_key(), port, "/devtools/browser/x", pid=chrome.pid,
                                             start_time=launcher._start_time(chrome.pid), user_data_dir=str(copy_dir),
                                             owned=True, ephemeral=False, home_key="test")
            launcher._write_record(browser)
            record = launcher._record_path(browser)
            assert record.is_file()
            if other_holder:
                # Represent a separate live process by the stand-in's PID; write a real lease for it.
                holders._lease_path(record, chrome.pid).write_text(json.dumps({
                    "holder_pid": chrome.pid, "holder_start_time": browser.start_time,
                    "pid": chrome.pid, "start_time": browser.start_time,
                    "user_data_dir": str(copy_dir), "ns": holders.ns_identity(),
                }), encoding="utf-8")
            with patch.object(bs_cloud, "browser_section", return_value={"use_real_profile": True}), \
                 patch("hermes_cli.browser_connect.detect_default_chromium", return_value="chrome"), \
                 patch("hermes_cli.browser_connect.real_profile_copy_dir", return_value=str(copy_dir)), \
                 patch("hermes_cli.browser_connect.chromium_executable", return_value="/usr/bin/chrome"), \
                 patch("hermes_cli.browser_connect.snapshot_real_profile", return_value=(None, "boom")) as snapshot, \
                 patch("requests.get", return_value=version):
                cdp, err = rp.real_profile_cdp()
            running = launcher.get_browser(rp.real_profile_key())  # while the stand-in still runs
        finally:
            chrome.kill()
            chrome.wait(timeout=30)
            server.shutdown()
        snapshot.assert_not_called()
        if survivors:
            assert (cdp, err) == (f"ws://127.0.0.1:{port}/devtools/browser/x", None)
            assert running is not None and running.owned is False
            assert (copy_dir / ".hermes-snapshot-complete").exists() and not stopped
        else:
            assert cdp is None and err and "deleted the copied cookies" in err and "0 of 20 left" in err
            assert running is None and not (copy_dir / ".hermes-snapshot-complete").exists()
            assert not holders._lease_path(record, os.getpid()).exists()
            assert stopped == ([] if other_holder else [chrome.pid])
            assert record.exists() == other_holder

    @pytest.mark.parametrize(("first_check", "save_fails", "refused"), [
        (None, False, True), (20, False, False), (None, True, False)])
    def test_the_count_saved_by_the_launch_is_used_until_one_check_passes(
            self, tmp_path, monkeypatch, first_check, save_fails, refused):
        """The launch itself saves the cookie count. An unanswered check leaves it for the next attach; a passed
        one retires it, so cookies cleared later are not taken for Chrome's startup purge. A count that could not
        be saved never leaves an earlier copy's count in force."""
        import subprocess

        copy_dir = tmp_path / "copy"
        (copy_dir / "Default").mkdir(parents=True)
        (copy_dir / "Default" / "Preferences").write_text("{}", encoding="utf-8")
        (copy_dir / ".hermes-snapshot-complete").write_text("Default", encoding="utf-8")
        count_file = copy_dir / ".hermes-copied-cookies"
        count_file.write_text("300", encoding="utf-8")  # an earlier copy's
        records = tmp_path / "records"
        records.mkdir()
        monkeypatch.setattr(launcher, "_shared_state_dir", lambda _udd: records)
        monkeypatch.setattr("browser.session_cloud.chromium_args", list)
        monkeypatch.setattr(launcher, "_terminate", lambda pid, start, proc: None)
        monkeypatch.setattr(rp, "_snapshot_cookie_rows", lambda _copy: 20)
        answers = [first_check, 0]
        monkeypatch.setattr(rp, "_live_cookie_count", lambda _url: answers.pop(0))
        write_text = Path.write_text

        def flaky_write(path, *args, **kwargs):
            if save_fails and path == count_file:
                raise PermissionError("held open")
            return write_text(path, *args, **kwargs)

        monkeypatch.setattr(Path, "write_text", flaky_write)
        spawned = []

        def fake_spawn(argv, env, user_data_dir):
            chrome = subprocess.Popen([*_SLEEPER, f"--user-data-dir={copy_dir}"])
            spawned.append(chrome)
            (copy_dir / "DevToolsActivePort").write_text("41000\n/devtools/browser/x\n", encoding="utf-8")
            if os.name == "posix":
                import socket
                os.symlink(f"{socket.gethostname()}-{chrome.pid}", copy_dir / "SingletonLock")
            return chrome

        version = Mock()
        version.json.return_value = {"webSocketDebuggerUrl": "ws://127.0.0.1:41000/devtools/browser/x"}
        try:
            with patch.object(bs_cloud, "browser_section", return_value={"use_real_profile": True}), \
                 patch("hermes_cli.browser_connect.detect_default_chromium", return_value="chrome"), \
                 patch("hermes_cli.browser_connect.real_profile_copy_dir", return_value=str(copy_dir)), \
                 patch("hermes_cli.browser_connect.snapshot_real_profile", return_value=(str(copy_dir), None)), \
                 patch("hermes_cli.browser_connect.chromium_executable", return_value="/usr/bin/chrome"), \
                 patch.object(launcher, "_spawn", side_effect=fake_spawn), \
                 patch.object(bs_cloud, "is_headed_mode", return_value=False), \
                 patch("requests.get", return_value=version):
                launched, err = rp.real_profile_cdp()
                assert launched and err is None, err
                for state in (launcher._browsers, launcher._procs, rp._running):  # a later Hermes process
                    state.clear()
                cdp, err = rp.real_profile_cdp()
        finally:
            for chrome in spawned:
                chrome.kill()
                chrome.wait(timeout=30)
        assert len(spawned) == 1  # the second call attached
        if refused:
            assert cdp is None and err and "0 of 20 left" in err
        else:
            assert (cdp, err) == (launched, None) and not count_file.exists()
            assert (copy_dir / ".hermes-snapshot-complete").exists()

    @pytest.mark.parametrize("outcome", ["raises", "no_record"])
    def test_a_failed_check_on_attach_leaves_no_hold_and_stops_nothing(self, tmp_path, monkeypatch, outcome):
        """An interrupted check is re-raised without our lease; a browser with no launch record (a human's) is
        refused. Neither is stopped or registered."""
        from browser import launcher_holders as holders

        monkeypatch.setattr(launcher, "_shared_state_dir", lambda _udd: tmp_path)
        monkeypatch.setattr(launcher, "_foreign_holder", lambda _udd: None)
        stopped = []
        monkeypatch.setattr(launcher, "_terminate", lambda pid, start, proc: stopped.append(pid))
        browser = launcher._make_browser("k", 41000, "/devtools/browser/x", pid=os.getpid(),
                                         start_time=launcher._start_time(os.getpid()), user_data_dir=str(tmp_path),
                                         owned=False, ephemeral=False, home_key="test")
        if outcome == "raises":
            launcher._write_record(browser)
        record = launcher._record_path(browser)
        holders.write_lease(record, browser)
        monkeypatch.setattr(launcher, "_attach_local", lambda *_a: (browser, None))

        def verify(_browser):
            if outcome == "raises":
                raise KeyboardInterrupt
            return "purged"

        def start():
            return launcher._start_shared("k", "chrome", str(tmp_path), "test", None, verify)

        if outcome == "raises":
            with pytest.raises(KeyboardInterrupt):
                start()
        else:
            assert start() == (None, "purged")
        assert not stopped and launcher.get_browser("k") is None
        assert not holders._lease_path(record, os.getpid()).exists()

    @pytest.mark.parametrize("other_holder", [False, True])
    def test_a_purged_browser_that_outlived_its_failed_launch_is_stopped_on_attach(
            self, tmp_path, monkeypatch, other_holder):
        """The launched process exits 0 while its browser stays up under another pid: the launch is reported as
        failed, but the browser keeps a launch record. A purged one is then stopped when attach refuses it, and
        the next call copies the profile again; one another live process holds is left running."""
        import subprocess
        from browser import launcher_holders as holders

        copy_dir = tmp_path / "copy"
        (copy_dir / "Default").mkdir(parents=True)
        records = tmp_path / "records"
        records.mkdir()
        monkeypatch.setattr(launcher, "_shared_state_dir", lambda _udd: records)
        monkeypatch.setattr("browser.session_cloud.chromium_args", list)
        monkeypatch.setattr(rp, "_snapshot_cookie_rows", lambda _copy: 20)
        monkeypatch.setattr(rp, "_live_cookie_count", lambda _url: 0)
        spawned, stopped = [], []

        def fake_spawn(argv, env, user_data_dir):
            dir_arg = f"--user-data-dir={copy_dir}"
            spawned.append(subprocess.Popen([_SLEEPER[0], "-c", "import time; time.sleep(1)", dir_arg]))
            spawned.append(subprocess.Popen([*_SLEEPER, dir_arg]))  # the browser that stays up
            if os.name == "posix":
                import socket
                os.symlink(f"{socket.gethostname()}-{spawned[1].pid}", copy_dir / "SingletonLock")
            return spawned[0]

        def terminate(pid, start, proc):
            stopped.append(pid)
            spawned[1].kill()
            spawned[1].wait(timeout=30)

        monkeypatch.setattr(launcher, "_terminate", terminate)
        version = Mock()
        version.json.return_value = {"webSocketDebuggerUrl": "ws://127.0.0.1:41000/devtools/browser/x"}
        try:
            with patch.object(bs_cloud, "browser_section", return_value={"use_real_profile": True}), \
                 patch("hermes_cli.browser_connect.detect_default_chromium", return_value="chrome"), \
                 patch("hermes_cli.browser_connect.real_profile_copy_dir", return_value=str(copy_dir)), \
                 patch("hermes_cli.browser_connect.snapshot_real_profile",
                       side_effect=[(str(copy_dir), None), (None, "boom")]) as snapshot, \
                 patch("hermes_cli.browser_connect.chromium_executable", return_value="/usr/bin/chrome"), \
                 patch.object(launcher, "_spawn", side_effect=fake_spawn), \
                 patch.object(bs_cloud, "is_headed_mode", return_value=False), \
                 patch("requests.get", return_value=version):
                cdp, err = rp.real_profile_cdp()
                assert cdp is None and "exited with code 0" in err
                (copy_dir / "DevToolsActivePort").write_text("41000\n/devtools/browser/x\n", encoding="utf-8")
                survivor = spawned[1]
                if other_holder:
                    # Represent a separate live process by the stand-in's PID; write a real lease for it.
                    start_time = launcher._start_time(survivor.pid)
                    record = launcher._record_path(launcher._make_browser(
                        "k", 41000, "/devtools/browser/x", pid=survivor.pid, start_time=start_time,
                        user_data_dir=str(copy_dir), owned=False, ephemeral=False, home_key="test"))
                    holders._lease_path(record, survivor.pid).write_text(json.dumps({
                        "holder_pid": survivor.pid, "holder_start_time": start_time,
                        "pid": survivor.pid, "start_time": start_time,
                        "user_data_dir": str(copy_dir), "ns": holders.ns_identity(),
                    }), encoding="utf-8")
                cdp, err = rp.real_profile_cdp()
                assert cdp is None and "0 of 20 left" in err
                assert stopped == ([] if other_holder else [survivor.pid])
                assert (survivor.poll() is None) == other_holder
                cdp, err = rp.real_profile_cdp()
                assert cdp is None and ("0 of 20 left" if other_holder else "boom") in err
                assert snapshot.call_count == (1 if other_holder else 2)
        finally:
            for proc in spawned:
                proc.kill()
                proc.wait(timeout=30)

    def test_a_browser_older_than_the_failed_launch_gets_no_record(self, tmp_path, monkeypatch):
        """A browser already on the profile when the launch started may be one a person opened."""
        import subprocess

        records = tmp_path / "records"
        records.mkdir()
        monkeypatch.setattr(launcher, "_shared_state_dir", lambda _udd: records)
        older = subprocess.Popen([*_SLEEPER, f"--user-data-dir={tmp_path}"])
        try:
            subprocess.run([_SLEEPER[0], "-c", "pass"], check=True, timeout=30)  # start times are in 10 ms steps
            launched = subprocess.Popen([_SLEEPER[0], "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE)
            starting = launcher._make_browser("k", 0, "", pid=launched.pid,
                                              start_time=launcher._start_time(launched.pid),
                                              user_data_dir=str(tmp_path), owned=True, ephemeral=False,
                                              home_key="test")
            launcher._write_record(starting)
            launched.communicate(timeout=30)
            assert launcher._pid_naming_dir(str(tmp_path)) == older.pid
            assert launcher._start_time(older.pid) < starting.start_time
            launcher._abandon_launch(launched, starting)
            assert older.poll() is None and not list(records.glob("*.json"))
        finally:
            older.kill()
            older.wait(timeout=30)

    @pytest.mark.platforms("posix")
    @pytest.mark.parametrize("live_browser_id", ["/devtools/browser/x", "/devtools/browser/other"])
    def test_reattaches_to_surviving_chrome_instead_of_overlaying_its_profile(self, tmp_path, live_browser_id):
        """A Chrome from an earlier Hermes process can survive holding the copy dir: attach to it (never
        owned, so never killed), never re-run the snapshot over its open databases. A DevToolsActivePort left
        by a crash whose port was recycled by ANOTHER CDP server (browser id mismatch) must not be attached
        to; the normal launch path runs."""
        import socket
        import subprocess

        (tmp_path / "DevToolsActivePort").write_text("41000\n/devtools/browser/x\n", encoding="utf-8")
        (tmp_path / ".hermes-snapshot-complete").write_text("Default", encoding="utf-8")
        (tmp_path / "Default").mkdir(exist_ok=True)
        (tmp_path / "Default" / "Preferences").write_text("{}", encoding="utf-8")
        chrome = subprocess.Popen([*_SLEEPER, f"--user-data-dir={tmp_path}"])  # the survivor holding the dir
        os.symlink(f"{socket.gethostname()}-{chrome.pid}", tmp_path / "SingletonLock")
        if live_browser_id != "/devtools/browser/x":  # the crash case: the dir's browser is gone, its lock stale
            chrome.kill()
            chrome.wait(timeout=30)
        version = Mock()
        version.json.return_value = {"webSocketDebuggerUrl": f"ws://127.0.0.1:41000{live_browser_id}"}
        try:
            with patch.object(bs_cloud, "browser_section", return_value={"use_real_profile": True}), \
                 patch("hermes_cli.browser_connect.detect_default_chromium", return_value="chrome"), \
                 patch("hermes_cli.browser_connect.real_profile_copy_dir", return_value=str(tmp_path)), \
                 patch("hermes_cli.browser_connect.chromium_executable", return_value="/usr/bin/chrome"), \
                 patch("hermes_cli.browser_connect.snapshot_real_profile", return_value=(None, "boom")) as snapshot, \
                 patch("requests.get", return_value=version):
                cdp, err = rp.real_profile_cdp()
            attached = launcher.get_browser(rp.real_profile_key())  # while the stand-in still runs
        finally:
            chrome.kill()
            chrome.wait(timeout=30)
        if live_browser_id == "/devtools/browser/x":
            assert (cdp, err) == ("ws://127.0.0.1:41000/devtools/browser/x", None)
            snapshot.assert_not_called()
            assert attached is not None and attached.owned is False and attached.pid == chrome.pid
        else:
            snapshot.assert_called_once()
            assert cdp is None and "boom" in err

    @pytest.mark.platforms("windows")
    def test_windows_reattach_finds_the_surviving_chrome_by_its_argv(self, tmp_path):
        """Windows Chrome leaves no ``SingletonLock`` symlink: the surviving browser is the process whose argv
        names the copy dir, and finding it is what keeps the snapshot off its open databases."""
        import subprocess

        (tmp_path / "DevToolsActivePort").write_text("41000\n/devtools/browser/x\n", encoding="utf-8")
        (tmp_path / ".hermes-snapshot-complete").write_text("Default", encoding="utf-8")
        (tmp_path / "Default").mkdir(exist_ok=True)
        (tmp_path / "Default" / "Preferences").write_text("{}", encoding="utf-8")
        chrome = subprocess.Popen([*_SLEEPER, f"--user-data-dir={tmp_path}"])
        version = Mock()
        version.json.return_value = {"webSocketDebuggerUrl": "ws://127.0.0.1:41000/devtools/browser/x"}
        try:
            with patch.object(bs_cloud, "browser_section", return_value={"use_real_profile": True}), \
                 patch("hermes_cli.browser_connect.detect_default_chromium", return_value="chrome"), \
                 patch("hermes_cli.browser_connect.real_profile_copy_dir", return_value=str(tmp_path)), \
                 patch("hermes_cli.browser_connect.chromium_executable", return_value="chrome.exe"), \
                 patch("hermes_cli.browser_connect.snapshot_real_profile", return_value=(None, "boom")) as snapshot, \
                 patch("requests.get", return_value=version):
                cdp, err = rp.real_profile_cdp()
            attached = launcher.get_browser(rp.real_profile_key())  # while the stand-in still runs
        finally:
            chrome.kill()
            chrome.wait(timeout=30)
        assert (cdp, err) == ("ws://127.0.0.1:41000/devtools/browser/x", None)
        snapshot.assert_not_called()
        assert attached is not None and attached.owned is False and attached.pid == chrome.pid

    def test_the_browser_holding_a_dir_is_found_by_its_argv_never_a_helper(self, tmp_path):
        """The argv scan behind the Windows singleton check (real processes, any host): the browser process
        naming the dir, never a ``--type=`` helper naming it too, and nothing for another dir."""
        import subprocess

        helper = subprocess.Popen([*_SLEEPER, "--type=renderer", f"--user-data-dir={tmp_path}"])
        browser = subprocess.Popen([*_SLEEPER, f"--user-data-dir={tmp_path}"])
        try:
            found = launcher._pid_naming_dir(str(tmp_path))
            other = launcher._pid_naming_dir(str(tmp_path / "other"))
        finally:
            for proc in (helper, browser):
                proc.kill()
                proc.wait(timeout=30)
        assert found == browser.pid
        assert other is None


class TestConsentConfigRead:
    """Unmocked config read: use_real_profile against a real config.yaml."""


    def test_consent_default_off(self):
        with patch("hermes_cli.config_effective.load_user_config_effective", return_value={}):
            assert bs_cloud.use_real_profile() is False

    def test_consent_revocation_takes_effect_immediately(self):
        """No process-lifetime caching: consent is a per-use read."""
        with patch("hermes_cli.config_effective.load_user_config_effective",
                   return_value={"browser": {"use_real_profile": True}}):
            assert bs_cloud.use_real_profile() is True
        with patch("hermes_cli.config_effective.load_user_config_effective",
                   return_value={"browser": {"use_real_profile": False}}):
            assert bs_cloud.use_real_profile() is False


class TestLocalSessionRealProfile:
    def test_local_session_attaches_to_real_profile_cdp(self, monkeypatch):
        launches = _fresh_local_launch(monkeypatch)
        with patch.object(rp, "real_profile_cdp", return_value=("ws://127.0.0.1:9251/devtools/browser/rp", None)):
            info = bs._create_local_session("t1")
        assert info["cdp_url"] == "ws://127.0.0.1:9251/devtools/browser/rp"
        assert info["features"]["real_profile"] is True
        assert info["session_name"].startswith("rp_")
        assert launches == []

    def test_local_session_falls_back_to_a_fresh_browser_on_error(self, monkeypatch):
        """A real profile that can't load (Chrome holding its cookies, non-Chromium default) must
        not leave the user with no browser: a fresh one serves and carries the reason."""
        launches = _fresh_local_launch(monkeypatch)
        with patch.object(rp, "real_profile_cdp", return_value=(None, "no chromium")):
            info = bs._create_local_session("t1")
        assert info["cdp_url"] == "ws://127.0.0.1:41999/devtools/browser/fresh"
        assert info["session_name"].startswith("h_")
        assert "real_profile" not in info["features"]
        assert "no chromium" in info["real_profile_unavailable"]
        assert "without the user's logins" in info["real_profile_unavailable"]
        assert [key for key, _kw in launches] == ["t1"]

    def test_local_session_without_consent_is_throwaway(self, monkeypatch):
        launches = _fresh_local_launch(monkeypatch)
        with patch.object(rp, "real_profile_cdp", return_value=(None, None)):
            info = bs._create_local_session("t1")
        assert info["cdp_url"] == "ws://127.0.0.1:41999/devtools/browser/fresh"
        assert "real_profile" not in info["features"]
        assert info["session_name"].startswith("h_")
        assert "real_profile_unavailable" not in info
        assert [key for key, _kw in launches] == ["t1"]


class TestBrowserExecLocalArg:
    def _env(self):
        return {}

    def test_local_forces_real_profile_under_cloud_backend(self):
        import tools.browser_use_cli as bu
        env = self._env()
        with patch.object(bu, "_real_profile_consented", return_value=True), \
             patch("browser.session_cdp.get_cdp_override_raw", return_value=""), \
             patch("browser.session_cloud.get_cloud_provider", return_value=Mock()), \
             patch("browser.session_real_profile.real_profile_cdp",
                   return_value=("http://127.0.0.1:9251", None)):
            err = bu._resolve_real_profile_cdp(env, force_local=True)
        assert err is None
        assert env.get("BU_CDP_URL") == "http://127.0.0.1:9251"

    def test_no_force_keeps_cloud_backend(self):
        import tools.browser_use_cli as bu
        env = self._env()
        with patch.object(bu, "_real_profile_consented", return_value=True), \
             patch("browser.session_cdp.get_cdp_override_raw", return_value=""), \
             patch("browser.session_cloud.get_cloud_provider", return_value=Mock()):
            err = bu._resolve_real_profile_cdp(env, force_local=False)
        assert err is None
        assert "BU_CDP_URL" not in env and "BU_CDP_WS" not in env

    def test_local_backend_upgrades_without_force(self):
        import tools.browser_use_cli as bu
        env = self._env()
        with patch.object(bu, "_real_profile_consented", return_value=True), \
             patch.object(bu, "_read_browser_cfg", return_value={}), \
             patch("browser.session_cdp.get_cdp_override_raw", return_value=""), \
             patch("browser.session_cloud.get_cloud_provider", return_value=None), \
             patch("browser.session_real_profile.real_profile_cdp",
                   return_value=("http://127.0.0.1:9251", None)):
            err = bu._resolve_real_profile_cdp(env, force_local=False)
        assert err is None
        assert env.get("BU_CDP_URL") == "http://127.0.0.1:9251"

    def test_consent_off_is_inert(self):
        import tools.browser_use_cli as bu
        env = self._env()
        with patch.object(bu, "_real_profile_consented", return_value=False):
            err = bu._resolve_real_profile_cdp(env, force_local=True)
        assert err is None and env == {}

    def test_launch_failure_fails_closed(self):
        import tools.browser_use_cli as bu
        env = self._env()
        with patch.object(bu, "_real_profile_consented", return_value=True), \
             patch("browser.session_cdp.get_cdp_override_raw", return_value=""), \
             patch("browser.session_real_profile.real_profile_cdp",
                   return_value=(None, "chrome exited")):
            err = bu._resolve_real_profile_cdp(env, force_local=True)
        assert err == "chrome exited"
        assert "BU_CDP_URL" not in env

    def test_local_request_falls_back_to_a_fresh_local_browser_never_the_cloud(self):
        """browser_exec(local=True) under a cloud backend: a real profile that can't load runs on the
        local sidecar (which never loads the profile) with the note, and the route keeps it."""
        import tools.browser_use_cli as bu
        env = self._env()
        rp = Mock(return_value=(None, "chrome holds the Cookies"))
        with patch.object(bu, "_real_profile_consented", return_value=True), \
             patch("browser.session_cdp.get_cdp_override_raw", return_value=""), \
             patch("browser.session_cloud.get_cloud_provider", return_value=Mock()), \
             patch("browser.session_real_profile.real_profile_cdp", rp), \
             patch.object(bu, "_resolve_backend_cdp", return_value=None) as backend:
            assert bu._route_backend(env, "", "t1", True) is None
            assert "chrome holds the Cookies" in env[bu._REAL_PROFILE_FALLBACK_SENTINEL]
            assert env[bu._LOCAL_FALLBACK_SENTINEL] == "1"
            assert bu._route_backend({}, "", "t1", True, real_profile=False) is None
        assert rp.call_count == 1
        assert [c.kwargs["force_local_sidecar"] for c in backend.call_args_list] == [True, True]

    def test_explicit_bu_env_override_wins(self):
        import tools.browser_use_cli as bu
        env = {"BU_CDP_WS": "ws://operator-override"}
        with patch.object(bu, "_real_profile_consented", return_value=True):
            err = bu._resolve_real_profile_cdp(env, force_local=True)
        assert err is None
        assert env["BU_CDP_WS"] == "ws://operator-override"
        assert "BU_CDP_URL" not in env

    def test_operator_cdp_override_wins(self):
        import tools.browser_use_cli as bu
        env = self._env()
        with patch.object(bu, "_real_profile_consented", return_value=True), \
             patch("browser.session_cdp.get_cdp_override_raw", return_value="ws://connect"):
            err = bu._resolve_real_profile_cdp(env, force_local=True)
        assert err is None and env == {}


class TestBrowserExecSchemaGating:
    def test_local_arg_absent_without_consent(self):
        import tools.browser_use_cli as bu
        with patch.object(bu, "_real_profile_consented", return_value=False):
            overrides = bu._dynamic_schema_overrides()
        assert "parameters" not in overrides
        assert "local" not in bu.BROWSER_EXEC_SCHEMA["parameters"]["properties"]

    def test_local_arg_present_with_consent(self):
        import tools.browser_use_cli as bu
        with patch.object(bu, "_real_profile_consented", return_value=True):
            overrides = bu._dynamic_schema_overrides()
        props = overrides["parameters"]["properties"]
        assert "local" in props
        assert props["local"]["type"] == "boolean"
        # Static schema must stay untouched (override is a copy).
        assert "local" not in bu.BROWSER_EXEC_SCHEMA["parameters"]["properties"]
        # 'local' must not be required — pure opt-in.
        assert "local" not in overrides["parameters"].get("required", [])


class TestChannelIdentity:
    """#95549 invariant: pre-release channels must NOT normalize to stable.

    Swallowing Beta/Dev/Canary into the stable family drives a different
    profile/account — a wrong-principal bug. Detection must flag the channel
    (UNSUPPORTED_CHANNEL) so the caller fails closed, never returning 'chrome'
    for a Beta default.
    """

    def test_linux_beta_not_normalized_to_stable(self):
        import hermes_cli.browser_connect as bc
        with patch.object(bc.subprocess, "run",
                          return_value=Mock(stdout="google-chrome-beta.desktop\n")):
            assert bc._detect_default_linux() == bc.UNSUPPORTED_CHANNEL

    def test_linux_stable_still_resolves(self):
        import hermes_cli.browser_connect as bc
        with patch.object(bc.subprocess, "run",
                          return_value=Mock(stdout="google-chrome.desktop\n")):
            assert bc._detect_default_linux() == "chrome"

    def test_linux_flatpak_beta_not_stable(self):
        import hermes_cli.browser_connect as bc
        with patch.object(bc.subprocess, "run",
                          return_value=Mock(stdout="com.google.chrome.beta.desktop\n")):
            assert bc._detect_default_linux() == bc.UNSUPPORTED_CHANNEL

    def test_darwin_canary_not_normalized(self):
        import hermes_cli.browser_connect as bc
        with patch.object(bc, "_launchservices_https_handler",
                          return_value="com.google.chrome.canary"):
            with patch.object(bc.subprocess, "run", return_value=Mock(stdout="")):
                assert bc._detect_default_darwin() == bc.UNSUPPORTED_CHANNEL


    def test_windows_progid_maps(self):
        import hermes_cli.browser_connect as bc
        # Stable ProgIds → family; channel ProgIds are in the channel set.
        assert dict(bc._WINDOWS_PROGID_MAP)["chromehtml"] == "chrome"
        assert "chromebhtml" in bc._WINDOWS_CHANNEL_PROGIDS   # Beta
        assert "msedgebhtml" in bc._WINDOWS_CHANNEL_PROGIDS   # Edge Beta
        # A channel ProgId must not be a prefix hit for any stable entry.
        for chan in bc._WINDOWS_CHANNEL_PROGIDS:
            assert not any(chan.startswith(p) for p, _ in bc._WINDOWS_PROGID_MAP)

    def test_channel_sentinel_fails_closed_in_cdp(self):
        """A channel default → real_profile_cdp fails closed, never launches."""
        import hermes_cli.browser_connect as bc
        with patch.object(bs_cloud, "browser_section", return_value={"use_real_profile": True}), \
             patch("hermes_cli.browser_connect.detect_default_chromium",
                   return_value=bc.UNSUPPORTED_CHANNEL), \
             patch("hermes_cli.browser_connect.snapshot_real_profile") as snap, \
             patch.object(launcher, "launch_chromium") as launch:
            cdp, err = rp.real_profile_cdp()
        assert cdp is None
        assert err
        snap.assert_not_called()  # never even snapshotted a stable profile
        launch.assert_not_called()

    def test_data_dir_rejects_sentinel(self):
        import hermes_cli.browser_connect as bc
        assert bc.real_profile_data_dir(bc.UNSUPPORTED_CHANNEL, "Linux") is None
        assert bc.chromium_executable(bc.UNSUPPORTED_CHANNEL, "Linux") is None


class TestSnapshotIsCredentialStore:
    """The copied Cookies/Login Data must live inside Hermes' secret lifecycle."""

    def test_excluded_from_backup(self):
        import hermes_cli.backup as bk
        # Hyphen snapshot dirs are any-depth; Browser Use CLI underscore dir is root-scoped.
        assert bk._should_exclude(
            __import__("pathlib").Path("browser-profile/chrome/Default/Cookies")
        )
        assert bk._should_exclude(
            __import__("pathlib").Path(
                "browser_profiles/browser-use-default/Default/Login Data"
            )
        )

    def test_read_guard_blocks_snapshot(self, tmp_path, monkeypatch):
        import agent.file_safety as fs
        home = tmp_path / ".hermes"
        (home / "browser-profile" / "chrome" / "Default").mkdir(parents=True)
        cookies = home / "browser-profile" / "chrome" / "Default" / "Cookies"
        cookies.write_text("secret-cookie-db", encoding="utf-8")
        monkeypatch.setenv("HERMES_HOME", str(home))
        err = fs.get_read_block_error(str(cookies))
        assert err

    def test_read_guard_allows_normal_file(self, tmp_path, monkeypatch):
        import agent.file_safety as fs
        home = tmp_path / ".hermes"
        home.mkdir(parents=True)
        monkeypatch.setenv("HERMES_HOME", str(home))
        normal = tmp_path / "notes.txt"
        normal.write_text("hello", encoding="utf-8")
        assert fs.get_read_block_error(str(normal)) is None


class TestReviewBugFixes:
    """Regressions for the five PR #95620 review findings."""

    # ── Bug 2: launch the profile the user actually browses (last_used) ──
    def _multi_profile(self, root):
        """Build a data-dir where the SIGNED-IN session lives in 'Profile 6'."""
        for prof in ("Default", "Profile 6"):
            (root / prof / "Network").mkdir(parents=True)
        (root / "Local State").write_text(
            '{"profile": {"last_used": "Profile 6"}}'
        )
        # Default is signed OUT (tracking cookies only); Profile 6 has the session.
        _auth_db((root / "Default" / "Cookies"), "default-tracking-only")
        _auth_db((root / "Profile 6" / "Cookies"), "PROFILE6-SESSION-AUTH")
        _auth_db((root / "Profile 6" / "Login Data"), "profile6-logins")
        (root / "Profile 6" / "Preferences").write_text("{}", encoding="utf-8")
        return root

    def test_last_used_profile_lands_in_copy_default(self, tmp_path, monkeypatch):
        import hermes_cli.browser_connect as bc
        src = self._multi_profile(tmp_path / "real")
        home = tmp_path / "hh"
        monkeypatch.setattr(bc, "get_hermes_home", lambda: home)
        _dst, err = bc.snapshot_real_profile("chrome", src=str(src))
        assert err is None
        # The copy's Default must carry PROFILE 6's session, not Default's.
        got = _auth_db(home / "browser-profile" / "chrome@Profile 6" / "Default" / "Cookies")
        assert got == "PROFILE6-SESSION-AUTH"
        assert _auth_db(home / "browser-profile" / "chrome@Profile 6" / "Default" / "Login Data") == "profile6-logins"

    def test_last_used_falls_back_to_default(self, tmp_path):
        import hermes_cli.browser_connect as bc
        root = tmp_path / "d"
        (root / "Default").mkdir(parents=True)
        (root / "Local State").write_text('{"profile": {"last_used": "Profile 9"}}', encoding="utf-8")  # not present
        assert bc._last_used_profile(str(root)) == "Default"


    def test_refresh_remirrors_last_used(self, tmp_path, monkeypatch):
        import hermes_cli.browser_connect as bc
        src = self._multi_profile(tmp_path / "real")
        home = tmp_path / "hh"
        monkeypatch.setattr(bc, "get_hermes_home", lambda: home)
        bc.snapshot_real_profile("chrome", src=str(src))          # fresh
        _auth_db((src / "Profile 6" / "Cookies"), "PROFILE6-REFRESHED")
        _dst, err = bc.snapshot_real_profile("chrome", src=str(src))  # refresh
        assert err is None
        assert _auth_db(home / "browser-profile" / "chrome@Profile 6" / "Default" / "Cookies") == "PROFILE6-REFRESHED"

    # ── Bug 3: private-URL sidecar must NOT carry the real profile ──
    def test_sidecar_never_uses_real_profile(self, monkeypatch):
        # Even with consent resolving a real-profile CDP, the sidecar path
        # (allow_real_profile=False) must return a throwaway session.
        launches = _fresh_local_launch(monkeypatch)
        with patch.object(rp, "real_profile_cdp",
                          return_value=("ws://127.0.0.1:9251/devtools/browser/rp", None)):
            info = bs._create_local_session("t::local", allow_real_profile=False)
        assert info["cdp_url"] == "ws://127.0.0.1:41999/devtools/browser/fresh"
        assert "real_profile" not in info["features"]
        assert info["session_name"].startswith("h_")
        assert [key for key, _kw in launches] == ["t::local"]


    # ── Bug 1: macOS 26 LSHandlers parser ──

    def test_macos26_detect_returns_chrome(self):
        import hermes_cli.browser_connect as bc
        dump = (
            "( { LSHandlerPreferredVersions = { LSHandlerRoleAll = \"7559.97\"; }; "
            "LSHandlerRoleAll = \"com.google.chrome\"; LSHandlerURLScheme = https; } )"
        )
        with patch.object(bc.subprocess, "run", return_value=Mock(stdout=dump)):
            assert bc._detect_default_darwin() == "chrome"

    # ── Bug 4: permissions applied on refresh, not only fresh ──

    # ── Bug 5: lightpanda engine + consent fails with an actionable message ──
    def test_lightpanda_engine_fails_actionably(self):
        with patch.object(bs_cloud, "browser_section", return_value={"use_real_profile": True}), \
             patch.object(browser_lightpanda, "using_lightpanda_engine", return_value=True), \
             patch("hermes_cli.browser_connect.detect_default_chromium") as det:
            cdp, err = rp.real_profile_cdp()
        assert cdp is None
        assert err and "lightpanda" in err.lower() and "browser.engine" in err.lower()
        det.assert_not_called()  # guard fires before detection


class TestReviewRound3:
    """Regressions for the round-3 review findings (Adolanium + kshitij)."""

    def _multi(self, root):
        for prof in ("Default", "Profile 6"):
            (root / prof / "Network").mkdir(parents=True)
        (root / "Local State").write_text('{"profile": {"last_used": "Profile 6"}}', encoding="utf-8")
        _auth_db((root / "Default" / "Cookies"), "default-signed-out")
        _auth_db((root / "Profile 6" / "Cookies"), "PROFILE6-SESSION")
        (root / "Profile 6" / "Preferences").write_text("{}", encoding="utf-8")
        return root

    # ── ② torn first copy must not poison freshness ──

    def test_torn_copy_is_redone_not_overlaid(self, tmp_path, monkeypatch):
        import hermes_cli.browser_connect as bc
        src = self._multi(tmp_path / "real")
        home = tmp_path / "hh"
        monkeypatch.setattr(bc, "get_hermes_home", lambda: home)
        dst = bc.real_profile_copy_dir("chrome", "Profile 6")
        # Simulate a torn first copy: Default exists but NO done marker.
        os.makedirs(os.path.join(dst, "Default"))
        open(os.path.join(dst, "Default", "Cookies"), "w", encoding="utf-8").write("HALF-COPY-GARBAGE")  # windows-footgun: ok — write mode, not a read
        _d, err = bc.snapshot_real_profile("chrome", src=str(src))
        assert err is None
        # Rebuilt from the active profile, not treated as populated.
        assert _auth_db(home / "browser-profile" / "chrome@Profile 6" / "Default" / "Cookies") == "PROFILE6-SESSION"
        assert os.path.isfile(os.path.join(dst, bc._SNAPSHOT_DONE_MARKER))

    # ── ④ only the active profile is copied, never the others ──
    def test_only_active_profile_copied(self, tmp_path, monkeypatch):
        import hermes_cli.browser_connect as bc
        src = self._multi(tmp_path / "real")
        # Add a non-active profile with its own cookies — must NOT be copied.
        (src / "Profile 3").mkdir()
        _auth_db((src / "Profile 3" / "Cookies"), "PROFILE3-SHOULD-NOT-COPY")
        home = tmp_path / "hh"
        monkeypatch.setattr(bc, "get_hermes_home", lambda: home)
        _dst, err = bc.snapshot_real_profile("chrome", src=str(src))
        assert err is None
        copy = home / "browser-profile" / "chrome@Profile 6"
        # Active profile (Profile 6) landed in Default; other profiles absent.
        assert _auth_db(copy / "Default" / "Cookies") == "PROFILE6-SESSION"
        assert not (copy / "Profile 3").exists()
        assert not (copy / "Profile 6").exists()

    # ── ③ consent-off deletes the snapshot store ──
    def test_cleanup_removes_store(self, tmp_path, monkeypatch):
        import hermes_cli.browser_connect as bc
        home = tmp_path / "hh"
        monkeypatch.setattr(bc, "get_hermes_home", lambda: home)
        store = home / "browser-profile" / "chrome@Profile 6" / "Default"
        store.mkdir(parents=True)
        (store / "Cookies").write_text("secret", encoding="utf-8")
        bc.cleanup_real_profile_snapshots()
        assert not (home / "browser-profile").exists()

    def test_cleanup_idempotent_when_absent(self, tmp_path, monkeypatch):
        import hermes_cli.browser_connect as bc
        monkeypatch.setattr(bc, "get_hermes_home", lambda: tmp_path / "hh")
        bc.cleanup_real_profile_snapshots()  # no raise

    # ── Windows lock probe (unit; the live share-lock is proven in the
    #    windows-latest E2E — here we cover the probe's contract portably) ──
    def test_lock_probe_false_when_readable(self, tmp_path):
        import hermes_cli.browser_connect as bc
        (tmp_path / "Default" / "Network").mkdir(parents=True)
        (tmp_path / "Default" / "Network" / "Cookies").write_bytes(b"db")
        assert bc._profile_is_locked(str(tmp_path), "Default") is False

    def test_lock_probe_false_when_no_cookie_db(self, tmp_path):
        import hermes_cli.browser_connect as bc
        (tmp_path / "Default").mkdir(parents=True)
        assert bc._profile_is_locked(str(tmp_path), "Default") is False

    def test_lock_probe_true_on_permissionerror(self, tmp_path, monkeypatch):
        import hermes_cli.browser_connect as bc
        (tmp_path / "Default").mkdir(parents=True)
        (tmp_path / "Default" / "Cookies").write_bytes(b"db")
        import builtins
        real_open = builtins.open

        def deny(path, *a, **k):
            if str(path).endswith("Cookies"):
                raise PermissionError("locked")
            return real_open(path, *a, **k)

        monkeypatch.setattr(builtins, "open", deny)
        assert bc._profile_is_locked(str(tmp_path), "Default") is True

    def test_snapshot_fails_fast_when_locked(self, tmp_path, monkeypatch):
        """snapshot_real_profile always BLOCKS when locked — never kills, never
        proceeds to a heavy copy. autoclose off → plain quit guidance."""
        import hermes_cli.browser_connect as bc
        src = self._multi(tmp_path / "real")
        home = tmp_path / "hh"
        monkeypatch.setattr(bc, "get_hermes_home", lambda: home)
        monkeypatch.setattr(bc, "_profile_is_locked", lambda s, p: True)
        monkeypatch.setattr(bc, "_real_profile_autoclose", lambda: False)
        called = {"copytree": 0}
        import shutil as _sh
        orig_ct = _sh.copytree
        monkeypatch.setattr(_sh, "copytree",
                            lambda *a, **k: (called.__setitem__("copytree", called["copytree"] + 1), orig_ct(*a, **k))[1])
        dst, err = bc.snapshot_real_profile("chrome", src=str(src))
        assert dst is None
        assert err and err.startswith(bc._PROFILE_LOCKED_PREFIX)
        assert called["copytree"] == 0  # bailed before any copy

    def test_snapshot_blocks_when_locked_even_with_autoclose(self, tmp_path, monkeypatch):
        """Even with autoclose armed, snapshot_real_profile does NOT kill — it
        blocks and defers the close to the explicit, user-approved step. The
        message offers the close (mentions Hermes can close it)."""
        import hermes_cli.browser_connect as bc
        src = self._multi(tmp_path / "real")
        home = tmp_path / "hh"
        monkeypatch.setattr(bc, "get_hermes_home", lambda: home)
        monkeypatch.setattr(bc, "_profile_is_locked", lambda s, p: True)
        monkeypatch.setattr(bc, "_real_profile_autoclose", lambda: True)
        killed = {"n": 0}
        monkeypatch.setattr(bc, "close_browser_holding_profile",
                            lambda *a, **k: (killed.__setitem__("n", killed["n"] + 1), (True, "x"))[1])
        dst, err = bc.snapshot_real_profile("chrome", src=str(src))
        assert dst is None
        assert err and err.startswith(bc._PROFILE_LOCKED_PREFIX)
        assert killed["n"] == 0  # snapshot must NOT invoke the killer itself

    def test_locked_profile_reuses_completed_snapshot(self, tmp_path, monkeypatch):
        """A completed snapshot of the same source profile is served as-is when the live
        profile is locked — not refused into a signed-out fallback. No re-sync runs."""
        import hermes_cli.browser_connect as bc
        src = self._multi(tmp_path / "real")
        home = tmp_path / "hh"
        monkeypatch.setattr(bc, "get_hermes_home", lambda: home)
        first, err = bc.snapshot_real_profile("chrome", src=str(src))
        assert err is None
        _auth_db((src / "Profile 6" / "Cookies"), "NEWER-SESSION")
        open(os.path.join(first, "SingletonLock"), "w", encoding="utf-8").close()  # windows-footgun: ok — write mode, not a read
        monkeypatch.setattr(bc, "_profile_is_locked", lambda s, p: True)
        monkeypatch.setattr(bc, "_mirror_profile_auth",
                            lambda *a: pytest.fail("must not touch the locked live profile"))
        dst, err = bc.snapshot_real_profile("chrome", src=str(src))
        assert (dst, err) == (first, None)
        assert _auth_db(home / "browser-profile" / "chrome@Profile 6" / "Default" / "Cookies") == "PROFILE6-SESSION"
        assert not os.path.exists(os.path.join(dst, "SingletonLock"))

    def test_locked_profile_refuses_snapshot_of_another_profile(self, tmp_path, monkeypatch):
        """A completed snapshot taken from a DIFFERENT source profile is another account's
        logins: a locked live profile still fails rather than serving it."""
        import hermes_cli.browser_connect as bc
        src = self._multi(tmp_path / "real")
        home = tmp_path / "hh"
        monkeypatch.setattr(bc, "get_hermes_home", lambda: home)
        first, err = bc.snapshot_real_profile("chrome", src=str(src))
        assert err is None
        with open(os.path.join(first, bc._SNAPSHOT_DONE_MARKER), "w", encoding="utf-8") as fh:  # windows-footgun: ok — write mode, not a read
            fh.write("Default")
        monkeypatch.setattr(bc, "_profile_is_locked", lambda s, p: True)
        monkeypatch.setattr(bc, "_real_profile_autoclose", lambda: False)
        dst, err = bc.snapshot_real_profile("chrome", src=str(src))
        assert dst is None
        assert err and err.startswith(bc._PROFILE_LOCKED_PREFIX)

    def test_an_interrupted_switch_leaves_no_copy_to_reuse_and_the_first_one_whole(self, tmp_path, monkeypatch):
        import hermes_cli.browser_connect as bc
        src = self._multi(tmp_path / "real")
        home = tmp_path / "hh"
        monkeypatch.setattr(bc, "get_hermes_home", lambda: home)
        first, err = bc.snapshot_real_profile("chrome", src=str(src))
        assert err is None  # completed copy of Profile 6
        with monkeypatch.context() as m:
            m.setattr(bc, "_mirror_profile_auth", lambda *a: (_ for _ in ()).throw(OSError("killed")))
            assert bc.snapshot_real_profile("chrome", src=str(src), choice=(None, "Default"))[0] is None
        monkeypatch.setattr(bc, "_profile_is_locked", lambda s, p: True)
        monkeypatch.setattr(bc, "_real_profile_autoclose", lambda: False)
        dst, err = bc.snapshot_real_profile("chrome", src=str(src), choice=(None, "Default"))
        assert dst is None and err.startswith(bc._PROFILE_LOCKED_PREFIX)
        assert bc.snapshot_real_profile("chrome", src=str(src)) == (first, None)
        assert _auth_db(Path(first) / "Default" / "Cookies") == "PROFILE6-SESSION"

    def test_processes_holding_profile_identity_binding(self, tmp_path, monkeypatch):
        """The process matcher requires BOTH a browser binary AND this exact
        user-data-dir in the cmdline — never a same-name process on another dir."""
        import hermes_cli.browser_connect as bc

        class FakeProc:
            def __init__(self, name, cmdline):
                self.info = {"name": name, "cmdline": cmdline}

        ud = str(tmp_path / "ud")
        procs = [
            FakeProc("chrome.exe", ["chrome.exe", f"--user-data-dir={ud}"]),      # match
            FakeProc("chrome.exe", ["chrome.exe", "--user-data-dir=C:\\Other"]),  # wrong dir
            FakeProc("python.exe", ["python.exe", f"--user-data-dir={ud}"]),      # not a browser
        ]

        class FakePsutil:
            NoSuchProcess = psutil_exc = type("E", (Exception,), {})
            AccessDenied = type("E2", (Exception,), {})

            def process_iter(self, attrs=None):
                return iter(procs)

        import sys as _sys
        monkeypatch.setitem(_sys.modules, "psutil", FakePsutil())
        matched = list(bc._processes_holding_profile(ud))
        assert len(matched) == 1
        assert matched[0].info["name"] == "chrome.exe"
        assert f"--user-data-dir={ud}" in " ".join(matched[0].info["cmdline"])

    def test_consent_off_triggers_cleanup(self, tmp_path, monkeypatch):
        called = {"n": 0}
        with patch.object(bs_cloud, "use_real_profile", return_value=False), \
             patch("hermes_cli.browser_connect.cleanup_real_profile_snapshots",
                   side_effect=lambda: called.__setitem__("n", called["n"] + 1)):
            cdp, err = rp.real_profile_cdp()
        assert cdp is None and err is None
        assert called["n"] == 1

    # ── ① overlay must not run before the reuse check (live-browser safety) ──
    def test_reuse_skips_snapshot_overlay(self, tmp_path):
        """When the live real-profile browser on our copy dir is reused, snapshot_real_profile
        must NOT be called — otherwise it rewrites cookie DBs under a live
        browser."""
        launcher._browsers[rp.real_profile_key()] = launcher.LaunchedBrowser(
            key=rp.real_profile_key(), pid=os.getpid(), start_time=None,
            cdp_url="ws://127.0.0.1:9251/devtools/browser/rp", http_url="http://127.0.0.1:9251",
            user_data_dir=str(tmp_path), owned=False, ephemeral=False, home_key="h")
        rp._running[rp.real_profile_key()] = rp.ServedProfile(
            "ws://127.0.0.1:9251/devtools/browser/rp", (None, None), ("chrome", "Default"))
        with patch.object(bs_cloud, "browser_section", return_value={"use_real_profile": True}), \
             patch.object(browser_lightpanda, "using_lightpanda_engine", return_value=False), \
             patch("hermes_cli.browser_connect.detect_default_chromium", return_value="chrome"), \
             patch("hermes_cli.browser_connect.real_profile_copy_dir", return_value=str(tmp_path)), \
             patch("hermes_cli.browser_connect.snapshot_real_profile") as snap:
            cdp, err = rp.real_profile_cdp()
        assert cdp == "ws://127.0.0.1:9251/devtools/browser/rp" and err is None
        snap.assert_not_called()  # ← the fix: no overlay while a live browser owns the dir


class TestWindowsLockedProfileCopy:
    """Windows: a running Chrome holds Cookies/Login Data with an exclusive
    lock. The auth DBs must be copied via SQLite online-backup (works under the
    lock), not a raw copy that fails and leaves a signed-out snapshot."""

    def _locked_src(self, root):
        import sqlite3
        (root / "Default" / "Network").mkdir(parents=True)
        (root / "Local State").write_text(json.dumps({"profile": {"last_used": "Default"}}), encoding="utf-8")
        (root / "Default" / "Preferences").write_text("{}", encoding="utf-8")
        ck = str(root / "Default" / "Cookies")
        con = sqlite3.connect(ck)
        con.execute("create table cookies(host_key, name)")
        con.executemany("insert into cookies values(?,?)",
                        [("nous.ai", f"c{i}") for i in range(42)])
        con.commit()
        return root, con  # caller keeps con open to simulate the live lock

    def test_locked_cookie_db_copied_via_backup(self, tmp_path, monkeypatch):
        import hermes_cli.browser_connect as bc
        import sqlite3, shutil
        src, con = self._locked_src(tmp_path / "real")
        con.execute("BEGIN"); con.execute("insert into cookies values('u','uncommitted')")
        home = tmp_path / "hh"
        monkeypatch.setattr(bc, "get_hermes_home", lambda: home)
        try:
            _dst, err = bc.snapshot_real_profile("chrome", src=str(src))
        finally:
            con.rollback(); con.close()
        assert err is None
        copy_ck = str(home / "browser-profile" / "chrome@Default" / "Default" / "Cookies")
        t = str(tmp_path / "probe"); shutil.copy2(copy_ck, t)
        n = sqlite3.connect(t).execute("select count(*) from cookies").fetchone()[0]
        assert n == 42  # committed rows copied under the lock; uncommitted excluded
        # No stale journal/wal sidecar left next to the backed-up DB.
        assert not (home / "browser-profile" / "chrome@Default" / "Default" / "Cookies-journal").exists()

    def test_copy_auth_file_backs_up_db(self, tmp_path):
        import hermes_cli.browser_connect as bc
        import sqlite3
        src = str(tmp_path / "Cookies")
        con = sqlite3.connect(src); con.execute("create table cookies(x)"); con.execute("insert into cookies values(1)"); con.commit(); con.close()
        dst = str(tmp_path / "out" / "Cookies")
        assert bc._copy_auth_file(src, dst) is None
        assert sqlite3.connect(dst).execute("select count(*) from cookies").fetchone()[0] == 1

    @pytest.mark.parametrize("locked", ["source", "destination"])
    def test_copy_auth_file_bounds_locks_without_overwriting(self, tmp_path, locked):
        import sqlite3
        import subprocess
        import sys
        import hermes_cli.browser_connect as bc

        src, dst = tmp_path / "Cookies", tmp_path / "out" / "Cookies"
        dst.parent.mkdir()
        for path, value in ((src, 7), (dst, 99)):
            with sqlite3.connect(path) as conn:
                conn.execute("create table cookies(x)")
                conn.execute("insert into cookies values(?)", (value,))
            conn.close()
        holder = sqlite3.connect(src if locked == "source" else dst)
        holder.execute("begin exclusive")
        try:
            result = subprocess.run(
                [sys.executable, "-c",
                 "from hermes_cli.browser_connect import _copy_auth_file; "
                 "import sys; print(_copy_auth_file(sys.argv[1], sys.argv[2]))",
                 str(src), str(dst)],
                capture_output=True, text=True, timeout=15, stdin=subprocess.DEVNULL, check=False)
            assert result.returncode == 0, result.stderr
            assert result.stdout.strip() == bc._AUTH_DB_LOCKED
        finally:
            holder.rollback()
            holder.close()
        with sqlite3.connect(dst) as conn:
            assert conn.execute("select x from cookies").fetchall() == [(99,)]
        conn.close()
        assert bc._copy_auth_file(str(src), str(dst)) is None
        with sqlite3.connect(dst) as conn:
            assert conn.execute("select x from cookies").fetchall() == [(7,)]
        conn.close()

    def test_copy_auth_file_preserves_source_wal_not_abandoned_destination_wal(self, tmp_path):
        import sqlite3
        import subprocess
        import sys
        import hermes_cli.browser_connect as bc

        src, dst = tmp_path / "Cookies", tmp_path / "out" / "Cookies"
        dst.parent.mkdir()
        source = sqlite3.connect(src)
        source.execute("create table cookies(x)")
        source.execute("insert into cookies values(7)")
        source.commit()
        source.execute("pragma journal_mode=wal")
        source.execute("update cookies set x=8")
        source.commit()
        subprocess.run(
            [sys.executable, "-c",
             "import sqlite3, os, sys; c=sqlite3.connect(sys.argv[1]); "
             "c.execute('create table cookies(x)'); c.commit(); "
             "c.execute('pragma journal_mode=wal'); "
             "c.execute('insert into cookies values(99)'); c.commit(); os._exit(0)",
             str(dst)], check=True, timeout=15, stdin=subprocess.DEVNULL)
        assert os.path.exists(str(dst) + "-wal")
        try:
            assert bc._copy_auth_file(str(src), str(dst)) is None
            with sqlite3.connect(dst) as conn:
                assert conn.execute("select x from cookies").fetchall() == [(8,)]
            conn.close()
        finally:
            source.close()

    def test_copy_auth_file_slow_but_progressing_backup_is_not_called_locked(self, tmp_path, monkeypatch):
        """A large DB on a slow disk that is still copying pages past the deadline must not
        get the lock wording (whose all-locked message tells the user to quit the browser)."""
        import sqlite3
        import hermes_cli.browser_connect as bc
        src = str(tmp_path / "Web Data")
        con = sqlite3.connect(src)
        con.execute("create table t(x)")
        con.executemany("insert into t values(?)", ((b"x" * 4000,) for _ in range(600)))  # > 256 pages
        con.commit(); con.close()
        monkeypatch.setattr(bc, "_AUTH_BACKUP_DEADLINE_S", -1.0)  # first callback is already past due
        reason = bc._copy_auth_file(src, str(tmp_path / "out" / "Web Data"))
        assert reason and reason != bc._AUTH_DB_LOCKED
        assert "write lock" not in reason and "exceeded" in reason

    def test_copy_auth_file_plain_for_non_db(self, tmp_path):
        import hermes_cli.browser_connect as bc
        src = str(tmp_path / "Preferences"); open(src, "w", encoding="utf-8").write('{"k":1}')
        dst = str(tmp_path / "out" / "Preferences")
        assert bc._copy_auth_file(src, dst) is None
        assert open(dst, encoding="utf-8-sig").read() == '{"k":1}'

    def test_fail_closed_when_db_unreadable(self, tmp_path, monkeypatch):
        """If even the online-backup can't read the DB, snapshot fails closed
        rather than launching a silently signed-out session."""
        import hermes_cli.browser_connect as bc
        root = tmp_path / "real"
        (root / "Default").mkdir(parents=True)
        (root / "Local State").write_text(json.dumps({"profile": {"last_used": "Default"}}), encoding="utf-8")
        (root / "Default" / "Cookies").write_text("not-a-db", encoding="utf-8")
        (root / "Default" / "Preferences").write_text("{}", encoding="utf-8")
        home = tmp_path / "hh"
        monkeypatch.setattr(bc, "get_hermes_home", lambda: home)
        # Force both sqlite-backup and raw copy to fail for the DB.
        monkeypatch.setattr(bc, "_copy_auth_file",
                            lambda s, d, **_kw: "file is not a database" if os.path.basename(s) in bc._SQLITE_AUTH_DBS else None)
        dst, err = bc.snapshot_real_profile("chrome", src=str(root))
        assert dst is None
        assert err


def test_a_configured_disable_features_switch_keeps_the_real_profile_keychain_fix(monkeypatch):
    """A user's ``browser.chromium_args`` --disable-features comes last; Chromium honours only the last
    switch, so it must carry the Keychain-key feature too or Chrome 158+ (macOS) deletes the cookies."""
    from browser import launcher
    from browser import session_real_profile as rp

    monkeypatch.setattr("browser.session_cloud.chromium_args", lambda: ["--disable-features=AutofillServerCommunication"])
    argv = launcher.build_chromium_argv("/usr/bin/chrome", "/copy", packaged=False, headed=False,
                                        sandbox_bypass=False, extra_args=rp._REAL_PROFILE_EXTRA_FLAGS)

    features = [a for a in argv if a.startswith("--disable-features=")]
    assert len(features) == 1
    assert set(features[0].split("=", 1)[1].split(",")) == {
        "Translate", "KeychainKeyProviderUserDataDirProtection", "AutofillServerCommunication"}
    assert argv[-1] == "about:blank"
