"""Unit tests for the user-state upgrade-preservation verifier.

tests/install/e2e-assets/verify-user-state.py is the standalone hook the
install/update E2E drivers call around a real upgrade. These tests exercise it
against a real temp HERMES_HOME (real files, real sqlite databases) — no
source-reading, no filesystem mocks.

The contract under test: an upgrade may ADD state and may rewrite config.yaml
(config migration) and the bundled skills tree (skills sync), but it may not
delete or modify the user's own durable state, and it may not shrink state.db.
plugins/** is deliberately not owned here — verify-plugin-preservation.py owns
it — so this tool must not fail on it.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from unittest import mock

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

_HERE = os.path.dirname(os.path.abspath(__file__))
VERIFIER = os.path.join(_HERE, "..", "install", "e2e-assets", "verify-user-state.py")

_spec = importlib.util.spec_from_file_location("verify_user_state", VERIFIER)
vus = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vus)


def _make_db(path, sessions=2, messages=3):
    con = sqlite3.connect(str(path))
    con.execute("CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY)")
    con.execute("CREATE TABLE IF NOT EXISTS messages (id TEXT)")
    con.executemany("INSERT OR REPLACE INTO sessions VALUES (?)",
                    [(f"s{i}",) for i in range(sessions)])
    con.executemany("INSERT INTO messages VALUES (?)",
                    [(f"m{i}",) for i in range(messages)])
    con.commit()
    con.close()


def _home(tmp_path):
    home = tmp_path / "home"
    for rel in ("memories", "cron", "sessions", "skills/foo", "skills/.archive/mine",
                "plugins/demo", "photon/sidecar", "profiles/work"):
        (home / rel).mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text("timezone: utc\n", encoding="utf-8")
    (home / ".env").write_text("NOUS_API_KEY=xxx\n", encoding="utf-8")
    (home / "auth.json").write_text('{"tokens":{}}\n', encoding="utf-8")
    (home / "memories" / "note.md").write_text("remember\n", encoding="utf-8")
    (home / "cron" / "jobs.json").write_text('{"jobs":[]}\n', encoding="utf-8")
    (home / "sessions" / "2026.jsonl").write_text('{"t":1}\n', encoding="utf-8")
    (home / "skills" / "foo" / "SKILL.md").write_text("bundled\n", encoding="utf-8")
    (home / "skills" / ".archive" / "mine" / "SKILL.md").write_text("mine\n", encoding="utf-8")
    (home / "plugins" / "demo" / "plugin.yaml").write_text("name: demo\n", encoding="utf-8")
    (home / "photon" / "sidecar" / "package-lock.json").write_text("{}\n", encoding="utf-8")
    (home / "profiles" / "work" / "config.yaml").write_text("x: 1\n", encoding="utf-8")
    _make_db(home / "state.db")
    return home


def _snapshot(home):
    return vus.snapshot_home(str(home))


def _verify(home, snap):
    return vus.verify_home(str(home), snap)


# --- shape ------------------------------------------------------------------

def test_snapshot_records_rows_not_bytes_for_state_db(tmp_path):
    home = _home(tmp_path)
    snap = _snapshot(home)
    record = snap["entries"]["state.db"]
    assert record["kind"] == "file"
    assert record["rows"] == {"sessions": 2, "messages": 3}
    assert "sha256" not in record, "a live db must be judged by rows, not bytes"


def test_snapshot_is_read_only(tmp_path):
    home = _home(tmp_path)
    before = sorted(os.path.relpath(os.path.join(dp, n), home)
                    for dp, _, ns in os.walk(home) for n in ns)
    snap = _snapshot(home)
    after = sorted(os.path.relpath(os.path.join(dp, n), home)
                   for dp, _, ns in os.walk(home) for n in ns)
    assert before == after
    assert snap["entries"], "a used home must produce judged entries"


def test_plugins_and_bundled_skills_are_not_judged(tmp_path):
    home = _home(tmp_path)
    snap = _snapshot(home)
    assert not [k for k in snap["entries"] if k.startswith("plugins/")], \
        "plugins/** is owned by verify-plugin-preservation.py"
    assert "skills/foo/SKILL.md" in snap["advisory"]
    assert "skills/foo/SKILL.md" not in snap["entries"]
    assert "skills/.archive/mine/SKILL.md" in snap["entries"], \
        "the curator's archive holds USER skills and is judged"


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


@pytest.mark.parametrize("external", [False, True], ids=["home-profiles", "profiles-dir"])
def test_a_rebuilt_profile_cache_is_advisory_but_its_kept_subdirs_stay_judged(tmp_path, external):
    # profiles/<p>/cache/schema_columns.json is rewritten whenever a release changes
    # the session schema, so it must not fail the check; the citations ledger under
    # the same cache/ is durable (hermes_cli/backup.py keeps it), so losing it must.
    home = _home(tmp_path)
    profiles_dir = str(tmp_path / "ext-profiles") if external else None
    base = profiles_dir or os.path.join(home, "profiles")
    memo = os.path.join(base, "second", "cache", "schema_columns.json")
    ledger = os.path.join(base, "second", "cache", "citations", "ledger.json")
    _write(memo, '{"schema_hash": "old"}')
    _write(ledger, '{"claims": [1]}')
    snap = vus.snapshot_home(str(home), profiles_dir)
    if profiles_dir:
        snap["_profiles_dir"] = profiles_dir
    assert "profiles/second/cache/schema_columns.json" in snap["advisory"]
    assert "profiles/second/cache/citations/ledger.json" in snap["entries"]

    _write(memo, '{"schema_hash": "new"}')
    report = _verify(home, snap)
    assert report["ok"], report
    assert "profiles/second/cache/schema_columns.json" in report["advisory"]["modified"]

    os.remove(ledger)
    report = _verify(home, snap)
    assert not report["ok"]
    assert "profiles/second/cache/citations/ledger.json" in report["deleted"]


@pytest.mark.parametrize("name", ["second", "profiles"])
@pytest.mark.parametrize("external", [False, True], ids=["home-profiles", "profiles-dir"])
def test_a_profile_log_the_gateway_appends_to_is_advisory(tmp_path, external, name):
    # A gateway serving every profile appends to profiles/<p>/logs/agent.log on its own
    # schedule, so a line landing inside the verified window must not fail the upgrade
    # (observed on a Windows desktop-installer leg). Its sibling state stays judged.
    home = _home(tmp_path)
    profiles_dir = str(tmp_path / "ext-profiles") if external else None
    base = profiles_dir or os.path.join(home, "profiles")
    log = os.path.join(base, name, "logs", "agent.log")
    soul = os.path.join(base, name, "SOUL.md")
    _write(log, "boot\n")
    _write(soul, "me\n")
    snap = vus.snapshot_home(str(home), profiles_dir)
    if profiles_dir:
        snap["_profiles_dir"] = profiles_dir
    assert f"profiles/{name}/logs/agent.log" in snap["advisory"]

    _write(log, "boot\nanother line\n")
    report = _verify(home, snap)
    assert report["ok"], report
    assert f"profiles/{name}/logs/agent.log" in report["advisory"]["modified"]

    _write(soul, "someone else\n")
    assert not _verify(home, snap)["ok"]


@pytest.mark.parametrize("external", [False, True], ids=["home-profiles", "profiles-dir"])
def test_the_plugin_check_record_an_update_clears_is_advisory(tmp_path, monkeypatch, external):
    # Observed on Windows v1.0.0 -> HEAD legs: the update moved a catalog pin, cleared the
    # profile's marker so its gateway checks again, and the gateway sometimes already had.
    from hermes_cli import plugins_auto_update

    home = _home(tmp_path)
    profiles_dir = str(tmp_path / "ext-profiles") if external else None
    profile = os.path.join(profiles_dir or os.path.join(home, "profiles"), "second")
    checks = os.path.join(profile, "plugin-update-checks")
    soul = os.path.join(profile, "SOUL.md")
    _write(os.path.join(checks, "last-run"), "1")
    _write(os.path.join(checks, "results.json"), "{}")
    _write(soul, "me\n")
    snap = vus.snapshot_home(str(home), profiles_dir)
    if profiles_dir:
        snap["_profiles_dir"] = profiles_dir

    monkeypatch.setattr(plugins_auto_update, "catalog_pins_behind", lambda _home, _newest: ["google"])
    plugins_auto_update.report_catalog_updates_after_hermes_update(Path(profile), [])
    report = _verify(home, snap)
    assert report["ok"], report
    assert "profiles/second/plugin-update-checks/last-run" in report["advisory"]["deleted"]

    _write(os.path.join(checks, "last-run"), "2")
    _write(os.path.join(checks, "results.json"), '{"google": {}}')
    assert _verify(home, snap)["ok"]

    os.remove(soul)
    assert not _verify(home, snap)["ok"]


# --- the contract -----------------------------------------------------------


def test_tolerates_added_files(tmp_path):
    home = _home(tmp_path)
    snap = _snapshot(home)
    (home / "memories" / "another.md").write_text("new\n", encoding="utf-8")
    report = _verify(home, snap)
    assert report["ok"] is True, "an upgrade may add files"
    assert "memories/another.md" in report["added"]


def test_fails_when_a_user_file_is_deleted(tmp_path):
    home = _home(tmp_path)
    snap = _snapshot(home)
    (home / "memories" / "note.md").unlink()
    report = _verify(home, snap)
    assert report["ok"] is False
    assert "memories/note.md" in report["deleted"]


def test_tolerates_config_yaml_rewrite(tmp_path):
    home = _home(tmp_path)
    snap = _snapshot(home)
    (home / "config.yaml").write_text("timezone: utc\nnew_key: 1\n", encoding="utf-8")
    (home / "profiles" / "work" / "config.yaml").write_text("x: 1\ny: 2\n", encoding="utf-8")
    report = _verify(home, snap)
    assert report["ok"] is True, "config migration rewrites config.yaml additively"
    assert sorted(report["tolerated_modified"]) == sorted(
        ["config.yaml", "profiles/work/config.yaml"])


def test_fails_when_state_db_loses_rows(tmp_path):
    home = _home(tmp_path)
    snap = _snapshot(home)
    con = sqlite3.connect(str(home / "state.db"))
    con.execute("DELETE FROM sessions WHERE id='s1'")
    con.commit()
    con.close()
    report = _verify(home, snap)
    assert report["ok"] is False
    assert report["rows_shrank"] == ["state.db"]


def test_tolerates_state_db_growth(tmp_path):
    home = _home(tmp_path)
    snap = _snapshot(home)
    con = sqlite3.connect(str(home / "state.db"))
    con.execute("INSERT INTO sessions VALUES ('s9')")
    con.commit()
    con.close()
    report = _verify(home, snap)
    assert report["ok"] is True, "a later turn adds rows; that is not loss"


def test_bundled_skill_resync_is_advisory_only(tmp_path):
    home = _home(tmp_path)
    snap = _snapshot(home)
    # A release adds a bundled skill and updates an existing one.
    (home / "skills" / "bar").mkdir()
    (home / "skills" / "bar" / "SKILL.md").write_text("new bundled\n", encoding="utf-8")
    (home / "skills" / "foo" / "SKILL.md").write_text("updated bundled\n", encoding="utf-8")
    report = _verify(home, snap)
    assert report["ok"] is True, "skills sync rewrites the bundled tree by design"
    assert "skills/foo/SKILL.md" in report["advisory"]["modified"]


def test_bundled_skill_resync_inside_a_profile_is_advisory_only(tmp_path):
    """A second profile's bundled skills re-sync on update exactly like the
    root's, so judging them would fail every leg that owns a profile."""
    home = _home(tmp_path)
    skills = home / "profiles" / "work" / "skills" / "foo"
    skills.mkdir(parents=True)
    (skills / "SKILL.md").write_text("bundled\n", encoding="utf-8")
    snap = _snapshot(home)
    # The update re-syncs every profile: bundled skill content moves.
    (skills / "SKILL.md").write_text("updated bundled\n", encoding="utf-8")
    report = _verify(home, snap)
    assert report["ok"] is True, "a per-profile skills sync is not a user-state change"
    assert "profiles/work/skills/foo/SKILL.md" in report["advisory"]["modified"]
    assert "profiles/work/skills/foo/SKILL.md" not in report["modified"]


def test_fails_when_a_profile_skill_archive_is_lost(tmp_path):
    """skills/.archive/** holds restorable USER skills at both roots."""
    home = _home(tmp_path)
    archive = home / "profiles" / "work" / "skills" / ".archive" / "mine"
    archive.mkdir(parents=True)
    (archive / "SKILL.md").write_text("mine\n", encoding="utf-8")
    snap = _snapshot(home)
    (archive / "SKILL.md").unlink()
    report = _verify(home, snap)
    assert report["ok"] is False
    assert "profiles/work/skills/.archive/mine/SKILL.md" in report["deleted"]


def test_fails_when_archived_user_skill_is_lost(tmp_path):
    home = _home(tmp_path)
    snap = _snapshot(home)
    (home / "skills" / ".archive" / "mine" / "SKILL.md").unlink()
    report = _verify(home, snap)
    assert report["ok"] is False
    assert "skills/.archive/mine/SKILL.md" in report["deleted"]


def test_fails_when_a_profile_directory_disappears(tmp_path):
    home = _home(tmp_path)
    snap = _snapshot(home)
    (home / "profiles" / "work" / "config.yaml").unlink()
    report = _verify(home, snap)
    assert report["ok"] is False
    assert "profiles/work/config.yaml" in report["deleted"]


# --- CLI contract -----------------------------------------------------------

def _run(args):
    return subprocess.run([sys.executable, VERIFIER, *args],
                          capture_output=True, text=True, check=False)


def test_cli_snapshot_then_verify_round_trip(tmp_path):
    home = _home(tmp_path)
    snap = tmp_path / "snap.json"
    report = tmp_path / "report.json"
    first = _run(["snapshot", "--home", str(home), "--out", str(snap)])
    assert first.returncode == 0, first.stderr
    assert snap.exists()
    ok = _run(["verify", "--home", str(home), "--snapshot", str(snap),
               "--report", str(report)])
    assert ok.returncode == 0, ok.stderr
    assert json.loads(report.read_text(encoding="utf-8"))["ok"] is True

    (home / "memories" / "note.md").unlink()
    bad = _run(["verify", "--home", str(home), "--snapshot", str(snap)])
    assert bad.returncode == 1
    assert "USER-STATE PRESERVATION FAILED" in bad.stderr


def test_cli_refuses_an_empty_snapshot_as_inconclusive(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    snap = tmp_path / "snap.json"
    result = _run(["snapshot", "--home", str(empty), "--out", str(snap)])
    assert result.returncode == 3
    assert "INCONCLUSIVE" in result.stderr


def test_cli_rejects_a_missing_home(tmp_path):
    result = _run(["snapshot", "--home", str(tmp_path / "nope"),
                   "--out", str(tmp_path / "s.json")])
    assert result.returncode == 2


def test_a_rewritten_dotenv_names_the_moved_variables_and_never_their_values(tmp_path):
    """An equal-size .env rewrite is invisible in the whole-file hash alone.

    The app-driven upgrade rewrote .env at an identical byte count with a
    different sha256, leaving the leg holding two hashes of a secrets file and no
    lead. The report must name the variable -- and carry no value.
    """
    home = tmp_path / "home"
    home.mkdir()
    (home / ".env").write_text(
        "OPENAI_API_KEY=aaaa\n"
        "OPENAI_BASE_URL=http://127.0.0.1:9001/v1\n"
        "# a comment\n"
        "export ANTHROPIC_API_KEY=cccc\n",
        encoding="utf-8",
    )
    snap = vus.snapshot_home(str(home))

    (home / ".env").write_text(
        "OPENAI_API_KEY=bbbb\n"
        "OPENAI_BASE_URL=http://127.0.0.1:9001/v1\n"
        "# a comment\n"
        "export ANTHROPIC_API_KEY=cccc\n"
        "NEW_KEY=dddd\n",
        encoding="utf-8",
    )
    report = vus.verify_home(str(home), snap)

    diff = report["modified"][".env"]["key_diff"]
    assert diff["keys_changed"] == ["OPENAI_API_KEY"]
    assert diff["keys_added"] == ["NEW_KEY"]
    assert diff["keys_removed"] == []
    rendered = vus._render(report)
    assert "changed=OPENAI_API_KEY" in rendered
    assert "added=NEW_KEY" in rendered
    # Names only: a secrets file's content must never reach the report.
    for leaked in ("aaaa", "bbbb", "cccc", "dddd", "http://127.0.0.1:9001/v1"):
        assert leaked not in rendered
        assert leaked not in json.dumps(report)


def test_cron_ticker_stamps_move_but_user_cron_state_still_fails(tmp_path):
    """A live ticker rewrites its own liveness stamps; that is not user state.

    On a cold home those files appear as additions (tolerated). Once the ticker
    exists the same files register as modifications, which used to fail the user's
    upgrade outward for the harness's own background process.
    """
    home = tmp_path / "home"
    (home / "cron").mkdir(parents=True)
    (home / "profiles" / "p" / "cron").mkdir(parents=True)
    (home / "cron" / "ticker_heartbeat").write_text("100\n", encoding="utf-8")
    (home / "profiles" / "p" / "cron" / "ticker_last_success").write_text("100\n", encoding="utf-8")
    (home / "cron" / "jobs.json").write_text('{"jobs": []}\n', encoding="utf-8")
    snap = vus.snapshot_home(str(home))

    (home / "cron" / "ticker_heartbeat").write_text("200\n", encoding="utf-8")
    (home / "profiles" / "p" / "cron" / "ticker_last_success").write_text("200\n", encoding="utf-8")
    (home / "cron" / "jobs.json").write_text('{"jobs": [1]}\n', encoding="utf-8")
    report = vus.verify_home(str(home), snap)

    assert set(report["modified"]) == {"cron/jobs.json"}
    assert report["tolerated_modified"] == [
        "cron/ticker_heartbeat", "profiles/p/cron/ticker_last_success"]
    # The user's own cron DEFINITIONS are still state that must not move.
    assert report["ok"] is False


def test_a_lock_file_is_a_sentinel_not_user_content(tmp_path):
    """A live process's lock file is never user state and is never read.

    Regression for the Windows install/update E2E: the gateway's cron ticker
    holds a byte-range lock on ``cron/.tick.lock``, so hashing it raised
    ``PermissionError`` and failed the upgrade for the harness's own ticker.
    """
    home = tmp_path / "home"
    (home / "cron").mkdir(parents=True)
    lock = home / "cron" / ".tick.lock"
    lock.write_text("", encoding="utf-8")
    snap = vus.snapshot_home(str(home))
    assert snap["entries"]["cron/.tick.lock"] == {"kind": "lock"}

    lock.write_text("held", encoding="utf-8")
    assert vus.verify_home(str(home), snap)["ok"] is True


@pytest.mark.platforms("windows")
def test_snapshot_survives_a_byte_range_lock_held_by_another_handle(tmp_path):
    import msvcrt

    home = tmp_path / "home"
    (home / "cron").mkdir(parents=True)
    with open(home / "cron" / ".tick.lock", "w", encoding="utf-8") as holder:
        msvcrt.locking(holder.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            snap = vus.snapshot_home(str(home))
        finally:
            msvcrt.locking(holder.fileno(), msvcrt.LK_UNLCK, 1)
    assert snap["entries"]["cron/.tick.lock"] == {"kind": "lock"}


@pytest.mark.platforms("posix")
@pytest.mark.skipif(os.geteuid() == 0 if hasattr(os, "geteuid") else False,
                    reason="root reads a mode-000 file")
def test_an_unreadable_user_file_fails_the_scan_naming_the_path(tmp_path):
    """Skipping lock files must not hide a user file the verifier cannot read."""
    home = tmp_path / "home"
    (home / "memories").mkdir(parents=True)
    note = home / "memories" / "note.md"
    note.write_text("remember\n", encoding="utf-8")
    note.chmod(0)
    try:
        with pytest.raises(vus.ScanError, match="note.md") as caught:
            vus.snapshot_home(str(home))
    finally:
        note.chmod(0o600)
    assert isinstance(caught.value.__cause__, PermissionError)


def test_a_dotenv_changed_only_in_comments_is_reported_as_such(tmp_path):
    """The per-key digests ignore comments, order and blanks by design.

    So a .env rewritten only in those parts reports as modified with no `variables`
    line -- the real "0 deleted, 1 modified" with nothing named. The report must say
    that explicitly, and still carry no values.
    """
    home = tmp_path / "home"
    home.mkdir()
    (home / ".env").write_text("# one\nOPENAI_BASE_URL=http://127.0.0.1:9000/v1\n", encoding="utf-8")
    snap = vus.snapshot_home(str(home))

    (home / ".env").write_text("# one\n# two\nOPENAI_BASE_URL=http://127.0.0.1:9000/v1\n", encoding="utf-8")
    report = vus.verify_home(str(home), snap)

    assert set(report["modified"]) == {".env"}
    assert report["modified"][".env"]["key_diff"]["keys_changed"] == []
    rendered = vus._render(report)
    assert "no key differs" in rendered
    assert "http://127.0.0.1:9000/v1" not in rendered


def test_sqlite_sidecars_may_vanish_but_the_database_may_not(tmp_path):
    """A WAL/shm pair exists only while a connection is open.

    A snapshot taken with one live sees them; they vanish when it closes, and the
    report then reads as the upgrade DELETING user state (seen live on
    cron/executions.db-shm and -wal). The database itself must still fail if lost.
    """
    home = tmp_path / "home"
    (home / "cron").mkdir(parents=True)
    for name in ("executions.db", "executions.db-wal", "executions.db-shm"):
        (home / "cron" / name).write_text(f"{name}\n", encoding="utf-8")
    snap = vus.snapshot_home(str(home))

    os.remove(home / "cron" / "executions.db-wal")
    os.remove(home / "cron" / "executions.db-shm")
    report = vus.verify_home(str(home), snap)
    assert report["deleted"] == []
    assert report["tolerated_deleted"] == ["cron/executions.db-shm", "cron/executions.db-wal"]
    assert report["ok"] is True

    os.remove(home / "cron" / "executions.db")
    report = vus.verify_home(str(home), snap)
    assert report["deleted"] == ["cron/executions.db"]
    assert report["ok"] is False


def test_a_sidecar_vanishing_mid_walk_is_not_a_scan_crash(tmp_path, monkeypatch):
    """listdir sees a -journal, the gateway closes its connection, the digest open fails.

    Only a volatile sidecar may vanish that way; any other file vanishing still raises.
    """
    home = tmp_path / "home"
    (home / "cron").mkdir(parents=True)
    for name in ("executions.db-journal", "jobs.json"):
        (home / "cron" / name).write_text("x\n", encoding="utf-8")
    real = vus._entry_record
    gone = {"executions.db-journal"}

    def racing(abs_path):
        if os.path.basename(abs_path) in gone:
            raise FileNotFoundError(abs_path)
        return real(abs_path)

    monkeypatch.setattr(vus, "_entry_record", racing)
    snap = vus.snapshot_home(str(home))
    assert "cron/jobs.json" in snap["entries"]
    # Never opened at all: recorded by kind, so the digest race cannot happen.
    assert snap["entries"]["cron/executions.db-journal"] == {"kind": "file"}

    gone.add("jobs.json")
    with pytest.raises(FileNotFoundError):
        vus.snapshot_home(str(home))


@pytest.mark.parametrize(("name", "tolerated"), [("executions.db-journal", True), ("jobs.json", False)])
def test_a_file_vanishing_before_the_walk_stats_it(tmp_path, monkeypatch, name, tolerated):
    """The gateway closes its connection between the walk's listdir and its first lstat."""
    home = _home(tmp_path)
    gone = home / "cron" / name
    gone.parent.mkdir(exist_ok=True)
    gone.write_text("x")
    real = os.listdir

    def listdir(path):
        names = real(path)
        if Path(path) == gone.parent:
            gone.unlink(missing_ok=True)
        return names

    monkeypatch.setattr(os, "listdir", listdir)
    if tolerated:
        assert f"cron/{name}" not in _snapshot(home)["entries"]
    else:
        with pytest.raises(FileNotFoundError):
            _snapshot(home)


def test_a_held_lock_file_is_recorded_without_reading_it(tmp_path, monkeypatch):
    """Windows: a gateway's msvcrt-held gateway.lock raises Errno 13 on read (live on the leg)."""
    home = tmp_path / "home"
    (home / "profiles" / "p").mkdir(parents=True)
    (home / "profiles" / "p" / "gateway.lock").write_text("1", encoding="utf-8")
    real = vus._sha256_file

    def locked(path):
        if path.endswith(".lock"):
            raise PermissionError(13, "Permission denied", path)
        return real(path)

    monkeypatch.setattr(vus, "_sha256_file", locked)
    snap = vus.snapshot_home(str(home))
    assert snap["entries"]["profiles/p/gateway.lock"] == {"kind": "lock"}
    os.remove(home / "profiles" / "p" / "gateway.lock")
    report = vus.verify_home(str(home), snap)
    assert report["ok"] is True and report["tolerated_deleted"] == ["profiles/p/gateway.lock"]


def test_the_running_gateways_state_record_may_change_but_not_vanish(tmp_path):
    """The update restarts the gateway, so gateway_state.json's pid/start_time must move."""
    home = tmp_path / "home"
    home.mkdir()
    (home / "gateway_state.json").write_text('{"pid": 1}', encoding="utf-8")
    snap = vus.snapshot_home(str(home))
    (home / "gateway_state.json").write_text('{"pid": 2}', encoding="utf-8")
    assert vus.verify_home(str(home), snap)["ok"] is True
    os.remove(home / "gateway_state.json")
    report = vus.verify_home(str(home), snap)
    assert report["deleted"] == ["gateway_state.json"] and report["ok"] is False


def test_any_sqlite_database_is_judged_by_rows_not_bytes(tmp_path):
    """Live SQLite files churn bytes constantly; their contract is the rows.

    state.db was already handled that way; cron/executions.db was not, so a run
    writing rows mid-window would have failed the leg as a byte modification.
    """
    home = tmp_path / "home"
    (home / "cron").mkdir(parents=True)
    db = home / "cron" / "executions.db"
    with sqlite3.connect(db) as conn:
        # A table the verifier actually counts (COUNTED_TABLES), not an arbitrary one.
        conn.execute("create table cron_jobs (id integer primary key, at text)")
        conn.execute("insert into cron_jobs (at) values ('one')")
    snap = vus.snapshot_home(str(home))

    with sqlite3.connect(db) as conn:          # rows added: bytes move, contract holds
        conn.execute("insert into cron_jobs (at) values ('two')")
    report = vus.verify_home(str(home), snap)
    assert report["modified"] == {}
    assert report["rows_shrank"] == []
    assert report["ok"] is True

    with sqlite3.connect(db) as conn:          # rows lost: still fatal
        conn.execute("delete from cron_jobs")
    report = vus.verify_home(str(home), snap)
    assert report["rows_shrank"] == ["cron/executions.db"]
    assert report["ok"] is False


# --- retired provider vars ---------------------------------------------------

def test_retired_env_vars_come_from_the_migration_source(tmp_path):
    """The set is read from hermes_cli/config_migrations.py, not invented here.

    The 12 -> 13 migration clears LLM_MODEL/OPENAI_MODEL: the old setup wizard
    wrote them and nothing reads them now. A verifier carrying its own copy of
    that list would silently stop following the tree the moment it changes.
    """
    assert vus.retired_env_vars() == {"LLM_MODEL", "OPENAI_MODEL"}
    # Unreadable or unparseable source retires nothing, so every .env change
    # stays fatal rather than quietly becoming tolerated.
    assert vus.retired_env_vars(tmp_path / "absent.py") == frozenset()
    broken = tmp_path / "broken.py"
    broken.write_text("def (:\n", encoding="utf-8")
    assert vus.retired_env_vars(broken) == frozenset()


def test_a_retired_var_the_upgrade_empties_is_tolerated_and_named(tmp_path):
    """An old release's .env holds LLM_MODEL; the migration empties it.

    This verifier exists to catch an upgrade taking the user's state away. A key
    the tree itself retires is not that, so it is reported -- by name, never by
    value -- instead of failing the leg.
    """
    home = tmp_path / "home"
    home.mkdir()
    (home / ".env").write_text(
        "LLM_MODEL=anthropic/claude-opus-4.6\nOPENROUTER_API_KEY=secret-value\n",
        encoding="utf-8",
    )
    snap = vus.snapshot_home(str(home))
    # Exactly the migration's write: same key, cleared value.
    (home / ".env").write_text(
        "LLM_MODEL=\nOPENROUTER_API_KEY=secret-value\n", encoding="utf-8"
    )

    report = vus.verify_home(str(home), snap)

    assert report["ok"] is True, vus._render(report)
    assert report["retired_env_cleared"] == {".env": ["LLM_MODEL"]}
    rendered = vus._render(report)
    assert "tolerated (retired var cleared: LLM_MODEL) .env" in rendered
    assert "secret-value" not in rendered
    assert "claude-opus" not in rendered


def test_a_live_key_cleared_by_an_upgrade_still_fails(tmp_path):
    """The exception is retired keys only -- emptying a real key is still loss."""
    home = tmp_path / "home"
    home.mkdir()
    (home / ".env").write_text("OPENROUTER_API_KEY=secret-value\n", encoding="utf-8")
    snap = vus.snapshot_home(str(home))
    (home / ".env").write_text("OPENROUTER_API_KEY=\n", encoding="utf-8")

    report = vus.verify_home(str(home), snap)

    assert report["ok"] is False
    assert report["modified"][".env"]["key_diff"]["keys_changed"] == ["OPENROUTER_API_KEY"]


def test_a_retired_var_removed_outright_still_fails(tmp_path):
    """Clearing a retired key is the migration; deleting the line is not it."""
    home = tmp_path / "home"
    home.mkdir()
    (home / ".env").write_text("LLM_MODEL=anthropic/claude-opus-4.6\n", encoding="utf-8")
    snap = vus.snapshot_home(str(home))
    (home / ".env").write_text("", encoding="utf-8")

    report = vus.verify_home(str(home), snap)

    assert report["ok"] is False
    assert report["modified"][".env"]["key_diff"]["keys_removed"] == ["LLM_MODEL"]


# --- rotating config.yaml.good backups --------------------------------------

def _write_good_backup(base_dir, stamp, body="model: a\n"):
    path = os.path.join(base_dir, "backups", "config", f"config.yaml.good.{stamp}")
    _write(path, body)
    return path


@pytest.mark.parametrize(("name", "tolerated"), [("config.yaml.good.20260101-000000", True), ("notes.txt", False)])
def test_only_a_rotated_backup_may_vanish_before_its_digest(tmp_path, monkeypatch, name, tolerated):
    """The gateway's rotation drops the oldest backup between the walk's stat and its read."""
    home = _home(tmp_path)
    gone = home / "profiles" / "work" / "backups" / "config" / name
    _write(str(gone), "model: a\n")
    real = vus._sha256_file

    def racing(path):
        if Path(path) == gone:
            gone.unlink()
        return real(path)

    monkeypatch.setattr(vus, "_sha256_file", racing)
    if tolerated:
        assert f"profiles/work/backups/config/{name}" not in _snapshot(home)["entries"]
    else:
        with pytest.raises(vus.ScanError):
            _snapshot(home)


@pytest.mark.parametrize("name", ["work", "profiles"])
@pytest.mark.parametrize("external", [False, True], ids=["home-profiles", "profiles-dir"])
def test_real_config_backup_rotation_is_tolerated_and_named(tmp_path, monkeypatch, external, name):
    from hermes_cli.config_backups import DEFAULT_KEEP, backup_config

    home = _home(tmp_path)
    profiles_dir = str(tmp_path / "ext-profiles") if external else None
    profile_dir = tmp_path / ("ext-profiles" if external else "home/profiles") / name
    profile_dir.mkdir(parents=True, exist_ok=True)
    cfg = profile_dir / "config.yaml"
    stamps = iter(f"20261207-21120{i}" for i in range(1, DEFAULT_KEEP + 3))
    monkeypatch.setattr("hermes_cli.config_backups.time.strftime", lambda _fmt: next(stamps))

    cfg.write_text("step: 1\n", encoding="utf-8")
    first = backup_config(cfg, "good")
    cfg.write_text("step: 2\n", encoding="utf-8")
    backup_config(cfg, "good")
    assert first is not None

    snap = vus.snapshot_home(str(home), profiles_dir)
    if profiles_dir:
        snap["_profiles_dir"] = profiles_dir

    for step in range(3, DEFAULT_KEEP + 2):
        cfg.write_text(f"step: {step}\n", encoding="utf-8")
        backup_config(cfg, "good")
    assert not first.exists()

    report = vus.verify_home(str(home), snap)
    rotated_rel = f"profiles/{name}/backups/config/{first.name}"
    assert report["ok"] is True, vus._render(report)
    assert report["deleted"] == []
    assert rotated_rel in report["tolerated_deleted"]
    assert report["rotated_config_backups"] == [rotated_rel]
    assert f"tolerated (config backup rotation) {rotated_rel}" in vus._render(report)


def test_deleting_all_good_config_backups_fails(tmp_path):
    home = _home(tmp_path)
    profile = home / "profiles" / "work"
    first = _write_good_backup(str(profile), "20261207-211201")
    second = _write_good_backup(str(profile), "20261207-211202")
    snap = vus.snapshot_home(str(home))

    os.remove(first)
    os.remove(second)

    report = vus.verify_home(str(home), snap)
    assert report["ok"] is False
    assert sorted(report["deleted"]) == [
        "profiles/work/backups/config/config.yaml.good.20261207-211201",
        "profiles/work/backups/config/config.yaml.good.20261207-211202",
    ]


def test_pruning_good_backups_below_retention_cap_fails(tmp_path):
    home = _home(tmp_path)
    profile = home / "profiles" / "work"
    paths = [_write_good_backup(str(profile), f"20261207-21120{i}", f"v: {i}\n") for i in range(1, 6)]
    snap = vus.snapshot_home(str(home))

    for old in paths[:4]:
        os.remove(old)
    _write_good_backup(str(profile), "20261207-211206", "v: 6\n")

    report = vus.verify_home(str(home), snap)
    assert report["ok"] is False
    assert len(report["deleted"]) == 4


def test_snapshot_between_backup_publish_and_prune_tolerates_the_owed_rotation(tmp_path, monkeypatch):
    """rc.2-v1.0.4 macOS hermes-desktop-app-update (HEAD -> NEXT): the snapshot walked the profile
    while a live process's backup_config had published its new copy but not yet pruned the oldest,
    so the snapshot held keep+1 copies and the verify saw 1 deleted, 0 added. Nothing the product
    keeps (the newest DEFAULT_KEEP) was lost."""
    import hermes_cli.config as hcfg
    from hermes_cli.config_backups import DEFAULT_KEEP, backup_config

    home = _home(tmp_path)
    cfg = home / "profiles" / "work" / "config.yaml"
    stamps = iter(f"20261213-1447{i:02d}" for i in range(40, 40 + DEFAULT_KEEP + 1))
    monkeypatch.setattr("hermes_cli.config_backups.time.strftime", lambda _fmt: next(stamps))
    written = []
    for step in range(DEFAULT_KEEP):
        cfg.write_text(f"step: {step}\n", encoding="utf-8")
        written.append(backup_config(cfg, "good"))
    first = written[0]
    assert first is not None and None not in written and first.exists()

    taken: dict = {}
    real_secure = hcfg._secure_file

    def snapshot_mid_call(path):  # runs after copy2 published the copy, before _prune_backups
        real_secure(path)
        taken.setdefault("snap", vus.snapshot_home(str(home)))

    monkeypatch.setattr(hcfg, "_secure_file", snapshot_mid_call)
    cfg.write_text("step: final\n", encoding="utf-8")
    assert backup_config(cfg, "good") is not None
    assert not first.exists()

    report = vus.verify_home(str(home), taken["snap"])
    rel = f"profiles/work/backups/config/{first.name}"
    assert report["ok"] is True, vus._render(report)
    assert report["added"] == []
    assert report["rotated_config_backups"] == [rel]


def test_deleting_good_backup_at_the_cap_without_new_backup_fails(tmp_path):
    home = _home(tmp_path)
    profile = home / "profiles" / "work"
    paths = [_write_good_backup(str(profile), f"20261207-21120{i}", f"v: {i}\n") for i in range(1, 6)]
    snap = vus.snapshot_home(str(home))

    os.remove(paths[0])

    report = vus.verify_home(str(home), snap)
    assert report["ok"] is False
    assert report["deleted"] == ["profiles/work/backups/config/config.yaml.good.20261207-211201"]


def test_over_cap_snapshot_still_fails_deleting_a_kept_backup(tmp_path):
    home = _home(tmp_path)
    profile = home / "profiles" / "work"
    paths = [_write_good_backup(str(profile), f"20261207-21120{i}", f"v: {i}\n") for i in range(1, 7)]
    snap = vus.snapshot_home(str(home))

    os.remove(paths[0])
    os.remove(paths[1])  # second-oldest is one of the newest DEFAULT_KEEP at snapshot time

    report = vus.verify_home(str(home), snap)
    assert report["ok"] is False
    assert report["deleted"] == ["profiles/work/backups/config/config.yaml.good.20261207-211201",
                                 "profiles/work/backups/config/config.yaml.good.20261207-211202"]


def test_over_cap_snapshot_deleting_oldest_without_new_backup_is_owed_rotation(tmp_path):
    home = _home(tmp_path)
    profile = home / "profiles" / "work"
    paths = [_write_good_backup(str(profile), f"20261207-21120{i}", f"v: {i}\n") for i in range(1, 7)]
    snap = vus.snapshot_home(str(home))

    os.remove(paths[0])

    report = vus.verify_home(str(home), snap)
    assert report["ok"] is True, vus._render(report)
    assert report["rotated_config_backups"] == [
        "profiles/work/backups/config/config.yaml.good.20261207-211201"]


def _spared_large_good_backup(home, monkeypatch, stamp_prefix):
    """A real shrink clobber: one large copy, then DEFAULT_KEEP small ones. _prune_backups spares
    the large copy past the cap, so the dir holds DEFAULT_KEEP + 1 copies at rest."""
    from hermes_cli.config_backups import DEFAULT_KEEP, backup_config

    cfg = home / "profiles" / "work" / "config.yaml"
    stamps = iter(f"{stamp_prefix}{i:02d}" for i in range(10, 99))
    monkeypatch.setattr("hermes_cli.config_backups.time.strftime", lambda _fmt: next(stamps))
    cfg.write_text("model: a\n" + "# pad\n" * 600, encoding="utf-8")
    large = backup_config(cfg, "good")
    for step in range(DEFAULT_KEEP):
        cfg.write_text(f"step: {step}\n", encoding="utf-8")
        assert backup_config(cfg, "good") is not None
    assert large is not None and large.exists()
    assert len(list(large.parent.iterdir())) == DEFAULT_KEEP + 1
    return cfg, large


def test_deleting_the_spared_large_good_backup_without_new_backup_fails(tmp_path, monkeypatch):
    """Over the cap at rest is not an unfinished prune: the product keeps that older large copy
    on purpose (the last full-size config), so its loss must fail."""
    home = _home(tmp_path)
    _cfg, large = _spared_large_good_backup(home, monkeypatch, "20261213-1500")
    snap = vus.snapshot_home(str(home))

    os.remove(large)

    report = vus.verify_home(str(home), snap)
    assert report["ok"] is False
    assert report["deleted"] == [f"profiles/work/backups/config/{large.name}"]
    assert report["rotated_config_backups"] == []


def test_snapshot_mid_backup_tolerates_the_spared_copy_the_prune_then_drops(tmp_path, monkeypatch):
    """A new large copy lifts the spare threshold, so the real prune drops the spared copy too;
    a snapshot taken between its publish and prune sees both deletions as owed."""
    import hermes_cli.config as hcfg
    from hermes_cli.config_backups import backup_config

    home = _home(tmp_path)
    cfg, large = _spared_large_good_backup(home, monkeypatch, "20261213-1510")
    oldest_small = min(p for p in large.parent.iterdir() if p != large)
    taken: dict = {}
    real_secure = hcfg._secure_file

    def snapshot_mid_call(path):  # runs after copy2 published the copy, before _prune_backups
        real_secure(path)
        taken.setdefault("snap", vus.snapshot_home(str(home)))

    monkeypatch.setattr(hcfg, "_secure_file", snapshot_mid_call)
    cfg.write_text("model: b\n" + "# pad\n" * 600, encoding="utf-8")
    assert backup_config(cfg, "good") is not None
    assert not large.exists() and not oldest_small.exists()

    report = vus.verify_home(str(home), taken["snap"])
    assert report["ok"] is True, vus._render(report)
    assert sorted(report["rotated_config_backups"]) == sorted(
        f"profiles/work/backups/config/{p.name}" for p in (large, oldest_small))


def test_over_cap_snapshot_owes_a_bigger_copy_below_the_large_backup_floor(tmp_path):
    """The prune spares only copies of at least _LARGE_BACKUP_MIN_BYTES; a merely bigger one
    past the cap is still rotated out."""
    home = _home(tmp_path)
    profile = home / "profiles" / "work"
    oldest = _write_good_backup(str(profile), "20261207-211201", "v: 1\n" + "#" * 100 + "\n")
    for i in range(2, 7):
        _write_good_backup(str(profile), f"20261207-21120{i}", f"v: {i}\n")
    snap = vus.snapshot_home(str(home))

    os.remove(oldest)

    report = vus.verify_home(str(home), snap)
    assert report["ok"] is True, vus._render(report)
    assert report["rotated_config_backups"] == [
        "profiles/work/backups/config/config.yaml.good.20261207-211201"]


@pytest.mark.parametrize("snapshot_at", ["before", "mid-call"])
def test_small_backup_rotating_past_a_spared_copy_is_tolerated(tmp_path, monkeypatch, snapshot_at):
    """A small new copy keeps the spared large copy and rotates the oldest small one out, so an
    older copy survives the rotation; the snapshot may be taken before the call or inside it."""
    import hermes_cli.config as hcfg
    from hermes_cli.config_backups import backup_config

    home = _home(tmp_path)
    cfg, large = _spared_large_good_backup(home, monkeypatch, "20261213-1520")
    oldest_small = min(p for p in large.parent.iterdir() if p != large)
    taken: dict = {}
    if snapshot_at == "before":
        taken["snap"] = vus.snapshot_home(str(home))
    else:
        real_secure = hcfg._secure_file

        def snapshot_mid_call(path):  # runs after copy2 published the copy, before _prune_backups
            real_secure(path)
            taken.setdefault("snap", vus.snapshot_home(str(home)))

        monkeypatch.setattr(hcfg, "_secure_file", snapshot_mid_call)
    cfg.write_text("step: final\n", encoding="utf-8")
    assert backup_config(cfg, "good") is not None
    assert large.exists() and not oldest_small.exists()

    report = vus.verify_home(str(home), taken["snap"])
    assert report["ok"] is True, vus._render(report)
    assert report["rotated_config_backups"] == [f"profiles/work/backups/config/{oldest_small.name}"]


def test_deleting_the_spared_copy_alongside_a_real_rotation_fails(tmp_path, monkeypatch):
    """A new copy proves one rotation, not the loss of the copy that rotation keeps; a dir with
    a loss in it tolerates none of its deletions."""
    from hermes_cli.config_backups import backup_config

    home = _home(tmp_path)
    cfg, large = _spared_large_good_backup(home, monkeypatch, "20261213-1530")
    oldest_small = min(p for p in large.parent.iterdir() if p != large)
    snap = vus.snapshot_home(str(home))
    cfg.write_text("step: final\n", encoding="utf-8")
    assert backup_config(cfg, "good") is not None
    assert large.exists() and not oldest_small.exists()

    os.remove(large)

    report = vus.verify_home(str(home), snap)
    assert report["ok"] is False
    assert report["rotated_config_backups"] == []
    assert report["deleted"] == sorted(
        f"profiles/work/backups/config/{p.name}" for p in (large, oldest_small))


_BACKUP_PADS = st.sampled_from([0, 40, 600, 1100, 2500, 6000])


def _saved_good_backups(home, sizes, start):
    """Real backup_config saves of configs padded to *sizes*, stamped from *start* up."""
    from hermes_cli.config_backups import backup_config

    cfg = home / "profiles" / "work" / "config.yaml"
    saved = []
    for offset, pad in enumerate(sizes):
        cfg.write_text(f"step: {start + offset}\n" + "#" * pad + "\n", encoding="utf-8")
        saved.append(backup_config(cfg, "good"))
        assert saved[-1] is not None
    return saved


@pytest.mark.parametrize(("snapshot_sizes", "added_sizes", "lose", "ok"), [
    # The first save's prune drops the 3000 copy (2000 is kept); the second spares 2000. Losing
    # 2000 is a real loss, even though a replay that forgot the dropped 3000 would spare it.
    ([3000, 2000, 40, 40, 40], [40, 40], 1, False),
    # 2000 disqualifies the 3000 spare, then becomes the spare itself once it goes stale: a
    # replay that took the saves newest-first would keep 3000 competing and fail this rotation.
    ([3000, 40, 40, 40, 40, 40], [2000, 40, 40, 40, 40, 40], None, True),
])
def test_replay_follows_the_spare_across_successive_saves(tmp_path, monkeypatch, snapshot_sizes,
                                                          added_sizes, lose, ok):
    """*lose* indexes the snapshot's saves: that copy is deleted after the product's prunes."""
    home = _home(tmp_path)
    stamps = iter(f"20261214-13{i:04d}" for i in range(100))
    monkeypatch.setattr("hermes_cli.config_backups.time.strftime", lambda _fmt: next(stamps))
    before = _saved_good_backups(home, snapshot_sizes, 0)
    snap = vus.snapshot_home(str(home))
    _saved_good_backups(home, added_sizes, len(snapshot_sizes))
    if lose is not None:
        assert before[lose].exists()
        os.remove(before[lose])

    report = vus.verify_home(str(home), snap)
    assert report["ok"] is ok, vus._render(report)


@settings(max_examples=60)
@given(earlier=st.lists(_BACKUP_PADS, min_size=1, max_size=9),
       during=st.lists(_BACKUP_PADS, min_size=1, max_size=3),
       mid_call=st.booleans(), extra_loss=st.integers(min_value=0, max_value=7))
def test_real_backup_rotations_pass_and_any_further_loss_fails(earlier, during, mid_call,
                                                                extra_loss):
    """Differential against the real backup_config: whatever sizes its copies have, the
    rotations of the saves after the snapshot (taken before them, or inside the first) pass,
    and deleting any snapshot copy the product kept fails."""
    import hermes_cli.config as hcfg
    from hermes_cli.config_backups import backup_config

    with tempfile.TemporaryDirectory() as tmp:
        home = _home(Path(tmp))
        cfg = home / "profiles" / "work" / "config.yaml"
        stamps = iter(f"20261214-12{i:04d}" for i in range(100))
        taken: dict = {}
        real_secure = hcfg._secure_file

        def secure(path):
            real_secure(path)
            if taken.get("armed"):
                taken.setdefault("snap", vus.snapshot_home(str(home)))

        with mock.patch("hermes_cli.config_backups.time.strftime", lambda _fmt: next(stamps)), \
                mock.patch.object(hcfg, "_secure_file", secure):
            for step, pad in enumerate([*earlier, None, *during]):
                if pad is None:
                    if mid_call:
                        taken["armed"] = True
                    else:
                        taken["snap"] = vus.snapshot_home(str(home))
                    continue
                cfg.write_text(f"step: {step}\n" + "#" * pad + "\n", encoding="utf-8")
                assert backup_config(cfg, "good") is not None

        report = vus.verify_home(str(home), taken["snap"])
        assert report["ok"] is True, vus._render(report)

        backups = home / "profiles" / "work" / "backups" / "config"
        held = sorted(p for p in backups.iterdir()
                      if f"profiles/work/backups/config/{p.name}" in taken["snap"]["entries"])
        if held:
            os.remove(held[extra_loss % len(held)])
            assert vus.verify_home(str(home), taken["snap"])["ok"] is False


def test_deleting_newer_good_backup_out_of_order_fails(tmp_path):
    home = _home(tmp_path)
    profile = home / "profiles" / "work"
    paths = [_write_good_backup(str(profile), f"20261207-21120{i}", f"v: {i}\n") for i in range(1, 6)]
    snap = vus.snapshot_home(str(home))

    os.remove(paths[3])
    _write_good_backup(str(profile), "20261207-211206", "v: 6\n")

    report = vus.verify_home(str(home), snap)
    assert report["ok"] is False
    assert report["deleted"] == ["profiles/work/backups/config/config.yaml.good.20261207-211204"]


def test_replacing_good_backups_with_empty_files_fails(tmp_path):
    home = _home(tmp_path)
    profile = home / "profiles" / "work"
    first = _write_good_backup(str(profile), "20261207-211201", "v: 1\n")
    snap = vus.snapshot_home(str(home))

    os.remove(first)
    for i in range(2, 7):
        _write_good_backup(str(profile), f"20261207-21120{i}", "")

    report = vus.verify_home(str(home), snap)
    assert report["ok"] is False
    assert report["deleted"] == ["profiles/work/backups/config/config.yaml.good.20261207-211201"]


def test_rotation_in_another_profile_does_not_excuse_deletion(tmp_path):
    home = _home(tmp_path)
    work = home / "profiles" / "work"
    other = home / "profiles" / "other"
    other.mkdir(parents=True)
    first = _write_good_backup(str(work), "20261207-211201", "v: 1\n")
    snap = vus.snapshot_home(str(home))

    os.remove(first)
    for i in range(2, 7):
        _write_good_backup(str(other), f"20261207-21120{i}", f"v: {i}\n")

    report = vus.verify_home(str(home), snap)
    assert report["ok"] is False
    assert report["deleted"] == ["profiles/work/backups/config/config.yaml.good.20261207-211201"]


def test_modifying_good_backup_and_deleting_other_backups_still_fail(tmp_path):
    home = _home(tmp_path)
    profile = home / "profiles" / "work"
    kept = _write_good_backup(str(profile), "20261207-211202", "v: 2\n")
    user_copy = str(profile / "backups" / "config" / "config.yaml.bak-my-note")
    pre_setup = str(profile / "backups" / "config" / "config.yaml.pre-setup.20261207-211201")
    user_zip = str(profile / "backups" / "manual.zip")
    nested = str(profile / "notes" / "backups" / "config" / "config.yaml.good.20261207-211201")
    _write(user_copy, "hand copy\n")
    _write(pre_setup, "pre-setup\n")
    _write(user_zip, "zip\n")
    _write(nested, "nested user note\n")
    snap = vus.snapshot_home(str(home))

    for i in range(3, 8):
        _write_good_backup(str(profile), f"20261207-21120{i}", f"v: {i}\n")
    _write(kept, "tampered\n")
    os.remove(user_copy)
    os.remove(pre_setup)
    os.remove(user_zip)
    os.remove(nested)

    report = vus.verify_home(str(home), snap)
    assert report["ok"] is False
    assert "profiles/work/backups/config/config.yaml.good.20261207-211202" in report["modified"]
    assert sorted(report["deleted"]) == [
        "profiles/work/backups/config/config.yaml.bak-my-note",
        "profiles/work/backups/config/config.yaml.pre-setup.20261207-211201",
        "profiles/work/backups/manual.zip",
        "profiles/work/notes/backups/config/config.yaml.good.20261207-211201",
    ]


@pytest.mark.platforms("posix")
def test_deleting_symlink_named_like_good_backup_fails(tmp_path):
    home = _home(tmp_path)
    profile = home / "profiles" / "work"
    target = tmp_path / "external.yaml"
    target.write_text("external: 1\n", encoding="utf-8")
    backups_cfg = profile / "backups" / "config"
    backups_cfg.mkdir(parents=True, exist_ok=True)
    link = backups_cfg / "config.yaml.good.20261207-211201"
    link.symlink_to(target)
    snap = vus.snapshot_home(str(home))

    link.unlink()
    for i in range(2, 7):
        _write_good_backup(str(profile), f"20261207-21120{i}", f"v: {i}\n")

    report = vus.verify_home(str(home), snap)
    assert report["ok"] is False
    assert report["deleted"] == ["profiles/work/backups/config/config.yaml.good.20261207-211201"]


@pytest.mark.platforms("posix")
def test_replacing_good_backup_with_symlinks_fails(tmp_path):
    home = _home(tmp_path)
    profile = home / "profiles" / "work"
    target = tmp_path / "external.yaml"
    target.write_text("external: 1\n", encoding="utf-8")
    first = _write_good_backup(str(profile), "20261207-211201", "v: 1\n")
    snap = vus.snapshot_home(str(home))

    os.remove(first)
    backups_cfg = profile / "backups" / "config"
    for i in range(2, 7):
        (backups_cfg / f"config.yaml.good.20261207-21120{i}").symlink_to(target)

    report = vus.verify_home(str(home), snap)
    assert report["ok"] is False
    assert report["deleted"] == ["profiles/work/backups/config/config.yaml.good.20261207-211201"]


def test_config_backup_keep_comes_from_source_and_fails_closed(tmp_path, monkeypatch):
    from hermes_cli.config_backups import DEFAULT_KEEP

    assert vus.config_backup_keep() == DEFAULT_KEEP
    assert vus.config_backup_keep(tmp_path / "absent.py") is None
    broken = tmp_path / "broken.py"
    broken.write_text("def (:\n", encoding="utf-8")
    assert vus.config_backup_keep(broken) is None
    bool_cap = tmp_path / "bool_cap.py"
    bool_cap.write_text("DEFAULT_KEEP = True\n", encoding="utf-8")
    assert vus.config_backup_keep(bool_cap) is None

    home = _home(tmp_path)
    profile = home / "profiles" / "work"
    first = _write_good_backup(str(profile), "20261207-211201", "v: 1\n")
    snap = vus.snapshot_home(str(home))
    os.remove(first)
    for i in range(2, DEFAULT_KEEP + 2):
        _write_good_backup(str(profile), f"20261207-21120{i}", f"v: {i}\n")

    monkeypatch.setattr(vus, "CONFIG_BACKUPS_SOURCE", tmp_path / "absent.py")
    report = vus.verify_home(str(home), snap)
    assert report["ok"] is False
    assert report["deleted"] == ["profiles/work/backups/config/config.yaml.good.20261207-211201"]


def test_multiple_rotated_good_backups_and_sidecar_render_with_distinct_reasons(tmp_path):
    from hermes_cli.config_backups import DEFAULT_KEEP

    home = _home(tmp_path)
    profile = home / "profiles" / "work"
    first = _write_good_backup(str(profile), "20261207-211201", "v: 1\n")
    second = _write_good_backup(str(profile), "20261207-211202", "v: 2\n")
    wal = home / "cron" / "executions.db-wal"
    wal.write_text("wal\n", encoding="utf-8")
    snap = vus.snapshot_home(str(home))

    os.remove(first)
    os.remove(second)
    wal.unlink()
    for i in range(3, DEFAULT_KEEP + 3):
        _write_good_backup(str(profile), f"20261207-21120{i}", f"v: {i}\n")

    report = vus.verify_home(str(home), snap)
    assert report["ok"] is True, vus._render(report)
    expected_rotated = [
        "profiles/work/backups/config/config.yaml.good.20261207-211201",
        "profiles/work/backups/config/config.yaml.good.20261207-211202",
    ]
    assert report["rotated_config_backups"] == expected_rotated
    rendered = vus._render(report)
    for rel in expected_rotated:
        assert f"tolerated (config backup rotation) {rel}" in rendered
    assert "tolerated (sidecar or lock) cron/executions.db-wal" in rendered


def _install_in_flight(monkeypatch, profile_home):
    """A half-written config backup under *profile_home* whose install finishes only once the
    verifier has seen its marker: returns (backup, started writer). The writer gives up after
    10s, so a verifier that never looks for markers snapshots the half-written file."""
    backups = profile_home / "backups" / "config"
    backups.mkdir(parents=True, exist_ok=True)
    (profile_home / "cache").mkdir(exist_ok=True)
    marker = profile_home / "cache" / "default-plugins.installing-demo-connector"
    marker.write_text("", encoding="utf-8")
    backup = backups / "config.yaml.good.20261211-104327"
    backup.write_text("timezone: ", encoding="utf-8")
    seen = threading.Event()
    real = vus.in_flight_installs

    def watched(*args, **kwargs):
        markers = real(*args, **kwargs)
        if str(marker) in markers:
            seen.set()
        return markers

    monkeypatch.setattr(vus, "in_flight_installs", watched)

    def finish_install():
        seen.wait(10)
        backup.write_text("timezone: utc\nplugins: [demo-connector]\n", encoding="utf-8")
        marker.unlink()

    writer = threading.Thread(target=finish_install)
    writer.start()
    return backup, writer


def test_snapshot_waits_for_an_in_flight_default_plugin_install(tmp_path, monkeypatch):
    """The product's automatic install writes a timestamped config backup while its
    marker exists; a snapshot taken mid-write recorded a file the install then
    finished, and the verify called that MODIFIED."""
    home = _home(tmp_path)
    _backup, writer = _install_in_flight(monkeypatch, home / "profiles" / "work")
    snap = tmp_path / "snap.json"
    try:
        assert vus.main(["snapshot", "--home", str(home), "--out", str(snap)]) == 0
    finally:
        writer.join()
    assert vus.main(["verify", "--home", str(home), "--snapshot", str(snap)]) == 0


def test_verify_waits_on_the_profiles_root_the_snapshot_recorded(tmp_path, monkeypatch):
    home = _home(tmp_path)
    external = tmp_path / "elsewhere"
    finished = external / "work" / "backups" / "config" / "config.yaml.good.20261211-104327"
    finished.parent.mkdir(parents=True)
    finished.write_text("timezone: utc\nplugins: [demo-connector]\n", encoding="utf-8")
    snap = tmp_path / "snap.json"
    assert vus.main(["snapshot", "--home", str(home), "--out", str(snap), "--profiles-dir", str(external)]) == 0
    # A later install rewrites that backup: read mid-write, it reads as MODIFIED.
    backup, writer = _install_in_flight(monkeypatch, external / "work")
    try:
        # No --profiles-dir: the snapshot's own root is where the install runs.
        assert vus.main(["verify", "--home", str(home), "--snapshot", str(snap)]) == 0
    finally:
        writer.join()
    assert "plugins: [demo-connector]" in backup.read_text(encoding="utf-8")


@pytest.mark.platforms("posix")  # Windows holds the lock as an OS byte-range lock, not a pid stamp
def test_a_held_installer_lock_keeps_the_snapshot_waiting_between_plugins(tmp_path):
    """One pass clears each plugin's marker before the next starts: the lock it holds spans the gaps."""
    home = _home(tmp_path)
    (home / "cache").mkdir()
    lock = home / "cache" / "default-plugins.lock"
    lock.write_text(f"{os.getpid()}\n", encoding="utf-8")  # what installer_lock stamps while held
    assert vus.wait_for_plugin_installs(str(home), timeout=0.3) == [str(lock) + " (held)"]
    lock.write_text("", encoding="utf-8")  # released
    assert vus.wait_for_plugin_installs(str(home), timeout=0.3) == []


@pytest.mark.platforms("posix")
@pytest.mark.skipif(os.geteuid() == 0 if hasattr(os, "geteuid") else False,
                    reason="root reads a mode-0 directory")
def test_an_unlistable_cache_is_a_scan_error_not_a_preservation_failure(tmp_path):
    home = _home(tmp_path)
    cache = home / "profiles" / "work" / "cache"
    cache.mkdir()
    cache.chmod(0)
    try:
        result = _run(["snapshot", "--home", str(home), "--out", str(tmp_path / "snap.json")])
    finally:
        cache.chmod(0o700)
    assert result.returncode == 2 and "snapshot failed:" in result.stderr, result.stderr


def test_an_install_that_never_finishes_is_named_not_snapshotted(tmp_path):
    home = _home(tmp_path)
    (home / "cache").mkdir()
    stale = home / "cache" / "left-core.installing-demo"
    stale.write_text("", encoding="utf-8")
    assert vus.wait_for_plugin_installs(str(home), timeout=0.3) == [str(stale)]
