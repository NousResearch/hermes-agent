"""`hermes update` refuses a target that predates the gateway runtime once a state.db holds ledger rows.

Downgrading is unsupported (#106742, jquesnelle item 6): the older release cannot delete or prune
the sessions with runtime history, so the move is refused before the tree changes and the message
names the pre-update snapshot that predates the cutover.
"""
import json
import sqlite3
import subprocess
from contextlib import closing
from unittest.mock import Mock

import pytest

from hermes_cli import update_downgrade_guard as guard
from persistence.sqlite_v2 import _ddl
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session


def _git(root, *args):
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True,
                          encoding="utf-8").stdout.strip()


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "checkout"
    root.mkdir()
    _git(root, "init", "-b", "main")
    _git(root, "config", "user.email", "t@example.invalid")
    _git(root, "config", "user.name", "T")
    (root / "hermes_state_common.py").write_text("SCHEMA_SQL = 'CREATE TABLE IF NOT EXISTS sessions (id TEXT)'\n")
    _git(root, "add", ".")
    _git(root, "commit", "-m", "release before the cutover")
    _git(root, "tag", "old-release")
    (root / "hermes_state_common.py").write_text(
        "SCHEMA_SQL = '''CREATE TABLE IF NOT EXISTS session_admissions (seq INTEGER)'''\n")
    _git(root, "commit", "-am", "gateway runtime")
    return root


def _ledgered_store(home):
    home.mkdir(parents=True, exist_ok=True)
    with open_persistence(profile_scope(home=home)) as db:
        epoch = db.runtime.begin_epoch(instance_id="owner")
        seed_session(db, "s", "cli")
        db.admissions.admit(epoch=epoch, principal_id="p", session_id="s", request_id="r", payload={"text": "x"})


def _pre_cutover_snapshot(home, snap_id):
    snap = home / "state-snapshots" / snap_id
    snap.mkdir(parents=True)
    with closing(sqlite3.connect(snap / "state.db")) as conn:
        conn.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY)")


def test_a_pre_runtime_target_is_refused_before_the_move_with_the_snapshot_that_predates_it(
        repo, tmp_path, monkeypatch, capsys):
    from hermes_cli import main as hermes_main
    from hermes_cli import update_cmd

    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("hermes_cli.backup._sibling_profile_homes", lambda h, *, strict=False: [])
    monkeypatch.setattr(update_cmd._commit, "preflight_refusal", lambda *a, **k: None)
    monkeypatch.setattr(hermes_main, "PROJECT_ROOT", repo)
    _ledgered_store(home)
    _pre_cutover_snapshot(home, "20261001-000000-pre-update")
    # A newer snapshot already holding the runtime ledger is not a way back.
    newer = home / "state-snapshots" / "20261008-000000-pre-update"
    newer.mkdir()
    with closing(sqlite3.connect(newer / "state.db")) as conn:
        conn.execute("CREATE TABLE session_admissions (seq INTEGER)")
    head = _git(repo, "rev-parse", "HEAD")

    with pytest.raises(SystemExit) as stopped:
        update_cmd._refuse_before_commit_point(["git"], _git(repo, "rev-parse", "old-release"), None)
    assert stopped.value.code == 1 and _git(repo, "rev-parse", "HEAD") == head
    out = capsys.readouterr().out
    assert "Downgrading is unsupported" in out and str(home / "state.db") in out
    assert "/backup snapshot restore 20261001-000000-pre-update" in out and "20261008" not in out
    assert "hermes gateway stop" in out and "No update was applied" in out


def test_forward_updates_and_stores_without_ledger_rows_are_never_refused(repo, tmp_path, monkeypatch):
    monkeypatch.setattr("hermes_cli.backup._sibling_profile_homes", lambda h, *, strict=False: [])
    old = _git(repo, "rev-parse", "old-release")
    plain = tmp_path / "plain"
    plain.mkdir()
    open_persistence(profile_scope(home=plain), eager=True).close()  # runtime tables exist, but nothing was ever admitted
    assert guard.downgrade_refusal(["git"], repo, old, home=plain) is None

    ledgered = tmp_path / "ledgered"
    _ledgered_store(ledgered)
    head = _git(repo, "rev-parse", "HEAD")
    assert guard.downgrade_refusal(["git"], repo, head, home=ledgered) is None
    _git(repo, "checkout", "-q", "--detach", old)  # running the old release: the newer target is forward
    assert guard.downgrade_refusal(["git"], repo, head, home=ledgered) is None


@pytest.mark.parametrize("divergent", [True, False], ids=["beside-history", "in-history"])
def test_check_holds_a_release_that_update_would_refuse(repo, tmp_path, monkeypatch, capsys, divergent):
    """`hermes update --check` must neither offer nor promise a move back to a release the update then
    refuses (#139099): one cut beside this checkout's history, or one it already contains."""
    from types import SimpleNamespace

    from hermes_cli import source_releases, update_cmd_check

    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("hermes_cli.backup._sibling_profile_homes", lambda h, *, strict=False: [])
    release = _git(repo, "rev-parse", "old-release")
    if divergent:
        _git(repo, "checkout", "-q", "-b", "release-line", "old-release")
        (repo / "notes.txt").write_text("release fix\n")
        _git(repo, "add", "notes.txt")
        _git(repo, "commit", "-qm", "release from the older line")
        release = _git(repo, "rev-parse", "HEAD")
        _git(repo, "checkout", "-q", "main")
    target = SimpleNamespace(commit=release, retired=False, ahead=False, label="v1.2.3", branch=None,
                             repository="NousResearch/hermes-agent")
    monkeypatch.setattr(source_releases, "resolve_source_target", lambda *a, **k: target)

    update_cmd_check.channel_compare_branch("stable", ["git"], repo)
    # No runtime history yet: a real update, or a real rollback.
    assert ("Selected release available" if divergent else "moves it back") in capsys.readouterr().out

    _ledgered_store(home)
    update_cmd_check.channel_compare_branch("stable", ["git"], repo)
    out = capsys.readouterr().out
    assert "Holding at this build" in out
    assert "Selected release available" not in out and "moves it back" not in out


@pytest.mark.parametrize("blobless", [False, True], ids=["full-clone", "blobless-clone"])
def test_a_runtime_target_whose_state_modules_moved_into_the_package_is_not_refused(repo, tmp_path, blobless):
    """A target beside this checkout's history that keeps the state store under ``hermes_agent/``
    still defines the runtime ledger: the guard must find it there, and must not trust a no-match
    while those nested blobs are missing from a blobless clone."""
    _git(repo, "checkout", "-q", "-b", "moved", "HEAD~1")
    package = repo / "hermes_agent" / "hermes_state"
    package.mkdir(parents=True)
    _git(repo, "mv", "hermes_state_common.py", str(package / "common.py"))
    (package / "common.py").write_text(
        "SCHEMA_SQL = '''CREATE TABLE IF NOT EXISTS session_admissions (seq INTEGER)'''\n")
    _git(repo, "commit", "-qam", "state store inside the package")
    moved = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "main")
    root = repo
    if blobless:
        _git(repo, "config", "uploadpack.allowFilter", "true")
        root = tmp_path / "partial"
        _git(tmp_path, "clone", "-q", "--filter=blob:none", "--no-checkout", repo.as_uri(), str(root))
        _git(root, "fetch", "-q", "origin", "moved")
        _git(root, "update-ref", "HEAD", _git(repo, "rev-parse", "main"))
    ledgered = tmp_path / "ledgered"
    _ledgered_store(ledgered)
    git = guard._updater_git(["git"], root)
    assert not guard.target_predates_runtime(None, root, moved, git=git, remote=lambda ref: None)
    assert guard.downgrade_refusal(["git"], repo, moved, home=ledgered) is None


def test_a_target_whose_ledger_is_only_in_the_backend_schema_is_not_refused(repo, tmp_path, monkeypatch):
    """A checkout whose state-store modules no longer carry the ledger DDL (a stand-in ``hermes_state.py``
    without it) defines the runtime in ``persistence/sqlite/_schema_ddl.py``; the update moves to it."""
    monkeypatch.setattr("hermes_cli.backup._sibling_profile_homes", lambda h, *, strict=False: [])
    _git(repo, "checkout", "-q", "-b", "backend-schema")
    _git(repo, "rm", "-q", "hermes_state_common.py")
    (repo / "hermes_state.py").write_text("from persistence_assembly import open_persistence\n")
    schema = repo / "persistence" / "sqlite" / "_schema_ddl.py"
    schema.parent.mkdir(parents=True)
    schema.write_text('SCHEMA_SQL = "CREATE TABLE IF NOT EXISTS session_admissions (seq INTEGER)"\n')
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "state store behind the backend")
    target = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "main")
    (repo / "notes.txt").write_text("later build\n")
    _git(repo, "add", "notes.txt")
    _git(repo, "commit", "-qm", "later build")  # the target no longer descends from HEAD
    ledgered = tmp_path / "ledgered"
    _ledgered_store(ledgered)

    assert guard.target_predates_runtime(["git"], repo, target) is False
    assert guard.downgrade_refusal(["git"], repo, target, home=ledgered) is None
    # A release from before the ledger is still refused.
    assert guard.downgrade_refusal(["git"], repo, _git(repo, "rev-parse", "old-release"), home=ledgered)


def test_the_runtime_schema_marker_is_still_in_this_trees_state_schema():
    from persistence.sqlite._schema_ddl import SCHEMA_SQL

    assert guard.defines_runtime([SCHEMA_SQL])


@pytest.mark.parametrize("remote_result", [True, False, None, "no-reader"])
@pytest.mark.parametrize("runtime", [False, True], ids=["pre-runtime", "runtime"])
def test_present_commit_with_missing_schema_blobs_uses_remote_without_git_writes(
        repo, tmp_path, monkeypatch, remote_result, runtime):
    from hermes_cli.source_check import source_git_env

    # Release commits change the version, not the schema: pathspec history simplification must
    # not skip their inherited schema objects (Git 2.53 does; newer Git can mask the regression).
    _git(repo, "checkout", "-q", "-b", "release-line", "HEAD" if runtime else "old-release")
    (repo / "VERSION").write_text("1.2.3\n", encoding="utf-8")
    _git(repo, "add", "VERSION")
    _git(repo, "commit", "-qm", "release version bump")
    target = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "main")
    (repo / "hermes_state_common.py").write_text(
        "SCHEMA_SQL = '''CREATE TABLE IF NOT EXISTS session_admissions (seq INTEGER, extra TEXT)'''\n",
        encoding="utf-8")
    _git(repo, "commit", "-qam", "newer runtime schema")
    _git(repo, "config", "uploadpack.allowFilter", "true")
    clone = tmp_path / "partial"
    _git(tmp_path, "clone", "--filter=blob:none", "--no-checkout", repo.as_uri(), str(clone))
    trace = tmp_path / "git-trace.jsonl"
    monkeypatch.setenv("GIT_TRACE2_EVENT", str(trace))

    def probe(*args):
        return subprocess.run(["git", *args], cwd=clone, env=source_git_env(),
                              capture_output=True, text=True, stdin=subprocess.DEVNULL,
                              timeout=10, check=False)

    def git(*args):
        return probe(*args).returncode

    before = {p.relative_to(clone): p.read_bytes() for p in (clone / ".git").rglob("*") if p.is_file()}
    assert git("cat-file", "-e", f"{target}^{{commit}}") == 0
    assert git("cat-file", "-e", f"{target}:hermes_state_common.py") != 0
    grep = probe("grep", "-q", "-F", guard._RUNTIME_SCHEMA_MARKER, target, "--", *guard.STATE_MODULES)
    assert grep.returncode != 0 and grep.stderr
    remote = None if remote_result == "no-reader" else Mock(return_value=remote_result)
    assert guard.target_predates_runtime(None, clone, target, git=git, remote=remote) is (remote_result is True)
    if remote is not None:
        remote.assert_called_once_with(target)
    assert {p.relative_to(clone): p.read_bytes() for p in (clone / ".git").rglob("*") if p.is_file()} == before
    events = [json.loads(line) for line in trace.read_text().splitlines()]
    assert not any(event["event"] == "child_start" for event in events)


@pytest.mark.parametrize("grep_error", [False, True])
def test_local_schema_decides_without_remote_unless_the_probe_fails(repo, grep_error):
    runtime = _git(repo, "rev-parse", "HEAD")
    (repo / "notes.txt").write_text("later build\n")
    _git(repo, "add", "notes.txt")
    _git(repo, "commit", "-qm", "later build")
    remote = Mock(side_effect=lambda ref: ref == "old-release")
    run = guard._updater_git(["git"], repo)

    def git(*args):
        return -1 if grep_error and args[0] == "grep" else run(*args)

    assert guard.target_predates_runtime(None, repo, "old-release", git=git, remote=remote)
    assert not guard.target_predates_runtime(None, repo, runtime, git=git, remote=remote)
    assert not guard.target_predates_runtime(None, repo, "HEAD", git=git, remote=remote)
    assert remote.call_count == (2 if grep_error else 0)


def test_the_commit_presence_probe_reads_only_the_commit(repo, monkeypatch):
    """Ancestry probes first ask whether the target commit is local; that answer must not make git
    list the target's whole tree (28,713 lines for one present commit on a real checkout)."""
    from hermes_cli import source_releases

    for n in range(200):
        (repo / f"module_{n}.py").write_text(f"VALUE = {n}\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "a tree worth listing")
    head = _git(repo, "rev-parse", "HEAD")
    real_probe, outputs = source_releases._probe, []

    def probe(git_cmd, cwd, *args):
        result = real_probe(git_cmd, cwd, *args)
        outputs.append(result.stdout)
        return result
    monkeypatch.setattr(source_releases, "_probe", probe)
    assert source_releases._commit_is_local(["git"], repo, head) is True
    assert outputs == [f"{head}\n"]
    assert source_releases._commit_is_local(["git"], repo, "0123456789abcdef0123456789abcdef01234567") is False


@pytest.mark.parametrize("neighbour", ["sqlite", "sqlite-v2"])
@pytest.mark.parametrize("running", ["sqlite", "sqlite-v2"])
def test_a_neighbours_history_is_read_by_its_own_storage_provider(tmp_path, monkeypatch, running, neighbour):
    """The update runs from one profile and guards every profile's store. The snapshot it names is one that can be
    restored there: taken under the provider the profile uses."""
    root, work = tmp_path / "root", tmp_path / "root" / "profiles" / "work"
    for home, provider in ((root, running), (work, neighbour)):
        home.mkdir(parents=True)
        (home / "config.yaml").write_text(f"persistence:\n  provider: {provider}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setattr("hermes_cli.backup._sibling_profile_homes", lambda h, *, strict=False: [("work", work)])
    _ledgered_store(work)
    assert guard._ledgered_profiles(root) == [("work", work)]

    _pre_cutover_snapshot(work, "20261001-000000-pre-update")  # holds no config.yaml: the current store
    newer = work / "state-snapshots" / "20261008-000000-pre-update"
    newer.mkdir()
    (newer / "config.yaml").write_text("persistence:\n  provider: sqlite-v2\n", encoding="utf-8")
    with closing(sqlite3.connect(newer / "state.db")) as conn:
        conn.execute("CREATE TABLE turns (seq INTEGER)")
        conn.execute(f"PRAGMA application_id = {_ddl.STAMPS['state.db'].application_id}")
    assert guard._pre_runtime_snapshot(work) == ("20261001-000000-pre-update" if neighbour == "sqlite" else None)
