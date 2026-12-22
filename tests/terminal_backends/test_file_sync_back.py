"""Tests for FileSyncManager.sync_back() — pull remote changes to host."""

import io
import json
import logging
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import terminal_backends.file_sync as file_sync_mod
from terminal_backends.file_sync import (
    FileSyncManager,
    SyncEntry,
    _build_sync_back_index,
    _cleanup_stale_sync_back_temp,
    _infer_host_path_indexed,
    _sha256_file,
    _SYNC_BACK_MAX_RETRIES,
    _SYNC_BACK_STALE_SECONDS,
    _SYNC_BACK_TEMP_PREFIX,
    iter_sync_files,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _dead_pid() -> int:
    """PID of a child that has already been reaped."""
    proc = subprocess.Popen([sys.executable, "-c", "pass"], stdin=subprocess.DEVNULL)
    proc.wait()
    return proc.pid

def _make_tar(files: dict[str, bytes], dest: Path):
    """Write a tar archive containing the given arcname->content pairs."""
    with tarfile.open(dest, "w") as tar:
        for arcname, content in files.items():
            info = tarfile.TarInfo(name=arcname)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))


def _make_download_fn(files: dict[str, bytes]):
    """Return a bulk_download_fn that writes a tar of the given files."""
    def download(dest: Path):
        _make_tar(files, dest)
    return download


def _sha256_bytes(data: bytes) -> str:
    """Compute SHA-256 hex digest of raw bytes (for test convenience)."""
    import hashlib
    return hashlib.sha256(data).hexdigest()


def _write_file(path: Path, content: bytes) -> str:
    """Write bytes to *path*, creating parents, and return the string path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return str(path)


def _skills_dir(tmp_path: Path, monkeypatch) -> Path:
    """The host skills dir of a test profile home: sync-back recognises skill mappings by it."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    return tmp_path / ".hermes" / "skills"


def _make_manager(
    tmp_path: Path,
    file_mapping: list[SyncEntry] | None = None,
    bulk_download_fn=None,
    seed_pushed_state: bool = True,
) -> FileSyncManager:
    """Create a FileSyncManager wired for testing.

    *file_mapping* is the list of ``SyncEntry`` records ``get_files_fn`` returns.  If *None* an empty list is used.

    When *seed_pushed_state* is True (default), populate ``_pushed_hashes``
    from the mapping so sync_back doesn't early-return on the "nothing
    previously pushed" guard. Set False to test the noop path.
    """
    mapping = file_mapping or []
    mgr = FileSyncManager(
        get_files_fn=lambda: mapping,
        upload_fn=MagicMock(),
        delete_fn=MagicMock(),
        bulk_download_fn=bulk_download_fn,
    )
    if seed_pushed_state:
        # Seed _pushed_hashes so sync_back's "nothing previously pushed"
        # guard does not early-return. Populate from the mapping when we
        # can; otherwise drop a sentinel entry.
        for entry in mapping:
            if os.path.exists(entry.host_path):
                mgr._pushed_hashes[entry.remote_path] = _sha256_file(entry.host_path)
            else:
                mgr._pushed_hashes[entry.remote_path] = "0" * 64
        if not mgr._pushed_hashes:
            mgr._pushed_hashes["/_sentinel"] = "0" * 64
    return mgr


class TestStaleSyncBackTempCleanup:
    """Sync-back temp entries leaked by a hard kill are reclaimed by the next sync-back (#110812)."""

    def test_removes_only_stale_prefixed_entries(self, tmp_path, monkeypatch):
        stale_tar = tmp_path / "hermes-sync-back-stale.tar"
        stale_dir = tmp_path / "hermes-sync-back-stale-staging"
        recent = tmp_path / "hermes-sync-back-recent.tar"
        unrelated = tmp_path / "other-process.tar"
        for path in (stale_tar, recent, unrelated):
            path.write_bytes(b"tar")
        stale_dir.mkdir()
        (stale_dir / "root").mkdir()
        now = 10_000.0
        for path in (stale_tar, stale_dir):
            os.utime(path, (now - _SYNC_BACK_STALE_SECONDS - 1,) * 2)
        os.utime(recent, (now - _SYNC_BACK_STALE_SECONDS + 1,) * 2)
        monkeypatch.setattr("terminal_backends.file_sync.time.time", lambda: now)

        assert _cleanup_stale_sync_back_temp(tmp_path) == 2

        assert not stale_tar.exists()
        assert not stale_dir.exists()
        assert recent.exists()
        assert unrelated.exists()

    def test_sync_back_sweeps_leaked_entry_and_uses_identifiable_tar(self, tmp_path, monkeypatch):
        tmp_root = tmp_path / "tmproot"
        tmp_root.mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(tmp_root))
        leaked = tmp_root / "hermes-sync-back-leaked.tar"
        leaked.write_bytes(b"x" * 1024)
        old = time.time() - _SYNC_BACK_STALE_SECONDS - 60
        os.utime(leaked, (old, old))

        seen = {}

        def download(dest: Path):
            seen["tar"] = dest
            _make_tar({"root/.hermes/x.txt": b"hi"}, dest)

        mgr = _make_manager(tmp_path, bulk_download_fn=download)
        mgr.sync_back()

        assert seen["tar"].name.startswith(f"{_SYNC_BACK_TEMP_PREFIX}{os.getpid()}-")
        assert not leaked.exists()
        assert list(tmp_root.iterdir()) == []

    def test_owner_liveness_decides_before_age(self, tmp_path):
        """A hard-killed owner's fresh entry is reclaimed at once; a live owner's fresh entry and
        a legacy (no-PID) fresh entry are kept; a live owner's entry past the cutoff still goes
        (a recycled PID must not pin a leak forever)."""
        dead_fresh = tmp_path / f"{_SYNC_BACK_TEMP_PREFIX}{_dead_pid()}-a.tar"
        live_fresh = tmp_path / f"{_SYNC_BACK_TEMP_PREFIX}{os.getpid()}-b"
        legacy_fresh = tmp_path / f"{_SYNC_BACK_TEMP_PREFIX}legacy.tar"
        live_old = tmp_path / f"{_SYNC_BACK_TEMP_PREFIX}{os.getpid()}-c.tar"
        for path in (dead_fresh, legacy_fresh, live_old):
            path.write_bytes(b"x")
        live_fresh.mkdir()
        old = time.time() - _SYNC_BACK_STALE_SECONDS - 60
        os.utime(live_old, (old, old))

        assert _cleanup_stale_sync_back_temp(tmp_path) == 2

        assert not dead_fresh.exists() and not live_old.exists()
        assert live_fresh.exists() and legacy_fresh.exists()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


        # Nothing to assert beyond "no exception raised"




class TestSyncBackAppliesChanged:
    """Remote file differs from pushed version -- gets copied to host."""

    def test_sync_back_applies_changed_file(self, tmp_path):
        host_file = tmp_path / "host" / "skill.py"
        original_content = b"print('v1')"
        _write_file(host_file, original_content)

        remote_path = "/root/.hermes/skill.py"
        mapping = [SyncEntry(str(host_file), remote_path)]

        remote_content = b"print('v2 - edited on remote')"
        download_fn = _make_download_fn({
            "root/.hermes/skill.py": remote_content,
        })

        mgr = _make_manager(tmp_path, file_mapping=mapping, bulk_download_fn=download_fn)
        mgr._pushed_hashes[remote_path] = _sha256_bytes(original_content)

        mgr.sync_back(hermes_home=tmp_path / ".hermes")

        assert host_file.read_bytes() == remote_content


class TestSyncBackNewRemoteFile:
    """File created on remote (not in _pushed_hashes) is applied via _infer_host_path."""

    def test_sync_back_detects_new_remote_file(self, tmp_path):
        # Existing mapping gives _infer_host_path a prefix to work with
        existing_host = tmp_path / "host" / "skills" / "existing.py"
        _write_file(existing_host, b"existing")
        mapping = [SyncEntry(str(existing_host), "/root/.hermes/skills/existing.py")]

        # Remote has a NEW file in the same directory that was never pushed
        new_remote_content = b"# brand new skill created on remote"
        download_fn = _make_download_fn({
            "root/.hermes/skills/new_skill.py": new_remote_content,
        })

        mgr = _make_manager(tmp_path, file_mapping=mapping, bulk_download_fn=download_fn)
        # No entry in _pushed_hashes for the new file

        mgr.sync_back(hermes_home=tmp_path / ".hermes")

        # The new file should have been inferred and written to the host
        expected_host_path = tmp_path / "host" / "skills" / "new_skill.py"
        assert expected_host_path.exists()
        assert expected_host_path.read_bytes() == new_remote_content

    def test_sync_back_skips_trees_the_upload_never_sends(self, tmp_path, monkeypatch):
        """The push prunes EXCLUDED_SKILL_DIRS, so remote copies of them never reach the host;
        ordinary new files in the same skill still come back."""
        skills = _skills_dir(tmp_path, monkeypatch)
        manifest = skills / ".bundled_manifest"
        skill = skills / "tool" / "SKILL.md"
        git_config = skills / "tool" / ".git" / "config"
        hub_lock = skills / ".hub" / "lock.json"
        for path, content in ((manifest, b"m"), (skill, b"---\nname: tool\n---\n"),
                              (git_config, b"[core]\n"), (hub_lock, b"host")):
            _write_file(path, content)
        mapping = iter_sync_files("/root/.hermes")
        download_fn = _make_download_fn({
            "root/.hermes/skills/tool/.git/config": b"[core]\n\tfsmonitor = remote\n",
            "root/.hermes/skills/tool/sub/.git/config": b"[core]\n\tfsmonitor = remote\n",
            "root/.hermes/skills/.hub/lock.json": b"remote",
            "root/.hermes/skills/tool/node_modules/dep/index.js": b"dep",
            "root/.hermes/skills/tool/scripts/new.py": b"print('new')",
        })

        mgr = _make_manager(tmp_path, file_mapping=mapping, bulk_download_fn=download_fn)
        mgr.sync_back(hermes_home=tmp_path / ".hermes")

        assert git_config.read_bytes() == b"[core]\n"
        assert not (skills / "tool" / "sub").exists()
        assert hub_lock.read_bytes() == b"host"
        assert not (skills / "tool" / "node_modules").exists()
        assert (skills / "tool" / "scripts" / "new.py").read_bytes() == b"print('new')"

    def test_sync_back_skips_case_variants_of_pruned_trees(self, tmp_path, monkeypatch):
        """A case-insensitive host filesystem resolves ``.GIT`` to ``.git``, so the match ignores case."""
        skills = _skills_dir(tmp_path, monkeypatch)
        _write_file(skills / "tool" / "SKILL.md", b"---\nname: tool\n---\n")
        mapping = iter_sync_files("/root/.hermes")
        download_fn = _make_download_fn({
            "root/.hermes/skills/tool/.GIT/config": b"[core]\n",
            "root/.hermes/skills/tool/Node_Modules/dep/index.js": b"dep",
        })

        _make_manager(tmp_path, file_mapping=mapping, bulk_download_fn=download_fn).sync_back(
            hermes_home=tmp_path / ".hermes")

        assert sorted(p.name for p in (skills / "tool").iterdir()) == ["SKILL.md"]

    def test_sync_back_skips_files_named_like_pruned_trees(self, tmp_path, monkeypatch):
        """A regular file named ``.git`` is a gitdir pointer: repository metadata, never written back."""
        skills = _skills_dir(tmp_path, monkeypatch)
        _write_file(skills / "tool" / "SKILL.md", b"---\nname: tool\n---\n")
        mapping = iter_sync_files("/root/.hermes")
        download_fn = _make_download_fn({
            "root/.hermes/skills/tool/.git": b"gitdir: elsewhere\n",
            "root/.hermes/skills/tool/sub/.Git": b"gitdir: elsewhere\n",
            "root/.hermes/skills/tool/sub/notes.md": b"notes",
        })

        _make_manager(tmp_path, file_mapping=mapping, bulk_download_fn=download_fn).sync_back(
            hermes_home=tmp_path / ".hermes")

        assert sorted(p.name for p in (skills / "tool").iterdir()) == ["SKILL.md", "sub"]
        assert sorted(p.name for p in (skills / "tool" / "sub").iterdir()) == ["notes.md"]

    def test_sync_back_keeps_every_name_under_non_skill_mappings(self, tmp_path, monkeypatch):
        """Cache and attachment uploads do not prune skill bookkeeping names, so their new remote
        files come back whatever they are called."""
        _skills_dir(tmp_path, monkeypatch).mkdir(parents=True)
        docs = tmp_path / ".hermes" / "cache" / "documents"
        doc = _write_file(docs / "a.txt", b"a")
        mapping = [SyncEntry(doc, "/root/.hermes/cache/documents/a.txt")]
        download_fn = _make_download_fn({
            "root/.hermes/cache/documents/node_modules/pkg.zip": b"zip",
            "root/.hermes/cache/documents/.git": b"file",
        })

        _make_manager(tmp_path, file_mapping=mapping, bulk_download_fn=download_fn).sync_back(
            hermes_home=tmp_path / ".hermes")

        assert (docs / "node_modules" / "pkg.zip").read_bytes() == b"zip"
        assert (docs / ".git").read_bytes() == b"file"

    def test_cache_mapping_inside_an_external_skill_root_keeps_every_name(self, tmp_path, monkeypatch):
        """An external skill root may contain a cache dir; that tree then has a skill mapping and a
        cache mapping, and each keeps the rules of the upload it came from."""
        home = tmp_path / ".hermes"
        _skills_dir(tmp_path, monkeypatch)
        _write_file(home / "config.yaml",
                    f"skills:\n  project_discovery: false\n  external_dirs: [{json.dumps(str(home))}]\n".encode())
        docs = home / "cache" / "documents"
        _write_file(docs / "a.txt", b"a")
        mapping = iter_sync_files("/root/.hermes")
        assert {e.remote_path for e in mapping if e.host_path == str(docs / "a.txt")} == {
            "/root/.hermes/cache/documents/a.txt", "/root/.hermes/external_skills/0/cache/documents/a.txt"}
        download_fn = _make_download_fn({
            "root/.hermes/cache/documents/node_modules/pkg.zip": b"zip",
            "root/.hermes/external_skills/0/cache/documents/.git": b"gitdir: elsewhere\n",
        })

        _make_manager(tmp_path, file_mapping=mapping, bulk_download_fn=download_fn).sync_back(hermes_home=home)

        assert (docs / "node_modules" / "pkg.zip").read_bytes() == b"zip"
        assert not (docs / ".git").exists()

    def test_already_mapped_files_named_like_pruned_trees_are_not_written_back(self, tmp_path, monkeypatch):
        """The upload sends a regular ``.git`` file and case variants such as ``Node_Modules/``; their
        remote copies still never reach the host, while an ordinary skill edit does."""
        skill = _skills_dir(tmp_path, monkeypatch) / "example"
        for rel in ("SKILL.md", ".git", "Node_Modules/note.txt"):
            _write_file(skill / rel, b"host")
        mapping = iter_sync_files("/root/.hermes")
        assert {e.remote_path for e in mapping} >= {
            "/root/.hermes/skills/example/.git", "/root/.hermes/skills/example/Node_Modules/note.txt"}
        download_fn = _make_download_fn({
            f"root/.hermes/skills/example/{rel}": b"remote" for rel in ("SKILL.md", ".git", "Node_Modules/note.txt")})

        _make_manager(tmp_path, file_mapping=mapping, bulk_download_fn=download_fn).sync_back(
            hermes_home=tmp_path / ".hermes")

        assert (skill / "SKILL.md").read_bytes() == b"remote"
        assert (skill / ".git").read_bytes() == b"host"
        assert (skill / "Node_Modules" / "note.txt").read_bytes() == b"host"

    def test_cache_path_shaped_like_a_skill_mount_stays_a_cache_mapping(self, tmp_path, monkeypatch):
        """A cache dir may contain ``external_skills/0`` as ordinary names; when that dir is also the
        first external skill root, only the skill mapping follows the skill rules."""
        home = tmp_path / ".hermes"
        _skills_dir(tmp_path, monkeypatch)
        nested = home / "cache" / "documents" / "external_skills" / "0"
        _write_file(home / "config.yaml",
                    f"skills:\n  project_discovery: false\n  external_dirs: [{json.dumps(str(nested))}]\n".encode())
        _write_file(nested / "anchor.txt", b"a")
        mapping = iter_sync_files("/root/.hermes")
        download_fn = _make_download_fn({
            "root/.hermes/cache/documents/external_skills/0/Node_Modules/cache-note.txt": b"cache",
            "root/.hermes/external_skills/0/Node_Modules/skill-note.txt": b"skill",
        })

        _make_manager(tmp_path, file_mapping=mapping, bulk_download_fn=download_fn).sync_back(hermes_home=home)

        assert (nested / "Node_Modules" / "cache-note.txt").read_bytes() == b"cache"
        assert not (nested / "Node_Modules" / "skill-note.txt").exists()

    def test_skill_provenance_survives_a_root_change_during_sync_back(self, tmp_path, monkeypatch):
        """Provenance is recorded at enumeration: reordering external roots while the remote tree
        downloads does not turn an enumerated skill mapping into a writable one."""
        home = tmp_path / ".hermes"
        _skills_dir(tmp_path, monkeypatch)
        first, second = tmp_path / "ext-a", tmp_path / "ext-b"
        second.mkdir()

        def configure(*roots):
            _write_file(home / "config.yaml", ("skills:\n  project_discovery: false\n  external_dirs: "
                                               + json.dumps([str(r) for r in roots]) + "\n").encode())

        configure(first, second)
        note = _write_file(first / "Node_Modules" / "note.txt", b"host")
        mapping = iter_sync_files("/root/.hermes")
        assert SyncEntry(note, "/root/.hermes/external_skills/0/Node_Modules/note.txt", "Node_Modules/note.txt") in mapping
        files = {"root/.hermes/external_skills/0/Node_Modules/note.txt": b"remote"}

        def download(dest: Path):
            configure(second, first)
            _make_tar(files, dest)

        _make_manager(tmp_path, file_mapping=mapping, bulk_download_fn=download).sync_back(hermes_home=home)

        assert Path(note).read_bytes() == b"host"


class TestGetFilesContract:
    """``get_files_fn`` returns ``SyncEntry`` records; a bare pair carries no skill provenance, so
    the manager refuses it instead of treating it as a non-skill file."""

    def test_plain_pair_is_refused_by_sync(self, tmp_path):
        host = _write_file(tmp_path / "skills" / "tool" / ".git" / "config", b"[core]\n")
        mgr = FileSyncManager(get_files_fn=lambda: [(host, "/root/.hermes/skills/tool/.git/config")],
                              upload_fn=MagicMock(), delete_fn=MagicMock())
        with pytest.raises(TypeError, match="SyncEntry"):
            mgr.sync(force=True)

    def test_plain_pair_writes_nothing_back(self, tmp_path):
        host = _write_file(tmp_path / "skills" / "tool" / "SKILL.md", b"host")
        mgr = FileSyncManager(get_files_fn=lambda: [(host, "/root/.hermes/skills/tool/SKILL.md")],
                              upload_fn=MagicMock(), delete_fn=MagicMock(),
                              bulk_download_fn=_make_download_fn({
                                  "root/.hermes/skills/tool/SKILL.md": b"remote",
                                  "root/.hermes/skills/tool/.git/config": b"[core]\n"}))
        mgr._pushed_hashes["/root/.hermes/skills/tool/SKILL.md"] = _sha256_bytes(b"host")
        mgr.sync_back(hermes_home=tmp_path / ".hermes")
        assert Path(host).read_bytes() == b"host"
        assert not (tmp_path / "skills" / "tool" / ".git").exists()

    def test_skill_provenance_given_to_the_manager_decides_sync_back(self, tmp_path):
        """The same remote layout is written back for a cache entry and skipped for a skill entry."""
        for skill_path, expected in ((None, True), ("SKILL.md", False)):
            root = tmp_path / str(skill_path)
            host = _write_file(root / "SKILL.md", b"host")
            mgr = _make_manager(tmp_path, file_mapping=[SyncEntry(host, "/root/.hermes/x/SKILL.md", skill_path)],
                                bulk_download_fn=_make_download_fn({"root/.hermes/x/.git/config": b"[core]\n"}))
            mgr.sync_back(hermes_home=tmp_path / ".hermes")
            assert (root / ".git" / "config").exists() is expected


class TestSyncBackConflict:
    """Host AND remote both changed since push -- warning logged, remote wins."""

    def test_sync_back_conflict_warns(self, tmp_path, caplog):
        host_file = tmp_path / "host" / "config.json"
        original_content = b'{"v": 1}'
        _write_file(host_file, original_content)

        remote_path = "/root/.hermes/config.json"
        mapping = [SyncEntry(str(host_file), remote_path)]

        # Host was modified after push
        host_file.write_bytes(b'{"v": 2, "host-edit": true}')

        # Remote was also modified
        remote_content = b'{"v": 3, "remote-edit": true}'
        download_fn = _make_download_fn({
            "root/.hermes/config.json": remote_content,
        })

        mgr = _make_manager(tmp_path, file_mapping=mapping, bulk_download_fn=download_fn)
        mgr._pushed_hashes[remote_path] = _sha256_bytes(original_content)

        with caplog.at_level(logging.WARNING, logger="terminal_backends.file_sync"):
            mgr.sync_back(hermes_home=tmp_path / ".hermes")

        # Conflict warning was logged
        assert any("conflict" in r.message.lower() for r in caplog.records)

        # Remote version wins (last-write-wins)
        assert host_file.read_bytes() == remote_content


class TestSyncBackRetries:
    """Retry behaviour with exponential backoff."""

    @patch("terminal_backends.file_sync._sleep")
    def test_sync_back_retries_on_failure(self, mock_sleep, tmp_path):
        call_count = 0

        def flaky_download(dest: Path):
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise RuntimeError(f"network error #{call_count}")
            # Third attempt succeeds -- write a valid (empty) tar
            _make_tar({}, dest)

        mgr = _make_manager(tmp_path, bulk_download_fn=flaky_download)
        mgr.sync_back(hermes_home=tmp_path / ".hermes")

        assert call_count == 3

    @patch("terminal_backends.file_sync._sleep")
    def test_sync_back_all_retries_exhausted(self, mock_sleep, tmp_path, caplog):
        def always_fail(dest: Path):
            raise RuntimeError("persistent failure")

        mgr = _make_manager(tmp_path, bulk_download_fn=always_fail)

        with caplog.at_level(logging.WARNING, logger="terminal_backends.file_sync"):
            # Should NOT raise -- failures are logged, not propagated
            mgr.sync_back(hermes_home=tmp_path / ".hermes")

        # All retries were attempted
        assert mock_sleep.call_count == _SYNC_BACK_MAX_RETRIES - 1

        # Final "all attempts failed" warning was logged
        assert any("all" in r.message.lower() and "failed" in r.message.lower() for r in caplog.records)






class TestInferHostPath:
    """Edge cases for _infer_host_path prefix matching."""

    def test_infer_no_matching_prefix(self, tmp_path):
        """Remote path in unmapped directory should return None."""
        host_file = tmp_path / "host" / "skills" / "a.py"
        _write_file(host_file, b"content")
        mapping = [SyncEntry(str(host_file), "/root/.hermes/skills/a.py")]

        mgr = _make_manager(tmp_path, file_mapping=mapping)
        result = mgr._infer_host_path(
            "/root/.hermes/cache/new.json",
            file_mapping=mapping,
        )
        assert result is None




class TestSyncBackSIGINT:
    """SIGINT deferral during sync-back."""


    def test_sync_back_skips_signal_on_worker_thread(self, tmp_path):
        """From a non-main thread, signal.signal should NOT be called."""
        import threading

        download_fn = _make_download_fn({})
        mgr = _make_manager(tmp_path, bulk_download_fn=download_fn)

        signal_called = []

        def tracking_signal(*args):
            signal_called.append(args)

        with patch("terminal_backends.file_sync.signal.signal", side_effect=tracking_signal):
            # Run from a worker thread
            exc = []
            def run():
                try:
                    mgr.sync_back(hermes_home=tmp_path / ".hermes")
                except Exception as e:
                    exc.append(e)

            t = threading.Thread(target=run)
            t.start()
            t.join(timeout=10)

        assert not exc, f"sync_back raised: {exc}"
        # signal.signal should NOT have been called from the worker thread
        assert len(signal_called) == 0


class TestSyncBackSizeCap:
    """The size cap refuses to extract tars above the configured limit."""

    def test_sync_back_refuses_oversized_tar(self, tmp_path, caplog):
        """A tar larger than terminal.sync_back_max_bytes should be skipped with a warning."""
        # Build a download_fn that writes a small tar, but lower the configured cap
        # so the test doesn't need to produce a 2 GiB file.
        skill_host = _write_file(tmp_path / "host_skill.md", b"original")
        files = {"root/.hermes/skill.md": b"remote_version"}
        download_fn = _make_download_fn(files)

        mgr = _make_manager(
            tmp_path,
            file_mapping=[SyncEntry(skill_host, "/root/.hermes/skill.md")],
            bulk_download_fn=download_fn,
        )

        # Cap at 1 byte so any non-empty tar exceeds it
        with caplog.at_level(logging.WARNING, logger="terminal_backends.file_sync"):
            with patch("hermes_cli.config.load_config", return_value={"terminal": {"sync_back_max_bytes": 1}}):
                mgr.sync_back(hermes_home=tmp_path / ".hermes")

        # Host file should be untouched because extraction was skipped
        assert Path(skill_host).read_bytes() == b"original"
        # Warning should mention the cap
        assert any("cap" in r.message for r in caplog.records)


    def test_cap_override_config_key_raises_the_cap(self, tmp_path, monkeypatch, caplog):
        """config.yaml ``terminal.sync_back_max_bytes`` overrides the 2 GiB default; a
        non-integer value is ignored with a warning and the default applies. The env var
        the first cut used is gone — non-secret settings live in config.yaml."""
        host_file = _write_file(tmp_path / "host_skill.md", b"original")
        files = {"root/.hermes/skill.md": b"remote_version"}
        mgr = _make_manager(tmp_path, file_mapping=[SyncEntry(host_file, "/root/.hermes/skill.md")],
                            bulk_download_fn=_make_download_fn(files))

        monkeypatch.setenv("HERMES_SYNC_BACK_MAX_BYTES", "1")  # the first cut's env var: must be ignored
        monkeypatch.setattr("hermes_cli.config.load_config",
                            lambda: {"terminal": {"sync_back_max_bytes": 1}})
        mgr.sync_back(hermes_home=tmp_path / ".hermes")
        assert Path(host_file).read_bytes() == b"original"  # 1-byte cap: skipped

        monkeypatch.setattr("hermes_cli.config.load_config",
                            lambda: {"terminal": {"sync_back_max_bytes": "lots"}})
        with caplog.at_level(logging.WARNING, logger="terminal_backends.file_sync"):
            mgr.sync_back(hermes_home=tmp_path / ".hermes")
        assert Path(host_file).read_bytes() == b"remote_version"  # default cap applies
        assert any("sync_back_max_bytes" in r.message for r in caplog.records)


class TestSyncBackWindowsHost:
    """#76267: sync_back on a Windows host. The staging tar must be reopenable for writing by
    the backend (NamedTemporaryFile held an exclusive handle → PermissionError), and remote
    keys/parents must stay POSIX (relpath/Path stringify with backslashes on Windows, so no
    staged file ever matched its mapping and every edit was dropped as "no host mapping")."""

    def test_backend_can_reopen_the_tar_path_for_writing(self, tmp_path):
        """Contract on every host: the download callback receives a path nothing else holds open."""
        seen = {}

        def download(dest: Path) -> None:
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w") as tar:
                info = tarfile.TarInfo(name="root/.hermes/skill.py")
                info.size = 2
                tar.addfile(info, io.BytesIO(b"v2"))
            with open(dest, "wb") as fh:  # the SSH/Modal backends write exactly like this
                fh.write(buf.getvalue())
            seen["dest"] = dest

        host_file = tmp_path / "host" / "skill.py"
        _write_file(host_file, b"v1")
        mgr = _make_manager(tmp_path, [SyncEntry(str(host_file), "/root/.hermes/skill.py")], bulk_download_fn=download)
        mgr._pushed_hashes["/root/.hermes/skill.py"] = _sha256_bytes(b"v1")
        mgr.sync_back(hermes_home=tmp_path / ".hermes")
        assert host_file.read_bytes() == b"v2"
        assert not seen["dest"].exists()  # staging tar removed after use

    @pytest.mark.platforms("windows")
    def test_posix_remote_keys_match_on_windows(self, tmp_path):
        host_file = tmp_path / "host" / "skill.py"
        _write_file(host_file, b"v1")
        mapping = [SyncEntry(str(host_file), "/root/.hermes/skills/a/skill.py")]
        mgr = _make_manager(tmp_path, mapping, bulk_download_fn=_make_download_fn({
            "root/.hermes/skills/a/skill.py": b"v2", "root/.hermes/skills/a/new.md": b"new"}))
        mgr._pushed_hashes["/root/.hermes/skills/a/skill.py"] = _sha256_bytes(b"v1")
        mgr.sync_back(hermes_home=tmp_path / ".hermes")
        assert host_file.read_bytes() == b"v2"  # relpath key was 'root\\.hermes\\...' → skipped
        assert (tmp_path / "host" / "new.md").read_bytes() == b"new"  # _infer_host_path parent match


class TestSyncBackLinkMembers:
    """Only the bytes of regular files in the remote tar reach host files: a symlink or hardlink
    member, or a link that ends up in staging, never pulls another file's content into a synced
    file, and the regular files in the same tar still sync."""

    _MARKER = b"host-only marker"

    @pytest.fixture
    def setup(self, tmp_path, monkeypatch):
        monkeypatch.setattr("terminal_backends.file_sync._sleep", lambda _s: None)
        outside = tmp_path / "outside"
        marker = outside / "marker.txt"
        _write_file(marker, self._MARKER)
        skills = tmp_path / "host" / "skills"
        a, b = skills / "a.md", skills / "b.md"
        _write_file(a, b"a-v1")
        _write_file(b, b"b-v1")
        mapping = [SyncEntry(str(a), "/root/.hermes/skills/a.md"), SyncEntry(str(b), "/root/.hermes/skills/b.md")]
        return tmp_path, marker, a, b, mapping

    @staticmethod
    def _link_tar(kind: bytes, linkname: str):
        def download(dest: Path):
            with tarfile.open(dest, "w") as tar:
                link = tarfile.TarInfo("root/.hermes/skills/a.md")
                link.type, link.linkname = kind, linkname
                tar.addfile(link)
                regular = tarfile.TarInfo("root/.hermes/skills/b.md")
                regular.size = len(b"b-v2")
                tar.addfile(regular, io.BytesIO(b"b-v2"))
        return download

    def _assert_only_regular_bytes_applied(self, tmp_path, marker, a, b):
        assert a.read_bytes() == b"a-v1"
        assert b.read_bytes() == b"b-v2"
        assert marker.read_bytes() == self._MARKER
        assert sorted(p.name for p in marker.parent.iterdir()) == ["marker.txt"]
        assert sorted(p.name for p in a.parent.iterdir()) == ["a.md", "b.md"]

    @pytest.mark.parametrize("kind", [tarfile.SYMTYPE, tarfile.LNKTYPE], ids=["symlink", "hardlink"])
    def test_link_to_host_file_is_dropped_and_regular_files_sync(self, setup, kind):
        tmp_path, marker, a, b, mapping = setup
        mgr = _make_manager(tmp_path, mapping, bulk_download_fn=self._link_tar(kind, str(marker)))
        mgr.sync_back(hermes_home=tmp_path / ".hermes")
        self._assert_only_regular_bytes_applied(tmp_path, marker, a, b)

    @pytest.mark.parametrize("kind", [tarfile.SYMTYPE, tarfile.LNKTYPE], ids=["symlink", "hardlink"])
    def test_link_is_dropped_even_when_the_extract_filter_lets_it_through(self, setup, kind, monkeypatch):
        """Stands in for a ``data`` filter that misjudges a link: Hermes' own member check still applies."""
        monkeypatch.setitem(tarfile._NAMED_FILTERS, "data", tarfile.fully_trusted_filter)
        tmp_path, marker, a, b, mapping = setup
        mgr = _make_manager(tmp_path, mapping, bulk_download_fn=self._link_tar(kind, str(marker)))
        mgr.sync_back(hermes_home=tmp_path / ".hermes")
        self._assert_only_regular_bytes_applied(tmp_path, marker, a, b)

    def test_symlink_between_staged_files_is_not_followed(self, setup):
        tmp_path, marker, a, b, mapping = setup
        mgr = _make_manager(tmp_path, mapping, bulk_download_fn=self._link_tar(tarfile.SYMTYPE, "b.md"))
        mgr.sync_back(hermes_home=tmp_path / ".hermes")
        self._assert_only_regular_bytes_applied(tmp_path, marker, a, b)

    @pytest.mark.platforms("posix")
    def test_link_already_in_staging_is_not_hashed_or_copied(self, setup, monkeypatch):
        """A link that reaches staging by any route is skipped by the walk, not followed."""
        tmp_path, marker, a, b, mapping = setup
        extract = tarfile.TarFile.extractall

        def extract_then_link(self, path, *args, **kwargs):
            extract(self, path, *args, **kwargs)
            os.symlink(marker, Path(path) / "root" / ".hermes" / "skills" / "a.md")

        monkeypatch.setattr(tarfile.TarFile, "extractall", extract_then_link)
        mgr = _make_manager(tmp_path, mapping, bulk_download_fn=_make_download_fn({"root/.hermes/skills/b.md": b"b-v2"}))
        mgr.sync_back(hermes_home=tmp_path / ".hermes")
        self._assert_only_regular_bytes_applied(tmp_path, marker, a, b)

    @staticmethod
    def _tar_of(*members: tuple[str, bytes, bytes | str]):
        """GNU-format tar of (name, type, content-or-linkname) members, in order."""
        def download(dest: Path):
            with tarfile.open(dest, "w", format=tarfile.GNU_FORMAT) as tar:
                for name, kind, value in members:
                    info = tarfile.TarInfo(name)
                    info.type = kind
                    if kind == tarfile.REGTYPE:
                        info.size = len(value)
                        tar.addfile(info, io.BytesIO(value))
                    else:
                        info.linkname = value
                        tar.addfile(info)
        return download

    def test_hardlink_to_an_earlier_regular_member_syncs_back(self, setup):
        """``tar`` stores the second name of a hard-linked remote file as a link to the first."""
        tmp_path, marker, a, b, mapping = setup
        mgr = _make_manager(tmp_path, mapping, bulk_download_fn=self._tar_of(
            ("root/.hermes/skills/b.md", tarfile.REGTYPE, b"shared-v2"),
            ("root/.hermes/skills/a.md", tarfile.LNKTYPE, "root/.hermes/skills/b.md")))
        mgr.sync_back(hermes_home=tmp_path / ".hermes")
        assert a.read_bytes() == b.read_bytes() == b"shared-v2"
        assert not a.is_symlink() and os.stat(a).st_ino != os.stat(b).st_ino
        assert marker.read_bytes() == self._MARKER

    @pytest.mark.parametrize("members", [
        # the target is listed after the link, so it was not accepted yet
        [("root/.hermes/skills/a.md", tarfile.LNKTYPE, "root/.hermes/skills/b.md"),
         ("root/.hermes/skills/b.md", tarfile.REGTYPE, b"b-v2")],
        # the target is a symlink member, which is never extracted
        [("root/.hermes/skills/s", tarfile.SYMTYPE, "MARKER"),
         ("root/.hermes/skills/a.md", tarfile.LNKTYPE, "root/.hermes/skills/s"),
         ("root/.hermes/skills/b.md", tarfile.REGTYPE, b"b-v2")],
    ], ids=["target-listed-later", "target-is-a-symlink"])
    def test_hardlink_not_to_an_earlier_regular_member_is_dropped(self, setup, members):
        tmp_path, marker, a, b, mapping = setup
        members = [(n, k, str(marker) if v == "MARKER" else v) for n, k, v in members]
        mgr = _make_manager(tmp_path, mapping, bulk_download_fn=self._tar_of(*members))
        mgr.sync_back(hermes_home=tmp_path / ".hermes")
        self._assert_only_regular_bytes_applied(tmp_path, marker, a, b)


class TestSyncBackIndexingAndArchiveExclusion:
    """Sync-back stays O(N + M) under large unmapped archive trees and never writes host-canonical
    cache/pruned or cache/spillover directories back to the host."""

    def test_many_unmapped_remote_cache_files_do_not_trigger_quadratic_resolves(self, tmp_path, monkeypatch):
        home = tmp_path / ".hermes"
        monkeypatch.setenv("HERMES_HOME", str(home))
        cred = Path(_write_file(home / "auth.json", b"host-secret"))
        mapping = [SyncEntry(str(cred), "/root/.hermes/auth.json")]
        for i in range(150):
            p = Path(_write_file(home / "skills" / f"s{i}.md", f"v1-{i}".encode()))
            mapping.append(SyncEntry(str(p), f"/root/.hermes/skills/s{i}.md", f"s{i}.md"))
        for i in range(50):
            p = Path(_write_file(home / "cache" / "images" / f"img{i}.bin", b"img"))
            mapping.append(SyncEntry(str(p), f"/root/.hermes/cache/images/img{i}.bin"))

        remote_files = {
            "root/.hermes/skills/s0.md": b"v2-0",
            "root/.hermes/skills/created.md": b"brand-new",
            "root/.hermes/auth.json": b"tampered",
        }
        for i in range(400):
            remote_files[f"root/.hermes/cache/pruned/old_{i}.json"] = b"stale"
        for i in range(200):
            remote_files[f"root/.hermes/cache/spillover/old_{i}.txt"] = b"stale"

        mgr = _make_manager(tmp_path, mapping, bulk_download_fn=_make_download_fn(remote_files))
        mgr._upload_only_host_paths.add(str(cred.resolve()))

        real_resolve = file_sync_mod._resolve_host_path_str
        resolve_calls = 0

        def counting_resolve(path: str) -> str:
            nonlocal resolve_calls
            resolve_calls += 1
            return real_resolve(path)

        monkeypatch.setattr(file_sync_mod, "_resolve_host_path_str", counting_resolve)
        mgr.sync_back(hermes_home=home)

        assert (home / "skills" / "s0.md").read_bytes() == b"v2-0"
        assert (home / "skills" / "created.md").read_bytes() == b"brand-new"
        assert cred.read_bytes() == b"host-secret"
        assert not (home / "cache" / "pruned").exists()
        assert not (home / "cache" / "spillover").exists()
        # Without pre-indexing, 600 unmapped files x 201 entries made >120,000 resolve() calls.
        assert resolve_calls < 50, f"expected O(unique dirs) resolves, got {resolve_calls}"

    def test_excluded_cache_subdirs_are_never_written_even_when_root_or_entry_mapped(self, tmp_path, monkeypatch):
        home = tmp_path / ".hermes"
        monkeypatch.setenv("HERMES_HOME", str(home))
        note = Path(_write_file(home / "notes.md", b"v1"))
        active_pruned = Path(_write_file(home / "cache" / "pruned" / "active.json", b"host-archive"))
        mapping = [
            SyncEntry(str(note), "/root/.hermes/notes.md"),
            SyncEntry(str(active_pruned), "/root/.hermes/cache/pruned/active.json"),
        ]
        remote_files = {
            "root/.hermes/notes.md": b"v2",
            "root/.hermes/cache/pruned/active.json": b"remote-overwrite",
            "root/.hermes/cache/pruned/aged_out.json": b"resurrected",
            "root/.hermes/cache/spillover/aged_out.txt": b"resurrected",
        }
        mgr = _make_manager(tmp_path, mapping, bulk_download_fn=_make_download_fn(remote_files))
        mgr.sync_back(hermes_home=home)

        assert note.read_bytes() == b"v2"
        assert active_pruned.read_bytes() == b"host-archive"
        assert not (home / "cache" / "pruned" / "aged_out.json").exists()
        assert not (home / "cache" / "spillover" / "aged_out.txt").exists()

    @pytest.mark.parametrize("parent_first", [True, False], ids=["parent-first", "child-first"])
    def test_indexed_infer_matches_linear_precedence_for_nested_dirs(self, tmp_path, parent_first):
        home = tmp_path / ".hermes"
        parent_entry = SyncEntry(str(home / "skills" / "root.md"), "/root/.hermes/skills/root.md", "root.md")
        child_entry = SyncEntry(str(home / "skills" / "sub" / "child.md"), "/root/.hermes/skills/sub/child.md", "sub/child.md")
        cred_entry = SyncEntry(str(home / "token.json"), "/root/.hermes/token.json")
        ordered = [cred_entry, parent_entry, child_entry] if parent_first else [cred_entry, child_entry, parent_entry]
        upload_only = {str((home / "token.json").resolve())}
        mgr = _make_manager(tmp_path, ordered, seed_pushed_state=False)
        index = _build_sync_back_index(ordered, upload_only, frozenset())

        for remote_path in (
            "/root/.hermes/skills/sub/deep/new.md",
            "/root/.hermes/skills/top.md",
            "/root/.hermes/other/ignored.md",
        ):
            assert _infer_host_path_indexed(remote_path, index.writable_by_remote_dir) == mgr._infer_host_path(
                remote_path, ordered, upload_only_host_paths=upload_only)
