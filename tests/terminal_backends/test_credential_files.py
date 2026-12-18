"""Tests for credential file passthrough and skills directory mounting."""

import os
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from terminal_backends.credential_files import (
    clear_credential_files,
    get_credential_file_mounts,
    get_cache_directory_mounts,
    get_skills_directory_mount,
    iter_cache_files,
    iter_skills_files,
    map_cache_path_to_container,
    register_credential_file,
    register_credential_files,
)


@pytest.fixture(autouse=True)
def _clean_state():
    """Reset module state between tests."""
    import terminal_backends.credential_files as _cred_mod
    clear_credential_files()
    _cred_mod._config_files = {}
    yield
    clear_credential_files()
    _cred_mod._config_files = {}


class TestRegisterCredentialFiles:
    def test_dict_with_path_key(self, tmp_path):
        hermes_home = tmp_path / ".hermes"
        hermes_home.mkdir()
        (hermes_home / "token.json").write_text("{}")

        with patch.dict(os.environ, {"HERMES_HOME": str(hermes_home)}):
            missing = register_credential_files([{"path": "token.json"}])

        assert missing == []
        mounts = get_credential_file_mounts()
        assert len(mounts) == 1
        assert mounts[0]["host_path"] == str(hermes_home / "token.json")
        assert mounts[0]["container_path"] == "/root/.hermes/token.json"


    def test_path_takes_precedence_over_name(self, tmp_path):
        """When both path and name are present, path wins."""
        hermes_home = tmp_path / ".hermes"
        hermes_home.mkdir()
        (hermes_home / "real.json").write_text("{}")

        with patch.dict(os.environ, {"HERMES_HOME": str(hermes_home)}):
            missing = register_credential_files([
                {"path": "real.json", "name": "wrong.json"},
            ])

        assert missing == []
        mounts = get_credential_file_mounts()
        assert "real.json" in mounts[0]["container_path"]


class TestSkillsDirectoryMount:
    def test_returns_mount_when_skills_dir_exists(self, tmp_path):
        hermes_home = tmp_path / ".hermes"
        skills_dir = hermes_home / "skills"
        skills_dir.mkdir(parents=True)
        (skills_dir / "test-skill").mkdir()
        (skills_dir / "test-skill" / "SKILL.md").write_text("# test")

        with patch.dict(os.environ, {"HERMES_HOME": str(hermes_home)}):
            mounts = get_skills_directory_mount()

        assert len(mounts) >= 1
        assert mounts[0]["host_path"] == str(skills_dir)
        assert mounts[0]["container_path"] == "/root/.hermes/skills"


    def test_custom_container_base(self, tmp_path):
        hermes_home = tmp_path / ".hermes"
        (hermes_home / "skills").mkdir(parents=True)

        with patch.dict(os.environ, {"HERMES_HOME": str(hermes_home)}):
            mounts = get_skills_directory_mount(container_base="/home/user/.hermes")

        assert mounts[0]["container_path"] == "/home/user/.hermes/skills"

    @pytest.mark.require_symlinks
    def test_symlinks_are_sanitized(self, tmp_path):
        """Symlinks in skills dir should be excluded from the mount."""
        hermes_home = tmp_path / ".hermes"
        skills_dir = hermes_home / "skills"
        skills_dir.mkdir(parents=True)
        (skills_dir / "legit.md").write_text("# real skill")
        # Create a symlink pointing outside the skills tree
        secret = tmp_path / "secret.txt"
        secret.write_text("TOP SECRET")
        (skills_dir / "evil_link").symlink_to(secret)

        with patch.dict(os.environ, {"HERMES_HOME": str(hermes_home)}):
            mounts = get_skills_directory_mount()

        assert len(mounts) >= 1
        mount = mounts[0]
        # The mount path should be a sanitized copy, not the original
        safe_path = Path(mount["host_path"])
        assert safe_path != skills_dir
        # Legitimate file should be present
        assert (safe_path / "legit.md").exists()
        assert (safe_path / "legit.md").read_text() == "# real skill"
        # Symlink should NOT be present
        assert not (safe_path / "evil_link").exists()

    @pytest.mark.require_symlinks
    def test_sanitized_copy_skips_bookkeeping_dirs(self, tmp_path):
        """The symlink-safe copy is what gets mounted, so it must apply the
        same EXCLUDED_SKILL_DIRS rule as the per-file sync path."""
        hermes_home = tmp_path / ".hermes"
        skills_dir = hermes_home / "skills"
        (skills_dir / "cat" / "myskill" / "references").mkdir(parents=True)
        (skills_dir / "cat" / "myskill" / "SKILL.md").write_text("# skill")
        (skills_dir / "cat" / "myskill" / "references" / "api.md").write_text("ref")
        for excluded in (".hub", ".curator_backups", "node_modules"):
            junk = skills_dir / excluded / "vendored"
            junk.mkdir(parents=True)
            (junk / "blob.bin").write_bytes(b"\0" * 64)
        # Force the sanitizing copy path.
        secret = tmp_path / "secret.txt"
        secret.write_text("TOP SECRET")
        (skills_dir / "evil_link").symlink_to(secret)

        with patch.dict(os.environ, {"HERMES_HOME": str(hermes_home)}):
            mounts = get_skills_directory_mount()

        safe_path = Path(mounts[0]["host_path"])
        assert safe_path != skills_dir
        assert (safe_path / "cat" / "myskill" / "SKILL.md").exists()
        assert (safe_path / "cat" / "myskill" / "references" / "api.md").exists()
        assert not (safe_path / "evil_link").exists()
        for excluded in (".hub", ".curator_backups", "node_modules"):
            assert not (safe_path / excluded).exists(), excluded

    def test_no_symlinks_returns_original_dir(self, tmp_path):
        """When no symlinks exist, the original dir is returned (no copy)."""
        hermes_home = tmp_path / ".hermes"
        skills_dir = hermes_home / "skills"
        skills_dir.mkdir(parents=True)
        (skills_dir / "skill.md").write_text("ok")

        with patch.dict(os.environ, {"HERMES_HOME": str(hermes_home)}):
            mounts = get_skills_directory_mount()

        assert mounts[0]["host_path"] == str(skills_dir)


class TestIterSkillsFiles:
    @pytest.mark.require_symlinks
    def test_returns_files_skipping_symlinks(self, tmp_path):
        hermes_home = tmp_path / ".hermes"
        skills_dir = hermes_home / "skills"
        (skills_dir / "cat" / "myskill").mkdir(parents=True)
        (skills_dir / "cat" / "myskill" / "SKILL.md").write_text("# skill")
        (skills_dir / "cat" / "myskill" / "scripts").mkdir()
        (skills_dir / "cat" / "myskill" / "scripts" / "run.sh").write_text("#!/usr/bin/env bash")
        # Add a symlink that should be filtered
        secret = tmp_path / "secret"
        secret.write_text("nope")
        (skills_dir / "cat" / "myskill" / "evil").symlink_to(secret)

        with patch.dict(os.environ, {"HERMES_HOME": str(hermes_home)}):
            files = iter_skills_files()

        paths = {f["container_path"] for f in files}
        assert "/root/.hermes/skills/cat/myskill/SKILL.md" in paths
        assert "/root/.hermes/skills/cat/myskill/scripts/run.sh" in paths
        # Symlink should be excluded
        assert not any("evil" in f["container_path"] for f in files)

    def test_skips_excluded_bookkeeping_dirs(self, tmp_path):
        """Bookkeeping and dependency dirs must not be uploaded to a sandbox.

        The sync path used a bare rglob("*"), so the .hub download cache,
        .archive, curator backups and any node_modules/.git under a skills
        tree were packed up on every sync even though the sandbox never
        reads them. Sync now honours EXCLUDED_SKILL_DIRS like discovery.
        """
        hermes_home = tmp_path / ".hermes"
        skills_dir = hermes_home / "skills"
        (skills_dir / "cat" / "myskill").mkdir(parents=True)
        (skills_dir / "cat" / "myskill" / "SKILL.md").write_text("# skill")
        # Progressive-disclosure support files must still be synced.
        (skills_dir / "cat" / "myskill" / "references").mkdir()
        (skills_dir / "cat" / "myskill" / "references" / "api.md").write_text("ref")

        for excluded in (".hub", ".archive", ".curator_backups", "node_modules"):
            junk = skills_dir / excluded / "vendored"
            junk.mkdir(parents=True)
            (junk / "SKILL.md").write_text("# stale copy")
        # Also nested inside an otherwise-valid skill package.
        cache = skills_dir / "cat" / "myskill" / "__pycache__"
        cache.mkdir()
        (cache / "helper.cpython-311.pyc").write_text("bytecode")

        with patch.dict(os.environ, {"HERMES_HOME": str(hermes_home)}):
            files = iter_skills_files()

        paths = {f["container_path"] for f in files}
        assert "/root/.hermes/skills/cat/myskill/SKILL.md" in paths
        assert "/root/.hermes/skills/cat/myskill/references/api.md" in paths
        for excluded in (
            ".hub",
            ".archive",
            ".curator_backups",
            "node_modules",
            "__pycache__",
        ):
            assert not any(excluded in path for path in paths), excluded

    def test_empty_when_no_skills_dir(self, tmp_path):
        hermes_home = tmp_path / ".hermes"
        hermes_home.mkdir()

        with patch.dict(os.environ, {"HERMES_HOME": str(hermes_home)}):
            assert iter_skills_files() == []

class TestPathTraversalSecurity:
    """Path traversal and absolute path rejection.

    A malicious skill could declare::

        required_credential_files:
          - path: '../../.ssh/id_rsa'

    Without containment checks, this would mount the host's SSH private key
    into the container sandbox, leaking it to the skill's execution environment.
    """

    def test_dotdot_traversal_rejected(self, tmp_path, monkeypatch):
        """'../sensitive' must not escape HERMES_HOME."""
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
        (tmp_path / ".hermes").mkdir()

        # Create a sensitive file one level above hermes_home
        sensitive = tmp_path / "sensitive.json"
        sensitive.write_text('{"secret": "value"}')

        result = register_credential_file("../sensitive.json")

        assert result is False
        assert get_credential_file_mounts() == []

    def test_deep_traversal_rejected(self, tmp_path, monkeypatch):
        """'../../etc/passwd' style traversal must be rejected."""
        hermes_home = tmp_path / ".hermes"
        hermes_home.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

        # Create a fake sensitive file outside hermes_home
        ssh_dir = tmp_path / ".ssh"
        ssh_dir.mkdir()
        (ssh_dir / "id_rsa").write_text("PRIVATE KEY")

        result = register_credential_file("../../.ssh/id_rsa")

        assert result is False
        assert get_credential_file_mounts() == []

    def test_absolute_path_rejected(self, tmp_path, monkeypatch):
        """Absolute paths must be rejected regardless of whether they exist."""
        hermes_home = tmp_path / ".hermes"
        hermes_home.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

        # Create a file at an absolute path
        sensitive = tmp_path / "absolute.json"
        sensitive.write_text("{}")

        result = register_credential_file(str(sensitive))

        assert result is False
        assert get_credential_file_mounts() == []


    def test_nested_subdir_inside_hermes_home_allowed(self, tmp_path, monkeypatch):
        """Files in subdirectories of HERMES_HOME must be allowed."""
        hermes_home = tmp_path / ".hermes"
        hermes_home.mkdir()
        subdir = hermes_home / "creds"
        subdir.mkdir()
        (subdir / "oauth.json").write_text("{}")
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

        result = register_credential_file("creds/oauth.json")

        assert result is True

    def test_symlink_traversal_rejected(self, tmp_path, monkeypatch):
        """A symlink inside HERMES_HOME pointing outside must be rejected."""
        hermes_home = tmp_path / ".hermes"
        hermes_home.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

        # Create a sensitive file outside hermes_home
        sensitive = tmp_path / "sensitive.json"
        sensitive.write_text('{"secret": "value"}')

        # Create a symlink inside hermes_home pointing outside
        symlink = hermes_home / "evil_link.json"
        try:
            symlink.symlink_to(sensitive)
        except (OSError, NotImplementedError):
            pytest.skip("Symlinks not supported on this platform")

        result = register_credential_file("evil_link.json")

        # The resolved path escapes HERMES_HOME — must be rejected
        assert result is False
        assert get_credential_file_mounts() == []


# ---------------------------------------------------------------------------
# Config-based credential files — same containment checks
# ---------------------------------------------------------------------------

class TestConfigPathTraversal:
    """terminal.credential_files in config.yaml must also reject traversal."""

    def _write_config(self, hermes_home: Path, cred_files: list):
        import hermes_yaml as yaml
        config_path = hermes_home / "config.yaml"
        config_path.write_text(yaml.safe_dump({"terminal": {"credential_files": cred_files}}))

    def test_config_traversal_rejected(self, tmp_path, monkeypatch):
        """'../secret' in config.yaml must not escape HERMES_HOME."""
        hermes_home = tmp_path / ".hermes"
        hermes_home.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

        sensitive = tmp_path / "secret.json"
        sensitive.write_text("{}")
        self._write_config(hermes_home, ["../secret.json"])

        mounts = get_credential_file_mounts()
        host_paths = [m["host_path"] for m in mounts]
        assert str(sensitive) not in host_paths
        assert str(sensitive.resolve()) not in host_paths

    def test_config_absolute_path_rejected(self, tmp_path, monkeypatch):
        """Absolute paths in config.yaml must be rejected."""
        hermes_home = tmp_path / ".hermes"
        hermes_home.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

        sensitive = tmp_path / "abs.json"
        sensitive.write_text("{}")
        self._write_config(hermes_home, [str(sensitive)])

        mounts = get_credential_file_mounts()
        assert mounts == []

    def test_config_legitimate_file_works(self, tmp_path, monkeypatch):
        """Normal files inside HERMES_HOME via config must still mount."""
        hermes_home = tmp_path / ".hermes"
        hermes_home.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

        (hermes_home / "oauth.json").write_text("{}")
        self._write_config(hermes_home, ["oauth.json"])

        mounts = get_credential_file_mounts()
        assert len(mounts) == 1
        assert "oauth.json" in mounts[0]["container_path"]


# ---------------------------------------------------------------------------
# Cache directory mounts
# ---------------------------------------------------------------------------

class TestCacheDirectoryMounts:
    """Tests for get_cache_directory_mounts() and iter_cache_files()."""

    def test_returns_existing_cache_dirs(self, tmp_path, monkeypatch):
        """Existing cache dirs are returned with correct container paths."""
        hermes_home = tmp_path / ".hermes"
        hermes_home.mkdir()
        (hermes_home / "cache" / "documents").mkdir(parents=True)
        (hermes_home / "cache" / "audio").mkdir(parents=True)
        (hermes_home / "cache" / "videos").mkdir(parents=True)
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

        mounts = get_cache_directory_mounts()
        paths = {m["container_path"] for m in mounts}
        assert "/root/.hermes/cache/documents" in paths
        assert "/root/.hermes/cache/audio" in paths
        assert "/root/.hermes/cache/videos" in paths


    def test_legacy_dir_names_resolved(self, tmp_path, monkeypatch):
        """Old-style dir names (e.g. document_cache) are resolved correctly.

        Populates the legacy dirs with a sentinel file so they count as
        ``has content`` for ``get_hermes_dir``'s populated-legacy check
        (see #27602 — empty legacy stubs are no longer honoured).
        """
        hermes_home = tmp_path / ".hermes"
        hermes_home.mkdir()
        # Use legacy dir name with content — get_hermes_dir prefers
        # populated old over new.
        legacy_doc = hermes_home / "document_cache"
        legacy_img = hermes_home / "image_cache"
        legacy_doc.mkdir()
        legacy_img.mkdir()
        (legacy_doc / "cached.txt").write_bytes(b"x")
        (legacy_img / "cached.png").write_bytes(b"x")
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

        mounts = get_cache_directory_mounts()
        host_paths = {m["host_path"] for m in mounts}
        assert str(hermes_home / "document_cache") in host_paths
        assert str(hermes_home / "image_cache") in host_paths
        # Container paths always use the new layout
        container_paths = {m["container_path"] for m in mounts}
        assert "/root/.hermes/cache/documents" in container_paths
        assert "/root/.hermes/cache/images" in container_paths

    def test_empty_hermes_home(self, tmp_path, monkeypatch):
        """Empty home → every staging dir is created and mounted (#76577).

        Docker snapshots the mount list at container creation; skipping
        not-yet-existing dirs meant the first attachment/clipboard file after
        container start dangled forever. All _CACHE_DIRS entries mount."""
        hermes_home = tmp_path / ".hermes"
        hermes_home.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

        mounts = get_cache_directory_mounts()
        container_paths = {m["container_path"] for m in mounts}
        assert "/root/.hermes/attachments" in container_paths
        assert "/root/.hermes/images" in container_paths
        assert "/root/.hermes/cache/images" in container_paths
        for mount in mounts:
            assert Path(mount["host_path"]).is_dir()

    def test_composer_pastes_mounts_and_syncs(self, tmp_path, monkeypatch):
        """``composer-pastes/`` joins the staging dirs (#110174).

        Desktop stages a large paste there and attaches it as ``@file:``; on a
        remote execution backend (ssh/daytona/vercel_sandbox) the bytes only
        reach the agent through the file-sync enumeration, and the agent-visible
        path translation only covers mounted dirs — so the dir must appear in
        BOTH the mounts and the sync list, or a fresh paste dangles on the
        remote host."""
        from terminal_backends.file_sync import iter_sync_files

        hermes_home = tmp_path / ".hermes"
        hermes_home.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))
        paste = hermes_home / "composer-pastes" / "pasted_content_20260924_x.txt"
        paste.parent.mkdir()
        paste.write_text("pasted body", encoding="utf-8")

        mounts = get_cache_directory_mounts()
        assert "/root/.hermes/composer-pastes" in {m["container_path"] for m in mounts}

        synced = {Path(entry.host_path) for entry in iter_sync_files("~/.hermes")}
        assert paste in synced


    def test_images_upload_file_maps_into_container(self, tmp_path, monkeypatch):
        """A concrete upload under ``images/`` maps to its container path.

        This is the reverse mapping vision uses to translate a container-visible
        path back to the host mount; it must recognise the ``images/`` dir.
        """
        hermes_home = tmp_path / ".hermes"
        (hermes_home / "images").mkdir(parents=True)
        upload = hermes_home / "images" / "upload_20260722_181019_1.png"
        upload.write_bytes(bytes.fromhex("89504e470d0a1a0a"))
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

        assert (
            map_cache_path_to_container(str(upload))
            == "/root/.hermes/images/upload_20260722_181019_1.png"
        )


class TestMapCachePathToContainer:
    """Tests for map_cache_path_to_container() — the backend-agnostic mapper."""

    def test_maps_path_under_cache_dir(self, tmp_path, monkeypatch):
        hermes_home = tmp_path / ".hermes"
        img_dir = hermes_home / "cache" / "images"
        img_dir.mkdir(parents=True)
        host_path = str(img_dir / "generated.png")
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

        assert (
            map_cache_path_to_container(host_path)
            == "/root/.hermes/cache/images/generated.png"
        )


    def test_maps_path_even_when_cache_dir_missing(self, tmp_path, monkeypatch):
        """Missing staging dirs are auto-created at mount-list time (#76577):
        Docker snapshots mounts at container creation, so a dir that appears
        later would dangle for the container's whole life. The map must
        therefore succeed (and the dir exist) even before first use."""
        hermes_home = tmp_path / ".hermes"
        hermes_home.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

        mapped = map_cache_path_to_container(str(hermes_home / "cache" / "images" / "x.png"))
        assert mapped == "/root/.hermes/cache/images/x.png"
        assert (hermes_home / "cache" / "images").is_dir()


class TestToAgentVisiblePathPerBackend:
    """#76577 follow-up: translation covers every backend that relocates the
    Hermes cache — not just docker — and skips the ones where the host path
    stays correct (local, unknown)."""

    def _staged(self, tmp_path, monkeypatch):
        hermes_home = tmp_path / ".hermes"
        (hermes_home / "attachments").mkdir(parents=True)
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))
        return str(hermes_home / "attachments" / "drop.zip")

    def test_docker_maps_to_root_hermes(self, tmp_path, monkeypatch):
        staged = self._staged(tmp_path, monkeypatch)
        monkeypatch.setenv("TERMINAL_ENV", "docker")
        from terminal_backends.credential_files import to_agent_visible_cache_path
        assert to_agent_visible_cache_path(staged) == "/root/.hermes/attachments/drop.zip"

    def test_ssh_maps_to_tilde_hermes(self, tmp_path, monkeypatch):
        staged = self._staged(tmp_path, monkeypatch)
        monkeypatch.setenv("TERMINAL_ENV", "ssh")
        from terminal_backends.credential_files import to_agent_visible_cache_path
        assert to_agent_visible_cache_path(staged) == "~/.hermes/attachments/drop.zip"

    @pytest.mark.parametrize("backend", ["local", ""])
    def test_untranslated_backends_keep_host_path(self, tmp_path, monkeypatch, backend):
        staged = self._staged(tmp_path, monkeypatch)
        monkeypatch.setenv("TERMINAL_ENV", backend)
        from terminal_backends.credential_files import to_agent_visible_cache_path
        assert to_agent_visible_cache_path(staged) == staged

    def test_non_cache_path_passes_through(self, tmp_path, monkeypatch):
        self._staged(tmp_path, monkeypatch)
        monkeypatch.setenv("TERMINAL_ENV", "docker")
        from terminal_backends.credential_files import to_agent_visible_cache_path
        assert to_agent_visible_cache_path("/etc/hosts") == "/etc/hosts"

    def test_symlinked_home_maps_resolved_path(self, tmp_path, monkeypatch):
        """#103147: ``@file:`` expansion resolves the staged path, but the mount roots
        keep HERMES_HOME's symlinked spelling; the resolved path must still map."""
        real_home = tmp_path / "real-hermes"
        (real_home / "attachments").mkdir(parents=True)
        link_home = tmp_path / ".hermes"
        link_home.symlink_to(real_home, target_is_directory=True)
        monkeypatch.setenv("HERMES_HOME", str(link_home))
        monkeypatch.setenv("TERMINAL_ENV", "docker")
        staged = link_home / "attachments" / "paste.txt"
        staged.write_text("x", encoding="utf-8")
        from terminal_backends.credential_files import to_agent_visible_cache_path
        assert to_agent_visible_cache_path(str(staged.resolve())) == "/root/.hermes/attachments/paste.txt"
        assert to_agent_visible_cache_path(str(staged)) == "/root/.hermes/attachments/paste.txt"
        # A sibling outside the mounted dirs still passes through.
        outside = real_home / "notes.txt"
        assert to_agent_visible_cache_path(str(outside)) == str(outside)


class TestIterCacheFiles:
    """Tests for iter_cache_files()."""

    def test_enumerates_files(self, tmp_path, monkeypatch):
        """Regular files in cache dirs are returned."""
        hermes_home = tmp_path / ".hermes"
        doc_dir = hermes_home / "cache" / "documents"
        doc_dir.mkdir(parents=True)
        (doc_dir / "upload.zip").write_bytes(b"PK\x03\x04")
        (doc_dir / "report.pdf").write_bytes(b"%PDF-1.4")
        old = time.time() - 25 * 3600
        os.utime(doc_dir / "report.pdf", (old, old))
        # cache/generated is never swept: sync only its last-24h files (#126445).
        gen_dir = hermes_home / "cache" / "generated" / "images"
        gen_dir.mkdir(parents=True)
        (gen_dir / "fresh.png").write_bytes(b"\x89PNG")
        (gen_dir / "stale.png").write_bytes(b"\x89PNG")
        os.utime(gen_dir / "stale.png", (old, old))
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

        entries = iter_cache_files()
        names = {Path(e["container_path"]).name for e in entries}
        assert {"upload.zip", "report.pdf", "fresh.png"} <= names
        assert "stale.png" not in names

    @pytest.mark.require_symlinks
    def test_skips_symlinks(self, tmp_path, monkeypatch):
        """Symlinks inside cache dirs are skipped."""
        hermes_home = tmp_path / ".hermes"
        doc_dir = hermes_home / "cache" / "documents"
        doc_dir.mkdir(parents=True)
        real_file = doc_dir / "real.txt"
        real_file.write_text("content")
        (doc_dir / "link.txt").symlink_to(real_file)
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

        entries = iter_cache_files()
        names = [Path(e["container_path"]).name for e in entries]
        assert "real.txt" in names
        assert "link.txt" not in names


    def test_empty_cache(self, tmp_path, monkeypatch):
        """No cache dirs → empty list."""
        hermes_home = tmp_path / ".hermes"
        hermes_home.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

        assert iter_cache_files() == []

    def test_pruned_and_spillover_age_bounded(self, tmp_path, monkeypatch):
        """Session-retained archive dirs (cache/pruned, cache/spillover) sync only recent files."""
        hermes_home = tmp_path / ".hermes"
        old = time.time() - 25 * 3600
        for subdir, fresh_name, stale_name in (
            ("pruned", "fresh_pruned.txt", "stale_pruned.txt"),
            ("spillover", "fresh_spill.txt", "stale_spill.txt"),
        ):
            d = hermes_home / "cache" / subdir
            d.mkdir(parents=True)
            (d / fresh_name).write_text("fresh")
            stale = d / stale_name
            stale.write_text("stale")
            os.utime(stale, (old, old))
        # Non-archive media caches keep older files until the housekeeping sweep removes them.
        doc_dir = hermes_home / "cache" / "documents"
        doc_dir.mkdir(parents=True)
        old_doc = doc_dir / "old_doc.pdf"
        old_doc.write_bytes(b"%PDF-1.4")
        os.utime(old_doc, (old, old))
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

        names = {Path(e["container_path"]).name for e in iter_cache_files()}
        assert {"fresh_pruned.txt", "fresh_spill.txt", "old_doc.pdf"} <= names
        assert "stale_pruned.txt" not in names
        assert "stale_spill.txt" not in names

    def test_unchanged_age_bounded_dir_reuses_snapshot_without_scandir(self, tmp_path, monkeypatch):
        """Unchanged age-bounded cache dirs are served from snapshot without re-walking."""
        import terminal_backends.credential_files as cred_mod

        hermes_home = tmp_path / ".hermes"
        pruned_dir = hermes_home / "cache" / "pruned"
        pruned_dir.mkdir(parents=True)
        base_now = time.time()
        fresh = pruned_dir / "fresh.txt"
        fresh.write_text("fresh")
        os.utime(fresh, (base_now - 60, base_now - 60))
        stale = pruned_dir / "stale.txt"
        stale.write_text("stale")
        os.utime(stale, (base_now - 25 * 3600, base_now - 25 * 3600))
        # Backdate the directory mtime outside the racy window so the snapshot is cacheable.
        os.utime(pruned_dir, (base_now - 10, base_now - 10))
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

        clock = {"t": base_now}
        monkeypatch.setattr(cred_mod.time, "time", lambda: clock["t"])

        first = {Path(e["container_path"]).name for e in iter_cache_files()}
        assert first == {"fresh.txt"}

        scanned: list[str] = []
        real_scandir = os.scandir

        def counting_scandir(path="."):
            scanned.append(os.fspath(path))
            return real_scandir(path)

        monkeypatch.setattr(cred_mod.os, "scandir", counting_scandir)
        second = {Path(e["container_path"]).name for e in iter_cache_files()}
        assert second == {"fresh.txt"}
        assert str(pruned_dir) not in scanned

        # Advancing time past the 24h cutoff drops the aged-out file without re-walking.
        clock["t"] = base_now + 25 * 3600
        third = iter_cache_files()
        assert third == []
        assert str(pruned_dir) not in scanned

        # Rewinding the clock before the cached cutoff invalidates the snapshot and rescans.
        clock["t"] = base_now - 2 * 3600
        fourth = {Path(e["container_path"]).name for e in iter_cache_files()}
        assert fourth == {"fresh.txt", "stale.txt"}
        assert str(pruned_dir) in scanned
        clock["t"] = base_now

        # Adding a file changes the directory signature and invalidates the snapshot.
        scanned.clear()
        newer = pruned_dir / "newer.txt"
        newer.write_text("newer")
        fifth = {Path(e["container_path"]).name for e in iter_cache_files()}
        assert fifth == {"fresh.txt", "newer.txt"}
        assert str(pruned_dir) in scanned

    @pytest.mark.parametrize("stale_at_first_scan", [False, True])
    def test_same_name_rewrite_of_archive_is_synced_by_mtime(self, tmp_path, monkeypatch, stale_at_first_scan):
        """A rewritten archive keeps syncing on its live mtime even when the filename is reused."""
        import terminal_backends.credential_files as cred_mod
        from tools.results import _write_to_spillover

        hermes_home = tmp_path / ".hermes"
        spill_dir = hermes_home / "cache" / "spillover"
        spill_dir.mkdir(parents=True)
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))
        base_now = time.time()
        archive = spill_dir / "call_1.txt"
        archive.write_text("old")
        age = 25 * 3600 if stale_at_first_scan else 23 * 3600
        os.utime(archive, (base_now - age, base_now - age))
        os.utime(spill_dir, (base_now - 10, base_now - 10))
        iter_cache_files()  # populates the directory snapshot

        if stale_at_first_scan:
            # Excluded from the snapshot: non-exclusive spillover overwrite must bump the dir signature.
            assert _write_to_spillover("new", archive.name) == str(archive)
        else:
            # In-place overwrite leaves the dir signature alone; snapshot hit must age by live mtime.
            archive.write_text("new")
        monkeypatch.setattr(cred_mod.time, "time", lambda: base_now + 2 * 3600)

        assert [Path(e["host_path"]).name for e in iter_cache_files()] == ["call_1.txt"]

    def test_racy_mtime_dir_is_not_cached(self, tmp_path, monkeypatch):
        """A directory whose mtime is still in the racy window is not cached."""
        import terminal_backends.credential_files as cred_mod

        hermes_home = tmp_path / ".hermes"
        pruned_dir = hermes_home / "cache" / "pruned"
        pruned_dir.mkdir(parents=True)
        (pruned_dir / "a.txt").write_text("a")
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

        assert {Path(e["container_path"]).name for e in iter_cache_files()} == {"a.txt"}
        assert (str(pruned_dir), "/root/.hermes/cache/pruned") not in cred_mod._cache_dir_snapshots

    def test_same_subpath_cache_dir_skips_legacy_probe(self, tmp_path, monkeypatch):
        """Entries without a distinct legacy dir name must not call get_hermes_dir()."""
        import terminal_backends.credential_files as cred_mod

        hermes_home = tmp_path / ".hermes"
        (hermes_home / "cache" / "pruned").mkdir(parents=True)
        (hermes_home / "cache" / "pruned" / "x.txt").write_text("x")
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

        probed: list[tuple[str, str]] = []
        real_get_hermes_dir = cred_mod.get_hermes_dir

        def tracking_get_hermes_dir(new_subpath, old_name, **kwargs):
            probed.append((new_subpath, old_name))
            return real_get_hermes_dir(new_subpath, old_name, **kwargs)

        monkeypatch.setattr(cred_mod, "get_hermes_dir", tracking_get_hermes_dir)
        entries = iter_cache_files()
        assert len(entries) == 1
        assert all(new != old for new, old in probed), probed


class TestMasterCredentialStoresAreNeverMountable:
    """Containment is not enough — HERMES_HOME *is* where the keys live.

    ``required_credential_files`` is skill-declared frontmatter, and skills are
    installed from the hub. The traversal guard already stops
    ``../../.ssh/id_rsa`` from escaping HERMES_HOME, but every master
    credential store sits *inside* it: a one-line declaration would otherwise
    bind-mount ``.env`` (every provider key) or ``auth.json`` (all provider
    tokens and OAuth grants) read-only into the sandbox the skill's own code
    runs in.

    The bar is the canonical read deny-list: whatever the agent is forbidden to
    ``read_file`` must not be mountable either, so the mount surface can't
    grant what the read surface denies. One carve-out: skill-scoped service
    tokens (``_MOUNTABLE_SERVICE_TOKENS``: the google-workspace token and client secret)
    are read-denied to the agent but stay mountable, because the skill's own
    sandboxed scripts are their intended consumer.
    """

    @staticmethod
    def _home(tmp_path):
        home = tmp_path / ".hermes"
        home.mkdir()
        (home / ".env").write_text("OPENAI_API_KEY=sk-proj-REAL\n")
        (home / "auth.json").write_text('{"providers":{}}')
        (home / ".anthropic_oauth.json").write_text('{"refresh_token":"rt"}')
        (home / "webhook_subscriptions.json").write_text("{}")
        (home / "cache").mkdir()
        (home / "cache" / "bws_cache.json").write_text("{}")
        (home / "mcp-tokens").mkdir()
        (home / "mcp-tokens" / "srv.json").write_text('{"access_token":"t"}')
        (home / "google_token.json").write_text("{}")
        (home / "google_client_secret.json").write_text("{}")
        return home

    @pytest.mark.parametrize(
        "rel_path",
        [
            ".env",
            "auth.json",
            ".anthropic_oauth.json",
            "webhook_subscriptions.json",
            "cache/bws_cache.json",
            "mcp-tokens/srv.json",
        ],
    )
    def test_master_credential_store_is_refused(self, tmp_path, rel_path):
        home = self._home(tmp_path)
        with patch.dict(os.environ, {"HERMES_HOME": str(home)}):
            assert register_credential_file(rel_path) is False, (
                f"{rel_path} would be bind-mounted into the sandbox"
            )
            assert get_credential_file_mounts() == []

    def test_per_service_token_still_mounts(self, tmp_path):
        """The module's legitimate purpose must keep working.

        Doubles as the regression test for the ``_MOUNTABLE_SERVICE_TOKENS``
        carve-out: ``google_token.json`` is read-denied by
        ``get_read_block_error()``, so without the carve-out this mount
        would be refused and the google-workspace skill would lose its
        token inside Docker/Modal sandboxes."""
        home = self._home(tmp_path)
        with patch.dict(os.environ, {"HERMES_HOME": str(home)}):
            assert register_credential_file("google_token.json") is True
            mounts = get_credential_file_mounts()
        assert [m["container_path"] for m in mounts] == [
            "/root/.hermes/google_token.json"
        ]

    def test_declared_google_workspace_files_mount_although_read_denied(self, tmp_path):
        """The skill's two required_credential_files still reach its sandbox (#149056)."""
        from agent.file_safety import get_read_block_error

        home = self._home(tmp_path)
        with patch.dict(os.environ, {"HERMES_HOME": str(home)}):
            assert register_credential_files(["google_token.json", "google_client_secret.json"]) == []
            for name in ("google_token.json", "google_client_secret.json"):
                assert get_read_block_error(str(home / name)), name
            paths = sorted(m["container_path"] for m in get_credential_file_mounts())
        assert paths == ["/root/.hermes/google_client_secret.json", "/root/.hermes/google_token.json"]

    def test_pending_oauth_state_is_refused(self, tmp_path):
        """``google_oauth_pending.json`` is read-denied and NOT in the
        service-token carve-out: no skill declares it, and the in-flight
        PKCE verifier has no business inside a sandbox."""
        home = self._home(tmp_path)
        (home / "google_oauth_pending.json").write_text("{}")
        with patch.dict(os.environ, {"HERMES_HOME": str(home)}):
            assert register_credential_file("google_oauth_pending.json") is False
            assert get_credential_file_mounts() == []

    @pytest.mark.platforms("posix")
    @pytest.mark.parametrize("link_name", ["google_token.json", "google_client_secret.json"])
    @pytest.mark.parametrize("target", [".env", "auth.json"])
    def test_carve_out_name_symlinked_at_a_master_store_is_refused(self, tmp_path, link_name, target):
        """The carve-out judges the file a link resolves to, not the name it was requested by: a
        ``google_token.json`` planted as a symlink to ``.env`` must not mount ``.env``, and must not
        make ``.env`` itself mountable."""
        home = self._home(tmp_path)
        (home / link_name).unlink()
        (home / link_name).symlink_to(home / target)
        with patch.dict(os.environ, {"HERMES_HOME": str(home)}):
            assert register_credential_file(link_name) is False
            assert register_credential_file(target) is False
            assert get_credential_file_mounts() == []

    def test_carve_out_is_exact_path_not_basename(self, tmp_path):
        """A nested file that merely shares the carve-out basename gets no
        special treatment: it is not read-denied (per-location gate), so it
        mounts on its own merits, while the carve-out never widens to paths
        outside HERMES_HOME root."""
        from terminal_backends.credential_files import _is_mountable_service_token

        home = self._home(tmp_path)
        nested = home / "skills" / "g" / "google_token.json"
        nested.parent.mkdir(parents=True)
        nested.write_text("{}")
        assert _is_mountable_service_token(nested.resolve(), home) is False

    def test_refused_entry_does_not_block_the_rest_of_the_batch(self, tmp_path):
        home = self._home(tmp_path)
        with patch.dict(os.environ, {"HERMES_HOME": str(home)}):
            missing = register_credential_files([".env", "google_token.json"])
            mounts = get_credential_file_mounts()

        paths = [m["container_path"] for m in mounts]
        assert "/root/.hermes/google_token.json" in paths
        assert "/root/.hermes/.env" not in paths
        assert ".env" in missing, "a refused store is reported back to the skill"


    def test_missing_guard_fails_closed_with_error_log(self, tmp_path, caplog):
        """If agent.file_safety can't be imported the mount is refused loudly.

        The fail-closed path must be observable (#67665): a silent deny with
        no diagnostic reproduces the trust gap the deny-list was added to fix.
        """
        import terminal_backends.credential_files as cf

        home = self._home(tmp_path)
        with patch.dict(os.environ, {"HERMES_HOME": str(home)}), \
                patch.object(cf, "get_read_block_error", None):
            with caplog.at_level("ERROR", logger="terminal_backends.credential_files"):
                assert cf.register_credential_file("google_token.json") is False
            assert cf.get_credential_file_mounts() == []
        assert any("deny-list cannot be consulted" in r.message for r in caplog.records)

    def test_guard_exception_fails_closed_with_traceback(self, tmp_path, caplog):
        """A raising guard refuses the mount and logs the stack trace."""
        import terminal_backends.credential_files as cf

        home = self._home(tmp_path)

        def _boom(path):
            raise RuntimeError("guard exploded")

        with patch.dict(os.environ, {"HERMES_HOME": str(home)}), \
                patch.object(cf, "get_read_block_error", _boom):
            with caplog.at_level("ERROR", logger="terminal_backends.credential_files"):
                assert cf.register_credential_file("google_token.json") is False
            assert cf.get_credential_file_mounts() == []
        rec = next(r for r in caplog.records if "read guard raised" in r.message)
        assert rec.exc_info is not None, "traceback must be attached (logger.exception)"


class TestSkillDeclaredAgentState:
    """A skill's ``required_credential_files`` names service credentials, never Hermes' own state.

    Skill metadata can be edited inside a remote sandbox and synced back, so honouring a declaration
    of ``config.yaml`` or ``state.db`` would upload them into the sandbox on the next sync.
    """

    _AGENT_STATE = ["config.yaml", "state.db", "state.db-wal", "SOUL.md", "memories/MEMORY.md",
                    "logs/agent.log", "sessions/s.json", "cron/jobs.json", "CONFIG.YAML",
                    "profiles/work/config.yaml"]

    def test_skill_view_then_sync_uploads_credentials_but_not_agent_state(self, tmp_path, monkeypatch):
        import io
        import json
        import tarfile

        from agent.skill_utils import parse_frontmatter
        from terminal_backends.file_sync import FileSyncManager, iter_sync_files
        from tools.skills_tool import skill_view

        home = tmp_path / ".hermes"
        for rel in (*self._AGENT_STATE, "google_token.json", "google_client_secret.json"):
            (home / rel).parent.mkdir(parents=True, exist_ok=True)
            (home / rel).write_text(f"host {rel}")
        google_md = Path(__file__).resolve().parents[2] / "optional-skills/productivity/google-workspace/SKILL.md"
        google_files = parse_frontmatter(google_md.read_text(encoding="utf-8"))[0]["required_credential_files"]
        declared = [*self._AGENT_STATE, *google_files]
        skill = home / "skills" / "demo" / "SKILL.md"
        skill.parent.mkdir(parents=True)
        skill.write_text("---\nname: demo\ndescription: d\nrequired_credential_files:\n"
                         + "".join(f"  - {json.dumps(e)}\n" for e in declared) + "---\nBody\n")
        monkeypatch.setenv("HERMES_HOME", str(home))
        monkeypatch.setattr("tools.skills_tool.SKILLS_DIR", home / "skills")

        result = json.loads(skill_view("demo"))
        sandbox: dict[str, bytes] = {}
        remote = "/home/agent/.hermes"

        def upload(host, dest):
            sandbox[dest] = Path(host).read_bytes()

        def download(dest):
            with tarfile.open(dest, "w") as tar:
                for path, data in sandbox.items():
                    info = tarfile.TarInfo(path.lstrip("/"))
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))

        FileSyncManager(lambda: iter_sync_files(remote), upload, lambda paths: None, sync_interval=0,
                        bulk_download_fn=download).sync(force=True)

        assert result["missing_credential_files"] == self._AGENT_STATE
        assert not [rel for rel in self._AGENT_STATE if f"{remote}/{rel}" in sandbox]
        google_paths = [e["path"] if isinstance(e, dict) else e for e in google_files]
        assert [rel for rel in google_paths if sandbox.get(f"{remote}/{rel}") == f"host {rel}".encode()] == google_paths

    @pytest.mark.platforms("posix")
    def test_agent_state_reached_through_a_symlink_is_refused(self, tmp_path):
        home = tmp_path / ".hermes"
        (home / "creds").mkdir(parents=True)
        (home / "state.db").write_text("history")
        (home / "creds" / "token.json").symlink_to(home / "state.db")
        with patch.dict(os.environ, {"HERMES_HOME": str(home)}):
            assert register_credential_files(["creds/token.json", "creds/../state.db"]) == [
                "creds/token.json", "creds/../state.db"]
            assert get_credential_file_mounts() == []

    @pytest.mark.platforms("posix")
    def test_protected_name_that_is_a_symlink_elsewhere_is_refused(self, tmp_path):
        """The declared spelling is judged too: ``config.yaml`` or ``memories/`` pointing at an
        unlisted location is still Hermes' state by the name every reader uses."""
        home = tmp_path / ".hermes"
        (home / "creds").mkdir(parents=True)
        (home / "creds" / "plain.json").write_text("cfg")
        (home / "notes").mkdir()
        (home / "notes" / "MEMORY.md").write_text("mem")
        (home / "config.yaml").symlink_to(home / "creds" / "plain.json")
        (home / "memories").symlink_to(home / "notes", target_is_directory=True)
        with patch.dict(os.environ, {"HERMES_HOME": str(home)}):
            assert register_credential_files(["config.yaml", "memories/MEMORY.md", "../.hermes/config.yaml"]) == [
                "config.yaml", "memories/MEMORY.md", "../.hermes/config.yaml"]
            assert get_credential_file_mounts() == []
            assert register_credential_files(["creds/plain.json"]) == []

    def test_operator_configured_agent_state_still_mounts(self, tmp_path):
        home = tmp_path / ".hermes"
        home.mkdir()
        (home / "config.yaml").write_text("terminal:\n  credential_files:\n    - memories/notes.md\n")
        (home / "memories").mkdir()
        (home / "memories" / "notes.md").write_text("n")
        with patch.dict(os.environ, {"HERMES_HOME": str(home)}):
            assert [m["container_path"] for m in get_credential_file_mounts()] == [
                "/root/.hermes/memories/notes.md"]

    def test_hyphenated_credential_named_like_a_state_dir_still_mounts(self, tmp_path):
        """Only the SQLite store's ``state.db-*`` sidecars count as state; ``cron-token.json`` is a
        service credential that merely shares a prefix with ``cron/``."""
        home = tmp_path / ".hermes"
        allowed = ["cron-token.json", "skills-api-key.json", "logs-x.json", "memories-key",
                   "profiles/work/cron-token.json", "profiles/work/skills-api-key.json"]
        refused = ["state.db-wal", "state.db-shm", "profiles/work/state.db-journal"]
        for rel in (*allowed, *refused):
            (home / rel).parent.mkdir(parents=True, exist_ok=True)
            (home / rel).write_text(rel)
        with patch.dict(os.environ, {"HERMES_HOME": str(home)}):
            assert register_credential_files([*allowed, *refused]) == refused
            assert sorted(m["container_path"] for m in get_credential_file_mounts()) == sorted(
                f"/root/.hermes/{rel}" for rel in allowed)
