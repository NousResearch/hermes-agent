"""MEDIA tags pointing into a remote terminal sandbox are fetched for delivery (#466).

The host cannot see files an agent writes inside an ssh/modal/daytona sandbox, so
``filter_media_delivery_paths`` used to drop them silently. With a remote backend active the path is
pulled through the environment's ``fetch_file`` into the document cache — after the SAME denylist
the host applies, so a sandbox path (or a symlink) at ``~/.ssh/...`` never crosses.
"""

from pathlib import Path

import pytest

from gateway import media_fetch
from gateway.platforms.base import BasePlatformAdapter
from terminal_backends.environment import BaseEnvironment, FileFetchError


class _FakeRemoteEnv:
    """Stands in for a live SSHEnvironment: a tiny remote filesystem + symlink table."""

    _remote_home = "/home/agent"

    def __init__(self):
        self.files = {"/home/agent/out/report.txt": b"hello from sandbox",
                      "/home/agent/.ssh/id_rsa": b"SECRET", "/home/agent/app/.ENV": b"API_KEY=SECRET"}
        self.links = {"/home/agent/out/innocent.txt": "/home/agent/.ssh/id_rsa",
                      "/home/agent/out/notes.txt": "/home/agent/app/.ENV"}
        self.fetched: list = []

    def fetch_realpath(self, remote_path):
        return self.links.get(remote_path, remote_path)

    def fetch_file(self, remote_path, local_dest, *, max_bytes):
        self.fetched.append(remote_path)
        if remote_path not in self.files:
            raise FileFetchError("missing")
        Path(local_dest).write_bytes(self.files[remote_path])


@pytest.fixture
def remote_env(monkeypatch, tmp_path):
    env = _FakeRemoteEnv()
    monkeypatch.setattr(media_fetch, "_active_remote_env", lambda: env)
    monkeypatch.setattr("gateway.platforms.base.DOCUMENT_CACHE_DIR", tmp_path / "cache" / "documents")
    monkeypatch.setattr("gateway.platforms.base.MEDIA_DELIVERY_SAFE_ROOTS", (tmp_path / "cache" / "documents",))
    return env


def test_sandbox_artifact_is_fetched_but_credentials_and_symlinks_to_them_are_not(remote_env):
    media = [("/home/agent/out/report.txt", False), ("/home/agent/out/innocent.txt", False),
             ("/home/agent/.ssh/id_rsa", False), ("~/out/report.txt", False)]
    delivered = BasePlatformAdapter.filter_media_delivery_paths(media)

    assert [Path(p).read_bytes() for p, _ in delivered] == [b"hello from sandbox", b"hello from sandbox"]
    # The delivered copy keeps the sandbox file's own name (adapters send the basename as the
    # attachment name); each fetch gets its own folder, so two fetches of one name do not collide.
    assert [Path(p).name for p, _ in delivered] == ["report.txt", "report.txt"]
    assert all(Path(p).parent.name.startswith("remote_") for p, _ in delivered)
    assert delivered[0][0] != delivered[1][0]
    # The credential file and the symlink that resolves to it were refused BEFORE any bytes moved.
    assert remote_env.fetched == ["/home/agent/out/report.txt", "/home/agent/out/report.txt"]


@pytest.mark.parametrize("remote_home", ["/home/agent", None])
def test_named_profile_credential_files_in_the_sandbox_are_not_fetched(remote_env, monkeypatch, remote_home):
    """A sandbox that is itself a Hermes install keeps named profiles under ``~/.hermes/profiles/``;
    their credential stores (and links into them) are refused like the root home's, and their other
    files still deliver. Both with a known sandbox home and with the any-component fallback."""
    monkeypatch.setattr(remote_env, "_remote_home", remote_home, raising=False)
    profile = "/home/agent/.hermes/profiles/worker"
    remote_env.files.update({f"{profile}/auth.json": b"SECRET", f"{profile}/sessions/s.json": b"SECRET",
                             f"{profile}/out/plot.txt": b"chart", "/home/agent/.hermes/auth.json": b"SECRET"})
    remote_env.links["/home/agent/out/chart-link.txt"] = f"{profile}/auth.json"
    media = [(f"{profile}/auth.json", False), (f"{profile}/sessions/s.json", False),
             ("/home/agent/.hermes/auth.json", False), ("/home/agent/out/chart-link.txt", False),
             (f"{profile}/out/plot.txt", False)]
    delivered = BasePlatformAdapter.filter_media_delivery_paths(media)

    assert [Path(p).read_bytes() for p, _ in delivered] == [b"chart"]
    assert remote_env.fetched == [f"{profile}/out/plot.txt"]


@pytest.mark.parametrize("remote_home", ["/srv/.hermes/profiles/ops/home/agent", None])
def test_profile_credentials_are_refused_when_the_home_itself_sits_under_a_profile(remote_home):
    """An outer ``.hermes/profiles/<name>`` in the home's own path must not hide the inner one."""
    home = "/srv/.hermes/profiles/ops/home/agent"
    assert media_fetch.remote_path_is_denied(f"{home}/.hermes/profiles/worker/auth.json", remote_home)
    assert not media_fetch.remote_path_is_denied(f"{home}/.hermes/profiles/worker/out/plot.txt", remote_home)


def test_sandbox_project_env_file_is_not_fetched(remote_env):
    """The fetched copy is renamed, so the host basename rule must be applied to the sandbox path
    (and its symlink target) before any bytes move (#59044)."""
    media = [("/home/agent/app/.ENV", False), ("/home/agent/out/notes.txt", False)]
    assert BasePlatformAdapter.filter_media_delivery_paths(media) == []
    assert remote_env.fetched == []


def test_failed_fetch_leaves_no_per_fetch_folder(remote_env, tmp_path):
    assert BasePlatformAdapter.filter_media_delivery_paths([("/home/agent/out/missing.txt", False)]) == []
    assert remote_env.fetched == ["/home/agent/out/missing.txt"]
    assert list((tmp_path / "cache" / "documents").glob("remote_*")) == []


def test_document_cache_cleanup_sweeps_old_per_fetch_folders(remote_env, tmp_path):
    import os
    import time
    from gateway.platforms.base import cleanup_document_cache
    (old, _), = BasePlatformAdapter.filter_media_delivery_paths([("/home/agent/out/report.txt", False)])
    (fresh, _), = BasePlatformAdapter.filter_media_delivery_paths([("/home/agent/out/report.txt", False)])
    stale = time.time() - 48 * 3600
    os.utime(old, (stale, stale))
    os.utime(Path(old).parent, (stale, stale))

    assert cleanup_document_cache(max_age_hours=24) == 1
    assert not Path(old).parent.exists()
    assert Path(fresh).read_bytes() == b"hello from sandbox"


def test_local_backend_and_strict_mode_do_not_fetch(monkeypatch, tmp_path, remote_env):
    """Strict mode keeps its recency gate: a fetched copy would land in an allowlisted root and skip it."""
    monkeypatch.setenv("HERMES_MEDIA_DELIVERY_STRICT", "1")
    assert BasePlatformAdapter.filter_media_delivery_paths([("/home/agent/out/report.txt", False)]) == []
    monkeypatch.delenv("HERMES_MEDIA_DELIVERY_STRICT")
    monkeypatch.setattr(media_fetch, "_active_remote_env", lambda: None)
    assert BasePlatformAdapter.filter_media_delivery_paths([(str(tmp_path / "nope.txt"), False)]) == []
    assert remote_env.fetched == []


class _ScriptedEnv(BaseEnvironment):
    """Runs the fetch command through a real shell so the transport (marker fencing, in-sandbox
    size bound, base64 round-trip) is exercised end to end."""

    def __init__(self):
        pass

    def cleanup(self):
        pass

    def execute(self, command, cwd="", **kwargs):
        import subprocess
        proc = subprocess.run(["bash", "-c", command], capture_output=True, text=True, check=False)
        return {"output": "echo login-noise\n" + proc.stdout + proc.stderr, "returncode": proc.returncode}


def test_fetch_file_round_trips_bytes_and_enforces_the_in_sandbox_size_cap(tmp_path):
    src = tmp_path / "artifact.bin"
    src.write_bytes(bytes(range(256)) * 40)
    dest = tmp_path / "copy.bin"
    env = _ScriptedEnv()

    env.fetch_file(str(src), dest, max_bytes=len(src.read_bytes()))
    assert dest.read_bytes() == src.read_bytes()

    with pytest.raises(FileFetchError, match="exceeds"):
        env.fetch_file(str(src), dest, max_bytes=100)
    with pytest.raises(FileFetchError, match="could not read"):
        env.fetch_file(str(tmp_path), dest, max_bytes=100)  # a directory is not a regular file
