"""A reply that names a home credential store in prose must neither upload it nor lose the name (#154893)."""

import contextlib
import json
import os
import posixpath
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult, validate_media_delivery_path
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource
from terminal_backends.docker import DockerEnvironment
from terminal_backends.path_utils import sanitize_task_id_for_path
from terminal_backends.terminal_scope import (
    TerminalPolicyRefusal, bind_terminal_task, reset_terminal_scope, set_terminal_scope)
from tools.terminal_tool import _active_environments

_HOME_STORES = (".claude/settings.json", ".claude/.credentials.json", ".claude.json", ".codex/auth.json",
                ".netrc", ".git-credentials", ".npmrc", ".qwen/oauth_creds.json", ".xurl")


class _Adapter(BasePlatformAdapter):
    def __init__(self):
        super().__init__(PlatformConfig(enabled=True, token="t"), Platform.DISCORD)

    async def connect(self, *, is_reconnect=False):
        return True

    async def disconnect(self):
        return None

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        return SendResult(success=True, message_id="m")

    async def get_chat_info(self, chat_id):
        return {"id": chat_id}


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    for rel in (*_HOME_STORES, "report.pdf"):
        (home / rel).parent.mkdir(parents=True, exist_ok=True)
        (home / rel).write_text("AUTH_TOKEN=placeholder", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("TERMINAL_SANDBOX_DIR", str(tmp_path / "sandboxes"))
    monkeypatch.setattr("gateway.media_policy.media_delivery_strict", lambda: False)
    return home


@pytest.mark.parametrize("rel", _HOME_STORES)
def test_home_credential_stores_are_never_deliverable(home, rel):
    # The host home and a persistent Docker sandbox home (where MEDIA:/root/... translates) alike.
    sandbox_copy = home.parent / "sandboxes" / "docker" / "default" / "home" / rel
    sandbox_copy.parent.mkdir(parents=True, exist_ok=True)
    sandbox_copy.write_text("AUTH_TOKEN=placeholder", encoding="utf-8")
    assert validate_media_delivery_path(str(home / rel)) is None
    assert validate_media_delivery_path(str(sandbox_copy)) is None
    assert validate_media_delivery_path(str(home / "report.pdf")) == str((home / "report.pdf").resolve())


@pytest.mark.asyncio
async def test_refused_bare_path_stays_in_reply_text(home):
    text = "Token config (【~/.claude/settings.json】, mode 600). State: 【~/.claude.json】.\nReport: ~/report.pdf"
    event = MessageEvent(text="x", source=SessionSource(platform=Platform.DISCORD, chat_id="c"))
    out = await _Adapter()._extract_response_content(text, event, "", is_ephemeral_response=False)
    assert out.local_files == [str((home / "report.pdf").resolve())]
    assert "【~/.claude/settings.json】" in out.text_content and "【~/.claude.json】" in out.text_content
    assert "~/report.pdf" not in out.text_content


def test_other_profiles_sandbox_credentials_are_refused(tmp_path, monkeypatch):
    root = tmp_path / "root"
    monkeypatch.setenv("HERMES_HOME", str(root / "profiles" / "a"))
    monkeypatch.setattr("gateway.platforms.base._HERMES_ROOT", root)
    monkeypatch.delenv("TERMINAL_SANDBOX_DIR", raising=False)
    monkeypatch.setattr("gateway.media_policy.media_delivery_strict", lambda: False)
    for owner in (root / "profiles" / "a", root / "profiles" / "b", root):
        sandbox = owner / "sandboxes" / "docker" / "default" / "home"
        sandbox.mkdir(parents=True)
        (sandbox / ".claude.json").write_text("AUTH_TOKEN=placeholder", encoding="utf-8")
        assert validate_media_delivery_path(str(sandbox / ".claude.json")) is None, owner


@pytest.mark.parametrize("name", [".credentials.json", ".claude.json", "settings.json", "auth.json"])
def test_logins_of_added_cli_accounts_are_refused(tmp_path, monkeypatch, name):
    """Desktop's "Add another account" signs in to a folder of its own under the profile's ``cli-logins/``."""
    root = tmp_path / "root"
    monkeypatch.setenv("HERMES_HOME", str(root / "profiles" / "a"))
    monkeypatch.setattr("gateway.platforms.base._HERMES_ROOT", root)
    monkeypatch.setattr("gateway.media_policy.media_delivery_strict", lambda: False)
    for owner in (root / "profiles" / "a", root / "profiles" / "b", root):
        login = owner / "cli-logins" / "some-cli" / "account-x1" / name
        plain = owner / "notes" / "cli-logins" / name
        for path in (login, plain):
            path.parent.mkdir(parents=True)
            path.write_text("AUTH_TOKEN=placeholder", encoding="utf-8")
        assert validate_media_delivery_path(str(login)) is None, owner
        assert validate_media_delivery_path(str(plain)) == str(plain.resolve())


@pytest.mark.parametrize("mount, media", [
    ("", "/root/.netrc"),
    ("", "/root/.ssh/id_rsa"),
    ("", "/root/.hermes/auth.json"),
    ("", "/root/.hermes/profiles/work/auth.json"),
    ("", "/root/.hermes/profiles/work/home/.netrc"),
    ("", "/root/.hermes/home/.netrc"),
    ("", "/root/.hermes/cli-logins/some-cli/account-x1/.credentials.json"),
    (".hermes/profiles", "/root/.hermes/profiles/work/auth.json"),
    (".hermes/profiles/work", "/root/.hermes/profiles/work/auth.json"),
    (".netrc", "/root/.netrc"),
    (".aws", "/root/.aws/credentials"),
    (".config/gh", "/root/.config/gh/hosts.yml"),
    ("Library", "/root/Library/Keychains/login.keychain"),
])
def test_credentials_in_a_docker_volume_home_are_refused(home, monkeypatch, mount, media):
    """A ``docker_volumes`` entry at or below ``/root`` holds the container's home stores, whatever its host name."""
    volume = home.parent / "volume"
    secret = volume / media.removeprefix("/root/")
    secret.parent.mkdir(parents=True)
    secret.write_text("AUTH_TOKEN=placeholder", encoding="utf-8")
    source = volume / mount
    if source.is_file():
        source = source.rename(volume / "mounted-secret")
    (volume / "report.pdf").write_text("x", encoding="utf-8")
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_DOCKER_VOLUMES", json.dumps(
        [f"{source}:{('/root/' + mount).rstrip('/')}:ro", f"{volume}:/data"]))
    host_path = source if source.is_file() else secret
    assert validate_media_delivery_path(media) is None
    assert validate_media_delivery_path(str(host_path)) is None
    assert validate_media_delivery_path("/data/" + host_path.relative_to(volume).as_posix()) is None
    assert validate_media_delivery_path("/data/report.pdf") == str((volume / "report.pdf").resolve())


@pytest.mark.parametrize("docker_env, home_is_moved", [
    ({"HOME": "/home/agent"}, True), ({"HOME": "/home/agent/"}, True), ({" HOME ": "/home/agent"}, True),
    ({"HOME": "//home/agent"}, True), ({"HOME": "/home/agent/../agent"}, True), ({"HOME": "/home/other/../agent"}, True),
    ({"DEBUG": "1"}, False), ({"HOME": "/home/agent/\x00"}, False), ({"HOME": 1}, False), ({"HOME": "agent"}, False), (["HOME"], False), (None, False),
])
@pytest.mark.parametrize("rel", [".ssh/id_rsa", ".hermes/auth.json", ".hermes/profiles/work/home/.netrc"])
def test_credentials_in_a_moved_container_home_are_refused(home, monkeypatch, docker_env, home_is_moved, rel):
    """``docker_env`` can give the container another ``HOME``; ``/root`` and the volume's other files are as before."""
    volume, root = home.parent / "volume", home.parent / "root"
    for path in (volume / rel, root / rel, volume / "report.pdf"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x", encoding="utf-8")
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_DOCKER_VOLUMES", json.dumps([f"{volume}:/home/agent", f"{root}:/root"]))
    monkeypatch.setenv("TERMINAL_DOCKER_ENV", "{not json" if docker_env is None else json.dumps(docker_env))
    for path in (f"/home/agent/{rel}", str(volume / rel)):
        assert (validate_media_delivery_path(path) is None) is home_is_moved
    assert validate_media_delivery_path(f"/root/{rel}") is None
    assert validate_media_delivery_path("/home/agent/report.pdf") == str((volume / "report.pdf").resolve())


@pytest.mark.parametrize("forward, process_home, container_home", [
    (["HOME"], "/home/alice", "/home/alice"), ([" HOME "], "//home/alice/", "/home/alice"),
    (["HOME"], "", "/home/dotenv"),  # no HOME in this process: the terminal takes the profile's .env
    (["TOKEN"], "/home/alice", None), ({"HOME": 1}, "/home/alice", None), (None, "/home/alice", None),
])
def test_credentials_in_a_forwarded_container_home_are_refused(
        home, monkeypatch, forward, process_home, container_home):
    """A ``HOME`` that ``docker_forward_env`` passes on wins over the one in ``docker_env``."""
    volume = home.parent / "volume"
    for rel in (".netrc", ".ssh/id_rsa", ".hermes/auth.json", "report.pdf"):
        (volume / rel).parent.mkdir(parents=True, exist_ok=True)
        (volume / rel).write_text("x", encoding="utf-8")
    monkeypatch.setenv("HOME", process_home)
    monkeypatch.setattr("terminal_backends.docker.load_hermes_env_vars", lambda: {"HOME": "/home/dotenv"})
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_DOCKER_ENV", json.dumps({"HOME": "/home/agent"}))
    monkeypatch.setenv("TERMINAL_DOCKER_FORWARD_ENV", "[not json" if forward is None else json.dumps(forward))
    mount = container_home or "/home/alice"
    monkeypatch.setenv("TERMINAL_DOCKER_VOLUMES", json.dumps([f"{volume}:{mount}"]))
    for rel in (".netrc", ".ssh/id_rsa", ".hermes/auth.json"):
        for path in (f"{mount}/{rel}", str(volume / rel)):
            assert (validate_media_delivery_path(path) is None) is (container_home is not None), path
    assert validate_media_delivery_path(f"{mount}/report.pdf") == str((volume / "report.pdf").resolve())


@pytest.mark.parametrize("spelled", ["//home/agent", "/home/x/../agent"])
def test_home_and_volume_in_the_same_odd_spelling_are_one_folder(home, monkeypatch, spelled):
    volume = home.parent / "volume"
    volume.mkdir()
    (volume / ".netrc").write_text("x", encoding="utf-8")
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_DOCKER_ENV", json.dumps({"HOME": spelled}))
    monkeypatch.setenv("TERMINAL_DOCKER_VOLUMES", json.dumps([f"{volume}:{spelled}"]))
    assert validate_media_delivery_path(str(volume / ".netrc")) is None
    monkeypatch.setenv("TERMINAL_ENV", "ssh")  # left-over Docker settings
    assert validate_media_delivery_path(str(volume / ".netrc")) == str((volume / ".netrc").resolve())


def test_home_passed_through_by_the_terminal_setting_is_a_container_home(home, monkeypatch):
    """``terminal.env_passthrough`` reaches the container like ``docker_forward_env`` does."""
    volume = home.parent / "volume"
    volume.mkdir()
    (volume / ".netrc").write_text("x", encoding="utf-8")
    monkeypatch.setenv("HOME", "/home/alice")
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_DOCKER_VOLUMES", json.dumps([f"{volume}:/home/alice"]))
    assert validate_media_delivery_path("/home/alice/.netrc") == str((volume / ".netrc").resolve())
    monkeypatch.setattr("terminal_backends.env_passthrough._load_config_passthrough", lambda: frozenset({"HOME"}))
    assert validate_media_delivery_path("/home/alice/.netrc") is None


_MOVED_HOME_STORES = (".netrc", ".ssh/id_rsa", ".hermes/auth.json", ".npmrc", ".config/gh/hosts.yml")


@pytest.fixture
def inferred(home, monkeypatch):
    """Fill a folder that Docker mounts without a ``docker_volumes`` entry, with ``HOME`` moved to ``container_home``."""
    monkeypatch.setattr("hermes_constants._account_home", lambda: home)
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.delenv("TERMINAL_CWD", raising=False)

    def fill(folder, container_home, sub=""):
        for rel in (*_MOVED_HOME_STORES, "report.pdf"):
            path = folder / sub / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("x", encoding="utf-8")
        monkeypatch.setenv("TERMINAL_DOCKER_ENV", json.dumps({"HOME": container_home}))

    return fill


@pytest.mark.parametrize("session_key", ["", "agent:main"])
@pytest.mark.parametrize("leaf, container_home, sub", [
    ("workspace", "/workspace", ""), ("workspace", "/root/../workspace", ""), ("home", "/root/sub", "sub")])
def test_credentials_in_a_home_on_a_sandbox_mount_are_refused(
        home, inferred, monkeypatch, session_key, leaf, container_home, sub):
    """The profile's sandbox and an older per-session one, by container path and by host path."""
    name = sanitize_task_id_for_path(f"session:{session_key}") if session_key else "default"
    folder = home.parent / "sandboxes" / "docker" / name / leaf
    inferred(folder, container_home, sub)
    base = {"workspace": "/workspace", "home": "/root/sub"}[leaf]
    for rel in _MOVED_HOME_STORES:
        assert validate_media_delivery_path(f"{base}/{rel}", session_key) is None, rel
        for key in ("", session_key):
            assert validate_media_delivery_path(str(folder / sub / rel), key) is None, rel
    report = str((folder / sub / "report.pdf").resolve())
    assert validate_media_delivery_path(f"{base}/report.pdf", session_key) == report
    monkeypatch.setenv("TERMINAL_DOCKER_ENV", "{}")
    if leaf == "workspace":  # not a home: a project's own dotfiles
        assert validate_media_delivery_path("/workspace/.npmrc", session_key) == str((folder / ".npmrc").resolve())


@pytest.mark.parametrize("persistent", ["true", "false"])
def test_credentials_in_a_home_on_the_working_folder_are_refused(home, inferred, monkeypatch, persistent):
    project = home.parent / "project"
    inferred(project, "/workspace")
    monkeypatch.setenv("TERMINAL_CWD", str(project))
    monkeypatch.setenv("TERMINAL_CONTAINER_PERSISTENT", persistent)
    assert validate_media_delivery_path(str(project / ".netrc")) == str((project / ".netrc").resolve())  # not mounted
    monkeypatch.setenv("TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE", "true")
    for rel in _MOVED_HOME_STORES:
        assert validate_media_delivery_path(f"/workspace/{rel}") is None, rel
        assert validate_media_delivery_path(str(project / rel)) is None, rel
    assert validate_media_delivery_path(str(project / "report.pdf")) == str((project / "report.pdf").resolve())
    monkeypatch.delenv("TERMINAL_CWD")
    with monkeypatch.context() as gone:
        gone.setattr("os.getcwd", lambda: (_ for _ in ()).throw(FileNotFoundError()))
        assert validate_media_delivery_path(str(project / "report.pdf")) == str((project / "report.pdf").resolve())
    monkeypatch.setenv("TERMINAL_CWD", str(project))
    # Another folder owns /workspace, or no container runs: the project is nobody's home.
    monkeypatch.setenv("TERMINAL_DOCKER_VOLUMES", json.dumps([f"{home.parent / 'other'}:/workspace"]))
    assert validate_media_delivery_path(str(project / ".netrc")) == str((project / ".netrc").resolve())
    monkeypatch.delenv("TERMINAL_DOCKER_VOLUMES")
    monkeypatch.setenv("TERMINAL_ENV", "local")
    assert validate_media_delivery_path(str(project / ".netrc")) == str((project / ".netrc").resolve())


@pytest.mark.parametrize("persistent, source, mounted", [
    ("true", {"cwd_source": "session"}, True), ("false", {"cwd_source": "session"}, True), ("false", {}, True),
    ("true", {}, False), ("true", {"cwd_source": "process"}, False), ("false", {"cwd_source": "process"}, False),
])
@pytest.mark.parametrize("bound", [True, False])
def test_credentials_in_a_sessions_own_folder_are_refused_without_its_container(
        home, inferred, monkeypatch, persistent, source, mounted, bound):
    """A session's folder can differ from ``TERMINAL_CWD``, and idle cleanup or a teardown removes its container."""
    default, own = home.parent / "default-project", home.parent / "own-project"
    inferred(default, "/workspace")
    inferred(own, "/workspace")
    monkeypatch.setenv("TERMINAL_CWD", str(default))
    monkeypatch.setenv("TERMINAL_CONTAINER_PERSISTENT", persistent)
    if bound:  # a turn: with its session, the container is keyed to the session's own folder
        monkeypatch.setenv("HERMES_SESSION_KEY", "agent:main:discord:dm:1")
    monkeypatch.setattr("tools.terminal_tool._active_environments", {})
    monkeypatch.setattr("tools.terminal_tool._task_env_overrides", {
        "s1": {"cwd": str(own), **source}, "s2": {"docker_image": "x"}, "s3": {"cwd": ["x"], "cwd_source": "session"}})
    report = str((own / "report.pdf").resolve())
    with bind_terminal_task("s1" if bound else None):
        assert validate_media_delivery_path(str(own / ".netrc")) == str((own / ".netrc").resolve())  # not mounted
        monkeypatch.setenv("TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE", "true")
        for rel in _MOVED_HOME_STORES:
            assert (validate_media_delivery_path(str(own / rel)) is None) is mounted, rel
        assert validate_media_delivery_path(str(own / "report.pdf")) == report
        for rel in _MOVED_HOME_STORES:  # the default project is some other session's /workspace
            assert validate_media_delivery_path(str(default / rel)) is None, rel
        assert validate_media_delivery_path(str(default / "report.pdf")) == str((default / "report.pdf").resolve())
        monkeypatch.setenv("TERMINAL_DOCKER_VOLUMES", json.dumps([f"{default}:/workspace"]))
        assert validate_media_delivery_path(str(own / ".netrc")) == str((own / ".netrc").resolve())


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("folder, container_home, link, secret", [
    ("session_old/workspace", "/workspace", ".netrc", ".netrc"),
    ("session_old/workspace", "/workspace", ".ssh", ".ssh/id_rsa"),
    ("session_old/workspace", "/workspace", ".hermes/auth.json", ".hermes/auth.json"),
    ("session_old/workspace", "/workspace", ".hermes/profiles/work/home/.netrc", ".hermes/profiles/work/home/.netrc"),
    ("session_old/workspace", "/workspace/a/b", "a", "a/b/.netrc"),  # a folder on the way to the home
    ("default/home", "/root/sub", "sub/.netrc", "sub/.netrc"),
])
def test_sandbox_credentials_that_are_links_are_refused(
        home, inferred, sandbox, monkeypatch, folder, container_home, link, secret):
    """The file a link leads to lies outside the sandbox, and can be mounted a second time."""
    _volume, attached = sandbox
    dotfiles, root = home.parent / "dotfiles", home.parent / "sandboxes" / "docker" / folder
    real = dotfiles / secret
    real.parent.mkdir(parents=True)
    for path in (real, dotfiles / "report.pdf"):
        path.write_text("x", encoding="utf-8")
    (root / link).parent.mkdir(parents=True)
    (root / link).symlink_to(dotfiles / link)
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_DOCKER_ENV", json.dumps({"HOME": container_home}))
    for path in (root / secret, real):
        assert validate_media_delivery_path(str(path)) is None
    assert validate_media_delivery_path(str(dotfiles / "report.pdf")) == str((dotfiles / "report.pdf").resolve())
    kept = attached([f"/data/{secret}", "/data/plot.pdf"], f"{dotfiles}:/data")
    assert [Path(p).name.split("_")[-1] for p in kept] == ["plot.pdf"]


def test_ordinary_files_in_docker_volumes_still_deliver(home, monkeypatch):
    volume, project = home.parent / "volume", home.parent / "project"
    for path in (volume / "report.pdf", volume / ".netrc-notes.txt", project / ".npmrc"):
        path.parent.mkdir(exist_ok=True)
        path.write_text("x", encoding="utf-8")
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_DOCKER_VOLUMES", json.dumps([f"{volume}:/root", f"{project}:/project"]))
    assert validate_media_delivery_path("/root/report.pdf") == str((volume / "report.pdf").resolve())
    assert validate_media_delivery_path("/root/.netrc-notes.txt") == str((volume / ".netrc-notes.txt").resolve())
    assert validate_media_delivery_path("/project/.npmrc") == str((project / ".npmrc").resolve())


def test_own_home_mounted_as_a_private_container_folder_is_refused(home, monkeypatch):
    """The user's own home is exempt as a system prefix (``/root``), not as the host side of a store."""
    (home / ".credentials.json").write_text("AUTH_TOKEN=placeholder", encoding="utf-8")
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_DOCKER_VOLUMES", json.dumps([f"{home}:/root/.claude"]))
    monkeypatch.setattr("gateway.platforms.base._MEDIA_DELIVERY_DENIED_PREFIXES", (str(home),))  # as run by root
    assert validate_media_delivery_path("/root/.claude/.credentials.json") is None
    assert validate_media_delivery_path(str(home / ".credentials.json")) is None
    monkeypatch.setenv("TERMINAL_DOCKER_VOLUMES", "[]")
    assert validate_media_delivery_path(str(home / "report.pdf")) == str((home / "report.pdf").resolve())
    assert validate_media_delivery_path(str(home / ".netrc")) is None


@pytest.mark.parametrize("backend, delivers", [("docker", False), ("", False), ("local", True), ("ssh", True), ("modal", True)])
def test_docker_volumes_count_only_on_the_docker_backend(home, monkeypatch, backend, delivers):
    """After a switch to another backend, entries left in the config mount nothing."""
    skills = home.parent / "skills"
    skills.mkdir()
    (skills / "report.pdf").write_text("x", encoding="utf-8")
    monkeypatch.setenv("TERMINAL_ENV", backend)
    monkeypatch.setenv("TERMINAL_DOCKER_VOLUMES", json.dumps([f"{skills}:/root/.claude/skills"]))
    assert (validate_media_delivery_path(str(skills / "report.pdf")) is not None) is delivers
    # The container's name for the file means nothing without the container, so it finds no host file.
    assert validate_media_delivery_path("/root/.claude/skills/report.pdf") is None


def test_refused_terminal_policy_keeps_a_named_credential_in_the_reply(home):
    """No container runs under a refused policy, so its volumes are not consulted and the reply survives."""
    token = set_terminal_scope(TerminalPolicyRefusal("unreadable config"))
    try:
        assert _Adapter.extract_local_files("See ~/.claude/settings.json") == ([], "See ~/.claude/settings.json")
    finally:
        reset_terminal_scope(token)


@pytest.mark.parametrize("env, rel", [
    ("CLAUDE_CONFIG_DIR", ".credentials.json"), ("CLAUDE_CONFIG_DIR", ".claude.json"),
    ("CLAUDE_CONFIG_DIR", "settings.json"), ("CODEX_HOME", "auth.json"),
])
@pytest.mark.parametrize("folder", ["~/work-login", " ~/work-login ", "~"])
def test_logins_in_a_moved_cli_config_folder_are_refused(home, monkeypatch, env, rel, folder):
    """The variable moves the login out of ``~/.claude`` / ``~/.codex``; other files in that folder still deliver."""
    config_dir = home / folder.strip().removeprefix("~").lstrip("/")
    config_dir.mkdir(exist_ok=True)
    for name in (rel, "report.pdf"):
        (config_dir / name).write_text("AUTH_TOKEN=placeholder", encoding="utf-8")
    monkeypatch.setenv(env, folder)
    media = [(str(config_dir / rel), False), (str(config_dir / "report.pdf"), False)]
    assert BasePlatformAdapter.filter_media_delivery_paths(media) == [(str((config_dir / "report.pdf").resolve()), False)]


def test_empty_cli_config_folder_is_unset(home, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", "")
    monkeypatch.chdir(home)
    (home / "auth.json").write_text("{}", encoding="utf-8")
    assert validate_media_delivery_path(str(home / "auth.json")) == str((home / "auth.json").resolve())


class _MountedSandbox:
    """A live container that can read ``files``; ``link`` is what ``/tmp/link.txt`` points to, ``mounts`` its ``-v`` values."""

    container_mounts, container_homes = DockerEnvironment.container_mounts, DockerEnvironment.container_homes
    _created_homes = DockerEnvironment._created_homes
    _container_id, _inspected_mounts = "own", ("", None)

    def __init__(self, files, mounts, link="", answers=True, home=None, closed=(), slow=False):
        self.closed, self.slow = closed, slow  # folders only the container's root can read; no time to go through folders
        for folder in closed:
            folder.chmod(0)
        self._init_env_values, self._run_env_values, self._inspected_homes = {}, {"HOME": home} if home else {}, ("own", [], 0.0)
        self.files, self.link, self.answers, self.asked = {*files, link}, link, answers, 0
        self._all_run_args = [arg for spec in mounts for arg in ("-v", spec)]

    @contextlib.contextmanager
    def _as_root(self):
        for folder in self.closed:
            folder.chmod(0o700)
        yield
        for folder in self.closed:
            folder.chmod(0)

    def _on_host(self, path):
        mounts = sorted(((Path(c), Path(h)) for h, c in self.container_mounts() if h), key=lambda m: -len(m[0].parts))
        return next((h / path.relative_to(c) for c, h in mounts if path.is_relative_to(c)), None)

    def real_paths(self, paths, below=()):
        """``readlink -f`` in the container: the target of a link is looked up in its mounts again."""
        self.asked += 1
        if any("\0" in path or (self.slow and path.endswith("/")) for path in paths):
            return {}  # no process starts with such an argument

        def real(path, hops=0):
            for depth in range(2, len(path.parts) + 1):
                at = Path(*path.parts[:depth])
                on_host = self._on_host(at)
                if on_host is not None and on_host.is_symlink():
                    to = posixpath.normpath(posixpath.join(at.parent, os.readlink(on_host), *path.parts[depth:]))
                    return real(Path(to), hops + 1) if hops < 40 else ""
            return path.as_posix()

        with self._as_root():
            for folder in [path for path in paths if path.endswith("/")]:
                at = self._on_host(Path(real(Path(folder))))
                paths = [*paths, *(f"{folder}{p.name}/{rel}" for p in (at.iterdir() if at and at.is_dir() else ()) for rel in below)]
            return {path: to for path in paths if (to := real(Path(path)))} if self.answers else {}

    def fetch_realpath(self, path):
        return self.link if path == "/tmp/link.txt" else path

    def fetch_file(self, path, dest, *, max_bytes):
        assert path in self.files
        dest.write_text(path, encoding="utf-8")


@pytest.fixture
def sandbox(home, monkeypatch):
    """``volume`` holds a store mounted as ``/root/.aws`` and a moved login; the test mounts it again and names files there."""
    volume = home.parent / "volume"
    for rel in ("aws/credentials", "claude-work/.credentials.json", "report.pdf"):
        (volume / rel).parent.mkdir(parents=True, exist_ok=True)
        (volume / rel).write_text(rel, encoding="utf-8")
    cache = home.parent / "cache"
    monkeypatch.setattr("gateway.platforms.base.DOCUMENT_CACHE_DIR", cache)
    monkeypatch.setattr("gateway.platforms.base.MEDIA_DELIVERY_SAFE_ROOTS", (cache,))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(volume / "claude-work"))

    def attached(paths, *mounts, backend="docker", own_mounts=(), started_with=None, link="", **container):
        volumes = [f"{volume / 'aws'}:/root/.aws", *mounts]
        monkeypatch.setenv("TERMINAL_ENV", backend)
        monkeypatch.setenv("TERMINAL_DOCKER_VOLUMES", json.dumps(volumes))
        running = _MountedSandbox(
            paths, [*(volumes if started_with is None else started_with), *own_mounts], link, **container)
        monkeypatch.setattr("gateway.media_fetch._active_remote_env", lambda: running)
        monkeypatch.setitem(_active_environments, "sandbox-of-the-turn", running)
        media = [p for p, _ in BasePlatformAdapter.filter_media_delivery_paths([(p, False) for p in paths])]
        assert len(BasePlatformAdapter.filter_local_delivery_paths(paths)) == len(media)
        return media

    return volume, attached


_IN_VOLUME = ("aws/credentials", "claude-work/.credentials.json", "report.pdf")


@pytest.mark.parametrize("closed", [False, True])
def test_live_sandbox_does_not_hand_over_a_refused_store(sandbox, closed):
    """The filters retry a refused path inside the container, which can also read a folder closed to the gateway."""
    volume, attached = sandbox
    folders = [volume / "aws", volume / "claude-work"]
    for folder in folders if closed else ():
        folder.chmod(0)
    try:
        kept = attached([f"/data/{rel}" for rel in _IN_VOLUME], f"{volume}:/data")
    finally:
        for folder in folders:
            folder.chmod(0o700)
    assert [Path(p).name for p in kept] == ["report.pdf"]
    assert attached(["/tmp/link.txt"], f"{volume}:/data", link="/data/aws/credentials") == []


@pytest.fixture
def linked(home, inferred, sandbox, monkeypatch):
    """A running container of sandbox ``name`` with ``dotfiles`` at ``/data``; ``links`` are made in its folders."""
    _volume, attached = sandbox
    dotfiles, sandboxes = home.parent / "dotfiles", home.parent / "sandboxes" / "docker"

    def run(links, named, *, name="default", container_home="/root", more=(), **container):
        for folder in (dotfiles, *(sandboxes / n / leaf for n in (name, "other") for leaf in ("home", "workspace"))):
            folder.mkdir(parents=True, exist_ok=True)
            for rel in ("report.pdf", "notes.txt", "netrc", "keys/id_rsa", "b/.netrc", "b/notes.txt"):
                (folder / rel).parent.mkdir(parents=True, exist_ok=True)
                (folder / rel).write_text("x", encoding="utf-8")
        for link, target in links.items():
            (sandboxes / name / link).parent.mkdir(parents=True, exist_ok=True)
            (sandboxes / name / link).symlink_to(target)
        monkeypatch.setenv("TERMINAL_DOCKER_ENV", json.dumps({"HOME": container_home}))
        own = [f"{sandboxes / name / 'home'}:/root", f"{sandboxes / name / 'workspace'}:/workspace"]
        kept = attached(named, f"{dotfiles}:/data", *more, own_mounts=own, **container)
        return [(Path(p).parent.name, Path(p).name.split("_")[-1]) for p in kept]

    return run, dotfiles, sandboxes


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("name, container_home, links, secret", [
    ("default", "/root", {"home/.netrc": "/data/netrc"}, "netrc"),
    ("default", "/root", {"home/.netrc": "../data/netrc"}, "netrc"),
    ("default", "/root", {"home/.ssh": "/data/keys"}, "keys/id_rsa"),
    ("default", "/root", {"home/.hermes/auth.json": "/data/netrc"}, "netrc"),
    ("default", "/root", {"home/.netrc": "hop", "home/hop": "/root/../data/netrc"}, "netrc"),
    ("default", "/root", {"home/.netrc": "/workspace/hop", "workspace/hop": "/data/netrc"}, "netrc"),
    ("session_old", "/workspace", {"workspace/.netrc": "/data/netrc"}, "netrc"),
    ("session_old", "/workspace/a/b", {"workspace/a": "/data"}, "b/.netrc"),  # a folder on the way to the home
    ("default", "/root", {"home/.npmrc": ".npmrc", "home/.netrc": "/data/netrc"}, "netrc"),  # beside a loop
    ("default", "/root/a\0b", {"home/.netrc": "/data/netrc"}, "netrc"),  # beside a home no folder can have
    ("default", "/root/a\ud800b", {"home/.netrc": "/data/netrc"}, "netrc"),
    ("default", "/root/.ssh/a\0b", {"home/.ssh": "/data/keys"}, "keys/id_rsa"),
    ("default", "/root", {"home/.hermes/profiles/work/auth.json": "/data/netrc"}, "netrc"),
    # the profile names are in the folder the link leads to
    ("default", "/root", {"home/.hermes": "/data/hermes"}, "hermes/profiles/work/auth.json"),
    ("default", "/root", {"home/.hermes/profiles": "/data/profiles"}, "profiles/work/home/.netrc"),
    ("default", "/root", {"home/.hermes/profiles": "/data/profiles"}, "profiles/name/auth.json"),
    ("session_old", "/workspace", {"workspace/.hermes": "/data/hermes"}, "hermes/profiles/work/auth.json"),
    ("default", "/root", {"home/.hermes/profiles": "/workspace/p", "workspace/p": "/data/profiles"}, "profiles/work/auth.json"),
    ("default", "/root", {"home/.hermes/profiles": "/data/p", "../../../dotfiles/p/work/auth.json": "/data/netrc"},
     "netrc"),  # a second link behind the first
])
def test_sandbox_credentials_linked_to_a_container_path_are_refused(linked, name, container_home, links, secret):
    """A link made inside the container names a container path, which is another place on this machine."""
    run, dotfiles, _sandboxes = linked
    beside = (dotfiles / secret).with_name("plan.txt")  # an ordinary file next to it, in a profile too
    for path in (dotfiles / secret, beside):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x", encoding="utf-8")
    kept = run(links, [f"/data/{secret}", "/data/notes.txt"], name=name, container_home=container_home)
    assert kept == [("dotfiles", "notes.txt")]
    assert validate_media_delivery_path(str(dotfiles / secret)) is None
    assert validate_media_delivery_path(str(dotfiles / "report.pdf")) == str(dotfiles / "report.pdf")
    assert validate_media_delivery_path(str(beside)) == (None if "home/.ssh" in links else str(beside))


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("closed", ["home", "home/.hermes", "home/.hermes/profiles", "home/.hermes/profiles/work"])
@pytest.mark.parametrize("link, target, kept", [
    ("auth.json", "/data/netrc", [("dotfiles", "notes.txt"), ("keys", "rsa")]),
    ("home/.ssh", "/data/keys", [("dotfiles", "notes.txt"), ("dotfiles", "netrc")]),
])
def test_a_container_folder_closed_to_the_gateway_can_hold_a_link(linked, closed, link, target, kept):
    """The container's root made it private: this machine cannot tell what is in there, nor name the profiles."""
    run, _dotfiles, sandboxes = linked
    folder = sandboxes / "default" / closed
    try:
        assert run({f"home/.hermes/profiles/work/{link}": target},
                   ["/data/notes.txt", "/data/netrc", "/data/keys/id_rsa"], closed=[folder]) == kept
    finally:
        folder.chmod(0o700)


@pytest.mark.platforms("posix")
def test_a_link_windows_does_not_report_as_one_is_asked_about(linked, monkeypatch):
    """A link made in a container on a Windows folder: ``lstat`` there says a file that is a reparse point."""
    run, _dotfiles, _sandboxes = linked

    def lstat(path):
        info = os.lstat(path)
        return SimpleNamespace(st_mode=stat.S_IFREG, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT) if (
            stat.S_ISLNK(info.st_mode)) else info

    monkeypatch.setattr("gateway.platforms.docker_media_paths.os", SimpleNamespace(**{**vars(os), "lstat": lstat}))
    assert run({"home/.netrc": "/data/netrc"}, ["/data/netrc", "/data/notes.txt"]) == [("dotfiles", "notes.txt")]


@pytest.mark.platforms("posix")
def test_too_many_profiles_do_not_cost_the_other_answers(linked):
    run, _dotfiles, _sandboxes = linked
    links = {"home/.hermes/profiles": "/data/profiles", "home/.netrc": "/data/netrc"}
    assert run(links, ["/data/netrc", "/data/notes.txt"], slow=True) == [("dotfiles", "notes.txt")]


@pytest.mark.platforms("posix")
def test_a_running_container_keeps_the_home_it_was_started_with(linked):
    """The settings of this turn can name another home: another profile's, or one edited since."""
    run, dotfiles, sandboxes = linked
    own, other = (sandboxes / name / "workspace" / ".git-credentials" for name in ("default", "other"))
    for path in (own, other):
        path.parent.mkdir(parents=True)
        path.write_text("x", encoding="utf-8")
    links = {"workspace/.netrc": "/data/netrc", "home/.ssh": "/data/keys"}
    named = ["/data/netrc", "/data/keys/id_rsa", "/data/notes.txt"]
    assert run(links, named, home="/workspace") == [("dotfiles", "notes.txt")]
    assert validate_media_delivery_path(str(own)) is None
    for path in (other, dotfiles / "report.pdf"):  # a home of that container only
        assert validate_media_delivery_path(str(path)) == str(path)


@pytest.mark.platforms("posix")
def test_a_container_link_leads_to_the_folders_of_its_own_container(linked):
    """Every sandbox has a ``/workspace``; the container that has the link says which one it means."""
    run, dotfiles, sandboxes = linked
    assert run({"home/.git-credentials": "/workspace/notes.txt"}, ["/workspace/notes.txt", "/workspace/report.pdf"]) == [
        ("workspace", "report.pdf")]
    assert validate_media_delivery_path(str(sandboxes / "default" / "workspace" / "notes.txt")) is None
    for folder in (sandboxes / "other" / "workspace", sandboxes / "default" / "home", dotfiles):
        assert validate_media_delivery_path(str(folder / "notes.txt")) == str(folder / "notes.txt")


@pytest.mark.platforms("posix")
def test_a_container_link_under_a_mounted_volume_leads_nowhere(linked):
    """A volume mounted on the link's name hides the link from the container."""
    run, dotfiles, _sandboxes = linked
    (dotfiles / "ssh").mkdir(parents=True)
    named, key = ["/data/keys/id_rsa"], str(dotfiles / "keys" / "id_rsa")
    assert run({"home/.ssh": "/data/keys"}, named, more=[f"{dotfiles / 'ssh'}:/root/.ssh"]) == [("keys", "rsa")]
    assert validate_media_delivery_path(key) == key
    assert run({}, named) == []
    assert validate_media_delivery_path(key) is None


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("target, over, refused", [
    # a volume mounted inside another hides the folder below it, and a named one is nowhere on this machine
    ("/data/b/notes.txt", "{other}:/data/b", "{other}/notes.txt"),
    ("/data/b/notes.txt", "named:/data/b", ""),
    ("/secrets", "{other}://secrets", "{other}/notes.txt"),  # the mounted folder itself
    ("/secrets", "{dotfiles}/keys/id_rsa:/secrets/id_rsa", "{dotfiles}/keys/id_rsa"),  # a file mounted inside the target
])
def test_a_container_link_leads_into_the_mounts_as_the_container_has_them(linked, target, over, refused):
    run, dotfiles, sandboxes = linked
    other = sandboxes / "other" / "home"
    run({"home/.ssh": target}, [], more=[over.format(other=other, dotfiles=dotfiles)])
    for path in (dotfiles / "b" / "notes.txt", dotfiles / "report.pdf", sandboxes / "other" / "workspace" / "notes.txt"):
        assert validate_media_delivery_path(str(path)) == str(path)
    if refused:
        assert validate_media_delivery_path(refused.format(other=other, dotfiles=dotfiles)) is None


@pytest.mark.platforms("posix")
def test_a_container_is_asked_only_about_a_link_and_may_not_answer(linked, monkeypatch):
    """Without a link on a credential path nothing runs in the container; one that is gone leaves the check as it was."""
    run, dotfiles, sandboxes = linked
    report, secret = str(dotfiles / "report.pdf"), str(dotfiles / "netrc")
    (sandboxes / "default" / "home" / "report-link.pdf").parent.mkdir(parents=True)
    (sandboxes / "default" / "home" / "report-link.pdf").symlink_to("/data/report.pdf")
    dotfiles.mkdir()
    (dotfiles / ".netrc").symlink_to("netrc")  # a link in a folder that does not hold the home
    assert run({}, ["/data/report.pdf"]) == [("dotfiles", "report.pdf")]
    assert validate_media_delivery_path(report) == report
    assert _active_environments["sandbox-of-the-turn"].asked == 0
    assert run({"home/.netrc": "/data/netrc"}, ["/data/report.pdf"], answers=False) == [("dotfiles", "report.pdf")]
    assert _active_environments["sandbox-of-the-turn"].asked == 2  # once for each of the two filters
    assert validate_media_delivery_path(secret) == secret
    monkeypatch.delattr(_MountedSandbox, "real_paths")  # a container of another kind
    assert validate_media_delivery_path(report) == report and validate_media_delivery_path(secret) == secret
    monkeypatch.setattr("tools.terminal_tool._active_environments", {})
    assert validate_media_delivery_path(report) == report and validate_media_delivery_path(secret) == secret


def test_live_sandbox_working_folder_bind_is_a_mount_too(sandbox):
    volume, attached = sandbox
    kept = attached([f"/host-cwd/{rel}" for rel in _IN_VOLUME], own_mounts=[f"{volume}:/host-cwd"])
    assert [Path(p).name.split("_")[-1] for p in kept] == ["report.pdf"]


def test_live_sandbox_named_volume_hides_the_store_below_it(sandbox):
    """A named volume has no host path, but the container's file there is not the host's."""
    volume, attached = sandbox
    assert len(attached(["/data/aws/plot.pdf"], f"{volume}:/data", "reports:/data/aws")) == 1
    assert attached(["/data/aws/plot.pdf"], f"{volume}:/data", "reports:/data/other") == []


def test_live_sandbox_working_folder_is_the_one_it_was_started_with(sandbox, monkeypatch):
    """The turn's ``TERMINAL_CWD`` can name another project than the one bound in the running container."""
    volume, attached = sandbox
    project = volume.parent / "project"
    project.mkdir()
    monkeypatch.setenv("TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE", "true")
    monkeypatch.setattr("hermes_constants._account_home", lambda: volume.parent / "account")
    monkeypatch.setenv("TERMINAL_CWD", str(volume))
    path = "/workspace/aws/plot.pdf"
    assert len(attached([path], own_mounts=[f"{project}:/workspace"])) == 1
    assert attached([path], own_mounts=[f"{volume}:/workspace"]) == []


@pytest.mark.parametrize("now", [[], ["{volume}:/data"], ["{other}:/data"], ["reports:/data/aws"]])
def test_live_sandbox_keeps_the_volumes_it_was_started_with(sandbox, monkeypatch, now):
    """An edit of ``docker_volumes`` does not change the container that is still running."""
    volume, attached = sandbox
    (other := volume.parent / "other").mkdir()
    aws, data = f"{volume / 'aws'}:/root/.aws", f"{volume}:/data"
    paths = ["/data/aws/credentials", "/data/report.pdf"]
    attached(paths, started_with=[aws, data])
    monkeypatch.setenv("TERMINAL_DOCKER_VOLUMES", json.dumps([spec.format(volume=volume, other=other) for spec in now]))
    kept = [p for p, _ in BasePlatformAdapter.filter_media_delivery_paths([(p, False) for p in paths])]
    assert [Path(p).name.split("_")[-1] for p in kept] == ["report.pdf"]


def test_live_sandbox_store_added_to_the_settings_later_is_refused(sandbox):
    """The host check already refuses the file by its host path; the running container is no way around it."""
    volume, attached = sandbox
    kept = attached(["/data/aws/credentials", "/data/report.pdf"], started_with=[f"{volume}:/data"])
    assert [Path(p).name.split("_")[-1] for p in kept] == ["report.pdf"]


def test_mounted_store_is_refused_after_the_turn_let_go_of_its_session(sandbox, monkeypatch):
    """A reply is checked when the session is no longer bound, so a container of one session is not found by its id."""
    volume, attached = sandbox
    paths = ["/data/aws/credentials", "/data/report.pdf"]
    attached(paths, started_with=[f"{volume / 'aws'}:/root/.aws", f"{volume}:/data"])
    monkeypatch.setenv("TERMINAL_DOCKER_VOLUMES", json.dumps([f"{volume}:/data"]))
    monkeypatch.setattr("gateway.media_fetch._active_remote_env", lambda: None)
    assert BasePlatformAdapter.filter_local_delivery_paths(paths) == [str((volume / "report.pdf").resolve())]
    monkeypatch.setenv("TERMINAL_ENV", "local")
    store = str((volume / "aws" / "credentials").resolve())
    assert BasePlatformAdapter.filter_local_delivery_paths([store]) == [store]


def test_live_sandbox_own_folders_are_mounts_too(sandbox, monkeypatch):
    volume, attached = sandbox
    monkeypatch.setenv("CODEX_HOME", str(volume / "workspace"))
    kept = attached(["/workspace/auth.json", "/workspace/plot.pdf"],
                    own_mounts=[f"{volume / 'home'}:/root", f"{volume / 'workspace'}:/workspace"])
    assert [Path(p).name.split("_")[-1] for p in kept] == ["plot.pdf"]


@pytest.mark.parametrize("backend", ["ssh", "modal", "docker"])
def test_live_sandbox_does_not_hand_over_a_moved_login_under_its_own_path(sandbox, monkeypatch, backend):
    """An ssh host can be this machine, or share its home."""
    volume, attached = sandbox
    login = str(volume / "claude-work" / ".credentials.json")
    kept = attached([login, str(volume / "claude-work" / "plot.pdf")], backend=backend)
    assert [Path(p).name.split("_")[-1] for p in kept] == ["plot.pdf"]
    assert attached(["/tmp/link.txt"], backend=backend, link=login) == []
    monkeypatch.setattr("gateway.media_policy.media_delivery_allow_dirs", lambda: str(volume / "claude-work"))
    assert len(attached(["/tmp/link.txt"], backend=backend, link=login)) == 1


@pytest.mark.parametrize("backend, seen_as", [("ssh", None), ("docker", "/h")])
def test_live_sandbox_does_not_hand_over_an_added_cli_account(home, sandbox, monkeypatch, backend, seen_as):
    """A Hermes home at a place of its own: read over ssh to this machine, or mounted outside the container home."""
    _volume, attached = sandbox
    root = home.parent / "hermes"
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setattr("gateway.platforms.base._HERMES_ROOT", root)
    (root / "profiles" / "work").mkdir(parents=True)
    base = seen_as or str(root)
    login = "cli-logins/some-cli/account-x1/.credentials.json"
    kept = attached([f"{base}/{login}", f"{base}/profiles/work/{login}", f"{base}/out/plot.pdf"],
                    f"{root}:/h", backend=backend)
    assert [Path(p).name.split("_")[-1] for p in kept] == ["plot.pdf"]


def test_live_sandbox_working_folder_that_is_the_home_is_refused_at_any_mount(sandbox, monkeypatch):
    """The container's own bind says the working folder is its home; a second mount of a store in it is refused too."""
    volume, attached = sandbox
    monkeypatch.setenv("TERMINAL_CONTAINER_PERSISTENT", "false")
    monkeypatch.setenv("TERMINAL_DOCKER_ENV", json.dumps({"HOME": "/workspace"}))
    (volume / ".hermes").mkdir()
    for name in ("auth.json", "plot.pdf"):
        (volume / ".hermes" / name).write_text("x", encoding="utf-8")
    kept = attached(["/data/auth.json", "/data/plot.pdf", str(volume / ".hermes" / "auth.json")], f"{volume / '.hermes'}:/data",
                    own_mounts=[f"{volume}:/workspace"])
    assert [Path(p).name.split("_")[-1] for p in kept] == ["plot.pdf"]
    # Outside that session's turn, the host path is refused as well.
    monkeypatch.setattr("gateway.media_fetch._active_remote_env", lambda: None)
    assert validate_media_delivery_path(str(volume / ".hermes" / "auth.json")) is None


def test_live_sandbox_does_not_hand_over_a_store_of_its_own_sandbox_folder(home, sandbox, monkeypatch):
    _volume, attached = sandbox
    store = home.parent / "sandboxes" / "docker" / "default" / "workspace" / ".hermes"
    store.mkdir(parents=True)
    (store / "auth.json").write_text("x", encoding="utf-8")
    monkeypatch.setenv("TERMINAL_DOCKER_ENV", json.dumps({"HOME": "/workspace"}))
    assert attached(["/data/auth.json"], f"{store}:/data") == []


def test_live_sandbox_still_hands_over_other_mounted_files(home, sandbox, monkeypatch):
    """A mounted private or system folder, an operator's allowed folder and a backend without these mounts are as before."""
    volume, attached = sandbox
    app = home / ".config" / "app"
    app.mkdir(parents=True)
    assert len(attached(["/data/plot.pdf"], f"{app}:/data")) == 1
    # A deeper mount hides the store: the container's file is another one, which the gateway cannot see here.
    assert len(attached(["/data/aws/credentials"], f"{volume}:/data", f"{app}:/data/aws")) == 1
    assert len(attached(["/data/claude-work/.credentials.json"], f"{volume}:/data", backend="modal")) == 1
    monkeypatch.setattr("gateway.media_policy.media_delivery_allow_dirs", lambda: str(volume / "aws"))
    assert len(attached(["/tmp/link.txt"], f"{volume}:/data", link="/data/aws/credentials")) == 1
