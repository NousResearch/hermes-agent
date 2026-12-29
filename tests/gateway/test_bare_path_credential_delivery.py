"""A reply that names a home credential store in prose must neither upload it nor lose the name (#154893)."""

import json
from pathlib import Path

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult, validate_media_delivery_path
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource
from terminal_backends.terminal_scope import TerminalPolicyRefusal, reset_terminal_scope, set_terminal_scope

_HOME_STORES = (".claude/settings.json", ".claude/.credentials.json", ".claude.json", ".codex/auth.json",
                ".netrc", ".git-credentials", ".npmrc")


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


@pytest.mark.parametrize("mount, media", [
    ("", "/root/.netrc"),
    ("", "/root/.ssh/id_rsa"),
    ("", "/root/.hermes/auth.json"),
    ("", "/root/.hermes/profiles/work/auth.json"),
    ("", "/root/.hermes/profiles/work/home/.netrc"),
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
@pytest.mark.parametrize("folder", ["~/work-login", "~"])
def test_logins_in_a_moved_cli_config_folder_are_refused(home, monkeypatch, env, rel, folder):
    """The variable moves the login out of ``~/.claude`` / ``~/.codex``; other files in that folder still deliver."""
    config_dir = home / folder.removeprefix("~").lstrip("/")
    config_dir.mkdir(exist_ok=True)
    for name in (rel, "report.pdf"):
        (config_dir / name).write_text("AUTH_TOKEN=placeholder", encoding="utf-8")
    monkeypatch.setenv(env, folder)
    media = [(str(config_dir / rel), False), (str(config_dir / "report.pdf"), False)]
    assert BasePlatformAdapter.filter_media_delivery_paths(media) == [(str((config_dir / "report.pdf").resolve()), False)]
