"""``hermes import --keep-host``: the backup replaces the agent, the host's own setup stays.

Real ``hermes backup`` of a source home, real ``hermes import --keep-host`` into a destination home
that looks like a Hermes Cloud agent (Nous sign-in, platform config, NOUS_* keys), then the undo.
"""

import errno
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import zipfile
from argparse import Namespace
from pathlib import Path

import pytest

import hermes_cli.gateway_setup_service as service_setup


@pytest.fixture(autouse=True)
def _no_real_gateway_service(monkeypatch):
    import hermes_cli.gateway as gateway_mod
    monkeypatch.setattr(service_setup, "ensure_gateway_service", lambda **kw: False)
    monkeypatch.setattr(gateway_mod, "_is_service_running", lambda: False)


def _db(path: Path, sessions: list[str]) -> None:
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY)")
        conn.executemany("INSERT INTO sessions VALUES (?)", [(s,) for s in sessions])


def _ids(path: Path) -> list[str]:
    with sqlite3.connect(path) as conn:
        return sorted(r[0] for r in conn.execute("SELECT id FROM sessions"))


def _write(root: Path, rel: str, text: str) -> None:
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    (root / rel).write_text(text)


DST_CONFIG = ("# Provisioned by Hermes Cloud\nmodel:\n  provider: nous  # host routing\n  default: Hermes-4\n"
              "nous:\n  guest: false\ncron:\n  preflight: true\ndashboard:\n  oauth:\n    client_id: agent:abc\n"
              "display:\n  skin: mono  # my pick\n")


@pytest.fixture
def homes(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    src, dst = tmp_path / "src", tmp_path / "dst"
    _write(src, "config.yaml", "model:\n  provider: openrouter\n  default: x/y\ndisplay:\n  skin: ares\n"
                               "platforms:\n  telegram:\n    enabled: true\n")
    _write(src, ".env", "OPENROUTER_API_KEY=SRC-OR\nTELEGRAM_BOT_TOKEN=SRC-TG\nNOUS_API_KEY=SRC-NOUS\n")
    _write(src, "auth.json", json.dumps({"version": 1, "active_provider": "openrouter", "providers": {
        "nous": {"access_token": "SRC-NOUS", "refresh_token": "SRC-NOUS-RT"},
        "anthropic": {"access_token": "SRC-ANT"}}}))
    _write(src, "SOUL.md", "source persona\n")
    _write(src, "memories/MEMORY.md", "source memory\n")
    _write(src, "skills/mine/SKILL.md", "# mine\n")
    _write(src, "cron/jobs.json", json.dumps({"jobs": [{"id": "srcjob"}]}))
    _db(src / "state.db", ["src-chat"])

    _write(dst, "config.yaml", DST_CONFIG)
    _write(dst, ".env", "NOUS_API_KEY=DST-NOUS\nAPI_SERVER_KEY=DST-API\nOPENROUTER_API_KEY=DST-OR\n")
    _write(dst, "auth.json", json.dumps({"version": 1, "active_provider": "nous", "providers": {
        "nous": {"access_token": "DST-NOUS", "refresh_token": "DST-NOUS-RT"}}}))
    _write(dst, "SOUL.md", "cloud persona\n")
    _write(dst, "memories/MEMORY.md", "cloud memory\n")
    _write(dst, "skills/cloud-only/SKILL.md", "# cloud only\n")
    _db(dst / "state.db", ["cloud-chat"])
    return src, dst, tmp_path


def _backup(monkeypatch, home: Path, out: Path) -> Path:
    from hermes_cli.backup import run_backup
    monkeypatch.setenv("HERMES_HOME", str(home))
    run_backup(Namespace(output=str(out)))
    return out


def _run(monkeypatch, home: Path, archive: Path, **flags):
    from hermes_cli.backup import run_import
    monkeypatch.setenv("HERMES_HOME", str(home))
    return run_import(Namespace(zipfile=str(archive), force=True, **flags))


def _import(monkeypatch, home: Path, archive: Path, **flags) -> None:
    assert _run(monkeypatch, home, archive, **flags) is None


def _undo_point(dst: Path) -> Path:
    return max((dst / "backups").glob("pre-transfer-*.zip"))


def _yaml(path: Path) -> dict:
    import hermes_yaml as yaml
    return yaml.safe_load(path.read_text())


def _tree(root: Path) -> dict[str, str]:
    """Every file the agent owns, by hash (backups and the host's own logs aside)."""
    out = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        # profiles/.deleted/ holds `hermes profile delete`'s tombstones (an undo removes a profile that way).
        if (path.is_file() and rel.parts[0] not in {"backups", "logs"} and not path.name.endswith(".lock")
                and rel.parts[:2] != ("profiles", ".deleted")):
            out[rel.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def test_keep_host_replaces_the_agent_but_keeps_its_nous_signin_and_platform_settings(homes, monkeypatch):
    src, dst, tmp = homes
    archive = _backup(monkeypatch, src, tmp / "src.zip")
    host_cfg = _yaml(dst / "config.yaml")

    _import(monkeypatch, dst, archive, keep_host=True)

    assert (dst / "SOUL.md").read_text() == "source persona\n"
    assert (dst / "memories/MEMORY.md").read_text() == "source memory\n"
    assert (dst / "skills/mine/SKILL.md").exists() and not (dst / "skills/cloud-only").exists()
    assert json.loads((dst / "cron/jobs.json").read_text())["jobs"][0]["id"] == "srcjob"
    assert _ids(dst / "state.db") == ["src-chat"]
    cfg = _yaml(dst / "config.yaml")
    assert cfg["display"] == {"skin": "ares"} and cfg["platforms"] == {"telegram": {"enabled": True}}
    for key in ("model", "nous", "cron", "dashboard"):
        assert cfg[key] == host_cfg[key]
    env = dict(line.split("=", 1) for line in (dst / ".env").read_text().split())
    assert env == {"OPENROUTER_API_KEY": "SRC-OR", "TELEGRAM_BOT_TOKEN": "SRC-TG",
                   "NOUS_API_KEY": "DST-NOUS", "API_SERVER_KEY": "DST-API"}
    auth = json.loads((dst / "auth.json").read_text())
    assert auth["providers"]["anthropic"] == {"access_token": "SRC-ANT"}
    assert auth["providers"]["nous"] == {"access_token": "DST-NOUS", "refresh_token": "DST-NOUS-RT"}
    assert auth["active_provider"] == "nous"
    assert "SRC-NOUS" not in (dst / "auth.json").read_text() + (dst / ".env").read_text()


def test_keep_host_only_merges_the_root_home(homes, monkeypatch):
    """The host set up the root home only: a profile it never had and a skill's own config.yaml
    arrive whole, while a profile's Nous tokens still never land."""
    src, dst, tmp = homes
    _write(src, "profiles/writer/config.yaml", "model:\n  provider: anthropic\ntts:\n  provider: elevenlabs\n")
    _write(src, "profiles/writer/.env", "ANTHROPIC_API_KEY=SRC-ANT\nHERMES_MAX_ITERATIONS=200\n")
    _write(src, "profiles/writer/auth.json", json.dumps({"version": 1, "providers": {
        "nous": {"access_token": "SRC-NOUS-P"}, "anthropic": {"access_token": "SRC-ANT-P"}}}))
    _write(src, "skills/tool/templates/config.yaml", "model: gpt-x\nweb: true\n")
    _write(src, "skills/tool/auth.json", '{"providers": {"nous": {}}}')

    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True)

    assert (dst / "profiles/writer/config.yaml").read_bytes() == (src / "profiles/writer/config.yaml").read_bytes()
    assert (dst / "profiles/writer/.env").read_text() == (src / "profiles/writer/.env").read_text()
    assert (dst / "skills/tool/templates/config.yaml").read_text() == "model: gpt-x\nweb: true\n"
    assert (dst / "skills/tool/auth.json").read_text() == '{"providers": {"nous": {}}}'
    profile_auth = json.loads((dst / "profiles/writer/auth.json").read_text())["providers"]
    assert profile_auth == {"anthropic": {"access_token": "SRC-ANT-P"}}


@pytest.mark.parametrize("member", ["../escaped/auth.json", "/abs/auth.json", "profiles/../auth.json"])
def test_keep_host_refuses_an_auth_member_outside_the_home(homes, monkeypatch, member):
    _src, dst, tmp = homes
    member = str(tmp) + member if member.startswith("/") else member
    archive = tmp / "crafted.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("config.yaml", "display:\n  skin: ares\n")
        zf.writestr(member, json.dumps({"version": 1, "providers": {"x": {"access_token": "CRAFTED"}}}))

    result = _run(monkeypatch, dst, archive, keep_host=True)

    target = (dst / member).resolve()
    assert result == 1 and not (target.exists() and "CRAFTED" in target.read_text())


@pytest.mark.platforms("posix")  # a symlink needs a privilege on Windows
def test_keep_host_refuses_a_linked_folder_and_deletes_nothing(homes, monkeypatch, capsys):
    """A linked skills/ (or profile) folder: refused before any write, nothing behind it touched."""
    src, dst, tmp = homes
    archive = _backup(monkeypatch, src, tmp / "src.zip")
    outside = tmp / "outside-skills"
    _write(outside, "precious/SKILL.md", "# precious\n")
    (dst / "skills").rename(tmp / "old-skills")
    (dst / "skills").symlink_to(outside, target_is_directory=True)
    before = _tree(dst)

    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, dst, archive, keep_host=True)

    assert exc.value.code == 1 and "skills is a linked folder" in capsys.readouterr().out
    assert (outside / "precious/SKILL.md").read_text() == "# precious\n"
    assert _tree(dst) == before


def test_keep_host_clears_logins_the_backup_does_not_carry(homes, monkeypatch):
    """Replace: a backup without auth.json/.env leaves only the host's Nous sign-in and keys."""
    src, dst, tmp = homes
    (src / "auth.json").unlink()
    (src / ".env").unlink()
    store = json.loads((dst / "auth.json").read_text())
    store["providers"]["openai-codex"] = {"tokens": {"access_token": "DST-CODEX"}}
    (dst / "auth.json").write_text(json.dumps(store))

    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True)

    assert json.loads((dst / "auth.json").read_text())["providers"] == {
        "nous": {"access_token": "DST-NOUS", "refresh_token": "DST-NOUS-RT"}}
    assert (dst / ".env").read_text() == "NOUS_API_KEY=DST-NOUS\nAPI_SERVER_KEY=DST-API\n"


def test_keep_host_keeps_the_backups_config_comments(homes, monkeypatch):
    """The merged config.yaml is the backup's own document, comments included, with the host's
    sections written into it."""
    src, dst, tmp = homes
    _write(src, "config.yaml", "# my agent\nmodel:\n  provider: openrouter\ndisplay:\n  skin: ares  # dark\n")

    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True)

    text = (dst / "config.yaml").read_text()
    assert text.startswith("# my agent\n") and "skin: ares  # dark" in text
    assert _yaml(dst / "config.yaml")["model"] == {"provider": "nous", "default": "Hermes-4"}


def test_transfer_then_undo_returns_the_agent_byte_for_byte(homes, monkeypatch):
    """Undo restores the undo point with replace semantics: files the transfer brought (the source's
    cron/jobs.json, its skills, a new profile) go, and config.yaml keeps its comments."""
    src, dst, tmp = homes
    _write(src, "profiles/writer/config.yaml", "display:\n  skin: ares\n")
    _write(dst, "profiles/solo/SOUL.md", "a profile only the cloud agent has\n")
    before = _tree(dst)
    archive = _backup(monkeypatch, src, tmp / "src.zip")

    _import(monkeypatch, dst, archive, keep_host=True)
    assert (dst / "cron/jobs.json").exists() and (dst / "profiles/writer").is_dir()
    assert (dst / "profiles/solo/SOUL.md").exists()  # not in the backup: left as it is
    _import(monkeypatch, dst, _undo_point(dst), keep_host=True)

    after = _tree(dst)
    after.pop("state.db"), before.pop("state.db")  # restored page by page: compared by content
    assert after == before
    assert not (dst / "profiles/writer").exists()  # the profile the transfer brought is gone again
    assert (dst / "config.yaml").read_text() == DST_CONFIG
    assert _ids(dst / "state.db") == ["cloud-chat"]


@pytest.mark.parametrize("spelling", [
    "platforms:\n  telegram:\n    enabled: true\n",
    "gateway:\n  telegram:\n    enabled: true\n",
    "telegram:\n  enabled: true\n",
])
def test_a_bot_switched_off_by_the_transfer_comes_back_on_from_the_messaging_page(homes, monkeypatch, spelling):
    """Every spelling of ``enabled`` the gateway reads: after ``--messaging-off`` the Messaging page's
    switch (``platforms.<id>.enabled``) alone turns the bot back on."""
    from gateway.config import Platform, load_gateway_config
    from hermes_cli.web_server_messaging import _write_platform_enabled
    src, dst, tmp = homes
    _write(src, "config.yaml", spelling)
    _write(src, ".env", "TELEGRAM_BOT_TOKEN=SRC-TG\n")
    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True, messaging_off=True)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "SRC-TG")
    assert not load_gateway_config().platforms[Platform.TELEGRAM].enabled

    _write_platform_enabled("telegram", True)

    assert load_gateway_config().platforms[Platform.TELEGRAM].enabled


def test_a_transfer_brings_the_bots_switched_off_and_its_undo_brings_the_cloud_bot_back(homes, monkeypatch, capsys):
    """``--messaging-off``: every bot the backup runs (an ``enabled`` flag or just a token), in the
    root and in a profile, arrives off with its token and settings; the undo (no flag) puts the
    cloud agent's own enabled bot back byte for byte."""
    src, dst, tmp = homes
    _write(src, "config.yaml", "display:\n  skin: ares\nplatforms:\n  telegram:\n    enabled: true\n"
                               "    reply_to_mode: all\ndiscord:\n  require_mention: true\n")
    _write(src, ".env", "TELEGRAM_BOT_TOKEN=SRC-TG\nDISCORD_BOT_TOKEN=SRC-DC\nSLACK_BOT_TOKEN=\n")
    _write(src, "profiles/writer/config.yaml", "platforms:\n  telegram:\n    enabled: true\n")
    _write(src, "profiles/writer/.env", "TELEGRAM_BOT_TOKEN=WRITER-TG\n")
    _write(dst, "config.yaml", DST_CONFIG + "platforms:\n  discord:\n    enabled: true\n")
    _write(dst, ".env", "NOUS_API_KEY=DST-NOUS\nDISCORD_BOT_TOKEN=DST-DC\n")
    before = _tree(dst)
    archive = _backup(monkeypatch, src, tmp / "src.zip")

    _import(monkeypatch, dst, archive, keep_host=True, messaging_off=True)

    cfg, writer = _yaml(dst / "config.yaml"), _yaml(dst / "profiles/writer/config.yaml")
    assert cfg["platforms"] == {"telegram": {"enabled": False, "reply_to_mode": "all"},
                                "discord": {"enabled": False}}
    assert cfg["discord"] == {"require_mention": True} and cfg["display"] == {"skin": "ares"}
    assert "slack" not in cfg["platforms"]  # a blank token runs nothing
    assert writer == {"platforms": {"telegram": {"enabled": False}}}
    assert "TELEGRAM_BOT_TOKEN=SRC-TG" in (dst / ".env").read_text()
    assert "DISCORD_BOT_TOKEN=SRC-DC" in (dst / ".env").read_text()
    assert (dst / "profiles/writer/.env").read_text() == "TELEGRAM_BOT_TOKEN=WRITER-TG\n"
    assert "Messaging switched off: Discord, Telegram\n" in capsys.readouterr().out

    from gateway.config import Platform, load_gateway_config
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "SRC-TG")
    monkeypatch.setenv("DISCORD_BOT_TOKEN", "SRC-DC")
    gateway = load_gateway_config()
    assert not gateway.platforms[Platform.TELEGRAM].enabled and not gateway.platforms[Platform.DISCORD].enabled
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN"), monkeypatch.delenv("DISCORD_BOT_TOKEN")

    _import(monkeypatch, dst, _undo_point(dst), keep_host=True)
    after = _tree(dst)
    after.pop("state.db"), before.pop("state.db")
    assert after == before and _yaml(dst / "config.yaml")["platforms"] == {"discord": {"enabled": True}}


def test_a_transfer_leaves_what_no_backup_carries_when_home_is_the_hermes_home(homes, monkeypatch):
    """Hermes Cloud runs with HOME set to the Hermes home: the agent's workspace and the container's
    dotfiles sit beside the agent's files, and a backup from another machine never carries them."""
    src, dst, tmp = homes
    monkeypatch.setattr(Path, "home", lambda: dst)
    kept = {"workspace/app/main.py": "print('cloud')\n", ".ssh/id_ed25519": "KEY\n",
            ".config/gh/hosts.yml": "github.com: {}\n", "home/notes.txt": "notes\n"}
    for rel, text in kept.items():
        _write(dst, rel, text)
    _write(dst, "sessions/cloud.json", "{}\n")
    _write(dst, "skills/cloud-only/.hidden", "x\n")  # only the root's dot-entries are HOME's
    for hermes_dotfile in (".op.env", ".anthropic_oauth.json"):  # Hermes' own: replaced as usual
        _write(dst, hermes_dotfile, "stale login\n")
    _write(src, "plugins/mine/plugin.yaml", "name: mine\n")

    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True)

    assert {rel: (dst / rel).read_text() for rel in kept} == kept
    assert not (dst / "skills/cloud-only").exists() and not (dst / "sessions/cloud.json").exists()
    assert not (dst / ".op.env").exists() and not (dst / ".anthropic_oauth.json").exists()
    _import(monkeypatch, dst, _undo_point(dst), keep_host=True)
    assert not (dst / "plugins/mine").exists() and {rel: (dst / rel).read_text() for rel in kept} == kept


def test_undo_removes_the_profile_the_transfer_brought_only_after_releasing_its_lock(homes, monkeypatch):
    """Removing a home whose gateway.lock the import still holds fails on Windows and frees the
    lock on POSIX: the undo tombstones it under the reservation, then deletes it like
    ``hermes profile delete`` once the reservation is released."""
    from hermes_cli import profiles
    from gateway.runtime_ownership import held_by_this_process
    from hermes_constants import named_profile_is_deleted
    src, dst, tmp = homes
    _write(src, "profiles/writer/config.yaml", "display:\n  skin: ares\n")
    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True)
    seen, real_delete = [], profiles.delete_profile

    def delete(name, yes=False):
        home = dst / "profiles" / name
        seen.append((name, held_by_this_process(home), named_profile_is_deleted(home)))
        return real_delete(name, yes=yes)

    monkeypatch.setattr(profiles, "delete_profile", delete)
    _write(dst, "profiles/later/SOUL.md", "independent\n")
    _import(monkeypatch, dst, _undo_point(dst), keep_host=True)
    assert (dst / "profiles/later/SOUL.md").read_text() == "independent\n"

    assert seen == [("writer", False, True)] and not (dst / "profiles/writer").exists()


@pytest.mark.parametrize("spelling", ["memory-provider/store.json", "memory-provider\\store.json"],
                         ids=["slash", "backslash"])
def test_undo_point_holds_the_memory_provider_files_outside_the_home(homes, monkeypatch, install_memory_provider, spelling):
    """A source's external memory file must not irreversibly replace the cloud copy, however the
    archive separates its folders: the undo point holds the file the restore replaces."""
    src, dst, tmp = homes
    for home in (src, dst):
        install_memory_provider(home, "memory-provider")
    archive = _backup(monkeypatch, src, tmp / "src.zip")
    member = "_external/memory-provider/store.json"
    with zipfile.ZipFile(archive, "a") as zf:
        zf.writestr("_external/" + spelling, '{"memory": "source"}\n')
    _write(tmp, "memory-provider/store.json", '{"memory": "cloud"}\n')
    external_file = tmp / "memory-provider/store.json"

    _import(monkeypatch, dst, archive, keep_host=True)
    assert external_file.read_text() == '{"memory": "source"}\n'
    with zipfile.ZipFile(_undo_point(dst)) as zf:
        assert zf.read(member) == b'{"memory": "cloud"}\n'

    _import(monkeypatch, dst, _undo_point(dst), keep_host=True)
    assert external_file.read_text() == '{"memory": "cloud"}\n'


@pytest.mark.parametrize("active", [False, True], ids=["provider-installed", "provider-active"])
def test_keep_host_leaves_the_proxy_token_out_of_its_undo_point_where_a_provider_declares_the_home(
        homes, monkeypatch, install_memory_provider, active):
    """A provider declaring the folder that holds the Hermes home does not carry a ``_external/``
    proxy-token member into the plan: the live token is neither replaced nor copied into the undo point,
    also when the provider is the active one, whose declared files every full backup collects."""
    src, dst, tmp = homes
    for home in (src, dst):
        install_memory_provider(home, "dst")
    if active:
        with (dst / "config.yaml").open("a") as config:
            config.write("memory:\n  provider: declaring\n")
    (dst / "proxy_token").write_text("live-token\n")
    (dst / ".proxy_token.k2v9x1aq.tmp").write_text("staged-token\n")
    archive = _backup(monkeypatch, src, tmp / "src.zip")
    with zipfile.ZipFile(archive, "a") as zf:
        zf.writestr("_external/dst/proxy_token", "archived-token\n")
        zf.writestr("_external/dst/notes.txt", "source notes\n")

    _import(monkeypatch, dst, archive, keep_host=True)
    assert (dst / "proxy_token").read_text() == "live-token\n"
    assert (dst / "notes.txt").read_text() == "source notes\n"
    with zipfile.ZipFile(_undo_point(dst)) as zf:
        names = zf.namelist()
    assert [n for n in names if "proxy_token" in n.casefold()] == []
    if active:  # the provider's other files stay in
        assert "_external/dst/SOUL.md" in names


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("active", [False, True], ids=["provider-installed", "provider-active"])
def test_undo_brings_back_a_file_under_a_linked_provider_folder_whose_real_name_has_a_backslash(
        homes, monkeypatch, install_memory_provider, active):
    """A provider folder declared as a link to a folder named ``provider\\data``: the undo point names
    the replaced file so that undoing writes its bytes back to that same file, also when the provider
    is the active one and a full backup would name the file by its folder's real name."""
    src, dst, tmp = homes
    store = tmp / "provider\\data"
    store.mkdir()
    (tmp / "provider-state").symlink_to(store, target_is_directory=True)
    marker = store / "marker.txt"
    marker.write_text("original\n")
    for home in (src, dst):
        install_memory_provider(home, "provider-state")
    if active:
        with (dst / "config.yaml").open("a") as config:
            config.write("memory:\n  provider: declaring\n")
    archive = _backup(monkeypatch, src, tmp / "src.zip")
    with zipfile.ZipFile(archive, "a") as zf:
        zf.writestr("_external/provider-state/marker.txt", "replacement\n")

    _import(monkeypatch, dst, archive, keep_host=True)
    assert marker.read_text() == "replacement\n"

    assert _run(monkeypatch, dst, _undo_point(dst), keep_host=True) is None
    assert marker.read_text() == "original\n"


def test_undo_after_an_import_run_twice_brings_back_the_files_only_the_second_run_replaced(
        homes, monkeypatch, install_memory_provider):
    """The first run installs the memory provider and leaves its file out; the second run, which
    reuses the first run's undo point, replaces that file. Undoing brings back its original bytes."""
    src, dst, tmp = homes
    install_memory_provider(src, "provider-state")
    archive = _backup(monkeypatch, src, tmp / "src.zip")
    with zipfile.ZipFile(archive, "a") as zf:
        zf.writestr("_external/provider-state/marker.txt", "replacement\n")
    _write(tmp, "provider-state/marker.txt", "original\n")
    marker = tmp / "provider-state/marker.txt"

    assert _run(monkeypatch, dst, archive, keep_host=True) == 1
    assert marker.read_text() == "original\n"
    _import(monkeypatch, dst, archive, keep_host=True)
    assert marker.read_text() == "replacement\n"
    assert len(list((dst / "backups").glob("pre-transfer-*.zip"))) == 1

    assert _run(monkeypatch, dst, _undo_point(dst), keep_host=True) is None
    assert marker.read_text() == "original\n"


def test_an_undo_that_may_finish_on_a_second_run_asks_for_the_undo_again_not_the_transfer(
        homes, monkeypatch, capsys, install_memory_provider):
    """The transfer's prune removes the memory provider plugin this agent ran (the archive lacks it),
    so undoing reinstalls it and leaves that provider's files outside the home for a second undo run.
    The text both Cloud clients show for that failed undo must not send the user back to the transfer
    the undo reverses; running the undo again finishes it."""
    from hermes_cli.cloud_agents.transfer import failure_text
    src, dst, tmp = homes
    install_memory_provider(dst, "host-state", name="hostprov")
    with (dst / "config.yaml").open("a") as config:
        config.write("memory:\n  provider: hostprov\n")
    _write(tmp, "host-state/marker.txt", "host original\n")
    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True)
    undo = _undo_point(dst)
    capsys.readouterr()

    assert _run(monkeypatch, dst, undo, keep_host=True) == 1
    text = failure_text(capsys.readouterr().out.splitlines()[-40:])

    assert "transfer" not in text.casefold()
    assert text.splitlines()[-1].startswith("Run it again:")
    assert _run(monkeypatch, dst, undo, keep_host=True) is None
    assert (dst / "SOUL.md").read_text() == "cloud persona\n" and not (dst / "skills/mine").exists()


def test_a_keep_host_import_that_restarted_its_gateway_does_not_say_the_gateway_was_not_started(
        homes, monkeypatch, capsys, install_memory_provider):
    """On an s6 host a --keep-host import pauses the gateway and starts it again after the restore,
    also when the import installed a memory provider plugin and asks for a second run. Its closing
    lines must not claim the gateway was left stopped; the second run pauses it again and finishes."""
    from gateway import control_socket
    from hermes_cli.backup_keep_host import policy as keep_host
    from hermes_cli import profiles_remove, service_manager
    src, dst, tmp = homes
    started = []

    class Manager:
        def _run_svc(self, *args):
            pass

        def start(self, slot):
            started.append(slot)

    monkeypatch.setattr(keep_host, "_s6_slot", lambda home: "gateway-default")
    monkeypatch.setattr(service_manager, "S6ServiceManager", Manager)
    monkeypatch.setattr(control_socket, "pause_gateway_for_update", lambda home, timeout: {"pausing": True})
    monkeypatch.setattr(profiles_remove, "wait_profile_unowned", lambda home, timeout: True)
    install_memory_provider(src, ".memstore")
    with (src / "config.yaml").open("a") as config:
        config.write("memory:\n  provider: declaring\n")
    _write(tmp, ".memstore/peer.json", "peer\n")
    archive = _backup(monkeypatch, src, tmp / "src.zip")
    (tmp / ".memstore/peer.json").unlink()
    capsys.readouterr()

    assert _run(monkeypatch, dst, archive, keep_host=True) == 1
    out = capsys.readouterr().out

    assert started == ["gateway-default"]
    assert "was not started" not in out
    assert out.splitlines()[-1] == "Run the same import again; it may restore them."
    _import(monkeypatch, dst, archive, keep_host=True)
    assert (tmp / ".memstore/peer.json").read_text() == "peer\n"
    assert started == ["gateway-default"] * 2


@pytest.mark.parametrize("refusal", [errno.EXDEV, errno.EBUSY], ids=["cross-device", "busy"])
def test_a_second_run_that_cannot_rename_its_extended_undo_point_leaves_it_and_restores_nothing(
        homes, monkeypatch, capsys, install_memory_provider, refusal):
    """The second run adds the files it will replace to the first run's undo point by renaming a full
    copy over it. When that rename fails, the undo point keeps its bytes (no copy is written over it,
    even one that runs out of space), no staged copy is left, and the run refuses before replacing
    anything."""
    import shutil
    src, dst, tmp = homes
    install_memory_provider(src, "provider-state")
    archive = _backup(monkeypatch, src, tmp / "src.zip")
    with zipfile.ZipFile(archive, "a") as zf:
        zf.writestr("_external/provider-state/marker.txt", "replacement\n")
    _write(tmp, "provider-state/marker.txt", "original\n")
    marker = tmp / "provider-state/marker.txt"
    assert _run(monkeypatch, dst, archive, keep_host=True) == 1
    undo = _undo_point(dst)
    before = undo.read_bytes()
    real_replace, real_copy = os.replace, shutil.copyfile

    def replace(src_path, dst_path, *args, **kwargs):
        if Path(dst_path) == undo:
            raise OSError(refusal, "rename refused")
        return real_replace(src_path, dst_path, *args, **kwargs)

    def copy_out_of_space(src_path, dst_path, *args, **kwargs):
        if Path(dst_path) == undo:
            Path(dst_path).write_bytes(Path(src_path).read_bytes()[:12])
            raise OSError(errno.ENOSPC, "no space left")
        return real_copy(src_path, dst_path, *args, **kwargs)

    monkeypatch.setattr(os, "replace", replace)
    monkeypatch.setattr(shutil, "copyfile", copy_out_of_space)
    capsys.readouterr()
    with pytest.raises(SystemExit) as refused:
        _run(monkeypatch, dst, archive, keep_host=True)

    assert refused.value.code == 1
    assert "could not back up this agent first (the undo point)" in capsys.readouterr().out
    assert undo.read_bytes() == before
    assert list(undo.parent.glob("*.partial")) == []
    assert marker.read_text() == "original\n"


@pytest.mark.platforms("posix")
def test_keep_host_leaves_out_external_files_no_installed_provider_declares(homes, monkeypatch, capsys):
    """Members the restore does not write are neither backed up into the undo point nor able to
    refuse the import (here: a linked file they would otherwise replace)."""
    src, dst, tmp = homes
    archive = _backup(monkeypatch, src, tmp / "src.zip")
    with zipfile.ZipFile(archive, "a") as zf:
        zf.writestr("_external/notes/mine.txt", "from the archive\n")
        zf.writestr("_external/linked.txt", "from the archive\n")
    _write(tmp, "notes/mine.txt", "mine\n")
    (tmp / "linked.txt").symlink_to(tmp / "notes/mine.txt")

    assert _run(monkeypatch, dst, archive, keep_host=True) == 1

    assert (tmp / "notes/mine.txt").read_text() == "mine\n"
    assert (dst / "SOUL.md").read_text() == "source persona\n"
    with zipfile.ZipFile(_undo_point(dst)) as zf:
        assert not [n for n in zf.namelist() if n.startswith("_external/")]
    assert "_external/linked.txt: no installed memory provider declares" in capsys.readouterr().out


def test_a_retry_after_a_failed_restore_keeps_the_first_undo_point(homes, monkeypatch, capsys):
    """A restore that wrote files and failed names its undo point; the retry reuses it instead of
    backing up the half-restored agent, and the refusal message is never claimed."""
    from hermes_cli import backup
    src, dst, tmp = homes
    _write(src, "profiles/first/SOUL.md", "first")
    archive = _backup(monkeypatch, src, tmp / "src.zip")
    real = backup._extract_member_atomically

    def failing(zf, member, target, mode=None):
        if member == "SOUL.md":
            raise OSError("disk full")
        return real(zf, member, target, mode)

    monkeypatch.setattr(backup, "_extract_member_atomically", failing)
    assert _run(monkeypatch, dst, archive, keep_host=True) == 1
    out = capsys.readouterr().out
    first = _undo_point(dst)
    assert f"Undo point: {first}" in out and "no files restored" not in out
    assert (dst / "skills/cloud-only/SKILL.md").exists()  # nothing pruned after a failed restore

    monkeypatch.setattr(backup, "_extract_member_atomically", real)
    _write(src, "profiles/second/SOUL.md", "second")
    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "retry.zip"), keep_host=True)
    assert (dst / "profiles/second/SOUL.md").exists()
    assert f"Undo point: {first}" in capsys.readouterr().out
    assert sorted((dst / "backups").glob("pre-transfer-*.zip")) == [first]
    _import(monkeypatch, dst, first, keep_host=True)
    assert (dst / "SOUL.md").read_text() == "cloud persona\n"
    assert not (dst / "profiles/first").exists()
    assert not (dst / "profiles/second").exists()


def test_plain_import_is_unchanged(homes, monkeypatch):
    """Without --keep-host the archive's own Nous sign-in and config win, as before."""
    src, dst, tmp = homes
    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"))
    assert _yaml(dst / "config.yaml")["model"]["provider"] == "openrouter"
    assert "NOUS_API_KEY=SRC-NOUS" in (dst / ".env").read_text()
    assert (dst / "skills/cloud-only/SKILL.md").exists()  # a plain import never removes files
    assert not (dst / "backups").exists() or not list((dst / "backups").glob("pre-transfer-*"))


def test_a_repeated_host_key_in_the_backup_never_replaces_the_cloud_key():
    """.env loading takes the last assignment: a backup whose first one matches still gets merged."""
    from hermes_cli.backup_keep_host.messaging import merge_env
    merged = merge_env("API_SERVER_KEY=cloud\nOPENAI_API_KEY=mine\nAPI_SERVER_KEY=laptop\n", "API_SERVER_KEY=cloud\n")
    assert [line for line in merged.splitlines() if line.startswith("API_SERVER_KEY=")][-1] == "API_SERVER_KEY=cloud"
    assert "OPENAI_API_KEY=mine" in merged


def _jobs(home: Path) -> dict[str, dict]:
    from cron import jobs as cron_jobs
    with cron_jobs.use_cron_store(home):
        return {job["name"]: job for job in cron_jobs.list_jobs(include_disabled=True)}


@pytest.mark.parametrize("transfer", [True, False])
def test_a_transfer_brings_the_routines_paused_and_a_plain_keep_host_import_does_not(
        homes, monkeypatch, capsys, transfer):
    """``--routines-paused``: every job the backup brings, in the root and in a profile, arrives
    paused the way ``hermes cron pause`` pauses it, so it runs on one machine only; a profile only
    the cloud agent has keeps its jobs running, and the sender keeps its own as they were."""
    from cron import jobs as cron_jobs
    from hermes_cli.web_routers.actions import _import_report
    from hermes_cli.web_server_gateway import _ACTION_LOG_STARTS
    src, dst, tmp = homes
    (src / "cron/jobs.json").unlink()
    _write(src, "profiles/writer/config.yaml", "display:\n  skin: ares\n")
    _write(dst, "profiles/cloud/config.yaml", "display:\n  skin: mono\n")
    for home, name in ((src, "Weekly report"), (src / "profiles/writer", "Writer digest"),
                       (dst / "profiles/cloud", "Cloud check")):
        with cron_jobs.use_cron_store(home):
            cron_jobs.create_job("Summarize the notes.", "every 1d", name=name)
    with cron_jobs.use_cron_store(src):
        cron_jobs.pause_job(cron_jobs.create_job("Collect links.", "every 2h", name="Research notes")["id"])
    sender = (src / "cron/jobs.json").read_bytes()
    capsys.readouterr()

    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True,
            messaging_off=transfer, routines_paused=transfer)

    root, writer = _jobs(dst), _jobs(dst / "profiles/writer")
    assert set(root) == {"Weekly report", "Research notes"} and set(writer) == {"Writer digest"}
    assert root["Weekly report"]["state"] == ("paused" if transfer else "scheduled")
    assert writer["Writer digest"]["state"] == ("paused" if transfer else "scheduled")
    assert root["Research notes"]["state"] == "paused"
    assert all(job["last_run_at"] is None for job in [*root.values(), *writer.values()])
    assert _jobs(dst / "profiles/cloud")["Cloud check"]["state"] == "scheduled"
    assert (src / "cron/jobs.json").read_bytes() == sender
    log = tmp / "import.log"
    log.write_text(capsys.readouterr().out)
    monkeypatch.setitem(_ACTION_LOG_STARTS, "import", (4242, 0))
    assert _import_report(log, 4242).get("routines_paused") == (2 if transfer else None)


@pytest.mark.parametrize("live_mode", [0o640, None])
def test_the_paused_routine_list_gets_the_owner_and_mode_a_plain_restore_gives_it(homes, monkeypatch, live_mode):
    """Pausing rewrites the job list in a staging store, but the published file still takes the
    live file's owner and mode (or the new-file mode, and no chown, when there was none)."""
    import shutil
    import stat

    from cron import jobs as cron_jobs
    src, dst, tmp = homes
    (src / "cron/jobs.json").unlink()
    with cron_jobs.use_cron_store(src):
        cron_jobs.create_job("Summarize the notes.", "every 1d", name="Weekly report")
    archive = _backup(monkeypatch, src, tmp / "src.zip")
    if live_mode is not None:
        _write(dst, "cron/jobs.json", json.dumps({"jobs": []}))
        os.chmod(dst / "cron/jobs.json", live_mode)
    plain = tmp / "plain"
    shutil.copytree(dst, plain)
    chowns = []
    real_chown = os.chown

    def chown(path, uid, gid, *args, **kwargs):
        chowns.append((Path(path), uid, gid))
        return real_chown(path, uid, gid, *args, **kwargs)

    monkeypatch.setattr(os, "chown", chown)
    _import(monkeypatch, plain, archive, keep_host=True)
    _import(monkeypatch, dst, archive, keep_host=True, messaging_off=True, routines_paused=True)

    def mode(home: Path) -> int:
        return stat.S_IMODE((home / "cron/jobs.json").stat().st_mode)

    def owner_calls(home: Path) -> list:
        target = (home / "cron/jobs.json").resolve()
        return [(uid, gid) for path, uid, gid in chowns if path.resolve() == target]

    assert _jobs(dst)["Weekly report"]["state"] == "paused"
    assert mode(dst) == mode(plain) == (live_mode or mode(plain))
    live = (os.getuid(), os.getgid())
    assert owner_calls(dst) == owner_calls(plain) == ([live] if live_mode is not None else [])


def _due_watch(monkeypatch, home: Path, witness: Path) -> None:
    """A script-only job, already due, that appends to ``witness`` each time it runs."""
    from datetime import UTC, datetime, timedelta

    from cron import jobs as cron_jobs
    _write(home, "scripts/probe.sh", f"printf 'fired\\n' >> '{witness}'\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    with cron_jobs.use_cron_store(home):
        cron_jobs.create_job("Watch.", "every 1h", name="Watch", no_agent=True, script="probe.sh")
        rows = cron_jobs.load_jobs()
        for row in rows:
            row["next_run_at"] = (datetime.now(UTC) - timedelta(seconds=4)).isoformat()
        cron_jobs.save_jobs(rows)


def _tick(monkeypatch, home: Path) -> None:
    """The tick a system crontab runs (``hermes cron tick``): no gateway."""
    from cron.scheduler import tick
    monkeypatch.setenv("HERMES_HOME", str(home))
    tick(verbose=False, headless=True)


def _fired(witness: Path) -> int:
    return len(witness.read_text().splitlines()) if witness.exists() else 0


@pytest.mark.parametrize("transfer", [True, False])
def test_a_tick_at_any_point_of_a_transfer_never_runs_a_copied_routine(homes, monkeypatch, transfer):
    """A tick from outside the gateway between any two restored files, and at the end, finds no
    runnable copy (control: without the transfer's options the same ticks run it)."""
    from hermes_cli.backup_keep_host.policy import KeepHostImport
    src, dst, tmp = homes
    (src / "cron/jobs.json").unlink()
    witness = tmp / "fired.txt"
    _due_watch(monkeypatch, src, witness)
    # The receiver already has the script, so a tick can fire the copy whichever of the job list
    # and the script the restore writes first (the backup's member order follows the filesystem).
    _write(dst, "scripts/probe.sh", (src / "scripts/probe.sh").read_text())
    archive = _backup(monkeypatch, src, tmp / "src.zip")
    publish, finish = KeepHostImport.publish, KeepHostImport.finish

    def ticking(original):
        def run(self, *args):
            _tick(monkeypatch, dst)
            return original(self, *args)
        return run

    monkeypatch.setattr(KeepHostImport, "publish", ticking(publish))
    monkeypatch.setattr(KeepHostImport, "finish", ticking(finish))
    _import(monkeypatch, dst, archive, keep_host=True, messaging_off=transfer, routines_paused=transfer)
    _tick(monkeypatch, dst)

    assert _fired(witness) == (0 if transfer else 1)


def test_a_job_an_older_writer_saved_without_an_id_arrives_paused(homes, monkeypatch):
    """Older writers saved ``job_id`` instead of ``id`` (the due scan repairs it); the transfer
    repairs it the same way before pausing, instead of failing the restore."""
    from datetime import UTC, datetime, timedelta
    src, dst, tmp = homes
    (src / "cron/jobs.json").write_text(json.dumps({"jobs": [{
        "job_id": "legacy01", "name": "Legacy", "prompt": "Collect links.",
        "schedule": {"kind": "interval", "minutes": 60, "display": "every 60m"}, "enabled": True,
        "state": "scheduled", "next_run_at": (datetime.now(UTC) + timedelta(hours=1)).isoformat()}]}))

    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True,
            messaging_off=True, routines_paused=True)

    legacy = _jobs(dst)["Legacy"]
    assert legacy["id"] == "legacy01" and legacy["state"] == "paused"


def test_a_recurring_job_left_in_state_error_arrives_paused(homes, monkeypatch):
    """``mark_job_run`` leaves a recurring job whose next run it could not compute enabled in
    ``state: error``, and the due scan still fires it once it heals: it is a copy that could run."""
    from cron import jobs as cron_jobs
    src, dst, tmp = homes
    (src / "cron/jobs.json").unlink()
    with cron_jobs.use_cron_store(src):
        job = cron_jobs.create_job("Summarize the notes.", "every 1d", name="Stuck")
        rows = cron_jobs.load_jobs()
        next(r for r in rows if r["id"] == job["id"]).update(state="error", next_run_at=None)
        cron_jobs.save_jobs(rows)

    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True,
            messaging_off=True, routines_paused=True)

    assert not cron_jobs.is_job_runnable(_jobs(dst)["Stuck"])


def test_moving_a_transferred_routine_over_runs_each_occurrence_once(homes, monkeypatch):
    """Pause there, resume here: the receiver's copy starts at its next future run, so the occurrence
    the sender already ran is not run again. A job the user had paused keeps its own resume."""
    from datetime import UTC, datetime

    from cron import jobs as cron_jobs
    src, dst, tmp = homes
    (src / "cron/jobs.json").unlink()
    witness = tmp / "fired.txt"
    _due_watch(monkeypatch, src, witness)
    with cron_jobs.use_cron_store(src):
        held = cron_jobs.create_job("Collect links.", "every 2h", name="Held")
        cron_jobs.pause_job(held["id"], reason="user reason")
        rows = cron_jobs.load_jobs()
        next(r for r in rows if r["id"] == held["id"])["next_run_at"] = "2026-01-05T09:00:00+00:00"
        cron_jobs.save_jobs(rows)
    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True,
            messaging_off=True, routines_paused=True)

    _tick(monkeypatch, src)
    with cron_jobs.use_cron_store(src):
        cron_jobs.pause_job("Watch")
    with cron_jobs.use_cron_store(dst):
        resumed = cron_jobs.resume_job("Watch")
        assert cron_jobs.get_job(held["id"])["paused_reason"] == "user reason"
        held_slot = cron_jobs.get_job(held["id"])["next_run_at"]
        assert cron_jobs.resume_job(held["id"])["next_run_at"] == held_slot
    _tick(monkeypatch, dst)

    assert _fired(witness) == 1
    assert datetime.fromisoformat(resumed["next_run_at"]) > datetime.now(UTC)


def test_a_gateway_that_does_not_start_again_after_the_restore_reaches_the_action_status(tmp_path, monkeypatch, capsys):
    """The files arrived but the agent's bots and jobs are down: the status says so, not plain success."""
    from gateway import control_socket
    from hermes_cli.backup_keep_host import policy as keep_host
    from hermes_cli import profiles_remove
    from hermes_cli import service_manager
    from hermes_cli.web_routers.actions import _import_report
    from hermes_cli.web_server_gateway import _ACTION_LOG_STARTS

    class Manager:
        def _run_svc(self, *args):
            pass

        def start(self, slot):
            raise service_manager.S6Error(f"s6-svc -u {slot}: timed out")

    monkeypatch.setattr(keep_host, "_s6_slot", lambda home: "gateway-default")
    monkeypatch.setattr(service_manager, "S6ServiceManager", Manager)
    monkeypatch.setattr(control_socket, "pause_gateway_for_update", lambda home, timeout: {"pausing": True})
    monkeypatch.setattr(profiles_remove, "wait_profile_unowned", lambda home, timeout: True)
    with keep_host.gateway_paused(tmp_path):
        print("Import complete: 3 files restored")
    log = tmp_path / "import.log"
    log.write_text(capsys.readouterr().out)
    monkeypatch.setitem(_ACTION_LOG_STARTS, "import", (4242, 0))

    assert _import_report(log, 4242)["gateway_down"] == "gateway-default: s6-svc -u gateway-default: timed out"


def _deny_reading(monkeypatch, blocked: Path) -> None:
    """Make the archive writer fail on *blocked* the way a root-owned file fails for the agent."""
    real_write = zipfile.ZipFile.write

    def write(self, filename, arcname=None, *args, **kwargs):
        if Path(filename).resolve() == blocked.resolve():
            raise PermissionError(13, "Permission denied", str(filename))
        return real_write(self, filename, arcname, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "write", write)


def test_keep_host_transfer_skips_unreadable_portal_recovery_and_preserves_host_dirs(homes, monkeypatch):
    """Regression for #158231: root-owned portal-recovery/ and lost+found/ on a Cloud destination
    must neither break the pre-transfer undo point nor be overwritten/pruned by --keep-host."""
    src, dst, tmp = homes
    archive = _backup(monkeypatch, src, tmp / "src.zip")
    with zipfile.ZipFile(archive, "a") as zf:
        zf.writestr("portal-recovery/snapshots/last-ready/config.yaml", "from-archive: true\n")
        zf.writestr("lost+found/orphan.bin", "from-archive\n")
        zf.writestr("lost+found/from-archive.bin", "from-archive\n")

    _write(dst, "portal-recovery/snapshots/last-ready/config.yaml", "host-recovery: true\n")
    _write(dst, "lost+found/orphan.bin", "host-orphan\n")
    host_snapshot = dst / "portal-recovery/snapshots/last-ready/config.yaml"
    _deny_reading(monkeypatch, host_snapshot)

    _import(monkeypatch, dst, archive, keep_host=True)

    with zipfile.ZipFile(_undo_point(dst)) as zf:
        assert not any(n.startswith(("portal-recovery/", "lost+found/")) for n in zf.namelist())
    assert not list((dst / "backups").glob("pre-transfer-*.incomplete.zip"))
    assert host_snapshot.read_text() == "host-recovery: true\n"
    assert (dst / "lost+found/orphan.bin").read_text() == "host-orphan\n"
    assert not (dst / "lost+found/from-archive.bin").exists()


@pytest.mark.platforms("posix")
@pytest.mark.skipif(getattr(os, "geteuid", lambda: 1)() == 0, reason="root bypasses chmod 0o000")
def test_keep_host_transfer_succeeds_with_chmod_0000_portal_recovery_on_posix(homes, monkeypatch):
    """The same transfer with a host file the agent really cannot read (mode 0o000)."""
    src, dst, tmp = homes
    archive = _backup(monkeypatch, src, tmp / "src.zip")
    _write(dst, "portal-recovery/snapshots/last-ready/config.yaml", "host-recovery: true\n")
    host_snapshot = dst / "portal-recovery/snapshots/last-ready/config.yaml"
    host_snapshot.chmod(0o000)
    try:
        _import(monkeypatch, dst, archive, keep_host=True)
        with zipfile.ZipFile(_undo_point(dst)) as zf:
            assert not any(n.startswith("portal-recovery/") for n in zf.namelist())
        assert host_snapshot.exists()
    finally:
        host_snapshot.chmod(0o600)


def test_full_backup_excludes_portal_recovery_and_lost_and_found_at_the_hermes_root_only(tmp_path, monkeypatch):
    """Only the Hermes root's portal-recovery/ and lost+found/ belong to the host. Same-named folders
    in a skill or a named profile are user data: they stay in backups (and so in undo points)."""
    from hermes_cli.backup import _write_full_zip_backup

    home = tmp_path / ".hermes"
    _write(home, "config.yaml", "model: test\n")
    _write(home, "portal-recovery/snapshots/last-ready/config.yaml", "root-only\n")
    _write(home, "lost+found/orphan.bin", "orphan\n")
    kept = ("skills/demo/portal-recovery/notes.md", "profiles/work/portal-recovery/notes.md",
            "profiles/work/lost+found/notes.md")
    for rel in kept:
        _write(home, rel, "user content\n")
    _deny_reading(monkeypatch, home / "portal-recovery/snapshots/last-ready/config.yaml")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    out_zip = home / "backups" / "pre-transfer-test.zip"
    out_zip.parent.mkdir(parents=True)
    assert _write_full_zip_backup(out_zip, home) == out_zip
    with zipfile.ZipFile(out_zip) as zf:
        names = set(zf.namelist())
    assert {"config.yaml", *kept} <= names
    assert not any(n.startswith(("portal-recovery/", "lost+found/")) for n in names)


def test_plain_import_of_an_older_archive_leaves_the_hosts_portal_recovery_alone(homes, monkeypatch):
    """Archives made before the backup exclusion still carry portal-recovery/: a plain import must not
    write it (on Hermes Cloud the folder is root-owned, so the write fails and the import reports incomplete)."""
    src, dst, tmp = homes
    archive = _backup(monkeypatch, src, tmp / "src.zip")
    with zipfile.ZipFile(archive, "a") as zf:
        zf.writestr("portal-recovery/portal-selected-model", "from-archive\n")
        zf.writestr("lost+found/from-archive.bin", "from-archive\n")
        zf.writestr("profiles/work/config.yaml", "model: test\n")
        zf.writestr("profiles/work/portal-recovery/notes.md", "user content\n")
    _write(dst, "portal-recovery/portal-selected-model", "host\n")

    _import(monkeypatch, dst, archive)

    assert (dst / "portal-recovery/portal-selected-model").read_text() == "host\n"
    assert not (dst / "lost+found").exists()
    assert (dst / "profiles/work/portal-recovery/notes.md").read_text() == "user content\n"

@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("failed", [False, True])
def test_undo_owns_only_published_profile_identities(tmp_path, monkeypatch, nested, failed):
    from hermes_cli import backup
    from hermes_constants import named_profile_has_identity, named_profile_is_deleted

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    root = tmp_path / ".hermes"
    dst = root / "profiles/coder" if nested else root
    _write(root, "config.yaml", "display: {skin: mono}\n")
    _write(dst, "config.yaml", "display: {skin: mono}\n")
    archive = tmp_path / "transfer.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("config.yaml", "display: {skin: ares}\n")
        zf.writestr("profiles/real/SOUL.md", "from transfer")
        zf.writestr("profiles/first/SOUL.md" if failed else "profiles/first/skills/test/SKILL.md", "incoming")
    extract = backup._extract_member_atomically

    def fail_identity(zf, member, target, mode=None):
        if member == "profiles/first/SOUL.md":
            raise OSError("disk full")
        return extract(zf, member, target, mode)

    with monkeypatch.context() as transfer:
        transfer.setattr(backup, "_extract_member_atomically", fail_identity)
        assert _run(transfer, dst, archive, keep_host=True) == (1 if failed else None)
    first = dst / "profiles/first"
    assert not named_profile_has_identity(first)
    assert (dst / "profiles/real/SOUL.md").read_text() == "from transfer"
    _write(first, "SOUL.md", "independent")
    _import(monkeypatch, dst, _undo_point(dst), keep_host=True)
    assert (first / "SOUL.md").read_bytes() == b"independent"
    assert not named_profile_is_deleted(first)
    assert not (dst / "profiles/real").exists()


@pytest.mark.parametrize("manifest", [[], {"before": [], "created": ["later"]}])
def test_old_undo_keeps_and_reports_profiles_without_ownership(homes, monkeypatch, capsys, manifest):
    _, dst, tmp = homes
    _write(dst, "profiles/later/SOUL.md", "independent\n")
    with zipfile.ZipFile(tmp / "old.zip", "w") as archive:
        archive.writestr("config.yaml", "display: {skin: mono}\n")
        archive.writestr(".keep-host-profiles.json", json.dumps(manifest))
        archive.writestr("SOUL.md", "original\n")
    _import(monkeypatch, dst, tmp / "old.zip", keep_host=True)
    assert (dst / "SOUL.md").read_text() == "original\n"
    assert (dst / "profiles/later/SOUL.md").read_text() == "independent\n"
    assert "profile(s) later" in capsys.readouterr().out


def test_undo_under_a_named_profile_preserves_the_install_profile_of_the_same_name(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    root, src = tmp_path / ".hermes", tmp_path / "src"
    coder, writer = root / "profiles/coder", root / "profiles/writer"
    for home in (root, coder, writer):
        _write(home, "config.yaml", "model:\n  provider: nous\n")
    _write(writer, "SOUL.md", "the install's own writer\n")
    _write(src, "config.yaml", "display:\n  skin: ares\n")
    _write(src, "profiles/writer/config.yaml", "display:\n  skin: mono\n")
    archive = _backup(monkeypatch, src, tmp_path / "src.zip")

    _import(monkeypatch, coder, archive, keep_host=True)
    assert (coder / "profiles/writer/config.yaml").exists()
    _write(coder, "profiles/later/SOUL.md", "independent\n")
    _import(monkeypatch, coder, _undo_point(coder), keep_host=True)
    assert (coder / "profiles/later/SOUL.md").read_text() == "independent\n"

    assert (writer / "SOUL.md").read_text() == "the install's own writer\n"
    assert not (coder / "profiles/writer").exists()


@pytest.mark.parametrize("messaging_off", [True, False])
def test_a_profile_transferred_again_after_its_undo_is_served(homes, monkeypatch, messaging_off):
    from hermes_cli.profiles import profiles_to_serve
    src, dst, tmp = homes
    _write(src, "profiles/writer/config.yaml", "platforms:\n  telegram:\n    enabled: true\n")
    _write(src, "profiles/writer/.env", "TELEGRAM_BOT_TOKEN=WRITER-TG\n")
    archive = _backup(monkeypatch, src, tmp / "src.zip")

    _import(monkeypatch, dst, archive, keep_host=True, messaging_off=messaging_off)
    _import(monkeypatch, dst, _undo_point(dst), keep_host=True)
    _import(monkeypatch, dst, archive, keep_host=True, messaging_off=messaging_off)

    assert "writer" in {name for name, _ in profiles_to_serve(multiplex=True)}


@pytest.mark.platforms("posix")
def test_keep_host_refuses_a_linked_tombstone_directory(homes, monkeypatch):
    src, dst, tmp = homes
    _write(src, "profiles/writer/config.yaml", "display:\n  skin: mono\n")
    archive = _backup(monkeypatch, src, tmp / "src.zip")
    _write(tmp, "outside/writer", "unrelated\n")
    (dst / "profiles").mkdir()
    (dst / "profiles/.deleted").symlink_to(tmp / "outside", target_is_directory=True)

    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, dst, archive, keep_host=True)
    assert exc.value.code == 1
    assert (tmp / "outside/writer").read_text() == "unrelated\n"

@pytest.mark.parametrize("empty_config", [False, True])
def test_transfer_token_only_root_arrives_off(homes, monkeypatch, empty_config):
    from gateway.config import Platform, load_gateway_config
    from dotenv import dotenv_values

    src, dst, tmp = homes
    (src / "config.yaml").unlink()
    (dst / "config.yaml").unlink()
    if empty_config:
        _write(dst, "config.yaml", "")
    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True, messaging_off=True)

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", dotenv_values(dst / ".env")["TELEGRAM_BOT_TOKEN"])
    assert not load_gateway_config().platforms[Platform.TELEGRAM].enabled


@pytest.mark.parametrize("with_config", [False, True])
def test_transfer_legacy_bot_arrives_off(homes, monkeypatch, with_config):
    from gateway.config import Platform, load_gateway_config
    from hermes_cli.web_server_messaging import _write_platform_enabled

    src, dst, tmp = homes
    (src / ".env").unlink()
    (src / "config.yaml").unlink()
    if with_config:
        _write(src, "config.yaml", "display: {skin: ares}\n")
    _write(src, "gateway.json", json.dumps({"platforms": {"telegram": {"enabled": True, "token": "legacy"}}}))
    _write(src, "profiles/work/gateway.json", json.dumps({"platforms": {"telegram": {"enabled": True, "token": "work"}}}))
    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True, messaging_off=True)

    bot = load_gateway_config().platforms[Platform.TELEGRAM]
    assert bot.token == "legacy"
    with monkeypatch.context() as profile:
        profile.setenv("HERMES_HOME", str(dst / "profiles/work"))
        work = load_gateway_config().platforms[Platform.TELEGRAM]
        assert work.token == "work"
        assert not work.enabled
    assert not bot.enabled
    _write_platform_enabled("telegram", True)
    assert load_gateway_config().platforms[Platform.TELEGRAM].enabled


@pytest.mark.parametrize("discord", [True, False])
def test_legacy_null_extra_keeps_transferred_bots_off(homes, monkeypatch, discord):
    from gateway.config import Platform, load_gateway_config
    from hermes_cli.web_server_messaging import _write_platform_enabled

    src, dst, tmp = homes
    _write(src, "config.yaml", "display: {skin: ares}\n")
    _write(src, ".env", "DISCORD_BOT_TOKEN=discord-token\n" if discord else "")
    telegram = {"enabled": True, "token": "legacy", "extra": None}
    _write(src, "gateway.json", json.dumps({"platforms": {"telegram": telegram}}))
    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True, messaging_off=True)
    if discord:
        monkeypatch.setenv("DISCORD_BOT_TOKEN", "discord-token")
        assert not load_gateway_config().platforms[Platform.DISCORD].enabled
    assert not load_gateway_config().platforms[Platform.TELEGRAM].enabled
    _write_platform_enabled("telegram", True)
    bot = load_gateway_config().platforms[Platform.TELEGRAM]
    assert bot.enabled and bot.token == "legacy"


@pytest.mark.parametrize("archive, host, expected", [
    ('X=1\nNOUS_API_KEY="first\nsecond"\n', '', 'X=1\nsecond"\n'),
    ('X=1\nNOUS_API_KEY=source\n', 'NOUS_API_KEY="first\nsecond"\n', 'X=1\nNOUS_API_KEY="first\n'),
])
def test_multiline_host_merge_keeps_original_line_policy(archive, host, expected):
    from hermes_cli.backup_keep_host.messaging import merge_env

    assert merge_env(archive, host) == expected


@pytest.mark.parametrize("archive, host, expected", [
    (b"X=1\r\n\xef\xbb\xbfNOUS_API_KEY=mid\r\n", b"", b"X=1\r\n\xef\xbb\xbfNOUS_API_KEY=mid\r\n"),
    (b"X=1\nNOUS_API_KEY=source\n", b"NOUS_API_KEY=host\n\xef\xbb\xbfNOUS_API_KEY=mid\n", b"X=1\nNOUS_API_KEY=host\n"),
    (b"\xef\xbb\xbfNOUS_API_KEY=host\r\n", b"\xef\xbb\xbfNOUS_API_KEY=host\n", b"\xef\xbb\xbfNOUS_API_KEY=host\r\n"),
])
def test_host_merge_strips_bom_only_at_offset_zero(homes, monkeypatch, archive, host, expected):
    src, dst, tmp = homes
    (src / ".env").write_bytes(archive)
    (dst / ".env").write_bytes(host)
    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True)
    assert (dst / ".env").read_bytes() == expected


def test_host_merge_keeps_exported_assignment_after_leading_bom(homes, monkeypatch, capsys):
    from hermes_cli.dotenv_parser import load_dotenv_dict

    src, dst, tmp = homes
    _write(src, ".env", "OTHER=kept\nNOUS_API_KEY=source\n")
    _write(dst, ".env", "\ufeffexport NOUS_API_KEY=host\n")
    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True)
    assert load_dotenv_dict(dst / ".env", lookup_env={}) == {"OTHER": "kept", "NOUS_API_KEY": "host"}
    assert ".env: NOUS_API_KEY" in capsys.readouterr().out


@pytest.mark.parametrize("profile, key", [
    (False, "\ufeffTELEGRAM_BOT_TOKEN"), (False, "'TELEGRAM_BOT_TOKEN'"),
    (False, "export\tTELEGRAM_BOT_TOKEN"), (True, "\ufeffTELEGRAM_BOT_TOKEN"),
])
def test_transfer_dotenv_spelling_arrives_off(homes, monkeypatch, profile, key):
    from gateway.config import Platform, load_gateway_config
    from hermes_cli.dotenv_parser import load_dotenv_dict
    from hermes_cli.web_server_messaging import _write_platform_enabled

    src, dst, tmp = homes
    for home in (src, dst):
        (home / "config.yaml").unlink()
        (home / ".env").unlink()
    rel = "profiles/work" if profile else "."
    _write(src / rel, ".env", f"{key}=telegram-token\n")
    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True, messaging_off=True)
    home = dst / rel
    assert (home / ".env").read_bytes() == (src / rel / ".env").read_bytes()
    assert _fresh_telegram(home, tmp) == (False, "telegram-token")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", load_dotenv_dict(home / ".env", lookup_env={})["TELEGRAM_BOT_TOKEN"])
    assert not load_gateway_config().platforms[Platform.TELEGRAM].enabled
    _write_platform_enabled("telegram", True)
    bot = load_gateway_config().platforms[Platform.TELEGRAM]
    assert bot.enabled and bot.token == "telegram-token"


@pytest.mark.parametrize("value", ["true", "false"])
def test_root_switch_uses_only_transferred_env(homes, monkeypatch, capsys, value):
    src, dst, tmp = homes
    monkeypatch.setenv("BOT_ENABLED", "false" if value == "true" else "true")
    _write(src, ".env", f"BOT_ENABLED={value}\nBOT_TOKEN=kept\n")
    _write(src, "config.yaml", "platforms: {telegram: {enabled: '${BOT_ENABLED}', token: '${BOT_TOKEN}'}}\n")
    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True, messaging_off=True)
    bot = _yaml(dst / "config.yaml")["platforms"]["telegram"]
    assert bot["token"] == "${BOT_TOKEN}"
    assert bot["enabled"] == (False if value == "true" else "${BOT_ENABLED}")
    assert ("Messaging switched off: Telegram" in capsys.readouterr().out) == (value == "true")


@pytest.mark.parametrize("env_first", [False, True])
@pytest.mark.parametrize("ref, host_on", [
    ("${HERMES_BOT_ENABLED}", True), ("${env:HERMES_BOT_ENABLED}", True),
    ("${BOT_ENABLED}", True), ("${env:BOT_ENABLED}", True), ("${BOT_ENABLED}", False),
])
def test_root_switch_uses_merged_env(homes, monkeypatch, capsys, env_first, ref, host_on):
    src, dst, tmp = homes
    _write(dst, ".env", f"HERMES_BOT_ENABLED={str(host_on).lower()}\n")
    incoming = str(not host_on).lower()
    monkeypatch.setenv("HERMES_BOT_ENABLED", incoming)
    env = f"HERMES_BOT_ENABLED={incoming}\nBOT_ENABLED=${{HERMES_BOT_ENABLED}}\nBOT_TOKEN=kept\n"
    cfg = json.dumps({"platforms": {"telegram": {"enabled": ref, "token": "${BOT_TOKEN}"}}})
    archive = _ordered_config_backup(monkeypatch, src, tmp, ".env", env.encode(), cfg, env_first)
    _import(monkeypatch, dst, archive, keep_host=True, messaging_off=True)
    assert (dst / ".env").read_bytes() == env.replace(incoming, str(host_on).lower()).encode()
    assert _fresh_telegram(dst, tmp) == (False, "kept")
    assert ("Messaging switched off: Telegram" in capsys.readouterr().out) == host_on
    assert _yaml(dst / "config.yaml")["platforms"]["telegram"]["token"] == "${BOT_TOKEN}"


@pytest.mark.parametrize("env_first", [False, True])
@pytest.mark.parametrize("path, raw, cfg", [
    (".env", b"OTHER=dummy-token\nTELEGRAM_BOT_TOKEN=${OTH\x00ER}\n", "{}"),
    (".env", b"BOT_ENABLED=tr\x00ue\n", "platforms: {telegram: {enabled: '${BOT_ENABLED}', token: dummy-token}}"),
    ("./.env", b"TELEGRAM_BOT_TOKEN=dummy-token\n", "{}"),
    ("profiles/work/./.env", b"TELEGRAM_BOT_TOKEN=dummy-token\n", "{}"),
    (".env", b'NOTE="first\nsecond"\nTELEGRAM_BOT_TOKEN=dummy-token\n', "{}"),
], ids=["nul-token", "nul-switch", "dot-root", "dot-profile", "multiline"])
def test_messaging_matches_restored_dotenv(homes, monkeypatch, capsys, env_first, path, raw, cfg):
    src, dst, tmp = homes
    (dst / ".env").unlink()
    archive = _ordered_config_backup(monkeypatch, src, tmp, path, raw, cfg, env_first)
    _import(monkeypatch, dst, archive, keep_host=True, messaging_off=True)
    home = (dst / path).parent
    assert (home / ".env").read_bytes() == raw
    assert _fresh_telegram(home, tmp) == (False, "dummy-token")
    assert "Messaging switched off: Telegram" in capsys.readouterr().out


def _ordered_config_backup(monkeypatch, src, tmp, path, raw, cfg, env_first):
    home = (src / path).parent
    _write(home, "config.yaml", cfg)
    (home / ".env").write_bytes(raw)
    config = (home / "config.yaml").relative_to(src).as_posix()
    with zipfile.ZipFile(_backup(monkeypatch, src, tmp / "src.zip")) as backup:
        members = [(path, backup.read(Path(path).as_posix())), (config, backup.read(config))]
        with zipfile.ZipFile(tmp / "ordered.zip", "w") as archive:
            if home != src:
                archive.writestr("config.yaml", "{}")
            for name, data in members if env_first else reversed(members):
                archive.writestr(name, data)
    return tmp / "ordered.zip"


def _fresh_telegram(home: Path, tmp: Path) -> tuple[bool, str]:
    # Startup can rewrite .env. Call only after checking the bytes left by the import.
    script = """
import json
from hermes_cli.env_loader import load_hermes_dotenv
load_hermes_dotenv(load_external_secrets=False)
from gateway.config import Platform, load_gateway_config
bot = load_gateway_config().platforms.get(Platform.TELEGRAM)
print(json.dumps([bot.enabled, bot.token or ""] if bot else [False, ""]))
"""
    env = {**os.environ, "HOME": str(tmp), "HERMES_HOME": str(home)}
    for key in ("BOT_ENABLED", "HERMES_BOT_ENABLED", "TELEGRAM_BOT_TOKEN", "BOT_TOKEN", "OTHER"):
        env.pop(key, None)
    output = subprocess.check_output([sys.executable, "-B", "-c", script], env=env, encoding="utf-8")
    enabled, token = json.loads(output.splitlines()[-1])
    return enabled, token


@pytest.mark.parametrize("config_position", [0, 1, 2])
@pytest.mark.parametrize("dot_first", [False, True])
def test_messaging_reads_last_published_dotenv(homes, monkeypatch, capsys, config_position, dot_first):
    src, dst, tmp = homes
    (dst / ".env").unlink()
    _write(src, "config.yaml", "{}")
    _write(src, ".env", "TELEGRAM_BOT_TOKEN=dummy-token\n")
    names = ("./.env", ".env") if dot_first else (".env", "./.env")
    with zipfile.ZipFile(_backup(monkeypatch, src, tmp / "src.zip")) as backup:
        members = [(names[0], b"X=y\n"), (names[1], backup.read(".env"))]
        members.insert(config_position, ("config.yaml", backup.read("config.yaml")))
        with zipfile.ZipFile(tmp / "ordered.zip", "w") as archive:
            for name, data in members:
                archive.writestr(name, data)
    _import(monkeypatch, dst, tmp / "ordered.zip", keep_host=True, messaging_off=True)
    assert (dst / ".env").read_bytes() == (src / ".env").read_bytes()
    assert _fresh_telegram(dst, tmp) == (False, "dummy-token")
    assert "Messaging switched off: Telegram" in capsys.readouterr().out


@pytest.mark.parametrize("with_config", [False, True])
def test_messaging_reads_sanitized_profile_without_rewriting(homes, monkeypatch, capsys, with_config):
    src, dst, tmp = homes
    _write(src, "config.yaml", "{}")
    (src / ".env").unlink()
    raw = b"# \xff\nTELEGRAM_BOT_TOKEN\xc2\xa0=dummy-token"
    work = src / "profiles/work"
    _write(work, "SOUL.md", "work")
    if with_config:
        _write(work, "config.yaml", "{}")
    (work / ".env").write_bytes(raw)
    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True, messaging_off=True)
    home = dst / "profiles/work"
    assert (home / ".env").read_bytes() == raw
    assert _fresh_telegram(home, tmp) == (False, "dummy-token")
    assert "Messaging switched off: Telegram" in capsys.readouterr().out


def _interrupt_publication(monkeypatch, path, error=KeyboardInterrupt):
    from hermes_cli.backup_keep_host.policy import KeepHostImport

    publish = KeepHostImport.publish

    def inject(self, zf, member, parts, target, mode):
        if target == path:
            raise error("interrupted")
        return publish(self, zf, member, parts, target, mode)

    monkeypatch.setattr(KeepHostImport, "publish", inject)


@pytest.mark.parametrize("retry", [False, True])
@pytest.mark.parametrize("stop", ["config.yaml", ".env"])
def test_interrupted_profile_transfer_undo(homes, monkeypatch, retry, stop):
    src, dst, tmp = homes
    (dst / "state.db").unlink()  # SQLite backup changes the file header even with identical rows.
    before = _tree(dst)
    archive = _ordered_config_backup(monkeypatch, src, tmp, "profiles/new/.env",
                                     b"TELEGRAM_BOT_TOKEN=dummy-token\n", "{}", False)
    profile = dst / "profiles/new"
    with monkeypatch.context() as m:
        _interrupt_publication(m, profile / stop)
        with pytest.raises(KeyboardInterrupt):
            _run(m, dst, archive, keep_host=True, messaging_off=True)
    undo = _undo_point(dst)
    published = (profile / ".env").exists()
    if retry:
        _import(monkeypatch, dst, archive, keep_host=True, messaging_off=True)
        assert _fresh_telegram(profile, tmp) == (False, "dummy-token")
    _import(monkeypatch, dst, undo, keep_host=True)
    assert _tree(dst) == before
    assert not published


@pytest.mark.parametrize("error", [KeyboardInterrupt, OSError, None])
def test_gateway_restart_never_sees_unprotected_transfer(homes, monkeypatch, error):
    from gateway import control_socket
    from hermes_cli import profiles_remove, service_manager
    from hermes_cli.backup_keep_host import policy

    src, dst, tmp = homes
    archive = _ordered_config_backup(monkeypatch, src, tmp, ".env", b"TELEGRAM_BOT_TOKEN=dummy-token\n", "{}", False)
    states = []

    class Manager:
        def _run_svc(self, *args):
            pass

        def start(self, slot):
            bot = _fresh_telegram(dst, tmp) if b"dummy-token" in (dst / ".env").read_bytes() else None
            states.append((slot, bot))

    monkeypatch.setattr(policy, "_s6_slot", lambda home: "gateway-default")
    monkeypatch.setattr(service_manager, "S6ServiceManager", Manager)
    monkeypatch.setattr(control_socket, "pause_gateway_for_update", lambda home, timeout: {"pausing": True})
    monkeypatch.setattr(profiles_remove, "wait_profile_unowned", lambda home, timeout: True)
    if error:
        _interrupt_publication(monkeypatch, dst / "config.yaml", error)
    if error is KeyboardInterrupt:
        with pytest.raises(KeyboardInterrupt):
            _run(monkeypatch, dst, archive, keep_host=True, messaging_off=True)
    else:
        assert _run(monkeypatch, dst, archive, keep_host=True, messaging_off=True) == (1 if error else None)
    assert states == [("gateway-default", None if error else (False, "dummy-token"))]


def test_bot_env_switch_uses_merged_env(homes, monkeypatch, capsys):
    src, dst, tmp = homes
    _write(dst, ".env", "HERMES_BOT_ENABLED=true\nHERMES_TELEGRAM_TOKEN=\n")
    _write(src, ".env", "HERMES_BOT_ENABLED=false\nWHATSAPP_ENABLED=${HERMES_BOT_ENABLED}\n"
                        "HERMES_TELEGRAM_TOKEN=source\nTELEGRAM_BOT_TOKEN=${HERMES_TELEGRAM_TOKEN}\n")
    _write(src, "config.yaml", "display: {skin: ares}\n")
    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True, messaging_off=True)
    assert "Messaging switched off: WhatsApp\n" in capsys.readouterr().out
    platforms = _yaml(dst / "config.yaml")["platforms"]
    assert platforms["whatsapp"]["enabled"] is False
    assert "telegram" not in platforms


def test_transfer_profile_plugin_bot_arrives_off(homes, monkeypatch):
    from gateway.config import Platform, load_gateway_config
    from hermes_cli.dotenv_parser import load_dotenv_dict
    from hermes_cli.profile_channels import platform_ids

    src, dst, tmp = homes
    work = src / "profiles/work"
    _write(work, "plugins/workchat/plugin.yaml", "name: workchat\nkind: platform\nversion: '1.0'\n")
    _write(work, "plugins/workchat/__init__.py",
           "def register(ctx):\n"
           "    ctx.register_platform('workchat', 'Work Chat', lambda cfg: object(), lambda: True)\n")
    _write(dst, "profiles/work/.env", "HERMES_BOT_ENABLED=false\n")
    _write(work, ".env", "HERMES_BOT_ENABLED=true\nBOT_ENABLED=${HERMES_BOT_ENABLED}\n")
    monkeypatch.setenv("BOT_ENABLED", "false")
    _write(work, "config.yaml", "plugins: {enabled: [workchat]}\n"
           "platforms: {workchat: {enabled: '${env:BOT_ENABLED}', token: work-token}}\n")
    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True, messaging_off=True)

    assert "workchat" not in platform_ids()
    monkeypatch.setenv("HERMES_HOME", str(dst / "profiles/work"))
    profile_env = load_dotenv_dict(dst / "profiles/work/.env", lookup_env={})
    assert profile_env["BOT_ENABLED"] == "true"
    monkeypatch.setenv("BOT_ENABLED", profile_env["BOT_ENABLED"])
    assert "workchat" in platform_ids()
    bot = load_gateway_config().platforms[Platform("workchat")]
    assert bot.token == "work-token"
    assert not bot.enabled


def test_a_declared_profile_plugin_bot_enabled_by_its_shorthand_block_arrives_off(homes, monkeypatch):
    """A later block wins in the gateway's merge: a ``<id>: {enabled: true}`` block beside the
    ``platforms`` entry must lose its flag, or it outvotes the off switch the transfer writes."""
    from gateway.config import Platform, load_gateway_config
    from hermes_cli.config import write_platform_config_field

    src, dst, tmp = homes
    work = src / "profiles/work"
    _write(work, "plugins/workchat/plugin.yaml", "name: workchat\nkind: platform\nversion: '1.0'\n")
    _write(work, "plugins/workchat/__init__.py",
           "def register(ctx):\n"
           "    ctx.register_platform('workchat', 'Work Chat', lambda cfg: object(), lambda: True)\n")
    _write(work, "config.yaml", "plugins: {enabled: [workchat]}\n"
           "workchat: {enabled: true}\nplatforms: {workchat: {token: work-token}}\n")
    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True, messaging_off=True)

    monkeypatch.setenv("HERMES_HOME", str(dst / "profiles/work"))
    assert not load_gateway_config().platforms[Platform("workchat")].enabled
    write_platform_config_field("workchat", "enabled", True)
    assert load_gateway_config().platforms[Platform("workchat")].enabled


def test_a_token_bot_a_legacy_gateway_json_disables_still_arrives_off(homes, monkeypatch):
    """The gateway treats only a config.yaml ``false`` as explicit: a ``false`` in gateway.json does
    not stop the env token from enabling the bot, so the transfer must still switch it off."""
    from gateway.config import Platform, load_gateway_config

    src, dst, tmp = homes
    _write(src, "config.yaml", "display:\n  skin: ares\n")
    _write(src, "gateway.json", json.dumps({"platforms": {"telegram": {"enabled": False}}}))
    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True, messaging_off=True)

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "SRC-TG")
    assert not load_gateway_config().platforms[Platform.TELEGRAM].enabled


def test_a_transfer_refuses_a_profile_whose_delete_did_not_finish(homes, monkeypatch):
    """As ``profile create`` does: a profile still being deleted (or whose delete was interrupted) is
    not brought back, or the delete's rmtree removes what the transfer just restored."""
    from hermes_constants import mark_named_profile_deleted, named_profile_delete_incomplete

    src, dst, tmp = homes
    _write(src, "profiles/writer/config.yaml", "display:\n  skin: mono\n")
    writer = dst / "profiles/writer"
    _write(writer, "config.yaml", "display:\n  skin: old\n")
    mark_named_profile_deleted(writer, incomplete=True)

    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True)

    assert exc.value.code == 1
    assert (writer / "config.yaml").read_text() == "display:\n  skin: old\n"
    assert named_profile_delete_incomplete(writer)
    assert not list((dst / "backups").glob("pre-transfer-*.zip"))


def test_a_retry_after_a_restore_that_did_not_finish_brings_the_profile_back(homes, monkeypatch):
    """A transfer that fails after reviving a retired profile leaves no record that a retry would
    read as an interrupted delete: Retry finishes it, and the profile is served."""
    from hermes_cli.backup_keep_host import policy as keep_host
    from hermes_cli.profiles import profiles_to_serve
    from hermes_constants import mark_named_profile_deleted

    src, dst, tmp = homes
    _write(src, "profiles/writer/config.yaml", "display:\n  skin: mono\n")
    _write(src, "profiles/writer/SOUL.md", "writer persona\n")
    writer = dst / "profiles/writer"
    mark_named_profile_deleted(writer)
    archive = _backup(monkeypatch, src, tmp / "src.zip")
    publish = keep_host.KeepHostImport.publish

    def failing(self, zf, member, parts, *args):
        if parts == ("profiles", "writer", "SOUL.md"):
            raise OSError("forced")
        return publish(self, zf, member, parts, *args)

    with monkeypatch.context() as broken:
        broken.setattr(keep_host.KeepHostImport, "publish", failing)
        try:
            result = _run(monkeypatch, dst, archive, keep_host=True)
        except SystemExit as exc:
            result = exc.code
    assert result

    _import(monkeypatch, dst, archive, keep_host=True)
    assert (writer / "SOUL.md").read_text() == "writer persona\n"
    assert "writer" in {name for name, _ in profiles_to_serve(multiplex=True)}


def test_a_delete_that_starts_while_the_undo_point_is_taken_refuses_the_transfer(homes, monkeypatch):
    """The finished-delete record is checked again right before it is cleared: a delete that began
    after the first check is never cleared over, so its rmtree cannot remove the restored profile."""
    from hermes_cli.backup_keep_host import policy as keep_host
    from hermes_constants import mark_named_profile_deleted, named_profile_delete_incomplete

    src, dst, tmp = homes
    _write(src, "profiles/writer/config.yaml", "display:\n  skin: mono\n")
    writer = dst / "profiles/writer"
    _write(writer, "config.yaml", "display:\n  skin: old\n")
    undo_point = keep_host.create_undo_point

    def delete_begins(root, external, before, pending):
        made = undo_point(root, external, before, pending)
        mark_named_profile_deleted(writer, incomplete=True)
        return made

    monkeypatch.setattr(keep_host, "create_undo_point", delete_begins)
    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True)

    assert exc.value.code == 1
    assert (writer / "config.yaml").read_text() == "display:\n  skin: old\n"
    assert named_profile_delete_incomplete(writer)


def test_a_platform_id_that_names_a_config_section_is_not_switched_off(homes, monkeypatch):
    """Only the platform namespaces declare unregistered bots; an id that is also a Hermes config
    section keeps that section exactly as it is."""
    src, dst, tmp = homes
    _write(src, "profiles/work/config.yaml", "compression: {enabled: false}\n"
           "platforms: {compression: {enabled: true}}\n")
    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True, messaging_off=True)

    assert _yaml(dst / "profiles/work/config.yaml")["compression"] == {"enabled": False}


def test_an_inbound_endpoint_spelled_in_capitals_stays_on(homes, monkeypatch):
    """The gateway reads platform keys case-blind: ``API_SERVER`` is the inbound API server,
    which ``--messaging-off`` leaves alone, not an unknown bot."""
    from gateway.config import Platform, load_gateway_config

    src, dst, tmp = homes
    _write(src, "profiles/work/config.yaml", "platforms: {API_SERVER: {enabled: true}}\n")
    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True, messaging_off=True)

    monkeypatch.setenv("HERMES_HOME", str(dst / "profiles/work"))
    assert load_gateway_config().platforms[Platform("api_server")].enabled


def test_a_bot_spelled_in_capitals_arrives_off_with_its_settings(homes, monkeypatch):
    """``Telegram:`` is the telegram block to the gateway: it is switched off in place, so its
    token survives instead of a second ``telegram`` block replacing it."""
    from gateway.config import Platform, load_gateway_config

    src, dst, tmp = homes
    _write(src, "profiles/work/config.yaml", "platforms: {Telegram: {enabled: true, token: work-token}}\n")
    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True, messaging_off=True)

    monkeypatch.setenv("HERMES_HOME", str(dst / "profiles/work"))
    bot = load_gateway_config().platforms[Platform("telegram")]
    assert not bot.enabled
    assert bot.token == "work-token"


def test_a_delete_that_starts_after_the_last_check_keeps_its_record(homes, monkeypatch):
    """A live profile has no record to clear, so the transfer never unlinks one: a delete that
    marks it right after the transfer's last check keeps its record, and the profile stays retired."""
    from hermes_cli.backup_keep_host import policy as keep_host
    from hermes_constants import mark_named_profile_deleted, named_profile_delete_incomplete

    src, dst, tmp = homes
    _write(src, "profiles/writer/config.yaml", "display:\n  skin: mono\n")
    writer = dst / "profiles/writer"
    _write(writer, "config.yaml", "display:\n  skin: old\n")
    checked = keep_host.named_profile_delete_incomplete
    calls = []

    def delete_begins_after_the_check(home):
        verdict = checked(home)
        calls.append(home)
        if len(calls) == 2:  # the check right before the record would be cleared
            mark_named_profile_deleted(writer, incomplete=True)
        return verdict

    monkeypatch.setattr(keep_host, "named_profile_delete_incomplete", delete_begins_after_the_check)
    _run(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True)

    assert len(calls) == 2
    assert named_profile_delete_incomplete(writer)


@pytest.mark.parametrize("retry", [False, True])
def test_failed_config_withholds_legacy_and_undo_removes_new_profile(homes, monkeypatch, retry):
    from gateway import control_socket
    from hermes_cli import profiles_remove, service_manager
    from hermes_cli.backup_keep_host import policy

    src, dst, tmp = homes
    profile = dst / "profiles/new"
    archive = _ordered_config_backup(monkeypatch, src, tmp, "profiles/new/.env",
                                     b"TELEGRAM_BOT_TOKEN=dummy-token\n", "{}", False)
    with zipfile.ZipFile(archive, "a") as zf:
        zf.writestr("profiles/new/gateway.json", json.dumps({
            "platforms": {"telegram": {"enabled": True, "token": "legacy-token"}},
        }))
    states = []
    replace = policy.atomic_replace

    def fail_config(source, target, *args, **kwargs):
        if target == profile / "config.yaml":
            raise OSError("config failure")
        return replace(source, target, *args, **kwargs)

    class Manager:
        def _run_svc(self, *args):
            pass

        def start(self, slot):
            states.append(_fresh_telegram(profile, tmp))

    with monkeypatch.context() as m:
        m.setattr(policy, "atomic_replace", fail_config)
        m.setattr(policy, "_s6_slot", lambda home: "gateway-default")
        m.setattr(service_manager, "S6ServiceManager", Manager)
        m.setattr(control_socket, "pause_gateway_for_update", lambda home, timeout: {"pausing": True})
        m.setattr(profiles_remove, "wait_profile_unowned", lambda home, timeout: True)
        assert _run(m, dst, archive, keep_host=True, messaging_off=True) == 1
    leaked = [name for name in (".env", "gateway.json") if (profile / name).exists()]
    undo = _undo_point(dst)
    if retry:
        _import(monkeypatch, dst, archive, keep_host=True, messaging_off=True)
        assert _fresh_telegram(profile, tmp) == (False, "dummy-token")
    _import(monkeypatch, dst, undo, keep_host=True)
    assert (states, leaked, profile.exists()) == ([(False, "")], [], False)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("first,next_step", [
    *[(first, step) for first in ("config.yaml", ".env") for step in ("undo", "retry", "independent")],
    ("SOUL.md", "undo"), ("auth.json", "undo"), ("gateway.json", "undo"),
])
def test_undo_after_identity_replace(homes, monkeypatch, capsys, nested, first, next_step):
    from hermes_cli import backup_restore
    from hermes_cli.backup_keep_host import policy

    src, dst, tmp = homes
    if nested:
        dst = dst / "profiles/coder"
        _write(dst, "config.yaml", "display: {skin: mono}\n")
    profile = dst / "profiles/new"
    if first in ("config.yaml", ".env"):
        archive = _ordered_config_backup(monkeypatch, src, tmp, "profiles/new/.env",
                                         b"TELEGRAM_BOT_TOKEN=dummy-token\n", "{}", first == ".env")
    else:
        incoming = {"SOUL.md": "new", "auth.json": '{"providers":{"nous":{}}}',
                    "gateway.json": '{"platforms":{"telegram":{"enabled":true,"token":"legacy-token"}}}'}
        _write(src, f"profiles/new/{first}", incoming[first])
        archive = _backup(monkeypatch, src, tmp / "src.zip")
    identity = "config.yaml" if first == "gateway.json" else first
    replace = backup_restore.atomic_replace

    def interrupt_after_replace(source, target, *args, **kwargs):
        result = replace(source, target, *args, **kwargs)
        if target == profile / identity:
            raise KeyboardInterrupt
        return result

    with monkeypatch.context() as m:
        m.setattr(backup_restore, "atomic_replace", interrupt_after_replace)
        m.setattr(policy, "atomic_replace", interrupt_after_replace)
        with pytest.raises(KeyboardInterrupt):
            _run(m, dst, archive, keep_host=True, messaging_off=True)
    assert (profile / identity).is_file()
    undo = _undo_point(dst)
    independent = None
    if next_step == "retry":
        _import(monkeypatch, dst, archive, keep_host=True, messaging_off=True)
        assert _fresh_telegram(profile, tmp) == (False, "dummy-token")
    elif next_step == "independent":
        import shutil
        shutil.rmtree(profile)
        _write(profile, first, "OTHER=independent\n" if first == ".env" else "display: {skin: independent}\n")
        _write(profile, "SOUL.md", "another agent")
        independent = _tree(profile)
    capsys.readouterr()
    _import(monkeypatch, dst, undo, keep_host=True)
    if independent is not None:
        assert _tree(profile) == independent
        assert "profile(s) new" in capsys.readouterr().out
    else:
        assert not profile.exists()


def _restart_probe(m, profile, tmp):
    from gateway import control_socket
    from hermes_cli import profiles_remove, service_manager
    from hermes_cli.backup_keep_host import policy

    states = []

    class Manager:
        def _run_svc(self, *args):
            pass

        def start(self, slot):
            states.append(_fresh_telegram(profile, tmp))

    m.setattr(policy, "_s6_slot", lambda home: "gateway-default")
    m.setattr(service_manager, "S6ServiceManager", Manager)
    m.setattr(control_socket, "pause_gateway_for_update", lambda home, timeout: {"pausing": True})
    m.setattr(profiles_remove, "wait_profile_unowned", lambda home, timeout: True)
    return states


@pytest.mark.parametrize("retry", [False, True])
@pytest.mark.parametrize("failure", ["journal", "generated", "interrupt", "archived"])
def test_legacy_publication_waits_for_config_and_ownership(homes, monkeypatch, failure, retry):
    from hermes_cli import backup_restore
    from hermes_cli.backup_keep_host import policy

    src, dst, tmp = homes
    profile = dst / "profiles/new"
    _write(src, "profiles/new/gateway.json", '{"platforms":{"telegram":{"enabled":true,"token":"legacy-token"}}}')
    archive = _backup(monkeypatch, src, tmp / "src.zip")
    if failure == "archived":
        with zipfile.ZipFile(archive, "a") as zf:
            zf.writestr("profiles/new/config.yaml", "{}")
    rename, replace = os.replace, policy.atomic_replace

    def fail_journal(source, target, *args, **kwargs):
        if failure == "journal" and Path(target).suffix == ".zip" and Path(target).exists():
            raise OSError("cannot update journal")
        return rename(source, target, *args, **kwargs)

    def interrupt(source, target, *args, **kwargs):
        if failure == "generated" and target == profile / "config.yaml":
            raise OSError("cannot publish generated config")
        result = replace(source, target, *args, **kwargs)
        if failure in ("interrupt", "archived") and target == profile / "gateway.json":
            raise KeyboardInterrupt
        return result

    with monkeypatch.context() as m:
        states = _restart_probe(m, profile, tmp)
        m.setattr(os, "replace", fail_journal)
        m.setattr(policy, "atomic_replace", interrupt)
        m.setattr(backup_restore, "atomic_replace", interrupt)
        if failure in ("interrupt", "archived"):
            with pytest.raises(KeyboardInterrupt):
                _run(m, dst, archive, keep_host=True, messaging_off=True)
        else:
            assert _run(m, dst, archive, keep_host=True, messaging_off=True) == 1
    published = (profile / "gateway.json").exists()
    undo = _undo_point(dst)
    assert not (undo.parent / ".keep-host-profiles.json").exists()
    if retry:
        _import(monkeypatch, dst, archive, keep_host=True, messaging_off=True)
        assert _fresh_telegram(profile, tmp) == (False, "legacy-token")
    _import(monkeypatch, dst, undo, keep_host=True)
    assert (states[0][0], published, profile.exists()) == (False, failure in ("interrupt", "archived"), False)


@pytest.mark.parametrize("next_step", ["undo", "retry", "independent"])
@pytest.mark.parametrize("raw", [
    b"TELEGRAM_BOT_TOKEN=dummy-\x00token\n",
    "TELEGRAM_BOT_TOKEN=dummy-token\n".encode("utf-16"),
    b"\xef\xbb\xbfTELEGRAM_BOT_TOKEN=dummy-token\n",
    b"# \xff\nTELEGRAM_BOT_TOKEN\xc2\xa0=dummy-token",
], ids=["nul", "utf16", "bom", "invalid"])
def test_undo_after_startup_sanitizes_pending_dotenv(homes, monkeypatch, capsys, next_step, raw):
    from hermes_cli import backup_restore

    src, dst, tmp = homes
    profile = dst / "profiles/new"
    archive = _ordered_config_backup(monkeypatch, src, tmp, "profiles/new/.env", raw, "{}", True)
    replace = backup_restore.atomic_replace

    def after_env(source, target, *args, **kwargs):
        result = replace(source, target, *args, **kwargs)
        if target == profile / ".env":
            raise KeyboardInterrupt
        return result

    with monkeypatch.context() as m:
        states = _restart_probe(m, profile, tmp)
        m.setattr(backup_restore, "atomic_replace", after_env)
        with pytest.raises(KeyboardInterrupt):
            _run(m, dst, archive, keep_host=True, messaging_off=True)
    assert states[0][1] == "dummy-token"
    undo = _undo_point(dst)
    if next_step == "retry":
        _import(monkeypatch, dst, archive, keep_host=True, messaging_off=True)
    elif next_step == "independent":
        import shutil
        shutil.rmtree(profile)
        _write(profile, ".env", "OTHER=independent\n")
    capsys.readouterr()
    _import(monkeypatch, dst, undo, keep_host=True)
    if next_step == "independent":
        assert (profile / ".env").read_text() == "OTHER=independent\n"
        assert "profile(s) new" in capsys.readouterr().out
    else:
        assert not profile.exists()


@pytest.mark.parametrize("retry", [False, True])
@pytest.mark.parametrize("failure", ["cleanup", "late"])
def test_undo_preserves_receipt_after_late_config_failure(homes, monkeypatch, failure, retry):
    from hermes_cli.backup_keep_host import policy

    src, dst, tmp = homes
    profile = dst / "profiles/new"
    archive = _ordered_config_backup(monkeypatch, src, tmp, "profiles/new/.env",
                                     b"TELEGRAM_BOT_TOKEN=dummy-token\n", "{}", False)
    with zipfile.ZipFile(archive, "a") as zf:
        zf.writestr("profiles/new/gateway.json", '{"platforms":{"telegram":{"enabled":true,"token":"legacy"}}}')
    replace, unlink = policy.atomic_replace, Path.unlink

    def fail_late(source, target, *args, **kwargs):
        result = replace(source, target, *args, **kwargs)
        if target == profile / "config.yaml":
            raise OSError("after replacement")
        return result

    def fail_cleanup(path, *args, **kwargs):
        if path.parent == profile and path.name.startswith(".keep-host-") and (profile / "config.yaml").exists():
            raise OSError("stage cleanup failed")
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as m:
        states = _restart_probe(m, profile, tmp)
        if failure == "late":
            m.setattr(policy, "atomic_replace", fail_late)
        else:
            m.setattr(Path, "unlink", fail_cleanup)
        assert _run(m, dst, archive, keep_host=True, messaging_off=True) == 1
    assert not states[0][0]
    assert (profile / "config.yaml").is_file()
    assert not (profile / "gateway.json").exists()
    assert not (profile / ".env").exists()
    undo = _undo_point(dst)
    if retry:
        _import(monkeypatch, dst, archive, keep_host=True, messaging_off=True)
    _import(monkeypatch, dst, undo, keep_host=True)
    assert not profile.exists()
