import json
import os
import zipfile
from pathlib import Path

import pytest

from .helpers import _backup, _ids, _import, _run, _tree, _undo_point, _write, _yaml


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
    assert _write_full_zip_backup(out_zip, home).path == out_zip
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
