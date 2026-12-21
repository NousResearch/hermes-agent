import json
import zipfile
from pathlib import Path

import pytest

from .helpers import _backup, _import, _run, _undo_point, _write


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
