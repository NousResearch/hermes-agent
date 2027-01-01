import errno
import os
import shlex
import sys
import zipfile
from pathlib import Path

import pytest

from .helpers import (
    DST_CONFIG,
    _backup,
    _ids,
    _import,
    _ordered_config_backup,
    _run,
    _tree,
    _undo_point,
    _write,
)


def test_a_transfer_and_its_undo_are_recorded_so_a_second_undo_is_refused(homes, monkeypatch):
    """The home's import record (``hermes_cli.import_record``) holds the transfer's real undo point,
    survives the undo's replace semantics, and then knows that undo point was replaced."""
    from argparse import Namespace

    from hermes_cli.import_record import read_record, run_recorded_import, undo_superseded

    src, dst, tmp = homes
    archive = _backup(monkeypatch, src, tmp / "src.zip")
    monkeypatch.setenv("HERMES_HOME", str(dst))

    assert run_recorded_import(Namespace(zipfile=str(archive), force=True, keep_host=True)) is None
    undo = _undo_point(dst)
    assert read_record(dst)[-1].undo_archive == str(undo) and not undo_superseded(dst, str(undo))

    assert run_recorded_import(Namespace(zipfile=str(undo), force=True, keep_host=True)) is None
    assert [entry.exit_code for entry in read_record(dst)] == [0, 0]
    assert read_record(dst)[-1].source == str(undo.resolve())
    assert undo_superseded(dst, str(undo))


def test_the_printed_undo_command_reaches_the_replaced_agent_whatever_profile_the_backup_had_active(
        homes, monkeypatch, capsys):
    from hermes_cli.main import _apply_profile_override
    src, dst, tmp = homes
    _write(src, "profiles/writer/config.yaml", "display:\n  skin: ares\n")
    _write(src, "active_profile", "writer\n")

    _import(monkeypatch, dst, _backup(monkeypatch, src, tmp / "src.zip"), keep_host=True)
    assert (dst / "active_profile").read_text() == "writer\n"  # what a bare `hermes` follows now
    undo = capsys.readouterr().out.partition("To put this agent back: ")[2].splitlines()[0]
    monkeypatch.setattr("hermes_cli.main._explicit_cli_profile", None)
    monkeypatch.setattr(sys, "argv", shlex.split(undo))
    _apply_profile_override()

    assert Path(os.environ["HERMES_HOME"]) == dst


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


def test_undo_keeps_an_independent_profile_matching_the_sanitized_transfer(homes, monkeypatch, capsys):
    """A pending receipt proves only what this import was about to publish. When the import stops
    before its .env lands, a profile created afterwards whose .env equals the form the gateway's
    sanitizer would have produced is still someone else's: Undo keeps it and reports it."""
    from hermes_cli import backup_restore

    src, dst, tmp = homes
    profile = dst / "profiles/new"
    archive = _ordered_config_backup(monkeypatch, src, tmp, "profiles/new/.env",
                                     b"TELEGRAM_BOT_TOKEN=dummy-\x00token\n", "{}", True)
    replace = backup_restore.atomic_replace

    def before_env(source, target, *args, **kwargs):
        if target == profile / ".env":
            raise KeyboardInterrupt
        return replace(source, target, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(backup_restore, "atomic_replace", before_env)
        with pytest.raises(KeyboardInterrupt):
            _run(m, dst, archive, keep_host=True, messaging_off=True)
    undo = _undo_point(dst)
    # Into the directory the interrupted import reserved (same inode), as a user creating the profile would.
    _write(profile, ".env", "TELEGRAM_BOT_TOKEN=dummy-token\n")
    capsys.readouterr()
    _import(monkeypatch, dst, undo, keep_host=True)
    assert (profile / ".env").read_text() == "TELEGRAM_BOT_TOKEN=dummy-token\n"
    assert "profile(s) new" in capsys.readouterr().out
