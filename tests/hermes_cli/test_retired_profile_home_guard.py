"""A writer still bound to a profile home that ``profile delete`` or ``profile rename`` retired cannot
re-create it in this process, through ``Path.mkdir``, ``os.makedirs`` or ``shutil.copytree``.

Three writers are shipped code (pairing, the SQLite quarantine lock, the sandbox dir) that rebuilt the
home on main; the others spell the mkdir in ways a static check missed. ``hermes_constants`` lists
what the guard does not cover.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tarfile
import threading
import zipfile
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import pytest

from hermes_cli import profiles, profiles_initialization
from hermes_cli.backup import run_import
from hermes_constants import (
    TOMBSTONE_DELETED, TOMBSTONE_INCOMPLETE, mark_named_profile_deleted, named_profile_is_deleted, profile_tombstone_path,
    restoring_profile_homes,
)

MOVES = ("delete", "rename")


@pytest.fixture()
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


def _retire(name: str, move: str) -> Path:
    with patch("hermes_cli.profiles._cleanup_gateway_service"), patch("hermes_cli.profiles._stop_profile_backends"), \
         patch("hermes_cli.profiles.check_alias_collision", return_value="skip"):
        home = profiles.create_profile(name, no_alias=True, no_skills=True)
        if move == "delete":
            profiles.delete_profile(name, yes=True)
        else:
            profiles.rename_profile(name, f"{name}-renamed")
    assert not home.exists()
    return home


def _pairing(home: Path, monkeypatch) -> None:
    from gateway.pairing import PairingStore
    PairingStore(profile=home.name)


def _quarantine_lock(home: Path, monkeypatch) -> None:
    from persistence.sqlite._state.dbfile import quarantine_cross_process_lock
    with quarantine_cross_process_lock(home / "state.db"):
        pass


def _sandbox_dir(home: Path, monkeypatch) -> None:
    from terminal_backends import environment
    monkeypatch.setenv("HERMES_HOME", str(home))
    environment.get_sandbox_dir()


def _makedirs_fstring(home: Path, monkeypatch) -> None:
    os.makedirs(f"{home}/cache/images", exist_ok=True)


def _positional_parents(home: Path, monkeypatch) -> None:
    (home / "logs").mkdir(0o700, True, True)


def _copytree_into(home: Path, monkeypatch) -> None:
    src = home.parent.parent / "skel"
    (src / "skills").mkdir(parents=True)
    shutil.copytree(src, home / "restored-skel")


WRITERS = {
    "PairingStore": _pairing,
    "quarantine_cross_process_lock": _quarantine_lock,
    "get_sandbox_dir": _sandbox_dir,
    "os.makedirs f-string": _makedirs_fstring,
    "Path.mkdir positional parents": _positional_parents,
    "shutil.copytree": _copytree_into,
}


@pytest.mark.parametrize("move", MOVES)
@pytest.mark.parametrize("writer", sorted(WRITERS))
def test_a_writer_bound_to_a_retired_home_cannot_rebuild_it(root, monkeypatch, writer, move):
    home = _retire("worker", move)
    with pytest.raises(FileNotFoundError, match="was deleted or renamed"):
        WRITERS[writer](home, monkeypatch)
    assert not home.exists()


@pytest.mark.parametrize("move", MOVES)
def test_a_writer_thread_cannot_rebuild_it_either(root, monkeypatch, move):
    home = _retire("worker", move)
    errors = []
    thread = threading.Thread(target=lambda: _try(lambda: (home / "logs").mkdir(parents=True), errors))
    thread.start()
    thread.join()
    assert errors and not home.exists()


def _try(fn, errors):
    try:
        fn()
    except FileNotFoundError as exc:
        errors.append(exc)


def test_the_refusal_names_the_command_that_brings_the_name_back(root):
    home = _retire("worker", "delete")
    with pytest.raises(FileNotFoundError, match="hermes profile create worker"):
        (home / "cache").mkdir(parents=True)


@pytest.mark.parametrize("move", MOVES)
def test_create_brings_a_retired_name_back(root, move):
    home = _retire("worker", move)
    with patch("hermes_cli.profiles.check_alias_collision", return_value="skip"):
        assert profiles.create_profile("worker", no_alias=True, no_skills=True) == home
    assert not named_profile_is_deleted(home)
    (home / "cache" / "x").mkdir(parents=True)  # a live profile's writers are untouched


def test_import_brings_a_deleted_name_back(root, tmp_path):
    home = _retire("worker", "delete")
    tree = tmp_path / "export" / "worker"
    tree.mkdir(parents=True)
    (tree / "config.yaml").write_text("model: {}\n", encoding="utf-8")
    archive = tmp_path / "worker.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(tree, arcname="worker")
    assert profiles.import_profile(str(archive), name="worker") == home
    assert home.is_dir() and not named_profile_is_deleted(home)


def test_a_writer_racing_the_rename_cannot_rebuild_the_old_home(root, monkeypatch):
    """The move and the writer's next mkdir interleave: the old name is retired before the move lands."""
    real = profiles_initialization.publish_staging
    seen = []

    def move_then_write(src, dst, exists_error):
        real(src, dst, exists_error)
        try:
            (src / "logs").mkdir(parents=True)
        except FileNotFoundError as exc:
            seen.append(exc)

    monkeypatch.setattr(profiles_initialization, "publish_staging", move_then_write)
    home = _retire("worker", "rename")
    assert seen and not home.exists()


def _backup(tmp_path, files):
    backup = tmp_path / "backup.zip"
    with zipfile.ZipFile(backup, "w") as zf:
        for name, body in files.items():
            zf.writestr(name, body)
    return backup


def _import(backup, monkeypatch, **flags):
    import hermes_cli.gateway as gateway_mod
    import hermes_cli.gateway_setup_service as service_setup
    monkeypatch.setattr(service_setup, "ensure_gateway_service", lambda **kw: False)
    monkeypatch.setattr(gateway_mod, "_is_service_running", lambda: False)
    return run_import(Namespace(zipfile=str(backup), force=True, **flags))


def test_a_rename_onto_a_retired_name_makes_it_live(root):
    _retire("after", "delete")
    with patch("hermes_cli.profiles._cleanup_gateway_service"), patch("hermes_cli.profiles._stop_profile_backends"), \
         patch("hermes_cli.profiles.check_alias_collision", return_value="skip"):
        profiles.create_profile("before", no_alias=True, no_skills=True)
        new = profiles.rename_profile("before", "after")
    assert profiles.profile_exists("after") and not named_profile_is_deleted(new)


def test_distribution_install_brings_a_deleted_name_back(root, tmp_path):
    from hermes_cli.profile_distribution import DistributionManifest, install_distribution, write_manifest
    home = _retire("worker", "delete")
    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / "config.yaml").write_text("model:\n  default: dist\n", encoding="utf-8")
    write_manifest(staged, DistributionManifest(name="worker"))
    assert install_distribution(str(staged), name="worker").target_dir == home
    assert profiles.profile_exists("worker")


@pytest.mark.parametrize("move", MOVES)
def test_a_restore_into_a_retired_home_completes_as_before_the_guard(root, tmp_path, monkeypatch, move):
    """The restore, its reservation and nested members write into the retired home as on main."""
    home = _retire("worker", move)
    _import(_backup(tmp_path, {"config.yaml": "model: {}\n", "profiles/worker/config.yaml": "model: {}\n",
                               "profiles/worker/memories/MEMORY.md": "m\n"}), monkeypatch)
    assert (home / "config.yaml").is_file() and (home / "memories" / "MEMORY.md").is_file()


def test_a_restore_whose_target_is_the_retired_home_itself_completes(root, tmp_path, monkeypatch):
    """``HERMES_HOME`` names the deleted profile: the restore makes its own target as on main."""
    home = _retire("worker", "delete")
    monkeypatch.setenv("HERMES_HOME", str(home))
    _import(_backup(tmp_path, {"config.yaml": "model: {}\n"}), monkeypatch)
    assert (home / "config.yaml").is_file()


def test_a_writer_thread_during_a_restore_is_still_refused(root):

    home = _retire("worker", "delete")
    errors = []
    with restoring_profile_homes():
        thread = threading.Thread(target=lambda: _try(lambda: (home / "logs").mkdir(parents=True), errors))
        thread.start()
        thread.join()
    assert errors and not home.exists()


def test_an_existing_home_still_gets_eexist_from_an_exist_ok_mkdir(root):
    """An unfinished delete keeps its home and its record; the owner reservation re-mkdirs it exist_ok."""
    with patch("hermes_cli.profiles.check_alias_collision", return_value="skip"):
        home = profiles.create_profile("worker", no_alias=True, no_skills=True)
    mark_named_profile_deleted(home, incomplete=True)
    home.mkdir(parents=True, exist_ok=True)
    with pytest.raises(FileExistsError):
        home.mkdir()


def test_a_custom_root_home_spelled_with_dotdot_guards_its_real_root(tmp_path, monkeypatch):
    """HERMES_HOME=<root>/profiles/x/../w is a profile of <root>, so <root>'s retired homes stay retired."""
    custom_root = tmp_path / "deployment"
    (custom_root / "profiles" / "x").mkdir(parents=True)
    (custom_root / "profiles" / "w").mkdir()
    (custom_root / "config.yaml").write_text("")
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "native-home")
    monkeypatch.setenv("HERMES_HOME", f"{custom_root}/profiles/x/../w")
    dead = custom_root / "profiles" / "dead"
    mark_named_profile_deleted(dead)
    with pytest.raises(FileNotFoundError):
        os.mkdir(dead)
    assert not dead.exists()


def test_the_guard_is_installed_once_however_often_the_module_is_reloaded(tmp_path):
    """Test files reload hermes_constants; a reload adds no second hook, and the guard still refuses a
    retired home (and leaves a live path alone) after the reloads."""
    script = (
        "import importlib, sys, hermes_constants as hc\n"
        "added = []\n"
        "real_add = sys.addaudithook\n"
        "sys.addaudithook = lambda hook: added.append(hook) or real_add(hook)\n"
        "for _ in range(5): importlib.reload(hc)\n"
        "sys.addaudithook = real_add\n"
        "root = hc.get_default_hermes_root()\n"
        "home = root / 'profiles' / 'worker'\n"
        "hc.mark_named_profile_deleted(home)\n"
        "try:\n"
        "    (home / 'logs').mkdir(parents=True)\n"
        "    refused = False\n"
        "except FileNotFoundError:\n"
        "    refused = True\n"
        "(root / 'profiles' / 'live' / 'logs').mkdir(parents=True)\n"
        "print(len(added), refused, home.exists())\n")
    root = tmp_path / ".hermes"
    root.mkdir()
    env = {**os.environ, "HERMES_HOME": str(root), "HOME": str(tmp_path)}
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True, env=env,
                         cwd=Path(__file__).resolve().parents[2])
    assert out.stdout.split() == ["0", "True", "False"]


def test_a_rename_that_loses_its_source_to_a_racing_delete_keeps_the_record(root, monkeypatch):
    """A delete (or another rename) of the same name lands between this rename's checks and its move: the
    failed rename leaves the record that retired the old home."""

    def delete_lands_first(src, dst, exists_error):
        shutil.rmtree(src)
        mark_named_profile_deleted(src)
        src.rename(dst)  # the source is gone: FileNotFoundError

    monkeypatch.setattr(profiles, "_maybe_register_gateway_service", lambda name: None)
    with patch("hermes_cli.profiles._cleanup_gateway_service"), patch("hermes_cli.profiles._stop_profile_backends"), \
         patch("hermes_cli.profiles.check_alias_collision", return_value="skip"):
        home = profiles.create_profile("worker", no_alias=True, no_skills=True)
        monkeypatch.setattr(profiles_initialization, "publish_staging", delete_lands_first)
        with pytest.raises(FileNotFoundError):
            profiles.rename_profile("worker", "worker-renamed")
    assert named_profile_is_deleted(home)
    with pytest.raises(FileNotFoundError, match="was deleted or renamed"):
        (home / "logs").mkdir(parents=True)


def test_a_create_racing_the_rename_before_its_move_never_replaces_the_home(root, monkeypatch):
    """The old name's record reads as an unfinished delete: a ``profile create`` of the old name before
    the move lands (or after a kill there) is refused and the unmoved files stay. The rename writes
    nothing to that record after the move, so no create or delete racing it there is overwritten."""
    real = profiles_initialization.publish_staging
    refused = []

    def create_then_move(src, dst, exists_error):
        if dst.name == "worker-renamed":  # create publishes through it too
            with pytest.raises(FileExistsError, match="did not finish"):
                profiles.create_profile("worker", no_alias=True, no_skills=True)
            refused.append((src / "memories" / "MEMORY.md").read_text(encoding="utf-8"))
        real(src, dst, exists_error)

    with patch("hermes_cli.profiles._cleanup_gateway_service"), patch("hermes_cli.profiles._stop_profile_backends"), \
         patch("hermes_cli.profiles.check_alias_collision", return_value="skip"):
        home = profiles.create_profile("worker", no_alias=True, no_skills=True)
        for marker in ("config.yaml", ".env", "SOUL.md", "profile.yaml", "auth.json", "state.db"):
            (home / marker).unlink(missing_ok=True)  # only memories: create would replace a settled shell
        (home / "memories").mkdir(exist_ok=True)
        (home / "memories" / "MEMORY.md").write_text("keep\n", encoding="utf-8")
        monkeypatch.setattr(profiles_initialization, "publish_staging", create_then_move)
        new = profiles.rename_profile("worker", "worker-renamed")
    assert refused == ["keep\n"] and (new / "memories" / "MEMORY.md").is_file()
    assert profile_tombstone_path(home).read_bytes() == TOMBSTONE_INCOMPLETE


def test_a_create_racing_the_rename_after_its_move_keeps_the_new_profile(root, monkeypatch):
    """A same-name create lands right after the move: the rename never writes the record the create
    cleared back, so the new profile stays live."""
    real = profiles_initialization.publish_staging

    def move_then_create(src, dst, exists_error):
        real(src, dst, exists_error)
        if dst.name == "worker-renamed":
            profiles.create_profile("worker", no_alias=True, no_skills=True)

    with patch("hermes_cli.profiles._cleanup_gateway_service"), patch("hermes_cli.profiles._stop_profile_backends"), \
         patch("hermes_cli.profiles.check_alias_collision", return_value="skip"):
        home = profiles.create_profile("worker", no_alias=True, no_skills=True)
        monkeypatch.setattr(profiles_initialization, "publish_staging", move_then_create)
        profiles.rename_profile("worker", "worker-renamed")
    assert profiles.profile_exists("worker") and not named_profile_is_deleted(home)


def test_a_delete_racing_the_rename_after_its_move_keeps_its_unfinished_record(root, monkeypatch):
    """A same-name create and then a delete of it land right after the move, and the delete stops
    part-way: the rename leaves that delete's unfinished record, so create still names it instead of
    replacing what the delete left."""
    real = profiles_initialization.publish_staging
    seen = {}

    def move_create_half_delete(src, dst, exists_error):
        real(src, dst, exists_error)
        if dst.name == "worker-renamed":
            again = profiles.create_profile("worker", no_alias=True, no_skills=True)
            mark_named_profile_deleted(again, incomplete=True)  # the racing delete's first step
            for marker in ("config.yaml", ".env", "SOUL.md", "profile.yaml", "auth.json", "state.db"):
                (again / marker).unlink(missing_ok=True)
            (again / "memories").mkdir(exist_ok=True)
            (again / "memories" / "MEMORY.md").write_text("keep\n", encoding="utf-8")
            seen["home"] = again

    with patch("hermes_cli.profiles._cleanup_gateway_service"), patch("hermes_cli.profiles._stop_profile_backends"), \
         patch("hermes_cli.profiles.check_alias_collision", return_value="skip"):
        profiles.create_profile("worker", no_alias=True, no_skills=True)
        monkeypatch.setattr(profiles_initialization, "publish_staging", move_create_half_delete)
        profiles.rename_profile("worker", "worker-renamed")
        monkeypatch.setattr(profiles_initialization, "publish_staging", real)
        with pytest.raises(FileExistsError, match="did not finish"):
            profiles.create_profile("worker", no_alias=True, no_skills=True)
    assert (seen["home"] / "memories" / "MEMORY.md").read_text(encoding="utf-8") == "keep\n"


def test_a_home_rebuilt_under_a_renamed_away_name_is_never_replaced_by_create(root):
    """A writer the guard does not cover rebuilds the renamed-away home after the move: create names it
    as an unfinished delete instead of replacing it, and leaves its files."""
    with patch("hermes_cli.profiles._cleanup_gateway_service"), patch("hermes_cli.profiles._stop_profile_backends"), \
         patch("hermes_cli.profiles.check_alias_collision", return_value="skip"):
        home = profiles.create_profile("worker", no_alias=True, no_skills=True)
        profiles.rename_profile("worker", "worker-renamed")
        with restoring_profile_homes():  # stands in for an uncovered writer
            (home / "memories").mkdir(parents=True)
        (home / "memories" / "MEMORY.md").write_text("keep\n", encoding="utf-8")
        with pytest.raises(FileExistsError, match="did not finish"):
            profiles.create_profile("worker", no_alias=True, no_skills=True)
    assert (home / "memories" / "MEMORY.md").read_text(encoding="utf-8") == "keep\n"


def test_a_restored_record_never_retires_a_profile_live_here(root, tmp_path, monkeypatch):
    """A backup taken after a rename or delete carries the old name's record; restoring it after that name
    was created again here keeps the new profile live. A record for a name not live here still restores,
    even when the archive restores that profile's files first."""
    with patch("hermes_cli.profiles.check_alias_collision", return_value="skip"):
        home = profiles.create_profile("worker", no_alias=True, no_skills=True)
    _import(_backup(tmp_path, {"config.yaml": "model: {}\n", "profiles/./.deleted/worker": "deleted\n",
                               "profiles/gone/config.yaml": "model: {}\n", "profiles/.deleted/gone": "deleted\n"}),
            monkeypatch)
    assert profiles.profile_exists("worker") and not named_profile_is_deleted(home)
    assert named_profile_is_deleted(home.with_name("gone"))


def _damaged_record_backup(tmp_path, name):
    archive = _backup(tmp_path, {"config.yaml": "model: {}\n", f"profiles/.deleted/{name}": "deleted\n"})
    with zipfile.ZipFile(archive) as zf:
        info = zf.getinfo(f"profiles/.deleted/{name}")
    raw = bytearray(archive.read_bytes())
    raw[info.header_offset + 30 + len(info.filename) + len(info.extra)] ^= 0xFF  # stored: Bad CRC-32
    archive.write_bytes(bytes(raw))
    return archive


def test_a_damaged_record_of_a_profile_live_here_does_not_block_the_restore(root, tmp_path, monkeypatch):
    """The integrity pre-flight checks what the restore restores: a damaged record the restore would skip,
    for a profile live here, does not refuse the backup."""
    with patch("hermes_cli.profiles.check_alias_collision", return_value="skip"):
        home = profiles.create_profile("worker", no_alias=True, no_skills=True)
    assert _import(_damaged_record_backup(tmp_path, "worker"), monkeypatch) != 1
    assert profiles.profile_exists("worker") and not named_profile_is_deleted(home)


def test_a_record_the_pre_flight_skipped_is_never_restored(root, tmp_path, monkeypatch):
    """A delete lands between the pre-flight and the restore: the restore still skips the record the
    pre-flight did not check, instead of reaching it after other writes."""
    import hermes_cli.backup as backup_impl
    with patch("hermes_cli.profiles.check_alias_collision", return_value="skip"):
        home = profiles.create_profile("worker", no_alias=True, no_skills=True)
    real = backup_impl._import_members

    def delete_first(*args, **kwargs):
        mark_named_profile_deleted(home)
        return real(*args, **kwargs)

    monkeypatch.setattr(backup_impl, "_import_members", delete_first)
    assert _import(_damaged_record_backup(tmp_path, "worker"), monkeypatch) != 1
    assert profile_tombstone_path(home).read_bytes() == TOMBSTONE_DELETED  # this host's record, not the damaged one


def test_a_keep_host_restore_leaves_the_records_of_this_host(root, tmp_path, monkeypatch, capsys):
    """An archive's profiles/.deleted is not a profile: a --keep-host restore does not prune this host's records."""
    home = _retire("worker", "delete")
    _import(_backup(tmp_path, {"config.yaml": "model: {}\n", "profiles/.deleted/gone": "deleted\n"}), monkeypatch,
            keep_host=True)
    assert named_profile_is_deleted(home) and ".deleted" not in capsys.readouterr().out


def test_the_steps_after_a_restore_are_still_guarded(root, tmp_path, monkeypatch):
    """The restore exemption covers the restore itself: a post-restore step (gateway revive, aliases) that
    reaches a retired home the backup never targeted is refused."""
    home = _retire("worker", "delete")
    errors = []
    monkeypatch.setattr("hermes_cli.backup._revive_gateway_after_import",
                        lambda root_: _try(lambda: (home / "logs").mkdir(parents=True), errors))
    _import(_backup(tmp_path, {"config.yaml": "model: {}\n"}), monkeypatch)
    assert errors and not home.exists()


@pytest.mark.platforms("any")
@pytest.mark.parametrize("spelling", ["{p}/live/../worker", "{r}/../{rn}/profiles/worker"])
def test_a_path_through_dotdot_is_refused(root, spelling):
    """A ``HERMES_HOME`` may carry ``..`` (#122513), so a writer's path to the retired home may too."""
    home = _retire("worker", "delete")
    (home.parent / "live").mkdir()
    with pytest.raises(FileNotFoundError):
        os.mkdir(spelling.format(p=home.parent, r=root, rn=root.name))
    assert not home.exists()


@pytest.mark.platforms("posix")
def test_a_dotdot_mkdir_into_a_live_home_survives_a_removed_cwd(root, tmp_path, monkeypatch):
    """A long-running process whose cwd was removed still makes dirs through ``..`` in a live home."""
    _retire("worker", "delete")
    (root / "profiles" / "live").mkdir()
    gone = tmp_path / "gone"
    gone.mkdir()
    monkeypatch.chdir(gone)
    gone.rmdir()
    os.mkdir(f"{root}/profiles/live/../live/logs")
    assert (root / "profiles" / "live" / "logs").is_dir()


@pytest.mark.platforms("posix")
@pytest.mark.require_symlinks
def test_a_dotdot_after_a_symlink_leaves_this_root(root, tmp_path):
    """``mkdir`` resolves ``..`` after the symlink before it: ``profiles/link/../worker`` names a directory
    in the link's target tree, not the retired home, so it is not refused."""
    home = _retire("worker", "delete")
    (tmp_path / "ws" / "sub").mkdir(parents=True)
    (home.parent / "link").symlink_to(tmp_path / "ws" / "sub", target_is_directory=True)
    os.mkdir(f"{home.parent}/link/../worker")
    assert (tmp_path / "ws" / "worker").is_dir() and not home.exists()


def test_a_profiles_tree_outside_this_root_is_not_guarded(root, tmp_path):
    """A user's own ``profiles/.deleted/<name>`` elsewhere is not a Hermes record for this process."""
    foreign = tmp_path / "work" / "site" / "profiles"
    (foreign / ".deleted").mkdir(parents=True)
    (foreign / ".deleted" / "alpha").write_bytes(b"deleted\n")
    (foreign / "alpha" / "page").mkdir(parents=True)
    assert (foreign / "alpha" / "page").is_dir()
