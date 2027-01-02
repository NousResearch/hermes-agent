"""A keep-data uninstall takes the tools and Python environments Hermes downloaded, and nothing that
another install, a running process or the user may still need."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

import pm.uninstall
import pytest

from hermes_cli import gui_uninstall, uninstall
from hermes_cli.runtime_state import lease_generation
from pm.environments import install_key
from pm.filesystem import lock_fd, long_root

GENERATION = "gen-" + "0a" * 16
SHARED = ("tools", "cache/uv", "cache/pnpm", "cache/partials", "installs/test-environments", "environments/documents")


def _write(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _state(home: Path, checkout: Path, *, recorded: bool = True) -> Path:
    state = home / "installs" / install_key(checkout)
    _write(state / "facts.json", "{}")
    _write(state / "environments" / "gen" / ".lease-managed", "")
    _write(state / "environments" / "gen" / "venv" / "pyvenv.cfg")
    _write(state / "bootstrap" / "default.json", "{}")
    if recorded:
        _write(state / "inputs" / ".project-root", str(checkout.resolve()))
    return state


@pytest.fixture
def install(tmp_path, monkeypatch):
    """One source install with real files; services, PATH and launchers are out of reach."""
    home = tmp_path / ".hermes"
    checkout = home / "hermes-agent"
    _write(checkout / "hermes_cli" / "__init__.py")
    (checkout / ".git").mkdir()
    for name in ("python-3.14.9+20261021-linux-arm64/bin/python", "agent-browser-0.26.0-linux-x64/f", "chromium-1254/f",
                 f"fetch-{'0' * 64}/a.zip", ".staging-abcd1234/f", ".install.lock",
                 "whispercpp-cpu-b5130-win32-arm64/f", ".previous-uv-0.13.4-linux-x64/uv", "tirith-0.4.2-linux-arm64/f",
                 "agent-browser-0.26.0/f", "ffmpeg-9.0.1-linux-x64/bin/ffmpeg", "ffmpeg-9.0.1+shared-linux-x64/bin/ffmpeg"):
        _write(home / "tools" / name)
    _write(home / "tools" / "facts.json", '{"schema": 1, "packages": {}}')
    for name in ("archive-v0/a", "simple-v27/b", "CACHEDIR.TAG", ".lock", ".seeded"):
        _write(home / "cache" / "uv" / name)
    for name in ("pnpm/store/v11/index.db", "pnpm/state/s", f"partials/{'1' * 64}.part", "partials/.locks/a"):
        _write(home / "cache" / name)
    _write(home / "installs" / "test-environments" / GENERATION / "venv" / "pyvenv.cfg")
    _write(home / "environments" / "documents" / GENERATION / "venv" / "pyvenv.cfg")
    _write(home / "environments" / "documents" / "active.json", json.dumps({"generation": GENERATION}))
    data = [_write(home / name, text) for name, text in (
        ("config.yaml", "model: {}\n"), ("state.db", "chats"), ("cache/images/a.png", "image"),
        ("profiles/work/config.yaml", "model: {}\n"), ("profiles/work/state.db", "work chats"))]

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_RUNTIME_DIR", raising=False)
    monkeypatch.setattr(uninstall, "get_project_root", lambda: checkout)
    monkeypatch.setattr(uninstall, "_discover_named_profiles", list)
    monkeypatch.setattr(uninstall, "uninstall_gateway_service", lambda: True)
    for name in ("remove_path_from_shell_configs", "remove_wrapper_script", "remove_windows_bin_launchers",
                 "remove_path_from_windows_registry", "remove_hermes_env_vars_windows",
                 "remove_desktop_app_leftovers"):
        monkeypatch.setattr(uninstall, name, lambda *args, **kwargs: [])
    monkeypatch.setattr(gui_uninstall, "uninstall_gui", lambda *args, **kwargs: False)
    monkeypatch.setattr(gui_uninstall, "desktop_userdata_dir", lambda: tmp_path / "userdata")
    return SimpleNamespace(home=home, checkout=checkout, lock=home / "tools" / ".install.lock", state=_state(home, checkout), data=data)


def _run(*, dry_run: bool = False) -> None:
    uninstall.run_uninstall(SimpleNamespace(dry_run=dry_run, yes=True, full=False))


def _files(root: Path) -> dict[str, bytes]:
    return {str(path.relative_to(root)): path.read_bytes() for path in root.rglob("*") if path.is_file()}


def _present(home: Path) -> list[str]:
    """The shared folders that still hold something besides the empty lock file installers wait on."""
    return [name for name in SHARED if (home / name).is_dir() and os.listdir(home / name) != [".install.lock"]]


def test_only_install_takes_its_runtime_and_the_dry_run_says_so(install, capsys):
    before = _files(install.home)
    _run(dry_run=True)
    preview = capsys.readouterr().out
    assert _files(install.home) == before

    _run()

    assert not install.checkout.exists() and not (install.home / "installs").exists()
    assert _present(install.home) == []
    assert all(str(path) in preview for path in (install.state, *(install.home / name for name in SHARED)))
    assert set(_files(install.home)) == {str(path.relative_to(install.home)) for path in (*install.data, install.lock)}


def test_files_the_user_put_there_stay(install, capsys):
    mine = [_write(install.home / name) for name in (
        "tools/box-cli/bin/box", "tools/python-notes.txt", "tools/chromium-1254-notes.txt", "tools/chromium-1254+backup/f",
        "tools/chromium-158.0.8127.88/f", "tools/venv-3.14-linux-x64/f", "tools/termux-docker-1.0-linux-arm64/f",
        "cache/uv/.install.lock", "tools/.previous-mine/f",
        "tools/node-26-mine/f", "cache/uv/notes.txt", "cache/uv/my-project-v1/f", "installs/notes.txt",
        "environments/mine/pyvenv.cfg", f"installs/test-environments/{GENERATION}-20261229/f")]
    _run()
    assert all(path.is_file() for path in mine)
    assert set(os.listdir(install.home / "tools")) - {".install.lock"} == {
        path.relative_to(install.home / "tools").parts[0] for path in mine if path.is_relative_to(install.home / "tools")}
    assert not install.state.exists()
    assert f"{install.home / 'tools' / 'box-cli'}: not recognised as created by Hermes" in capsys.readouterr().out


@pytest.mark.parametrize("other", ["checkout", "unmounted", "bundle"])
def test_shared_folders_stay_while_another_install_may_use_them(install, tmp_path, capsys, other):
    """A bundle that never synced leaves a state folder without a recorded path; a recorded path that
    is missing may be on another mount. Neither proves the install gone."""
    checkout = tmp_path / "src" / "other"
    if other == "checkout":
        checkout.mkdir(parents=True)
    kept = _state(install.home, checkout, recorded=other != "bundle")
    before = {name: _files(install.home / name) for name in SHARED}
    _run()
    assert not install.state.exists() and kept.is_dir()
    assert {name: _files(install.home / name) for name in SHARED} == before
    assert f"{install.home / 'tools'}: " in capsys.readouterr().out


@pytest.mark.parametrize("entry", ["file", pytest.param("link", marks=pytest.mark.platforms("posix"))])
def test_a_state_that_only_looks_like_saved_choices_is_not_skipped(install, tmp_path, entry):
    choices = install.home / "installs" / ("ab" * 8) / "declined-packages.json"
    choices.parent.mkdir()
    if entry == "link":
        choices.symlink_to(_write(tmp_path / "mine"))
        _write(choices.parent / ".uninstalled")
    else:  # a bundled app's state can hold saved choices and no record; it is still an install
        _write(choices)
    _run()
    assert os.path.lexists(choices) and _present(install.home) == list(SHARED)


def test_a_record_that_contradicts_its_folder_is_not_trusted(install, tmp_path, capsys):
    """Another install's state whose record names this checkout, or a deleted one, is not ours to take."""
    other = tmp_path / "src" / "other"
    other.mkdir(parents=True)
    states = [_state(install.home, other), _state(install.home, tmp_path / "src" / "third")]
    states += [_state(install.home, tmp_path / "src" / "fourth"), install.state]
    records = (install.checkout, install.home / "gone", "not\0a path", other)
    for state, recorded in zip(states, records, strict=True):
        _write(state / "inputs" / ".project-root", str(recorded))
    known = tmp_path / "src" / "known"
    known.mkdir()
    _state(install.home, known)
    _run()
    assert all((state / "facts.json").is_file() for state in states) and _present(install.home) == list(SHARED)
    out = capsys.readouterr().out
    assert all(f"{state}: its recorded install does not match" in out for state in states)


def test_a_worktree_that_survives_keeps_its_state(install, monkeypatch, capsys):
    """Deleting the checkout can fail part-way, before it reaches the worktrees inside."""
    worktree = install.checkout / ".worktrees" / "live"
    worktree.mkdir(parents=True)
    state = _state(install.home, worktree)
    monkeypatch.setattr(uninstall, "_rmtree_step", lambda path, **kwargs: False)
    _run()
    assert (state / "facts.json").is_file() and _present(install.home) == list(SHARED)
    assert f"{state}: its install is still there" in capsys.readouterr().out


def test_an_install_that_starts_during_the_uninstall_keeps_the_shared_folders(install, tmp_path, monkeypatch):
    other = tmp_path / "src" / "other"
    other.mkdir(parents=True)
    rmtree_step = uninstall._rmtree_step

    def remove_checkout_then_install(path, **kwargs):
        _state(install.home, other)
        return rmtree_step(path, **kwargs)

    monkeypatch.setattr(uninstall, "_rmtree_step", remove_checkout_then_install)
    _run()
    assert not install.state.exists() and _present(install.home) == list(SHARED)


def test_states_of_deleted_worktrees_do_not_keep_the_shared_folders(install, tmp_path, monkeypatch):
    """A checkout outside the data root takes its ``.worktrees/`` with it, live ones included."""
    checkout = tmp_path / "src" / "hermes-agent"
    _write(checkout / ".worktrees" / "live" / "pyproject.toml")
    (checkout / ".git").mkdir()
    monkeypatch.setattr(uninstall, "get_project_root", lambda: checkout)
    for tree in (checkout, checkout / ".worktrees" / "live", checkout / ".worktrees" / "gone"):
        _state(install.home, tree)
    install.checkout.rename(tmp_path / "elsewhere")  # the fixture's install is deleted already
    _run()
    assert not (install.home / "installs").exists() and _present(install.home) == []


def test_a_running_process_keeps_the_environment_and_the_tools(install, capsys, monkeypatch):
    monkeypatch.setattr(pm.uninstall, "_LEASE_WAIT_SECONDS", 0.0)
    lease = _write(install.state / "leases" / "environments" / "gen" / "reader", "")
    fd = os.open(lease, os.O_RDWR)
    assert lock_fd(fd, wait=False)
    try:
        _run()
    finally:
        os.close(fd)
    assert (install.state / "environments" / "gen" / "venv" / "pyvenv.cfg").is_file()
    assert _present(install.home) == list(SHARED)
    assert "a running Hermes process still uses it" in capsys.readouterr().out


def test_a_background_process_that_exits_soon_does_not_keep_them(install, monkeypatch):
    """The launch that runs the uninstall may itself have started a detached plugin installer."""
    fd = os.open(_write(install.state / "leases" / "environments" / "gen" / "reader", ""), os.O_RDWR)
    assert lock_fd(fd, wait=False)
    monkeypatch.setattr(pm.uninstall.time, "sleep", lambda _seconds: os.close(fd))
    _run()
    assert not install.state.exists() and _present(install.home) == []


@pytest.mark.platforms("posix")
def test_the_uninstaller_does_not_wait_for_its_own_environment(install):
    release = lease_generation(install.state / "environments" / "gen" / "venv")
    try:
        _run()
    finally:
        release()
    assert not install.state.exists() and _present(install.home) == []


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("linked", ["tools", "cache", "cache/uv", "installs", "environments"])
def test_linked_folders_are_neither_followed_nor_removed(install, tmp_path, linked):
    folder, target = install.home / linked, tmp_path / "bigdisk"
    (install.home / "tools" / ".install.lock").unlink()
    folder.rename(target)
    folder.symlink_to(target, target_is_directory=True)
    before = _files(target)
    _run()
    assert folder.is_symlink() and _files(target) == before


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("linked", ["locks", "leases", "leases/environments/gen", "environments/gen"])
def test_a_link_inside_the_state_is_not_followed(install, tmp_path, capsys, linked):
    target, link = tmp_path / "mine", install.state / linked
    _write(target / "notes.txt")
    if link.exists():
        shutil.rmtree(link)
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target, target_is_directory=True)
    _run()
    assert (target / "notes.txt").is_file() and link.is_symlink() and _present(install.home) == list(SHARED)
    assert f"{install.state}: it is or holds a link" in capsys.readouterr().out


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("linked", ["inputs/.project-root", "leases/environments/gen/reader"])
def test_a_linked_file_inside_the_state_is_not_opened(install, tmp_path, linked):
    target, link = _write(tmp_path / "mine", str(install.checkout)), install.state / linked
    link.unlink(missing_ok=True)
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target)
    _run()
    assert link.is_symlink() and target.is_file() and _present(install.home) == list(SHARED)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("linked", ["active.json", f"{GENERATION}.lease"])
def test_an_environment_with_a_linked_record_stays(install, tmp_path, capsys, linked):
    environment = install.home / "environments" / "documents"
    target = tmp_path / "elsewhere"
    if linked == "active.json":
        (environment / linked).rename(target)
    (environment / linked).symlink_to(target)
    _run(dry_run=True)
    assert f"Keep {environment}: {environment / linked} is a link" in capsys.readouterr().out
    _run()
    assert (environment / GENERATION / "venv" / "pyvenv.cfg").is_file()
    assert target.exists() == (linked == "active.json")


@pytest.mark.platforms("posix")
def test_a_linked_store_lock_is_not_opened(install, tmp_path):
    lock = install.home / "tools" / ".install.lock"
    lock.unlink()
    lock.symlink_to(tmp_path / "elsewhere")
    _run()
    assert not (tmp_path / "elsewhere").exists() and lock.is_symlink()
    assert (install.home / "tools" / "facts.json").is_file()


def test_a_tools_folder_with_only_user_files_is_not_touched(install):
    shutil.rmtree(install.home / "tools")
    _write(install.home / "tools" / "box-cli" / "box")
    _run()
    assert os.listdir(install.home / "tools") == ["box-cli"]


def test_a_profiles_environment_goes_and_a_relocated_store_is_only_named(install, monkeypatch, capsys):
    store = install.home / "machine" / "tool-store"
    _write(store / "uv-0.13.5-linux-arm64" / "uv")
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(store))
    environment = install.home / "profiles" / "work" / "environments" / "documents"
    _write(environment / GENERATION / "venv" / "pyvenv.cfg")
    _write(environment / "active.json", json.dumps({"generation": GENERATION}))
    _run(dry_run=True)
    preview = capsys.readouterr().out
    assert f"{store}: this tool folder is not the default one" in preview and str(environment) in preview
    _run()
    assert not environment.parent.exists() and _present(install.home) == []
    assert (store / "uv-0.13.5-linux-arm64" / "uv").is_file() and all(path.is_file() for path in install.data)


@pytest.mark.platforms("posix")
def test_a_link_named_like_a_tool_is_the_users(install, tmp_path):
    target = _write(tmp_path / "node" / "bin" / "node").parents[1]
    link = install.home / "tools" / "node-26.15.1-linux-arm64"
    link.symlink_to(target, target_is_directory=True)
    _run()
    assert set(os.listdir(install.home / "tools")) == {link.name, ".install.lock"} and (target / "bin" / "node").is_file()


def test_a_tool_that_cannot_be_deleted_is_not_left_half_installed(install, monkeypatch, capsys):
    """Windows cannot delete the interpreter the uninstaller runs on."""
    rmtree = pm.uninstall.shutil.rmtree

    def locked(path, **kwargs):
        if (Path(path) / "bin" / "python").exists():
            if not kwargs.get("ignore_errors"):
                raise PermissionError(13, "in use", str(path))
            return
        rmtree(path, **kwargs)

    monkeypatch.setattr(pm.uninstall, "remove_tree", locked)
    monkeypatch.setattr(pm.uninstall.shutil, "rmtree", locked)
    _run()
    [left] = set(os.listdir(install.home / "tools")) - {".install.lock"}
    assert left.startswith(".reclaim-") and str(install.home / "tools" / left) in capsys.readouterr().out
    assert not (install.home / "cache" / "uv").exists()


@pytest.mark.parametrize("still_open", [None, "leases", "environments"])
def test_a_reinstall_still_knows_what_was_declined(install, tmp_path, monkeypatch, capsys, still_open):
    choices = [_write(install.state / name, "[]") for name in ("declined-packages.json", "declined-extras.json")]
    if still_open:  # Windows cannot delete the lease or a loaded module of the uninstaller's own environment
        _write(install.state / "leases" / "environments" / "gen" / "reader")
        remove_contents = pm.uninstall._remove_contents
        monkeypatch.setattr(pm.uninstall, "_in_use", lambda state: False)
        monkeypatch.setattr(pm.uninstall, "_remove_contents",
                            lambda state, keep: remove_contents(state, keep | {still_open}) and state != install.state)
    _run()
    out = capsys.readouterr().out
    left = [install.state / still_open] if still_open else []
    assert set(install.state.iterdir()) == {*choices, *left, install.state / ".uninstalled"}
    assert f"Kept {choices[0]}: what you chose not to install" in out and _present(install.home) == []
    assert all(f"you can delete {path} once" in out for path in left)
    # They are no install: the next checkout's uninstall is not held up by them.
    second = tmp_path / "src" / "second"
    (second / ".git").mkdir(parents=True)
    _state(install.home, second)
    _write(install.home / "tools" / "uv-0.13.5-linux-arm64" / "uv")
    monkeypatch.setattr(uninstall, "get_project_root", lambda: second)
    _run()
    assert _present(install.home) == [] and all(path.is_file() for path in choices)


@pytest.mark.platforms("posix")
def test_a_linked_profiles_folder_does_not_move_the_data_root(install, tmp_path, monkeypatch):
    """Agents kept on another disk: the folder beside them there is not Hermes's."""
    disk = tmp_path / "disk"
    disk.mkdir()
    (install.home / "profiles").rename(disk / "profiles")
    (install.home / "profiles").symlink_to(disk / "profiles", target_is_directory=True)
    mine = _write(disk / "tools" / "uv-0.13.5-linux-arm64" / "uv")
    monkeypatch.setenv("HERMES_HOME", str(install.home / "profiles" / "work"))
    _run()
    assert mine.is_file() and _present(install.home) == [] and not install.state.exists()


@pytest.mark.parametrize("sign", ["checkout", "record"])
def test_a_reinstall_at_the_same_path_counts_as_an_install_again(install, tmp_path, monkeypatch, sign):
    """A tools-only install with unchanged pins writes neither the facts nor the checkout record."""
    _write(install.state / "declined-packages.json", "[]")
    _run()
    if sign == "checkout":
        install.checkout.mkdir(parents=True)
    else:
        _write(install.state / "pm-runtime" / "selected.json", "{}")
    second = tmp_path / "src" / "second"
    (second / ".git").mkdir(parents=True)
    _state(install.home, second)
    tool = _write(install.home / "tools" / "uv-0.13.5-linux-arm64" / "uv")
    monkeypatch.setattr(uninstall, "get_project_root", lambda: second)
    _run()
    assert tool.is_file()


def test_an_environment_that_cannot_be_deleted_is_named(install, monkeypatch, capsys):
    mine = _write(install.home / "environments" / "documents" / f".trash-{GENERATION}-backup" / "f").parent
    rmtree = shutil.rmtree
    monkeypatch.setattr(shutil, "rmtree", lambda path, **kwargs: None if ".trash-" in str(path) else rmtree(path, **kwargs))
    _run()
    [left] = set((install.home / "environments" / "documents").glob(".trash-*")) - {mine}
    out = capsys.readouterr().out
    assert f"you can delete {left}" in out and f"you can delete {mine}" not in out


def test_installers_already_waiting_for_the_store_still_share_one_lock(install):
    """They wait on the file they opened: a second file would let two of them write at once."""
    waiting = os.open(install.lock, os.O_RDWR)
    try:
        _run()
        assert os.path.samestat(os.fstat(waiting), install.lock.stat())
    finally:
        os.close(waiting)


def test_files_the_uninstaller_itself_has_open_do_not_keep_the_tools(install, monkeypatch, capsys):
    """Windows cannot delete the lease of the environment the uninstaller runs on."""
    monkeypatch.setattr(pm.uninstall, "_remove_contents", lambda state, keep: False)
    _run()
    assert install.state.exists() and _present(install.home) == []
    assert f"{install.state}: a few files were still open" in capsys.readouterr().out


@pytest.mark.platforms("windows")
def test_a_checkout_with_paths_past_max_path_goes(install):
    deep = install.checkout / "node_modules" / ("a" * 100) / ("b" * 100) / ("c" * 100)
    _write(long_root(deep) / "index.js")
    _run()
    assert not install.checkout.exists()


def test_uninstall_from_a_named_profile_takes_the_shared_runtime(install, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(install.home / "profiles" / "work"))
    _run()
    assert _present(install.home) == [] and not install.state.exists()
    assert all(path.is_file() for path in install.data)


def test_moving_to_a_bundle_keeps_the_shared_folders(install):
    from hermes_cli.bundle_migration.cleanup import _remove_source_runtime_trees

    _remove_source_runtime_trees(install.checkout, install.home, platform="linux", warnings=[])
    assert not install.state.exists() and _present(install.home) == list(SHARED)
