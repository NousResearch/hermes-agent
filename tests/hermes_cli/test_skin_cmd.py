"""`hermes skin set` — deterministic single-color tweak of the active skin.

The whole point is that changing one token never disturbs the rest of the look
(background especially), which hand-authoring kept getting wrong.
"""

import os
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
import hermes_yaml as yaml
import utils

from hermes_cli import managed_scope, skin_cmd
from hermes_cli.config import ConfigWriteError, ensure_hermes_home
from hermes_constants import get_hermes_home


def _skins():
    d = get_hermes_home() / "skins"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _activate(name: str) -> None:
    (get_hermes_home() / "config.yaml").write_text(f"display:\n  skin: {name}\n", encoding="utf-8")


def test_set_edits_active_user_skin_in_place_preserving_everything_else():
    (_skins() / "oasis.yaml").write_text(
        'name: oasis\ncolors:\n  background: "#08201f"\n  banner_title: "#f2dfb3"\n', encoding="utf-8"
    )
    _activate("oasis")

    assert skin_cmd._skin_set("ui_tool", "#00FFFF", None) == 0

    data = yaml.safe_load((_skins() / "oasis.yaml").read_text())
    assert data["colors"]["ui_tool"] == "#00FFFF"
    assert data["colors"]["background"] == "#08201f"  # untouched — the whole point
    assert data["colors"]["banner_title"] == "#f2dfb3"
    assert data["name"] == "oasis"  # no rename, no fork
    assert not (_skins() / "oasis-custom.yaml").exists()


def test_set_forks_a_builtin_without_inventing_a_background():
    _activate("default")  # a built-in — no file

    assert skin_cmd._skin_set("ui_tool", "#00FFFF", None) == 0

    fork = _skins() / "default-custom.yaml"
    assert fork.exists()
    data = yaml.safe_load(fork.read_text())
    assert data["colors"]["ui_tool"] == "#00FFFF"
    # default has no background, so the fork must not invent one (terminal stays put).
    assert "background" not in data["colors"]
    # full palette carried over, and it became active.
    assert data["colors"].get("banner_title")
    assert (get_hermes_home() / "config.yaml").read_text().find("default-custom") != -1


@pytest.mark.parametrize("configured", ["default", "{home}/elsewhere/mine"])
def test_set_never_replaces_a_saved_fork(configured):
    """A path in ``display.skin`` counts as ``default``, so both land on the ``default-custom`` name."""
    saved = _skins() / "default-custom.yaml"
    saved.write_text('name: default-custom\ncolors:\n  banner_title: "#010203"\n', encoding="utf-8")
    before = saved.read_bytes()
    _activate(configured.format(home=get_hermes_home().as_posix()))

    assert skin_cmd._skin_set("ui_tool", "#00FFFF", None) == 0
    assert skin_cmd._active_skin() == "default-custom-2"
    assert skin_cmd._skin_set("ui_label", "#00FF00", None) == 0  # the new fork is active: edited in place

    assert saved.read_bytes() == before
    data = yaml.safe_load((_skins() / "default-custom-2.yaml").read_text(encoding="utf-8"))
    assert data["name"] == "default-custom-2"
    assert (data["colors"]["ui_tool"], data["colors"]["ui_label"]) == ("#00FFFF", "#00FF00")
    assert sorted(p.name for p in _skins().iterdir()) == ["default-custom-2.yaml", "default-custom.yaml"]


@pytest.mark.require_symlinks
def test_set_does_not_fork_through_a_broken_link():
    """The write follows links, so a link whose dotfiles folder is away would be filled in."""
    missing = get_hermes_home() / "dotfiles" / "default-custom.yaml"
    missing.parent.mkdir()
    (_skins() / "default-custom.yaml").symlink_to(missing)
    (_skins() / "default-custom-2.yaml").write_text("name: default-custom-2\n", encoding="utf-8")
    _activate("default")

    assert skin_cmd._skin_set("ui_tool", "#00FFFF", None) == 0

    assert not missing.exists()
    assert skin_cmd._active_skin() == "default-custom-3"


def _refuse_package_managed(monkeypatch, tmp_path):
    ensure_hermes_home()  # a package-managed install finds its folders ready-made
    monkeypatch.setenv("HERMES_MANAGED", "nixos")


def _refuse_pinned(monkeypatch, tmp_path):
    (tmp_path / "pinned").mkdir()
    (tmp_path / "pinned" / "config.yaml").write_text("display:\n  skin: mono\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(tmp_path / "pinned"))
    managed_scope.invalidate_managed_cache()


def _refuse_write(monkeypatch, tmp_path):
    def _raise(*_args, **_kwargs):
        raise ConfigWriteError("refused")
    monkeypatch.setattr("hermes_cli.config._write_user_config", _raise)


@pytest.mark.parametrize("refuse", [_refuse_package_managed, _refuse_pinned, _refuse_write])
def test_set_leaves_no_fork_when_the_skin_cannot_be_activated(refuse, monkeypatch, tmp_path, capsys):
    saved = _skins() / "default-custom.yaml"
    saved.write_text("name: default-custom\n", encoding="utf-8")
    _activate("default")
    refuse(monkeypatch, tmp_path)

    for _run in range(2):
        with pytest.raises(SystemExit) as stopped:
            skin_cmd.skin_command(Namespace(skin_command="set", key="ui_tool", value="#00FFFF", skin=None))
        assert stopped.value.code == 1

    out = capsys.readouterr()
    assert out.err and "✓" not in out.out
    assert [p.name for p in _skins().iterdir()] == ["default-custom.yaml"]
    assert saved.read_text(encoding="utf-8") == "name: default-custom\n"


def test_set_keeps_a_fork_that_became_active_before_the_failure(monkeypatch):
    """Output into a closed pipe fails after display.skin was saved: removing the file would lose the colour."""
    _activate("default")
    use = skin_cmd._use

    def _use_then_fail(name):
        use(name)
        raise BrokenPipeError
    monkeypatch.setattr(skin_cmd, "_use", _use_then_fail)

    with pytest.raises(BrokenPipeError):
        skin_cmd._skin_set("ui_tool", "#00FFFF", None)

    assert skin_cmd._active_skin() == "default-custom"
    data = yaml.safe_load((_skins() / "default-custom.yaml").read_text(encoding="utf-8"))
    assert data["colors"]["ui_tool"] == "#00FFFF"


def test_simultaneous_sets_keep_both_forks(monkeypatch):
    """Both runs have picked their name before either writes its palette."""
    _activate("default")
    picked = Barrier(2, timeout=30)
    write = utils.atomic_yaml_write

    def _write_once_both_picked(path, data, **kwargs):
        picked.wait()
        write(path, data, **kwargs)
    monkeypatch.setattr(utils, "atomic_yaml_write", _write_once_both_picked)
    monkeypatch.setattr(skin_cmd, "_use", lambda _name: None)

    colors = ["#010203", "#040506"]
    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(lambda c: skin_cmd._skin_set("ui_tool", c, "default"), colors)) == [0, 0]

    forks = {p.stem: yaml.safe_load(p.read_text(encoding="utf-8")) for p in _skins().iterdir()}
    assert sorted(forks) == ["default-custom", "default-custom-2"]
    assert all(data["name"] == stem for stem, data in forks.items())
    assert sorted(data["colors"]["ui_tool"] for data in forks.values()) == colors


def _run(**args) -> int:
    with pytest.raises(SystemExit) as stopped:
        skin_cmd.skin_command(Namespace(**args))
    return stopped.value.code


@pytest.mark.parametrize("name", ["../x", "a:b", "/x"])
def test_a_name_the_loader_ignores_is_refused_and_the_active_skin_stays(name, capsys):
    _activate("mono")
    before = sorted(get_hermes_home().rglob("*.yaml"))

    assert _run(skin_command="set", key="ui_tool", value="#00FFFF", skin=name) == 1
    assert _run(skin_command="use", name=name) == 1

    out = capsys.readouterr()
    assert repr(name) in out.err and "✓" not in out.out
    assert skin_cmd._active_skin() == "mono"
    assert sorted(get_hermes_home().rglob("*.yaml")) == before


def test_set_and_use_accept_a_name_in_a_subfolder():
    _activate("mono")
    assert _run(skin_command="set", key="ui_tool", value="#00FFFF", skin="team/dark") == 0
    assert skin_cmd._active_skin() == "team/dark-custom"
    skin_cmd.skin_command(Namespace(skin_command="use", name="team/dark"))
    assert skin_cmd._active_skin() == "team/dark"


@pytest.mark.parametrize("refuse", [_refuse_package_managed, _refuse_pinned])
def test_set_creates_the_fork_a_fixed_config_already_names(refuse, monkeypatch, tmp_path, capsys):
    _skins()
    _activate("mono-custom")
    refuse(monkeypatch, tmp_path)
    if refuse is _refuse_pinned:
        (tmp_path / "pinned" / "config.yaml").write_text("display:\n  skin: mono-custom\n", encoding="utf-8")
        managed_scope.invalidate_managed_cache()

    assert _run(skin_command="set", key="ui_tool", value="#00FFFF", skin="mono") == 0

    assert capsys.readouterr().err == ""
    assert [p.name for p in _skins().iterdir()] == ["mono-custom.yaml"]
    assert yaml.safe_load((_skins() / "mono-custom.yaml").read_text(encoding="utf-8"))["colors"]["ui_tool"] == "#00FFFF"


def test_set_on_a_managed_install_never_makes_a_numbered_fork(monkeypatch, tmp_path, capsys):
    """The active fork exists already, whether before the command or made by another run meanwhile."""
    saved = _skins() / "default-custom.yaml"
    saved.write_text("name: default-custom\n", encoding="utf-8")
    _activate("default-custom")
    _refuse_package_managed(monkeypatch, tmp_path)

    assert _run(skin_command="set", key="ui_tool", value="#00FFFF", skin="default") == 1

    out = capsys.readouterr()
    assert out.err and "✓" not in out.out
    assert [p.name for p in _skins().iterdir()] == ["default-custom.yaml"]
    assert saved.read_text(encoding="utf-8") == "name: default-custom\n"


def test_set_on_a_managed_install_refuses_a_fork_its_config_does_not_name(monkeypatch, tmp_path, capsys):
    _skins()
    _activate("default")
    _refuse_package_managed(monkeypatch, tmp_path)

    assert _run(skin_command="set", key="ui_tool", value="#00FFFF", skin=None) == 1

    out = capsys.readouterr()
    assert out.err and "✓" not in out.out
    assert list(_skins().iterdir()) == []


def test_a_failed_write_leaves_no_empty_file_for_an_active_name(monkeypatch):
    """An empty active skin would be edited in place by the next run, without its palette."""
    _skins()
    _activate("default-custom")

    def _full(*_args, **_kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(utils, "atomic_yaml_write", _full)

    with pytest.raises(OSError, match="disk full"):
        skin_cmd._skin_set("ui_tool", "#00FFFF", "default")
    assert list(_skins().iterdir()) == []


def test_a_failed_write_keeps_the_active_file_another_run_filled_meanwhile(monkeypatch):
    _skins()
    _activate("default-custom")
    write = utils.atomic_yaml_write

    def _other_run_then_full(path, _data, **kwargs):
        write(path, {"name": "default-custom", "colors": {"ui_tool": "#010203"}}, **kwargs)
        raise OSError("disk full")
    monkeypatch.setattr(utils, "atomic_yaml_write", _other_run_then_full)

    with pytest.raises(OSError, match="disk full"):
        skin_cmd._skin_set("ui_tool", "#00FFFF", "default")
    saved = yaml.safe_load((_skins() / "default-custom.yaml").read_text(encoding="utf-8"))
    assert saved["colors"]["ui_tool"] == "#010203"


def test_set_rejects_non_hex():
    _activate("default")
    assert skin_cmd._skin_set("ui_tool", "teal", None) == 1


def test_set_persists_the_skin_durably():
    """The palette must reach disk before ``skin set`` returns.

    ``write_text`` truncates and writes without ever calling ``fsync``, so a
    power loss or container kill right after the command "succeeds" can leave
    ``<skin>.yaml`` zero-length.  That is not transient: ``_skin_set`` is a
    read-modify-write and ``safe_load("")`` returns ``None``, which its
    ``or {}`` turns into an empty palette — so the next tweak rewrites the
    file from that empty state and the rest of the palette is gone for good.
    The gateway's skin watcher repaints every live surface from this file
    within ~1s either way.
    """
    path = _skins() / "oasis.yaml"
    path.write_text(
        'name: oasis\ncolors:\n  background: "#08201f"\n  banner_title: "#f2dfb3"\n',
        encoding="utf-8",
    )
    _activate("oasis")

    synced = []
    real_fsync = os.fsync

    def _tracking_fsync(fd):
        synced.append(fd)
        return real_fsync(fd)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(os, "fsync", _tracking_fsync)
        assert skin_cmd._skin_set("ui_tool", "#00FFFF", None) == 0

    assert synced, "skin file written without fsync — a crash can leave it empty"

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert data["colors"]["ui_tool"] == "#00FFFF"
    assert data["colors"]["background"] == "#08201f"  # untouched — the whole point
    assert data["colors"]["banner_title"] == "#f2dfb3"
    assert [p.name for p in _skins().iterdir() if p.name.endswith(".tmp")] == []


@pytest.mark.require_symlinks
def test_set_preserves_a_symlinked_skin_file():
    """Guard on the conversion, not a behavior change.

    ``write_text`` wrote through a symlink; a naive ``os.replace`` would
    detach it.  ``atomic_replace`` resolves the link first (GitHub #16743),
    so a skin file symlinked out to a dotfiles repo must stay a symlink.
    """
    real_dir = _skins().parent / "dotfiles"
    real_dir.mkdir(parents=True, exist_ok=True)
    real = real_dir / "oasis.yaml"
    real.write_text(
        'name: oasis\ncolors:\n  background: "#08201f"\n', encoding="utf-8"
    )
    link = _skins() / "oasis.yaml"
    link.symlink_to(real)
    _activate("oasis")

    assert skin_cmd._skin_set("ui_tool", "#00FFFF", None) == 0

    assert link.is_symlink()
    data = yaml.safe_load(real.read_text(encoding="utf-8"))
    assert data["colors"]["ui_tool"] == "#00FFFF"
    assert data["colors"]["background"] == "#08201f"
