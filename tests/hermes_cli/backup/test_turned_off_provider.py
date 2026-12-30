"""``hermes backup`` and ``hermes import`` with a memory provider in ``plugins.disabled``: the provider stays
unloaded, so the files it keeps outside the Hermes home are left out, and the output says so and why."""

import json
import zipfile
from argparse import Namespace
from pathlib import Path

import pytest

_OUTSIDE = "_external/.memstore/peer.json"
_KINDS = ["user", "package", "module"]


@pytest.fixture
def home(tmp_path, monkeypatch) -> Path:
    """The user's home, holding a Hermes home and the outside file the provider declares."""
    import hermes_cli.backup as backup_mod

    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    (tmp_path / ".memstore").mkdir()
    (tmp_path / ".memstore" / "peer.json").write_text("mine", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(backup_mod, "_revive_gateway_after_import", lambda _home: None)
    return tmp_path


@pytest.fixture
def install(home, monkeypatch, install_memory_provider):
    """``install(kind)`` installs ``declaring``, which leaves ``~/provider-ran`` when it is loaded."""
    def _install(kind: str) -> None:
        site = home / "site"
        folder = install_memory_provider(home / ".hermes" if kind == "user" else site, ".memstore")
        init = folder / "__init__.py"
        init.write_text(init.read_text(encoding="utf-8") + '\n(Path.home() / "provider-ran").touch()\n', encoding="utf-8")
        if kind == "user":
            return
        folder.rename(site / "declaring_pkg")
        if kind == "module":
            (site / "declaring_pkg" / "__init__.py").rename(site / "declaring_mod.py")
        dist = site / "declaring-1.0.dist-info"
        dist.mkdir()
        (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: declaring\nVersion: 1.0\n", encoding="utf-8")
        target = "declaring_mod" if kind == "module" else "declaring_pkg"
        (dist / "entry_points.txt").write_text(
            f"[hermes_agent.memory_providers]\ndeclaring = {target}\n", encoding="utf-8")
        monkeypatch.syspath_prepend(str(site))

    return _install


def _config_text(*, selected="declaring", disabled=()) -> str:
    return json.dumps({"plugins": {"disabled": list(disabled)}, "memory": {"provider": selected}})


def _configure(home: Path, **config) -> None:
    (home / ".hermes" / "config.yaml").write_text(_config_text(**config), encoding="utf-8")


def _way_back(home: Path, kind: str) -> str:
    return ("plugins enable declaring`" if kind == "user"
            else f"by removing 'declaring' from plugins.disabled in {home / '.hermes' / 'config.yaml'}.")


def _backup(home: Path) -> tuple[bool, set[str]]:
    from hermes_cli.backup import run_backup

    complete = run_backup(Namespace(output=str(home / "out.zip")))
    with zipfile.ZipFile(home / "out.zip") as zf:
        return complete, set(zf.namelist())


def _import(home: Path, config: str):
    """Import an archive that holds ``config`` and the provider's outside file."""
    from hermes_cli.backup import run_import

    with zipfile.ZipFile(home / "in.zip", "w") as zf:
        zf.writestr("config.yaml", config)
        zf.writestr(_OUTSIDE, "archived")
    return run_import(Namespace(zipfile=str(home / "in.zip"), force=True))


@pytest.mark.parametrize("kind", _KINDS)
def test_a_backup_says_it_leaves_out_the_files_of_a_turned_off_provider(home, install, capsys, kind):
    install(kind)
    _configure(home, disabled=["declaring"])

    complete, names = _backup(home)

    out = capsys.readouterr().out
    assert "Not included: any files memory provider 'declaring' keeps outside" in out
    assert _way_back(home, kind) in out
    assert complete and "config.yaml" in names and _OUTSIDE not in names  # what Hermes can name is all there
    assert not (home / "provider-ran").exists()


@pytest.mark.parametrize("selected", ["declaring", ""])
def test_a_backup_does_not_mention_a_provider_that_is_on_or_not_selected(home, install, capsys, selected):
    """Control: a provider that is on has its files included; one that is not selected never had."""
    install("user")
    _configure(home, selected=selected, disabled=[] if selected else ["declaring"])

    complete, names = _backup(home)

    assert complete and (_OUTSIDE in names) is bool(selected)
    assert "Not included" not in capsys.readouterr().out


@pytest.mark.parametrize("kind", _KINDS)
def test_an_import_names_the_turned_off_provider_instead_of_asking_to_install_it(home, install, capsys, kind):
    install(kind)
    _configure(home, disabled=["declaring"])

    assert _import(home, _config_text(disabled=["declaring"])) == 1

    out = capsys.readouterr().out
    assert f"{_OUTSIDE}: no memory provider that is turned on declares this path, and 'declaring' is turned off" in out
    assert "install the provider" not in out
    assert _way_back(home, kind) in out
    assert (home / ".memstore" / "peer.json").read_text(encoding="utf-8") == "mine"
    assert not (home / "provider-ran").exists()


@pytest.mark.parametrize("kind", _KINDS)
def test_an_import_whose_configuration_turns_the_provider_on_restores_its_files_when_re_run(home, install, capsys, kind):
    """The archive was made while the provider was on, so the restored configuration no longer turns it off."""
    install(kind)
    _configure(home, disabled=["declaring"])

    assert _import(home, _config_text()) == 1
    out = capsys.readouterr().out
    assert "Memory provider 'declaring' is no longer turned off in the restored configuration" in out
    assert "plugins.disabled lists it" not in out
    assert not (home / "provider-ran").exists()

    assert _import(home, _config_text()) is None
    assert (home / ".memstore" / "peer.json").read_text(encoding="utf-8") == "archived"


def test_an_import_with_no_turned_off_provider_still_asks_to_install_it(home, capsys):
    """Control: an entry in ``plugins.disabled`` alone does not make a provider an installed one."""
    _configure(home, disabled=["declaring"])

    assert _import(home, _config_text(disabled=["declaring"])) == 1

    out = capsys.readouterr().out
    assert "no installed memory provider declares this path; install the provider, then re-run the import" in out
    assert "turned off" not in out
