"""Host filesystem behaviour of the desktop-half pass.

The host pass treats a Windows junction as the link it is, as Electron's ``lstat`` does.

``Path.is_symlink()`` is False for a junction, and a junction needs no privilege to make on Windows,
so a check that only asks ``is_symlink()`` publishes whatever folder a junction points at. The
real-junction tests run on the Windows lane; the stubbed ones run the same contract on every host.
On macOS and Windows a ``Desktop/`` folder answers for ``desktop/``; that half must publish.
A link may spell an agent's home differently from the pass (letter case there, a ``\\\\?\\`` prefix on
Windows); it still leads into that home.
"""

import json
import os
from pathlib import Path

import pytest

from hermes_cli import desktop_plugin_halves as halves
from hermes_cli.desktop_plugin_halves import PACKAGE_MARKER, adopt_desktop_half, reconcile_desktop_halves_report
from hermes_cli.profiles_run_elsewhere import mark_profile_run_elsewhere


def _package(folder: Path) -> None:
    (folder / "desktop").mkdir(parents=True)
    (folder / "plugin.yaml").write_text("name: media\n", encoding="utf-8")
    (folder / "desktop" / "plugin.js").write_text("export default {}", encoding="utf-8")


def _junction(target: Path, link: Path) -> None:
    import _winapi

    _winapi.CreateJunction(str(target), str(link))


def _stub_junctions(monkeypatch, *paths: Path) -> None:
    """Report *paths* as junctions (a plain folder on this host), the reparse tag Windows would give."""
    wanted = {os.fspath(p) for p in paths}
    monkeypatch.setattr(halves, "is_junction", lambda p: os.fspath(p) in wanted)


def _secret_folder(tmp_path: Path) -> Path:
    secret = tmp_path / "secret"
    secret.mkdir()
    (secret / "token.txt").write_text("host secret", encoding="utf-8")
    return secret


@pytest.mark.platforms("windows")
def test_a_junction_inside_an_installed_desktop_folder_is_not_published(tmp_path):
    root, app_root = tmp_path / "hermes", tmp_path / "hermes" / "desktop-plugins"
    package = root / "plugins" / "media"
    _package(package)
    _junction(_secret_folder(tmp_path), package / "desktop" / "assets")

    report = reconcile_desktop_halves_report(root, app_root)
    assert report["touched"] == []
    assert [entry["name"] for entry in report["refused"]] == ["media"]
    assert not (app_root / "media").exists()


@pytest.mark.platforms("windows")
def test_a_dev_checkout_junctioned_into_plugins_is_published_as_linked(tmp_path):
    """Junctions are how a checkout is linked in on Windows without Developer Mode. Electron's lstat
    calls the folder a link and stamps ``linked``; the host must agree, or each writer re-copies
    the other's half on every pass."""
    root, app_root = tmp_path / "hermes", tmp_path / "hermes" / "desktop-plugins"
    checkout = tmp_path / "src" / "media"
    _package(checkout)
    (root / "plugins").mkdir(parents=True)
    _junction(checkout, root / "plugins" / "media")

    assert reconcile_desktop_halves_report(root, app_root) == {"touched": [str(app_root / "media")], "refused": []}
    marker = json.loads((app_root / "media" / PACKAGE_MARKER).read_text(encoding="utf-8"))
    assert marker["linked"] is True


@pytest.mark.platforms("windows")
def test_pruning_a_junctioned_copy_removes_the_junction_not_the_folder_it_points_at(tmp_path):
    """An old copy that kept a link to a checkout, its marker inside the checkout: once the package is
    gone only the junction goes. ``shutil.rmtree`` refuses a junction, so it used to stay forever."""
    root, app_root = tmp_path / "hermes", tmp_path / "hermes" / "desktop-plugins"
    checkout = tmp_path / "src" / "media"
    checkout.mkdir(parents=True)
    (checkout / "plugin.js").write_text("export default {}", encoding="utf-8")
    marker = {"package": "media", "source": str(tmp_path / "gone" / "desktop"), "sourceMtimeMs": 1}
    (checkout / PACKAGE_MARKER).write_text(json.dumps(marker), encoding="utf-8")
    app_root.mkdir(parents=True)
    _junction(checkout, app_root / "media")

    assert reconcile_desktop_halves_report(root, app_root)["touched"] == [str(app_root / "media")]
    assert not os.path.lexists(app_root / "media")
    assert (checkout / "plugin.js").read_text(encoding="utf-8") == "export default {}"


@pytest.mark.parametrize("junction", ["desktop", "desktop/assets"])
def test_a_folder_the_host_reports_as_a_junction_is_refused_like_a_link(tmp_path, monkeypatch, junction):
    root, app_root = tmp_path / "hermes", tmp_path / "hermes" / "desktop-plugins"
    package = root / "plugins" / "media"
    _package(package)
    (package / "desktop" / "assets").mkdir()
    _stub_junctions(monkeypatch, package / junction)

    report = reconcile_desktop_halves_report(root, app_root)
    assert [entry["name"] for entry in report["refused"]] == ["media"]
    assert "link (desktop" in report["refused"][0]["reason"]
    assert not (app_root / "media").exists()


def test_a_package_folder_the_host_reports_as_a_junction_is_a_linked_checkout(tmp_path, monkeypatch):
    root, app_root = tmp_path / "hermes", tmp_path / "hermes" / "desktop-plugins"
    package = root / "plugins" / "media"
    _package(package)
    _stub_junctions(monkeypatch, package)

    assert reconcile_desktop_halves_report(root, app_root)["touched"] == [str(app_root / "media")]
    marker = json.loads((app_root / "media" / PACKAGE_MARKER).read_text(encoding="utf-8"))
    assert marker["linked"] is True


def test_a_plain_folder_the_host_reports_as_a_junction_at_the_target_is_left_alone(tmp_path, monkeypatch):
    """A junction at ``<app_root>/<name>`` with no marker is the user's own linked plugin: the pass
    neither publishes over it nor deletes it, as it does for a symlink."""
    root, app_root = tmp_path / "hermes", tmp_path / "hermes" / "desktop-plugins"
    _package(root / "plugins" / "media")
    (app_root / "media").mkdir(parents=True)
    (app_root / "media" / "mine.txt").write_text("mine", encoding="utf-8")
    _stub_junctions(monkeypatch, app_root / "media")

    assert reconcile_desktop_halves_report(root, app_root) == {"touched": [], "refused": []}
    assert (app_root / "media" / "mine.txt").read_text(encoding="utf-8") == "mine"


@pytest.mark.platforms("macos", "windows")
def test_a_desktop_folder_spelled_with_a_capital_publishes_on_a_case_insensitive_volume(tmp_path):
    root, app_root = tmp_path / "hermes", tmp_path / "hermes" / "desktop-plugins"
    package = root / "plugins" / "media"
    (package / "Desktop").mkdir(parents=True)
    (package / "Desktop" / "plugin.js").write_text("export default {}", encoding="utf-8")
    if not (package / "desktop" / "plugin.js").is_file():
        pytest.skip("this temporary folder is on a case-sensitive volume")

    assert reconcile_desktop_halves_report(root, app_root) == {"touched": [str(app_root / "media")], "refused": []}
    assert (app_root / "media" / "plugin.js").read_text(encoding="utf-8") == "export default {}"


def _assert_marker_stops_the_copy(root: Path, app_root: Path, entry: Path) -> None:
    """The default agent's ``media`` package is copied while ``work`` runs here. Once a plugin runs ``work``
    elsewhere, the copy stays as it was, no new one is made, and an explicit pick is refused."""
    copy = app_root / "media" / "plugin.js"
    assert reconcile_desktop_halves_report(root, app_root) == {"touched": [str(app_root / "media")], "refused": []}
    before = copy.read_text(encoding="utf-8")

    mark_profile_run_elsewhere("work", "sandbox-plugin", root=root)
    entry.write_text("export default { v: 2 }", encoding="utf-8")
    assert reconcile_desktop_halves_report(root, app_root) == {"touched": [], "refused": []}
    assert copy.read_text(encoding="utf-8") == before

    halves.shutil.rmtree(app_root / "media")
    assert reconcile_desktop_halves_report(root, app_root) == {"touched": [], "refused": []}
    with pytest.raises(ValueError, match="runs elsewhere"):
        adopt_desktop_half(root, app_root, "default", "media")


@pytest.mark.platforms("macos", "windows")
def test_a_link_in_another_letter_case_still_leads_into_the_agent_that_runs_elsewhere(tmp_path):
    root = tmp_path / "hermes"
    package = root / "profiles" / "work" / "plugins" / "media"
    _package(package)
    spelled = root / "profiles" / "Work" / "plugins" / "media"
    if not spelled.is_dir():
        pytest.skip("this temporary folder is on a case-sensitive volume")
    (root / "plugins").mkdir()
    link = root / "plugins" / "media"
    if os.name == "nt":
        _junction(spelled, link)
    else:
        link.symlink_to(spelled, target_is_directory=True)

    _assert_marker_stops_the_copy(root, root / "desktop-plugins", package / "desktop" / "plugin.js")


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("prefix", ["", "\\\\?\\"])
def test_a_junction_through_an_agent_that_runs_elsewhere_is_recognized(tmp_path, prefix):
    """``os.readlink`` gives a junction's target with a ``\\\\?\\`` prefix, so the second link of the chain is
    met under another spelling of the home than the pass uses, whichever of the two the root has."""
    root, checkout = tmp_path / "hermes", tmp_path / "src" / "media"
    _package(checkout)
    through = root / "profiles" / "work" / "plugins" / "media"
    through.parent.mkdir(parents=True)
    (root / "plugins").mkdir()
    _junction(checkout, through)
    _junction(through, root / "plugins" / "media")

    root = Path(f"{prefix}{root}")
    _assert_marker_stops_the_copy(root, root / "desktop-plugins", checkout / "desktop" / "plugin.js")


def test_a_filesystem_without_file_ids_falls_back_to_paths(tmp_path, monkeypatch):
    """Every folder there has the id zero: that makes no folder an agent's home, and paths still tell."""
    root, checkout = tmp_path / "hermes", tmp_path / "src" / "dev"
    _package(checkout)
    _package(root / "profiles" / "work" / "plugins" / "media")
    (root / "plugins").mkdir()
    (root / "plugins" / "dev").symlink_to(checkout, target_is_directory=True)
    (root / "plugins" / "media").symlink_to(root / "profiles" / "work" / "plugins" / "media", target_is_directory=True)
    mark_profile_run_elsewhere("work", "sandbox-plugin", root=root)
    real = os.lstat

    def lstat(path, **kwargs):
        st = real(path, **kwargs)
        return os.stat_result((st[0], 0, *st[2:]))

    monkeypatch.setattr(halves.os, "lstat", lstat)
    app_root = root / "desktop-plugins"
    assert reconcile_desktop_halves_report(root, app_root) == {"touched": [str(app_root / "dev")], "refused": []}
