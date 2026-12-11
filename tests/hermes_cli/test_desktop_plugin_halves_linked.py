"""A dev checkout linked into ``plugins/`` with its ``plugin.js`` at the root publishes a real copy.

The host pass shares ``<root>/desktop-plugins`` with native Desktop, whose earlier copy of such a
checkout kept the link itself (marker written into the checkout). Neither writer may stamp a folder
reached through a link, and the prune drops that leftover link once the package link is gone.
"""

import json
import shutil
from pathlib import Path

import pytest

from hermes_cli.desktop_plugin_halves import PACKAGE_MARKER, reconcile_desktop_halves

pytestmark = pytest.mark.platforms("posix")


def _checkout(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    root = tmp_path / "hermes"
    checkout = tmp_path / "src" / "radar"
    checkout.mkdir(parents=True)
    (checkout / "plugin.yaml").write_text("name: radar\n", encoding="utf-8")
    (checkout / "plugin.js").write_text("root entry", encoding="utf-8")
    (root / "plugins").mkdir(parents=True)
    link = root / "plugins" / "radar"
    link.symlink_to(checkout, target_is_directory=True)
    return root, root / "desktop-plugins", checkout, link


def test_a_linked_root_layout_checkout_publishes_a_copy_and_leaves_with_its_link(tmp_path):
    root, app_root, checkout, link = _checkout(tmp_path)
    target = app_root / "radar"

    assert reconcile_desktop_halves(root, app_root) == [str(target)]
    assert not target.is_symlink()
    assert (target / "plugin.js").read_text(encoding="utf-8") == "root entry"
    marker = json.loads((target / PACKAGE_MARKER).read_text(encoding="utf-8"))
    assert (marker["package"], marker["source"], marker["linked"]) == ("radar", str(link), True)
    assert not (checkout / PACKAGE_MARKER).exists()
    assert reconcile_desktop_halves(root, app_root) == []

    link.unlink()
    assert reconcile_desktop_halves(root, app_root) == [str(target)]
    assert not target.exists()
    assert sorted(p.name for p in checkout.iterdir()) == ["plugin.js", "plugin.yaml"]


def test_a_copy_that_kept_the_checkout_link_is_replaced_then_pruned_without_touching_the_checkout(tmp_path):
    root, app_root, checkout, link = _checkout(tmp_path)
    target = app_root / "radar"
    ghost = {"linked": True, "package": "radar", "source": str(link), "sourceMtimeMs": 9e15}
    (checkout / PACKAGE_MARKER).write_text(json.dumps(ghost), encoding="utf-8")
    app_root.mkdir()
    target.symlink_to(checkout, target_is_directory=True)

    assert reconcile_desktop_halves(root, app_root) == [str(target)]
    assert not target.is_symlink()
    assert (target / "plugin.js").read_text(encoding="utf-8") == "root entry"

    shutil.rmtree(target)
    target.symlink_to(checkout, target_is_directory=True)
    link.unlink()
    assert reconcile_desktop_halves(root, app_root) == [str(target)]
    assert not target.is_symlink() and not target.exists()
    assert (checkout / "plugin.js").read_text(encoding="utf-8") == "root entry"


def test_a_plugin_the_user_linked_into_the_app_root_is_never_stamped(tmp_path):
    root = tmp_path / "hermes"
    own = tmp_path / "src" / "pkg"
    own.mkdir(parents=True)
    (own / "plugin.js").write_text("same", encoding="utf-8")
    half = root / "plugins" / "pkg" / "desktop"
    half.mkdir(parents=True)
    (half / "plugin.js").write_text("same", encoding="utf-8")
    app_root = root / "desktop-plugins"
    app_root.mkdir()
    (app_root / "pkg").symlink_to(own, target_is_directory=True)

    assert reconcile_desktop_halves(root, app_root) == []
    assert not (own / PACKAGE_MARKER).exists()
    assert (app_root / "pkg").is_symlink()


def test_a_linked_checkout_that_repoints_plugin_js_at_another_build_is_recopied(tmp_path):
    root = tmp_path / "hermes"
    checkout = tmp_path / "src" / "media"
    (checkout / "builds").mkdir(parents=True)
    (checkout / "desktop").mkdir()
    (checkout / "plugin.yaml").write_text("name: media\n", encoding="utf-8")
    for build in ("a", "b"):
        (checkout / "builds" / f"{build}.js").write_text(f'export default "{build}"', encoding="utf-8")
    entry = checkout / "desktop" / "plugin.js"
    entry.symlink_to(checkout / "builds" / "a.js")
    (root / "plugins").mkdir(parents=True)
    (root / "plugins" / "media").symlink_to(checkout, target_is_directory=True)
    app_root = root / "desktop-plugins"
    reconcile_desktop_halves(root, app_root)
    assert reconcile_desktop_halves(root, app_root) == []

    entry.unlink()
    entry.symlink_to(checkout / "builds" / "b.js")

    assert reconcile_desktop_halves(root, app_root) == [str(app_root / "media")]
    assert (app_root / "media" / "plugin.js").read_text(encoding="utf-8") == 'export default "b"'


def test_a_linked_checkout_with_a_relative_folder_link_is_not_recopied_when_nothing_changed(tmp_path):
    # The copy keeps ``alias -> assets`` verbatim, so the two links resolve to corresponding folders.
    root = tmp_path / "hermes"
    checkout = tmp_path / "src" / "media"
    (checkout / "desktop" / "assets").mkdir(parents=True)
    (checkout / "plugin.yaml").write_text("name: media\n", encoding="utf-8")
    (checkout / "desktop" / "plugin.js").write_text("export default {}", encoding="utf-8")
    (checkout / "desktop" / "assets" / "app.css").write_text("body{}", encoding="utf-8")
    (checkout / "desktop" / "alias").symlink_to("assets", target_is_directory=True)
    (root / "plugins").mkdir(parents=True)
    (root / "plugins" / "media").symlink_to(checkout, target_is_directory=True)
    app_root = root / "desktop-plugins"
    assert reconcile_desktop_halves(root, app_root) == [str(app_root / "media")]

    assert reconcile_desktop_halves(root, app_root) == []


@pytest.mark.parametrize("link_text", ["missing.js", "lnk"], ids=["dangling", "looping"])
def test_a_linked_checkout_whose_unresolvable_link_did_not_change_is_kept(tmp_path, link_text):
    root = tmp_path / "hermes"
    checkout = tmp_path / "src" / "media"
    (checkout / "desktop").mkdir(parents=True)
    (checkout / "plugin.yaml").write_text("name: media\n", encoding="utf-8")
    (checkout / "desktop" / "plugin.js").write_text("export default {}", encoding="utf-8")
    (checkout / "desktop" / "lnk").symlink_to(link_text)
    (root / "plugins").mkdir(parents=True)
    (root / "plugins" / "media").symlink_to(checkout, target_is_directory=True)
    app_root = root / "desktop-plugins"
    assert reconcile_desktop_halves(root, app_root) == [str(app_root / "media")]

    assert reconcile_desktop_halves(root, app_root) == []
