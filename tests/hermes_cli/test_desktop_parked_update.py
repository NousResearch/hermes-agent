"""An update leaves a running Desktop alone and installs the rebuilt app once it has quit."""
import json
import os
import shutil
import subprocess

import pytest

from hermes_cli import desktop_parked_update, main_desktop
from tests.hermes_cli.test_source_build import copy_freshness_scripts, stamp_product, use_host_node_as_pm_node
from tests.waiting import wait_until

pytestmark = pytest.mark.platforms("linux")


@pytest.fixture
def desktop_dir(tmp_path, monkeypatch):
    use_host_node_as_pm_node(monkeypatch)
    monkeypatch.setattr("hermes_cli._subprocess_compat.popen_detached", lambda *a, **k: None)
    root = tmp_path / "repo"
    desktop = root / "apps" / "desktop"
    (desktop / "src").mkdir(parents=True)
    (desktop / "src" / "main.ts").write_text("export {}\n", encoding="utf-8")
    copy_freshness_scripts(root)
    _pack(root, desktop / "release", "OLD")
    return desktop


def _pack(root, base, tag):
    resources = base / "linux-unpacked" / "resources"
    dist = resources / "app.asar.unpacked" / "dist"
    dist.mkdir(parents=True)
    (dist / "index.html").write_text(tag, encoding="utf-8")
    shutil.copy2("/bin/sleep", base / "linux-unpacked" / "hermes")  # a real program living in the build tree
    (resources / "install-stamp.json").write_text(json.dumps({"commit": tag}), encoding="utf-8")
    stamp_product(root, "desktop", dist)


def _installed(desktop_dir):
    stamp = desktop_dir / "release" / "linux-unpacked" / "resources" / "install-stamp.json"
    return json.loads(stamp.read_text(encoding="utf-8-sig"))["commit"]


@pytest.fixture
def parked_under_running_desktop(desktop_dir):
    app = subprocess.Popen([str(desktop_dir / "release" / "linux-unpacked" / "hermes"), "120"])
    try:
        wait_until(lambda: os.readlink(f"/proc/{app.pid}/exe").endswith("/hermes"), timeout=10)
        staging = main_desktop._desktop_staging_dir(desktop_dir)
        _pack(desktop_dir.parents[1], staging, "NEW")
        main_desktop._promote_staged_desktop_app(desktop_dir, staging)
        yield app
    finally:
        app.kill()
        app.wait()


def test_running_desktop_is_left_alone_and_updated_after_it_quits(desktop_dir, parked_under_running_desktop):
    app = parked_under_running_desktop
    assert desktop_parked_update._install_after_quit(desktop_dir) == desktop_parked_update._RETRY
    assert app.poll() is None, "the update stopped the running Desktop"
    assert _installed(desktop_dir) == "OLD"

    app.terminate()
    app.wait()
    assert desktop_parked_update._install_after_quit(desktop_dir) == 0
    assert _installed(desktop_dir) == "NEW"
    assert not desktop_parked_update.parked_dir(desktop_dir).exists()


def test_parked_build_is_not_installed_when_the_checkout_moved_on(desktop_dir, parked_under_running_desktop):
    (desktop_dir / "src" / "main.ts").write_text("export const other = 1\n", encoding="utf-8")
    parked_under_running_desktop.terminate()
    parked_under_running_desktop.wait()
    assert desktop_parked_update._install_after_quit(desktop_dir) == 1
    assert _installed(desktop_dir) == "OLD"
