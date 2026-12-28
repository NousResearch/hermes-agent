"""The older cua-driver for Linux held drags sits beside the main pin and arrives only when asked for."""

import sys

import pytest

import pm
import pm.paths
from pm.defaults import default_packages
from pm.lock import Facts, Lockfile
from pm.paths import lockfile_path
from pm.registry import get_package, source_install_packages
from pm.store import ALL_TARGETS, current_target, tree_digest
from tools.computer_use.cua_backend_driver import legacy_gesture_driver, resolve_cua_driver_cmd

NAME = "cua-driver-gestures"
pytestmark = pytest.mark.usefixtures("isolated_store")  # package selection reads the store layout


@pytest.mark.parametrize("target", ALL_TARGETS)
def test_no_install_or_bundle_carries_it_and_only_linux_can(target):
    from scripts.bundles.native import _bundle_package_names

    lock, package = Lockfile(lockfile_path()), get_package(NAME)
    assert NAME not in source_install_packages(lock.names())
    assert NAME not in default_packages(lock.names(), target=target, declined_names=frozenset())
    assert NAME not in _bundle_package_names(target)
    supported = target in ("linux-x64", "linux-arm64")
    assert (package.missing_reason(target) is None) == supported == bool(lock.artifacts(NAME, target))
    if supported:
        version = lock.version(NAME)
        assert version != lock.version("cua-driver")
        assert [row["url"] for row in lock.artifacts(NAME, target)] == package.fetch_urls(version, target)
        # `hermes pm update` must not walk it up to the driver it exists to sit beside.
        assert package.latest_versions(target, locked=version) == []


def _record(name):
    """An installed store entry for *name* at its real pin."""
    lock, package, target = Lockfile(lockfile_path()), get_package(name), current_target()
    root, version = pm.paths.store_root(), lock.version(name)
    entry = root / package.store_entry(version, target)
    binary = package.binary(entry, target)
    binary.parent.mkdir(parents=True)
    with open(sys.executable, "rb") as source:
        binary.write_bytes(source.read())
    binary.chmod(0o755)
    Facts(pm.paths.facts_path()).record(
        name, version, entry.name, package.env(entry, target), root, target=target,
        artifacts=[row["sha256"] for row in lock.artifacts(name, target)], digest=tree_digest(entry))
    return str(binary)


@pytest.mark.platforms("linux")
def test_resolver_returns_only_the_older_driver_and_leaves_the_main_one_selected(monkeypatch):
    monkeypatch.setenv("HERMES_DISABLE_LAZY_INSTALLS", "1")
    monkeypatch.delenv("HERMES_CUA_DRIVER_CMD", raising=False)
    main = _record("cua-driver")
    with pytest.raises(pm.InstallError, match="lazy installs are disabled"):
        legacy_gesture_driver()  # never the main driver as a stand-in

    older = _record(NAME)
    assert legacy_gesture_driver() == older != main
    assert resolve_cua_driver_cmd() == main
    path = pm.env_for("cua-driver", NAME, base_env={})["PATH"]
    assert older.rpartition("/")[0] not in path.split(":")
