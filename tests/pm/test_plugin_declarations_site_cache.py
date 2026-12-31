"""``pm.plugin_declarations`` scans site-packages metadata once per change, not once per plugin."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from pm import plugin_declarations


def _write_metadata(site_dir: Path, info: str, name: str, version: str) -> None:
    (site_dir / info).mkdir(exist_ok=True)
    (site_dir / info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n", encoding="utf-8")


@pytest.fixture
def scans(monkeypatch):
    calls = []
    real = plugin_declarations._site_versions
    monkeypatch.setattr(plugin_declarations, "_site_versions", lambda paths: (calls.append(paths), real(paths))[1])
    return calls


def test_unchanged_site_is_scanned_once_and_every_change_is_seen(tmp_path, scans):
    def versions():
        """What each of 21 plugins is told; one caller's edits to its answer never reach the next."""
        answers = [plugin_declarations._read_site_packages_distributions(tmp_path) for _ in range(21)]
        assert all(answer == answers[0] for answer in answers)
        result = {name: set(found) for name, found in answers[0].items()}
        answers[0].clear()
        return result

    _write_metadata(tmp_path, "alpha-1.0.0.dist-info", "alpha", "1.0.0")
    assert versions() == {"alpha": {"1.0.0"}}
    _write_metadata(tmp_path, "beta-2.0.0.dist-info", "beta", "2.0.0")  # install
    assert versions() == {"alpha": {"1.0.0"}, "beta": {"2.0.0"}}
    shutil.rmtree(tmp_path / "beta-2.0.0.dist-info")  # removal
    assert versions() == {"alpha": {"1.0.0"}}
    (tmp_path / "alpha-1.0.0.dist-info").rename(tmp_path / "alpha-1.1.0.dist-info")  # upgrade
    _write_metadata(tmp_path, "alpha-1.1.0.dist-info", "alpha", "1.1.0")
    assert versions() == {"alpha": {"1.1.0"}}
    _write_metadata(tmp_path, "alpha-1.1.0.dist-info", "alpha", "1.1.0.post1")  # rewritten in place
    assert versions() == {"alpha": {"1.1.0.post1"}}
    assert len(scans) == 5


def test_a_failed_scan_is_retried_and_a_good_one_kept(tmp_path, scans, monkeypatch):
    _write_metadata(tmp_path, "alpha-1.0.0.dist-info", "alpha", "1.0.0")
    with monkeypatch.context() as patched:
        def fail(_paths):
            raise OSError("temporary read failure")

        patched.setattr(plugin_declarations, "_site_versions", fail)
        assert plugin_declarations._read_site_packages_distributions(tmp_path) is None
    with monkeypatch.context() as patched:  # importlib.metadata hides this one: alpha comes back without a name
        def denied(self, *_args, **_kwargs):
            raise PermissionError(13, "Permission denied", str(self))

        patched.setattr(Path, "read_text", denied)
        assert plugin_declarations._read_site_packages_distributions(tmp_path) == {}
    for _ in range(2):
        assert plugin_declarations._read_site_packages_distributions(tmp_path) == {"alpha": frozenset({"1.0.0"})}
    assert len(scans) == 2

@pytest.mark.parametrize("via_pth", [False, True])
def test_rolled_back_install_does_not_pollute_the_original_listing(tmp_path, monkeypatch, via_pth):
    import os

    site = tmp_path / "site"
    site.mkdir()
    root = site
    if via_pth:
        root = tmp_path / "dev"
        (site / "dev.pth").write_text(str(root) + "\n", encoding="utf-8")
    original = plugin_declarations._site_versions
    before = site.stat()

    def during_install(paths):
        root.mkdir(exist_ok=True)
        _write_metadata(root, "beta-2.dist-info", "beta", "2")
        try:
            yield from original(paths)
        finally:
            shutil.rmtree(root if via_pth else root / "beta-2.dist-info")
            os.utime(site, ns=(before.st_atime_ns, before.st_mtime_ns))

    with monkeypatch.context() as patch:
        patch.setattr(plugin_declarations, "_site_versions", during_install)
        plugin_declarations._read_site_packages_distributions(site)
    assert plugin_declarations._read_site_packages_distributions(site) == {}


def test_repeated_listing_error_is_not_a_cache_key(tmp_path, monkeypatch):
    _write_metadata(tmp_path, "beta-2.dist-info", "beta", "2")
    original = Path.iterdir

    def read_with_fault():
        def fail_once(path):
            if path == tmp_path:
                patch.setattr(Path, "iterdir", original)
                raise PermissionError("temporary listing failure")
            return original(path)

        with monkeypatch.context() as patch:
            patch.setattr(Path, "iterdir", fail_once)
            return plugin_declarations._read_site_packages_distributions(tmp_path)

    assert read_with_fault() == {"beta": {"2"}}
    shutil.rmtree(tmp_path / "beta-2.dist-info")
    assert read_with_fault() == {}


def test_transient_metadata_failure_recovers_in_one_scan(tmp_path, monkeypatch, scans):
    _write_metadata(tmp_path, "beta-2.dist-info", "beta", "2")
    original = Path.read_text

    def read(path, *args, **kwargs):
        if path == tmp_path / "beta-2.dist-info" / "METADATA":
            monkeypatch.setattr(Path, "read_text", original)
            raise PermissionError("transient")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    for _ in range(2):
        assert plugin_declarations._read_site_packages_distributions(tmp_path) == {"beta": {"2"}}
    assert len(scans) == 1
