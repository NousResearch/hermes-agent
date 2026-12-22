"""``pm.plugin_declarations`` scans site-packages metadata once per process, not once per plugin."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from pm import plugin_declarations


def _make_dist_info(site_dir: Path, name: str, version: str) -> None:
    dist_info = site_dir / f"{name.replace('-', '_')}-{version}.dist-info"
    dist_info.mkdir(parents=True, exist_ok=True)
    (dist_info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
        encoding="utf-8",
    )


@pytest.fixture(autouse=True)
def fresh_scan_cache():
    plugin_declarations._scan_site_distributions.cache_clear()
    yield
    plugin_declarations._scan_site_distributions.cache_clear()


@pytest.fixture
def scan_counter(monkeypatch):
    calls = []
    real = plugin_declarations._site_versions

    def counting(search_paths):
        calls.append(list(search_paths))
        return real(search_paths)

    monkeypatch.setattr(plugin_declarations, "_site_versions", counting)
    return calls


def test_repeated_reads_scan_metadata_once(tmp_path, scan_counter):
    _make_dist_info(tmp_path, "alpha", "1.0.0")
    _make_dist_info(tmp_path, "beta-pkg", "2.1.0")

    first = plugin_declarations._read_site_packages_distributions(tmp_path)
    for _ in range(20):
        assert plugin_declarations._read_site_packages_distributions(tmp_path) == first

    assert first == {"alpha": frozenset({"1.0.0"}), "beta-pkg": frozenset({"2.1.0"})}
    assert len(scan_counter) == 1


def test_cached_result_matches_an_uncached_scan(tmp_path):
    _make_dist_info(tmp_path, "alpha", "1.0.0")
    _make_dist_info(tmp_path, "gamma", "3.0.0")

    cached = plugin_declarations._read_site_packages_distributions(tmp_path)
    stamp = (plugin_declarations._search_path_stamp(str(tmp_path)),)
    uncached = plugin_declarations._scan_site_distributions.__wrapped__(stamp)

    assert cached == uncached
    assert plugin_declarations._read_site_packages_distributions(tmp_path) == uncached


def test_install_remove_and_upgrade_invalidate_the_cache(tmp_path, scan_counter):
    _make_dist_info(tmp_path, "alpha", "1.0.0")
    assert plugin_declarations._read_site_packages_distributions(tmp_path) == {"alpha": frozenset({"1.0.0"})}

    _make_dist_info(tmp_path, "beta", "2.0.0")
    assert plugin_declarations._read_site_packages_distributions(tmp_path) == {
        "alpha": frozenset({"1.0.0"}),
        "beta": frozenset({"2.0.0"}),
    }

    shutil.rmtree(tmp_path / "beta-2.0.0.dist-info")
    assert plugin_declarations._read_site_packages_distributions(tmp_path) == {"alpha": frozenset({"1.0.0"})}

    shutil.rmtree(tmp_path / "alpha-1.0.0.dist-info")
    _make_dist_info(tmp_path, "alpha", "1.1.0")
    assert plugin_declarations._read_site_packages_distributions(tmp_path) == {"alpha": frozenset({"1.1.0"})}

    assert len(scan_counter) == 4


def test_callers_cannot_mutate_the_cached_result(tmp_path):
    _make_dist_info(tmp_path, "alpha", "1.0.0")

    first = plugin_declarations._read_site_packages_distributions(tmp_path)
    first["injected"] = frozenset({"9.9.9"})
    first.pop("alpha")

    assert plugin_declarations._read_site_packages_distributions(tmp_path) == {"alpha": frozenset({"1.0.0"})}


def test_missing_site_dir_still_reads_as_none(tmp_path):
    assert plugin_declarations._read_site_packages_distributions(tmp_path / "missing") is None
