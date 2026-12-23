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
