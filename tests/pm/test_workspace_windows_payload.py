"""Windows payload snapshots should not pay CopyFile2 overhead for each file."""

import os

import pytest

from pm import workspace


@pytest.mark.platforms("windows")
def test_sealed_core_snapshot_avoids_copyfile2(tmp_path, monkeypatch):
    import _winapi

    if not hasattr(_winapi, "CopyFile2"):
        pytest.skip("interpreter does not use CopyFile2")

    source = tmp_path / "core"
    destination = tmp_path / "snapshot"
    destination.mkdir()
    (source / "pkg").mkdir(parents=True)
    (tmp_path / "manifest.json").write_text('{"repo":"core"}', encoding="utf-8")
    (source / "pyproject.toml").write_text(
        '[tool.setuptools.packages.find]\ninclude = ["pkg"]\n', encoding="utf-8",
    )
    data = source / "pkg" / "data.bin"
    data.write_bytes(b"\x00\xff\r\n")
    os.utime(data, (1600000000, 1600000000))

    def unexpected_copy(src, dst, flags):
        pytest.fail(f"CopyFile2 used for sealed input: {src}")

    monkeypatch.setattr(_winapi, "CopyFile2", unexpected_copy)
    workspace._copy_core_inputs(source, destination)
    for original in (data, source / "pyproject.toml"):
        copied = destination / original.relative_to(source)
        assert copied.read_bytes() == original.read_bytes()
        assert copied.stat().st_mtime_ns == original.stat().st_mtime_ns
