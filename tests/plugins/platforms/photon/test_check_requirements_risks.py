"""check_requirements() names the missing dependency; an empty node_modules does not count as installed."""
from __future__ import annotations

import logging
from pathlib import Path

import pytest

from plugins.platforms.photon import adapter as adapter_mod
from plugins.platforms.photon import sidecar_paths


def test_fix_logs_warning_when_httpx_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """When httpx is not installed, check_requirements() must log a warning
    that names the missing package so the operator knows what to install."""
    monkeypatch.setattr(adapter_mod, "HTTPX_AVAILABLE", False)
    monkeypatch.setattr(sidecar_paths, "_SIDECAR_DIR", tmp_path)
    (tmp_path / "node_modules").mkdir()

    with caplog.at_level(logging.WARNING, logger="plugins.platforms.photon.adapter"):
        result = adapter_mod.check_requirements()

    assert result is False
    messages = [r.message for r in caplog.records]
    assert any("httpx" in m for m in messages), (
        f"Expected a warning mentioning 'httpx', got: {messages}"
    )


def test_sidecar_deps_installed_false_on_empty_node_modules(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(sidecar_paths, "_SIDECAR_DIR", tmp_path)
    (tmp_path / "node_modules").mkdir()  # empty — spectrum-ts absent
    assert adapter_mod.sidecar_deps_installed() is False
