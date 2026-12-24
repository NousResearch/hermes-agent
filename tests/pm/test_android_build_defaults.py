"""Android/Termux source builds export the interpreter's Android API level."""
from __future__ import annotations

from pathlib import Path
import sys
import types

import pytest


def _host(monkeypatch, platform: str) -> None:
    from pm import build_compilers

    monkeypatch.setattr(build_compilers, "sys", types.SimpleNamespace(platform=platform))


def test_recorded_android_api_level_is_exported(tmp_path, monkeypatch):
    from pm import build_compilers

    _host(monkeypatch, "linux")
    monkeypatch.setattr(build_compilers, "_recorded_toolchain", lambda python: {"ANDROID_API_LEVEL": "24"})
    assert build_compilers.pinned_build_defaults(tmp_path / "python", {}) == {"ANDROID_API_LEVEL": "24"}

    # Termux's CPython reports the sysconfig value as an int.
    monkeypatch.setattr(build_compilers, "_recorded_toolchain", lambda python: {"ANDROID_API_LEVEL": 24})
    assert build_compilers.pinned_build_defaults(tmp_path / "python", {}) == {"ANDROID_API_LEVEL": "24"}


def test_android_interpreter_without_a_recorded_level_still_exports_api_24(tmp_path, monkeypatch):
    from pm import build_compilers

    _host(monkeypatch, "android")
    monkeypatch.setattr(build_compilers, "_recorded_toolchain", lambda python: {})

    assert build_compilers.pinned_build_defaults(tmp_path / "python", {}) == {"ANDROID_API_LEVEL": "24"}


def test_other_hosts_keep_their_build_environment(tmp_path, monkeypatch):
    from pm import build_compilers

    _host(monkeypatch, "linux")
    monkeypatch.setattr(build_compilers, "_recorded_toolchain", lambda python: {})
    assert build_compilers.pinned_build_defaults(tmp_path / "python", {}) == {}

    _host(monkeypatch, "darwin")
    monkeypatch.setattr(build_compilers, "_recorded_toolchain",
                        lambda python: pytest.fail("darwin must not query the interpreter"))
    assert build_compilers.pinned_build_defaults(tmp_path / "python", {}) == {"AR": "/usr/bin/ar"}


def test_managed_environment_exports_android_api_level_and_keeps_explicit_value(tmp_path, monkeypatch):
    from pm import build_compilers
    from pm.environment import managed_environment

    _host(monkeypatch, "linux")
    monkeypatch.setattr(build_compilers, "_recorded_toolchain", lambda python: {"ANDROID_API_LEVEL": "24"})
    pinned = Path(sys.executable)
    monkeypatch.setattr("pm._uv._toolchain", lambda **kwargs: (tmp_path / "uv", pinned))

    default = managed_environment(tmp_path / "default", env={"PATH": ""}, cache=tmp_path).env
    assert default["ANDROID_API_LEVEL"] == "24"

    chosen = managed_environment(tmp_path / "chosen", env={"PATH": "", "ANDROID_API_LEVEL": "33"},
                                 cache=tmp_path).env
    assert chosen["ANDROID_API_LEVEL"] == "33"
