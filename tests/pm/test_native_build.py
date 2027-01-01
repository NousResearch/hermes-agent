"""Source builds on Windows ARM64 get their compiler environment from the provider."""
from __future__ import annotations

from pathlib import Path

import pytest

from pm import native_build


def _toolchain_lookalike(root: Path) -> dict[str, str]:
    """An ambient environment whose ARM64 toolchain is files on disk, not a usable install."""
    openssl = root / "openssl"
    for rel in ("include/openssl/ssl.h", "lib/libcrypto.lib", "lib/libssl.lib"):
        (openssl / rel).parent.mkdir(parents=True, exist_ok=True)
        (openssl / rel).write_text("x", encoding="utf-8")
    bin_dir = root / "bin"
    bin_dir.mkdir()
    for tool in ("cl.exe", "rustc.exe", "rustc", "clang.exe", "link.exe"):
        (bin_dir / tool).write_text("exit 1\n", encoding="utf-8")
    return {
        "VSCMD_ARG_HOST_ARCH": "arm64",
        "VSCMD_ARG_TGT_ARCH": "arm64",
        "INCLUDE": str(root / "inc"),
        "LIB": str(root / "lib"),
        "OPENSSL_DIR": str(openssl),
        "OPENSSL_STATIC": "1",
        "CC_AARCH64_PC_WINDOWS_MSVC": str(bin_dir / "clang.exe"),
        "CARGO_TARGET_AARCH64_PC_WINDOWS_MSVC_LINKER": str(bin_dir / "link.exe"),
        "PATH": str(bin_dir),
    }


def test_arm64_source_build_runs_the_provider_even_when_tools_look_present(tmp_path, monkeypatch):
    # The provider validates the Rust host triple and pins CARGO_HOME/RUSTUP_HOME;
    # files on PATH prove neither, so an install or update must still run it.
    source = tmp_path / "src"
    (source / native_build._PROVIDER).parent.mkdir(parents=True)
    (source / native_build._PROVIDER).write_text("# provider\n", encoding="utf-8")
    for key in ("CARGO_HOME", "RUSTUP_HOME", "RUSTUP_TOOLCHAIN"):
        monkeypatch.delenv(key, raising=False)
    for key, value in _toolchain_lookalike(tmp_path / "ambient").items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr("pm.store.current_target", lambda: "win32-arm64")
    calls = []

    def provider(*, source, state, env):
        calls.append(source)
        return {"PROVIDED_BY": "windows-deps.ps1"}

    monkeypatch.setattr(native_build, "prepare_windows_environment", provider)

    prepared = native_build.source_build_environment(source)

    assert calls == [source]
    assert prepared is not None and prepared["PROVIDED_BY"] == "windows-deps.ps1"


def _fake_provider(monkeypatch, payload: bytes | None) -> list[list[str]]:
    """A PowerShell that writes ``payload`` to the -EnvironmentFile path, or nothing if None."""
    monkeypatch.setattr(native_build.shutil, "which", lambda cmd, path=None: "powershell")
    calls = []

    def run(argv, *args, **kwargs):
        calls.append(argv)
        if payload is not None:
            Path(argv[argv.index("-EnvironmentFile") + 1]).write_bytes(payload)

    monkeypatch.setattr(native_build, "run_contained", run)
    return calls


def test_unparseable_environment_file_raises_the_controlled_error(tmp_path, monkeypatch):
    # A provider crash can leave '{bad' behind; a raw JSONDecodeError tells the
    # user nothing about the step that failed.
    calls = _fake_provider(monkeypatch, b"{bad")

    with pytest.raises(ValueError) as raised:
        native_build.prepare_windows_environment(
            source=tmp_path, state=tmp_path / "state", env={"PATH": "C:\\bin"},
        )

    assert calls
    assert type(raised.value) is ValueError
    assert str(raised.value) == "Windows build dependency provider returned an invalid environment"
    assert isinstance(raised.value.__cause__, ValueError)


def test_missing_environment_file_raises_the_controlled_error(tmp_path, monkeypatch):
    # The provider can exit without writing its output at all.
    _fake_provider(monkeypatch, None)

    with pytest.raises(ValueError, match="invalid environment") as raised:
        native_build.prepare_windows_environment(
            source=tmp_path, state=tmp_path / "state", env={"PATH": "C:\\bin"},
        )

    assert isinstance(raised.value.__cause__, FileNotFoundError)


def test_well_formed_build_environment_passes_through(tmp_path, monkeypatch):
    _fake_provider(monkeypatch, b'{"OPENSSL_DIR": "C:\\\\vcpkg\\\\openssl"}')

    prepared = native_build.prepare_windows_environment(
        source=tmp_path, state=tmp_path / "state", env={"PATH": "C:\\bin"},
    )

    assert prepared == {"OPENSSL_DIR": "C:\\vcpkg\\openssl"}
