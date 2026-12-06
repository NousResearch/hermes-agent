"""Source builds on Windows ARM64 get their compiler environment from the provider."""
from __future__ import annotations

from pathlib import Path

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
