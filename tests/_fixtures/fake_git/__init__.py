"""A real ``.exe`` probe stub whose grandchild holds the caller's captured stdout handle.

``subprocess.run(timeout=)`` kills only the direct child, then drains the pipes with **no** deadline;
a descendant holding the inherited stdout handle therefore hangs the caller forever (proven twice: the
version stamp in ``AIAgent.__init__``, which stalled every kanban worker before its first turn, and the
same-shape child harness). The stub here reproduces that shape so a test can assert the bounded call
returns and the unbounded one does not.

The stub is compiled to ``<name>.exe`` with the .NET Framework C# compiler that ships with Windows:
a ``.bat``/``.cmd`` is invisible to ``CreateProcess`` (Python's ``Popen`` refuses it, and ``shell=True``
would put ``cmd.exe`` between us and the child), so it cannot stand in for ``git`` here.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

__all__ = ["install_stub", "prepend_path", "stub_available"]

_SOURCE = Path(__file__).with_name("_stub.cs")
_CACHE: dict[str, Path] = {}


def _csc() -> Path | None:
    windir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Microsoft.NET"
    return next((c for c in sorted(windir.glob("Framework*/v4.*/csc.exe"), reverse=True)), None)


def stub_available() -> bool:
    return _csc() is not None


def install_stub(directory: Path, name: str = "git") -> Path:
    """Compile the stub as ``<directory>/<name>.exe`` and return the path (cached per name + source)."""
    key = f"{directory}:{name}:{hashlib.sha256(_SOURCE.read_bytes()).hexdigest()}"
    cached = _CACHE.get(key)
    if cached is not None and cached.exists():
        return cached
    csc = _csc()
    if csc is None:
        raise RuntimeError("no .NET Framework C# compiler on this host: cannot build the fake probe")
    directory.mkdir(parents=True, exist_ok=True)
    exe = directory / f"{name}.exe"
    built = subprocess.run(
        [str(csc), "/nologo", "/target:exe", "/platform:anycpu", f"/out:{exe}", str(_SOURCE)],
        capture_output=True, text=True, timeout=180, check=False,
    )
    if built.returncode != 0 or not exe.exists():
        raise RuntimeError(f"csc failed ({built.returncode}): {built.stdout}{built.stderr}")
    _CACHE[key] = exe
    return exe


def prepend_path(monkeypatch, directory: Path) -> None:
    """Put *directory* first on PATH so ``shutil.which``/``CreateProcess`` resolve the stub."""
    monkeypatch.setenv("PATH", f"{directory}{os.pathsep}{os.environ.get('PATH', '')}")
