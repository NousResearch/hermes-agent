"""SDK archives leave sys.path, and still count as loaded, when PM switches environments."""
import json
import os
import py_compile
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from pm import environments, environments_adopt

REPO = Path(environments.__file__).resolve().parents[1]


def _environment(root: Path, *, packed: str | None = None, loose: str | None = None) -> Path:
    site = environments.site_packages(root)
    site.mkdir(parents=True)
    (root / "pyvenv.cfg").write_text(
        f"version = {sys.version_info.major}.{sys.version_info.minor}.0\n", encoding="utf-8")
    for version, target in ((packed, "packed"), (loose, "loose")):
        if version is None:
            continue
        files = {
            "packed_sdk/__init__.py": f"VERSION = {version!r}\n",
            f"packed_sdk-{version}.dist-info/METADATA": f"Metadata-Version: 2.1\nName: packed-sdk\nVersion: {version}\n",
            f"packed_sdk-{version}.dist-info/RECORD": "packed_sdk/__init__.py,,\n",
        }
        if target == "packed":
            with zipfile.ZipFile(site / "packed_sdk.hpkg", "w") as archive:
                for name, text in files.items():
                    archive.writestr(name, text)
                source = root / "packed_sdk.py"
                source.write_text(files["packed_sdk/__init__.py"], encoding="utf-8")
                py_compile.compile(str(source), cfile=str(root / "packed_sdk.pyc"), doraise=True,
                                   invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH)
                archive.write(root / "packed_sdk.pyc", "packed_sdk/__init__.pyc")
            (site / "_hermes_hpkg.pth").write_text("packed_sdk.hpkg\n", encoding="utf-8")
        else:
            for name, text in files.items():
                (site / name).parent.mkdir(exist_ok=True)
                (site / name).write_text(text, encoding="utf-8")
    return root


def test_boot_onto_a_rebuilt_environment_drops_the_shipped_archives(tmp_path):
    shipped = _environment(tmp_path / "shipped", packed="1.0")
    rebuilt = _environment(tmp_path / "rebuilt")
    code = (
        "import json, site, sys\n"
        "from pathlib import Path\n"
        "from pm import environments\n"
        "site.addsitedir(sys.argv[1])\n"
        "assert any(p.endswith('.hpkg') for p in sys.path)\n"
        "sys.path.append('/elsewhere/user.hpkg')\n"
        "environments.payload_venv = lambda root: Path(sys.argv[2])\n"
        "environments._payload_manifest = lambda root: {}\n"
        "environments.activate_dependencies(Path(sys.argv[3]))\n"
        "print(json.dumps([p for p in sys.path if p.endswith('.hpkg')]))\n"
    )
    root = tmp_path / "root"
    root.mkdir()
    env = {**os.environ, "HERMES_HOME": str(tmp_path / "home"), "PYTHONPATH": str(REPO)}
    run = subprocess.run(
        [sys.executable, "-c", code, str(environments.site_packages(shipped)), str(rebuilt), str(root)],
        capture_output=True, text=True, env=env, timeout=30, check=False)
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout) == ["/elsewhere/user.hpkg"]


@pytest.mark.parametrize(("replacement", "adopted"), [("1.0", True), ("2.0", False)])
def test_live_adoption_sees_a_loaded_packed_sdk(tmp_path, monkeypatch, replacement, adopted):
    old = _environment(tmp_path / "old", packed="1.0")
    new = _environment(tmp_path / "new", loose=replacement)
    old_site = environments.site_packages(old)
    archive = str(old_site / "packed_sdk.hpkg")
    monkeypatch.setattr(sys, "path", [str(old_site), archive, *sys.path])
    monkeypatch.setattr(environments_adopt, "_adopted_from", [])
    monkeypatch.setattr("hermes_cli.runtime_state.lease_generation", lambda _environment: None)
    monkeypatch.setenv("PATH", os.environ["PATH"])
    monkeypatch.delitem(sys.modules, "packed_sdk", raising=False)
    try:
        import packed_sdk  # ty: ignore[unresolved-import]
        assert packed_sdk.__file__.startswith(archive)
        assert packed_sdk.__file__.endswith(".pyc")
        assert environments_adopt.adopt(old, new, old) is adopted
        assert (archive in sys.path) is not adopted
    finally:
        sys.modules.pop("packed_sdk", None)
