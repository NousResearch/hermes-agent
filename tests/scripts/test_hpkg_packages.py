"""Behavior contracts for Windows site-package .hpkg zipimport pilot (lark_oapi)."""
from __future__ import annotations

import importlib.util
import marshal
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest


def _make_baked_lark_site(tmp_path: Path) -> Path:
    site = tmp_path / "site-packages"
    pkg = site / "lark_oapi"
    sub = pkg / "api" / "im"
    sub.mkdir(parents=True)
    (pkg / "__init__.py").write_text(
        '"""Synthetic lark_oapi root."""\nVERSION = "1.7.5"\n', encoding="utf-8"
    )
    (pkg / "api" / "__init__.py").write_text("", encoding="utf-8")
    (sub / "__init__.py").write_text("", encoding="utf-8")
    (sub / "client.py").write_text(
        'def ping() -> str:\n    return "pong from lark_oapi hpkg"\n', encoding="utf-8"
    )
    dist = site / "lark_oapi-1.7.5.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: lark-oapi\nVersion: 1.7.5\n", encoding="utf-8")
    (dist / "WHEEL").write_text("Wheel-Version: 1.0\n", encoding="utf-8")
    (dist / "top_level.txt").write_text("lark_oapi\n", encoding="utf-8")
    subprocess.run(
        [sys.executable, "-I", "-m", "compileall", "-q", "-f",
         "--invalidation-mode", "unchecked-hash", str(pkg)],
        check=True,
    )
    return site


def test_pack_lark_oapi_hpkg_is_deterministic_importable_and_audited_by_bytecode(tmp_path: Path):
    """Packing lark_oapi produces a deterministic ZIP_STORED .hpkg with adjacent unchecked-hash
    .pyc files + .dist-info, writes _hermes_hpkg.pth, removes loose files, imports via zipimporter
    under site.addsitedir with metadata + inspect.getsource, and passes bytecode coverage checks."""
    from scripts.bundles import bytecode, hpkg_packages

    site = _make_baked_lark_site(tmp_path / "run1")
    result = hpkg_packages.pack_site_package_hpkg(site, "lark_oapi", Path(sys.executable))
    assert result is not None
    archive = site / "lark_oapi.hpkg"
    pth = site / hpkg_packages.HPKG_PTH_NAME
    assert archive.is_file()
    assert pth.read_text(encoding="utf-8") == "lark_oapi.hpkg\n"
    assert not (site / "lark_oapi").exists()
    assert not (site / "lark_oapi-1.7.5.dist-info").exists()

    with zipfile.ZipFile(archive) as zf:
        names = [info.filename for info in zf.infolist()]
        assert all(info.compress_type == zipfile.ZIP_STORED for info in zf.infolist())
        assert "lark_oapi/__init__.py" in names
        assert "lark_oapi/__init__.pyc" in names
        assert "lark_oapi/api/im/client.py" in names
        assert "lark_oapi/api/im/client.pyc" in names
        assert "lark_oapi-1.7.5.dist-info/METADATA" in names
        # Legacy adjacent .pyc (not __pycache__/) so zipimporter loads bytecode directly.
        assert not any("__pycache__" in name for name in names)

    # Byte-for-byte deterministic across runs.
    site2 = _make_baked_lark_site(tmp_path / "run2")
    hpkg_packages.pack_site_package_hpkg(site2, "lark_oapi", Path(sys.executable))
    assert archive.read_bytes() == (site2 / "lark_oapi.hpkg").read_bytes()

    # Real runtime import via site.addsitedir (exact launcher_wrapper.py / _venv_entry.py path).
    probe = (
        "import importlib.metadata, inspect, site, sys\n"
        "site.addsitedir(sys.argv[1])\n"
        "import lark_oapi\n"
        "from lark_oapi.api.im.client import ping\n"
        "assert type(lark_oapi.__loader__).__name__ == 'zipimporter', lark_oapi.__loader__\n"
        "assert lark_oapi.__file__.endswith('lark_oapi.hpkg/lark_oapi/__init__.pyc') or "
        "lark_oapi.__file__.endswith('lark_oapi.hpkg\\\\lark_oapi\\\\__init__.pyc'), lark_oapi.__file__\n"
        "assert ping() == 'pong from lark_oapi hpkg'\n"
        "assert importlib.metadata.version('lark-oapi') == '1.7.5'\n"
        "assert 'Synthetic lark_oapi root' in inspect.getsource(lark_oapi)\n"
    )
    proc = subprocess.run([sys.executable, "-S", "-c", probe, str(site)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr

    # bytecode._uncovered audits .hpkg members and catches missing/stale .pyc inside archives.
    missing, unparseable = bytecode._uncovered(site, Path(sys.executable))
    assert missing == [] and unparseable == 0

    broken = site / "broken.hpkg"
    with zipfile.ZipFile(broken, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("demo/__init__.py", "X = 1\n")
    missing_after, _ = bytecode._uncovered(site, Path(sys.executable))
    assert Path(f"{broken}:demo/__init__.py") in missing_after


def test_pack_site_package_hpkg_fails_closed_on_native_or_data_files_or_missing_pyc(tmp_path: Path):
    """Strict eligibility gate rejects packages containing non-.py/.pyc files (e.g. .pyd/.json)
    or parseable .py files without baked unchecked-hash bytecode."""
    from scripts.bundles import hpkg_packages

    site = _make_baked_lark_site(tmp_path / "with-data")
    (site / "lark_oapi" / "data.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="ineligible|non-Python"):
        hpkg_packages.pack_site_package_hpkg(site, "lark_oapi", Path(sys.executable))
    # Loose package untouched on failure.
    assert (site / "lark_oapi" / "__init__.py").is_file()
    assert not (site / "lark_oapi.hpkg").exists()

    site_unbaked = _make_baked_lark_site(tmp_path / "unbaked")
    pyc = Path(importlib.util.cache_from_source(site_unbaked / "lark_oapi" / "__init__.py"))
    pyc.unlink()
    with pytest.raises(ValueError, match="bytecode|pyc"):
        hpkg_packages.pack_site_package_hpkg(site_unbaked, "lark_oapi", Path(sys.executable))


_UNCHECKED_HEADER = importlib.util.MAGIC_NUMBER + (1).to_bytes(4, "little") + bytes(8)
_CODE = marshal.dumps(compile("X = 1\n", "demo/__init__.py", "exec"))


@pytest.mark.parametrize("pyc", [
    pytest.param(_UNCHECKED_HEADER, id="header-only"),
    pytest.param(bytes(4) + _UNCHECKED_HEADER[4:] + _CODE, id="wrong-magic"),
    pytest.param(_UNCHECKED_HEADER[:4] + bytes(4) + _UNCHECKED_HEADER[8:] + _CODE, id="timestamp"),
    pytest.param(_UNCHECKED_HEADER + marshal.dumps(("X", 1)), id="not-code"),
])
def test_bytecode_audit_reports_an_archived_pyc_the_staged_interpreter_cannot_load(tmp_path: Path, pyc: bytes):
    """The bake's coverage gate judges an archived pyc the way zipimport will: the staged
    interpreter's magic, the unchecked-hash flag and an unmarshalable code object."""
    from scripts.bundles import bytecode

    site = tmp_path / "site-packages"
    site.mkdir()
    for name, data in (("good", _UNCHECKED_HEADER + _CODE), ("bad", pyc)):
        with zipfile.ZipFile(site / f"{name}.hpkg", "w") as zf:
            zf.writestr("demo/__init__.py", "X = 1\n")
            zf.writestr("demo/__init__.pyc", data)
    missing, unparseable = bytecode._uncovered(site, Path(sys.executable))
    assert missing == [Path(f"{site / 'bad.hpkg'}:demo/__init__.py")]
    assert unparseable == 0


def test_pack_refuses_a_broken_pyc_before_removing_the_loose_package(tmp_path: Path, monkeypatch):
    """A pyc the staged interpreter can't load fails the pack while the loose package,
    its metadata and the site's .pth are still as they were."""
    from scripts.bundles import hpkg_packages

    real = hpkg_packages._compile_deterministic_pycs

    def header_only(*args):
        compiled = real(*args)
        pyc = compiled["lark_oapi/api/im/client.pyc"]
        pyc.write_bytes(pyc.read_bytes()[:16])
        return compiled

    monkeypatch.setattr(hpkg_packages, "_compile_deterministic_pycs", header_only)
    site = _make_baked_lark_site(tmp_path)
    with pytest.raises(ValueError, match="lark_oapi/api/im/client.py"):
        hpkg_packages.pack_site_package_hpkg(site, "lark_oapi", Path(sys.executable))
    assert (site / "lark_oapi" / "api" / "im" / "client.py").is_file()
    assert (site / "lark_oapi-1.7.5.dist-info" / "METADATA").is_file()
    assert not (site / "lark_oapi.hpkg").exists()
    assert not (site / hpkg_packages.HPKG_PTH_NAME).exists()


def test_pack_probe_ignores_the_builders_pythonpath(tmp_path: Path, monkeypatch):
    """stage_native() hands prepare the builder's PYTHONPATH; the staged import probe judges
    the staged site alone, so a loose lark_oapi on that path can't stand in for the archive."""
    from scripts.bundles import hpkg_packages

    shadow = tmp_path / "builder-path" / "lark_oapi"
    shadow.mkdir(parents=True)
    (shadow / "__init__.py").write_text("", encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(shadow.parent))
    site = _make_baked_lark_site(tmp_path / "staged")
    assert hpkg_packages.pack_site_package_hpkg(site, "lark_oapi", Path(sys.executable)) is not None


@pytest.mark.parametrize("unlisted_rel", ["lark_oapi/api/im", "lark_oapi-1.7.5.dist-info"])
def test_pack_fails_on_a_directory_it_cannot_list(tmp_path: Path, monkeypatch, unlisted_rel: str):
    """A listing error inside the package or its metadata fails the pack; it never ships an
    archive missing that subtree after removing the loose copy."""
    from pm.filesystem import long_root
    from scripts.bundles import hpkg_packages

    site = _make_baked_lark_site(tmp_path)
    unlisted = long_root(site) / unlisted_rel  # the spelling the packer walks
    real_scandir = os.scandir
    refused: list[str] = []

    def scandir(path="."):
        if isinstance(path, (str, os.PathLike)) and Path(path) == unlisted and not refused:
            refused.append(str(path))
            raise PermissionError(13, "listing refused once", str(path))
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", scandir)
    with pytest.raises(PermissionError):
        hpkg_packages.pack_site_package_hpkg(site, "lark_oapi", Path(sys.executable))
    assert (site / "lark_oapi" / "api" / "im" / "client.py").is_file()
    assert (site / "lark_oapi-1.7.5.dist-info" / "METADATA").is_file()
    assert not (site / "lark_oapi.hpkg").exists()


@pytest.mark.platforms("posix")
def test_archive_audit_reports_the_staged_interpreters_verdict(tmp_path: Path):
    """The audit's verdict is the staged interpreter's, never the builder's: a staged
    interpreter that reports a member uncovered wins over a pyc the builder could load."""
    from scripts.bundles import bytecode

    archive = tmp_path / "demo.hpkg"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("demo/__init__.py", "X = 1\n")
        zf.writestr("demo/__init__.pyc", _UNCHECKED_HEADER + _CODE)
    staged = tmp_path / "python3"
    staged.write_text("#!/bin/sh\necho '[0, [\"demo/__init__.py\"], 0]'\n", encoding="utf-8")
    staged.chmod(0o755)
    assert bytecode.verify_hpkg_archive_bytecode(archive, staged) == (0, ["demo/__init__.py"], 0)


def test_pack_pilot_site_packages_packs_passive_marker_sdks_and_rejects_data_files(tmp_path: Path):
    """Audited pure-Python SDKs with passive py.typed/.keep/.md files pack cleanly into
    deterministic .hpkg archives while native binaries and runtime data files still fail closed."""
    from scripts.bundles import bytecode, hpkg_packages

    site = tmp_path / "site-packages"
    for pkg_name, version, passive in (
        ("openai", "2.54.0", ("py.typed", "lib/.keep", "resources/api.md")),
        ("anthropic", "0.125.0", ("py.typed", "lib/foundry.md")),
        ("cdp_use", "1.4.5", ("py.typed",)),
    ):
        pkg = site / pkg_name
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text(
            f'"""Synthetic {pkg_name}."""\nNAME = "{pkg_name}"\n', encoding="utf-8"
        )
        for rel in passive:
            target = pkg / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("marker\n", encoding="utf-8")
        dist = site / f"{pkg_name}-{version}.dist-info"
        dist.mkdir()
        (dist / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {pkg_name.replace('_', '-')}\nVersion: {version}\n",
            encoding="utf-8",
        )
        subprocess.run(
            [sys.executable, "-I", "-m", "compileall", "-q", "-f",
             "--invalidation-mode", "unchecked-hash", str(pkg)],
            check=True,
        )

    packed = hpkg_packages.pack_pilot_site_packages(site, Path(sys.executable))
    assert [entry["package"] for entry in packed] == ["openai", "anthropic", "cdp_use"]
    assert (site / hpkg_packages.HPKG_PTH_NAME).read_text(encoding="utf-8") == (
        "anthropic.hpkg\ncdp_use.hpkg\nopenai.hpkg\n"
    )
    with zipfile.ZipFile(site / "openai.hpkg") as zf:
        names = set(zf.namelist())
        assert {"openai/__init__.py", "openai/__init__.pyc", "openai/py.typed",
                "openai/lib/.keep", "openai/resources/api.md"} <= names

    missing, unparseable = bytecode._uncovered(site, Path(sys.executable))
    assert missing == [] and unparseable == 0

    # Non-passive files (.pyd, .json, .pem) still fail closed and leave the loose package intact.
    bad_site = _make_baked_lark_site(tmp_path / "with-pyd")
    (bad_site / "lark_oapi" / "native.pyd").write_bytes(b"MZ")
    with pytest.raises(ValueError, match="ineligible non-Python"):
        hpkg_packages.pack_site_package_hpkg(bad_site, "lark_oapi", Path(sys.executable))
    assert (bad_site / "lark_oapi" / "__init__.py").is_file()
    assert not (bad_site / "lark_oapi.hpkg").exists()


def test_pack_site_package_hpkg_verifies_pep420_namespace_packages(tmp_path: Path):
    """PEP 420 namespace packages (such as mistralai 2.x, which has no top-level __init__.py)
    import via NamespaceLoader at the root and zipimporter on their concrete subpackages."""
    from scripts.bundles import hpkg_packages

    site = tmp_path / "site-packages"
    sub = site / "mistralai" / "client"
    sub.mkdir(parents=True)
    (sub / "__init__.py").write_text('"""Synthetic mistralai.client."""\nCLIENT_OK = True\n', encoding="utf-8")
    (sub / "py.typed").write_text("", encoding="utf-8")
    dist = site / "mistralai-2.10.1.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: mistralai\nVersion: 2.10.1\n", encoding="utf-8"
    )
    subprocess.run(
        [sys.executable, "-I", "-m", "compileall", "-q", "-f",
         "--invalidation-mode", "unchecked-hash", str(site / "mistralai")],
        check=True,
    )

    result = hpkg_packages.pack_site_package_hpkg(site, "mistralai", Path(sys.executable))
    assert result is not None
    assert (site / "mistralai.hpkg").is_file()
    assert not (site / "mistralai").exists()

    probe = (
        "import importlib.metadata, inspect, site, sys\n"
        "site.addsitedir(sys.argv[1])\n"
        "import mistralai, mistralai.client\n"
        "assert type(mistralai.__loader__).__name__ == 'NamespaceLoader', mistralai.__loader__\n"
        "assert any('mistralai.hpkg' in str(p) for p in mistralai.__path__), list(mistralai.__path__)\n"
        "assert type(mistralai.client.__loader__).__name__ == 'zipimporter', mistralai.client.__loader__\n"
        "assert mistralai.client.CLIENT_OK is True\n"
        "assert importlib.metadata.version('mistralai') == '2.10.1'\n"
        "assert 'Synthetic mistralai.client' in inspect.getsource(mistralai.client)\n"
    )
    proc = subprocess.run([sys.executable, "-I", "-S", "-c", probe, str(site)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr


@pytest.mark.parametrize("target, expected", [
    ("win32-x64", True),
    ("win32-arm64", True),
    ("darwin-arm64", True),
    ("darwin-x64", True),
    ("linux-x64", False),
    ("linux-arm64", False),
    ("linux-arm64-bionic", False),
])
def test_hpkg_enabled_for_target_gates_windows_and_macos_only(target: str, expected: bool):
    from scripts.bundles import hpkg_packages

    assert hpkg_packages.hpkg_enabled_for_target(target) is expected


@pytest.mark.platforms("posix")
def test_pack_site_package_hpkg_sets_owner_writable_world_readable_posix_mode(tmp_path: Path):
    """mkstemp creates 0o600 files on POSIX; packed .hpkg archives and _hermes_hpkg.pth must be
    0o644 so Squirrel.Mac ShipIt sees owner-write and shared /Applications installs stay readable."""
    from scripts.bundles import hpkg_packages

    site = _make_baked_lark_site(tmp_path)
    previous_umask = os.umask(0o077)
    try:
        assert hpkg_packages.pack_site_package_hpkg(site, "lark_oapi", Path(sys.executable)) is not None
    finally:
        os.umask(previous_umask)

    archive_mode = (site / "lark_oapi.hpkg").stat().st_mode & 0o777
    pth_mode = (site / hpkg_packages.HPKG_PTH_NAME).stat().st_mode & 0o777
    assert archive_mode == 0o644
    assert pth_mode == 0o644


def test_pack_site_package_hpkg_rejects_multi_dist_shared_namespace_and_extra_record_roots(tmp_path: Path):
    """A namespace directory shared across multiple distributions (such as vercel + vercel_blob)
    or a dist-info whose RECORD claims another top-level package must fail closed."""
    from scripts.bundles import hpkg_packages

    shared_site = _make_baked_lark_site(tmp_path / "shared")
    (shared_site / "lark_oapi-1.7.5.dist-info" / "RECORD").write_text(
        "lark_oapi/__init__.py,sha256=aaa,10\nlark_oapi-1.7.5.dist-info/METADATA,sha256=bbb,10\n",
        encoding="utf-8",
    )
    sibling = shared_site / "lark_oapi_extra-1.0.0.dist-info"
    sibling.mkdir()
    (sibling / "RECORD").write_text(
        "lark_oapi/extra.py,sha256=ccc,10\nlark_oapi_extra-1.0.0.dist-info/METADATA,sha256=ddd,10\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="shared by multiple distributions"):
        hpkg_packages.pack_site_package_hpkg(shared_site, "lark_oapi", Path(sys.executable))
    assert (shared_site / "lark_oapi" / "__init__.py").is_file()
    assert not (shared_site / "lark_oapi.hpkg").exists()

    extra_root_site = _make_baked_lark_site(tmp_path / "extra-root")
    (extra_root_site / "lark_oapi-1.7.5.dist-info" / "top_level.txt").unlink()
    (extra_root_site / "lark_oapi-1.7.5.dist-info" / "RECORD").write_text(
        "lark_oapi/__init__.py,sha256=aaa,10\nsibling_pkg/__init__.py,sha256=bbb,10\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unexpected top-level entries in RECORD"):
        hpkg_packages.pack_site_package_hpkg(extra_root_site, "lark_oapi", Path(sys.executable))
    assert (extra_root_site / "lark_oapi" / "__init__.py").is_file()
    assert not (extra_root_site / "lark_oapi.hpkg").exists()


def test_pack_pilot_site_packages_covers_expanded_pure_python_sdks_and_rejects_data_sdks(tmp_path: Path):
    """Expanded audited pure-Python SDKs pack cleanly via pack_pilot_site_packages while data-heavy
    SDKs that open files via __file__ (botocore, googleapiclient) stay excluded and fail closed."""
    from scripts.bundles import bytecode, hpkg_packages

    expanded = (
        ("slack_bolt", "1.30.0"),
        ("daytona_api_client", "0.225.0"),
        ("daytona_api_client_async", "0.225.0"),
        ("daytona_toolbox_api_client", "0.225.0"),
        ("daytona_toolbox_api_client_async", "0.225.0"),
        ("openpyxl", "3.1.5"),
        ("oauthlib", "4.0.1"),
        ("python_socks", "2.8.2"),
    )
    site = tmp_path / "site-packages"
    for pkg_name, version in expanded:
        pkg = site / pkg_name
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text(f'"""Synthetic {pkg_name}."""\nVERSION = "{version}"\n', encoding="utf-8")
        (pkg / "py.typed").write_text("", encoding="utf-8")
        dist = site / f"{pkg_name}-{version}.dist-info"
        dist.mkdir()
        (dist / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {pkg_name.replace('_', '-')}\nVersion: {version}\n",
            encoding="utf-8",
        )
        (dist / "RECORD").write_text(
            f"{pkg_name}/__init__.py,sha256=aaa,10\n{pkg_name}-{version}.dist-info/METADATA,sha256=bbb,10\n",
            encoding="utf-8",
        )
        subprocess.run(
            [sys.executable, "-I", "-m", "compileall", "-q", "-f",
             "--invalidation-mode", "unchecked-hash", str(pkg)],
            check=True,
        )

    packed = hpkg_packages.pack_pilot_site_packages(site, Path(sys.executable))
    assert [entry["package"] for entry in packed] == [name for name, _ in expanded]
    missing, unparseable = bytecode._uncovered(site, Path(sys.executable))
    assert missing == [] and unparseable == 0

    assert "botocore" not in hpkg_packages.HPKG_PILOT_PACKAGES
    assert "googleapiclient" not in hpkg_packages.HPKG_PILOT_PACKAGES
    for bad_pkg, data_rel in (("botocore", "data/endpoints.json"), ("googleapiclient", "discovery_cache/documents/drive.v3.json")):
        bad_site = tmp_path / f"bad-{bad_pkg}"
        pkg = bad_site / bad_pkg
        (pkg / data_rel).parent.mkdir(parents=True)
        (pkg / "__init__.py").write_text("X = 1\n", encoding="utf-8")
        (pkg / data_rel).write_text("{}", encoding="utf-8")
        dist = bad_site / f"{bad_pkg}-1.0.0.dist-info"
        dist.mkdir()
        (dist / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {bad_pkg}\nVersion: 1.0.0\n", encoding="utf-8")
        subprocess.run(
            [sys.executable, "-I", "-m", "compileall", "-q", "-f",
             "--invalidation-mode", "unchecked-hash", str(pkg)],
            check=True,
        )
        with pytest.raises(ValueError, match="ineligible non-Python"):
            hpkg_packages.pack_site_package_hpkg(bad_site, bad_pkg, Path(sys.executable))
        assert not (bad_site / f"{bad_pkg}.hpkg").exists()
