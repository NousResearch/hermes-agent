"""Behavior contracts for native site-package .hpkg zipimport packing."""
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
    (dist / "RECORD").write_text("".join(f"{p.relative_to(site).as_posix()},,\n" for p in sorted([*pkg.rglob("*.py"), *dist.iterdir()])),
                                 encoding="utf-8")
    subprocess.run(
        [sys.executable, "-I", "-m", "compileall", "-q", "-f",
         "--invalidation-mode", "unchecked-hash", str(pkg)],
        check=True,
    )
    return site


@pytest.mark.platforms("posix")
def test_shared_install_can_read_archives_and_path_file_with_restrictive_umask(tmp_path):
    from scripts.bundles import hpkg_packages

    site = _make_baked_lark_site(tmp_path)
    previous = os.umask(0o077)
    try:
        hpkg_packages.pack_pilot_site_packages(site, Path(sys.executable))
    finally:
        os.umask(previous)
    for name in ("lark_oapi.hpkg", hpkg_packages.HPKG_PTH_NAME):
        assert (site / name).stat().st_mode & 0o777 == 0o644


_RECORD = "lark_oapi-1.7.5.dist-info/RECORD"


@pytest.mark.parametrize(("path", "text"), [
    pytest.param("sibling-1.dist-info/RECORD", '"lark_oapi/other,client.py",,\n', id="shared"),
    pytest.param("sibling-1.dist-info/RECORD", "{site}/lark_oapi/__init__.py,,\n", id="shared-absolute",
                 marks=pytest.mark.platforms("any")),
    pytest.param(_RECORD, "{record}sibling/__init__.py,,\n", id="extra-root"),
    pytest.param(_RECORD, None, id="missing-record"),
    pytest.param("lark_oapi/unclaimed.md", "outside the wheel", id="unowned"),
    pytest.param("lark_oapi-1.7.5.dist-info/notes.txt", "outside the wheel", id="unowned-metadata"),
    pytest.param("lark_oapi-1.7.5.dist-info/unclaimed.pyc", "outside the wheel", id="unowned-metadata-pyc"),
    pytest.param("lark_oapi/__pycache__/__init__.pyc", "outside the wheel", id="unowned-cache-pyc"),
    pytest.param("lark_oapi/__pycache__/notes.md", "outside the wheel", id="unowned-cache"),
])
def test_packing_requires_exclusive_ownership_before_removing_a_tree(tmp_path, path, text):
    from scripts.bundles import hpkg_packages

    site = _make_baked_lark_site(tmp_path)
    record = site / _RECORD
    target = site / path
    if text is None:
        target.unlink()
    else:
        target.parent.mkdir(exist_ok=True)
        target.write_text(text.format(site=site, record=record.read_text(encoding="utf-8")), encoding="utf-8")

    with pytest.raises(ValueError, match="RECORD"):
        hpkg_packages.pack_pilot_site_packages(site, Path(sys.executable))
    assert (site / "lark_oapi" / "__init__.py").is_file()
    assert (record.parent / "METADATA").is_file()
    assert not (site / "lark_oapi.hpkg").exists()
    assert not (site / hpkg_packages.HPKG_PTH_NAME).exists()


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
        (dist / "RECORD").write_text("".join(
            f"{p.relative_to(site).as_posix()},,\n" for p in [*pkg.rglob("*"), dist / "METADATA"] if p.is_file()
        ), encoding="utf-8")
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
    (dist / "RECORD").write_text("mistralai/client/__init__.py,,\nmistralai/client/py.typed,,\nmistralai-2.10.1.dist-info/METADATA,,\n", encoding="utf-8")
    subprocess.run(
        [sys.executable, "-I", "-m", "compileall", "-q", "-f",
         "--invalidation-mode", "unchecked-hash", str(site / "mistralai")],
        check=True,
    )

    other = site / "extension-1.dist-info"
    other.mkdir()
    (other / "RECORD").write_text("mistralai/client/py.typed,,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="RECORD"):
        hpkg_packages.pack_site_package_hpkg(site, "mistralai", Path(sys.executable))
    assert (sub / "py.typed").is_file()
    (other / "RECORD").unlink()
    other.rmdir()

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
