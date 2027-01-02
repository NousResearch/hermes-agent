"""Independent core/optional dependency and reviewed CVE policies."""
import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.version import Version

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_test_dependencies_are_group_only_in_manifest_and_lock():
    manifest = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    hermes = next(package for package in lock["package"] if package["name"] == manifest["project"]["name"])
    assert manifest["tool"]["uv"]["default-groups"] == []
    assert "dev" in manifest["dependency-groups"]
    assert "dev" not in manifest["project"]["optional-dependencies"]
    assert "dev" in hermes["dev-dependencies"]
    assert "dev" not in hermes.get("optional-dependencies", {})


def test_core_and_optional_speech_dependencies():
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    core = {Requirement(dep).name for dep in project["dependencies"]}
    assert "packaging" in core  # Runtime code imports it directly, not transitively.
    assert "faster-whisper" not in core
    assert "faster-whisper" in {
        Requirement(dep).name for dep in project["optional-dependencies"]["whisper"]
    }


def test_runtime_data_files_ship_in_package_data():
    """Data files the runtime resolves via ``__file__`` must be declared as package data or
    sealed wheels drop them (uv2nix builds from the wheel): the bundled wake word model,
    the NeuTTS reference voice and the termux runtime-lib table all load by path."""
    import fnmatch

    manifest = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    package_data = manifest["tool"]["setuptools"]["package-data"]
    runtime_files = {
        # speech/wake_word/listener.py::_bundled_wakeword_path
        "speech": ["wake_word/wakewords/hey_hermes.tflite",
                   # speech/synthesis/local.py::_NEUTTS_SAMPLES
                   "synthesis/neutts_samples/jo.wav", "synthesis/neutts_samples/jo.txt"],
        # pm/termux_libs.py::table_path
        "pm": ["termux_runtime_libs.json"],
    }
    for package, files in runtime_files.items():
        patterns = package_data[package]
        for path in files:
            assert any(fnmatch.fnmatch(path, pattern) for pattern in patterns), (package, path)


def test_starlette_server_pins_and_lock_exclude_cve_2026_48710():
    # BadHost's reviewed fixed boundary is independent of today's exact pin.
    floor = Version("1.0.1")
    metadata = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    found = set()
    for extra, specs in metadata["project"]["optional-dependencies"].items():
        for requirement in map(Requirement, specs):
            if requirement.name != "starlette":
                continue
            pins = list(requirement.specifier)
            assert len(pins) == 1 and pins[0].operator == "==", (extra, requirement)
            assert Version(pins[0].version) >= floor, (extra, requirement)
            found.add(extra)
    assert {"web", "mcp", "computer-use"} <= found
    dev = [req for req in map(Requirement, metadata["dependency-groups"]["dev"])
           if req.name == "starlette"]
    assert len(dev) == 1
    pins = list(dev[0].specifier)
    assert len(pins) == 1 and pins[0].operator == "==" and Version(pins[0].version) >= floor
    versions = [Version(row["version"]) for row in lock["package"] if row["name"] == "starlette"]
    assert versions and all(version >= floor for version in versions)


CA_TRUST_PACKAGES = {"certifi"}
# Temporary quarantine exemptions for reviewed releases inside the 3-day window.
# Each entry maps package -> (reviewed_version, fixed_utc_cutoff_rfc3339).
# Pinning a fixed cutoff right after the reviewed upload-time (never `false`)
# ensures uv rejects any newer release until the exemption is removed.
# Remove each entry once its release is >= 3 days old.
TEMPORARY_RELEASE_AGE_EXEMPTIONS: dict[str, tuple[str, str]] = {}


def test_every_dependency_is_held_to_one_three_day_release_age():
    """Hermes's deps must be >= 3 days old when locked, exact pins included (Teknium ruling).

    A per-package exemption or date would quietly let a fresh release into the lock; the
    check runs at lock time only, so users never need a mirror that serves upload times.
    The permanent exception is CA trust stores: a CA revocation must ship the day it is released.
    Temporary exemptions for reviewed releases are pinned to an exact version and a fixed UTC
    cutoff right after that upload, so no subsequent release can bypass the 3-day window.
    """
    manifest = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    uv = manifest["tool"]["uv"]
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    assert uv["exclude-newer"] == "3 days"
    exempt = uv.get("exclude-newer-package", {})
    assert set(exempt) <= (CA_TRUST_PACKAGES | set(TEMPORARY_RELEASE_AGE_EXEMPTIONS)), exempt
    for pkg, value in exempt.items():
        if pkg in CA_TRUST_PACKAGES:
            assert value is False, (pkg, value)
        else:
            approved_version, expected_cutoff = TEMPORARY_RELEASE_AGE_EXEMPTIONS[pkg]
            assert value == expected_cutoff, (pkg, value, expected_cutoff)
            locked_versions = [row["version"] for row in lock["package"] if row["name"] == pkg]
            assert locked_versions == [approved_version], (pkg, locked_versions, approved_version)
    assert lock["options"].get("exclude-newer-span") == "P3D"
    assert lock["options"].get("exclude-newer-package", {}) == exempt


def test_httpx2_pins_and_lock_exclude_ghsa_7mj9_2mp8_4m2p_family():
    # 2.12.0 is the first httpx2/httpcore2 release clear of GHSA-7mj9-2mp8-4m2p,
    # GHSA-f2fp-rgf2-35cp, GHSA-h4x7-gw46-3wm6, GHSA-pf96-p4fj-6566 and
    # GHSA-8xx6-hgc6-gc2m; the boundary is independent of today's exact pin.
    floor = Version("2.12.0")
    metadata = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    declared = dict(metadata["project"]["optional-dependencies"])
    declared["group:dev"] = metadata["dependency-groups"]["dev"]
    found = set()
    for where, specs in declared.items():
        for requirement in map(Requirement, specs):
            if requirement.name != "httpx2":
                continue
            pins = list(requirement.specifier)
            assert len(pins) == 1 and pins[0].operator == "==", (where, requirement)
            assert Version(pins[0].version) >= floor, (where, requirement)
            found.add(where)
    assert {"mcp", "computer-use", "group:dev"} <= found
    for name in ("httpx2", "httpcore2"):
        versions = [Version(row["version"]) for row in lock["package"] if row["name"] == name]
        assert versions and all(version >= floor for version in versions), (name, versions)


def test_core_multipart_range_and_lock_exclude_releases_with_known_advisories():
    # 0.0.31 is the first python-multipart release clear of GHSA-5rvq-cxj2-64vf and
    # GHSA-v9pg-7xvm-68hf. The core range must refuse older releases by itself, without
    # relying on today's lock or on the exact pin in the `web` extra.
    metadata = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    core = [req for req in map(Requirement, metadata["project"]["dependencies"])
            if req.name == "python-multipart"]
    assert len(core) == 1
    assert "0.0.30" not in core[0].specifier
    versions = [row["version"] for row in lock["package"] if row["name"] == "python-multipart"]
    assert versions and all(version in core[0].specifier for version in versions)
