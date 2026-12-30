"""Behavior contracts for signed per-architecture single-arch .msixbundle release artifacts."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from tests.scripts.test_release_r2 import r2_server as _r2_server
from tests.scripts.test_stable_release import https_origin as _https_origin

r2_fixture = _r2_server
origin_fixture = _https_origin


def _write_bundle(path: Path, *, name: str, publisher: str, version: str, arches: list[str]) -> None:
    pkgs = "".join(f'<Package Type="application" Architecture="{arch}"/>' for arch in arches)
    xml = (
        f'<Bundle><Identity Name="{name}" Publisher="{publisher}" Version="{version}"/>'
        f"<Packages>{pkgs}</Packages></Bundle>"
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("AppxMetadata/AppxBundleManifest.xml", xml)


def test_select_windows_bundles_accepts_universal_only_and_complete_three_bundle_sets():
    """Accepts historical universal-only receipts and complete universal+x64+arm64 sets;
    rejects incomplete per-arch sets and unrecognized non-Store bundle names."""
    from scripts.bundles.release_artifacts import select_windows_bundles

    # Historical universal-only receipt (e.g., v0.22.0 / rc.2) + Store bundle.
    universal, per_arch = select_windows_bundles([
        "HermesBundled-2026.6864.2132.0-win.msixbundle",
        "Store-HermesBundled-2026.6864.2132.0-win.msixbundle",
        "HermesBundled-0.22.0-win-x64.msix",
    ])
    assert universal == "HermesBundled-2026.6864.2132.0-win.msixbundle"
    assert per_arch == {}

    # Complete new 3-bundle set (universal + x64 + arm64) + Store bundle.
    universal, per_arch = select_windows_bundles([
        "HermesBundled-0.23.6-win-arm64.msixbundle",
        "HermesBundled-2026.7988.2224.0-win.msixbundle",
        "HermesBundled-0.23.6-win-x64.msixbundle",
        "Store-HermesBundled-2026.7988.2224.0-win.msixbundle",
    ])
    assert universal == "HermesBundled-2026.7988.2224.0-win.msixbundle"
    assert per_arch == {
        "x64": "HermesBundled-0.23.6-win-x64.msixbundle",
        "arm64": "HermesBundled-0.23.6-win-arm64.msixbundle",
    }

    # Incomplete 2-of-3 set (missing arm64) must fail loudly.
    with pytest.raises(ValueError, match="Incomplete|both x64 and arm64"):
        select_windows_bundles([
            "HermesBundled-2026.7988.2224.0-win.msixbundle",
            "HermesBundled-0.23.6-win-x64.msixbundle",
        ])

    # Unrecognized non-Store .msixbundle name must fail loudly.
    with pytest.raises(ValueError, match="Unrecognized"):
        select_windows_bundles([
            "HermesBundled-2026.7988.2224.0-win.msixbundle",
            "HermesBundled-0.23.6-win-ia32.msixbundle",
        ])


def test_validate_windows_arch_bundle_enforces_exact_single_architecture(tmp_path: Path):
    """A single-arch .msixbundle must match package identity/version and carry ONLY its arch."""
    from scripts.bundles.release_artifacts import validate_windows_arch_bundle

    row = {"identity": "NousResearch.HermesBundled", "publisher": "CN=Test",
           "version": "2026.7988.2224.0", "arch": "x64"}
    good = tmp_path / "HermesBundled-0.23.6-win-x64.msixbundle"
    _write_bundle(good, name=row["identity"], publisher=row["publisher"],
                  version=row["version"], arches=["x64"])
    validate_windows_arch_bundle(good, row)

    wrong_arch = tmp_path / "wrong-arch.msixbundle"
    _write_bundle(wrong_arch, name=row["identity"], publisher=row["publisher"],
                  version=row["version"], arches=["arm64"])
    with pytest.raises(ValueError, match="architecture"):
        validate_windows_arch_bundle(wrong_arch, row)

    both_arches = tmp_path / "universal.msixbundle"
    _write_bundle(both_arches, name=row["identity"], publisher=row["publisher"],
                  version=row["version"], arches=["arm64", "x64"])
    with pytest.raises(ValueError, match="architecture"):
        validate_windows_arch_bundle(both_arches, row)


def test_stable_receipt_and_release_assemble_accept_three_bundle_handoff(
    tmp_path: Path, r2_fixture, origin_fixture, monkeypatch,
):
    """stable.stage-receipt and release_artifacts.assemble select the universal bundle for
    feed/package rows while keeping both signed per-arch .msixbundle files receipt-bound."""
    from scripts.bundles import release_artifacts
    from scripts.releases import handoff, lanes as lane_set, stable
    from tests.scripts.test_stable_release import (
        ATTEMPT,
        RECEIPT_COMMIT,
        RELEASE_EPOCH,
        WINDOWS_VERSION,
        _fake_stable_context,
        _receipt_env,
        _stage_darwin_handoff,
        _stage_termux_handoff,
        _stage_windows_handoff,
    )

    origin_fixture.store = r2_fixture.store
    built = tmp_path / "built"
    built.mkdir()
    _stage_darwin_handoff(built, "arm64")
    _stage_windows_handoff(built, "x64")
    _stage_windows_handoff(built, "arm64")
    _stage_termux_handoff(built)

    _write_bundle(built / "HermesBundled-2026.5761.123.0-win.msixbundle",
                  name="test.application", publisher="CN=Test",
                  version=WINDOWS_VERSION, arches=["arm64", "x64"])
    _write_bundle(built / "HermesBundled-1.2.3-win-x64.msixbundle",
                  name="test.application", publisher="CN=Test",
                  version=WINDOWS_VERSION, arches=["x64"])
    _write_bundle(built / "HermesBundled-1.2.3-win-arm64.msixbundle",
                  name="test.application", publisher="CN=Test",
                  version=WINDOWS_VERSION, arches=["arm64"])
    (built / "Store-HermesBundled-2026.5761.123.0-win.msixbundle").write_bytes(b"Store fixture")
    handoff.stage(ATTEMPT, RECEIPT_COMMIT, "windows-universal", built, ["*.msixbundle"])

    monkeypatch.setattr(stable, "stable_context", _fake_stable_context())
    stable.main(["stage-receipt", "--receipt", "win32-bundle"], _receipt_env(tmp_path, origin_fixture.base))
    stored, _ = r2_fixture.store[f"releases/tag/{ATTEMPT}/win32-bundle-receipt.json"]
    receipt = json.loads(stored)
    assert all(
        row["artifact"]["url"].endswith("HermesBundled-2026.5761.123.0-win.msixbundle")
        for row in receipt["packages"]
    )

    fetched = tmp_path / "fetched"
    handoff.fetch(ATTEMPT, RECEIPT_COMMIT,
                  ["win32-x64", "win32-arm64", "darwin-arm64", "termux", "windows-universal"],
                  fetched, ["metadata-*.json", "*.msixbundle"])
    manifest = release_artifacts.assemble(
        fetched, "v1.2.3", RECEIPT_COMMIT, origin_fixture.base, tmp_path / "candidates.json",
        smoke_results={name: {"result": "success"} for name in (
            "smoke-darwin-arm64", "smoke-win32-arm64", "smoke-win32-x64", "smoke-termux-aarch64"
        )},
        release_epoch=RELEASE_EPOCH, archive=ATTEMPT, lanes=lane_set.NAMES,
    )
    win_rows = [row for row in manifest["packages"] if row["platform"] == "windows"]
    assert all(row["artifact"]["url"].endswith("HermesBundled-2026.5761.123.0-win.msixbundle") for row in win_rows)
    staged_paths = {item["path"] for item in manifest["files"]}
    assert {
        "HermesBundled-2026.5761.123.0-win.msixbundle",
        "HermesBundled-1.2.3-win-x64.msixbundle",
        "HermesBundled-1.2.3-win-arm64.msixbundle",
        "Store-HermesBundled-2026.5761.123.0-win.msixbundle",
    } <= staged_paths


def test_downloads_page_prefers_single_arch_msixbundle_over_bare_msix_regardless_of_order():
    """Downloads tables advertise signed per-arch .msixbundle as manual installs whenever present,
    while remaining compatible with older bare-.msix releases. The label must not promise in-app
    updates: tag builds carry no channelBuild, and a direct install registers no App Installer
    source, so the updater can only send the user to the next release's bundle."""
    from scripts.releases import downloads_page as dp

    # Order 1: .msixbundle listed before .msix — .msix must NOT clobber .msixbundle.
    names = [
        "releases/tag/rc.1-v0.23.6/HermesBundled-0.23.6-mac-arm64.dmg",
        "releases/tag/rc.1-v0.23.6/HermesBundled-0.23.6-win-x64.msixbundle",
        "releases/tag/rc.1-v0.23.6/HermesBundled-0.23.6-win-x64.msix",
        "releases/tag/rc.1-v0.23.6/HermesBundled-0.23.6-win-arm64.msix",
        "releases/tag/rc.1-v0.23.6/HermesBundled-0.23.6-win-arm64.msixbundle",
        "releases/tag/rc.1-v0.23.6/HermesBundled-2026.7988.2224.0-win.msixbundle",
    ]
    filtered = dp.filter_names_for_version(names, "0.23.6")
    assets = dp.parse_assets(filtered)
    assert assets["HermesBundled"][("win", "x64")] == (
        "releases/tag/rc.1-v0.23.6/HermesBundled-0.23.6-win-x64.msixbundle", "msixbundle",
    )
    assert assets["HermesBundled"][("win", "arm64")] == (
        "releases/tag/rc.1-v0.23.6/HermesBundled-0.23.6-win-arm64.msixbundle", "msixbundle",
    )
    rows = dict(dp.table_rows(assets))["Hermes Desktop"]
    win_rows = [row for row in rows if row[0] == "Windows"]
    assert win_rows and all("MSIXBUNDLE" in row[2] and "manual" in row[2] for row in win_rows)
    assert not any("in-app" in row[2] for row in win_rows)

    # Historical release with bare .msix only stays intact.
    legacy = dp.parse_assets(dp.filter_names_for_version([
        "releases/tag/v0.22.0/HermesBundled-0.22.0-win-x64.msix",
        "releases/tag/v0.22.0/HermesBundled-0.22.0-win-arm64.msix",
    ], "0.22.0"))
    assert legacy["HermesBundled"][("win", "x64")][1] == "msix"
    assert legacy["HermesBundled"][("win", "arm64")][1] == "msix"


def test_channel_artifacts_assemble_validates_per_arch_bundles_and_rejects_incomplete(tmp_path: Path):
    """channel_artifacts.assemble selects the universal bundle for manifests/feeds, validates
    single-arch bundles when local_bytes=True, and rejects incomplete 2-of-3 sets."""
    import hashlib
    from scripts.bundles.channel_artifacts import assemble
    from scripts.releases import channel_releases

    identity = channel_releases.product_identity("v2.0.0")
    request = {
        "schema": 1,
        "buildId": "1" * 32,
        "channel": "released",
        "sequence": 1,
        "commit": "a" * 40,
        "sourceVersion": "2.0.0",
        "version": "2.0.0",
        "windowsVersion": "2.0.0.0",
        "releaseTag": "v2.0.0",
        "repository": "NousResearch/hermes-agent",
        "publicBase": "https://cdn.example",
        "identity": identity,
        "bundleEnv": {},
    }

    product = identity["artifactNamePascal"]
    mac_zip = tmp_path / f"{product}-2.0.0-mac-arm64.zip"
    mac_dmg = tmp_path / f"{product}-2.0.0-mac-arm64.dmg"
    mac_zip.write_bytes(b"zip")
    mac_dmg.write_bytes(b"dmg")
    (tmp_path / (mac_zip.name + ".blockmap")).write_bytes(b"bm1")
    (tmp_path / (mac_dmg.name + ".blockmap")).write_bytes(b"bm2")

    univ = tmp_path / f"{product}-2.0.0.0-win.msixbundle"
    x64 = tmp_path / f"{product}-2.0.0-win-x64.msixbundle"
    arm64 = tmp_path / f"{product}-2.0.0-win-arm64.msixbundle"
    _write_bundle(univ, name=identity["msixAppIdWithOrg"], publisher="CN=Fixture", version="2.0.0.0", arches=["arm64", "x64"])
    _write_bundle(x64, name=identity["msixAppIdWithOrg"], publisher="CN=Fixture", version="2.0.0.0", arches=["x64"])
    _write_bundle(arm64, name=identity["msixAppIdWithOrg"], publisher="CN=Fixture", version="2.0.0.0", arches=["arm64"])

    def receipt_for(p: Path) -> dict:
        data = p.read_bytes()
        return {"path": p.name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}

    base_files = {
        p.name: receipt_for(p)
        for p in (mac_zip, mac_dmg, tmp_path / (mac_zip.name + ".blockmap"), tmp_path / (mac_dmg.name + ".blockmap"), univ)
    }
    packages = [
        {"platform": "macos", "arch": "arm64", "identity": identity["appId"], "version": "2.0.0",
         "teamId": "ABCDEFGHIJ", "filename": mac_zip.name},
        {"platform": "windows", "arch": "x64", "identity": identity["msixAppIdWithOrg"], "version": "2.0.0.0",
         "publisher": "CN=Fixture", "applicationId": identity["appNamePascal"]},
        {"platform": "windows", "arch": "arm64", "identity": identity["msixAppIdWithOrg"], "version": "2.0.0.0",
         "publisher": "CN=Fixture", "applicationId": identity["appNamePascal"]},
    ]

    # Complete 3-bundle set succeeds and points manifest/appinstaller at universal bundle.
    full_files = {**base_files, x64.name: receipt_for(x64), arm64.name: receipt_for(arm64)}
    manifest, feeds = assemble(request, {"files": full_files, "packages": packages}, tmp_path, artifact_prefix="releases/tag/v2.0.0/")
    win_pkgs = [p for p in manifest["packages"] if p["platform"] == "win32"]
    assert all(p["artifact"]["key"] == f"releases/tag/v2.0.0/{univ.name}" for p in win_pkgs)
    assert any(univ.name in f.read_text(encoding="utf-8") for f in feeds if f.name.endswith(".appinstaller"))

    # Incomplete 2-of-3 set (missing arm64) is rejected loudly.
    with pytest.raises(ValueError, match="Incomplete"):
        assemble(request, {"files": {**base_files, x64.name: receipt_for(x64)}, "packages": packages},
                 tmp_path, artifact_prefix="releases/tag/v2.0.0/")

    # Corrupted per-arch bundle (wrong arch inside x64 bundle) is rejected when local_bytes=True.
    _write_bundle(x64, name=identity["msixAppIdWithOrg"], publisher="CN=Fixture", version="2.0.0.0", arches=["arm64"])
    full_files[x64.name] = receipt_for(x64)
    with pytest.raises(ValueError, match="architecture"):
        assemble(request, {"files": full_files, "packages": packages}, tmp_path, artifact_prefix="releases/tag/v2.0.0/")
