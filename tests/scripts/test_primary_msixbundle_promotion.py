"""Behavior contracts for primary single-arch .msixbundle sideload promotion (PR 8).

Verifies:
- bundle_carries_sideload_autoupdate() validates exact (channel feed URI, identity,
  publisher, version, arch, <OnLaunch>) inside a single-arch .msixbundle's nested .msix.
- StableDownloads promotes unversioned releases/win32/stable/HermesBundled-win-{x64,arm64}.msixbundle
  ONLY when the candidate carries exact-digest uap13-verified per-arch bundles, and refuses
  to promote unbound or canary-bound bundles while leaving stable.appinstaller intact.
- R2 pruner protects both stable per-arch .msixbundle aliases.
- downloads_page renders "MSIXBUNDLE" when windowsAutoUpdate binds the manifest's exact digests,
  and retains "MSIXBUNDLE (manual; in-app updates)" for unbound per-arch bundles.
"""
from __future__ import annotations

import hashlib
import io
import json
import urllib.request
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import pytest

from tests.scripts.test_release_r2 import r2_server as _r2_server
from tests.scripts.test_stable_release import https_origin as _https_origin

r2_fixture = _r2_server
origin_fixture = _https_origin


def _build_nested_arch_bundle(
    dest: Path,
    *,
    identity: str,
    publisher: str,
    version: str,
    arch: str,
    feed_uri: str | None = None,
    include_on_launch: bool = True,
) -> bytes:
    """Build a realistic single-arch .msixbundle holding a nested ZIP_STORED .msix."""
    inner_buf = io.BytesIO()
    with zipfile.ZipFile(inner_buf, "w", compression=zipfile.ZIP_STORED) as msix:
        uap13_ns = ' xmlns:uap13="http://schemas.microsoft.com/appx/manifest/uap/windows10/13"' if feed_uri else ""
        auto_upd = (
            '\n    <uap13:AutoUpdate>\n'
            '      <uap13:AppInstaller File="app\\resources\\Update.appinstaller" />\n'
            '    </uap13:AutoUpdate>'
            if feed_uri
            else ""
        )
        msix.writestr(
            "AppxManifest.xml",
            f'<?xml version="1.0" encoding="utf-8"?>\n'
            f'<Package xmlns="http://schemas.microsoft.com/appx/manifest/foundation/windows10"{uap13_ns}>\n'
            f'  <Identity Name="{identity}" Publisher="{publisher}" Version="{version}" ProcessorArchitecture="{arch}" />\n'
            f'  <Properties><DisplayName>Hermes</DisplayName>{auto_upd}\n  </Properties>\n'
            f'</Package>\n',
        )
        if feed_uri:
            on_launch = '<UpdateSettings><OnLaunch HoursBetweenUpdateChecks="12" /></UpdateSettings>' if include_on_launch else ""
            msix.writestr(
                "app/resources/Update.appinstaller",
                f'<?xml version="1.0" encoding="utf-8"?>\n'
                f'<AppInstaller xmlns="http://schemas.microsoft.com/appx/appinstaller/2017/2" Uri="{feed_uri}" Version="{version}">\n'
                f'  <MainBundle Name="{identity}" Publisher="{publisher}" Version="{version}" '
                f'Uri="{feed_uri.rsplit("/", 1)[0]}/HermesBundled-{version}-win.msixbundle" />\n'
                f'  {on_launch}\n'
                f'</AppInstaller>\n',
            )

    bundle_manifest = (
        f'<Bundle><Identity Name="{identity}" Publisher="{publisher}" Version="{version}"/>'
        f'<Packages><Package Type="application" Architecture="{arch}" FileName="HermesBundled-win-{arch}.msix"/></Packages></Bundle>'
    )
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_STORED) as bundle:
        bundle.writestr("AppxMetadata/AppxBundleManifest.xml", bundle_manifest)
        bundle.writestr(f"HermesBundled-win-{arch}.msix", inner_buf.getvalue())
    return dest.read_bytes()


def test_bundle_carries_sideload_autoupdate_enforces_exact_channel_identity_version_and_onlaunch(tmp_path: Path):
    from scripts.bundles.release_artifacts import bundle_carries_sideload_autoupdate

    stable_uri = "https://cdn.example/releases/win32/stable/stable.appinstaller"
    canary_uri = "https://cdn.example/releases/win32/canary/canary.appinstaller"
    common = dict(
        identity="NousResearch.HermesBundled",
        publisher="CN=Test",
        version="2026.7988.2224.0",
        arch="x64",
    )

    good = tmp_path / "good-x64.msixbundle"
    _build_nested_arch_bundle(good, **common, feed_uri=stable_uri)
    assert bundle_carries_sideload_autoupdate(good, expected_feed_uri=stable_uri, expected_identity=common["identity"],
                                              expected_publisher=common["publisher"], expected_version=common["version"],
                                              expected_arch="x64") is True

    # Canary feed inside a stable bundle MUST be rejected.
    canary_bound = tmp_path / "canary-bound.msixbundle"
    _build_nested_arch_bundle(canary_bound, **common, feed_uri=canary_uri)
    assert bundle_carries_sideload_autoupdate(canary_bound, expected_feed_uri=stable_uri, expected_identity=common["identity"],
                                              expected_publisher=common["publisher"], expected_version=common["version"],
                                              expected_arch="x64") is False

    # Unbound bundle (no uap13) MUST be rejected.
    unbound = tmp_path / "unbound.msixbundle"
    _build_nested_arch_bundle(unbound, **common, feed_uri=None)
    assert bundle_carries_sideload_autoupdate(unbound, expected_feed_uri=stable_uri, expected_identity=common["identity"],
                                              expected_publisher=common["publisher"], expected_version=common["version"],
                                              expected_arch="x64") is False

    # Missing OnLaunch MUST be rejected.
    no_onlaunch = tmp_path / "no-onlaunch.msixbundle"
    _build_nested_arch_bundle(no_onlaunch, **common, feed_uri=stable_uri, include_on_launch=False)
    assert bundle_carries_sideload_autoupdate(no_onlaunch, expected_feed_uri=stable_uri, expected_identity=common["identity"],
                                              expected_publisher=common["publisher"], expected_version=common["version"],
                                              expected_arch="x64") is False


def test_stable_promotion_publishes_per_arch_aliases_only_when_uap13_digest_bound_and_pruner_protects(
    tmp_path: Path, monkeypatch, r2_fixture, origin_fixture,
):
    """Exact-digest uap13-verified candidates promote releases/win32/stable/HermesBundled-win-{x64,arm64}.msixbundle
    alongside stable.appinstaller and promote downloads_page labels; unbound candidates do not."""
    from scripts.bundles import release_artifacts as artifacts
    from scripts.releases import handoff, lanes as lane_set, r2
    from tests.scripts.test_stable_download_surface import (
        STABLE_APPINSTALLER_KEY,
        STABLE_DMG_KEY,
        STABLE_PAGE_KEY,
        _stage_stable_release,
    )

    monkeypatch.setattr(urllib.request, "urlopen", origin_fixture.opener)
    manifest_unbound, _ = _stage_stable_release(tmp_path / "u", r2_fixture, origin_fixture, version="1.2.3")
    # Unbound universal-only release keeps existing behavior: no per-arch stable aliases written.
    artifacts.promote(manifest_unbound, tmp_path / "promote-unbound", origin_fixture.base)
    x64_alias = r2.channel_msixbundle_key_for("stable", "x64")
    arm64_alias = r2.channel_msixbundle_key_for("stable", "arm64")
    assert x64_alias not in r2_fixture.store
    assert arm64_alias not in r2_fixture.store

    # Build a v1.2.4 candidate carrying uap13-bound x64 + arm64 single-arch .msixbundles.
    manifest_v2, _ = _stage_stable_release(tmp_path / "b", r2_fixture, origin_fixture, version="1.2.4", epoch_offset=10)
    archive = manifest_v2["archive"]
    win_row = next(r for r in manifest_v2["packages"] if r["platform"] == "windows")
    stable_uri = f"{origin_fixture.base}/releases/win32/stable/stable.appinstaller"

    per_arch_bytes: dict[str, bytes] = {}
    per_arch_digests: dict[str, str] = {}
    for arch in ("x64", "arm64"):
        fname = f"HermesBundled-1.2.4-win-{arch}.msixbundle"
        local = tmp_path / fname
        raw = _build_nested_arch_bundle(
            local,
            identity=win_row["identity"],
            publisher=win_row["publisher"],
            version=win_row["version"],
            arch=arch,
            feed_uri=stable_uri,
        )
        sha = hashlib.sha256(raw).hexdigest()
        key = r2.staging_key_for(archive, fname)
        r2_fixture.store[key] = (raw, f'"{sha[:16]}"')
        per_arch_bytes[arch] = raw
        per_arch_digests[arch] = sha
        manifest_v2["files"].append({
            "path": fname,
            "size": len(raw),
            "sha256": sha,
            "url": f"{origin_fixture.base}/{key}",
        })

    # Without windowsAutoUpdate binding, per-arch aliases must NOT be promoted and page keeps manual label.
    artifacts.promote(manifest_v2, tmp_path / "promote-no-attestation", origin_fixture.base)
    assert x64_alias not in r2_fixture.store
    assert arm64_alias not in r2_fixture.store
    page_manual = r2_fixture.store[STABLE_PAGE_KEY][0].decode()
    assert "MSIXBUNDLE (manual install and updates)" in page_manual

    # With exact-digest windowsAutoUpdate attestation, both per-arch aliases promote and page upgrades label.
    manifest_v2["windowsAutoUpdate"] = {
        "channel": "stable",
        "version": win_row["version"],
        "digests": per_arch_digests,
    }
    artifacts.promote(manifest_v2, tmp_path / "promote-bound", origin_fixture.base)
    assert r2_fixture.store[x64_alias][0] == per_arch_bytes["x64"]
    assert r2_fixture.store[arm64_alias][0] == per_arch_bytes["arm64"]
    assert STABLE_APPINSTALLER_KEY in r2_fixture.store
    assert STABLE_DMG_KEY in r2_fixture.store
    page_primary = r2_fixture.store[STABLE_PAGE_KEY][0].decode()
    assert "MSIXBUNDLE (manual install and updates)" not in page_primary
    assert ">MSIXBUNDLE</a>" in page_primary

    # R2 pruner must never delete either stable per-arch .msixbundle alias.
    for key in (x64_alias, arm64_alias):
        r2_fixture.last_modified[key] = "2020-01-01T00:00:00Z"
    r2.prune(keep_days=14, now_epoch=datetime(2026, 11, 30, tzinfo=UTC).timestamp())
    assert x64_alias in r2_fixture.store
    assert arm64_alias in r2_fixture.store
