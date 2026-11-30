"""Behavior contracts for Windows MSIX uap13:AutoUpdate inspection in release_artifacts (PR 8a).

Verifies:
- bundle_carries_sideload_autoupdate() validates exact uap13 XML namespace
  (http://schemas.microsoft.com/appx/manifest/uap/windows10/13), whitespace-delimited
  IgnorableNamespaces membership for the bound prefix, exact channel feed URI,
  expected universal MainBundle/@Uri, identity, publisher, version, architecture,
  and <UpdateSettings><OnLaunch> inside each single-arch .msixbundle's nested .msix.
- Wrong XML namespaces, missing or substring-only IgnorableNamespaces tokens (e.g. uap130),
  wrong MainBundle/@Uri, cross-channel feed URIs, missing OnLaunch, unbound bundles, and
  corrupt ZIPs fail closed (return False).
- assemble() records digest-bound windowsAutoUpdate in release-candidates.json when both
  x64 and arm64 single-arch .msixbundles pass inspection, omits it when either arch fails,
  and leaves downloads_page labels and stable promotion aliases untouched.
"""
from __future__ import annotations

import hashlib
import io
import json
import struct
import zipfile
from pathlib import Path

import pytest

UAP13_NS = "http://schemas.microsoft.com/appx/manifest/uap/windows10/13"


def _build_nested_arch_bundle(
    dest: Path,
    *,
    identity: str,
    publisher: str,
    version: str,
    arch: str,
    feed_uri: str | None = None,
    bundle_uri: str | None = None,
    include_on_launch: bool = True,
    uap13_prefix: str = "uap13",
    uap13_xmlns: str = UAP13_NS,
    ignorable_namespaces: str | None = "uap5 uap10 desktop4 desktop6 uap13",
    inner_manifest_filename: str | None = None,
    inner_zip_member: str | None = None,
) -> bytes:
    """Build a realistic single-arch .msixbundle holding a nested ZIP_STORED .msix."""
    inner_buf = io.BytesIO()
    with zipfile.ZipFile(inner_buf, "w", compression=zipfile.ZIP_STORED) as msix:
        ns_decl = f' xmlns:{uap13_prefix}="{uap13_xmlns}"' if feed_uri else ""
        ign_attr = f' IgnorableNamespaces="{ignorable_namespaces}"' if ignorable_namespaces is not None else ""
        auto_upd = (
            f'\n    <{uap13_prefix}:AutoUpdate>\n'
            f'      <{uap13_prefix}:AppInstaller File="app\\resources\\Update.appinstaller" />\n'
            f'    </{uap13_prefix}:AutoUpdate>'
            if feed_uri
            else ""
        )
        msix.writestr(
            "AppxManifest.xml",
            f'<?xml version="1.0" encoding="utf-8"?>\n'
            f'<Package xmlns="http://schemas.microsoft.com/appx/manifest/foundation/windows10"{ns_decl}{ign_attr}>\n'
            f'  <Identity Name="{identity}" Publisher="{publisher}" Version="{version}" ProcessorArchitecture="{arch}" />\n'
            f'  <Properties><DisplayName>Hermes</DisplayName>{auto_upd}\n  </Properties>\n'
            f'</Package>\n',
        )
        if feed_uri:
            on_launch = '<UpdateSettings><OnLaunch HoursBetweenUpdateChecks="12" /></UpdateSettings>' if include_on_launch else ""
            target_bundle_uri = bundle_uri or f'{feed_uri.rsplit("/", 1)[0]}/HermesBundled-{version}-win.msixbundle'
            msix.writestr(
                "app/resources/Update.appinstaller",
                f'<?xml version="1.0" encoding="utf-8"?>\n'
                f'<AppInstaller xmlns="http://schemas.microsoft.com/appx/appinstaller/2017/2" Uri="{feed_uri}" Version="{version}">\n'
                f'  <MainBundle Name="{identity}" Publisher="{publisher}" Version="{version}" Uri="{target_bundle_uri}" />\n'
                f'  {on_launch}\n'
                f'</AppInstaller>\n',
            )

    manifest_msix = inner_manifest_filename or f"HermesBundled-win-{arch}.msix"
    zip_msix = inner_zip_member or manifest_msix
    bundle_manifest = (
        f'<Bundle><Identity Name="{identity}" Publisher="{publisher}" Version="{version}"/>'
        f'<Packages><Package Type="application" Architecture="{arch}" FileName="{manifest_msix}"/></Packages></Bundle>'
    )
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_STORED) as bundle:
        bundle.writestr("AppxMetadata/AppxBundleManifest.xml", bundle_manifest)
        bundle.writestr(zip_msix, inner_buf.getvalue())
    return dest.read_bytes()


def test_bundle_carries_sideload_autoupdate_strict_namespace_ignorable_and_uri_checks(tmp_path: Path):
    from scripts.bundles.release_artifacts import bundle_carries_sideload_autoupdate

    stable_feed = "https://cdn.example/releases/win32/stable/stable.appinstaller"
    stable_bundle_uri = "https://cdn.example/releases/tag/rc.1-v1.2.4/HermesBundled-2026.7988.2224.0-win.msixbundle"
    canary_feed = "https://cdn.example/releases/win32/canary/canary.appinstaller"
    canary_bundle_uri = "https://cdn.example/releases/win32/canary/HermesBundled-26.1130.14.414-win.msixbundle"
    common = dict(
        identity="NousResearch.HermesBundled",
        publisher="CN=Test",
        version="2026.7988.2224.0",
        arch="x64",
    )
    check_kwargs = dict(
        expected_feed_uri=stable_feed,
        expected_bundle_uri=stable_bundle_uri,
        expected_identity=common["identity"],
        expected_publisher=common["publisher"],
        expected_version=common["version"],
        expected_arch="x64",
    )

    # Valid stable bundle (default prefix uap13) passes.
    good = tmp_path / "good-stable-x64.msixbundle"
    _build_nested_arch_bundle(good, **common, feed_uri=stable_feed, bundle_uri=stable_bundle_uri)
    assert bundle_carries_sideload_autoupdate(good, **check_kwargs) is True

    # Valid bundle using an alternate XML prefix bound to the exact uap13 namespace & listed in IgnorableNamespaces passes.
    alt_prefix = tmp_path / "alt-prefix.msixbundle"
    _build_nested_arch_bundle(
        alt_prefix,
        **common,
        feed_uri=stable_feed,
        bundle_uri=stable_bundle_uri,
        uap13_prefix="au13",
        ignorable_namespaces="uap5 au13",
    )
    assert bundle_carries_sideload_autoupdate(alt_prefix, **check_kwargs) is True

    # Valid canary bundle with MakeAppx OPC percent-encoded '+' (%2B) in ZIP member name passes.
    good_canary = tmp_path / "good-canary-arm64.msixbundle"
    _build_nested_arch_bundle(
        good_canary,
        identity="NousResearch.HermesBundledCanary",
        publisher="CN=Test",
        version="26.1130.14.414",
        arch="arm64",
        feed_uri=canary_feed,
        bundle_uri=canary_bundle_uri,
        inner_manifest_filename="HermesBundled-0.23.5+canary.20261130T140414Z-win-arm64.msix",
        inner_zip_member="HermesBundled-0.23.5%2Bcanary.20261130T140414Z-win-arm64.msix",
    )
    assert bundle_carries_sideload_autoupdate(
        good_canary,
        expected_feed_uri=canary_feed,
        expected_bundle_uri=canary_bundle_uri,
        expected_identity="NousResearch.HermesBundledCanary",
        expected_publisher="CN=Test",
        expected_version="26.1130.14.414",
        expected_arch="arm64",
    ) is True

    # Wrong XML namespace on AutoUpdate/AppInstaller MUST be rejected.
    wrong_ns = tmp_path / "wrong-ns.msixbundle"
    _build_nested_arch_bundle(
        wrong_ns,
        **common,
        feed_uri=stable_feed,
        bundle_uri=stable_bundle_uri,
        uap13_xmlns="http://schemas.microsoft.com/appx/manifest/uap/windows10/12",
    )
    assert bundle_carries_sideload_autoupdate(wrong_ns, **check_kwargs) is False

    # Missing IgnorableNamespaces token (or substring-only decoy like uap130) MUST be rejected.
    missing_ign = tmp_path / "missing-ignorable.msixbundle"
    _build_nested_arch_bundle(
        missing_ign,
        **common,
        feed_uri=stable_feed,
        bundle_uri=stable_bundle_uri,
        ignorable_namespaces="uap5 uap10 desktop4 desktop6",
    )
    assert bundle_carries_sideload_autoupdate(missing_ign, **check_kwargs) is False

    decoy_ign = tmp_path / "decoy-ignorable.msixbundle"
    _build_nested_arch_bundle(
        decoy_ign,
        **common,
        feed_uri=stable_feed,
        bundle_uri=stable_bundle_uri,
        ignorable_namespaces="uap5 uap130",
    )
    assert bundle_carries_sideload_autoupdate(decoy_ign, **check_kwargs) is False

    # Wrong MainBundle/@Uri (e.g. canary path inside stable) MUST be rejected.
    wrong_bundle_uri = tmp_path / "wrong-bundle-uri.msixbundle"
    _build_nested_arch_bundle(
        wrong_bundle_uri,
        **common,
        feed_uri=stable_feed,
        bundle_uri="https://cdn.example/releases/win32/canary/HermesBundled-2026.7988.2224.0-win.msixbundle",
    )
    assert bundle_carries_sideload_autoupdate(wrong_bundle_uri, **check_kwargs) is False

    # Cross-channel feed URI, missing OnLaunch, unbound bundle, and corrupt ZIP fail closed.
    wrong_feed = tmp_path / "wrong-feed.msixbundle"
    _build_nested_arch_bundle(wrong_feed, **common, feed_uri=canary_feed, bundle_uri=stable_bundle_uri)
    assert bundle_carries_sideload_autoupdate(wrong_feed, **check_kwargs) is False

    no_onlaunch = tmp_path / "no-onlaunch.msixbundle"
    _build_nested_arch_bundle(no_onlaunch, **common, feed_uri=stable_feed, bundle_uri=stable_bundle_uri, include_on_launch=False)
    assert bundle_carries_sideload_autoupdate(no_onlaunch, **check_kwargs) is False

    unbound = tmp_path / "unbound.msixbundle"
    _build_nested_arch_bundle(unbound, **common, feed_uri=None)
    assert bundle_carries_sideload_autoupdate(unbound, **check_kwargs) is False

    corrupt = tmp_path / "corrupt.msixbundle"
    corrupt.write_bytes(b"not-a-zip")
    assert bundle_carries_sideload_autoupdate(corrupt, **check_kwargs) is False


_MANIFEST = (
    b'<?xml version="1.0" encoding="utf-8"?>\n<Package xmlns="http://schemas.microsoft.com/appx/manifest/foundation/windows10"'
    b' xmlns:uap13="http://schemas.microsoft.com/appx/manifest/uap/windows10/13" IgnorableNamespaces="uap13">'
    b'<Properties><uap13:AutoUpdate><uap13:AppInstaller File="Update.appinstaller"/></uap13:AutoUpdate></Properties></Package>'
)


def _package(members: dict[str, bytes], compression: int = zipfile.ZIP_STORED) -> bytearray:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=compression) as package:
        for name, data in members.items():
            package.writestr(name, data)
    return bytearray(buf.getvalue())


def _set_both_headers(raw: bytearray, offset: int, value: int) -> bytearray:
    """Set a 2-byte field of the first local header and the last central-directory entry alike."""
    struct.pack_into("<H", raw, offset - 2, value)
    struct.pack_into("<H", raw, raw.rfind(b"PK\x01\x02") + offset, value)
    return raw


def _corrupt_deflate() -> bytearray:
    raw = _package({"AppxManifest.xml": _MANIFEST * 50}, zipfile.ZIP_DEFLATED)
    body = 30 + len("AppxManifest.xml")
    for i in range(body + 4, body + 40):
        raw[i] ^= 0xFF
    return raw


def _corrupt_lzma(name: str) -> bytearray:
    """MakeAppx only stores or deflates; an LZMA part with a corrupt stream raises LZMAError if decoded."""
    noise = b"".join(hashlib.sha256(i.to_bytes(2, "little")).digest() for i in range(200))  # incompressible
    raw = _package({name: noise}, zipfile.ZIP_LZMA)
    body = 30 + len(name)
    for i in range(body + 20, body + 60):
        raw[i] ^= 0xFF
    return raw


def _non_utf8_member_name() -> bytearray:
    raw = _package({"AppxManifest.xml": _MANIFEST, "zzzz": b"x"})
    entry = raw.rfind(b"PK\x01\x02")
    struct.pack_into("<H", raw, entry + 8, struct.unpack_from("<H", raw, entry + 8)[0] | 0x800)
    raw[entry + 46:entry + 50] = b"\xff\xfe\xfd\xfc"
    return raw


@pytest.mark.parametrize("package", [
    pytest.param(_corrupt_deflate, id="corrupt-deflate-stream"),
    pytest.param(lambda: _set_both_headers(_package({"AppxManifest.xml": _MANIFEST}), 10, 99), id="unsupported-method"),
    pytest.param(lambda: _set_both_headers(_package({"AppxManifest.xml": _MANIFEST}), 8, 0x1), id="encrypted-member"),
    pytest.param(_non_utf8_member_name, id="non-utf8-member-name"),
    pytest.param(lambda: _package({"AppxManifest.xml": b'<?xml version="1.0" encoding="x-nope"?><Package/>'}), id="unknown-xml-encoding"),
    pytest.param(lambda: _package({"AppxManifest.xml": b'<?xml version="1.0" encoding="shift_jis"?><Package/>'}), id="multibyte-xml-encoding"),
    pytest.param(lambda: _package({"AppxManifest.xml": b"<Package"}), id="malformed-xml"),
    pytest.param(lambda: _corrupt_lzma("AppxManifest.xml"), id="lzma-part"),
])
def test_a_malformed_nested_package_is_a_false_verdict_not_an_exception(tmp_path: Path, package):
    """Inspection is advisory: a package it cannot read omits the record instead of aborting assembly."""
    from scripts.bundles.release_artifacts import bundle_carries_sideload_autoupdate

    bundle = tmp_path / "malformed.msixbundle"
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_STORED) as outer:
        outer.writestr("AppxMetadata/AppxBundleManifest.xml",
                       '<Bundle><Identity Name="N" Publisher="P" Version="1.0.0.0"/>'
                       '<Packages><Package Type="application" Architecture="x64" FileName="a.msix"/></Packages></Bundle>')
        outer.writestr("a.msix", bytes(package()))
    assert bundle_carries_sideload_autoupdate(
        bundle, expected_feed_uri="f", expected_bundle_uri="b", expected_identity="N",
        expected_publisher="P", expected_version="1.0.0.0", expected_arch="x64") is False


def test_a_bundle_part_in_a_codec_makeappx_never_uses_is_a_false_verdict(tmp_path: Path):
    from scripts.bundles.release_artifacts import bundle_carries_sideload_autoupdate

    bundle = tmp_path / "lzma-bundle.msixbundle"
    bundle.write_bytes(bytes(_corrupt_lzma("AppxMetadata/AppxBundleManifest.xml")))
    assert bundle_carries_sideload_autoupdate(
        bundle, expected_feed_uri="f", expected_bundle_uri="b", expected_identity="N",
        expected_publisher="P", expected_version="1.0.0.0", expected_arch="x64") is False


def _run_assemble(case_dir: Path, *, tag: str, archive: str, win_ver: str, feed_uri: str,
                  bundle_uri: str, arm64_bound: bool = True) -> dict:
    """Stage a windows-only candidate (universal + both per-arch bundles) and assemble it."""
    from scripts.bundles import release_artifacts as artifacts
    from scripts.releases import handoff

    commit = "a" * 40
    identity = "NousResearch.HermesBundled"
    publisher = "CN=Test"
    universal_name = f"HermesBundled-{win_ver}-win.msixbundle"
    case_dir.mkdir(parents=True, exist_ok=True)
    win_files: list[dict] = []
    uni = case_dir / universal_name
    uni.write_bytes(b"universal-placeholder")
    win_files.append({"path": universal_name, "size": uni.stat().st_size, "sha256": hashlib.sha256(uni.read_bytes()).hexdigest()})

    for arch in ("x64", "arm64"):
        fname = f"HermesBundled-1.2.4-win-{arch}.msixbundle"
        raw = _build_nested_arch_bundle(
            case_dir / fname,
            identity=identity,
            publisher=publisher,
            version=win_ver,
            arch=arch,
            feed_uri=feed_uri if (arch == "x64" or arm64_bound) else None,
            bundle_uri=bundle_uri,
        )
        win_files.append({"path": fname, "size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})

        meta_name = f"metadata-windows-{arch}.json"
        meta_bytes = json.dumps({
            "platform": "windows",
            "arch": arch,
            "tag": tag,
            "commit": commit,
            "identity": identity,
            "publisher": publisher,
            "version": win_ver,
            "executableVersion": win_ver,
            "applicationId": "HermesAgent",
            "filename": universal_name,
        }).encode("utf-8")
        (case_dir / meta_name).write_bytes(meta_bytes)
        leg_receipt = {
            "schema": 1,
            "tag": archive,
            "commit": commit,
            "name": f"win32-{arch}",
            "files": [{"path": meta_name, "size": len(meta_bytes), "sha256": hashlib.sha256(meta_bytes).hexdigest()}],
        }
        (case_dir / handoff.receipt_name(f"win32-{arch}")).write_text(json.dumps(leg_receipt), encoding="utf-8")

    uni_receipt = {
        "schema": 1,
        "tag": archive,
        "commit": commit,
        "name": "windows-universal",
        "files": win_files,
    }
    (case_dir / handoff.receipt_name("windows-universal")).write_text(json.dumps(uni_receipt), encoding="utf-8")
    return artifacts.assemble(
        case_dir,
        tag,
        commit,
        "https://cdn.example",
        case_dir / "release-candidates.json",
        smoke_results={
            "smoke-darwin-arm64": {"result": "skipped"},
            "smoke-win32-x64": {"result": "success"},
            "smoke-win32-arm64": {"result": "success"},
        },
        release_epoch=1795800000,
        archive=archive,
        lanes=("windows",),
    )


def test_assemble_records_windows_autoupdate_only_when_both_arches_pass_without_flipping_downloads(
    tmp_path: Path, monkeypatch,
):
    from scripts.releases import downloads_page, r2

    uploaded: list[tuple[str, str]] = []
    monkeypatch.setattr(r2, "put", lambda *, tag, key, file, **kwargs: uploaded.append((tag, key)))

    public_base = "https://cdn.example"
    archive = "rc.1-v1.2.4"
    win_ver = "2026.7937.1200.0"
    stable = dict(
        tag="v1.2.4",
        archive=archive,
        win_ver=win_ver,
        feed_uri=f"{public_base}/releases/win32/stable/stable.appinstaller",
        bundle_uri=f"{public_base}/releases/tag/{archive}/HermesBundled-{win_ver}-win.msixbundle",
    )

    # Both arches bound -> windowsAutoUpdate records exact per-arch digests, while downloads_page keeps manual label.
    manifest_bound = _run_assemble(tmp_path / "both-bound", **stable)
    by_name = {item["path"]: item for item in manifest_bound["files"]}
    assert manifest_bound["windowsAutoUpdate"] == {
        "channel": "stable",
        "version": win_ver,
        "digests": {
            "x64": by_name["HermesBundled-1.2.4-win-x64.msixbundle"]["sha256"],
            "arm64": by_name["HermesBundled-1.2.4-win-arm64.msixbundle"]["sha256"],
        },
    }
    rendered = downloads_page.render_channel_page_from_manifest(manifest_bound, public_base)
    assert "MSIXBUNDLE (manual install and updates)" in rendered

    # Missing binding on arm64 -> windowsAutoUpdate omitted completely (all-or-nothing).
    manifest_partial = _run_assemble(tmp_path / "arm64-unbound", **stable, arm64_bound=False)
    assert "windowsAutoUpdate" not in manifest_partial


@pytest.mark.parametrize("bound_to", ["stable", "canary"])
def test_assemble_gives_a_commit_claim_no_windows_autoupdate_record(tmp_path: Path, monkeypatch, bound_to: str):
    """A commit claim runs the stable pipeline on its own ``commit.<stamp>-vX.Y.Z`` tag and its
    Windows lane stages both per-arch bundles, but it publishes to no channel, so there is no
    feed to inspect against: the candidate assembles with no ``windowsAutoUpdate`` record."""
    from scripts.releases import r2
    from scripts.releases.stable import release_windows_version

    monkeypatch.setattr(r2, "put", lambda *, tag, key, file, **kwargs: None)
    tag = "commit.20261130T120000Z-v1.2.4"
    win_ver = release_windows_version(tag, None)
    universal = f"HermesBundled-{win_ver}-win.msixbundle"
    manifest = _run_assemble(
        tmp_path / "commit-claim",
        tag=tag,
        archive=tag,
        win_ver=win_ver,
        # Bound to that channel's feed and bundle, so a commit tag mapped to it would record one.
        feed_uri=f"https://cdn.example/releases/win32/{bound_to}/{bound_to}.appinstaller",
        bundle_uri=(f"https://cdn.example/releases/win32/canary/{universal}" if bound_to == "canary"
                    else f"https://cdn.example/releases/tag/{tag}/{universal}"),
    )
    assert {row["platform"] for row in manifest["packages"]} == {"windows"}
    assert "windowsAutoUpdate" not in manifest
