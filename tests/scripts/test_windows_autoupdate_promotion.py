"""Behavior contracts for VM-gated primary per-arch Windows .msixbundle promotion (PR 8b).

Verifies Council 3's exact-artifact acceptance invariant end to end:
- Only a candidate whose receipt-bound ``windowsAutoUpdate`` metadata matches an exact
  reviewed ``(channel, version, x64 sha256, arm64 sha256)`` VM proof covering both
  architectures flips download labels to ``MSIXBUNDLE (automatic updates)`` and advances
  mutable ``releases/win32/<channel>/HermesBundled-win-{x64,arm64}.msixbundle`` aliases.
- Any newer candidate with valid ``uap13:AutoUpdate`` XML and a new digest that lacks a
  matching reviewed VM proof retains ``MSIXBUNDLE (manual install and updates)`` on both
  rendering paths (``downloads_page.py`` and ``render-builds-table.py``) and leaves the
  primary Windows aliases unadvanced.
- Mutable Windows aliases carry ``Cache-Control: no-store``, reject downgrades / cross-channel
  overwrites / same-version different-artifact swaps, fail closed on public read-back mismatch,
  and are protected by both ``r2.stale_feed_bundle_keys`` and ``r2.prune``.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import urllib.request
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import pytest

from scripts.bundles import msix_autoupdate, release_artifacts as artifacts
from scripts.releases import downloads_page, handoff, lanes as lane_set, r2
from tests.scripts.test_release_darwin import _inputs, base64_sha512
from tests.scripts.test_windows_autoupdate_inspection import _build_nested_arch_bundle

pytest_plugins = ("tests.scripts.test_release_r2", "tests.scripts.test_stable_release")

STABLE_X64_ALIAS = "releases/win32/stable/HermesBundled-win-x64.msixbundle"
STABLE_ARM64_ALIAS = "releases/win32/stable/HermesBundled-win-arm64.msixbundle"
CANARY_X64_ALIAS = "releases/win32/canary/HermesBundled-win-x64.msixbundle"
CANARY_ARM64_ALIAS = "releases/win32/canary/HermesBundled-win-arm64.msixbundle"
STABLE_APPINSTALLER_KEY = "releases/win32/stable/stable.appinstaller"
STABLE_PAGE_KEY = "releases/stable/index.html"
SMOKE_RESULTS = {
    name: {"result": "success"}
    for name in ("smoke-darwin-arm64", "smoke-win32-arm64", "smoke-win32-x64")
}
BASE_EPOCH = 1_787_965_323


def _load_render_builds_table():
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("render_builds_table_pr8b", root / "scripts/render-builds-table.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _OriginServingStaleKey(dict):
    """The public origin's view of the bucket, serving an old size for one key only."""

    def __init__(self, bucket: dict, stale_key: str):
        super().__init__()
        self.bucket = bucket
        self.stale_key = stale_key

    def get(self, key, default=None):
        if key == self.stale_key:
            return (b"stale cached alias", '"cdn"')
        return self.bucket.get(key, default)


def _proof_registry_for(manifest: dict, *, verified_on: list[str] | None = None) -> dict:
    info = manifest["windowsAutoUpdate"]
    return {
        "schema": 1,
        "proofs": [
            {
                "channel": info["channel"],
                "version": info["version"],
                "digests": dict(info["digests"]),
                "verifiedOn": list(
                    verified_on if verified_on is not None else ["win11-26300-x64", "win11-26300-arm64"]
                ),
            }
        ],
    }


def _stage_full_release_with_per_arch_bundles(
    tmp_path: Path,
    server,
    origin,
    *,
    channel: str,
    version: str,
    tag: str,
    archive: str,
    windows_version: str,
    epoch: int,
    salt: str = "",
) -> tuple[dict, dict[str, bytes]]:
    import hermes_yaml

    commit = "a" * 40
    base = origin.base
    origin.store = server.store

    built = tmp_path / f"built-{archive}-{salt or 'a'}"
    built.mkdir(parents=True, exist_ok=True)

    mac_id = "com.nousresearch.hermes-bundled" if channel == "stable" else "com.nousresearch.hermes-bundled-canary"
    win_id = "NousResearch.HermesBundled" if channel == "stable" else "NousResearch.HermesBundledCanary"
    mac_feed_leg = f"arm64-{channel}-mac.yml"

    zip_name = f"HermesBundled-{version}-mac-arm64.zip"
    dmg_name = f"HermesBundled-{version}-mac-arm64.dmg"
    zip_data = f"zip payload {archive} {salt}".encode()
    dmg_data = f"dmg payload {archive} {salt}".encode()
    (built / zip_name).write_bytes(zip_data)
    (built / dmg_name).write_bytes(dmg_data)
    (built / mac_feed_leg).write_text(
        hermes_yaml.safe_dump(
            {
                "version": version,
                "files": [
                    {"url": zip_name, "size": len(zip_data), "sha512": base64_sha512(zip_data)},
                    {"url": dmg_name, "size": len(dmg_data), "sha512": base64_sha512(dmg_data)},
                ],
                "path": zip_name,
                "sha512": base64_sha512(zip_data),
                "releaseDate": "2026-12-01T00:00:00Z",
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (built / "metadata-macos-arm64.json").write_text(
        json.dumps({
            "platform": "macos",
            "arch": "arm64",
            "tag": tag,
            "commit": commit,
            "identity": mac_id,
            "version": version,
            "teamId": "ABCDEFGHIJ",
            "filename": zip_name,
        }),
        encoding="utf-8",
    )
    handoff.stage(archive, commit, "darwin-arm64", built, [zip_name, dmg_name, "metadata-macos-arm64.json", mac_feed_leg])

    for arch in ("x64", "arm64"):
        msix_name = f"HermesBundled-{version}-win-{arch}.msix"
        (built / msix_name).write_bytes(f"msix {archive} {arch} {salt}".encode())
        (built / f"metadata-windows-{arch}.json").write_text(
            json.dumps({
                "platform": "windows",
                "arch": arch,
                "tag": tag,
                "commit": commit,
                "identity": win_id,
                "publisher": "CN=Test",
                "applicationId": "HermesBundled" if channel == "stable" else "HermesBundledCanary",
                "version": windows_version,
                "executableVersion": windows_version,
            }),
            encoding="utf-8",
        )
        handoff.stage(archive, commit, f"win32-{arch}", built, [msix_name, f"metadata-windows-{arch}.json"])

    universal_name = f"HermesBundled-{windows_version}-win.msixbundle"
    with zipfile.ZipFile(built / universal_name, "w") as zf:
        zf.writestr(
            "AppxMetadata/AppxBundleManifest.xml",
            f'<Bundle><Identity Name="{win_id}" Publisher="CN=Test" Version="{windows_version}"/>'
            '<Packages><Package Type="application" Architecture="arm64"/>'
            '<Package Type="application" Architecture="x64"/></Packages></Bundle>',
        )
        zf.writestr("salt.txt", f"{archive}:{salt}")

    feed_uri = f"{base}/releases/win32/{channel}/{channel}.appinstaller"
    bundle_uri = (
        f"{base}/releases/win32/canary/{universal_name}"
        if channel == "canary"
        else f"{base}/releases/tag/{archive}/{universal_name}"
    )
    per_arch_bytes: dict[str, bytes] = {}
    for arch in ("x64", "arm64"):
        arch_name = f"HermesBundled-{version}-win-{arch}.msixbundle"
        dest = built / arch_name
        _build_nested_arch_bundle(
            dest,
            identity=win_id,
            publisher="CN=Test",
            version=windows_version,
            arch=arch,
            feed_uri=feed_uri,
            bundle_uri=bundle_uri,
            inner_manifest_filename=f"HermesBundled-{version}{salt}-win-{arch}.msix",
        )
        per_arch_bytes[arch] = dest.read_bytes()

    if channel == "stable":
        (built / f"Store-{universal_name}").write_bytes(b"store bundle fixture")
    verdict = msix_autoupdate.record(built)
    assert verdict is not None
    handoff.stage(archive, commit, "windows-universal", built, ["*.msixbundle", msix_autoupdate.VERDICT_NAME])

    fetched = tmp_path / f"fetched-{archive}-{salt or 'a'}"
    handoff.fetch(
        archive,
        commit,
        ["win32-x64", "win32-arm64", "darwin-arm64", "windows-universal"],
        fetched,
        ["metadata-*.json", msix_autoupdate.VERDICT_NAME],
    )
    lanes = lane_set.DEFAULT if channel == "stable" else ("windows", "macos-arm64")
    manifest = artifacts.assemble(
        fetched,
        tag,
        commit,
        base,
        tmp_path / f"candidates-{archive}-{salt or 'a'}.json",
        smoke_results=SMOKE_RESULTS,
        release_epoch=epoch,
        archive=archive,
        lanes=lanes,
    )
    assert "windowsAutoUpdate" in manifest
    return manifest, per_arch_bytes


_PROOF_TAGS = {"stable": "v0.23.5", "canary": "canary.20261201T024413Z-v0.23.5"}


def _manifest_for_proof(proof: dict) -> dict:
    """The receipt-bound candidate manifest a VM proof names: its channel, version and digests."""
    tag = _PROOF_TAGS[proof["channel"]]
    return {
        "tag": tag,
        "archive": tag,
        "packages": [{"platform": "windows", "arch": arch, "version": proof["version"]} for arch in ("x64", "arm64")],
        "files": [
            {"path": f"HermesBundled-0.23.5-win-{arch}.msixbundle", "sha256": proof["digests"][arch]}
            for arch in ("x64", "arm64")
        ],
        "windowsAutoUpdate": {"channel": proof["channel"], "version": proof["version"], "digests": dict(proof["digests"])},
    }


def test_committed_vm_proofs_registry_entries_open_the_gate_and_it_fails_closed(tmp_path: Path):
    """Every checked-in VM proof opens the gate for the exact candidate it names; the gate fails
    closed on a new digest, another version, packages or a channel that disagree with
    windowsAutoUpdate, cross-channel reuse, a file-receipt mismatch, a single-arch proof, another
    registry schema, or bad JSON."""
    registry = msix_autoupdate.load_vm_proofs()
    assert isinstance(registry, dict) and registry["schema"] == 1 and isinstance(registry["proofs"], list)
    for proof in registry["proofs"]:
        assert msix_autoupdate.has_verified_windows_autoupdate(_manifest_for_proof(proof)) is True, proof["version"]

    proof = {
        "channel": "canary",
        "version": "26.1201.2.4413",
        "digests": {"x64": "a" * 64, "arm64": "b" * 64},
        "verifiedOn": ["win11-26300-x64", "win11-26300-arm64"],
    }
    proofs = {"schema": 1, "proofs": [proof]}
    manifest = _manifest_for_proof(proof)
    assert msix_autoupdate.has_verified_windows_autoupdate(manifest, proofs=proofs) is True

    # Unitalk Light is a different product and must not be mistaken for a second
    # copy of the full app's x64 receipt; the digest and two-architecture proof
    # requirements for the full app remain unchanged.
    unitalk = {
        **manifest,
        "files": [
            {"path": f"Unitalk-0.23.5-win-{arch}.msixbundle", "sha256": proof["digests"][arch]}
            for arch in ("x64", "arm64")
        ] + [{"path": "UnitalkLight-0.23.5-win-x64.msixbundle", "sha256": "c" * 64}],
    }
    assert msix_autoupdate.has_verified_windows_autoupdate(unitalk, proofs=proofs) is True
    assert msix_autoupdate.has_verified_windows_autoupdate(unitalk, proofs={"schema": 1, "proofs": []}) is False
    assets = downloads_page.parse_assets([item["path"] for item in unitalk["files"]])
    manual = downloads_page.table_rows(assets)
    verified = downloads_page.table_rows(assets, windows_autoupdate_verified=True)
    assert [title for title, _ in manual] == ["Unitalk Desktop", "Unitalk Light (remote-only client)"]
    assert all("manual" in row[2] for _, rows in manual for row in rows)
    assert all("automatic" in row[2] for row in verified[0][1])
    assert all("manual" in row[2] for row in verified[1][1])

    # New digest with valid XML metadata but no matching VM proof -> False.
    new_digest = {
        **manifest,
        "files": [
            {"path": manifest["files"][0]["path"], "sha256": "1" * 64},
            manifest["files"][1],
        ],
        "windowsAutoUpdate": {
            **manifest["windowsAutoUpdate"],
            "digests": {"x64": "1" * 64, "arm64": proof["digests"]["arm64"]},
        },
    }
    assert msix_autoupdate.has_verified_windows_autoupdate(new_digest, proofs=proofs) is False

    # The same digests claimed for another version -> False.
    other_version = _manifest_for_proof({**proof, "version": "26.1201.3.0"})
    assert msix_autoupdate.has_verified_windows_autoupdate(other_version, proofs=proofs) is False

    # Packages built at another version than windowsAutoUpdate records -> False.
    package_version = {
        **manifest,
        "packages": [{**row, "version": "26.1201.3.0"} for row in manifest["packages"]],
    }
    assert msix_autoupdate.has_verified_windows_autoupdate(package_version, proofs=proofs) is False

    # windowsAutoUpdate naming another channel than the tag -> False.
    record_channel = {**manifest, "windowsAutoUpdate": {**manifest["windowsAutoUpdate"], "channel": "stable"}}
    assert msix_autoupdate.has_verified_windows_autoupdate(record_channel, proofs=proofs) is False

    # A registry in another schema -> False.
    assert msix_autoupdate.has_verified_windows_autoupdate(manifest, proofs={**proofs, "schema": 2}) is False

    # Forged windowsAutoUpdate claiming old verified digest while receipt files carry new bytes -> False.
    mismatched_files = {
        **manifest,
        "files": [
            {"path": manifest["files"][0]["path"], "sha256": "2" * 64},
            manifest["files"][1],
        ],
    }
    assert msix_autoupdate.has_verified_windows_autoupdate(mismatched_files, proofs=proofs) is False

    # Cross-channel reuse (stable tag trying to reuse canary proof) -> False.
    cross_channel = {
        **manifest,
        "tag": "v0.23.6",
        "windowsAutoUpdate": {**manifest["windowsAutoUpdate"], "channel": "stable"},
    }
    assert msix_autoupdate.has_verified_windows_autoupdate(cross_channel, proofs=proofs) is False

    # Proof covering only x64 (missing arm64 in verifiedOn) -> False.
    x64_only = _proof_registry_for(manifest, verified_on=["win11-26300-x64"])
    assert msix_autoupdate.has_verified_windows_autoupdate(manifest, proofs=x64_only) is False

    # Corrupt or missing registry file -> load_vm_proofs fails closed as None -> False.
    bad_file = tmp_path / "broken.json"
    bad_file.write_text("{not-json", encoding="utf-8")
    assert msix_autoupdate.load_vm_proofs(bad_file) is None
    assert msix_autoupdate.load_vm_proofs(tmp_path / "missing.json") is None
    assert msix_autoupdate.has_verified_windows_autoupdate(manifest, proofs=None) is False


def test_downloads_page_and_render_builds_table_gate_label_on_exact_vm_proof(tmp_path: Path, monkeypatch):
    """Both downloads_page and render-builds-table flip HermesBundled Windows rows to
    'MSIXBUNDLE (automatic updates)' only with an exact matching VM proof, leaving HermesLight
    and unverified digests on 'MSIXBUNDLE (manual install and updates)'."""
    rbt = _load_render_builds_table()
    base = "https://cdn.example"
    tag, archive, version, win_ver = "v1.2.4", "rc.1-v1.2.4", "1.2.4", "2026.7988.2224.0"
    x64_sha, arm64_sha = "a" * 64, "b" * 64
    manifest = {
        "tag": tag,
        "archive": archive,
        "packages": [
            {"platform": "windows", "arch": "x64", "version": win_ver},
            {"platform": "windows", "arch": "arm64", "version": win_ver},
        ],
        "files": [
            {"path": f"HermesBundled-{version}-win-x64.msixbundle", "sha256": x64_sha},
            {"path": f"HermesBundled-{version}-win-arm64.msixbundle", "sha256": arm64_sha},
            {"path": f"HermesLight-{version}-win-x64.msixbundle", "sha256": "c" * 64},
        ],
        "windowsAutoUpdate": {
            "channel": "stable",
            "version": win_ver,
            "digests": {"x64": x64_sha, "arm64": arm64_sha},
        },
        "smoke_results": SMOKE_RESULTS,
    }
    proofs = _proof_registry_for(manifest)

    # Without matching proof: stays manual on downloads_page.
    unverified_html = downloads_page.render_channel_page_from_manifest(manifest, base, vm_proofs={"schema": 1, "proofs": []})
    assert "MSIXBUNDLE (manual install and updates)" in unverified_html
    assert "MSIXBUNDLE (automatic updates)" not in unverified_html

    # With exact proof: HermesBundled flips to automatic updates, HermesLight stays manual.
    verified_html = downloads_page.render_channel_page_from_manifest(manifest, base, vm_proofs=proofs)
    assert verified_html.count("MSIXBUNDLE (automatic updates)") == 2
    assert verified_html.count("MSIXBUNDLE (manual install and updates)") == 1  # HermesLight only

    # render-builds-table.py markdown tables + channel page honor the same flag.
    assets = downloads_page.parse_assets([r2.staging_key_for(archive, f["path"]) for f in manifest["files"]])
    md_unverified = rbt.render_tables(assets, base, smoke_results=SMOKE_RESULTS, windows_autoupdate_verified=False)
    assert "MSIXBUNDLE (manual install and updates)" in md_unverified
    assert "MSIXBUNDLE (automatic updates)" not in md_unverified

    md_verified = rbt.render_tables(assets, base, smoke_results=SMOKE_RESULTS, windows_autoupdate_verified=True)
    assert md_verified.count("MSIXBUNDLE (automatic updates)") == 2
    assert md_verified.count("MSIXBUNDLE (manual install and updates)") == 1

    # Helper used by render-builds-table.py::main() matches the same VM-proof gate and skips commit claims.
    monkeypatch.setattr(msix_autoupdate, "load_vm_proofs", lambda path=msix_autoupdate.VM_PROOFS_PATH: proofs)
    assert rbt._windows_autoupdate_verified(manifest, commit_claim=False) is True
    assert rbt._windows_autoupdate_verified(manifest, commit_claim=True) is False
    assert rbt._windows_autoupdate_verified(None, commit_claim=False) is False
    monkeypatch.setattr(msix_autoupdate, "load_vm_proofs", lambda path=msix_autoupdate.VM_PROOFS_PATH: {"schema": 1, "proofs": []})
    assert rbt._windows_autoupdate_verified(manifest, commit_claim=False) is False


def test_stable_promotion_gates_primary_windows_aliases_and_labels_on_exact_vm_proof(
    tmp_path: Path, monkeypatch, request,
):
    """Verified candidate v1.2.3 publishes primary Windows aliases and automatic-updates label;
    a newer candidate v1.2.4 with valid XML and a new digest lacking a matching VM proof still
    advances stable.appinstaller and macOS DMG, retains the manual label, and leaves v1.2.3's
    primary Windows aliases untouched."""
    r2_server = request.getfixturevalue("r2_server")
    https_origin = request.getfixturevalue("https_origin")
    monkeypatch.setattr(urllib.request, "urlopen", https_origin.opener)

    v1, v1_win = _stage_full_release_with_per_arch_bundles(
        tmp_path, r2_server, https_origin,
        channel="stable", version="1.2.3", tag="v1.2.3", archive="rc.1-v1.2.3",
        windows_version="2026.5761.123.0", epoch=BASE_EPOCH, salt="v1",
    )
    v2, _v2_win = _stage_full_release_with_per_arch_bundles(
        tmp_path, r2_server, https_origin,
        channel="stable", version="1.2.4", tag="v1.2.4", archive="rc.1-v1.2.4",
        windows_version="2026.5761.133.0", epoch=BASE_EPOCH + 10, salt="v2",
    )

    # Approve ONLY v1's exact digests in the reviewed VM proof registry.
    v1_proofs = _proof_registry_for(v1)
    monkeypatch.setattr(msix_autoupdate, "load_vm_proofs", lambda path=msix_autoupdate.VM_PROOFS_PATH: v1_proofs)

    r2_server.requests.clear()
    artifacts.promote(v1, tmp_path / "promote-v1", https_origin.base)

    # Both primary Windows aliases exist with exact bytes, copy-source, no-store, and disposition.
    assert r2_server.store[STABLE_X64_ALIAS][0] == v1_win["x64"]
    assert r2_server.store[STABLE_ARM64_ALIAS][0] == v1_win["arm64"]
    put_paths = [path for method, path, _ in r2_server.requests if method == "PUT"]
    assert put_paths.index(f"/hermes-releases/{STABLE_APPINSTALLER_KEY}") < put_paths.index(f"/hermes-releases/{STABLE_X64_ALIAS}")
    assert put_paths.index(f"/hermes-releases/{STABLE_ARM64_ALIAS}") < put_paths.index(f"/hermes-releases/{STABLE_PAGE_KEY}")

    for arch, alias_key in (("x64", STABLE_X64_ALIAS), ("arm64", STABLE_ARM64_ALIAS)):
        puts = [h for m, p, h in r2_server.requests if m == "PUT" and p == f"/hermes-releases/{alias_key}"]
        assert len(puts) == 1
        assert puts[0]["x-amz-copy-source"] == f"/hermes-releases/releases/tag/rc.1-v1.2.3/HermesBundled-1.2.3-win-{arch}.msixbundle"
        assert puts[0]["Cache-Control"] == "no-store"
        assert puts[0]["Content-Type"] == "application/msixbundle"
        assert puts[0]["Content-Disposition"] == f'attachment; filename="HermesBundled-win-{arch}.msixbundle"'
        assert puts[0]["x-amz-meta-release"] == "v1.2.3"

    v1_page = r2_server.store[STABLE_PAGE_KEY][0].decode("utf-8")
    assert v1_page.count("MSIXBUNDLE (automatic updates)") == 2
    assert "MSIXBUNDLE (manual install and updates)" not in v1_page

    # Idempotent retry makes zero alias PUTs.
    r2_server.requests.clear()
    artifacts.promote(v1, tmp_path / "promote-v1-retry", https_origin.base)
    assert not [
        p for m, p, _ in r2_server.requests
        if m == "PUT" and p in (f"/hermes-releases/{STABLE_X64_ALIAS}", f"/hermes-releases/{STABLE_ARM64_ALIAS}")
    ]

    # Now promote v2 (valid XML, new digest, NO matching VM proof):
    # - stable.appinstaller and downloads page advance to v1.2.4,
    # - downloads page retains the manual label,
    # - primary Windows aliases are NOT touched (still hold v1.2.3 bytes & metadata).
    r2_server.requests.clear()
    artifacts.promote(v2, tmp_path / "promote-v2-unverified", https_origin.base)
    assert not [
        p for m, p, _ in r2_server.requests
        if m == "PUT" and p in (f"/hermes-releases/{STABLE_X64_ALIAS}", f"/hermes-releases/{STABLE_ARM64_ALIAS}")
    ]
    assert r2_server.store[STABLE_X64_ALIAS][0] == v1_win["x64"]
    assert r2_server.store[STABLE_ARM64_ALIAS][0] == v1_win["arm64"]
    v2_page = r2_server.store[STABLE_PAGE_KEY][0].decode("utf-8")
    assert '<meta name="hermes-build" content="v1.2.4">' in v2_page
    assert v2_page.count("MSIXBUNDLE (manual install and updates)") == 2
    assert "MSIXBUNDLE (automatic updates)" not in v2_page


def test_stable_windows_aliases_reject_downgrade_and_readback_mismatch(tmp_path: Path, monkeypatch, request):
    """Verified Windows aliases fail closed on backward version order, same-version different
    artifact, and stale public origin read-back (never advancing releases/stable/index.html)."""
    r2_server = request.getfixturevalue("r2_server")
    https_origin = request.getfixturevalue("https_origin")
    monkeypatch.setattr(urllib.request, "urlopen", https_origin.opener)

    v1, _ = _stage_full_release_with_per_arch_bundles(
        tmp_path, r2_server, https_origin,
        channel="stable", version="1.2.3", tag="v1.2.3", archive="rc.1-v1.2.3",
        windows_version="2026.5761.123.0", epoch=BASE_EPOCH, salt="old",
    )
    v2, v2_win = _stage_full_release_with_per_arch_bundles(
        tmp_path, r2_server, https_origin,
        channel="stable", version="1.2.4", tag="v1.2.4", archive="rc.1-v1.2.4",
        windows_version="2026.5761.133.0", epoch=BASE_EPOCH + 10, salt="new",
    )
    v2_alt, _ = _stage_full_release_with_per_arch_bundles(
        tmp_path, r2_server, https_origin,
        channel="stable", version="1.2.4", tag="v1.2.4", archive="rc.2-v1.2.4",
        windows_version="2026.5761.133.0", epoch=BASE_EPOCH + 10, salt="forged",
    )
    all_proofs = {
        "schema": 1,
        "proofs": [
            *_proof_registry_for(v1)["proofs"],
            *_proof_registry_for(v2)["proofs"],
            *_proof_registry_for(v2_alt)["proofs"],
        ],
    }
    monkeypatch.setattr(msix_autoupdate, "load_vm_proofs", lambda path=msix_autoupdate.VM_PROOFS_PATH: all_proofs)

    # R2 takes the arm64 copy, but the public origin serves another size for it: promotion
    # stops there, before releases/stable/index.html moves.
    https_origin.store = _OriginServingStaleKey(r2_server.store, STABLE_ARM64_ALIAS)
    with pytest.raises(ValueError, match=f"Channel read-back differs: {STABLE_ARM64_ALIAS}"):
        artifacts.promote(v2, tmp_path / "promote-v2-stale-origin", https_origin.base)
    assert r2_server.store[STABLE_ARM64_ALIAS][0] == v2_win["arm64"]
    assert STABLE_PAGE_KEY not in r2_server.store
    https_origin.store = r2_server.store

    # A retry once the origin serves the copied bytes finishes v2.
    artifacts.promote(v2, tmp_path / "promote-v2", https_origin.base)
    assert r2_server.store[STABLE_X64_ALIAS][0] == v2_win["x64"]
    assert '<meta name="hermes-build" content="v1.2.4">' in r2_server.store[STABLE_PAGE_KEY][0].decode("utf-8")

    # Downgrade to v1 fails in prepare() before any feed moves.
    del r2_server.store["releases/darwin/stable/stable-mac.yml"]
    del r2_server.store["releases/darwin/stable/HermesBundled-mac-arm64.dmg"]
    r2_server.metadata.pop("releases/darwin/stable/HermesBundled-mac-arm64.dmg", None)
    r2_server.requests.clear()
    with pytest.raises(ValueError, match="backward"):
        artifacts.promote(v1, tmp_path / "promote-v1-back", https_origin.base)
    assert not any(m == "PUT" for m, _, _ in r2_server.requests)

    # Same version with different artifact bytes fails in prepare() before any feed moves.
    r2_server.requests.clear()
    with pytest.raises(ValueError, match="different artifact"):
        artifacts.promote(v2_alt, tmp_path / "promote-v2-alt", https_origin.base)
    assert not any(m == "PUT" for m, _, _ in r2_server.requests)


def test_canary_promotion_publishes_windows_aliases_only_with_exact_vm_proof(tmp_path: Path, monkeypatch, request):
    """Canary promotion creates primary Windows aliases only when the reviewed VM registry
    matches that exact canary's digests, and refuses backward canary timestamps."""
    r2_server = request.getfixturevalue("r2_server")
    https_origin = request.getfixturevalue("https_origin")
    monkeypatch.setattr(urllib.request, "urlopen", https_origin.opener)

    c1_tag = "canary.20261130T232922Z-v0.23.5"
    c2_tag = "canary.20261201T024413Z-v0.23.5"
    c1, _c1_win = _stage_full_release_with_per_arch_bundles(
        tmp_path, r2_server, https_origin,
        channel="canary", version="0.23.5+canary.20261130T232922Z", tag=c1_tag, archive=c1_tag,
        windows_version="26.1130.23.2922", epoch=BASE_EPOCH, salt="c1",
    )
    c2, c2_win = _stage_full_release_with_per_arch_bundles(
        tmp_path, r2_server, https_origin,
        channel="canary", version="0.23.5+canary.20261201T024413Z", tag=c2_tag, archive=c2_tag,
        windows_version="26.1201.2.4413", epoch=BASE_EPOCH + 1000, salt="c2",
    )

    # Unverified c1 publishes canary.appinstaller without creating primary aliases.
    monkeypatch.setattr(msix_autoupdate, "load_vm_proofs", lambda path=msix_autoupdate.VM_PROOFS_PATH: {"schema": 1, "proofs": []})
    artifacts.promote(c1, tmp_path / "canary-c1-unverified", https_origin.base)
    assert CANARY_X64_ALIAS not in r2_server.store
    assert CANARY_ARM64_ALIAS not in r2_server.store

    # Verified c2 publishes both primary canary aliases with Cache-Control: no-store.
    both_proofs = {"schema": 1, "proofs": [*_proof_registry_for(c1)["proofs"], *_proof_registry_for(c2)["proofs"]]}
    monkeypatch.setattr(msix_autoupdate, "load_vm_proofs", lambda path=msix_autoupdate.VM_PROOFS_PATH: both_proofs)
    r2_server.requests.clear()
    artifacts.promote(c2, tmp_path / "canary-c2-verified", https_origin.base)
    assert r2_server.store[CANARY_X64_ALIAS][0] == c2_win["x64"]
    assert r2_server.store[CANARY_ARM64_ALIAS][0] == c2_win["arm64"]

    # Re-promoting older verified c1 fails closed before any PUT.
    r2_server.requests.clear()
    with pytest.raises(ValueError, match="backward"):
        artifacts.promote(c1, tmp_path / "canary-c1-backward", https_origin.base)
    assert not any(m == "PUT" for m, _, _ in r2_server.requests)
    assert r2_server.store[CANARY_X64_ALIAS][0] == c2_win["x64"]


def test_r2_cache_control_and_pruner_protect_windows_msixbundle_aliases(request):
    """Mutable Windows primary aliases carry Cache-Control: no-store (while versioned bundles
    stay cacheable) and survive both stale_feed_bundle_keys and full r2.prune past keep_days."""
    r2_server = request.getfixturevalue("r2_server")
    from scripts.releases.darwin import merge_mac_feeds

    assert r2.channel_msixbundle_key_for("stable", "x64") == STABLE_X64_ALIAS
    assert r2.channel_msixbundle_key_for("stable", "arm64") == STABLE_ARM64_ALIAS
    assert r2.channel_msixbundle_key_for("canary", "x64") == CANARY_X64_ALIAS
    assert r2.channel_msixbundle_key_for("canary", "arm64") == CANARY_ARM64_ALIAS
    with pytest.raises(ValueError, match="Unsupported Windows architecture"):
        r2.channel_msixbundle_key_for("stable", "ia32")

    for alias_key in (STABLE_X64_ALIAS, STABLE_ARM64_ALIAS, CANARY_X64_ALIAS, CANARY_ARM64_ALIAS):
        assert r2.cache_control_for(alias_key) == "no-store"
    assert r2.cache_control_for("releases/win32/canary/HermesBundled-26.1201.2.4413-win.msixbundle") is None
    assert r2.cache_control_for("releases/tag/rc.1-v1.2.3/HermesBundled-1.2.3-win-x64.msixbundle") is None

    # Direct stale_feed_bundle_keys check: canary aliases stay even though canary.appinstaller
    # references only the versioned universal bundle, while an old unreferenced versioned bundle is doomed.
    live_univ = "releases/win32/canary/HermesBundled-26.1201.2.4413-win.msixbundle"
    stale_univ = "releases/win32/canary/HermesBundled-26.1001.1.0-win.msixbundle"
    canary_xml = (
        '<AppInstaller xmlns="http://schemas.microsoft.com/appx/appinstaller/2017/2" '
        'Uri="https://cdn.example/releases/win32/canary/canary.appinstaller" Version="26.1201.2.4413">'
        f'<MainBundle Name="N" Publisher="P" Version="26.1201.2.4413" Uri="https://cdn.example/{live_univ}" />'
        "</AppInstaller>"
    )
    old_ts = datetime(2020, 1, 1, tzinfo=UTC).timestamp() * 1000
    now_ms = datetime(2026, 12, 1, tzinfo=UTC).timestamp() * 1000
    doomed = r2.stale_feed_bundle_keys(
        [live_univ, stale_univ, CANARY_X64_ALIAS, CANARY_ARM64_ALIAS],
        {"releases/win32/canary": [canary_xml]},
        last_modified_ms={k: old_ts for k in (live_univ, stale_univ, CANARY_X64_ALIAS, CANARY_ARM64_ALIAS)},
        cutoff_ms=now_ms - 14 * 86400 * 1000,
    )
    assert doomed == [stale_univ]

    # Full r2.prune check: all 4 mutable Windows aliases survive past keep_days while stale versioned bundle is pruned.
    legs, _ = _inputs("0.22.0")
    stable_feed = merge_mac_feeds(legs, "v0.22.0", archive="rc.3-v0.22.0")
    protected_keys = {
        STABLE_X64_ALIAS,
        STABLE_ARM64_ALIAS,
        CANARY_X64_ALIAS,
        CANARY_ARM64_ALIAS,
        live_univ,
        "releases/win32/canary/canary.appinstaller",
        "releases/darwin/stable/stable-mac.yml",
        "releases/darwin/stable/HermesBundled-mac-arm64.dmg",
        "releases/stable/index.html",
        "releases/canary/index.html",
    }
    for key in protected_keys | {stale_univ}:
        r2_server.store[key] = (b"fixture", '"e"')
        r2_server.last_modified[key] = "2020-01-01T00:00:00Z"
    r2_server.store["releases/win32/canary/canary.appinstaller"] = (canary_xml.encode(), '"ai"')
    r2_server.store["releases/darwin/stable/stable-mac.yml"] = (stable_feed["text"].encode(), '"mf"')

    r2.prune(keep_days=14, now_epoch=datetime(2026, 12, 1, tzinfo=UTC).timestamp())
    assert stale_univ not in r2_server.store
    for key in protected_keys:
        assert key in r2_server.store, key
