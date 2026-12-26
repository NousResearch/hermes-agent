"""Hermes Light's canary staging and publication against the loopback R2 server."""
from __future__ import annotations

import base64
import dataclasses
import hashlib
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from defusedxml import ElementTree as SafeET
import hermes_yaml as yaml
import pytest

from hermes_cli.update_channel import artifact_version, release_version
from scripts.releases import darwin, downloads_page, handoff, light, linux, r2, stable
from tests.scripts.test_release_r2 import r2_server as r2_server  # noqa: PLC0414 -- the self-alias suppresses F811 for the fixture parameter

COMMIT = "d71a65744c569c1cd01a713692542a8d163e106b"
TAG = "canary.20261225T010203Z-v1.1.1"
OLDER = "canary.20261224T010203Z-v1.1.1"
BASE = "https://releases.example"
FULL_FEEDS = {"canary-linux.yml": "full linux", "arm64-canary-mac.yml": "full mac", "metadata-windows-x64.json": "{}"}
LIVE_LIGHT = {
    "macos": {"releases/darwin/light/canary/canary-mac.yml"},
    "windows": {"releases/win32/light/canary/canary.appinstaller"},
    "linux": {"releases/linux/light/canary/canary-linux.yml", "releases/linux/light/canary/canary-linux-arm64.yml"},
}


def _claim(tag: str = TAG) -> light.Claim:
    return light.Claim(tag=tag, archive=tag, commit=COMMIT, public_base=BASE)


def _name(tag: str, rest: str) -> str:
    return f"HermesLight-{artifact_version(release_version(tag))}-{rest}"


def _feed(tag: str, root: Path, feed: str, names: list[str]) -> None:
    files = []
    for name in names:
        data = (root / name).read_bytes()
        files.append({"url": name, "sha512": base64.b64encode(hashlib.sha512(data).digest()).decode(), "size": len(data)})
    (root / feed).write_text(yaml.safe_dump({
        "version": release_version(tag), "files": files, "path": names[0], "sha512": files[0]["sha512"]}, sort_keys=False))


def _bundle(path: Path, identity: dict[str, str], arches: tuple[str, ...]) -> None:
    manifest = ET.Element("Bundle")
    ET.SubElement(manifest, "Identity", {"Name": identity["identity"], "Publisher": identity["publisher"], "Version": identity["version"]})
    packages = ET.SubElement(manifest, "Packages")
    for arch in arches:
        ET.SubElement(packages, "Package", {"Type": "application", "Architecture": arch})
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("AppxMetadata/AppxBundleManifest.xml", ET.tostring(manifest))


def _stage_all(tmp_path: Path, tag: str = TAG) -> None:
    """What each build leg leaves in its release directory, staged the way the workflow stages it."""
    identity = {"identity": "NousResearch.HermesLightCanary", "publisher": "CN=Nous", "applicationId": "HermesLightCanary",
                "version": stable.canary_windows_version(tag)}
    for target in light.TARGETS:
        root = tmp_path / tag / target
        root.mkdir(parents=True)
        os_name, _, arch = target.partition("-")
        if os_name == "darwin":
            names = [_name(tag, f"mac-arm64.{ext}") for ext in ("zip", "dmg")]
            for name in names:
                (root / name).write_bytes(name.encode())
                (root / f"{name}.blockmap").write_bytes(b"map")
            _feed(tag, root, "arm64-canary-mac.yml", names)
            (root / "metadata-macos-arm64.json").write_text("{}")
        elif os_name == "win32":
            (root / _name(tag, f"win-{arch}.msix")).write_bytes(target.encode())
            (root / f"metadata-windows-{arch}.json").write_text(json.dumps({**identity, "platform": "windows", "arch": arch}))
        elif os_name == "windows":
            _bundle(root / f"HermesLight-{identity['version']}-win.msixbundle", identity, ("x64", "arm64"))
            for one in ("x64", "arm64"):
                _bundle(root / _name(tag, f"win-{one}.msixbundle"), identity, (one,))
        else:
            name = _name(tag, f"linux-{linux.APPIMAGE_ARCH[arch]}.AppImage")
            (root / name).write_bytes(name.encode())
            _feed(tag, root, light.TARGETS[target].sidecars[0], [name])
        light.stage(_claim(tag), target, root)


def _serve_canary_page(server, tag: str = TAG) -> None:
    prefix = f"releases/tag/{tag}/HermesBundled-{artifact_version(release_version(tag))}"
    assets = downloads_page.parse_assets([f"{prefix}-mac-arm64.dmg", f"{prefix}-win-x64.msixbundle"])
    page = downloads_page.render_page(tag, assets, BASE, channel_page=True)
    server.store[r2.channel_page_key_for("canary")] = (page.encode(), '"page"')


def _live_light(server) -> set[str]:
    return {key for key in server.store if "/light/canary/" in key and not key.endswith(".msixbundle")}


def _served_packages(server) -> list[str]:
    """Every package an installed Light would download from the live feeds."""
    linux_feeds = [server.store[key][0].decode() for key in sorted(LIVE_LIGHT["linux"])]
    [mac_feed] = [server.store[key][0].decode() for key in LIVE_LIGHT["macos"]]
    bundle = SafeET.fromstring(server.store[light.WINDOWS_FEED][0]).find("{*}MainBundle").get("Uri")
    mac = [ref for ref in darwin.mac_feed_references(mac_feed) if ref.endswith((".zip", ".dmg"))]
    return [*(ref for feed in linux_feeds for ref in linux.linux_feed_references(feed)), *mac, bundle.removeprefix(f"{BASE}/")]


def test_light_never_replaces_full_desktops_files_in_the_shared_archive(tmp_path, r2_server):
    # Full Desktop has uploaded these but not yet its receipt, the window where a second stager could replace them.
    for name, text in FULL_FEEDS.items():
        r2_server.store[r2.staging_key_for(TAG, name)] = (text.encode(), '"full"')

    _stage_all(tmp_path)

    assert {name: r2_server.store[r2.staging_key_for(TAG, name)][0].decode() for name in FULL_FEEDS} == FULL_FEEDS
    staged = {key.rsplit("/", 1)[-1] for key in r2_server.store} - set(FULL_FEEDS)
    assert all(name.startswith(("HermesLight-", "light-", "handoff-light-")) for name in staged)


def test_a_rebuild_keeps_the_packages_the_first_run_staged(tmp_path, r2_server):
    # A retry after one platform failed rebuilds them all, and signing never repeats the same bytes.
    _stage_all(tmp_path)
    staged = dict(r2_server.store)
    root = tmp_path / TAG / "win32-x64"
    (root / _name(TAG, "win-x64.msix")).write_bytes(b"signed again")

    light.stage(_claim(), "win32-x64", root)

    assert r2_server.store == staged
    with pytest.raises(ValueError):
        light.stage(dataclasses.replace(_claim(), commit="e" * 40), "win32-x64", root)


def test_publish_moves_every_ready_platform_and_lists_it_on_the_canary_page(tmp_path, r2_server):
    _stage_all(tmp_path)
    _serve_canary_page(r2_server)
    everything = dict.fromkeys(LIVE_LIGHT, True)

    result = light.publish(_claim(), everything)

    assert result == {"published": ["linux", "macos", "windows"], "failed": [], "held": [], "canary_page": "updated"}
    assert _live_light(r2_server) == set().union(*LIVE_LIGHT.values())
    assert not any(key.startswith(("releases/darwin/canary", "releases/win32/canary", "releases/linux/canary")) for key in r2_server.store)
    # Every live pointer names a package that exists.
    for key in LIVE_LIGHT["linux"]:
        [artifact] = linux.linux_feed_references(r2_server.store[key][0].decode())
        assert artifact in r2_server.store
    descriptor = SafeET.fromstring(r2_server.store[light.WINDOWS_FEED][0])
    assert descriptor.get("Uri") == f"{BASE}/{light.WINDOWS_FEED}"
    assert descriptor.find("{*}MainBundle").get("Uri").removeprefix(f"{BASE}/") in r2_server.store

    page = r2_server.store[r2.channel_page_key_for("canary")][0].decode()
    assert page.index("<h2>Hermes Desktop</h2>") < page.index("<h2>Hermes Light (remote-only client)</h2>") < page.index("smoke</h2>")
    section = page.split("<h2>Hermes Light (remote-only client)</h2>")[1].split("</table>")[0]
    # Only what an install smoke ran: on Windows that is the universal bundle, which App Installer installs.
    prefix = f"{BASE}/releases/tag/{TAG}"
    assert re.findall(r'href="([^"]+)"', section) == [
        f"{prefix}/{_name(TAG, 'mac-arm64.dmg')}", f"{BASE}/{light.WINDOWS_FEED}",
        f"{prefix}/{_name(TAG, 'linux-x86_64.AppImage')}", f"{prefix}/{_name(TAG, 'linux-arm64.AppImage')}"]
    assert not any(key.endswith(("-win-x64.msixbundle", "-win-arm64.msixbundle")) for key in r2_server.store)

    # A rerun of the publish job changes nothing.
    before = {key: value[0] for key, value in r2_server.store.items()}
    assert light.publish(_claim(), everything)["canary_page"] == "unchanged"
    assert {key: value[0] for key, value in r2_server.store.items()} == before


def test_one_platforms_failure_leaves_the_others_published(tmp_path, r2_server, capsys):
    _stage_all(tmp_path)
    _serve_canary_page(r2_server)
    del r2_server.store[r2.staging_key_for(TAG, _name(TAG, "linux-arm64.AppImage"))]

    code = light.main(["--tag", TAG, "--commit", COMMIT, "--public-base", BASE, "publish", "--ready", "macos", "linux"])

    result = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert (code, result["published"], result["failed"], result["held"]) == (1, ["macos"], ["linux"], ["windows"])
    assert _live_light(r2_server) == LIVE_LIGHT["macos"]


@pytest.mark.parametrize("ready", [(), tuple(LIVE_LIGHT)])
def test_a_retry_lists_every_platform_whose_live_feed_serves_this_canary(tmp_path, r2_server, ready):
    _stage_all(tmp_path)
    _serve_canary_page(r2_server)
    light.publish(_claim(), dict.fromkeys(LIVE_LIGHT, True))
    page = r2_server.store[r2.channel_page_key_for("canary")][0]
    feeds = {key: r2_server.store[key][0] for key in _live_light(r2_server)}
    _serve_canary_page(r2_server)  # publish-canary renders the whole page again on a retry, without Light
    for target in ("linux-x64", "windows-universal"):
        del r2_server.store[r2.staging_key_for(TAG, f"handoff-light-{target}.json")]

    result = light.publish(_claim(), dict.fromkeys(ready, True))

    assert (result["published"], sorted(result["failed"])) == ((["macos"], ["linux", "windows"]) if ready else ([], []))
    assert r2_server.store[r2.channel_page_key_for("canary")][0] == page
    assert {key: r2_server.store[key][0] for key in _live_light(r2_server)} == feeds


def test_the_page_never_lists_a_platform_still_serving_an_older_canary(tmp_path, r2_server):
    for tag in (OLDER, TAG):
        _stage_all(tmp_path, tag)
    light.publish(_claim(OLDER), dict.fromkeys(LIVE_LIGHT, True))
    _serve_canary_page(r2_server)

    light.publish(_claim(), {"macos": True})

    section = r2_server.store[r2.channel_page_key_for("canary")][0].decode().split("(remote-only client)</h2>")[1].split("</table>")[0]
    assert section.count("<tr><td>") == 1 and "mac-arm64.dmg" in section


@pytest.mark.parametrize("platform", sorted(LIVE_LIGHT))
def test_a_late_older_canary_never_moves_a_feed_back(tmp_path, r2_server, platform):
    for tag in (TAG, OLDER):
        _stage_all(tmp_path, tag)
    assert light.publish(_claim(), {platform: True})["published"] == [platform]
    live = {key: r2_server.store[key][0] for key in LIVE_LIGHT[platform]}

    assert light.publish(_claim(OLDER), {platform: True})["failed"] == [platform]
    assert {key: r2_server.store[key][0] for key in LIVE_LIGHT[platform]} == live


@pytest.mark.parametrize("tag", ["v1.1.1", "commit.20261225T010203Z-v1.1.1"])
def test_only_a_canary_can_stage_or_publish_light(tmp_path, r2_server, tag):
    with pytest.raises(ValueError, match="only to canary"):
        light.stage(_claim(tag), "linux-x64", tmp_path)
    with pytest.raises(ValueError, match="only to canary"):
        light.publish(_claim(tag), {"linux": True})
    assert r2_server.requests == []


def test_a_canary_page_for_another_build_is_left_alone(tmp_path, r2_server):
    _stage_all(tmp_path)
    _serve_canary_page(r2_server, OLDER)
    page = r2_server.store[r2.channel_page_key_for("canary")]
    assert light.publish(_claim(), {"macos": True})["canary_page"] == "skipped:mismatched_build"
    assert r2_server.store[r2.channel_page_key_for("canary")] == page


def test_receipts_are_light_only(tmp_path, r2_server):
    _stage_all(tmp_path)
    for target in light.TARGETS:
        assert handoff.read_receipt(TAG, COMMIT, f"light-{target}")["name"] == f"light-{target}"


def test_retention_keeps_the_older_canary_a_held_light_feed_still_serves(tmp_path, r2_server, monkeypatch):
    # A platform that stays red keeps serving its last good canary, however many full canaries pass it.
    _stage_all(tmp_path)
    assert not light.publish(_claim(), dict.fromkeys(LIVE_LIGHT, True))["failed"]
    unreferenced = r2.staging_key_for(TAG, "metadata-unreferenced.json")
    r2_server.store[unreferenced] = (b"{}", '"old"')
    serving = _served_packages(r2_server)
    assert len(serving) == 5

    monkeypatch.setattr(r2.time, "time", lambda: 1830000000.0)  # a year later
    r2.prune(keep_days=14)

    assert unreferenced not in r2_server.store
    assert set(serving) <= set(r2_server.store)
    assert _live_light(r2_server) == set().union(*LIVE_LIGHT.values())


@pytest.mark.parametrize("first", ["linux", "light"])
def test_the_canary_page_ends_the_same_whichever_job_edits_it_first(first):
    version = artifact_version(release_version(TAG))
    prefix = f"releases/tag/{TAG}"
    page = downloads_page.render_page(TAG, downloads_page.parse_assets([f"{prefix}/HermesBundled-{version}-mac-arm64.dmg"]), BASE, channel_page=True)
    appimages = ("linux-x86_64.AppImage", "linux-arm64.AppImage")

    def add_linux(html):
        return downloads_page.insert_linux_rows_into_channel_page(
            html, tag=TAG, linux_keys=[f"{prefix}/HermesBundled-{version}-{name}" for name in appimages], base_url=BASE)

    def add_light(html):
        return downloads_page.insert_light_section_into_channel_page(
            html, tag=TAG, light_keys=[f"{prefix}/HermesLight-{version}-{name}" for name in appimages],
            windows_appinstaller_key=None, base_url=BASE)

    steps = (add_linux, add_light) if first == "linux" else (add_light, add_linux)
    result = steps[1](steps[0](page))
    assert result == add_light(add_linux(page))
    full, remote_only = result.split("<h2>Hermes Light (remote-only client)</h2>")
    assert full.count(".AppImage\"") == remote_only.count(".AppImage\"") == 2
    assert "HermesLight" not in full and "HermesBundled" not in remote_only.split("</table>")[0]
