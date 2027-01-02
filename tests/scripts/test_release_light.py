"""Hermes Light's staging and publication against the loopback R2 server, for canary and stable."""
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
from scripts.releases import channel_page, darwin, handoff, light, linux, r2, stable
from tests.scripts.test_stable_release import https_origin as https_origin  # noqa: PLC0414 -- as below
from tests.scripts.test_release_r2 import r2_server as r2_server  # noqa: PLC0414 -- the self-alias suppresses F811 for the fixture parameter

COMMIT = "d71a65744c569c1cd01a713692542a8d163e106b"
TAG = "canary.20261225T010203Z-v1.1.1"
OLDER = "canary.20261224T010203Z-v1.1.1"
BASE = "https://releases.example"
FULL_FEEDS = {"canary-linux.yml": "full linux", "arm64-canary-mac.yml": "full mac", "metadata-windows-x64.json": "{}"}
WINDOWS_FEED = "releases/win32/light/canary/canary.appinstaller"
LIVE_LIGHT = {
    "macos": {"releases/darwin/light/canary/canary-mac.yml"},
    "windows": {WINDOWS_FEED},
    "linux": {"releases/linux/light/canary/canary-linux.yml", "releases/linux/light/canary/canary-linux-arm64.yml"},
}
# The keys installed stable Lights poll, and the two evergreen downloads. Changing one strands them.
STABLE_LIGHT = {
    "releases/darwin/light/stable/stable-mac.yml", "releases/darwin/light/stable/HermesLight-mac-arm64.dmg",
    "releases/win32/light/stable/stable.appinstaller",
    "releases/linux/light/stable/stable-linux.yml", "releases/linux/light/stable/stable-linux-arm64.yml",
}
EPOCHS = {"v1.1.1": 1_798_000_000, "v1.1.2": 1_798_600_000}


def _claim(tag: str = TAG) -> light.Claim:
    return light.Claim(tag=tag, archive=f"rc.1-{tag}" if tag in EPOCHS else tag, commit=COMMIT, public_base=BASE,
                       epoch=EPOCHS.get(tag))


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
    claim = _claim(tag)
    product = "HermesLight" if tag in EPOCHS else "HermesLightCanary"
    identity = {"identity": f"NousResearch.{product}", "publisher": "CN=Nous", "applicationId": product,
                "version": claim.windows_version}
    for target in light.TARGETS:
        root = tmp_path / tag / target
        root.mkdir(parents=True)
        os_name, _, arch = target.partition("-")
        if os_name == "darwin":
            names = [_name(tag, f"mac-arm64.{ext}") for ext in ("zip", "dmg")]
            for name in names:
                (root / name).write_bytes(name.encode())
                (root / f"{name}.blockmap").write_bytes(b"map")
            _feed(tag, root, f"arm64-{claim.channel}-mac.yml", names)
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
            _feed(tag, root, light.TARGETS[target].sidecars(tag)[0], [name])
        light.stage(claim, target, root)


def _serve_canary_page(server, tag: str = TAG) -> None:
    prefix = f"releases/tag/{tag}/HermesBundled-{artifact_version(release_version(tag))}"
    page = channel_page.render_channel_page(tag, [f"{prefix}-mac-arm64.dmg", f"{prefix}-win-x64.msixbundle"], BASE)
    server.store[r2.channel_page_key_for("canary")] = (page.encode(), '"page"')


def _light_section(server) -> str:
    page = server.store[r2.channel_page_key_for("canary")][0].decode()
    return page.split('<section id="light">')[1].split("</section>")[0]


def _live_light(server) -> set[str]:
    return {key for key in server.store if "/light/canary/" in key and not key.endswith(".msixbundle")}


def _served_packages(server) -> list[str]:
    """Every package an installed Light would download from the live feeds."""
    linux_feeds = [server.store[key][0].decode() for key in sorted(LIVE_LIGHT["linux"])]
    [mac_feed] = [server.store[key][0].decode() for key in LIVE_LIGHT["macos"]]
    bundle = SafeET.fromstring(server.store[WINDOWS_FEED][0]).find("{*}MainBundle").get("Uri")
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

    assert result == {"published": ["linux", "macos", "windows"], "failed": [], "held": [], "page": "updated"}
    assert _live_light(r2_server) == set().union(*LIVE_LIGHT.values())
    assert not any(key.startswith(("releases/darwin/canary", "releases/win32/canary", "releases/linux/canary")) for key in r2_server.store)
    # Every live pointer names a package that exists.
    for key in LIVE_LIGHT["linux"]:
        [artifact] = linux.linux_feed_references(r2_server.store[key][0].decode())
        assert artifact in r2_server.store
    descriptor = SafeET.fromstring(r2_server.store[WINDOWS_FEED][0])
    assert descriptor.get("Uri") == f"{BASE}/{WINDOWS_FEED}"
    assert descriptor.find("{*}MainBundle").get("Uri").removeprefix(f"{BASE}/") in r2_server.store

    # Only what an install smoke ran: on Windows that is the universal bundle, which App Installer installs.
    prefix = f"{BASE}/releases/tag/{TAG}"
    assert re.findall(r'href="([^"]+)"', _light_section(r2_server)) == [
        f"{prefix}/{_name(TAG, 'mac-arm64.dmg')}", f"{BASE}/{WINDOWS_FEED}",
        f"{prefix}/{_name(TAG, 'linux-x86_64.AppImage')}", f"{prefix}/{_name(TAG, 'linux-arm64.AppImage')}"]
    assert not any(key.endswith(("-win-x64.msixbundle", "-win-arm64.msixbundle")) for key in r2_server.store)

    # A rerun of the publish job changes nothing.
    before = {key: value[0] for key, value in r2_server.store.items()}
    assert light.publish(_claim(), everything)["page"] == "unchanged"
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

    [offered] = re.findall(r'href="([^"]+)"', _light_section(r2_server))
    assert offered.endswith("mac-arm64.dmg")


def test_the_page_never_links_a_light_package_that_is_gone(tmp_path, r2_server):
    _stage_all(tmp_path)
    light.publish(_claim(), dict.fromkeys(LIVE_LIGHT, True))
    _serve_canary_page(r2_server)
    del r2_server.store[r2.staging_key_for(TAG, _name(TAG, "linux-arm64.AppImage"))]

    light.publish(_claim(), {})  # a retry that only refreshes the page

    links = re.findall(r'href="([^"]+)"', _light_section(r2_server))
    assert len(links) == 3 and all(link.removeprefix(f"{BASE}/") in r2_server.store for link in links)


@pytest.mark.parametrize("platform", sorted(LIVE_LIGHT))
def test_a_late_older_canary_never_moves_a_feed_back(tmp_path, r2_server, platform):
    for tag in (TAG, OLDER):
        _stage_all(tmp_path, tag)
    assert light.publish(_claim(), {platform: True})["published"] == [platform]
    live = {key: r2_server.store[key][0] for key in LIVE_LIGHT[platform]}

    assert light.publish(_claim(OLDER), {platform: True})["failed"] == [platform]
    assert {key: r2_server.store[key][0] for key in LIVE_LIGHT[platform]} == live


def test_a_commit_build_stages_light_without_a_feed_and_never_publishes(tmp_path, r2_server, capsys):
    tag = "commit.20261225T010203Z-v1.1.1"
    (tmp_path / _name(tag, "win-x64.msix")).write_bytes(b"msix")
    (tmp_path / "metadata-windows-x64.json").write_text("{}", encoding="utf-8")
    light.stage(_claim(tag), "win32-x64", tmp_path)
    assert not any("/light/" in key or key.endswith((".yml", ".appinstaller")) for key in r2_server.store)
    staged = dict(r2_server.store)
    with pytest.raises(ValueError, match="no release channel"):
        light.publish(_claim(tag), {"windows": True})
    # A stable release is published by the sequencer once it is public, never from its own run.
    for refused in (tag, "v1.1.1"):
        with pytest.raises(SystemExit):
            light.main(["--tag", refused, "--commit", COMMIT, "--public-base", BASE, "publish", "--ready", "windows"])
    assert "sequencer publishes stable Light" in capsys.readouterr().err
    assert r2_server.store == staged


def test_a_commit_build_may_hand_over_only_its_own_packages(tmp_path):
    root = tmp_path / "artifact"
    root.mkdir()
    (root / "HermesLight-1.1.1-win-x64.msix").write_bytes(b"msix")
    light.check("win32-x64", root)
    # release_artifacts.record trusts this sidecar, so unreviewed build code must not be able to supply it.
    for extra in ("version-info-x64.json", "metadata-windows-x64.json", "HermesLight-9.9.9-win-x64.msix", "HermesBundled-1.1.1-win-x64.msix"):
        (root / extra).write_text("{}", encoding="utf-8")
        with pytest.raises(ValueError, match="Unexpected commit-claim artifact entries"):
            light.check("win32-x64", root)
        (root / extra).unlink()


def _stable_record(tag: str, **changes) -> dict:
    return {"state": "published", "lanes": frozenset({"light", "windows", "macos-arm64"}), "tag": tag, "claim_tag": f"rc.1-{tag}",
            "commit": COMMIT, "version": tag[1:], "claim_epoch": EPOCHS[tag], **changes}


def _stage_stable(tmp_path: Path, tag: str, *, linux_passed: bool = True) -> None:
    _stage_all(tmp_path, tag)
    if linux_passed:
        arches = {arch: linux.ArchEvidence(arch, f"rc.1-{tag}", COMMIT, staged=True, smoke_passed=True) for arch in linux.ARCHES}
        linux.record_evidence(tag=tag, commit=COMMIT, arch_evidence=arches, archive=f"rc.1-{tag}", light=True)


def _serve_stable_page(server, tag: str, base: str) -> None:
    prefix = f"releases/tag/rc.1-{tag}/HermesBundled-{tag[1:]}"
    page = channel_page.render_channel_page(tag, [f"{prefix}-mac-arm64.dmg", f"{prefix}-win.msixbundle"], base)
    server.store[r2.channel_page_key_for("stable")] = (page.encode(), '"page"')


def _live_stable(server) -> set[str]:
    return {key for key in server.store if "/light/" in key}


def _writes(server) -> list:
    return [request for request in server.requests if request[0] in {"PUT", "POST", "DELETE"}]


def test_stable_light_moves_every_feed_once_and_never_back(tmp_path, r2_server, https_origin):
    https_origin.store = r2_server.store  # the public bucket URL
    base = https_origin.base
    for tag in EPOCHS:
        _stage_stable(tmp_path, tag)
    _serve_stable_page(r2_server, "v1.1.2", base)
    assert _live_stable(r2_server) == set()  # the run that built it moved nothing

    result = light.publish_stable(_stable_record("v1.1.2"), base)

    assert (result["published"], result["failed"], result["page"]) == (["linux", "macos", "windows"], [], "updated")
    assert _live_stable(r2_server) == STABLE_LIGHT
    archive = f"releases/tag/rc.1-v1.1.2/{_name('v1.1.2', 'mac-arm64.dmg')}"
    assert r2_server.store["releases/darwin/light/stable/HermesLight-mac-arm64.dmg"][0] == r2_server.store[archive][0]
    descriptor = SafeET.fromstring(r2_server.store["releases/win32/light/stable/stable.appinstaller"][0])
    assert descriptor.get("Uri") == f"{base}/releases/win32/light/stable/stable.appinstaller"
    bundle = descriptor.find("{*}MainBundle")
    assert bundle.get("Uri").removeprefix(f"{base}/") in r2_server.store and bundle.get("Name") == "NousResearch.HermesLight"
    for arch in linux.ARCHES:
        feed = r2_server.store[linux.linux_feed_spec("stable", arch, light=True)["key"]][0].decode()
        assert all(ref in r2_server.store for ref in linux.linux_feed_references(feed))
    assert "HermesLight" in r2_server.store[r2.channel_page_key_for("stable")][0].decode()

    live = {key: value[0] for key, value in r2_server.store.items()}
    r2_server.requests.clear()
    light.publish_stable(_stable_record("v1.1.2"), base)
    assert _writes(r2_server) == []

    older = light.publish_stable(_stable_record("v1.1.1"), base)
    assert sorted(older["failed"]) == ["linux", "macos", "windows"] and older["published"] == []
    assert {key: value[0] for key, value in r2_server.store.items()} == live


def test_stable_light_waits_for_a_public_release_that_built_it(tmp_path, r2_server):
    _stage_stable(tmp_path, "v1.1.2")
    r2_server.requests.clear()
    # A held rehearsal, and a claim cut before stable releases built Light.
    for changes in ({"state": "green"}, {"lanes": frozenset({"windows", "macos-arm64"})}):
        assert light.publish_stable(_stable_record("v1.1.2", **changes), BASE)["published"] == []
    assert r2_server.requests == []


def test_a_stable_light_without_its_linux_smoke_still_ships_on_macos_and_windows(tmp_path, r2_server, https_origin):
    https_origin.store = r2_server.store  # the public bucket URL
    base = https_origin.base
    _stage_stable(tmp_path, "v1.1.2", linux_passed=False)
    result = light.publish_stable(_stable_record("v1.1.2"), base)
    assert (result["published"], result["failed"]) == (["macos", "windows"], ["linux"])
    assert _live_stable(r2_server) == {key for key in STABLE_LIGHT if "/linux/" not in key}
    assert not light.gates("linux", "stable") and light.gates("windows", "stable") and light.gates("macos", "stable")


@pytest.mark.parametrize("linux_passed", [True, False])
def test_light_offers_only_agents_whose_full_desktop_passed(tmp_path, r2_server, https_origin, monkeypatch, linux_passed):
    offered = []
    monkeypatch.setattr(light.local_agent, "publish", lambda *claim: offered.append(set(claim[3])) or [])
    https_origin.store = r2_server.store  # the public bucket URL
    _stage_stable(tmp_path, "v1.1.2")
    if linux_passed:
        receipt = r2_server.store[linux.evidence_key("rc.1-v1.1.2", light=True)]
        r2_server.store[linux.evidence_key("rc.1-v1.1.2")] = receipt  # the same receipt for full Desktop's AppImages
    light.publish_stable(_stable_record("v1.1.2"), https_origin.base)
    gated = {"darwin-arm64", "win32-x64", "win32-arm64"}
    assert offered == [gated | ({"linux-x64", "linux-arm64"} if linux_passed else set())]
    # A canary whose Linux build is red still offers the others.
    _serve_canary_page(r2_server)
    light.main(["--tag", TAG, "--commit", COMMIT, "--public-base", BASE, "publish", "--ready"])
    assert offered[1:] == [gated]


def test_a_canary_page_for_another_build_is_left_alone(tmp_path, r2_server):
    _stage_all(tmp_path)
    _serve_canary_page(r2_server, OLDER)
    page = r2_server.store[r2.channel_page_key_for("canary")]
    assert light.publish(_claim(), {"macos": True})["page"] == "skipped:mismatched_build"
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
