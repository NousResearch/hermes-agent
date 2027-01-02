"""The canary and stable downloads pages, and the jobs that each add to one canary page."""
from __future__ import annotations

from html.parser import HTMLParser
from itertools import permutations
import json
import subprocess

import pytest

from hermes_cli.source_releases import _BuildMetadata
from hermes_cli.update_channel import artifact_version, release_version
from scripts.releases import channel_page, light, r2
from scripts.releases.channel_page import Package
from tests.scripts.test_render_builds_publication import rbt

BASE = "https://cdn.example"
CANARY = "canary.20261208T064730Z-v1.0.0"
SMOKED = {f"smoke-{leg}": {"result": "success"} for leg in ("darwin-arm64", "win32-x64", "win32-arm64")}


class _Page(HTMLParser):
    """The page's links by visible text, its radio choices, element ids and executable scripts."""

    def __init__(self, text: str):
        super().__init__()
        self.links: list[tuple[str, str]] = []
        self.choices: list[str] = []
        self.ids: set[str] = set()
        self.scripts: list[str | None] = []
        self.text = ""
        self._href: str | None = None
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        found = dict(attrs)
        self.ids.add(found.get("id") or "")
        if tag == "a":
            self._href = found.get("href")
        elif tag == "input":
            self.choices.append(found["id"])
        elif tag == "script":
            self.scripts.append(found.get("type"))

    def handle_endtag(self, tag):
        if tag == "a":
            self._href = None

    def handle_data(self, data):
        self.text += data
        if self._href is not None and data.strip():
            self.links.append((data.strip(), self._href))

    @property
    def downloads(self) -> list[str]:
        return [href.removeprefix(f"{BASE}/") for text, href in self.links if text == "Download"]


def _key(tag: str, rest: str, app: str = "HermesBundled", archive: str | None = None) -> str:
    return f"releases/tag/{archive or tag}/{app}-{artifact_version(release_version(tag))}-{rest}"


def _desktop_keys(tag: str, archive: str | None = None) -> list[str]:
    return [_key(tag, rest, archive=archive) for rest in ("win-arm64.msixbundle", "mac-arm64.dmg", "win-x64.msixbundle")]


def _linux_sizes(tag: str = CANARY) -> dict[str, int]:
    return {_key(tag, "linux-arm64.AppImage"): 950_000_000, _key(tag, "linux-x86_64.AppImage"): 1_021_000_000}


LIGHT = (
    Package("light", "win", ("x64", "arm64"), light.windows_feed("canary"), (246_000_000, 249_000_000)),
    Package("light", "mac", ("arm64",), _key(CANARY, "mac-arm64.dmg", "HermesLight"), (155_000_000,)),
)


@pytest.mark.parametrize("tag,archive,channel", [(CANARY, CANARY, "canary"), ("v1.0.0", "rc.1-v1.0.0", "stable")])
def test_a_channel_page_offers_one_download_per_computer_and_names_its_build(tag, archive, channel):
    page_text = channel_page.render_channel_page(tag, _desktop_keys(tag, archive), BASE)
    page = _Page(page_text)

    assert page.downloads == [_key(tag, "mac-arm64.dmg", archive=archive), f"releases/win32/{channel}/{channel}.appinstaller"]
    metadata = _BuildMetadata()  # what `hermes update` reads from this page
    metadata.feed(page_text)
    assert metadata.tags == [tag]
    other = "stable" if channel == "canary" else "canary"
    assert f"{BASE}/{r2.channel_page_key_for(other)}" in {href for _, href in page.links}
    # Works without JavaScript, and every in-page link has somewhere to go.
    assert page.scripts == ["application/json"]
    assert {href[1:] for _, href in page.links if href.startswith("#")} <= page.ids
    assert ("hermes backup" in page.text) == (channel == "canary")


def test_the_candidates_receipts_decide_the_page():
    manifest = {
        "tag": "v1.0.0", "archive": "rc.1-v1.0.0", "smoke_results": SMOKED,
        "files": [{"path": key.rsplit("/", 1)[-1], "size": 1_500_000_000} for key in _desktop_keys("v1.0.0")],
    }
    page = channel_page.render_channel_page_from_manifest(manifest, BASE)
    assert page == channel_page.render_channel_page(
        "v1.0.0", _desktop_keys("v1.0.0", "rc.1-v1.0.0"), BASE, smoke_results=SMOKED, sizes=channel_page.file_sizes(manifest))
    assert _Page(page).text.count("1.5 GB") == 2

    with pytest.raises(ValueError, match="No downloadable"):
        channel_page.render_channel_page_from_manifest({**manifest, "files": []}, BASE)


def test_every_order_of_the_canary_jobs_ends_in_the_same_page():
    steps = {
        "linux": lambda page: channel_page.with_linux(page, tag=CANARY, sizes=_linux_sizes()),
        "light": lambda page: channel_page.with_light(page, tag=CANARY, packages=LIGHT),
        "light again": lambda page: channel_page.with_light(page, tag=CANARY, packages=LIGHT),
    }
    start = channel_page.render_channel_page(CANARY, _desktop_keys(CANARY), BASE, past=("canary.20261207T064730Z-v1.0.0",))
    results = set()
    for order in permutations(steps):
        page = start
        for name in order:
            page = steps[name](page)
        results.add(page)

    [result] = results
    page = _Page(result)
    assert page.downloads == [
        _key(CANARY, "mac-arm64.dmg", "HermesLight"), light.windows_feed("canary"),
        _key(CANARY, "mac-arm64.dmg"), "releases/win32/canary/canary.appinstaller",
        _key(CANARY, "linux-x86_64.AppImage"), _key(CANARY, "linux-arm64.AppImage"),
    ]
    assert page.choices == ["pick-light", "pick-desktop"]
    assert "December 7, 06:47 UTC" in page.text


def test_the_choice_appears_only_when_there_is_one():
    page = channel_page.render_channel_page(CANARY, _desktop_keys(CANARY), BASE)
    assert _Page(page).choices == []
    both = channel_page.with_light(page, tag=CANARY, packages=LIGHT)
    assert _Page(both).choices == ["pick-light", "pick-desktop"]
    assert both.count(" checked>") == 1 and 'id="pick-light" checked>' in both  # Light is the default download
    assert channel_page.with_light(both, tag=CANARY, packages=()) == page


@pytest.mark.parametrize("case", ["another build", "no data", "broken data", "two builds", "data of another build"])
def test_a_page_that_is_not_this_builds_is_never_rebuilt(case):
    page = channel_page.render_channel_page(CANARY, _desktop_keys(CANARY), BASE)
    newer = "canary.20261209T064730Z-v1.0.0"
    meta = f'<meta name="hermes-build" content="{CANARY}">'
    pages = {
        "another build": channel_page.render_channel_page(newer, _desktop_keys(newer), BASE),
        "no data": page.replace('id="hermes-page"', 'id="other"'),
        "broken data": page.replace('id="hermes-page">{', 'id="hermes-page">'),
        "two builds": page.replace(meta, meta * 2),
        "data of another build": page.replace(f'"tag":"{CANARY}"', f'"tag":"{newer}"'),
    }
    assert pages[case] != page
    assert channel_page.with_linux(pages[case], tag=CANARY, sizes=_linux_sizes()) is None
    assert channel_page.with_light(pages[case], tag=CANARY, packages=LIGHT) is None


@pytest.mark.parametrize("wrong", [
    None, _key(CANARY, "linux-x64.AppImage"), _key(CANARY, "mac-arm64.dmg"),
    _key(CANARY, "linux-x86_64.AppImage", "HermesLight"), _key("canary.20261208T064730Z-v0.9.0", "linux-x86_64.AppImage"),
    f"../escape/{_key(CANARY, 'linux-x86_64.AppImage').rsplit('/', 1)[-1]}",
])
def test_linux_is_added_only_as_this_builds_two_appimages(wrong):
    page = channel_page.render_channel_page(CANARY, _desktop_keys(CANARY), BASE)
    sizes = {_key(CANARY, "linux-arm64.AppImage"): 1, **({wrong: 1} if wrong else {})}
    assert channel_page.with_linux(page, tag=CANARY, sizes=sizes) is None


@pytest.mark.parametrize("results,claimed", [
    (SMOKED, True), ({**SMOKED, "smoke-win32-arm64": {"result": "skipped"}}, False), ({}, False), (None, False)])
def test_the_page_says_downloads_were_tested_only_when_all_of_them_were(results, claimed):
    page = channel_page.render_channel_page(CANARY, _desktop_keys(CANARY), BASE, smoke_results=results)
    assert ("was installed, opened and used to send a chat" in _Page(page).text) == claimed


@pytest.mark.parametrize("x64,arm64,shown", [
    (1_766_593_456, 1_525_525_235, "1.5–1.8 GB"), (246_000_000, 249_000_000, "246–249 MB"),
    (999_700_000, 940_000_000, "940 MB–1.0 GB"), (155_000_000, 155_000_001, "155 MB"), (1_000_000_000, None, "—")])
def test_the_size_covers_every_architecture_or_is_left_out(x64, arm64, shown):
    sizes = {_key(CANARY, "win-x64.msixbundle"): x64, _key(CANARY, "win-arm64.msixbundle"): arm64}
    page = channel_page.render_channel_page(CANARY, list(sizes), BASE, sizes=sizes)
    assert f'class="num">{shown}</td>' in page


def test_embedded_data_cannot_end_its_element_early():
    page = channel_page.render_channel_page(CANARY, _desktop_keys(CANARY), BASE, repo="o/</script><b>")
    state = channel_page.read_state(page, CANARY)
    assert state is not None and state.repo == "o/</script><b>"
    assert "<b>" not in page


def test_past_builds_are_the_newest_published_canaries_before_this_one(monkeypatch):
    def tag(day):
        return f"canary.202612{day:02}T064730Z-v1.0.0"

    listed = [{"tagName": name, "isDraft": draft} for name, draft in (
        ("v1.0.0", False), (tag(9), False), (CANARY, False), (tag(7), True), *((tag(day), False) for day in (1, 6, 3, 5, 2, 4)))]
    monkeypatch.setattr(rbt.subprocess, "run", lambda argv, **_: subprocess.CompletedProcess(argv, 0, json.dumps(listed), ""))
    assert rbt.published_canaries_before(CANARY, "o/r") == tuple(tag(day) for day in (6, 5, 4, 3, 2))

    def fail(argv, **_):
        raise failure

    monkeypatch.setattr(rbt.subprocess, "run", fail)
    for failure in (subprocess.CalledProcessError(1, "gh"), subprocess.TimeoutExpired("gh", 60)):
        assert rbt.published_canaries_before(CANARY, "o/r") == ()
