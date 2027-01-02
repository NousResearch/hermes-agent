"""The canary and stable downloads pages, ``releases/<channel>/index.html``.

Several jobs contribute to one canary page: ``publish-canary`` writes it, then the Linux and Hermes
Light jobs each add what they published. On stable, promotion writes it and the sequencer then adds
Hermes Light. The page therefore carries its own data (``PageState``) as JSON, and every job rebuilds
the whole page from that data instead of editing its HTML.
"""
from __future__ import annotations

import base64
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from functools import cache
import html
import json
from pathlib import Path
import re
from urllib.parse import quote

from hermes_cli.update_channel import canary_timestamp, release_version
from scripts.releases import r2
from scripts.releases.downloads_page import (
    BUILD_META_RE,
    DEFAULT_REPO,
    filter_names_for_version,
    parse_assets,
    recorded_build,
)

ASSETS = Path(__file__).with_name("channel_page_assets")
_STATE_RE = re.compile(r'<script type="application/json" id="hermes-page">(.*?)</script>', re.DOTALL)
# (system, architectures) in the order the page lists them: name, oldest supported system, processor.
_SYSTEMS: dict[tuple[str, tuple[str, ...]], tuple[str, str, str]] = {
    ("mac", ("arm64",)): ("macOS", "macOS 13 or later", "Apple Silicon"),
    ("win", ("x64", "arm64")): ("Windows", "Windows 11 22H2 or later", "x64 and ARM64"),
    ("linux", ("x64",)): ("Linux", "Ubuntu 22.04, Debian 12 or later", "x64"),
    ("linux", ("arm64",)): ("Linux", "Ubuntu 24.04, Debian 13 or later", "ARM64"),
}
_SMOKE_JOBS = {
    ("mac", "arm64"): "smoke-darwin-arm64",
    ("win", "x64"): "smoke-win32-x64",
    ("win", "arm64"): "smoke-win32-arm64",
}
# Light comes first: it is the default download, and the first app offered is the one preselected.
_NAMES = {"light": "Hermes Light", "desktop": "Hermes Desktop"}
_ORDER = [(app, system, arches) for app in _NAMES for system, arches in _SYSTEMS]
_ICONS = {
    "desktop": '<rect x="3" y="4" width="18" height="12" rx="2"/><path d="M8 20h8M12 16v4"/>'
               '<path d="m10 8-2 2 2 2M14 8l2 2-2 2"/>',
    "light": '<rect x="2" y="10" width="9" height="8" rx="1.5"/><path d="M4.5 21h4"/>'
             '<rect x="16" y="3" width="6" height="18" rx="1.5"/><path d="M19 7h.01M11 14h5"/>',
}
_CHOICES = {
    "light": "The small download. Connect to an agent somewhere else, or add one to this computer later "
             "from inside the app. Pick this one if you’re not sure.",
    "desktop": "The large download, with the agent already inside.",
}
_SECTIONS = {
    "light": "The app without an agent. When you open it, you connect to one running on another computer or "
             "server, or add the full agent to this computer.",
    "desktop": "The full app, with the agent on this computer.",
}
_BACKUP_WARNING = (
    '<div class="note" role="note" aria-label="Warning"><svg viewBox="0 0 24 24" aria-hidden="true">'
    '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/>'
    '<path d="M12 9v4"/><path d="M12 17h.01"/></svg><div><strong>Back up your Hermes folder first</strong>'
    "<p>Canary and stable share the same chats and settings. Going back to stable gives you the older app, "
    "not your older data. To make a backup, run <code>hermes backup</code> in a terminal.</p>"
    "<p>The folder is <code>~/.hermes/</code> on macOS and Linux, and <code>%LOCALAPPDATA%\\hermes\\</code> on "
    "Windows (<code>%USERPROFILE%\\.hermes\\</code> on older installs). If you set <code>HERMES_HOME</code>, "
    "it is there instead.</p></div></div>"
)


@dataclass(frozen=True)
class Package:
    """One download: ``key`` is its object in the bucket, ``sizes`` one entry per architecture when known."""

    app: str
    system: str
    arches: tuple[str, ...]
    key: str
    sizes: tuple[int, ...] = ()


@dataclass(frozen=True)
class PageState:
    """Everything a channel page shows. ``smoke_tested`` covers every package listed."""

    tag: str
    repo: str
    base_url: str
    packages: tuple[Package, ...]
    smoke_tested: bool = False
    past: tuple[str, ...] = ()


def _dump(state: PageState) -> str:
    return json.dumps(asdict(state), separators=(",", ":"), sort_keys=True).replace("<", "\\u003c")


def _load(text: str) -> PageState:
    raw = json.loads(text)
    return PageState(
        tag=raw["tag"], repo=raw["repo"], base_url=raw["base_url"],
        packages=tuple(
            Package(row["app"], row["system"], tuple(row["arches"]), row["key"], tuple(row["sizes"]))
            for row in raw["packages"]),
        smoke_tested=raw["smoke_tested"], past=tuple(raw["past"]))


def read_state(page: str, tag: str) -> PageState | None:
    """The data ``page`` was built from, or None unless it is exactly one page describing ``tag``."""
    found = _STATE_RE.findall(page)
    if len(found) != 1 or len(BUILD_META_RE.findall(page)) != 1 or recorded_build(page) != tag:
        return None
    try:
        state = _load(found[0])
    except (KeyError, TypeError, ValueError):
        return None
    return state if state.tag == tag else None


def _known(sizes: Iterable[int | None]) -> tuple[int, ...]:
    """The sizes, or nothing when any is missing: a partial range would understate the download."""
    found = tuple(size or 0 for size in sizes)
    return found if all(found) else ()


def desktop_packages(tag: str, keys: Iterable[str], sizes: Mapping[str, int | None]) -> tuple[Package, ...]:
    """The Hermes Desktop downloads among ``keys``. Windows is its channel's App Installer feed, which
    installs the right architecture and keeps it updated."""
    assets = parse_assets(list(keys))["HermesBundled"]
    packages = [Package("desktop", system, (arch,), key, _known([sizes.get(key)]))
                for (system, arch), (key, _ext) in assets.items() if system != "win"]
    windows = [assets[slot][0] for slot in (("win", "x64"), ("win", "arm64")) if slot in assets]
    if windows:
        channel = r2.channel_for_tag(tag)
        feed = f"releases/win32/{channel}/{channel}.appinstaller"
        packages.append(Package("desktop", "win", ("x64", "arm64"), feed, _known(sizes.get(key) for key in windows)))
    return tuple(packages)


def _smoke_tested(keys: Iterable[str], results: Mapping[str, Mapping[str, object]] | None) -> bool:
    jobs = [_SMOKE_JOBS.get(slot) for slot in parse_assets(list(keys))["HermesBundled"]]
    return bool(jobs) and all(job and (results or {}).get(job, {}).get("result") == "success" for job in jobs)


def render_channel_page(
    tag: str,
    keys: Iterable[str],
    base_url: str,
    *,
    repo: str = DEFAULT_REPO,
    smoke_results: Mapping[str, Mapping[str, object]] | None = None,
    sizes: Mapping[str, int | None] | None = None,
    past: Iterable[str] = (),
) -> str:
    """The page for ``tag``'s channel. Hermes Light is not read from ``keys``: only what its own
    publication made live is offered (``with_light``)."""
    names = list(keys)
    return render(PageState(
        tag=tag, repo=repo, base_url=base_url, packages=desktop_packages(tag, names, sizes or {}),
        smoke_tested=_smoke_tested(names, smoke_results), past=tuple(past)))


def file_sizes(manifest: Mapping) -> dict[str, int | None]:
    """Each candidate file's object key and receipted size."""
    return {r2.staging_key_for(manifest["archive"], item["path"]): item.get("size")
            for item in manifest.get("files", [])}


def render_channel_page_from_manifest(manifest: Mapping, base_url: str, *, repo: str = DEFAULT_REPO) -> str:
    """The channel page of an accepted candidate, from its receipt-backed files alone."""
    tag = manifest["tag"]
    version = release_version(tag)
    if version is None:
        raise ValueError(f"Not a release tag: {tag!r}")
    sizes = file_sizes(manifest)
    keys = filter_names_for_version(list(sizes), version)
    if not desktop_packages(tag, keys, {}):
        raise ValueError(f"No downloadable desktop artifacts in candidate manifest for {tag}")
    return render_channel_page(
        tag, keys, base_url, repo=repo, smoke_results=manifest.get("smoke_results"), sizes=sizes)


def _rebuilt(page: str, tag: str, packages: tuple[Package, ...], replaces: Callable[[Package], bool]) -> str | None:
    state = read_state(page, tag)
    if state is None:
        return None
    kept = tuple(package for package in state.packages if not replaces(package))
    return render(replace(state, packages=(*kept, *packages)))


def with_linux(page: str, *, tag: str, sizes: Mapping[str, int | None]) -> str | None:
    """``page`` offering the Hermes Desktop AppImages keyed in ``sizes``, or None unless they are
    exactly this build's x64 and ARM64 ones and the page describes this build."""
    version = release_version(tag)
    try:
        for key in sizes:
            r2.relative_artifact_path(key)
    except ValueError:
        return None
    if not version or len(filter_names_for_version(list(sizes), version)) != len(sizes):
        return None
    packages = desktop_packages(tag, sizes, sizes)
    if len(sizes) != 2 or {(p.system, p.arches) for p in packages} != {("linux", ("x64",)), ("linux", ("arm64",))}:
        return None
    return _rebuilt(page, tag, packages, lambda p: p.app == "desktop" and p.system == "linux")


def with_light(page: str, *, tag: str, packages: tuple[Package, ...]) -> str | None:
    """``page`` offering exactly these Hermes Light packages, or None when it describes another build."""
    return _rebuilt(page, tag, packages, lambda p: p.app == "light")


@cache
def _style() -> str:
    font = base64.b64encode((ASSETS / "inter.woff2").read_bytes()).decode("ascii")
    css = (ASSETS / "page.css").read_text(encoding="utf-8-sig").strip()
    return css.replace("FONT_DATA_URL", f"data:font/woff2;base64,{font}")


@cache
def _logos() -> str:
    images = []
    for theme, css_class in (("light", "l"), ("dark", "d")):
        data = base64.b64encode((ASSETS / f"logo-{theme}.png").read_bytes()).decode("ascii")
        images.append(f'<img class="{css_class}" alt="" src="data:image/png;base64,{data}">')
    return "".join(images)


def _icon(app: str) -> str:
    return f'<svg class="ico" viewBox="0 0 24 24" aria-hidden="true">{_ICONS[app]}</svg>'


def _link(url: str, text: str, attributes: str = "") -> str:
    return f'<a{attributes} href="{html.escape(url, quote=True)}">{html.escape(text)}</a>'


def _size(size: int) -> tuple[str, str]:
    megabytes = round(size / 1_000_000)
    return (str(megabytes), "MB") if megabytes < 1000 else (f"{size / 1_000_000_000:.1f}", "GB")


def _size_range(sizes: Iterable[int], joiner: str) -> str:
    known = sorted(sizes)
    if not known:
        return "—"
    (low, low_unit), (high, high_unit) = _size(known[0]), _size(known[-1])
    if (low, low_unit) == (high, high_unit):
        return f"{low} {low_unit}"
    start = low if low_unit == high_unit else f"{low} {low_unit}"
    return f"{start}{joiner}{high} {high_unit}"


def _table(packages: Iterable[Package], base_url: str) -> str:
    rows = []
    for package in packages:
        system, needs, processor = _SYSTEMS[package.system, package.arches]
        attributes = f' class="btn" aria-label="Download for {system}, {processor}"'
        rows.append(
            f'<tr><td data-label="System"><strong>{system}</strong><small>{needs}</small></td>'
            f'<td data-label="Processor">{processor}</td>'
            f'<td data-label="Size" class="num">{_size_range(package.sizes, "–")}</td>'
            f'<td class="get">{_link(r2.public_url_for(base_url, package.key), "Download", attributes)}</td></tr>')
    return ("<table><thead><tr><th>System</th><th>Processor</th><th>Size</th>"
            '<th><span class="sr">Download</span></th></tr></thead>\n<tbody>\n' + "\n".join(rows) + "\n</tbody></table>")


def _section(app: str, packages: Iterable[Package], base_url: str, section_id: str) -> str:
    return (f'<section id="{section_id}"><h2>{_icon(app)}{_NAMES[app]}</h2><p>{_SECTIONS[app]}</p>\n'
            f"{_table(packages, base_url)}</section>")


def _downloads(state: PageState) -> str:
    by_app = {app: [p for p in state.packages if p.app == app] for app in _NAMES}
    offered = [app for app in _NAMES if by_app[app]]
    if not offered:
        return '<p id="downloads">There is nothing to download for this build.</p>'
    tested = ("Before publishing, the app was installed, opened and used to send a chat on each system below. "
              if state.smoke_tested else "")
    note = f'<p class="build">{tested}Once installed, the app gets new versions as updates.</p>'
    if len(offered) == 1:
        return f"{note}\n{_section(offered[0], by_app[offered[0]], state.base_url, 'downloads')}"
    inputs, cards = [], []
    for app in offered:
        checked = " checked" if app == offered[0] else ""
        sizes = _size_range((size for package in by_app[app] for size in package.sizes), " to ")
        inputs.append(f'<input type="radio" name="app" id="pick-{app}"{checked}>')
        cards.append(f'<label for="pick-{app}">{_icon(app)}<strong>{_NAMES[app]}</strong>'
                     f"<span>{_CHOICES[app]}</span><small>{sizes}</small></label>")
    sections = "\n".join(_section(app, by_app[app], state.base_url, app) for app in offered)
    return ('<h2 id="downloads">Which one do you need?</h2>\n'
            f'<div class="tabs">{"".join(inputs)}<div class="pick">{"".join(cards)}</div>\n{note}\n{sections}</div>')


def _built_at(tag: str) -> datetime:
    stamp = canary_timestamp(tag)
    if stamp is None:
        raise ValueError(f"Not a canary tag: {tag!r}")
    return datetime.strptime(f"{stamp}+0000", "%Y%m%dT%H%M%SZ%z")


def _core_version(tag: str) -> str:
    return (release_version(tag) or tag).partition("+")[0]


def _past_builds(state: PageState, repo_url: str) -> str:
    rows = []
    for tag in state.past:
        built = _built_at(tag)
        link = _link(f"{repo_url}/releases/tag/{quote(tag, safe='')}", f"{built:%B} {built.day}, {built:%H:%M} UTC")
        rows.append(f"<li>{link}<span>based on {_core_version(tag)}</span></li>")
    return f'<ul class="plain">{"".join(rows)}</ul>' if rows else ""


def _canary_body(state: PageState, repo_url: str, changes: str) -> str:
    built = _built_at(state.tag)
    stable = _link(r2.public_url_for(state.base_url, r2.channel_page_key_for("stable")), "stable app")
    report = _link(f"{repo_url}/issues/new?template=bug_report.yml", "report it on GitHub")
    every_build = _link(f"{repo_url}/releases?q=canary&expanded=true", "All canary builds on GitHub")
    return "\n".join([
        "<h1>Hermes Agent Canary</h1>",
        "<p>The nightly preview of Hermes Agent, for trying new changes before they reach stable. "
        f"It installs as a separate app and won’t replace the {stable}.</p>",
        f"<p>Canary builds get less testing than stable, so expect some bugs. If you find one, {report}.</p>",
        f'<p class="build">Built {built:%B} {built.day}, {built.year}, based on {_core_version(state.tag)}. {changes}</p>',
        _BACKUP_WARNING,
        _downloads(state),
        f'<h2 id="past">Past builds</h2>{_past_builds(state, repo_url)}<p>{every_build}</p>',
    ])


def _stable_body(state: PageState, repo_url: str, changes: str) -> str:
    canary = _link(r2.public_url_for(state.base_url, r2.channel_page_key_for("canary")), "Canary")
    return "\n".join([
        "<h1>Hermes Agent</h1>",
        "<p>The current stable version of Hermes Agent. To try new changes before they’re released, "
        f"install {canary} next to it.</p>",
        f'<p class="build">Version {_core_version(state.tag)}. {changes}</p>',
        _downloads(state),
        f'<h2 id="past">Other versions</h2><p>{_link(f"{repo_url}/releases", "All releases on GitHub")}</p>',
    ])


def render(state: PageState) -> str:
    """The whole page. The same packages give the same bytes, whichever job added them first."""
    state = replace(state, packages=tuple(
        sorted(state.packages, key=lambda p: _ORDER.index((p.app, p.system, p.arches)))))
    canary = r2.channel_for_tag(state.tag) == "canary"
    repo_url = f"https://github.com/{quote(state.repo, safe='/')}"
    changes = _link(f"{repo_url}/releases/tag/{quote(state.tag, safe='')}", "See what changed")
    if canary:
        title, badge, past, other = "Hermes Agent Canary", ' <span class="tag">Canary</span>', "Past builds", "stable"
        other_name, body = "Stable version", _canary_body(state, repo_url, changes)
    else:
        title, badge, past, other = "Hermes Agent downloads", "", "Other versions", "canary"
        other_name, body = "Canary (nightly)", _stable_body(state, repo_url, changes)
    links = "".join(_link(url, text, ' class="sub"') for url, text in (
        (r2.public_url_for(state.base_url, r2.channel_page_key_for(other)), other_name),
        ("https://hermesagent.com/docs", "Docs"),
        (repo_url, "GitHub"),
        ("https://discord.gg/NousResearch", "Discord"),
    ))
    return (
        '<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f'<meta name="hermes-build" content="{html.escape(state.tag, quote=True)}">\n'
        f"<title>{title}</title>\n<style>{_style()}</style>\n"
        f'<script type="application/json" id="hermes-page">{_dump(state)}</script>\n</head>\n<body>\n'
        '<div class="shell"><aside><div class="stick">\n'
        f'<a class="brand" href="https://hermesagent.com/">{_logos()}Hermes Agent{badge}</a>\n'
        '<nav aria-label="Page"><h2>This page</h2><a class="sub" href="#downloads">Downloads</a>'
        f'<a class="sub" href="#past">{past}</a><h2>More</h2>{links}</nav>\n'
        f"</div></aside>\n<main>\n{body}\n</main></div>\n</body>\n</html>\n"
    )
