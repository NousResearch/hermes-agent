"""Shared pure rendering and ordering helpers for R2 release download pages."""
from __future__ import annotations

import html
import json
import re
from urllib.parse import quote, unquote

from scripts.releases import r2, semver, stable, versioning

DEFAULT_REPO = "NousResearch/hermes-agent"

_ASSET_RE = re.compile(
    r"^(?P<app>HermesBundled|HermesLight)-(?P<version>[^-]+)"
    r"-(?P<os>mac|win|linux)-(?P<arch>x86_64|x64|arm64)\.(?P<ext>dmg|msixbundle|msix|AppImage)$"
)
_VALID_ASSETS = frozenset({
    ("mac", "arm64", "dmg"),
    ("win", "x64", "msixbundle"),
    ("win", "arm64", "msixbundle"),
    ("win", "x64", "msix"),
    ("win", "arm64", "msix"),
    ("linux", "x86_64", "AppImage"),
    ("linux", "arm64", "AppImage"),
})

_OS_LABEL = {"mac": "macOS", "win": "Windows", "linux": "Linux (AppImage)"}
_ARCH_LABEL = {
    ("mac", "arm64"): "Apple Silicon (M-series)",
    ("win", "x64"): "x86 (64-bit)",
    ("win", "arm64"): "ARM (arm64 / aarch64)",
    ("linux", "x64"): "x86 (64-bit)",
    ("linux", "arm64"): "ARM (arm64 / aarch64)",
}
_KIND_LABEL = {
    "dmg": "DMG",
    "msixbundle": "MSIXBUNDLE (manual install and updates)",
    "msix": "MSIX",
    "AppImage": "AppImage",
}
_BUNDLED_SECTION_TITLE = "Hermes Desktop"
_LIGHT_SECTION_TITLE = "Hermes Light (remote-only client)"
VERIFIED_MSIXBUNDLE_LABEL = "MSIXBUNDLE (automatic updates)"
WINDOWS_APPINSTALLER_ARCH_LABEL = "Universal (x64 + ARM64)"
WINDOWS_APPINSTALLER_LABEL = "App Installer (automatic updates)"
LINUX_ROWS_MARKER = "<!-- hermes-linux-rows -->"
_EXT_PRIORITY = {"msixbundle": 2, "msix": 1}
_ROW_ORDER = [("mac", "arm64"), ("win", "x64"), ("win", "arm64"),
              ("linux", "x64"), ("linux", "arm64")]

_SMOKE_SCOPE = (
    "Download availability is independent of smoke status. Each result covers all native legs "
    "in that format group. Diagnostic Linux AppImage install/chat smokes run independently of "
    "the required table below; unsigned Store envelopes are not install-smoked. "
    "No-upload dry tags have no download handoff and are not smoke-qualified."
)

_PAGE_STYLE = (
    "body{font:15px/1.5 system-ui,-apple-system,'Segoe UI',sans-serif;margin:2rem auto;"
    "max-width:54rem;padding:0 1rem;color:#1a1a1a;background:#fff}"
    "h1{font-size:1.4rem}h2{font-size:1.05rem;margin-top:1.75rem}"
    "p{color:#444}.caution{padding:.65rem .85rem;border-left:4px solid #b45309;background:#fffbeb;color:#1a1a1a}"
    "table{border-collapse:collapse;width:100%}"
    "th,td{text-align:left;padding:.45rem .6rem;border-bottom:1px solid #dcdcdc}"
    "th{font-weight:600}a{color:#0a58ca}code{font-size:.95em;white-space:pre-wrap;overflow-wrap:anywhere}"
)

_BUILD_META_RE = re.compile(r'<meta name="hermes-build" content="([^"]*)"')

_COMMIT_CLAIM_ASSETS = (
    ("Windows", "Universal (x64 + arm64)", "MSIXBUNDLE", r"^HermesBundled-[^-]+-win\.msixbundle$"),
    ("Windows", "x86 (64-bit)", "MSIXBUNDLE", r"^HermesBundled-[^-]+-win-x64\.msixbundle$"),
    ("Windows", "ARM (arm64 / aarch64)", "MSIXBUNDLE", r"^HermesBundled-[^-]+-win-arm64\.msixbundle$"),
    ("Windows", "x86 (64-bit)", "MSIX", r"^HermesBundled-[^-]+-win-x64\.msix$"),
    ("Windows", "ARM (arm64 / aarch64)", "MSIX", r"^HermesBundled-[^-]+-win-arm64\.msix$"),
    ("macOS", "Apple Silicon (M-series)", "DMG", r"^HermesBundled-[^-]+-mac-arm64\.dmg$"),
    ("macOS", "Apple Silicon (M-series)", "ZIP", r"^HermesBundled-[^-]+-mac-arm64\.zip$"),
    ("Termux (Android)", "ARM64 (aarch64)", ".deb", r"^.*\.deb$"),
)


def parse_assets(names: list[str]) -> dict[str, dict[tuple[str, str], tuple[str, str]]]:
    """{app: {(os, arch): (full_key, ext)}} for table-shaped assets only."""
    out: dict[str, dict[tuple[str, str], tuple[str, str]]] = {"HermesBundled": {}, "HermesLight": {}}
    for name in names:
        base = name.rsplit("/", 1)[-1]
        match = _ASSET_RE.match(base)
        if not match:
            continue
        os_name, arch, ext = match.group("os"), match.group("arch"), match.group("ext")
        if (os_name, arch, ext) not in _VALID_ASSETS:
            continue
        norm_arch = "x64" if arch == "x86_64" else arch
        slot = out[match.group("app")]
        existing = slot.get((os_name, norm_arch))
        if existing is not None and _EXT_PRIORITY.get(existing[1], 0) > _EXT_PRIORITY.get(ext, 0):
            continue
        slot[(os_name, norm_arch)] = (name, ext)
    return out


def _has_bundled_windows_assets(assets_by_app: dict) -> bool:
    bundled = assets_by_app.get("HermesBundled") or {}
    return any(slot in bundled for slot in (("win", "x64"), ("win", "arm64")))


def channel_windows_appinstaller_key(channel: str, assets_by_app: dict) -> str | None:
    """Return the channel's universal Windows App Installer key when bundled Windows assets exist."""
    if channel not in {"canary", "stable"} or not _has_bundled_windows_assets(assets_by_app):
        return None
    return f"releases/win32/{channel}/{channel}.appinstaller"


def table_rows(
    assets_by_app: dict,
    *,
    windows_autoupdate_verified: bool = False,
    windows_appinstaller_key: str | None = None,
    light_appinstaller_key: str | None = None,
) -> list[tuple[str, list[tuple[str, str, str, str]]]]:
    """[(section title, [(os label, arch label, kind label, object key), ...]), ...]."""
    appinstaller_keys = {"HermesBundled": windows_appinstaller_key, "HermesLight": light_appinstaller_key}
    sections: list[tuple[str, list[tuple[str, str, str, str]]]] = []
    for app, title in (("HermesBundled", _BUNDLED_SECTION_TITLE), ("HermesLight", _LIGHT_SECTION_TITLE)):
        rows = []
        appinstaller_added = False
        for key in _ROW_ORDER:
            entry = assets_by_app.get(app, {}).get(key)
            if not entry:
                continue
            appinstaller_key = appinstaller_keys[app]
            if appinstaller_key and key[0] == "win" and not appinstaller_added:
                rows.append((
                    _OS_LABEL["win"],
                    WINDOWS_APPINSTALLER_ARCH_LABEL,
                    WINDOWS_APPINSTALLER_LABEL,
                    appinstaller_key,
                ))
                appinstaller_added = True
            name, ext = entry
            kind = (
                VERIFIED_MSIXBUNDLE_LABEL
                if windows_autoupdate_verified and app == "HermesBundled" and ext == "msixbundle"
                else _KIND_LABEL[ext]
            )
            rows.append((_OS_LABEL[key[0]], _ARCH_LABEL[key], kind, name))
        if rows:
            sections.append((title, rows))
    return sections


def filter_names_for_version(names: list[str], version: str) -> list[str]:
    """Table-shaped names whose embedded version matches `version` (exact, not prefix).

    Accepts both the canonical filename-safe form (``+`` -> ``_``) and legacy
    ``+`` filenames so historical canary/commit archives render cleanly.
    """
    from hermes_cli.update_channel import artifact_version

    accepted = {version, artifact_version(version)}
    out = []
    for name in names:
        base = name.rsplit("/", 1)[-1]
        match = _ASSET_RE.match(base)
        if (
            match
            and match.group("version") in accepted
            and (match.group("os"), match.group("arch"), match.group("ext")) in _VALID_ASSETS
        ):
            out.append(name)
    return out


def smoke_rows(results: dict | None) -> list[tuple[str, str]]:
    statuses = {"success": "Passed", "failure": "Failed", "cancelled": "Cancelled", "skipped": "Not run"}
    return [(label, statuses.get((results or {}).get(job, {}).get("result"), "Not run (no result)"))
            for job, label in stable.SMOKE_JOBS.items()]


def smoke_markdown(results: dict | None) -> str:
    return ("### Native install/chat smoke\n\n" + _SMOKE_SCOPE
            + "\n\n| Packages | Smoke status |\n|---|---|\n"
            + "\n".join(f"| {label} | {status} |" for label, status in smoke_rows(results)))


def _table(
    headers: tuple[str, ...],
    rows: list[list[str]],
    *,
    trailing_comment: str | None = None,
) -> list[str]:
    head = "".join(f"<th>{html.escape(name)}</th>" for name in headers)
    body = ["<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows]
    if trailing_comment:
        body.append(trailing_comment)
    return [f"<table>\n<thead><tr>{head}</tr></thead>\n<tbody>", *body, "</tbody>\n</table>"]


def _link(url: str) -> str:
    return f'<a href="{html.escape(url, quote=True)}">'


def _page(title: str, build: str, body: list[str]) -> str:
    return (
        '<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f'<meta name="hermes-build" content="{html.escape(build, quote=True)}">\n'
        f"<title>{html.escape(title)}</title>\n<style>{_PAGE_STYLE}</style>\n</head>\n<body>\n"
        + "\n".join(body)
        + "\n</body>\n</html>\n"
    )


def smoke_html(results: dict | None) -> list[str]:
    return ["<h2>Native install/chat smoke</h2>", f"<p>{html.escape(_SMOKE_SCOPE)}</p>",
            *_table(("Packages", "Smoke status"),
                    [[html.escape(label), html.escape(status)] for label, status in smoke_rows(results)])]


def _bundle_env_html(bundle_env: dict[str, str | None] | None) -> list[str]:
    if not bundle_env:
        return []
    from scripts.releases.bundle_env import validate

    return [
        "<h2>Bundle environment</h2>",
        "<p>Explicit non-secret desktop bundle overrides only. Runtime values override defaults; "
        "Unset always removes the variable. String values use JSON notation.</p>",
        *_table(("Variable", "Value / action"), [
            [f"<code>{html.escape(key)}</code>", "Unset" if value is None else
             f"<code>{html.escape(json.dumps(value, ensure_ascii=False))}</code>"]
            for key, value in sorted(validate(bundle_env).items())
        ]),
    ]


def commit_claim_rows(names: list[str]) -> list[tuple[str, str, str, str]]:
    """[(platform label, arch label, kind label, full object key)] for staged commit-claim files."""
    rows: list[tuple[str, str, str, str]] = []
    for platform, arch, kind, pattern in _COMMIT_CLAIM_ASSETS:
        matched = sorted(key for key in names if re.fullmatch(pattern, key.rsplit("/", 1)[-1]))
        for key in matched:
            rows.append((platform, arch, kind, key))
    return rows


def _page_intro(
    tag: str,
    repo: str,
    *,
    commit_page: bool,
    commit: str | None,
    bundle_env: dict[str, str | None] | None,
    channel_page: bool,
    is_attempt: bool,
    has_channel_appinstaller: bool = False,
) -> tuple[str, list[str]]:
    if commit_page:
        if not commit or not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise ValueError("A commit build page needs its exact source commit")
        commit_url = f"https://github.com/{quote(repo, safe='/')}/commit/{commit}"
        title = "Hermes Desktop commit build"
        return title, [
            f"<h1>{html.escape(title)}</h1>",
            f"<p>Commit build <code>{html.escape(tag)}</code> of {_link(commit_url)}<code>{commit}</code></a>. "
            "It updates nothing: no release, channel, feed or Store listing. Only objects this build "
            "actually staged in the bucket are listed.</p>",
        ]
    if bundle_env:
        raise ValueError("Only a commit build page lists bundle defaults")
    channel = r2.channel_for_tag(tag)
    tag_url = f"https://github.com/{quote(repo, safe='/')}/releases/tag/{quote(tag, safe='')}"
    if has_channel_appinstaller:
        release_line = (
            f"<p>Release {_link(tag_url)}<code>{html.escape(tag)}</code></a>. "
            f"The Windows App Installer link follows the {html.escape(channel)} channel feed for automatic "
            "updates; direct package downloads below list only objects this release actually staged in the "
            "bucket.</p>"
        )
    else:
        release_line = (
            f"<p>Release {_link(tag_url)}<code>{html.escape(tag)}</code></a>. Only objects this release "
            "actually staged in the bucket are listed.</p>"
        )
    if channel_page and not is_attempt and channel == "canary":
        title = "Hermes Agent Canary — nightly preview builds"
        return title, [
            f"<h1>{html.escape(title)}</h1>",
            "<p>Hermes Agent Canary installs side by side with Hermes Agent Stable as a separate app "
            "and provides the <code>hermes-canary</code> CLI, without replacing your Stable installation.</p>",
            '<p class="caution"><strong>Back up your Hermes home directory before switching:</strong> '
            "Stable and Canary share the same Hermes home (<code>~/.hermes/</code> on macOS/Linux, "
            r"<code>%LOCALAPPDATA%\hermes\</code> on fresh Windows installs, "
            r"<code>%USERPROFILE%\.hermes\</code> on Windows installs still using the legacy directory, "
            "or <code>HERMES_HOME</code> if set) "
            "for sessions, config, and state. Reopening Stable restores the older app, not older data.</p>",
            release_line,
        ]
    title = f"Hermes Desktop {channel} builds"
    return title, [f"<h1>{html.escape(title)}</h1>", release_line]


def _section_table_html(
    title: str,
    rows: list[tuple[str, str, str, str]],
    base_url: str,
    *,
    allow_linux_marker: bool = True,
) -> list[str]:
    has_linux = any(os_name == _OS_LABEL["linux"] for os_name, _arch, _kind, _name in rows)
    marker = LINUX_ROWS_MARKER if allow_linux_marker and title == _BUNDLED_SECTION_TITLE and not has_linux else None
    return [
        f"<h2>{html.escape(title)}</h2>",
        *_table(
            ("OS", "Architecture", "Download"),
            [[html.escape(os_name), html.escape(arch),
              f"{_link(r2.public_url_for(base_url, name))}{html.escape(kind)}</a>"]
             for os_name, arch, kind, name in rows],
            trailing_comment=marker,
        ),
    ]


def render_page(tag: str, assets_by_app: dict, base_url: str,
                incomplete_jobs: list[str] | None = None,
                run_url: str | None = None, *, repo: str = DEFAULT_REPO,
                smoke_results: dict | None = None, commit: str | None = None,
                bundle_env: dict[str, str | None] | None = None,
                commit_files: list[str] | None = None,
                windows_autoupdate_verified: bool = False,
                windows_appinstaller_key: str | None = None,
                channel_page: bool = False) -> str:
    """The tag/channel page: the release-body download table as HTML."""
    from hermes_cli.update_channel import is_commit_tag

    commit_page = is_commit_tag(tag)
    attempt = versioning.parse_attempt_ref(tag)
    effective_appinstaller_key = (
        windows_appinstaller_key
        if channel_page and not commit_page and attempt is None
        else None
    )
    has_channel_appinstaller = bool(effective_appinstaller_key and _has_bundled_windows_assets(assets_by_app))
    title, body = _page_intro(
        tag,
        repo,
        commit_page=commit_page,
        commit=commit,
        bundle_env=bundle_env,
        channel_page=channel_page,
        is_attempt=attempt is not None,
        has_channel_appinstaller=has_channel_appinstaller,
    )
    if attempt is not None:
        version = attempt[0]
        body.append("<p><strong>"
                    + html.escape(f"Attempt builds are not upgrade-safe: every attempt of {version} has the same "
                                  f"package version, so an installed attempt is not replaced by the published {version}.")
                    + "</strong></p>")
    if incomplete_jobs:
        body.append("<p><strong>Build incomplete.</strong> Jobs not successful: "
                    + html.escape(", ".join(incomplete_jobs))
                    + ". The channel page was not advanced.</p>")
    if commit_page and commit_files is not None:
        rows = commit_claim_rows(commit_files)
        if not rows:
            body.append("<p>No downloadable artifacts were staged for this build.</p>")
        else:
            body.append("<h2>Downloads</h2>")
            body.extend(_table(
                ("Platform", "Architecture", "Download"),
                [[html.escape(platform), html.escape(arch),
                  f"{_link(r2.public_url_for(base_url, key))}{html.escape(kind)} "
                  f"<code>{html.escape(key.rsplit('/', 1)[-1])}</code></a>"]
                 for platform, arch, kind, key in rows],
            ))
    else:
        sections = table_rows(
            assets_by_app,
            windows_autoupdate_verified=windows_autoupdate_verified,
            windows_appinstaller_key=effective_appinstaller_key,
        )
        if not sections:
            body.append("<p>No downloadable artifacts were staged for this build.</p>")
        for section_title, rows in sections:
            body.extend(_section_table_html(section_title, rows, base_url, allow_linux_marker=not commit_page))
    if incomplete_jobs and run_url:
        body.append("<h2>Build diagnostics</h2>")
        body.extend(_table(
            ("Job", "Diagnostics"),
            [[html.escape(job), f"{_link(run_url)}View build run</a>"] for job in incomplete_jobs],
        ))
    body.extend(smoke_html(smoke_results))
    body.extend(_bundle_env_html(bundle_env))
    return _page(title, tag, body)


def render_channel_page_from_manifest(
    manifest: dict,
    base_url: str,
    *,
    repo: str = DEFAULT_REPO,
    vm_proofs: object = None,
) -> str:
    """Render a channel downloads page purely from receipt-backed candidate manifest files."""
    from hermes_cli.update_channel import release_version
    from scripts.bundles.msix_autoupdate import has_verified_windows_autoupdate

    tag = manifest["tag"]
    archive = manifest["archive"]
    version = release_version(tag)
    if version is None:
        raise ValueError(f"Not a release tag: {tag!r}")
    names = filter_names_for_version(
        [r2.staging_key_for(archive, item["path"]) for item in manifest.get("files", [])],
        version,
    )
    assets = parse_assets(names)
    if not table_rows(assets):
        raise ValueError(f"No downloadable desktop artifacts in candidate manifest for {tag}")
    verified = (
        has_verified_windows_autoupdate(manifest)
        if vm_proofs is None
        else has_verified_windows_autoupdate(manifest, proofs=vm_proofs)
    )
    channel = r2.channel_for_tag(tag)
    return render_page(
        tag,
        assets,
        base_url,
        repo=repo,
        smoke_results=manifest.get("smoke_results"),
        windows_autoupdate_verified=verified,
        windows_appinstaller_key=channel_windows_appinstaller_key(channel, assets),
        channel_page=True,
    )


def recorded_build(page: str | None) -> str | None:
    """The release tag or commit a page in the bucket describes."""
    match = _BUILD_META_RE.search(page or "")
    return (match.group(1) or None) if match else None


def supersedes(existing_page: str | None, tag: str) -> bool:
    """Whether `tag` may replace the channel page without regressing a newer release."""
    recorded = recorded_build(existing_page)
    if not recorded:
        return True
    from hermes_cli.update_channel import canary_timestamp, published_canary_timestamp

    recorded_stamp = published_canary_timestamp(recorded)
    tag_stamp = canary_timestamp(tag)
    if (recorded_stamp is not None) != (tag_stamp is not None):
        return False
    if tag_stamp is not None:
        return recorded_stamp <= tag_stamp
    try:
        return semver.compare(recorded.lstrip("v"), tag.lstrip("v")) <= 0
    except ValueError:
        return True


_DESKTOP_TBODY_RE = re.compile(
    r"(<h2>Hermes Desktop</h2>(?:(?!<h2\b|</table>).)*?<tbody>)(.*?)(</tbody>)",
    re.DOTALL,
)


def _validated_linux_rows(
    linux_keys: list[str] | tuple[str, ...],
    *,
    tag: str,
    base_url: str,
) -> list[tuple[str, str]] | None:
    from hermes_cli.update_channel import release_version

    version = release_version(tag)
    if not version:
        return None
    keys = list(linux_keys)
    try:
        for key in keys:
            r2.relative_artifact_path(key)
    except ValueError:
        return None
    matched = filter_names_for_version(keys, version)
    if len(matched) != len(keys):
        return None
    assets = parse_assets(matched)
    bundled = assets["HermesBundled"]
    if (
        len(keys) != 2
        or assets["HermesLight"]
        or set(bundled) != {("linux", "x64"), ("linux", "arm64")}
        or bundled[("linux", "x64")][1] != "AppImage"
        or bundled[("linux", "arm64")][1] != "AppImage"
    ):
        return None
    sections = table_rows(assets)
    if len(sections) != 1 or sections[0][0] != "Hermes Desktop":
        return None
    return [
        (
            _link(r2.public_url_for(base_url, key)),
            "<tr>"
            + f"<td>{html.escape(os_name)}</td>"
            + f"<td>{html.escape(arch)}</td>"
            + f"<td>{_link(r2.public_url_for(base_url, key))}{html.escape(kind)}</a></td>"
            + "</tr>",
        )
        for os_name, arch, kind, key in sections[0][1]
    ]


def insert_linux_rows_into_channel_page(
    html_text: str,
    *,
    tag: str,
    linux_keys: list[str] | tuple[str, ...],
    base_url: str,
) -> str | None:
    """Idempotently splice verified Linux x86_64 and arm64 AppImage rows into a channel page."""
    if not tag or not base_url or not base_url.strip():
        return None
    if len(_BUILD_META_RE.findall(html_text)) != 1 or recorded_build(html_text) != tag:
        return None
    rendered_rows = _validated_linux_rows(linux_keys, tag=tag, base_url=base_url)
    if rendered_rows is None:
        return None
    match = _DESKTOP_TBODY_RE.search(html_text)
    if match is None:
        return None
    tbody_inner = match.group(2)
    missing_rows = [row for href_tag, row in rendered_rows if href_tag not in tbody_inner]
    if not missing_rows:
        return html_text
    marker = "<!-- hermes-linux-rows -->"
    marker_count = tbody_inner.count(marker)
    if marker_count > 1:
        return None
    block = "\n".join(missing_rows)
    if marker_count == 1:
        updated_tbody = tbody_inner.replace(marker, block, 1)
    else:
        prefix = "" if (not tbody_inner or tbody_inner.endswith("\n")) else "\n"
        updated_tbody = f"{tbody_inner}{prefix}{block}\n"
    return html_text[:match.start(2)] + updated_tbody + html_text[match.end(2):]


_DESKTOP_SECTION_RE = re.compile(r"<h2>Hermes Desktop</h2>(?:(?!<h2\b).)*?</table>", re.DOTALL)
_LIGHT_SECTION_RE = re.compile(rf"\n<h2>{re.escape(_LIGHT_SECTION_TITLE)}</h2>(?:(?!<h2\b).)*?</table>", re.DOTALL)


def insert_light_section_into_channel_page(
    html_text: str,
    *,
    tag: str,
    light_keys: list[str],
    windows_appinstaller_key: str | None,
    base_url: str,
) -> str | None:
    """Put this canary's Hermes Light table after full Desktop's.

    A table already there lists this same canary, so what it lists stays: a republish that failed for
    one platform must not take away that platform's working links."""
    from hermes_cli.update_channel import release_version

    version = release_version(tag)
    if not version or len(_BUILD_META_RE.findall(html_text)) != 1 or recorded_build(html_text) != tag:
        return None
    if previous := _LIGHT_SECTION_RE.search(html_text):
        root = f"{base_url.rstrip('/')}/"
        listed = [unquote(html.unescape(href)).removeprefix(root) for href in re.findall(r'href="([^"]+)"', previous[0])]
        feeds = [key for key in listed if key.endswith(".appinstaller")]
        light_keys = sorted({*light_keys, *listed} - {*feeds})
        windows_appinstaller_key = windows_appinstaller_key or next(iter(feeds), None)
    assets = parse_assets(filter_names_for_version(light_keys, version))
    if len(assets["HermesLight"]) != len(light_keys):
        return None
    [(title, rows)] = table_rows(assets, light_appinstaller_key=windows_appinstaller_key)
    without_light = _LIGHT_SECTION_RE.sub("", html_text)
    desktop = _DESKTOP_SECTION_RE.search(without_light)
    if desktop is None:
        return None
    section = "\n".join(_section_table_html(title, rows, base_url))
    return f"{without_light[:desktop.end()]}\n{section}{without_light[desktop.end():]}"
