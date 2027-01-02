"""Where the running BUNDLED desktop app lives, and how to start it.

A bundled artifact runs its agent out of ``<app>/resources/agent-payload``,
so a Python process inside that payload sits at a known offset from the app
the user double-clicks. This module turns that offset into the launcher path
and starts it — the two things every in-bundle caller needs and each one
used to work out for itself.

The shape authority is the build stamp (``payload: bundled``, read through
:func:`hermes_cli.steward.is_bundled_payload`), never a filesystem probe: a
probe answers "is this artifact intact?", not "which shape am I?". Callers
gate on the stamp, then ask here WHERE the app is. A stamp that says bundled
over a tree that is not one is damage, and :func:`resolve_bundle_layout`
says so instead of degrading to a checkout.

Two consumers today: ``hermes desktop`` (start the app this CLI ships
inside) and the sealed self-updater (stop the app, then relaunch it).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "PAYLOAD_DIR_NAME",
    "BundleLayout",
    "NotBundledApp",
    "desktop_app_env",
    "launch_detached",
    "resolve_bundle_layout",
]

#: The resources-resident payload directory every bundled artifact ships.
PAYLOAD_DIR_NAME = "agent-payload"

#: The marker a Linux AppImage writes into each verified payload copy under
#: ``<XDG data>/hermes/bundles/<key>/`` (apps/desktop/electron/appimage-payload.ts).
#: ``appImagePath`` names the AppImage file that owns the copy; the in-place
#: upgrade guard rewrites it when it adopts a new path and sets ``staged``
#: while an upgrade has not finished activating the copy.
_COPY_MARKER = "complete.json"

#: AppImage type-2 runtime: an ELF whose e_ident padding carries ``AI\x02``.
_APPIMAGE_MAGIC_OFFSET = 8
_APPIMAGE_MAGIC = b"AI\x02"

#: Executables that sit beside a Linux Electron launcher without being one.
#: AppRun is the AppImage entry stub, which re-execs the launcher below.
_LINUX_NON_LAUNCHERS = frozenset({"AppRun", "chrome-sandbox", "chrome_crashpad_handler"})


class NotBundledApp(Exception):
    """Raised when a tree is not a bundled desktop payload."""


@dataclass(frozen=True)
class BundleLayout:
    """The three directories and the launcher of a bundled desktop app.

    ``launcher`` is None when the app directory holds no single obvious
    executable. That is a real state on a damaged or unusual install, and
    both callers would rather report it than act on a guess.

    ``appimage`` is True when the payload is a Linux AppImage's unpacked
    copy under the bundle store and ``launcher`` is the AppImage file that
    owns it; ``app_root`` is then the shared bundle store and ``resources``
    the copy's own build directory. ``problem`` says why such a copy has no
    launcher.
    """

    app_root: Path
    resources: Path
    payload: Path
    launcher: Path | None
    appimage: bool = False
    problem: str | None = None


def resolve_bundle_layout(
    project_root: Path | str, *, platform: str | None = None
) -> BundleLayout:
    """Locate the desktop app that contains the payload at *project_root*.

    *project_root* is the payload's ``repo/`` tree — the install root a
    bundled backend runs from. The app sits two directories above the
    payload on Windows and Linux, and four above it on macOS, where the
    payload lands in ``Hermes.app/Contents/Resources``.

    The macOS offset is detected from the directory names themselves
    rather than from *platform*, so a layout can be resolved for any host
    from any host. *platform* (default :data:`sys.platform`) only decides
    the launcher-naming rule.

    Raises :class:`NotBundledApp` when the tree is not a bundled payload —
    a source checkout, or the docker/nix sealed shape, which has no app.
    """
    repo = Path(project_root).resolve()
    payload = repo.parent
    if payload.name != PAYLOAD_DIR_NAME:
        raise NotBundledApp(
            f"{repo} is not inside a {PAYLOAD_DIR_NAME}/ payload — no desktop app contains it"
        )

    resources = payload.parent
    app_root = resources.parent
    # macOS: .../Hermes.app/Contents/Resources/agent-payload/repo
    if (
        resources.name == "Resources"
        and app_root.name == "Contents"
        and app_root.parent.suffix == ".app"
    ):
        app_root = app_root.parent

    if not app_root.is_dir():
        raise NotBundledApp(f"no app directory above the payload at {payload}")

    # Linux AppImage payload copy: <store>/<key>/agent-payload/<repo>. The
    # store directory holds other builds, never a launcher, so its marker is
    # the only authority for which AppImage owns this copy. ``app_root`` stays
    # the whole store: callers protect it as installed code, and every sibling
    # build in it belongs to some AppImage.
    # payloadCopiesRoot always ends in hermes/bundles, even with a custom
    # XDG_DATA_HOME, and Hermes Light's own store in hermes/light-agent. A
    # missing marker must not turn a build into an unpacked app.
    if (resources / _COPY_MARKER).exists() or (
        app_root.parts[-2:] in (("hermes", "bundles"), ("hermes", "light-agent")) and resources.name != "resources"
    ):
        launcher, problem = _appimage_owner(resources, payload)
        return BundleLayout(
            app_root=app_root,
            resources=resources,
            payload=payload,
            launcher=launcher,
            appimage=True,
            problem=problem,
        )

    return BundleLayout(
        app_root=app_root,
        resources=resources,
        payload=payload,
        launcher=_resolve_launcher(app_root, platform or sys.platform),
    )


def _read_marker(build: Path) -> dict | None:
    try:
        data = json.loads((build / _COPY_MARKER).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _stamp_channel(payload: Path) -> str | None:
    """The release channel the payload's install stamp declares (app-version.ts rule)."""
    for stamp_path in sorted(payload.glob("*/install-stamp.json")):
        try:
            stamp = json.loads(stamp_path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if not isinstance(stamp, dict):
            continue
        channel_build = stamp.get("channelBuild")
        if isinstance(channel_build, dict) and isinstance(channel_build.get("channel"), str):
            return channel_build["channel"]
        tag = stamp.get("tag")
        if not isinstance(tag, str) or not tag or stamp.get("source") == "commit-build":
            return None
        return "canary" if "canary" in tag.lower() else "stable"
    return None


def _is_appimage(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            head = fh.read(_APPIMAGE_MAGIC_OFFSET + len(_APPIMAGE_MAGIC))
    except OSError:
        return False
    return head[:4] == b"\x7fELF" and head[_APPIMAGE_MAGIC_OFFSET:] == _APPIMAGE_MAGIC


def _marker_image(marker: dict) -> Path | None:
    raw = marker.get("appImagePath")
    if not isinstance(raw, str) or not raw.strip() or not os.path.isabs(raw.strip()):
        return None
    try:
        return Path(raw.strip()).resolve()
    except OSError:
        return None


def _appimage_owner(build: Path, payload: Path) -> tuple[Path | None, str | None]:
    """The AppImage that owns the payload copy in *build*, or why there is none.

    Only this copy's own marker names the owner; nothing is guessed from
    sibling builds or from files lying around the store. A copy that is
    incomplete, still staged by an unfinished upgrade, from another channel,
    or whose AppImage has since been claimed by a newer copy is refused.
    """
    marker = _read_marker(build)
    if marker is None or marker.get("key") != build.name:
        return None, f"the payload copy at {build} has no valid {_COPY_MARKER}"
    if marker.get("staged") is True:
        return None, f"the payload copy at {build} is staged by an unfinished upgrade"
    if not isinstance(marker.get("appImagePath"), str) or not marker["appImagePath"].strip():
        return None, f"{build / _COPY_MARKER} does not record which AppImage owns this copy (appImagePath)"
    image = _marker_image(marker)
    if image is None:
        return None, f"{build / _COPY_MARKER} records a non-absolute appImagePath"
    if not image.is_file():
        return None, f"the AppImage {image} that owns this copy is missing or moved"
    if not os.access(image, os.X_OK) or not _is_appimage(image):
        return None, f"{image} is not an executable AppImage"

    channel = marker.get("channel")
    own_channel = _stamp_channel(payload)
    if isinstance(channel, str) and channel and own_channel and channel != own_channel:
        return None, f"the payload copy at {build} is a {channel} build, not {own_channel}"

    # The same AppImage path adopted by a newer, active copy means this
    # copy is the stale one; launching the image would run another build.
    own_mtime = (build / _COPY_MARKER).stat().st_mtime
    try:
        siblings = [p for p in build.parent.iterdir() if p.is_dir() and p != build]
    except OSError:
        siblings = []
    for sibling in siblings:
        other = _read_marker(sibling)
        if other is None or other.get("key") != sibling.name or other.get("staged") is True:
            continue
        if _marker_image(other) != image:
            continue
        try:
            newer = (sibling / _COPY_MARKER).stat().st_mtime > own_mtime
        except OSError:
            continue
        if newer:
            return None, f"{image} now belongs to the newer payload copy {sibling.name}"

    return image, None


def _resolve_launcher(app_root: Path, platform: str) -> Path | None:
    """The executable that starts the app, or None when it is ambiguous.

    One rule per platform, each one "the single launcher among files that
    are not launchers":

    * macOS — the one file in ``Contents/MacOS``.
    * Windows — the one top-level ``.exe`` that is not the uninstaller.
    * Linux — the one top-level executable that is not an Electron helper
      or a shared library.
    """
    if platform == "darwin":
        return _only(_files(app_root / "Contents" / "MacOS"))

    if platform == "win32":
        return _only(
            [
                p
                for p in _files(app_root)
                if p.suffix.lower() == ".exe"
                and not p.name.lower().startswith("uninstall")
            ]
        )

    return _only(
        [
            p
            for p in _files(app_root)
            if p.name not in _LINUX_NON_LAUNCHERS
            and ".so" not in p.name
            and os.access(p, os.X_OK)
        ]
    )


def _files(directory: Path) -> list[Path]:
    """Regular files directly in *directory*; empty when it is unreadable."""
    try:
        return sorted(p for p in directory.iterdir() if p.is_file())
    except OSError:
        return []


def _only(candidates: list[Path]) -> Path | None:
    return candidates[0] if len(candidates) == 1 else None


def desktop_app_env(env: dict[str, str] | None = None) -> dict[str, str]:
    """Copy a GUI launch environment without Electron's Node-only mode.

    Shells embedded in other Electron apps can inherit this variable. It must
    be absent before spawning the GUI, before any Electron app code can run.
    """
    child_env = dict(os.environ if env is None else env)
    child_env.pop("ELECTRON_RUN_AS_NODE", None)
    from hermes_cli.private_urls_env import pass_on_start_value
    return pass_on_start_value(child_env)  # the app starts gateways with its own environment


def launch_detached(
    argv: list[str], *, env: dict[str, str] | None = None, cwd: Path | str | None = None
) -> int:
    """Start *argv* as its own process and return its pid.

    The child outlives this process: it leads a new session on POSIX, and
    on Windows it gets the detach creation flags (new process group, own
    hidden console, breakaway from any job object that allows it). Its stdio goes to the
    null device, because the terminal that ran ``hermes desktop`` is free
    to close the moment this call returns.
    """
    from hermes_cli._subprocess_compat import popen_detached

    # detached-spawn: ok — the desktop app launch, meant to outlive the CLI that opens it
    child = popen_detached(
        argv,
        cwd=str(cwd) if cwd is not None else None,
        env=desktop_app_env(env),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
    )
    return child.pid
