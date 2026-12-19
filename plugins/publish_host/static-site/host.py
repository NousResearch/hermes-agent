"""A publish host for a static site folder the operator already serves.

The operator names a folder their own web server serves (``site_root``) and the address it is served
at (``site_url``). Each publication is one subfolder, so its link stays the same across updates:

    <site_root>/<target>            -> symlink to .hermes-releases/<target>/r<revision>
    <site_root>/.hermes-releases/<target>/r<revision>/...   the released copy
    <site_root>/.hermes-releases/<target>/release.json      revision, entry file, content hash

This host starts no server and uploads nowhere else. A plain web folder cannot tell viewers apart, so
:meth:`audiences` offers ``public`` only and the disclosure says so; core then never offers a private,
named or organization audience for it and never substitutes ``public`` for one.

* Release is atomic: the copy is staged and verified beside the live one, then the link is switched
  with one ``rename(2)`` of a symlink. Readers see the old release or the new one, never a mix.
* After the switch the site address is fetched and must serve the new bytes; otherwise the switch is
  undone and the previous release (or no site, for a first release) stays as it was.
* Withdrawal removes the link and the copies; core believes it only when :meth:`status` reads the
  address back as gone. The preview's source folder is only ever read.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import shutil
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Optional

from agent.publish_host import ABSENT, LIVE, PublishHost, PublishHostError

RELEASES = ".hermes-releases"
_TARGET_RE = re.compile(r"^p-[0-9a-f]{12}$")
_SKIP_DIRS = frozenset({".git", "node_modules", "__pycache__"})
_MAX_FILES = 5000
_FETCH_TIMEOUT = 10.0
_FETCH_CAP = 32 * 1024 * 1024
_LOOPBACK = frozenset({"127.0.0.1", "localhost", "::1"})


def _hash_tree(base: Path, files: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(base).as_posix().encode("utf-8") + b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _plain_files(folder: Path) -> list[Path]:
    """Every regular file under *folder*, sorted; a link anywhere is refused (it could reach outside)."""
    found: list[Path] = []
    for root, dirs, names in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
        for name in [*dirs, *names]:
            if (Path(root) / name).is_symlink():
                raise PublishHostError(f"{Path(root) / name} is a link; publish a folder of plain files.")
        for name in sorted(names):
            found.append(Path(root) / name)
            if len(found) > _MAX_FILES:
                raise PublishHostError(f"The folder holds more than {_MAX_FILES} files.")
    return found


def _fetch(url: str) -> tuple[int, bytes]:
    """GET *url* from the operator's web server: ``(status, body)``; raises OSError when unreachable."""
    handlers: list[Any] = []
    if (urllib.parse.urlsplit(url).hostname or "") in _LOOPBACK:
        handlers.append(urllib.request.ProxyHandler({}))
    opener = urllib.request.build_opener(*handlers)
    try:
        with opener.open(urllib.request.Request(url, headers={"Cache-Control": "no-cache"}),
                         timeout=_FETCH_TIMEOUT) as response:
            return response.status, response.read(_FETCH_CAP + 1)
    except urllib.error.HTTPError as exc:
        return exc.code, b""


class StaticSiteHost(PublishHost):
    """``get_setting(key)`` reads this plugin's settings at call time (per profile)."""

    def __init__(self, get_setting: Callable[[str], Any]) -> None:
        self._get = get_setting
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return "static-site"

    @property
    def display_name(self) -> str:
        return "Static site folder"

    # -- configuration -------------------------------------------------------------------------

    def _settings(self) -> Optional[tuple[Path, str]]:
        """``(site_root, site_url ending in /)`` when both are set and usable, else None."""
        root_text = str(self._get("site_root") or "").strip()
        url = str(self._get("site_url") or "").strip()
        if not root_text or not url:
            return None
        root = Path(os.path.expanduser(root_text))
        parts = urllib.parse.urlsplit(url)
        if (not root.is_absolute() or not root.is_dir() or parts.scheme not in ("http", "https")
                or not parts.hostname or "@" in parts.netloc or parts.query or parts.fragment):
            return None
        resolved = root.resolve()
        from hermes_constants import get_hermes_home

        for protected in (Path.home().resolve(), get_hermes_home().resolve()):
            if resolved == protected or protected.is_relative_to(resolved):
                return None
        if resolved.parent == resolved:
            return None
        return resolved, url if url.endswith("/") else url + "/"

    def _require(self) -> tuple[Path, str]:
        settings = self._settings()
        if settings is None:
            raise PublishHostError(
                "The static site folder is not set up: set an existing site folder and its http(s) address "
                "in Settings > Plugins > static-site. Nothing was copied.")
        return settings

    # -- PublishHost ---------------------------------------------------------------------------

    def audiences(self) -> list[str]:
        return ["public"] if self._settings() else []

    def disclosure(self) -> dict[str, Any]:
        settings = self._settings()
        if settings is None:
            return {"host": "", "uploads": "Not set up yet: choose the site folder and its address in "
                                           "Settings > Plugins > static-site."}
        root, url = settings
        return {"host": urllib.parse.urlsplit(url).netloc,
                "uploads": f"The preview's files are copied into {root} on this computer, which your web server "
                           f"publishes at {url}. Anyone with the link can open it; this host cannot limit viewers."}

    def _paths(self, root: Path, target: str) -> tuple[Path, Path]:
        if not _TARGET_RE.match(target or ""):
            raise PublishHostError(f"'{target}' is not a target of this host.")
        return root / target, root / RELEASES / target

    @staticmethod
    def _marker(releases: Path) -> Optional[dict[str, Any]]:
        try:
            data = json.loads((releases / "release.json").read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    @staticmethod
    def _write_marker(releases: Path, data: dict[str, Any]) -> None:
        tmp = releases / f".release-{secrets.token_hex(4)}.json"
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(tmp, releases / "release.json")

    @staticmethod
    def _point(link: Path, revision_dir: Path) -> None:
        """Atomically make *link* point at *revision_dir* (relative symlink, one rename)."""
        tmp = link.parent / f".{link.name}.swap-{secrets.token_hex(4)}"
        os.symlink(os.path.relpath(revision_dir, link.parent), tmp, target_is_directory=True)
        os.replace(tmp, link)

    def _stage(self, source: Path, stage: Path) -> str:
        """Copy *source* into *stage*, verify the copy byte-for-byte and return the entry file name."""
        if source.is_dir():
            files = _plain_files(source)
            if not files:
                raise PublishHostError(f"{source} is empty.")
            stage.mkdir(parents=True)
            for path in files:
                dest = stage / path.relative_to(source)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, dest)
            want, got = _hash_tree(source, files), _hash_tree(stage, _plain_files(stage))
        elif source.is_file() and not source.is_symlink():
            entry = "index.html" if source.suffix.lower() in (".html", ".htm") else source.name
            stage.mkdir(parents=True)
            shutil.copyfile(source, stage / entry)
            want, got = (hashlib.sha256(source.read_bytes()).hexdigest(),
                         hashlib.sha256((stage / entry).read_bytes()).hexdigest())
        else:
            raise PublishHostError(f"{source} is not a folder or a file.")
        if want != got:
            raise PublishHostError("The copy in the site folder does not match the preview.")
        return "index.html" if (stage / "index.html").is_file() else min(
            p.relative_to(stage).as_posix() for p in _plain_files(stage))

    def _served(self, url: str, entry: str, expected: bytes) -> Optional[str]:
        """None when *url* serves *expected* for *entry*, else why not."""
        address = url if entry == "index.html" else url + urllib.parse.quote(entry)
        try:
            code, body = _fetch(address)
        except OSError as exc:
            return f"{address} could not be read ({type(exc).__name__})"
        if code != 200:
            return f"{address} answered HTTP {code}"
        if body != expected:
            return f"{address} served other content"
        return None

    def publish(self, *, source: str, audience: str, viewers: list[str],
                target_id: Optional[str] = None) -> dict[str, Any]:
        if audience != "public":
            raise PublishHostError(f"A static site folder cannot restrict viewers, so '{audience}' is refused.")
        root, base = self._require()
        src = Path(source)
        with self._lock:
            target = target_id or f"p-{secrets.token_hex(6)}"
            link, releases = self._paths(root, target)
            previous = self._marker(releases) if target_id else None
            if target_id and (previous is None or not link.is_symlink()):
                raise PublishHostError(f"{base}{target}/ is no longer in the site folder; publish it as a new site.")
            if not target_id and (link.exists() or link.is_symlink() or releases.exists()):
                raise PublishHostError("A new site name collided with an existing folder; try again.")
            revision = int((previous or {}).get("revision") or 0) + 1
            releases.mkdir(parents=True, exist_ok=True)
            stage = releases / f".staging-{secrets.token_hex(4)}"
            try:
                entry = self._stage(src, stage)
            except BaseException:
                shutil.rmtree(stage, ignore_errors=True)
                if not target_id:
                    shutil.rmtree(releases, ignore_errors=True)
                raise
            new_dir = releases / f"r{revision}"
            shutil.rmtree(new_dir, ignore_errors=True)
            os.replace(stage, new_dir)
            old_dir = releases / f"r{previous['revision']}" if previous else None
            url = f"{base}{target}/"
            self._point(link, new_dir)
            problem = self._served(url, entry, (new_dir / entry).read_bytes())
            if problem:
                if old_dir is not None and old_dir.is_dir():
                    self._point(link, old_dir)
                    shutil.rmtree(new_dir, ignore_errors=True)
                else:
                    link.unlink(missing_ok=True)
                    shutil.rmtree(releases, ignore_errors=True)
                raise PublishHostError(f"{problem}, so the release was undone. Check the site address setting.")
            self._write_marker(releases, {"revision": revision, "entry": entry, "audience": "public",
                                          "hash": _hash_tree(new_dir, _plain_files(new_dir))})
            if old_dir is not None and old_dir != new_dir:
                shutil.rmtree(old_dir, ignore_errors=True)
        return {"target_id": target, "url": url, "revision": str(revision)}

    def status(self, target_id: str) -> dict[str, Any]:
        root, base = self._require()
        link, releases = self._paths(root, target_id)
        url = f"{base}{target_id}/"
        marker = self._marker(releases) if link.is_symlink() else None
        entry = str((marker or {}).get("entry") or "index.html")
        address = url if entry == "index.html" else url + urllib.parse.quote(entry)
        try:
            code, body = _fetch(address)
        except OSError as exc:
            raise PublishHostError(f"{address} could not be read ({type(exc).__name__}).") from exc
        if marker is None:
            if code in (404, 410):
                return {"state": ABSENT, "url": url, "revision": "", "audience": "public", "viewers": []}
            # Gone from the folder but the address still answers (a cache, another server): not withdrawn.
            return {"state": LIVE, "url": url, "revision": "", "audience": "public", "viewers": [],
                    "note": f"removed from the site folder, but {address} still answers HTTP {code}"}
        on_disk = (link / entry).read_bytes() if (link / entry).is_file() else None
        if code == 200 and on_disk is not None and body == on_disk:
            return {"state": LIVE, "url": url, "revision": str(marker.get("revision") or ""),
                    "audience": "public", "viewers": []}
        raise PublishHostError(f"{address} answered HTTP {code} without the released content.")

    def withdraw(self, target_id: str) -> dict[str, Any]:
        root, _base = self._require()
        link, releases = self._paths(root, target_id)
        with self._lock:
            if link.is_symlink():
                link.unlink()
            shutil.rmtree(releases, ignore_errors=True)
        return {"ok": True}
