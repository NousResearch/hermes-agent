"""Plugin provenance: the 2x2 reconciliation of install metadata.

Row-presence says "hermes installed this" (the .install-metadata.json
sidecar); ``.git``-presence cross-checks it. The reconciliation IS the
disambiguation — ``source`` alone does not distinguish a git install
from a manual copy (settled 2026-09-03, plugin-auto-update plan):

  row+git   = git install      — updatable via the recorded source
  neither   = manual drop      — not auto-updatable, listed as such
  git only  = self-cloned      — adoptable; origin URL carried ready
  row only  = provenance drift — flagged with a reinstall remedy

Pure functions over (plugins_dir, sidecar rows) — no globals, no
network, fully testable. The sidecar remains the single authority for
what *hermes* installed; this module only reads it.
"""

from __future__ import annotations

import json
import posixpath
import re
import subprocess
import urllib.parse
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional


class ProvenanceClass(Enum):
    GIT = "git"
    MANUAL = "manual"
    SELF_CLONED = "self-cloned"
    DRIFT = "drift"


@dataclass
class Provenance:
    name: str
    klass: ProvenanceClass
    path: Path
    row: Optional[dict] = None          # the sidecar row, when present
    origin_url: Optional[str] = None    # self-cloned: the .git remote
    saved_update_url: Optional[str] = None  # the row's saved feed tag


def read_sidecar_rows(plugins_dir: Path) -> dict:
    """The install-metadata rows for this plugins dir; {} when absent
    or unreadable (manual-only installs never wrote one)."""
    sidecar = plugins_dir / ".install-metadata.json"
    if not sidecar.is_file():
        return {}
    try:
        data = json.loads(sidecar.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):  # ValueError: bad JSON and bytes that are not UTF-8
        return {}
    return data if isinstance(data, dict) else {}


def _git_origin_url(plugin_dir: Path) -> Optional[str]:
    """origin's URL from the installed .git — remote get-url on a real
    repo, config-file parse as the fallback (works for partial/copy
    installs where git refuses)."""
    # fast path: real git repo. Same resolver as install/update: PATH may be minimal
    # (gateway service, Windows without Git on PATH); no git → straight to the config parse.
    from hermes_cli.plugins_cmd import _resolve_git_executable

    git = _resolve_git_executable()
    if git is not None:
        try:
            proc = subprocess.run(
                [git, "-C", str(plugin_dir), "remote", "get-url", "origin"],
                capture_output=True,
                text=True, encoding="utf-8", errors="replace",
                timeout=10,
                check=False,
            )
            if proc.returncode == 0:
                url = (proc.stdout or "").strip()
                if url:
                    return url
        except (OSError, subprocess.TimeoutExpired):
            pass
    # fallback: parse .git/config directly (a .git dir with a config
    # file is all the adopt path needs)
    config = plugin_dir / ".git" / "config"
    if not config.is_file():
        return None
    try:
        text = config.read_text(encoding="utf-8-sig")
    except OSError:
        return None
    in_origin = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped == '[remote "origin"]':
            in_origin = True
            continue
        if stripped.startswith("["):
            in_origin = False
            continue
        if in_origin and stripped.startswith("url"):
            _, _, value = stripped.partition("=")
            url = value.strip()
            return url or None
    return None


#: ``plugins.allowed_sources`` entry that admits a Hermes catalog install at its reviewed pin.
CATALOG_ORIGIN = "catalog"
_SCP_LIKE = re.compile(r"^(?:[^@/:]+@)?(?P<host>[^/:]+):(?P<path>(?!//).*)$")


def origin_key(url: str, subdir: Optional[str] = None) -> Optional[str]:
    """The comparable form of a plugin source: ``scheme://host[:port]/path[/subdir]``, or None when
    *url* names no usable origin. Credentials, query, fragment, a trailing ``.git`` and ``/`` are
    dropped; scheme and host are lowercased; ``git@host:path`` becomes ``ssh://host/path``; ``..``
    and ``.`` segments are collapsed (a local ``file://`` path is also resolved through symlinks), so
    ``<approved>/../elsewhere`` is judged as ``elsewhere``. Path case is kept: hosts differ on it."""
    url = url.strip()
    if "://" not in url:
        m = _SCP_LIKE.match(url)
        if not m:
            return None
        url = f"ssh://{m['host']}/{m['path']}"
    parts = urllib.parse.urlsplit(url)
    scheme = parts.scheme.lower()
    if scheme == "file":
        path = str(Path(urllib.parse.unquote(parts.path) or "/").resolve()).replace("\\", "/")
        host = ""
    else:
        try:
            port = parts.port
        except ValueError:
            return None
        if not parts.hostname:
            return None
        host = parts.hostname.lower() + (f":{port}" if port is not None else "")
        path = posixpath.normpath("/" + urllib.parse.unquote(parts.path).lstrip("/"))
    path = path.rstrip("/").removesuffix(".git")
    if subdir:
        path += "/" + posixpath.normpath(subdir.replace("\\", "/").strip("/"))
    return f"{scheme}://{host}{path}"


def origin_allowed(key: Optional[str], patterns: tuple[str, ...], *, catalog_pin: bool = False) -> bool:
    """Whether a source whose :func:`origin_key` is *key* is admitted by *patterns*: a pattern matches
    its own origin and anything beneath it at a ``/`` boundary (``https://git.acme.internal/tools``
    admits ``.../tools/notes`` but not ``.../tools-x``). :data:`CATALOG_ORIGIN` admits an install the
    caller verified is the Hermes catalog's reviewed pin (*catalog_pin*), never a URL that happens to
    match a catalog entry's name."""
    if catalog_pin and CATALOG_ORIGIN in patterns:
        return True
    if key is None:
        return False
    for pattern in patterns:
        allowed = origin_key(pattern) if pattern != CATALOG_ORIGIN else None
        if allowed and (key == allowed or key.startswith(allowed + "/")):
            return True
    return False


def plugins_provenance(plugins_dir: Path) -> list[Provenance]:
    """Classify every plugin dir under plugins_dir per the 2x2."""
    rows = read_sidecar_rows(plugins_dir)
    out: list[Provenance] = []
    if not plugins_dir.is_dir():
        return out
    try:
        entries = sorted(plugins_dir.iterdir(), key=lambda p: p.name)
    except OSError:
        return out
    for plugin_dir in entries:
        if not plugin_dir.is_dir() or plugin_dir.name.startswith("."):
            continue
        has_git = (plugin_dir / ".git").exists()
        row = rows.get(plugin_dir.name)
        row = row if isinstance(row, dict) else None

        if row and has_git:
            klass = ProvenanceClass.GIT
        elif row and not has_git:
            klass = ProvenanceClass.DRIFT
        elif has_git and not row:
            klass = ProvenanceClass.SELF_CLONED
        else:
            klass = ProvenanceClass.MANUAL

        out.append(
            Provenance(
                name=plugin_dir.name,
                klass=klass,
                path=plugin_dir,
                row=row,
                origin_url=_git_origin_url(plugin_dir) if klass is ProvenanceClass.SELF_CLONED else None,
                saved_update_url=(row or {}).get("update_url") or None,
            )
        )
    return out