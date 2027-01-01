"""Code revision of a plugin as it sits on disk: what tells an updated plugin from an untouched one.

A forced re-discovery re-imports every plugin, so a module's identity or a load counter changes on
every sweep and says nothing about whether the code changed. The digest here is of the plugin's
source content (its ``.py`` files and manifests), so it is equal across sweeps of an untouched
plugin and differs once an update (a catalog re-pin, a git pull, files replaced in place) lands.

Two readers: the gateway's platform reconcile (an updated platform plugin's adapter is rebuilt from
the new code, an untouched one keeps running) and the dashboard's plugin API remount.
"""

from __future__ import annotations

import hashlib
import os
import stat
from pathlib import Path
from typing import Any

# Never source: bytecode and vendored front-end packages.
_SKIP_DIRS = frozenset({"__pycache__", "node_modules"})
_MANIFESTS = frozenset({"plugin.yaml", "plugin.yml", "manifest.json", "pyproject.toml"})


def source_digest(root: Any) -> str:
    """Digest of the Python sources and manifests under directory ``root`` (path + content, so a
    checkout that rewrites files with the same bytes reads as unchanged). The digest of nothing for a
    path that is not a readable directory. Blocking: reads the files.

    Only the directory's own regular files are read. ``root`` itself may be a link (a plugin installed
    as a link to a checkout); a link inside it is never followed, to a file or a directory: what it
    names lives outside the plugin, so its content is not this plugin's code. The link's target path
    counts instead, so a re-pointed link still reads as a change."""
    digest = hashlib.sha256()
    try:
        base = Path(str(root)).resolve()
    except (OSError, RuntimeError):
        return digest.hexdigest()[:16]
    for dirpath, dirnames, filenames in os.walk(base):  # followlinks=False: linked directories are not entered
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS and not d.startswith("."))
        links = [name for name in dirnames if Path(dirpath, name).is_symlink()]
        sources = sorted(name for name in filenames if name.endswith(".py") or name in _MANIFESTS)
        for filename in (*links, *sources):
            path = Path(dirpath, filename)
            try:
                status = path.lstat()
                if stat.S_ISLNK(status.st_mode):
                    body = b"link:" + os.fsencode(os.readlink(path))
                elif stat.S_ISREG(status.st_mode):
                    body = path.read_bytes()
                else:
                    continue
            except OSError:
                continue
            digest.update(path.relative_to(base).as_posix().encode("utf-8", "surrogatepass"))
            digest.update(b"\0" + hashlib.sha256(body).digest())
    return digest.hexdigest()[:16]


def dashboard_api_revision(dashboard_dir: Any) -> str:
    """Revision of the code behind a plugin's dashboard API: its ``dashboard/`` directory and the plugin around
    it, whose modules the API may share. ``dashboard/`` is read on its own as well, because it may be a link,
    which the digest of the plugin does not follow. Blocking: reads the files."""
    dashboard = Path(str(dashboard_dir))
    return f"{source_digest(dashboard)}:{source_digest(dashboard.parent)}"


def plugin_revision(loaded: Any) -> str:
    """``<manifest version>:<source digest>`` of one ``LoadedPlugin``, "" for None.

    Read once per load and kept on the entry (a re-discovery builds fresh entries), so it names the
    code that load imported: a later read of the same entry never reports files that changed on
    disk since and no reload has picked up yet. Blocking on its first read."""
    if loaded is None:
        return ""
    revision = getattr(loaded, "revision", None)
    if revision is None:
        manifest = getattr(loaded, "manifest", None)
        path = getattr(manifest, "path", None)
        revision = f"{getattr(manifest, 'version', '') or ''}:{source_digest(path) if path else ''}"
        try:
            loaded.revision = revision
        except AttributeError:  # an entry that cannot hold it is read again next time
            pass
    return revision
