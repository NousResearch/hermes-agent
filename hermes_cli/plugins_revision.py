"""Code revision of a plugin as it sits on disk: what tells an updated plugin from an untouched one.

A forced re-discovery re-imports every plugin, so a module's identity or a load counter changes on
every sweep and says nothing about whether the code changed. The digest here is of the plugin's
source content (its ``.py`` files and manifests), so it is equal across sweeps of an untouched
plugin and differs once an update (a catalog re-pin, a git pull, files replaced in place) lands.

Three readers: the gateway's platform reconcile (an updated platform plugin's adapter is rebuilt from
the new code, an untouched one keeps running), the dashboard's plugin API remount, and the plugin
rows every Plugins surface lists (:func:`load_state`: the code this process runs against the code on
disk now, so an in-place change shows without reinstalling).

A Agent Plugins v1 (portable) package carries no Python: its skills, MCP configs and manifest under a
dot-directory are its code, so its digest reads every file (``every_file``).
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
_VCS_DIRS = frozenset({".git", ".hg", ".svn"})
# Bundled plugins move with Hermes itself (code skew covers them); a pip entry point has no plugin
# directory to read.
UNTRACKED_SOURCES = frozenset({"bundled", "entrypoint"})


def source_digest(root: Any, *, every_file: bool = False, locales: bool = False) -> str:
    """Digest of the Python sources and manifests under directory ``root`` (path + content, so a
    checkout that rewrites files with the same bytes reads as unchanged); with ``every_file``, of
    every regular file but VCS metadata (a portable package); with ``locales``, also of the catalogs
    in its top-level ``locales/`` (a language pack registers them). The digest of nothing for a path
    that is not a readable directory. Blocking: reads the files.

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
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS
                             and (d not in _VCS_DIRS if every_file else not d.startswith(".")))
        links = [name for name in dirnames if Path(dirpath, name).is_symlink()]
        catalogs = locales and Path(dirpath) == base / "locales"
        sources = sorted(name for name in filenames if every_file or name.endswith(".py") or name in _MANIFESTS
                         or (catalogs and name.endswith((".yaml", ".yml"))))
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
        revision = f"{getattr(manifest, 'version', '') or ''}:{_disk_digest(manifest)}"
        try:
            loaded.revision = revision
        except AttributeError:  # an entry that cannot hold it is read again next time
            pass
    return revision


def _disk_digest(manifest: Any) -> str:
    path = getattr(manifest, "path", None)
    return source_digest(path, every_file=bool(getattr(manifest, "portable", False)),
                         locales=bool(getattr(manifest, "provides_locales", None))) if path else ""


def _provider_load_state(path: Path) -> dict[str, str]:
    """A model-provider plugin's row fields: providers/ discovery imports it (the plugin manager only
    lists it), so its record of the tree it serves is the one compared with the disk."""
    # Call-time import: providers/ imports hermes_cli.plugins, whose loader imports this module.
    from providers.plugin_reload import served_tree

    live, disk, error = served_tree(path)
    if error:
        return {"load_state": "failed", "load_error": error}
    if live is None:
        return {}
    return {"load_state": "stale" if live != disk else "current", "loaded_digest": live, "disk_digest": disk}


def load_state(loaded: Any, disk_version: str) -> dict[str, str]:
    """The plugin row's runtime fields: what this process loaded of one installed plugin against what
    is on its disk now (``disk_version`` = the manifest version the listing just read).

    ``load_state`` is ``current`` (it runs the code on disk), ``stale`` (the files changed after the
    load: an in-place edit, a pull, a same-version commit; ``loaded_*`` name the running code,
    ``disk_*`` the files a reload would load) or ``failed`` (its last load raised: ``load_error``).
    {} when this process has not loaded it (disabled, not yet discovered, skipped by a version gate)
    and for bundled plugins, which move with Hermes itself. A pin the user holds (``--ref``) is a
    disk-side choice and reads ``current`` once loaded. Blocking: reads the plugin's files."""
    manifest = getattr(loaded, "manifest", None)
    revision = getattr(loaded, "revision", None)
    path = getattr(manifest, "path", None)
    if getattr(manifest, "source", "") in UNTRACKED_SOURCES or not path:
        return {}
    if getattr(manifest, "kind", None) == "model-provider":
        return _provider_load_state(Path(path))
    if revision is None:
        return {}
    if getattr(loaded, "load_failed", False):
        return {"load_state": "failed", "load_error": str(getattr(loaded, "error", "") or "")}
    if not getattr(loaded, "enabled", False):
        return {}
    loaded_version, _, loaded_digest = revision.rpartition(":")
    disk_digest = _disk_digest(manifest)
    stale = (loaded_version, loaded_digest) != (str(disk_version or ""), disk_digest)
    return {"load_state": "stale" if stale else "current", "loaded_version": loaded_version,
            "loaded_digest": loaded_digest, "disk_digest": disk_digest}
