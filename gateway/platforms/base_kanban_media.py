"""Folders behind the media-delivery allow and deny lists: Kanban's attachments and boards, the folders
that hold denied stores, and Hermes' own caches (split from :mod:`gateway.platforms.base`)."""
import contextlib
import os
import re
from pathlib import Path


def _kanban_root() -> Path:
    """Kanban is root-shared across profiles by design (``kanban_db.kanban_home``)."""
    from gateway.platforms import base  # late: tests repoint the facade's _HERMES_ROOT
    return Path(os.environ.get("HERMES_KANBAN_HOME", "").strip() or base._HERMES_ROOT).expanduser()


def _kanban_board_dirs() -> list[Path]:
    """Every directory under ``<root>/kanban/boards`` (lax on purpose: the DENY side must catch a
    board whatever its name; the allow side filters further)."""
    with contextlib.suppress(OSError):
        return [p for p in (_kanban_root() / "kanban" / "boards").iterdir() if p.is_dir()]
    return []


def _kanban_attachment_roots() -> list[Path]:
    """Return durable Kanban attachment roots without importing kanban_db."""
    override = os.environ.get("HERMES_KANBAN_ATTACHMENTS_ROOT", "").strip()
    if override:
        return [Path(override).expanduser()]
    roots = [_kanban_root() / "kanban" / "attachments"]
    roots.extend(path / "attachments" for path in _kanban_board_dirs()
                 if not path.is_symlink() and re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", path.name)
                 and (path / "kanban.db").is_file())
    return roots


def _kanban_board_db_paths() -> list[Path]:
    """The default board's and every named board's ``kanban.db`` (+ sidecars): they sit beside the ATTACHMENTS
    dir ``_kanban_attachment_roots`` allowlists and hold every task, comment and run transcript. Removed boards
    keep theirs under ``_archived/``."""
    from gateway.platforms import base
    archive = _kanban_root() / "kanban" / "boards" / "_archived"
    archived = base._or_default(lambda: list(archive.iterdir()), [], exc=(OSError,))
    return [board / name for board in (_kanban_root(), *_kanban_board_dirs(), *archived) for name in base._sqlite_files("kanban.db")]


def _automatic_media_roots() -> list[Path]:
    """The allowed roots nobody configured: Hermes' caches, as spelled on this home."""
    from gateway.platforms import base
    return [*map(Path, base.MEDIA_DELIVERY_SAFE_ROOTS), *base._profile_cache_roots()]


def _in_own_cache(resolved: Path) -> bool:
    """True for a file in a cache folder that is where Hermes put it. Hermes keeps no store there, so the
    delivery denylist is not resolved for it. A cache folder linked to another place gets the full check."""
    from gateway.platforms import base
    return any(
        base._path_is_within(resolved, at)
        and (above := base._resolve_path(root.parent.parent, expand=True)) and at == above / root.parent.name / root.name
        for root in _automatic_media_roots() if (at := base._resolve_path(root, expand=True)))


def _sandbox_dirs() -> list[Path]:
    """Every folder that holds Docker sandboxes: the active one and each Hermes home's default one."""
    from gateway.platforms import base
    dirs = base._or_default(lambda: [base.get_sandbox_dir()], [], exc=(OSError,))
    return list(dict.fromkeys([*dirs, *(home / "sandboxes" for home in base._credential_home_roots())]))


def _store_homes_in(root: Path, resolved_root: Path) -> tuple[list[Path], Path]:
    """The places with denied entries that the allowed *root* contains, as configured and as resolved: every Hermes
    home, the boards and the Docker sandboxes, which settings can move out of the home. The boards, the sandboxes and
    the agents' subprocess homes also count when *root* lies inside them: listing one shares its files, not its
    database or sign-in files. For a root that no operator listed it is all of them: when such a folder links into a
    store, nobody chose to send it.

    Also the folder that was chosen: a denied entry above it (``.config`` for ``.config/app/exports``) does not
    count. For a root that no operator listed that is the folder as spelled, never the place it links to."""
    from gateway.platforms import base
    automatic = root in (*_automatic_media_roots(), *_kanban_attachment_roots())
    # Not the Kanban root or the sandbox folder itself: either may be the user's own home.
    trees = [_kanban_root() / "kanban", *(d / "docker" for d in _sandbox_dirs()), *(h / "home" for h in base._credential_home_roots())]
    stores = [*base._credential_home_roots(), *(_kanban_root() / name for name in base._sqlite_files("kanban.db"))]
    homes = [path for home in (*stores, *trees)
             if (at := base._resolve_path(home, expand=True)) and (
                 automatic or base.deny_path_under(at, resolved_root) or (home in trees and base.deny_path_under(resolved_root, at)))
             for path in (home, at)]
    return homes, root if automatic else resolved_root
