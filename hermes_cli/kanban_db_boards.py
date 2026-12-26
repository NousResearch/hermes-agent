"""Board metadata (``board.json``) and board lifecycle management for the Kanban DB:
read/write of per-board display metadata, board creation/discovery/archival, and the
``board.json``-as-identity-marker rule.

Split out of ``hermes_cli.kanban_db``; origin-resident helpers are reached
late-bound via ``_kb`` (import-cycle breaking) so monkeypatching
``kanban_db.<name>`` keeps working.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Any
from typing import Optional
from pathlib import Path


def _dir_holds_board(d: Path) -> bool:
    # ``board.json`` is the identity marker: archive/hard-delete both leave the
    # directory without it, and a stale ``connect(board=slug)`` used to leave a
    # ``kanban.db``-only stub that resurfaced in the board list as an empty
    # active board (#43243). Discovery must therefore require the metadata
    # file; a DB-only directory is a stub to ignore, never a board.
    return (d / "board.json").exists()


def board_metadata_path(board: Optional[str] = None) -> Path:
    """``board.json`` path — display metadata only; the directory slug is the identity."""
    return _kb.board_dir(_kb._slug_or_default(board)) / "board.json"


def _default_board_display_name(slug: str) -> str:
    """``atm10-server`` -> ``Atm10 Server``."""
    return " ".join(part.capitalize() for part in slug.replace("_", "-").split("-") if part) or slug


def read_board_metadata(board: Optional[str] = None) -> dict:
    """``board.json`` merged over defaults, plus ``slug`` and ``db_path``. Never
    raises — a missing/malformed file yields the synthesized entry."""
    slug = _kb._slug_or_default(board)
    meta: dict[str, Any] = {
        "slug": slug,
        "name": _default_board_display_name(slug),
        "description": "",
        "icon": "",
        "color": "",
        "default_workdir": None,
        # Project scope: new tasks inherit it (deterministic worktree + branch).
        "project_id": None,
        # The agent whose projects.db holds project_id. Absent on boards made before it was
        # recorded: those resolve in the requesting agent's store, as they always did.
        "project_profile": None,
        "created_at": None,
        "archived": False,
    }
    try:
        p = board_metadata_path(slug)
        if p.exists():
            raw = json.loads(p.read_text(encoding="utf-8-sig"))
            if isinstance(raw, dict):
                # Never let the metadata file claim a different slug than
                # its directory — trust the filesystem.
                raw["slug"] = slug
                meta.update(raw)
    except (OSError, json.JSONDecodeError):
        pass
    meta["db_path"] = str(_kb.kanban_db_path(slug))
    return meta


def write_board_metadata(
    board: Optional[str], *, name: Optional[str] = None, description: Optional[str] = None,
    icon: Optional[str] = None, color: Optional[str] = None, archived: Optional[bool] = None,
    default_workdir: Optional[str] = None, project_id: Optional[str] = None,
    project_profile: Optional[str] = None, create_policy: Optional[dict] = None,
) -> dict:
    """Create/update ``board.json``; unmentioned fields are preserved, ``created_at``
    set on first write. ``project_id``/``project_profile``/``default_workdir``: ``None`` =
    unchanged, "" = clear (not validated here). Setting ``project_id`` without an owner drops it.
    ``create_policy``: ``None`` = unchanged, ``{}`` = remove."""
    _kb._assert_not_delegated_child_mutation()
    slug = _kb._slug_or_default(board)
    meta = read_board_metadata(slug)
    # db_path is derived on every read; never persist it into board.json.
    meta.pop("db_path", None)
    if name is not None:
        meta["name"] = str(name).strip() or _default_board_display_name(slug)
    for key, value in (("description", description), ("icon", icon), ("color", color)):
        if value is not None:
            meta[key] = str(value)
    if archived is not None:
        meta["archived"] = bool(archived)
    if project_id is not None and project_profile is None:
        project_profile = ""  # a project set without its owner (or cleared) keeps no stale owner
    for key, value in (("default_workdir", default_workdir), ("project_id", project_id),
                       ("project_profile", project_profile)):
        if value is not None:
            meta[key] = str(value) if value else None
    if create_policy is not None:
        meta["create_policy"] = dict(create_policy) or None
        if meta["create_policy"] is None:
            meta.pop("create_policy")
    if not meta.get("created_at"):
        meta["created_at"] = int(time.time())
    path = board_metadata_path(slug)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    meta["db_path"] = str(_kb.kanban_db_path(slug))
    return meta


# Card fields a create policy may require: plain values the caller supplied,
# never derived state (status, workspace paths) or free-form callbacks.
CREATE_POLICY_FIELDS = ("assignee", "body", "skills", "tenant", "max_runtime_seconds")


class CreationRefusedError(ValueError):
    """A board's ``create_policy`` vetoed a card before anything was written."""

    def __init__(self, board: str, revision: str, title: str, reasons: list[str]):
        self.board, self.revision, self.reasons = board, revision, reasons
        super().__init__(
            f"board {board!r} refused card {title!r}: {'; '.join(reasons)} "
            f"(create policy {revision}; see `hermes kanban boards policy {board}`)"
        )


def create_policy_revision(policy: Any) -> str:
    """Content digest of a policy, so a veto and an admitted card name the exact rules."""
    canon = json.dumps(policy, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return "rev-" + hashlib.sha256(canon.encode("utf-8")).hexdigest()[:10]


CREATE_POLICY_KEYS = ("require", "assignees")


def parse_create_policy(policy: Any) -> tuple[dict, Optional[str]]:
    """The one reader of a stored policy, shared by checking, editing and showing it:
    ``(normalized policy, None)`` or ``({}, why it is malformed)``. Checks the raw keys
    and value types before any default is applied, so a typo never reads as "no rule"."""
    if not isinstance(policy, dict):
        return {}, f"create_policy must be an object, not {type(policy).__name__} {policy!r}"
    unknown = sorted(map(str, set(policy) - set(CREATE_POLICY_KEYS)))
    if unknown:
        return {}, f"create_policy has unknown key(s) {', '.join(unknown)} (allowed: require, assignees)"
    out: dict[str, list[str]] = {}
    required = policy.get("require", [])
    if not isinstance(required, list) or any(f not in CREATE_POLICY_FIELDS for f in required):
        return {}, (f"create_policy require={required!r} must list fields from "
                    f"{', '.join(CREATE_POLICY_FIELDS)}")
    if required:
        out["require"] = list(required)
    if "assignees" in policy:
        allowed = policy["assignees"]
        if not isinstance(allowed, list) or not all(isinstance(a, str) and a.strip() for a in allowed):
            return {}, f"create_policy assignees={allowed!r} must be a list of profile names"
        out["assignees"] = list(allowed)
    return out, None


def _create_policy_violations(policy: Any, card: dict) -> list[str]:
    parsed, shape_error = parse_create_policy(policy)
    if shape_error:
        # Fail closed: a malformed policy refuses every card instead of allowing all.
        return [f"its {shape_error} (fix it with `hermes kanban boards policy --clear`)"]
    reasons = [f"it needs {f}" for f in parsed.get("require", []) if not card.get(f)]
    allowed, assignee = parsed.get("assignees"), card.get("assignee")
    # An allowlist implies an assignee: an unassigned card would later pick up
    # kanban.default_assignee at dispatch, outside the class this board admits.
    if allowed is not None and assignee not in allowed:
        who = f"assignee {assignee!r}" if assignee else "an unassigned card"
        reasons.append(f"{who} is not one of {', '.join(allowed) or '(nobody)'}")
    return reasons


def _board_meta_for(board: Optional[str]) -> dict:
    return read_board_metadata(board if board else _kb.get_current_board())


def board_meta_for_conn(conn: Any, board: Optional[str]) -> dict:
    """``board.json`` of the board whose file ``conn`` writes. A dispatched worker's
    ``HERMES_KANBAN_DB`` pin sends every ``board=`` to its own board, so the slug the
    caller passed is only a fallback for DB files outside the board layout."""
    file = _kbc._main_db_file(conn)
    path = Path(file).resolve() if file else None
    if path is not None and path == (_kb.kanban_home() / "kanban.db").resolve():
        return read_board_metadata(_kb.DEFAULT_BOARD)
    if path is not None and path.parent.parent == _kb.boards_root().resolve() and _dir_holds_board(path.parent):
        return read_board_metadata(path.parent.name)
    pin = os.environ.get("HERMES_KANBAN_DB", "").strip()
    if path is not None and pin and Path(pin).expanduser().resolve() == path:
        return read_board_metadata(os.environ.get("HERMES_KANBAN_BOARD", "").strip() or None)
    return _board_meta_for(board)


def check_create_policy(meta: dict, card: dict) -> Optional[str]:
    """Raise :class:`CreationRefusedError` when the board's policy (``meta`` is its
    ``board.json``) rejects ``card``.

    Pure: compares fields, never calls out, so it is safe inside a caller's write
    transaction (a swarm builds every node under one) and a refusal there rolls the
    whole graph back. Returns the admitting policy revision, or None when the board
    has no policy."""
    policy = meta.get("create_policy")
    if policy is None:
        return None
    revision = create_policy_revision(policy)
    reasons = _create_policy_violations(policy, card)
    if reasons:
        raise CreationRefusedError(meta["slug"], revision, str(card.get("title") or ""), reasons)
    return revision


def set_create_policy(
    board: Optional[str], *, require: Optional[list[str]] = None,
    assignees: Optional[list[str]] = None, clear: bool = False,
) -> Optional[dict]:
    """Merge ``require``/``assignees`` into the board's policy (or drop it with ``clear``).
    A malformed stored policy is never merged into: clear it first."""
    policy = None
    if not clear:
        stored = read_board_metadata(board).get("create_policy")
        policy, shape_error = parse_create_policy({} if stored is None else stored)
        if shape_error:
            raise ValueError(f"the stored {shape_error}; run with --clear first, then set it again")
        if require:
            policy["require"] = sorted(set(policy.get("require", [])) | set(require))
        if assignees:
            policy["assignees"] = sorted(set(policy.get("assignees", [])) | set(assignees))
        _, shape_error = parse_create_policy(policy)
        if shape_error:
            raise ValueError(shape_error)
    write_board_metadata(board, create_policy=policy or {})
    return policy or None


def retarget_project_owner(old: str, new: str) -> list[str]:
    """Re-point every board whose project belongs to agent ``old`` at ``new`` (``hermes profile
    rename`` moved that agent's ``projects.db`` with it). Only ``project_profile`` changes; returns
    the slugs rewritten."""
    changed = []
    for meta in list_boards(include_archived=True):
        if meta.get("project_profile") == old:
            write_board_metadata(meta["slug"], project_profile=new)
            changed.append(meta["slug"])
    return changed


def create_board(
    slug: str, *, name: Optional[str] = None, description: Optional[str] = None,
    icon: Optional[str] = None, color: Optional[str] = None, default_workdir: Optional[str] = None,
    project_id: Optional[str] = None, project_profile: Optional[str] = None,
) -> dict:
    """Create board dir + DB + metadata (``mkdir -p`` semantics: existing board returns its metadata)."""
    normed = _kb._require_slug(slug)
    # Explicit creation clears any archived tombstone at this slug (left by
    # remove_board(archive=True)) — otherwise _kb.init_db() below would rightly
    # refuse to recreate the archived board's DB (#43243).
    meta = write_board_metadata(
        normed, name=name, description=description, icon=icon, color=color,
        default_workdir=default_workdir, project_id=project_id, project_profile=project_profile,
        archived=False,
    )
    # Touch the DB so list_boards() sees it immediately.
    _kb.init_db(board=normed)
    return meta


def list_boards(*, include_archived: bool = True) -> list[dict]:
    """Metadata for every board: ``default`` first (always present), then
    ``boards/<slug>/`` dirs holding a ``kanban.db`` or ``board.json``, sorted."""
    entries = [read_board_metadata(_kb.DEFAULT_BOARD)]
    seen = {_kb.DEFAULT_BOARD}
    root = _kb.boards_root()
    if root.is_dir():
        for child in sorted(root.iterdir(), key=lambda p: p.name.lower()):
            if not child.is_dir():
                continue
            try:
                normed = _kb._normalize_board_slug(child.name)  # skip junk dirs, don't raise
            except ValueError:
                continue
            if not normed or normed in seen or not _dir_holds_board(child):
                continue
            meta = read_board_metadata(normed)
            if meta.get("archived") and not include_archived:
                continue
            entries.append(meta)
            seen.add(normed)
    return entries


def remove_board(slug: str, *, archive: bool = True) -> dict:
    """Archive (to ``boards/_archived/<slug>-<ts>/``) or delete a board;
    ``default`` cannot be removed. Returns ``{"slug", "action", "new_path"}``."""
    _kb._assert_not_delegated_child_mutation()
    normed = _kb._require_slug(slug)
    if normed == _kb.DEFAULT_BOARD:
        raise ValueError("the 'default' board cannot be removed")
    d = _kb.board_dir(normed)
    if not d.exists():
        raise ValueError(f"board {normed!r} does not exist")

    # If the user removed the currently-active board, revert to default.
    if _kb.get_current_board() == normed:
        _kb.clear_current_board()

    # A concurrent connect() after the rename recreates an empty DB file; drop
    # the init cache first so the schema pass re-runs on it.
    _kb._INITIALIZED_PATHS.discard(str((d / "kanban.db").resolve()))

    if archive:
        # Capture display metadata before the move so the tombstone below keeps
        # the user's board name instead of falling back to a title-cased slug.
        prior_meta = read_board_metadata(normed)
        archive_root = _kb.boards_root() / "_archived"
        archive_root.mkdir(parents=True, exist_ok=True)
        ts = int(time.time())
        target = archive_root / f"{normed}-{ts}"
        suffix = 1
        while target.exists():  # rapid double-archive
            target = archive_root / f"{normed}-{ts}-{suffix}"
            suffix += 1
        d.rename(target)
        # Leave an ``archived`` tombstone at the original slug. Stale dashboard
        # tabs / gateway pollers can keep calling connect(board=slug) after the
        # archive; without a marker the resurrect-guard cannot tell an archived
        # slug from a brand-new one and an empty board would reappear (#43243).
        write_board_metadata(
            normed,
            name=prior_meta.get("name"),
            description=prior_meta.get("description"),
            icon=prior_meta.get("icon"),
            color=prior_meta.get("color"),
            default_workdir=prior_meta.get("default_workdir"),
            project_id=prior_meta.get("project_id"),
            project_profile=prior_meta.get("project_profile"),
            archived=True,
        )
        return {"slug": normed, "action": "archived", "new_path": str(target)}
    import shutil
    shutil.rmtree(d)
    return {"slug": normed, "action": "deleted", "new_path": ""}


# Late-bound origin namespace (see module docstring); imported LAST so this
# module is fully populated before ``kanban_db`` imports from it.
from hermes_cli import kanban_db as _kb
from hermes_cli import kanban_db_connect as _kbc
