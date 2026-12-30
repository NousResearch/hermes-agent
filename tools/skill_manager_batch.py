"""Atomic multi-op batch path for ``skill_manage``. Origin state
(``skill_manage``/``_find_skill``/``_skill_gate_bypass``) is reached lazily
through ``tools.skill_manager_tool`` so that module owns it."""

from contextlib import suppress
from contextvars import ContextVar
from hermes_cli.skill_catalog import provenance
from tools.skill_usage import skill_file_lock

import json
import logging
import os
import posixpath
import shutil
import stat
import tempfile
from pathlib import Path

from agent.skill_utils import DIST_SWAP_DIR
from tools.builtin.files.fuzzy import (
    _PRECISE_STRATEGIES, _SIMILARITY_TIER, _find_spans, fuzzy_find_and_replace)
from tools.skill_manager_guards import _is_path_redirect
from utils import atomic_write_bytes

logger = logging.getLogger("tools.skill_manager_tool")

_BATCH_OP_ACTIONS = {"create", "patch", "write_file", "remove_file"}
_BATCH_MAX_OPS = 20
# Inside a batch: real file path -> its text before each patch applied so far, oldest first.
_batch_history: ContextVar[dict[str, list[str]] | None] = ContextVar("skill_batch_history", default=None)


def _stale_match_error(history: list[str], content: str, old_string: str, strategy: str | None) -> str | None:
    """Refuse an approximate match when an earlier patch of this batch replaced the text ``old_string``
    names and the match is on lines the batch never wrote: that is a different passage which only looks
    similar. A match on lines the batch did write stays allowed (a follow-up to its own edit)."""
    find = dict(_SIMILARITY_TIER).get(strategy or "")
    if find is None or not any(_find_spans(fn, text, old_string) for text in history for _, fn in _PRECISE_STRATEGIES):
        return None
    spans = find(content, old_string)
    if len(spans) != 1:
        return None
    # A replace_all can leave untouched lessons between edits. Require the matched lines
    # to have survived verbatim in every snapshot; ambiguous identical copies are refused.
    start, end = spans[0]
    left = content.rfind("\n", 0, start) + 1
    right = content.find("\n", max(start, end - 1))
    block = content[left:right if right >= 0 else len(content)]
    if any(f"\n{block}\n" not in f"\n{text}\n" for text in history):
        return None
    return ("old_string is text that an earlier operation in this batch already replaced. The closest text left "
            "is a different passage, so it was not changed. Write old_string as the earlier operations leave the "
            "file, or combine both changes into one operation.")

# --- Per-op argument shape (checked before any effect) ---------------------------------
# action -> (arg, is_missing, error) checks run before the handler.
_MISSING, _IS_NONE = (lambda v: not v), (lambda v: v is None)
_REQUIRED_ARGS = {
    "create": [("content", _MISSING,
                "content is required for 'create'. Provide the full SKILL.md text (frontmatter + body).")],
    "edit": [("content", _MISSING,
              "content is required for a full rewrite. Provide the full updated SKILL.md text.")],
    "write_file": [
        ("file_path", _MISSING, "file_path is required for 'write_file'. Example: 'references/api-guide.md'"),
        ("file_content", _IS_NONE, "file_content is required for 'write_file'.")],
    "remove_file": [("file_path", _MISSING, "file_path is required for 'remove_file'.")]}
# A bare "required" error is a dead end: the model retries blindly and often escapes to
# action='write_file', clobbering the whole file.
_PATCH_NEEDS_OLD_STRING = (
    "old_string is required for 'patch' and must be the EXACT text currently in the file. "
    "Read the target file first (read_file on the skill's SKILL.md, or the file named by "
    "file_path) and copy the snippet verbatim, then retry 'patch'. Do NOT fall back to "
    "action='write_file' — that rewrites the entire file and destroys unrelated content.")
_PATCH_NEEDS_NEW_STRING = "new_string is required for 'patch'. Use an empty string to delete matched text."
_PATCH_EITHER_OR = ("Pass EITHER content (full SKILL.md rewrite) OR old_string/new_string "
                    "(targeted replacement), not both.")
# Text-slot keys a model confuses: key -> the action that reads it. A 27B model that just
# used write_file's file_content re-emits it on create/patch and then replays the identical
# payload when the error only says the right key is "required" — the hint has to name where
# the text actually landed so the retry can move it.
_TEXT_SLOT_OWNER = {"content": "create (and a full-rewrite patch)",
                    "new_string": "a targeted patch (with old_string)",
                    "file_content": "write_file"}
# action -> (text slots it reads, where misfiled text belongs)
_TEXT_SLOT_FOR = {
    "create": (("content",), "'content'"),
    "edit": (("content",), "'content'"),
    "patch": (("content", "new_string"), "old_string/new_string (targeted) or 'content' (full rewrite, last resort)"),
    "write_file": (("file_content",), "'file_content'")}


def _misplaced_text_hint(action: str, args: dict) -> str:
    """Sentence naming the text-slot key(s) this op carries that ``action`` never reads, or ''."""
    if action not in _TEXT_SLOT_FOR:
        return ""  # delete/remove_file/unknown: no text slot, so no destination to point at
    reads, destination = _TEXT_SLOT_FOR[action]
    stray = [k for k in _TEXT_SLOT_OWNER if k not in reads and args.get(k) is not None]
    if not stray:
        return ""
    carried = " and ".join(f"'{k}' (that key is for {_TEXT_SLOT_OWNER[k]})" for k in stray)
    return f" Note: this op carries {carried} — move that text to {destination}."


def _op_shape_error(action: str, args: dict):
    """Argument-shape error text for one op, or None. Only shape misses carry the misplaced-text
    hint: a patch whose real problem is an unmatched old_string must not be steered to a full
    rewrite. Pure function so the batch can reject a misfiled op BEFORE any sibling is applied."""
    for arg, missing, message in _REQUIRED_ARGS.get(action, ()):
        if missing(args.get(arg)):
            return message + _misplaced_text_hint(action, args)
    if action == "patch":
        # Every patch shape miss is decided here, not in the handler, so a batch never applies
        # op[0] only to roll it back over op[1]'s missing new_string or content+old_string mix.
        if args.get("content") and (args.get("old_string") or args.get("new_string") is not None):
            return _PATCH_EITHER_OR
        if not args.get("old_string") and not args.get("content"):
            return _PATCH_NEEDS_OLD_STRING + _misplaced_text_hint(action, args)
        if not args.get("content") and args.get("new_string") is None:
            return _PATCH_NEEDS_NEW_STRING
    return None


def _op_file(smt, op, name, target, texts, labels):
    """The file ``op`` will write, resolving ``name`` as the earlier ops leave the display names
    (``texts``/``labels``: planned SKILL.md and display name per folder). None when that is unclear:
    the op then reports its own error."""
    with suppress(Exception):
        if op["action"] == "create":
            folder = smt._resolve_skill_dir(name, op.get("category"))
        else:
            folder = Path(smt._find_skill(name, labels)["path"])
        if target == "SKILL.md":
            if op["action"] == "patch" and not op.get("content"):
                text = texts.get(folder) or (folder / target).read_text(encoding="utf-8-sig", errors="replace")
                text = fuzzy_find_and_replace(text, op["old_string"], op["new_string"], op.get("replace_all", False))[0]
            else:
                text = op.get("content") or op.get("file_content") or ""
            texts[folder], labels[folder] = text, smt._frontmatter_name(text)
        # abspath, not normpath: Windows ignores trailing dots and spaces in a file name.
        return os.path.normcase(os.path.abspath(os.path.join(os.path.realpath(folder), target)))
    return None


def _validate_batch_ops(operations, default_name, tool_error, smt):
    """Shape checks with no side effects. Returns (names, None) or (None, error_json)."""
    from tools.skill_manager_guards import _background_review_preflight
    def fail(i, msg):
        return None, tool_error(f"operations[{i}]{msg}", success=False)
    names = []
    for i, op in enumerate(operations):
        if not isinstance(op, dict) or not op.get("action"):
            return fail(i, " needs an 'action'.")
        act = op["action"]
        if act not in _BATCH_OP_ACTIONS:
            return fail(i, f": unknown action '{act}'. Batchable: "
                           f"{', '.join(sorted(_BATCH_OP_ACTIONS))}; delete must be sole.")
        nm = op.get("name") or default_name
        if not nm:
            return fail(i, " needs a 'name' (the skill it targets).")
        # Reject a misfiled op here, before any sibling is applied: a runtime failure on
        # op[1] would first apply op[0] and then roll the whole batch back.
        if (shape_err := _op_shape_error(act, op)) is not None:
            return fail(i, f" ({act} on '{nm}'): {shape_err}")
        # create's category is resolved to a target dir before the snapshot: reject a bad one here
        # so it returns a JSON error (not a TypeError) and never leaks the snapshot tempdir.
        if act == "create" and (cat_err := smt._validate_category(op.get("category"))) is not None:
            return fail(i, f" ({act} on '{nm}'): {cat_err}")
        names.append(nm)
        if act == "create" and nm in names[:-1]:
            return fail(i, f": create for '{nm}' must precede that skill's other ops.")
        if (preflight := _background_review_preflight(act, nm)) is not None:
            return None, json.dumps(preflight, ensure_ascii=False)
    # Clobber guard: a DESTRUCTIVE op (create/write_file/remove_file/full rewrite) on
    # a file an earlier op touched would SILENTLY discard its work — reject it.
    # Additive patches are always legal. Paths are normalized against spelling variants, and a skill
    # reached by several names (folder, category/folder, display name) is matched by its real file.
    touched_files = set()
    texts, labels = {}, {}
    for i, op in enumerate(operations):
        act, nm = op["action"], names[i]
        # create and full-rewrite patch (content) always hit SKILL.md.
        full_rewrite = act == "patch" and bool(op.get("content"))
        fp = (op.get("file_path") or "").strip()
        target = ("SKILL.md" if (act == "create" or full_rewrite or not fp)
                  else posixpath.normpath(fp.lstrip("/")))
        keys = {(nm, target)}
        if len(set(names)) > 1:
            path = target if target == "SKILL.md" else op["file_path"].lstrip("/")
            keys.add(_op_file(smt, op, nm, path, texts, labels) or (nm, target))
        if (act in ("create", "write_file", "remove_file") or full_rewrite) and keys & touched_files:
            return fail(i, f": {act} on '{target}' of skill '{nm}' — an earlier op in this "
                           f"batch already touched that file, and this op would silently discard its work. "
                           f"One destructive op (write_file/remove_file/full rewrite) per file per batch; put "
                           f"it first, or fold the change in. Patch chains are fine.")
        touched_files |= keys
    return names, None


def _snapshot_skills(names, snap_root, find_skill, create_targets):
    """Copy every touched skill aside. Returns (snapshots, None) or (None, error_text).

    ``create_targets`` maps a name with no skill yet to the dir its ``create`` op will use.
    An EMPTY pre-existing dir there has no SKILL.md to snapshot, yet create adopts it (see
    ``_create_skill``): record that it pre-dated the batch so rollback never rmtree()s it."""
    snapshots = {}  # skill name -> (pre_dir | None, snapshot_dir | None, dir_pre_existed, external | None)
    for nm in dict.fromkeys(names):  # ordered unique
        pre = find_skill(nm)
        pre_dir = Path(pre["path"]) if pre else None
        snap = snap_root / nm if pre_dir is not None and pre_dir.is_dir() else None
        external = None
        if snap is not None and pre_dir is not None:
            try:
                shutil.copytree(pre_dir, snap, symlinks=True)
                external = _external_skill_md_bytes(pre_dir)
            except Exception as exc:
                return None, f"Could not snapshot '{nm}' for atomic batch: {exc}"
        target = create_targets.get(nm) if pre is None else None
        snapshots[nm] = (pre_dir, snap, target is not None and target.is_dir(), external)
    return snapshots, None


def _external_skill_md_bytes(skill_dir):
    """(real target, bytes) when SKILL.md is a symlink to a file OUTSIDE the skill, else None.
    Only SKILL.md (patch/edit) is written through such a link; supporting-file writes reject
    links that leave the skill, so no other linked asset is read, snapshotted or restored."""
    link = Path(skill_dir, "SKILL.md")
    real = Path(os.path.realpath(link))
    if link.is_symlink() and real.is_file() and not real.is_relative_to(Path(os.path.realpath(skill_dir))):
        return real, real.read_bytes()
    return None


def _wrote_skill_md(results) -> bool:
    """True when an applied op for this directory wrote its root SKILL.md."""
    return any(r["action"] in ("edit", "patch") and not r.get("file_path")
               for r in results)


def _restore_external_bytes(external) -> None:
    real, data = external
    if not real.is_file() or real.read_bytes() != data:
        # Mode and owner carry over, matching the forward write (atomic_write_text preserve_mode).
        atomic_write_bytes(real, data, preserve_owner=True)


def _remove_created(post_dir, dir_pre_existed, written):
    if not post_dir.is_dir():
        return
    if not dir_pre_existed:  # Batch created this skill: remove the partial result.
        shutil.rmtree(post_dir)
        return
    # The dir predates the batch (adopted empty leftover): unlink exactly the files the
    # batch wrote there, then rmdir() the empty dirs up to and including the skill dir (the
    # failed op may have made one). rmdir() fails on anything left, so a file that landed
    # out-of-band survives.
    for rel in ("SKILL.md", *written):
        with suppress(OSError):
            (post_dir / rel).unlink()
    for directory, _, _ in os.walk(post_dir, topdown=False):
        with suppress(OSError):
            os.rmdir(directory)


def _is_junction(path):
    """A Windows folder junction. ``is_symlink()`` is False for one and ``os.walk`` goes through it."""
    return getattr(os.lstat(path), "st_reparse_tag", 0) == getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", -1)


def _is_real_dir(path):
    return stat.S_ISDIR(os.lstat(path).st_mode) and not _is_junction(path)


def _restore_in_place(snap, target):
    """Make the contents of ``target`` match ``snap`` (None: empty) without moving ``target`` itself.
    A link is kept, removed or recreated, never entered. Restores all it can; returns what it could not."""
    failed = []
    saved = set(os.listdir(snap)) if snap is not None else set()
    # Extras first: on a case-insensitive disk an extra can be a saved file under another spelling.
    for name in (*(set(os.listdir(target)) - saved), *saved):
        live = target / name
        try:
            failed += _restore_entry(snap / name, live) if name in saved else _remove_entry(live)
        except OSError as exc:
            if name in saved or os.path.lexists(live):
                failed.append(f"{live}: {exc}")
    return failed


def _remove_entry(live):
    if not _is_real_dir(live):
        live.unlink()  # A link goes, what it points to stays.
        return []
    failed = _restore_in_place(None, live)
    try:
        live.rmdir()
    except OSError:
        # Empty but in use as a working directory: nothing of the batch is left in it.
        if not failed and os.listdir(live):
            raise
    return failed


def _restore_entry(saved, live):
    present = os.path.lexists(live)
    if saved.is_symlink():
        if present and live.is_symlink() and os.readlink(live) == os.readlink(saved):
            return []
    elif saved.is_dir():
        # The snapshot holds a copy of what a junction points to; the junction itself was not edited.
        if present and _is_junction(live):
            return []
        if present and _is_real_dir(live):
            return _restore_in_place(saved, live)
    elif present and stat.S_ISREG(os.lstat(live).st_mode):
        if live.read_bytes() != saved.read_bytes():
            atomic_write_bytes(live, saved.read_bytes(), mode=stat.S_IMODE(saved.stat().st_mode), preserve_owner=True)
        return []
    if present and (failed := _remove_entry(live)):
        return failed
    if saved.is_symlink() or not saved.is_dir():
        if os.path.lexists(live):  # An emptied folder still in use.
            raise OSError("a folder in use is in its place")
        if saved.is_symlink():
            os.symlink(os.readlink(saved), live, target_is_directory=saved.is_dir())
        else:
            shutil.copy2(saved, live)
        return []
    live.mkdir(exist_ok=True)
    shutil.copystat(saved, live)
    return _restore_in_place(saved, live)


def _restore_existing(directory, claim, snap, external):
    """Stage the slow copy beside its destination. Only the final rename (or, when the folder
    can't be moved, the in-place restore) needs provider exclusion."""
    target = directory.resolve() if _is_path_redirect(directory) else directory
    holder = Path(tempfile.mkdtemp(prefix=f".{target.name}.rollback-", dir=target.parent))
    # Use the index-excluded swap directory for both copies, including during slow I/O.
    aside = holder / DIST_SWAP_DIR / "previous"
    published, failed = False, []
    try:
        aside.parent.mkdir()
        staged = aside.parent / "staged"
        shutil.copytree(snap, staged, symlinks=True)
        with skill_file_lock(provenance.lock_path()):
            if _provider_changed(claim, directory):
                return False
            try:
                target.rename(aside)
            except PermissionError:
                # Windows refuses to move a folder while a process works in it or has a file in it open.
                failed = _restore_in_place(snap, target)
            else:
                try:
                    staged.rename(target)
                    published = True
                except OSError:
                    aside.rename(target)
                    raise
            if external is not None:
                _restore_external_bytes(external)
        if failed:
            raise OSError("could not restore " + ", ".join(failed))
        return True
    finally:
        # Never discard the previous directory when even the recovery rename failed.
        if published or not aside.exists():
            shutil.rmtree(holder, ignore_errors=True)


def _provider_claim(directory):
    """(marker bytes, dir inode) of a skill dir: what a catalog provider changes when it installs,
    updates or uninstalls there (one atomic rename of the folder with its marker)."""
    if directory is None:
        return None, None
    try:
        data = (Path(directory) / provenance.MARKER).read_bytes()
    except OSError:
        data = None
    try:
        inode = os.stat(directory).st_ino
    except OSError:
        inode = None
    return data, inode


def _provider_changed(before, directory):
    data, inode = _provider_claim(directory)
    return data != before[0] or (before[1] is not None and inode != before[1])


def _rollback(snapshots, results, folders, claims):
    """Undo each op in the folder it wrote (``folders``, one per result), never a fresh name lookup."""
    notes = []
    # A bare and category-qualified name may identify one directory. Restore it once,
    # including external writes through either name, before our own rename changes its inode.
    by_target = {}
    for result, folder in zip(results, folders):
        by_target.setdefault(Path(folder or claims[result["name"]][0]).resolve(), []).append(result)
    for target, applied in by_target.items():
        # An op can reach a folder by a display name this batch gave it: use the name that claimed it.
        nm = next((n for n in (*(r["name"] for r in applied), *claims) if claims[n][2] == target), None)
        if nm is None:
            notes.append(f"ROLLBACK SKIPPED for '{applied[0]['name']}' (no snapshot of {target})")
            continue
        pre_dir, snap, dir_pre_existed, external = snapshots[nm]
        directory, claim, _ = claims[nm]
        try:
            if snap is not None:
                restored = pre_dir == directory and _restore_existing(
                    directory, claim, snap, external if _wrote_skill_md(applied) else None)
            elif any(r["action"] == "create" for r in applied):
                written = [posixpath.normpath(r["file_path"].lstrip("/")) for r in applied
                           if r["action"] == "write_file" and r["file_path"]]
                with skill_file_lock(provenance.lock_path()):
                    restored = not _provider_changed(claim, directory)
                    if restored:
                        _remove_created(directory, dir_pre_existed, written)
            else:
                restored = False
            if not restored:
                notes.append(f"ROLLBACK SKIPPED for '{nm}' (its catalog provider changed it during the batch)"
                             + (f"; snapshot preserved at '{snap}'" if snap is not None else ""))
        except Exception as exc:
            notes.append(f"ROLLBACK FAILED for '{nm}' ({exc})"
                         + (f"; snapshot preserved at '{snap}'" if snap is not None else ""))
    return ("; ".join(notes) if notes else "all touched skills rolled back"), bool(notes)


_ADVISORY_KEYS = ("lint_warnings", "lint_hint", "syntax_error")


def _skill_manage_batch(operations, default_name: str | None = None, task_id: str | None = None,
                        session_id: str | None = None) -> str:
    """Apply operations atomically: every touched skill is snapshotted first and any
    failure rolls ALL of them back (batch-created skills are removed). ``delete`` is
    only legal as the SOLE op (its recoverable-archive path doesn't compose with
    rollback) and routes to the single-op handler. ``default_name`` is the legacy
    top-level ``name`` fallback (staged replay)."""
    from tools import skill_manager_tool as _smt
    from tools.registry import tool_error
    if not isinstance(operations, list) or not operations:
        return tool_error("operations must be a non-empty array.", success=False)
    if len(operations) > _BATCH_MAX_OPS:
        return tool_error(f"operations is capped at {_BATCH_MAX_OPS} ops per call.", success=False)
    if any(isinstance(op, dict) and op.get("action") == "delete" for op in operations):
        if len(operations) != 1:
            return tool_error("delete must be the SOLE op in its call — it doesn't "
                              "compose with other ops' rollback.", success=False)
        nm = operations[0].get("name") or default_name
        if not nm:
            return tool_error("operations[0] (delete) needs a 'name'.", success=False)
        return _smt.skill_manage(action="delete", name=nm, task_id=task_id, session_id=session_id,
                                 absorbed_into=operations[0].get("absorbed_into"))
    names, err = _validate_batch_ops(operations, default_name, tool_error, _smt)
    if err is not None:
        return err
    if not _smt._skill_gate_bypass.get():
        # Approval gate for the WHOLE batch as one pending write.
        def _staging(wa):
            acts = ", ".join(op["action"] for op in operations)
            gist = f"batch({len(operations)} ops: {acts}) on {', '.join(sorted(set(names)))}"
            return {"action": "batch", "operations": operations}, gist
        staged = _smt._run_write_gate(_staging)
        if staged is not None:
            return staged
    # Every target's lock is held from the snapshot through commit or rollback; the per-op
    # skill_manage() calls re-enter them. Without the outer fence a concurrent writer landing
    # between the snapshot and a rollback would be silently reverted. The profile-wide catalog
    # lock is held only for the short provider checks (the ownership check here, each op's own
    # write, the rollback), never across snapshot copies or edits, so unrelated skills never
    # wait on this batch; a provider change to a target in between is detected at rollback.
    claims = {}
    with _smt._skill_mutation_locks(names):
        try:
            with skill_file_lock(provenance.lock_path()):
                for i, name in enumerate(names):
                    existing = _smt._find_skill(name)
                    target = existing['path'] if existing else _smt._resolve_skill_dir(name, operations[i].get('category'))
                    provenance.refuse(target, name=name if operations[i]['action'] == 'create' else None)
                    if name not in claims:
                        directory = Path(existing['path']) if existing else Path(target)
                        claims[name] = (directory, _provider_claim(directory), directory.resolve())
        except provenance.CatalogError as exc:
            return tool_error(str(exc), success=False)
        snap_root = Path(tempfile.mkdtemp(prefix="skill_batch_"))
        create_targets = {names[i]: _smt._resolve_skill_dir(names[i], op.get("category"))
                          for i, op in enumerate(operations) if op.get("action") == "create"}
        snapshots, snap_err = _snapshot_skills(names, snap_root, _smt._find_skill, create_targets)
        if snap_err is not None:
            shutil.rmtree(snap_root, ignore_errors=True)
            return tool_error(snap_err, success=False)
        # Single-op path with the gate bypassed (the batch already cleared/staged it).
        results = []
        latest = {}  # (skill, file) -> its newest row
        pending = []  # (folder, publish) per applied op: history and usage are written only on commit
        rollback_failed = False
        token = _smt._skill_gate_bypass.set(True)
        history_token = _batch_history.set({})
        try:
            for i, op in enumerate(operations):
                try:
                    parsed = json.loads(_smt._skill_manage_from(
                        {**op, "name": names[i], "operations": None},
                        task_id=task_id, session_id=session_id, _pending=pending,
                        _folders={claim[2] for claim in claims.values()}))
                except Exception as exc:  # e.g. a file name the filesystem refuses
                    logger.exception("skill_manage batch operation raised; undoing the batch")
                    parsed = {"success": False, "error": f"{type(exc).__name__}: {exc}"}
                if not parsed.get("success"):
                    rollback_failed = True  # An interrupt inside _rollback must not delete the snapshots.
                    note, rollback_failed = _rollback(snapshots, results, [f for f, _ in pending], claims)
                    pending.clear()
                    fail = {  # key order is wire-visible
                        "success": False,
                        "error": (f"operations[{i}] ({op['action']} on '{names[i]}') failed: "
                                  f"{parsed.get('error', 'unknown error')} — batch aborted, {note}."),
                        "failed_index": i, "completed_before_failure": i}
                    # Carry the failing op's teaching payload (patch's file_preview /
                    # fuzzy-match hints) through — without it the model recovers blind.
                    for k, v in parsed.items():
                        if k not in ("success", "error") and v is not None:
                            fail.setdefault(k, v)
                    return json.dumps(fail, ensure_ascii=False)
                entry = {"name": names[i], "action": op["action"],
                         "file_path": op.get("file_path"), "success": True}
                # Advisory payloads (linter findings, org-sharing note) ride on the op result; the
                # compact success row otherwise hides them and the model never sees a finding.
                entry.update({k: parsed[k] for k in _ADVISORY_KEYS if parsed.get(k) is not None})
                # Report the file the batch leaves behind, not a break a later op already repaired.
                target = (names[i], Path(op.get("file_path") or "SKILL.md"))
                latest.get(target, {}).pop("syntax_error", None)
                latest[target] = entry
                results.append(entry)
        finally:
            _batch_history.reset(history_token)
            _smt._skill_gate_bypass.reset(token)
            for _, publish in pending:
                publish()
            if rollback_failed:
                # Keep the snapshots so the operator can still recover by hand.
                logger.warning("skill_manage batch rollback failed, snapshots kept at %s", snap_root)
            else:
                shutil.rmtree(snap_root, ignore_errors=True)
    # utf-8-sig + errors="replace": SKILL.md files are user-authored and sometimes carry a Notepad BOM or
    # stray non-UTF-8 bytes. Pinning UTF-8 with replacement keeps skill_view deterministic across platforms
    # — falling back to the machine locale (cp1252/GBK) would make the same skill render differently per
    # host (see PR #51701).
    return json.dumps(
        {"success": True, "operations_applied": len(results), "results": results},
        ensure_ascii=False)
