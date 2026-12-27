"""V4A patch parser/applier (codex, cline). ``*** Begin Patch``/``*** End Patch`` wrap ops:
``*** Update File: p`` + hunks (``@@ hint @@``, `` ctx``, ``-old``, ``+new``); ``*** Add File: n``
+ ``+`` lines; ``*** Delete File: o``; ``*** Move File: a -> b``. Codex's own spellings are read too:
``@@ hint`` left open, ``*** End of File``, and ``*** Move to: b`` under an Update. Entry points:
``parse_v4a_patch(text) -> (ops, error)`` and ``apply_v4a_operations(ops, file_ops)``."""

import contextlib
import difflib
import inspect
import ntpath
import posixpath
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Tuple

if TYPE_CHECKING:  # annotations only; the real import is per-call in apply_v4a_operations
    from tools.builtin.files.models import PatchResult

from tools.builtin.files.models import PatchResult, _ending_of_line_at


class PatchShape(Enum):
    """The two edits a ``patch`` tool call can carry. Values are the legacy ``mode`` names."""
    REPLACE = "replace"
    V4A = "patch"


PATCH_SHAPE_ERROR = (
    "patch takes one of two shapes: path + old_string + new_string (find-and-replace), "
    "or patch alone (a V4A '*** Begin Patch' ... '*** End Patch' body). Send one and leave "
    "the other's fields out."
)


def patch_shape(args: Mapping[str, Any]) -> Optional[PatchShape]:
    """Which edit a ``patch`` call carries, read from its arguments; ``None`` when they fit
    neither shape, or both and no string ``mode`` of ``"replace"`` or ``"patch"`` picks one.

    Models that fill every schema field send unused ones as ``""`` or ``null``, so only a
    non-empty value counts. ``new_string`` is no signal: ``""`` is a real deletion. The
    unadvertised ``mode`` argument only breaks a tie, so recorded calls that sent a ``path``
    alongside a V4A body replay as they did.
    """
    body = args.get("patch")
    v4a = isinstance(body, str) and bool(body) and not body.isspace()
    replace = bool(args.get("path")) or bool(args.get("old_string"))
    if v4a != replace:
        return PatchShape.V4A if v4a else PatchShape.REPLACE
    if not v4a:
        return None
    mode = args.get("mode")
    return {"replace": PatchShape.REPLACE, "patch": PatchShape.V4A}.get(mode) if isinstance(mode, str) else None


class OperationType(Enum):
    ADD = "add"
    UPDATE = "update"
    DELETE = "delete"
    MOVE = "move"


@dataclass
class HunkLine:
    prefix: str  # ' ', '-', or '+'
    content: str


@dataclass
class Hunk:
    context_hint: Optional[str] = None
    lines: list[HunkLine] = field(default_factory=list)
    at_eof: bool = False  # closed by ``*** End of File``


@dataclass
class PatchOperation:
    operation: OperationType
    file_path: str
    new_path: Optional[str] = None  # MOVE only
    hunks: list[Hunk] = field(default_factory=list)


# Markers must occupy the whole line at column 0 so content lines that merely
# mention the format ("+*** End Patch") can't truncate or reset the patch.
_BEGIN_MARKER = re.compile(r'^\*\*\*\s*Begin\s+Patch\s*$')
_END_MARKER = re.compile(r'^\*\*\*\s*End\s+Patch\s*$')
_OP_MARKERS: list[tuple[OperationType, re.Pattern]] = [
    (OperationType.UPDATE, re.compile(r'\*\*\*\s*Update\s+File:\s*(.+)')),
    (OperationType.ADD, re.compile(r'\*\*\*\s*Add\s+File:\s*(.+)')),
    (OperationType.DELETE, re.compile(r'\*\*\*\s*Delete\s+File:\s*(.+)')),
    (OperationType.MOVE, re.compile(r'\*\*\*\s*Move\s+File:\s*(.+?)\s*->\s*(.+)'))]
_HINT_RE = re.compile(r'@@\s*(.+?)\s*@@')
# Codex apply_patch lines inside an Update block that are not hunk content.
_EOF_MARKER = re.compile(r'^\*\*\*\s*End\s+of\s+File\s*$')
_MOVE_TO_MARKER = re.compile(r'^\*\*\*\s*Move\s+to:\s*(.*)$')


def expand_move_to(patch: str) -> str:
    """Spell Codex's edit-and-rename (``*** Move to: b`` right under ``*** Update File: a``, then hunks) as
    that Update followed by ``*** Move File: a -> b``. Everything that reads paths out of a patch calls this
    first, so the rename meets every check, lock and prompt a written-out Move File does. Any other
    ``Move to`` line stays as it is and the parser refuses it."""
    out: list[str] = []
    move: Optional[str] = None
    lines = patch.split('\n')
    for prev, line, following in zip(['', *lines], lines, [*lines[1:], '']):
        text = line.removesuffix('\r')
        if move and (_BEGIN_MARKER.match(text) or _END_MARKER.match(text) or any(rx.match(text) for _, rx in _OP_MARKERS)):
            out.append(move)
            move = None
        update, dst = _OP_MARKERS[0][1].match(prev), _MOVE_TO_MARKER.match(text)
        if update and dst and dst.group(1).strip() and following.startswith(('@@', '+', '-', ' ')):
            move = f"*** Move File: {update.group(1).strip()} -> {dst.group(1).strip()}"
        else:
            out.append(line)
    return '\n'.join([*out, move] if move else out)


def parse_v4a_patch(patch_content: str) -> tuple[list[PatchOperation], Optional[str]]:
    """-> ``(operations, None)`` (empty patch = ``[]``, no error) or ``([], "Parse error: …")``."""
    # Tolerate CRLF: a stray ``\r`` would land in every HunkLine.content and defeat the markers.
    lines = [ln.removesuffix('\r') for ln in expand_move_to(patch_content).split('\n')]
    start_idx = -1  # parse from the top when no Begin marker is present
    end_idx = len(lines)
    for i, line in enumerate(lines):
        if _BEGIN_MARKER.match(line):
            start_idx = i
        elif _END_MARKER.match(line):
            end_idx = i
            break
    operations: list[PatchOperation] = []
    parse_errors: list[str] = []
    current_op: Optional[PatchOperation] = None
    current_hunk: Optional[Hunk] = None

    def _flush_hunk() -> None:
        if not (current_op and current_hunk and current_hunk.lines):
            return
        last = current_op.hunks[-1] if current_op.hunks else None
        if last and last.context_hint and (last.context_hint, last.at_eof) == (current_hunk.context_hint, current_hunk.at_eof) \
                and all(l.prefix == '+' for l in last.lines + current_hunk.lines):
            last.lines += current_hunk.lines  # added under one anchor twice: keep the patch's order
        else:
            current_op.hunks.append(current_hunk)

    def _flush() -> None:
        if current_op:
            _flush_hunk()
            operations.append(current_op)

    for line in lines[start_idx + 1:end_idx]:
        op_match = next(((kind, m) for kind, rx in _OP_MARKERS if (m := rx.match(line))), None)
        if op_match:
            kind, m = op_match
            _flush()
            current_op = PatchOperation(
                operation=kind,
                file_path=m.group(1).strip(),
                new_path=m.group(2).strip() if kind is OperationType.MOVE else None)
            # UPDATE hunks start lazily ('@@' or first hunk line); ADD collects all '+' lines
            # into one hunk; DELETE/MOVE are complete.
            current_hunk = Hunk() if kind is OperationType.ADD else None
            if kind in (OperationType.DELETE, OperationType.MOVE):
                operations.append(current_op)
                current_op = None
        elif _EOF_MARKER.match(line):
            if current_hunk:
                current_hunk.at_eof = True
        elif move_to := _MOVE_TO_MARKER.match(line):
            src, dst = current_op.file_path if current_op else "<src>", move_to.group(1).strip()
            parse_errors.append(
                f"'*** Move to: {dst}' only works right under '*** Update File:' with hunks below it; "
                f"to rename without edits use '*** Move File: {src} -> {dst}'")
        elif line.startswith('@@'):
            if current_op:
                _flush_hunk()
                hint_match = _HINT_RE.match(line)
                # Codex writes the anchor open-ended (``@@ class Foo:``, no closing ``@@``).
                hint = hint_match.group(1) if hint_match else line[2:].strip()
                current_hunk = Hunk(context_hint=hint or None)
        elif current_op and line:
            if current_hunk is None:
                current_hunk = Hunk()
            if line[0] in '+- ':
                current_hunk.lines.append(HunkLine(line[0], line[1:]))
            elif line[0] != '\\':  # "\ No newline at end of file" marker is skipped
                current_hunk.lines.append(HunkLine(' ', line))  # implicit context line
    _flush()
    for op in operations:
        if not op.file_path:
            parse_errors.append("Operation with empty file path")
        if op.operation is OperationType.UPDATE and not op.hunks:
            parse_errors.append(f"UPDATE {op.file_path!r}: no hunks found")
        if op.operation is OperationType.MOVE and not op.new_path:
            parse_errors.append(
                f"MOVE {op.file_path!r}: missing destination path (expected 'src -> dst')")
    return ([], "Parse error: " + "; ".join(parse_errors)) if parse_errors else (operations, None)


def _count_occurrences(text: str, pattern: str) -> int:
    """Count occurrences of *pattern* in *text*, advancing one char per hit (overlaps count)."""
    return sum(1 for i in range(len(text) + 1) if text.startswith(pattern, i))


def _split_hunk(hunk: Hunk) -> tuple[list[str], list[str]]:
    """``(search_lines, replace_lines)``: context+removed vs context+added."""
    return ([l.content for l in hunk.lines if l.prefix != '+'],
            [l.content for l in hunk.lines if l.prefix != '-'])


def _kept_lines(hunk: Hunk) -> list[Optional[int]]:
    """Per replace line, the search line a context line keeps (None for an added one):
    the hunk says which of two identical lines survives, so its ending survives too."""
    kept: list[Optional[int]] = []
    search_index = 0
    for line in hunk.lines:
        if line.prefix != '-':
            kept.append(search_index if line.prefix == ' ' else None)
        if line.prefix != '+':
            search_index += 1
    return kept


def _no_match_hint(error: Optional[str], search_pattern: str, content: str) -> str:
    """Best-effort 'Did you mean...' suffix; never lets a hint failure mask the real error."""
    with contextlib.suppress(Exception):
        from tools.builtin.files.fuzzy import format_no_match_hint
        return format_no_match_hint(error, 0, search_pattern, content)
    return ""


def _hint_ambiguity(content: str, hint: str, tail: str = "") -> tuple[int, str]:
    """(occurrences, error) for an addition-only hunk's context hint; error is '' when unique."""
    n = _count_occurrences(content, hint)
    return n, f"context hint '{hint}' is ambiguous ({n} occurrences){tail}" if n > 1 else ""


def _overlay_key(path: str, file_ops: Any) -> str:
    """One validation-overlay key per backend file, however the patch spells it.

    Lexical only (the parser cannot resolve paths on a remote backend): ``x``, ``./x``,
    ``a//x`` and ``<cwd>/x`` share a key, so a second op on an alias validates against the
    first op's simulated result instead of the stale on-disk file. Never merge two real files:
    on POSIX ``..`` is kept, because the kernel resolves it AFTER following symlinks
    (``sub/link/../f`` is ``real/f`` when ``link`` points into ``real/``); Windows collapses
    ``..`` lexically and is case-insensitive, so only a Windows backend gets ntpath folding.
    Keys the path the backend opens: the backend's own ``_expand_path`` (``~`` -> its HOME, a
    host path under a docker workspace mount -> the container path) runs first. A trailing
    ``/`` or ``/.`` needs a directory, so it keeps a marker and never shares the file's key.
    """
    env = getattr(file_ops, "env", None)
    cwd = getattr(env, "cwd", None) or getattr(file_ops, "cwd", None)
    cwd = cwd if isinstance(cwd, str) else ""
    path = path.strip()
    expand = getattr(file_ops, "_expand_path", None)
    expanded = expand(path) if callable(expand) else None
    path = expanded if isinstance(expanded, str) and expanded else path
    if _backend_is_windows(env, cwd):
        tail = "\\" if re.search(r"[\\/]\.?[\\/]*$", path) else ""
        return ntpath.normcase(ntpath.normpath(ntpath.join(cwd, path))) + tail
    raw = posixpath.join(cwd, path) if cwd.startswith("/") else path
    segments = [seg for seg in raw.split("/") if seg not in ("", ".")]
    tail = "/" if segments and raw.split("/")[-1] in ("", ".") else ""
    return ("/" if raw.startswith("/") else "") + "/".join(segments) + tail


def _backend_is_windows(env: Any, cwd: str) -> bool:
    """A local env on a Windows host, or a backend whose cwd is a drive path. Remote
    sandboxes (docker, ssh, modal ...) are POSIX shells even when Hermes runs on Windows."""
    from terminal_backends.local import _IS_WINDOWS
    return bool(_IS_WINDOWS and getattr(env, "is_local", False)) or bool(
        re.match(r"^[A-Za-z]:[\\/]", cwd))


def _entry_refusal(op: PatchOperation, file_ops: Any) -> Optional[str]:
    """The refusal a Delete or Move entry meets when applied, checked by the same ``file_ops`` on the same paths,
    so a refused entry fails validation before any operation of the patch runs (#156063)."""
    if op.operation == OperationType.DELETE:
        return file_ops.entry_write_denied(op.file_path, verb="Delete")
    if op.operation == OperationType.MOVE:
        return next(filter(None, (file_ops.entry_write_denied(p, verb="Move") for p in (op.file_path, op.new_path) if p)),
                    None)
    return None


def _validate_operations(operations: list[PatchOperation], file_ops: Any) -> list[str]:
    """Dry-run every operation -> error strings (empty = safe). UPDATE hunks are simulated in
    order so later hunks see post-earlier-hunk content, exactly as apply will."""
    from tools.builtin.files.fuzzy import fuzzy_find_and_replace, is_already_applied
    errors: list[str] = []
    real_change_count = 0
    # Overlay so inter-op state validates (a MOVE creating the path a later UPDATE targets),
    # keyed by _overlay_key so path aliases share one entry.
    pending_content: dict = {}
    removed_paths: set = set()

    def _read_checked(path: str) -> tuple[Optional[str], Optional[str], bool]:
        """(content, error, too_large): too_large means the file exists on disk but is past
        read_file_raw's cap; the patch's own overlay always answers first."""
        key = _overlay_key(path, file_ops)
        if key in pending_content:
            return pending_content[key], None, False
        if key in removed_paths:
            return None, "file not found", False
        r = file_ops.read_file_raw(path)
        if r.error:
            return None, r.error, bool(getattr(r, "_too_large", False))
        return r.content, None, False

    def _read(path: str) -> tuple[Optional[str], Optional[str]]:
        return _read_checked(path)[:2]

    def _occupied(path: str) -> Optional[str]:
        """Why an Add target or Move destination is not free, or None. Only a read that reports
        the path absent (``not_found``) frees it: a read that FAILED (no byte transport, a
        directory, an unreadable file) says nothing about what is there, and taking it as free
        writes over the file the check exists to protect."""
        key = _overlay_key(path, file_ops)
        if key in pending_content:
            return "exists"
        if key in removed_paths:
            return None
        r = file_ops.read_file_raw(path)
        if not r.error:
            return "exists"
        return None if getattr(r, "not_found", False) else f"could not confirm the path is free — {r.error}"

    def _validate_update(op: PatchOperation) -> None:
        nonlocal real_change_count
        simulated, read_err = _read(op.file_path)
        if read_err or simulated is None:
            errors.append(f"{op.file_path}: {read_err or 'file content unavailable'}")
            return
        placed: dict[str, str] = {}
        for hunk_index, hunk in enumerate(op.hunks, start=1):
            search_lines, replace_lines = _split_hunk(hunk)
            if search_lines == replace_lines:
                # Context-only anchor hunks (models emit these between changes) are inert; identical
                # -/+ lines are skipped by apply as a no-op — neither may fail validation.
                real_change_count += any(l.prefix in '-+' for l in hunk.lines)
                continue
            real_change_count += 1
            if not search_lines:  # addition-only: the context hint must be unique
                if hunk.context_hint:
                    occurrences, ambiguous = _hint_ambiguity(simulated, hunk.context_hint)
                    if occurrences == 0:
                        errors.append(f"{op.file_path}: addition-only hunk context hint "
                                      f"'{hunk.context_hint}' not found")
                    elif ambiguous:
                        errors.append(f"{op.file_path}: addition-only hunk {ambiguous}")
                # Later hunks see the added lines, as they will when the patch is applied.
                simulated = _insert_addition_only(simulated, hunk, replace_lines, placed)[0] or simulated
                continue
            search_pattern, replacement = '\n'.join(search_lines), '\n'.join(replace_lines)
            new_simulated, count, _strategy, match_error = fuzzy_find_and_replace(
                simulated, search_pattern, replacement, replace_all=False, keep_line_endings=True,
                kept_lines=_kept_lines(hunk))
            if count:
                simulated = new_simulated
            elif not is_already_applied(simulated or "", search_pattern, replacement, match_error):
                # Already-applied hunks are no-ops (apply performs the same skip).
                label = f"'{hunk.context_hint}'" if hunk.context_hint else "(no hint)"
                errors.append(
                    f"{op.file_path}: hunk {hunk_index} {label} not found"
                    + (f" — {match_error}" if match_error else "")
                    + _no_match_hint(match_error, search_pattern, simulated))
        pending_content[_overlay_key(op.file_path, file_ops)] = simulated

    def _remove(path: str) -> None:
        key = _overlay_key(path, file_ops)
        removed_paths.add(key)
        pending_content.pop(key, None)

    for op in operations:
        if op.operation == OperationType.UPDATE:
            _validate_update(op)
            continue
        real_change_count += 1
        if denied := _entry_refusal(op, file_ops):
            errors.append(denied)
            continue
        if op.operation == OperationType.DELETE:
            # A file over read_file_raw's cap exists; Delete needs no content, so it stays legal.
            _content, read_err, too_large = _read_checked(op.file_path)
            if read_err and not too_large:
                errors.append(f"{op.file_path}: file not found for deletion")
            else:
                _remove(op.file_path)
        elif op.operation == OperationType.MOVE:
            if not op.new_path:
                errors.append(f"{op.file_path}: MOVE operation missing destination path")
                continue
            src_content, src_err = _read(op.file_path)
            if src_err:
                errors.append(f"{op.file_path}: source file not found for move")
            dst_taken = _occupied(op.new_path)
            if dst_taken == "exists":
                errors.append(f"{op.new_path}: destination already exists — move would overwrite")
            elif dst_taken:
                errors.append(f"{op.new_path}: {dst_taken}")
            elif not src_err:  # only a cleanly-validated move updates the overlay
                pending_content[_overlay_key(op.new_path, file_ops)] = src_content if src_content is not None else ""
                _remove(op.file_path)
        elif op.operation == OperationType.ADD:
            # An Add must create a NEW file. If the target already exists, write_file
            # would clobber it with only the patch's '+' lines and report success,
            # silently destroying the original contents (models frequently confuse Add
            # with Update). Reject it here so the two-phase contract holds, mirroring
            # the MOVE destination guard. Overlay-aware: an Add after a Delete of the
            # same path in this patch stays legal, and the added content enters the
            # overlay so later hunks against it validate.
            add_taken = _occupied(op.file_path)
            if add_taken == "exists":
                errors.append(f"{op.file_path}: file already exists — use Update File, not Add File")
            elif add_taken:
                errors.append(f"{op.file_path}: {add_taken}")
            else:
                removed_paths.discard(_overlay_key(op.file_path, file_ops))
                pending_content[_overlay_key(op.file_path, file_ops)] = '\n'.join(
                    line.content for hunk in op.hunks for line in hunk.lines if line.prefix == '+')
    if not errors and real_change_count == 0:
        errors.append("Patch contains no changes (only context lines were provided)")
    return errors


class ApplyResult(NamedTuple):
    """Outcome of one ``_apply_*`` handler. ``write`` is the PatchResult._writes entry of a file
    write (None for Delete/Move and failures); ``notes`` tell the caller how the edit was matched
    (escape-drift corrections, hunks located approximately)."""
    ok: bool
    payload: str  # the diff on success, the error text on failure
    lsp: Optional[str] = None
    lint: Optional[dict] = None
    write: Optional[tuple] = None
    notes: tuple[str, ...] = ()


def _fail(error: str) -> ApplyResult:
    return ApplyResult(False, error)


def _written(result: Any, diff: str, path: str, read_sha256: Optional[str]) -> ApplyResult:
    """Outcome of a write: its error, else success with LSP/lint propagated from the WriteResult
    and the ``(path, read_sha256, written_sha256)`` record of the bytes it replaced and wrote."""
    if result.error:
        return _fail(result.error)
    write = (path, read_sha256, getattr(result, "_content_sha256", None))
    return ApplyResult(True, diff, getattr(result, "lsp_diagnostics", None), getattr(result, "lint", None), write)


def _unified_diff(path: str, old: str, new: Optional[str]) -> str:
    """Unified diff ``a/path`` -> ``b/path`` (``new=None`` = deletion, ``/dev/null``)."""
    return ''.join(difflib.unified_diff(
        old.splitlines(keepends=True), [] if new is None else new.splitlines(keepends=True),
        fromfile=f"a/{path}", tofile="/dev/null" if new is None else f"b/{path}"))


def apply_v4a_operations(operations: list[PatchOperation], file_ops: Any) -> PatchResult:
    """Two-phase: validate everything, then apply (atomic on validation failure). A phase-2
    failure (refused write, validate/apply race) stops the patch there and carries a ``git diff`` note.
    ``file_ops`` needs read_file_raw/write_file/delete_file/move_file, and entry_write_denied for Delete/Move."""

    def _bullets(errs: list[str]) -> str:
        return "\n".join(f"  • {e}" for e in errs)

    if errors := _validate_operations(operations, file_ops):
        return PatchResult(
            success=False,
            error="Patch validation failed (no files were modified):\n" + _bullets(errors))
    files: dict[str, list[str]] = {"created": [], "deleted": [], "modified": []}
    all_diffs: list[str] = []
    notes: list[str] = []
    # V4A bypasses write_file's WriteResult plumbing: LSP diagnostics and lint propagate per file.
    lsp_blocks: list[str] = []
    lint_results: dict[str, dict] = {}
    writes: list[tuple] = []
    for index, op in enumerate(operations):
        handler, verb, bucket = _APPLY_DISPATCH[op.operation]
        try:
            ok, payload, lsp, lint, write, op_notes = handler(op, file_ops)
        except Exception as e:
            ok, payload = None, str(e)
        if not ok:
            prefix = f"Failed to {verb}" if ok is False else "Error processing"
            errors.append(f"{prefix} {op.file_path}: {payload}")
            # Later operations were validated as if this one had succeeded: a rename or delete could lose the edit.
            if skipped := [f"{_APPLY_DISPATCH[o.operation][1]} {o.file_path}" for o in operations[index + 1:]]:
                errors.append(f"Not run because of that: {', '.join(skipped)}")
            break
        is_move = op.operation is OperationType.MOVE
        files[bucket].append(f"{op.file_path} -> {op.new_path}" if is_move else op.file_path)
        all_diffs.append(payload)
        if write:
            writes.append(write)
        notes.extend(op_notes)
        if lsp:
            lsp_blocks.append(lsp)
        if lint:
            lint_results[op.file_path] = lint
    # Each LSP block carries its own <diagnostics file="..."> header; joining keeps attribution.
    return PatchResult(
        success=not errors,
        error=("Apply phase failed (state may be inconsistent — run `git diff` to assess):\n"
               + _bullets(errors)) if errors else None,
        diff='\n'.join(all_diffs),
        files_modified=files["modified"], files_created=files["created"], files_deleted=files["deleted"],
        lint=lint_results or None, lsp_diagnostics="\n\n".join(lsp_blocks) or None, _writes=writes,
        note="\n".join(dict.fromkeys(notes)) or None)


def _write_file_accepts_pre_content(file_ops: Any) -> bool:
    """Whether ``file_ops.write_file`` accepts ``pre_content`` — read from the signature, not by
    catching TypeError around the call, so a TypeError raised *inside* it can't double-write."""
    try:
        params = inspect.signature(file_ops.write_file).parameters
    except (TypeError, ValueError):
        return False
    return "pre_content" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _apply_add(op: PatchOperation, file_ops: Any) -> ApplyResult:
    """Create a file from the hunks' '+' lines. Fails closed when the target already
    exists: validation confirmed the path was free (or freed by an earlier DELETE in
    this patch, which has already applied by now), so an existing file here is a
    validate/apply race — never clobber."""
    read_back = file_ops.read_file_raw(op.file_path)
    if not read_back.error:
        return _fail(f"{op.file_path}: file already exists — use Update File, not Add File")
    if not getattr(read_back, "not_found", False):
        # The read FAILED; it did not report an absent path. Treating that as "the path is free"
        # writes the Add payload over whatever is actually there.
        return _fail(f"{op.file_path}: could not confirm the path is free — {read_back.error}")
    content_lines = [line.content for hunk in op.hunks for line in hunk.lines if line.prefix == '+']
    result = file_ops.write_file(op.file_path, '\n'.join(content_lines))
    diff = f"--- /dev/null\n+++ b/{op.file_path}\n" + '\n'.join(f"+{line}" for line in content_lines)
    return _written(result, diff, op.file_path, "")


def _apply_delete(op: PatchOperation, file_ops: Any) -> ApplyResult:
    """Delete a file, producing a real unified diff of the removed content."""
    read_result = file_ops.read_file_raw(op.file_path)  # re-read guards validate/apply races
    too_large = getattr(read_result, "_too_large", False)  # exists, just past the read cap: no diff
    if read_result.error and not too_large:
        return _fail(f"Cannot delete {op.file_path}: file not found")
    result = file_ops.delete_file(op.file_path)
    diff = (None if too_large else _unified_diff(op.file_path, read_result.content, None)) \
        or f"# Deleted: {op.file_path}"
    return _fail(result.error) if result.error else ApplyResult(True, diff)


def _apply_move(op: PatchOperation, file_ops: Any) -> ApplyResult:
    """Move, re-checking the destination first: validation's answer is stale once earlier ops of
    this patch have applied, and ``mv`` replaces whatever is there."""
    dst = file_ops.read_file_raw(op.new_path)
    if not dst.error:
        return _fail(f"{op.new_path}: destination already exists — move would overwrite")
    if not getattr(dst, "not_found", False):
        return _fail(f"{op.new_path}: could not confirm the destination is free — {dst.error}")
    result = file_ops.move_file(op.file_path, op.new_path)
    return _fail(result.error) if result.error else ApplyResult(
        True, f"# Moved: {op.file_path} -> {op.new_path}")


def _insert_addition_only(new_content: str, hunk: Hunk, lines: list[str],
                          placed: dict[str, str]) -> tuple[Optional[str], Optional[str]]:
    """Place an addition-only hunk after its context hint (or at EOF). Returns (content, error).
    The added lines take the ending of the line they follow; nothing else changes. ``placed`` (one per
    Update) holds what each hint already got, so a later hunk under the same hint goes below it."""
    if hunk.context_hint:
        occurrences, ambiguous = _hint_ambiguity(
            new_content, hunk.context_hint, " — provide a more unique hint")
        if ambiguous:
            return None, f"Addition-only hunk: {ambiguous}"
        if occurrences == 1 and not hunk.at_eof:
            hint_at = new_content.find(hunk.context_hint)
            ending = _ending_of_line_at(new_content, hint_at) or '\n'
            end = new_content.find(ending, hint_at)
            end = len(new_content) if end == -1 else end
            anchor, block = new_content[new_content.rfind('\n', 0, hint_at) + 1:end], placed.get(hunk.context_hint, '')
            if not (new_content + ending).startswith(block + ending, end):
                block = ''  # edited since: only the anchor itself is certain
            added, at = ending + ending.join(lines), end + len(block)
            for hint, text in placed.items():  # an anchor inside added lines grows that block too
                placed[hint] = text.replace(anchor + block, anchor + block + added, 1)
            placed[hunk.context_hint] = block + added
            return new_content[:at] + added + new_content[at:], None
    # No hint / hint not found / closed by End of File — append at end.
    ending = _ending_of_line_at(new_content, len(new_content)) or '\n'
    separator = '' if not new_content or new_content.endswith('\n') else ending
    return new_content + separator + ending.join(lines) + ending, None


def _apply_update(op: PatchOperation, file_ops: Any) -> ApplyResult:
    """Apply each hunk via fuzzy replace, then write once."""
    from tools.builtin.files.fuzzy import boundary_note, fuzzy_find_and_replace, is_already_applied
    read_result = file_ops.read_file_raw(op.file_path)  # raw: no line numbers / truncation
    if read_result.error or read_result.content is None:
        return _fail(f"Cannot read file: {read_result.error or 'file content unavailable'}")
    current_content: str = read_result.content
    new_content: str = current_content
    notes: list[str] = []  # escape-drift corrections, appended by fuzzy_find_and_replace
    strategies: list[str] = []  # the fuzzy strategies that located the hunks
    placed: dict[str, str] = {}
    for hunk in op.hunks:
        search_lines, replace_lines = _split_hunk(hunk)
        if search_lines and search_lines == replace_lines:
            continue
        search_pattern, replacement = '\n'.join(search_lines), '\n'.join(replace_lines)
        if not search_lines:
            inserted, err = _insert_addition_only(new_content, hunk, replace_lines, placed)
            if err or inserted is None:
                return _fail(err or "Could not insert addition-only hunk")
            new_content = inserted
            continue
        new_content, count, strategy, error = fuzzy_find_and_replace(
            new_content, search_pattern, replacement, replace_all=False, correction_notes=notes,
            keep_line_endings=True, kept_lines=_kept_lines(hunk))
        if not (error and count == 0):
            if count > 0 and strategy is not None:
                strategies.append(strategy)
            continue
        # Retry inside a window around the context hint, if any.
        hint_pos = new_content.find(hunk.context_hint) if hunk.context_hint else -1
        if hint_pos != -1:
            window_start = max(0, hint_pos - 500)
            window_end = min(len(new_content), hint_pos + 2000)
            window_new, count, strategy, error = fuzzy_find_and_replace(
                new_content[window_start:window_end], search_pattern, replacement, replace_all=False,
                correction_notes=notes, keep_line_endings=True, kept_lines=_kept_lines(hunk))
            if count > 0:
                if strategy is not None:
                    strategies.append(strategy)
                new_content = new_content[:window_start] + window_new + new_content[window_end:]
                error = None
        if error:
            # Mirror validation's already-applied skip, else the two phases disagree and fail here.
            if is_already_applied(new_content, search_pattern, replacement, error):
                continue
            hint = _no_match_hint(error, search_pattern, new_content)
            return _fail(f"Could not apply hunk: {error}" + hint)
    # Pass pre_content to skip a redundant re-read inside write_file when supported.
    extra = {"pre_content": current_content} if _write_file_accepts_pre_content(file_ops) else {}
    write_result = file_ops.write_file(op.file_path, new_content, **extra)
    result = _written(write_result, _unified_diff(op.file_path, current_content, new_content),
                      op.file_path, getattr(read_result, "_content_sha256", None))
    if not result.ok:
        return result
    # A hunk found by a similarity strategy may have landed a line off; say so, per file.
    if note := boundary_note(strategies, "the hunk's", f" in {op.file_path}"):
        notes.append(note)
    return result._replace(notes=tuple(notes))


# operation -> (handler, verb for error text, files_* bucket)
_APPLY_DISPATCH: dict[OperationType, tuple[Callable[[PatchOperation, Any], ApplyResult], str, str]] = {
    OperationType.ADD: (_apply_add, "add", "created"),
    OperationType.DELETE: (_apply_delete, "delete", "deleted"),
    OperationType.MOVE: (_apply_move, "move", "modified"),
    OperationType.UPDATE: (_apply_update, "update", "modified"),
}
