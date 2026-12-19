"""Pre-execution ACP edit approval helpers.

Intentionally isolated from the generic tool registry: ACP binds an edit
approval requester in a ContextVar for the duration of one ACP agent run; CLI,
gateway, and other sessions leave it unset and therefore bypass this guard.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import tempfile
from contextvars import ContextVar, Token
from dataclasses import dataclass
from itertools import count
from pathlib import Path
from typing import Any, Callable

from tools.builtin.files.models import ReadResult, WriteResult
from tools.builtin.files.v4a import PATCH_SHAPE_ERROR, PatchShape, apply_v4a_operations, parse_v4a_patch, patch_shape

logger = logging.getLogger(__name__)

# One file's prospective change: (path, text now or None when absent, text after; "" once removed).
FileChange = tuple[str, "str | None", str]


@dataclass(frozen=True)
class EditProposal:
    """A proposed edit that can be shown to an ACP client."""

    tool_name: str
    path: str
    old_text: str | None
    new_text: str
    arguments: dict[str, Any]
    # Every file the edit will actually touch. ``path`` may be a comma-joined
    # display string for multi-file V4A patches; ``paths`` is the authoritative
    # set for auto-approve checks. Empty means "``path`` alone".
    paths: tuple[str, ...] = ()
    # What each file on this host holds now and will hold after the edit, computed without
    # writing. Empty when it could not be computed (another backend, a patch that will not
    # apply): the client then sees ``old_text``/``new_text``, for V4A the exact raw patch.
    changes: tuple[FileChange, ...] = ()


EditApprovalRequester = Callable[[EditProposal], bool]

_EDIT_APPROVAL_REQUESTER: ContextVar[EditApprovalRequester | None] = ContextVar("ACP_EDIT_APPROVAL_REQUESTER", default=None)
_PERMISSION_REQUEST_IDS = count(1)

SENSITIVE_AUTO_APPROVE_NAMES = {".env", ".env.local", ".env.production", "id_rsa", "id_ed25519"}
AUTO_APPROVE_ASK = "ask"
AUTO_APPROVE_WORKSPACE = "workspace_session"
AUTO_APPROVE_SESSION = "session"

# ``\s*`` after the stars as in tools/builtin/files/v4a.py: a header the parser applies must not escape approval.
_V4A_FILE_RE = re.compile(r'^\*\*\*\s*(?:Update|Add|Delete)\s+File:\s*(.+)$', re.MULTILINE)
_V4A_MOVE_RE = re.compile(r'^\*\*\*\s*Move\s+File:\s*(.+?)\s*->\s*(.+)$', re.MULTILINE)


def set_edit_approval_requester(requester: EditApprovalRequester | None) -> Token:
    """Bind an ACP edit approval requester for the current context."""
    return _EDIT_APPROVAL_REQUESTER.set(requester)


def reset_edit_approval_requester(token: Token) -> None:
    """Restore a previous edit approval requester binding."""
    _EDIT_APPROVAL_REQUESTER.reset(token)


def _read_text_if_exists(path: str) -> str | None:
    p = Path(path).expanduser()
    if p.is_file():
        return p.read_text(encoding="utf-8-sig", errors="replace")
    if p.exists():
        raise OSError(f"Cannot edit non-file path: {path}")
    return None


def _required_path(arguments: dict[str, Any]) -> str:
    path = str(arguments.get("path") or "")
    if not path:
        raise ValueError("path required")
    from terminal_backends.workspace_paths import _resolve_path_for_task
    return str(_resolve_path_for_task(path))


def _proposal_for_write_file(arguments: dict[str, Any], local: bool) -> EditProposal:
    path = _required_path(arguments)
    content = arguments.get("content")
    if content is None:
        raise ValueError("content required")
    if not local:
        return EditProposal("write_file", path, None, str(content), dict(arguments))
    old_text = _read_text_if_exists(path)
    return EditProposal("write_file", path, old_text, str(content), dict(arguments),
                        changes=((path, old_text, str(content)),))


def _proposal_for_patch_replace(arguments: dict[str, Any], local: bool) -> EditProposal:
    path = _required_path(arguments)
    old_string, new_string = arguments.get("old_string"), arguments.get("new_string")
    if old_string is None or new_string is None:
        raise ValueError("old_string and new_string required")
    if not local:  # the file lives on another backend: show the requested replacement only
        return EditProposal("patch", path, str(old_string), str(new_string), dict(arguments))
    old_text = _read_text_if_exists(path)
    if old_text is None:
        raise ValueError(f"Failed to read file: {path}")

    from tools.builtin.files.fuzzy import fuzzy_find_and_replace

    new_text, match_count, _strategy, error = fuzzy_find_and_replace(
        old_text, str(old_string), str(new_string), bool(arguments.get("replace_all", False)))
    if error or match_count == 0:
        raise ValueError(error or f"Could not find match for old_string in {path}")
    return EditProposal("patch", path, old_text, new_text, dict(arguments), changes=((path, old_text, new_text),))


def _extract_v4a_patch_paths(patch_body: str) -> list[str]:
    paths = [m.group(1).strip() for m in _V4A_FILE_RE.finditer(patch_body)]
    for match in _V4A_MOVE_RE.finditer(patch_body):
        paths.extend(match.group(i).strip() for i in (1, 2))
    return [p for p in paths if p]


class _PreviewFiles:
    """The patch tool's file operations over memory: each file is read from this host once,
    and writes, deletes and moves change only the copy. Running the patch tool's own applier
    on it gives every file's result without touching disk, so the preview cannot drift from
    what the edit does."""

    def __init__(self) -> None:
        self.before: dict[str, str | None] = {}
        self.after: dict[str, str | None] = {}

    def _expand_path(self, path: str) -> str:  # also keys the applier's alias overlay
        return _required_path({"path": path})

    def _key(self, path: str) -> str:
        key = self._expand_path(path)
        if key not in self.before:
            self.before[key] = self.after[key] = _read_text_if_exists(key)
        return key

    def read_file_raw(self, path: str) -> ReadResult:
        try:
            text = self.after[self._key(path)]
        except OSError as exc:  # a directory or unreadable path: not "absent"
            return ReadResult(error=str(exc))
        return ReadResult(error=f"File not found: {path}", not_found=True) if text is None else ReadResult(content=text)

    def write_file(self, path: str, content: str, pre_content: str | None = None) -> WriteResult:
        self.after[self._key(path)] = content
        return WriteResult()

    def delete_file(self, path: str) -> WriteResult:
        self.after[self._key(path)] = None
        return WriteResult()

    def move_file(self, src: str, dst: str) -> WriteResult:
        source, target = self._key(src), self._key(dst)
        self.after[target], self.after[source] = self.after[source], None
        return WriteResult()

    def entry_write_denied(self, path: str, verb: str) -> str | None:
        return None  # the preview only draws the card; the real edit still meets the backend's refusal


def _v4a_changes(patch_body: str) -> tuple[FileChange, ...]:
    """Every file *patch_body* changes, in first-touched order; empty when it will not apply."""
    operations, error = parse_v4a_patch(patch_body)
    files = _PreviewFiles()
    if error or not operations or not apply_v4a_operations(operations, files).success:
        return ()
    return tuple((path, old, files.after[path] or "")
                 for path, old in files.before.items() if files.after[path] != old)


def _proposal_for_patch_v4a(arguments: dict[str, Any], local: bool) -> EditProposal:
    patch_body = arguments.get("patch")
    if not isinstance(patch_body, str) or not patch_body:
        raise ValueError("patch content required")
    paths = [_required_path({'path': path}) for path in _extract_v4a_patch_paths(patch_body)]
    if not paths:
        raise ValueError("no file paths found in V4A patch")
    changes = _v4a_changes(patch_body) if local else ()
    if len(changes) == 1 and len(paths) == 1:
        return EditProposal("patch", paths[0], changes[0][1], changes[0][2], dict(arguments), tuple(paths), changes)
    # Several files, or no computed result: the single-payload fields keep the exact V4A patch.
    single = len(paths) == 1
    return EditProposal(
        "patch", paths[0] if single else ", ".join(paths),
        _read_text_if_exists(paths[0]) if single and local else None, patch_body,
        dict(arguments), tuple(paths), changes,
    )


# (tool_name, patch shape or None) -> proposal builder.
_PROPOSAL_BUILDERS = {
    ("write_file", None): _proposal_for_write_file, ("patch", PatchShape.REPLACE): _proposal_for_patch_replace,
    ("patch", PatchShape.V4A): _proposal_for_patch_v4a,
}


def build_edit_proposal(tool_name: str, arguments: dict[str, Any], task_id: str = "default") -> EditProposal | None:
    """Return an edit proposal for supported file mutation calls.

    *task_id* is the key the call's terminal backend resolves by. Unless that backend is
    positively this host's local one, the proposal carries no host file content. Paths
    resolve as before, so Accept-Edits matching does not depend on *task_id*."""
    shape = None
    if tool_name == "patch" and (shape := patch_shape(arguments)) is None:
        raise ValueError(PATCH_SHAPE_ERROR)
    builder = _PROPOSAL_BUILDERS.get((tool_name, shape))
    if builder is None:
        return None
    from agent.display import edit_runs_on_local_backend
    return builder(arguments, edit_runs_on_local_backend(arguments, task_id))


def _path_is_sensitive(candidate: Path) -> bool:
    lowered = {part.lower() for part in candidate.parts}
    return bool(lowered & {".git", ".ssh"}) or candidate.name.lower() in SENSITIVE_AUTO_APPROVE_NAMES


def _is_sensitive_auto_approve_path(path: str) -> bool:
    """Whether *path* as written OR its symlink-resolved target is sensitive.

    The literal name alone lets ``notes.txt -> ~/.ssh/authorized_keys`` (or a
    symlinked parent dir) through; the target alone loses a literal ``.git``
    component whose link points at an innocuously named directory. Unresolvable
    paths fail closed: they ask."""
    expanded = Path(path).expanduser()
    if _path_is_sensitive(expanded):
        return True
    try:
        return _path_is_sensitive(expanded.resolve(strict=False))
    except (OSError, RuntimeError):
        return True


def _literal_paths(proposal: EditProposal) -> tuple[str, ...]:
    """Target paths exactly as the model wrote them.

    ``path`` is always included and V4A targets only for a V4A call (``patch_shape``, the
    handler's own reading), so a stray ``patch`` string cannot shadow the real ``path``."""
    args = proposal.arguments
    literal = [str(args["path"])] if args.get("path") else []
    if proposal.tool_name == "patch" and patch_shape(args) is PatchShape.V4A:
        literal.extend(_extract_v4a_patch_paths(args["patch"]))
    return tuple(literal)


def should_auto_approve_edit(proposal: EditProposal, policy: str, cwd: str | None = None) -> bool:
    """Return whether an ACP edit proposal may bypass the prompt for this session.

    Session-scoped and conservative: sensitive paths still ask under autonomous policies."""
    policy = str(policy or AUTO_APPROVE_ASK).strip()
    # Multi-file V4A proposals join paths into one display string; the checks
    # must run per real target or a sensitive/escaped file hides in the join.
    paths = proposal.paths or (proposal.path,)
    if policy == AUTO_APPROVE_ASK or any(_is_sensitive_auto_approve_path(p) for p in paths):
        return False
    # Builders canonicalize the target (symlinks followed), so a literal ``.git``
    # link to an innocuously named directory survives only in the raw arguments.
    # Lexical only: a relative literal has no trustworthy base here.
    if any(_path_is_sensitive(Path(p).expanduser()) for p in _literal_paths(proposal)):
        return False
    resolved = [Path(p).expanduser().resolve(strict=False) for p in paths]
    if policy == AUTO_APPROVE_SESSION:
        return True
    if policy == AUTO_APPROVE_WORKSPACE:
        # tempfile.gettempdir() is the real temp root on every platform
        # (``/private/tmp`` on macOS since resolve() follows the symlink).
        tmp = Path(tempfile.gettempdir()).resolve(strict=False)
        ws = Path(cwd).expanduser().resolve(strict=False) if cwd else None
        return all(
            path.is_relative_to(tmp) or (ws is not None and path.is_relative_to(ws))
            for path in resolved)
    return False


def _denied(message: str) -> str:
    return json.dumps({"error": message}, ensure_ascii=False)


def maybe_require_edit_approval(tool_name: str, arguments: dict[str, Any], task_id: str = "default") -> str | None:
    """Run ACP edit approval if bound.

    Returns a JSON tool-error string when the edit must be blocked, otherwise
    ``None`` so dispatch can continue.  Requester exceptions deny by default."""
    requester = _EDIT_APPROVAL_REQUESTER.get()
    if requester is None:
        return None
    try:
        proposal = build_edit_proposal(tool_name, arguments, task_id)
    except Exception as exc:
        logger.warning("Could not build ACP edit approval proposal for %s: %s", tool_name, exc)
        return _denied(f"Edit approval denied: could not prepare diff ({exc})")
    if proposal is None:
        return None
    try:
        approved = bool(requester(proposal))
    except Exception as exc:
        logger.warning("ACP edit approval requester failed: %s", exc)
        approved = False
    if not approved:
        return _denied("Edit approval denied by ACP client; file was not modified.")
    if changed := _changed_since_preview(proposal):
        return _denied(f"Edit approval invalidated: {changed} changed after the preview was approved; "
                       "no file was modified. Read it again and propose the edit anew.")
    return None


def _changed_since_preview(proposal: EditProposal) -> str | None:
    """The first previewed file whose text is no longer what the approved preview showed."""
    for path, old_text, _new_text in proposal.changes:
        try:
            if _read_text_if_exists(path) != old_text:
                return path
        except OSError:
            return path
    return None


def edit_diff_contents(proposal: EditProposal) -> list:
    """One ACP diff per file the edit changes, or the single legacy payload when unknown."""
    import acp

    # The diff keeps the raw path the client opens.
    changes = proposal.changes or ((proposal.path, proposal.old_text, proposal.new_text),)
    return [acp.tool_diff_content(path=path, old_text=old, new_text=new) for path, old, new in changes]


def build_acp_edit_tool_call(proposal: EditProposal):
    """Build the ToolCallUpdate payload for ACP request_permission."""
    import acp
    from agent.redact import redact_approval_display

    return acp.update_tool_call(
        f"edit-approval-{next(_PERMISSION_REQUEST_IDS)}", title=f"Approve edit: {redact_approval_display(proposal.path)}",
        kind="edit",
        status="pending",
        content=edit_diff_contents(proposal),
        raw_input={"tool": proposal.tool_name, "arguments": proposal.arguments},
    )


def make_acp_edit_approval_requester(
    request_permission_fn: Callable, loop: asyncio.AbstractEventLoop, session_id: str,
    timeout: float | None = None, auto_approve_getter: Callable[[], tuple[str, str | None]] | None = None,
    send_update: Callable[[object], None] | None = None,
) -> EditApprovalRequester:
    """Return a sync requester that bridges edit proposals to ACP permissions."""

    def _requester(proposal: EditProposal) -> bool:
        from acp.schema import PermissionOption
        from acp_adapter.permissions import await_permission, resolve_permission_timeout

        if auto_approve_getter is not None:
            try:
                policy, cwd = auto_approve_getter()
                if should_auto_approve_edit(proposal, policy, cwd):
                    logger.info("Auto-approved ACP edit under policy %s: %s", policy, proposal.path)
                    return True
            except Exception:
                logger.debug("ACP edit auto-approval policy check failed", exc_info=True)

        response, _timed_out = await_permission(
            request_permission_fn, loop, session_id, tool_call=build_acp_edit_tool_call(proposal),
            options=[PermissionOption(option_id="allow_once", kind="allow_once", name="Allow edit"),
                     PermissionOption(option_id="deny", kind="reject_once", name="Deny")],
            timeout=resolve_permission_timeout(timeout), what="Edit approval request", send_update=send_update,
        )
        outcome = getattr(response, "outcome", None)
        return getattr(outcome, "outcome", None) == "selected" and getattr(outcome, "option_id", None) == "allow_once"

    return _requester
