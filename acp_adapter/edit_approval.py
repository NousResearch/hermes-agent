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

from tools.file_operations_common import ReadResult, WriteResult
from tools.patch_parser import PATCH_SHAPE_ERROR, PatchShape, patch_shape

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EditProposal:
    """A proposed single-file edit that can be shown to an ACP client."""

    tool_name: str
    path: str
    old_text: str | None
    new_text: str
    arguments: dict[str, Any]
    # Every file the edit will actually touch. ``path`` may be a comma-joined
    # display string for multi-file V4A patches; ``paths`` is the authoritative
    # set for auto-approve checks. Empty means "``path`` alone".
    paths: tuple[str, ...] = ()


EditApprovalRequester = Callable[[EditProposal], bool]

_EDIT_APPROVAL_REQUESTER: ContextVar[EditApprovalRequester | None] = ContextVar("ACP_EDIT_APPROVAL_REQUESTER", default=None)
_PERMISSION_REQUEST_IDS = count(1)

SENSITIVE_AUTO_APPROVE_NAMES = {".env", ".env.local", ".env.production", "id_rsa", "id_ed25519"}
AUTO_APPROVE_ASK = "ask"
AUTO_APPROVE_WORKSPACE = "workspace_session"
AUTO_APPROVE_SESSION = "session"

# ``\s*`` after the stars as in tools/patch_parser.py: a header the parser applies must not escape approval.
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


def _proposal_for_write_file(arguments: dict[str, Any]) -> EditProposal:
    path = _required_path(arguments)
    content = arguments.get("content")
    if content is None:
        raise ValueError("content required")
    return EditProposal("write_file", path, _read_text_if_exists(path), str(content), dict(arguments))


def _proposal_for_patch_replace(arguments: dict[str, Any]) -> EditProposal:
    path = _required_path(arguments)
    old_string, new_string = arguments.get("old_string"), arguments.get("new_string")
    if old_string is None or new_string is None:
        raise ValueError("old_string and new_string required")
    old_text = _read_text_if_exists(path)
    if old_text is None:
        raise ValueError(f"Failed to read file: {path}")

    from tools.fuzzy_match import fuzzy_find_and_replace

    new_text, match_count, _strategy, error = fuzzy_find_and_replace(
        old_text, str(old_string), str(new_string), bool(arguments.get("replace_all", False)))
    if error or match_count == 0:
        raise ValueError(error or f"Could not find match for old_string in {path}")
    return EditProposal("patch", path, old_text, new_text, dict(arguments))


def _extract_v4a_patch_paths(patch_body: str) -> list[str]:
    paths = [m.group(1).strip() for m in _V4A_FILE_RE.finditer(patch_body)]
    for match in _V4A_MOVE_RE.finditer(patch_body):
        paths.extend(match.group(i).strip() for i in (1, 2))
    return [p for p in paths if p]


class _InMemoryFile:
    """The one file of a single-file V4A patch, for ``apply_v4a_operations`` to patch in memory.

    Reads serve the file's current text; writes and deletes change only ``text``. The preview
    therefore comes from the patch tool's own applier and cannot drift from what the edit does."""

    def __init__(self, text: str | None):
        self.text = text

    def read_file_raw(self, path: str) -> ReadResult:
        if self.text is None:
            return ReadResult(error=f"File not found: {path}", not_found=True)
        return ReadResult(content=self.text)

    def write_file(self, path: str, content: str, pre_content: str | None = None) -> WriteResult:
        self.text = content
        return WriteResult()

    def entry_write_denied(self, path: str, verb: str) -> str | None:
        # The preview only draws the card; the real edit still meets the backend's refusal.
        return None

    def delete_file(self, path: str) -> WriteResult:
        self.text = None
        return WriteResult()


def _v4a_new_text(patch_body: str, old_text: str | None) -> str:
    """The file's text after the single-file *patch_body* ("" after a Delete File).

    A patch that would not apply keeps the raw patch as the new text, so the prompt still shows
    exactly what the model sent; the tool then rejects the patch without modifying anything."""
    from tools.patch_parser import apply_v4a_operations, parse_v4a_patch
    operations, error = parse_v4a_patch(patch_body)
    if error or len(operations) != 1:
        return patch_body
    target = _InMemoryFile(old_text)
    if not apply_v4a_operations(operations, target).success:
        return patch_body
    return target.text or ""


def _proposal_for_patch_v4a(arguments: dict[str, Any]) -> EditProposal:
    patch_body = arguments.get("patch")
    if not isinstance(patch_body, str) or not patch_body:
        raise ValueError("patch content required")
    paths = [_required_path({'path': path}) for path in _extract_v4a_patch_paths(patch_body)]
    if not paths:
        raise ValueError("no file paths found in V4A patch")
    if len(paths) > 1:
        # ACP carries one diff per permission request: a multi-file patch is shown as the exact
        # V4A text so it is still permissioned and a denied patch cannot mutate.
        return EditProposal("patch", ", ".join(paths), None, patch_body, dict(arguments), tuple(paths))
    old_text = _read_text_if_exists(paths[0])
    return EditProposal(
        "patch", paths[0], old_text, _v4a_new_text(patch_body, old_text), dict(arguments), tuple(paths))


# (tool_name, patch shape or None) -> proposal builder.
_PROPOSAL_BUILDERS = {
    ("write_file", None): _proposal_for_write_file, ("patch", PatchShape.REPLACE): _proposal_for_patch_replace,
    ("patch", PatchShape.V4A): _proposal_for_patch_v4a,
}


def build_edit_proposal(tool_name: str, arguments: dict[str, Any]) -> EditProposal | None:
    """Return an edit proposal for supported file mutation calls."""
    shape = None
    if tool_name == "patch" and (shape := patch_shape(arguments)) is None:
        raise ValueError(PATCH_SHAPE_ERROR)
    builder = _PROPOSAL_BUILDERS.get((tool_name, shape))
    return builder(arguments) if builder else None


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


def maybe_require_edit_approval(tool_name: str, arguments: dict[str, Any]) -> str | None:
    """Run ACP edit approval if bound.

    Returns a JSON tool-error string when the edit must be blocked, otherwise
    ``None`` so dispatch can continue.  Requester exceptions deny by default."""
    requester = _EDIT_APPROVAL_REQUESTER.get()
    if requester is None:
        return None
    try:
        proposal = build_edit_proposal(tool_name, arguments)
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
    return None if approved else _denied("Edit approval denied by ACP client; file was not modified.")


def build_acp_edit_tool_call(proposal: EditProposal):
    """Build the ToolCallUpdate payload for ACP request_permission."""
    import acp
    from agent.redact import redact_approval_display

    # The title is display text; the diff keeps the raw path the client opens.
    return acp.update_tool_call(
        f"edit-approval-{next(_PERMISSION_REQUEST_IDS)}", title=f"Approve edit: {redact_approval_display(proposal.path)}",
        kind="edit",
        status="pending",
        content=[acp.tool_diff_content(path=proposal.path, old_text=proposal.old_text, new_text=proposal.new_text)],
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
