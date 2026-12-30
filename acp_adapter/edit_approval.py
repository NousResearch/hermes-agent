"""Pre-execution ACP edit approval helpers.

Intentionally isolated from the generic tool registry: ACP binds an edit
approval requester in a ContextVar for the duration of one ACP agent run; CLI,
gateway, and other sessions leave it unset and therefore bypass this guard.
"""

from __future__ import annotations

import asyncio
import errno
import hashlib
import json
import logging
import os
import re
import tempfile
from contextvars import ContextVar, Token
from dataclasses import dataclass
from itertools import count
from pathlib import Path
from typing import Any, Callable, Iterable

from hermes_constants import get_real_home, get_subprocess_home
from tools.builtin.files.models import ReadResult, WriteResult
from tools.builtin.files.v4a import PATCH_SHAPE_ERROR, PatchShape, apply_v4a_operations, parse_v4a_patch, patch_shape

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


# One file on the card: (path, text now or None when absent, text after; "" once removed).
FileChange = tuple[str, "str | None", str]

EditApprovalRequester = Callable[[EditProposal], bool]

_EDIT_APPROVAL_REQUESTER: ContextVar[EditApprovalRequester | None] = ContextVar("ACP_EDIT_APPROVAL_REQUESTER", default=None)
# Task id of the call being approved: a subagent has its parent's requester but its own working folder.
_EDIT_TASK_ID: ContextVar[str] = ContextVar("ACP_EDIT_TASK_ID", default="default")
_PERMISSION_REQUEST_IDS = count(1)

SENSITIVE_AUTO_APPROVE_NAMES = {".env", ".env.local", ".env.production", "id_rsa", "id_ed25519"}
# Folders below the user's home whose files run at login or at the next shell or git command.
# Home-relative and lower case; a dotfile directly in the home counts without being listed.
SENSITIVE_AUTO_APPROVE_HOME_DIRS = (
    (".bashrc.d",), (".config", "autostart"), (".config", "systemd"), (".config", "environment.d"),
    (".config", "plasma-workspace", "env"), (".config", "fish"), (".local", "share", "fish", "vendor_conf.d"),
    (".config", "nushell"), (".config", "powershell"), (".config", "git"), (".local", "share", "systemd"),
    ("library", "launchagents"), ("documents", "powershell"), ("documents", "windowspowershell"),
)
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


def _required_path(arguments: dict[str, Any], task_id: str = "default") -> str:
    path = str(arguments.get("path") or "")
    if not path:
        raise ValueError("path required")
    from terminal_backends.workspace_paths import _resolve_path_for_task
    return str(_resolve_path_for_task(path, task_id))


def _proposal_for_write_file(arguments: dict[str, Any], local: bool) -> EditProposal:
    path = _required_path(arguments)
    content = arguments.get("content")
    if content is None:
        raise ValueError("content required")
    old_text = _read_text_if_exists(path) if local else None
    return EditProposal("write_file", path, old_text, str(content), dict(arguments))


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
    return EditProposal("patch", path, old_text, new_text, dict(arguments))


def _extract_v4a_patch_paths(patch_body: str) -> list[str]:
    paths = [m.group(1).strip() for m in _V4A_FILE_RE.finditer(patch_body)]
    for match in _V4A_MOVE_RE.finditer(patch_body):
        paths.extend(match.group(i).strip() for i in (1, 2))
    return [p for p in paths if p]


def _proposal_for_patch_v4a(arguments: dict[str, Any], local: bool) -> EditProposal:
    patch_body = arguments.get("patch")
    if not isinstance(patch_body, str) or not patch_body:
        raise ValueError("patch content required")
    paths = [_required_path({'path': path}) for path in _extract_v4a_patch_paths(patch_body)]
    if not paths:
        raise ValueError("no file paths found in V4A patch")
    single = len(paths) == 1
    # ACP only supports a single diff payload: surface the exact V4A patch as new_text so
    # patch-mode calls are permissioned and denied patches cannot mutate.
    return EditProposal(
        "patch", paths[0] if single else ", ".join(paths),
        _read_text_if_exists(paths[0]) if single and local else None, patch_body, dict(arguments),
        tuple(paths),
    )


# Most text the per-file diffs may add to an approval event, whose transport limits are a few MB for
# everything pending. A larger edit keeps the raw patch card.
_MAX_PREVIEW_BYTES = 256 * 1024


class _PreviewFiles:
    """The patch tool's file operations over memory: its own applier runs on this copy, so the card
    shows what the edit will do without touching disk. A file the card cannot show truthfully (a symlink,
    a binary, a large file) fails the preview, which leaves the exact patch text on the card."""

    def __init__(self, task_id: str) -> None:
        self._task_id = task_id
        self.before: dict[str, str | None] = {}
        self.after: dict[str, str | None] = {}

    def _expand_path(self, path: str) -> str:  # also keys the applier's own bookkeeping
        from terminal_backends.workspace_paths import _resolve_entry_for_task
        return str(_resolve_entry_for_task(path, self._task_id))

    def _load(self, path: str) -> str:
        entry = self._expand_path(path)
        if entry not in self.before:
            if os.path.islink(entry):
                raise OSError(f"symlink: {entry}")
            text = None
            if os.path.lexists(entry):
                if not os.path.isfile(entry) or os.path.getsize(entry) > _MAX_PREVIEW_BYTES:
                    raise OSError(f"not shown: {entry}")
                text = Path(entry).read_text(encoding="utf-8-sig")
                if "\0" in text:
                    raise OSError(f"binary: {entry}")
            self.before[entry] = self.after[entry] = text
        return entry

    def read_file_raw(self, path: str) -> ReadResult:
        try:
            text = self.after[self._load(path)]
        except (OSError, ValueError) as exc:  # ValueError: not UTF-8
            return ReadResult(error=str(exc))
        return ReadResult(error=f"File not found: {path}", not_found=True) if text is None else ReadResult(content=text)

    def write_file(self, path: str, content: str, pre_content: str | None = None) -> WriteResult:
        self.after[self._load(path)] = content
        return WriteResult()

    def delete_file(self, path: str) -> WriteResult:
        self.after[self._load(path)] = None
        return WriteResult()

    def move_file(self, src: str, dst: str) -> WriteResult:
        source, target = self._load(src), self._load(dst)
        self.after[target], self.after[source] = self.after[source], None
        return WriteResult()

    def entry_write_denied(self, path: str, verb: str) -> str | None:
        return None  # the card only shows the edit; the real one still meets the backend's refusal


def edit_changes(proposal: EditProposal) -> tuple[FileChange, ...]:
    """Every file a V4A patch will change, in first-touched order. Empty when the card's single payload
    says it all, or when the result cannot be shown (another backend, a patch that will not apply, see
    ``_PreviewFiles``): the card then keeps the exact patch text."""
    from agent.display import edit_runs_on_local_backend

    task_id = _EDIT_TASK_ID.get()
    if (proposal.tool_name != "patch" or patch_shape(proposal.arguments) is not PatchShape.V4A
            or not edit_runs_on_local_backend(proposal.arguments, task_id)):
        return ()
    operations, error = parse_v4a_patch(proposal.arguments["patch"])
    files = _PreviewFiles(task_id)
    if error or not operations or not apply_v4a_operations(operations, files).success:
        return ()

    changes = tuple((path, old, files.after[path] or "")
                    for path, old in files.before.items() if files.after[path] != old)
    return changes if len(json.dumps(changes)) <= _MAX_PREVIEW_BYTES else ()


def _touched_files(tool_name: str, arguments: dict[str, Any], task_id: str) -> dict[str, tuple]:
    """What is on disk now at every path this edit names, also one it rewrites with the same text or
    whose result the card cannot show. A link counts by where it points and by what it opens."""
    from agent.display import edit_runs_on_local_backend
    from terminal_backends.workspace_paths import _resolve_entry_for_task

    if not edit_runs_on_local_backend(arguments, task_id):
        return {}
    v4a = tool_name == "patch" and patch_shape(arguments) is PatchShape.V4A
    names = _extract_v4a_patch_paths(arguments["patch"]) if v4a else [str(arguments["path"])]
    return {entry: _on_disk(entry) for entry in (str(_resolve_entry_for_task(name, task_id)) for name in names)}


def _on_disk(entry: str) -> tuple:
    target = os.path.realpath(entry) if os.path.islink(entry) else None
    if not os.path.isfile(entry):
        return target, os.path.lexists(entry)
    try:
        with open(entry, "rb") as handle:
            return target, hashlib.file_digest(handle, "sha256").hexdigest()
    except OSError as exc:
        return target, type(exc).__name__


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


def _homes() -> set[str]:
    """The home of this process, of the OS account, and the one commands and file tools use as ``~``, each as
    written and resolved: a candidate path comes both ways."""
    homes = (os.path.expanduser("~"), get_real_home(), get_subprocess_home())
    return {spelling for home in homes if home for spelling in (home, os.path.realpath(home))}


def _is_home_startup_or_config_file(candidate: Path) -> bool:
    """Whether *candidate* is a dotfile directly in the user's home (``.zshenv``, ``.gitconfig``) or lies in one
    of the home folders above. Anchored to the home: the same names inside a project stay ordinary files."""
    parts = tuple(part.lower() for part in candidate.parts)
    for root in _homes():
        base = tuple(part.lower() for part in Path(root).parts)
        if parts[:len(base)] != base:
            continue
        rest = parts[len(base):]
        if len(rest) == 1 and rest[0].startswith("."):
            return True
        if any(rest[:len(folder)] == folder for folder in SENSITIVE_AUTO_APPROVE_HOME_DIRS):
            return True
    return False


def _path_is_sensitive(candidate: Path) -> bool:
    lowered = {part.lower() for part in candidate.parts}
    return (bool(lowered & {".git", ".ssh"}) or candidate.name.lower() in SENSITIVE_AUTO_APPROVE_NAMES
            or _is_home_startup_or_config_file(candidate))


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


def _names_on_the_way(path: Path) -> set[Path]:
    """Every path that names the file *path* opens, collected by following one link at a time.

    ``~/.config/fish`` linked into a dotfiles checkout still reads as that home folder, also when the way there
    leads through another link. As on the system, ``..`` leaves the folder reached so far, with all its names."""
    way: list[tuple[Path, set[Path]]] = []  # each folder the walk is in: its real path and all its names, that path included
    links = count(1)

    def walk(step: Path) -> None:
        if step.anchor or not way:  # realpath: "/" for "//", and this process's folder for a path without a root
            root = Path(os.path.realpath(step.anchor))
            way[:] = [(root, {root})]
        for part in step.relative_to(step.anchor).parts:
            if part == "..":
                del way[max(1, len(way) - 1):]
                continue
            real, names = way[-1][0] / part, {name / part for name in way[-1][1]}
            try:
                target = os.readlink(real)
            except (OSError, ValueError):  # not a link, or not on this computer; ValueError: a OneDrive placeholder on Windows
                way.append((real, names))
                continue
            # The system gives up after 40 links too. Links back to their own folder can double the names each time.
            if next(links) > 40 or len(names) > 1000:
                raise OSError(errno.ELOOP, os.strerror(errno.ELOOP), str(path))
            if os.name == "nt":
                target = target.replace("\\\\?\\UNC\\", "\\\\", 1).removeprefix("\\\\?\\")
            walk(Path(target))
            way[-1][1].update(names)

    walk(path)
    return way[-1][1]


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
    # A relative literal gets the folder the call itself writes from; this check can only add a prompt.
    literal = [Path(p).expanduser() for p in _literal_paths(proposal)]
    literal += [Path(home + p[1:]) for p in _literal_paths(proposal) if p.startswith("~/") for home in _homes()]
    # Resolved only for a relative one: on a remote backend finding the base can open its connection. A remote
    # "/srv/x" has no drive, so on Windows it is not "absolute"; a local one takes the drive of the base there.
    task_id = _EDIT_TASK_ID.get()
    from agent.display import edit_runs_on_local_backend
    local = edit_runs_on_local_backend(proposal.arguments, task_id)
    full = all(p.is_absolute() or (p.root and not local) for p in literal)
    base = Path() if full else Path(_required_path({"path": "."}, task_id))
    # On Windows the proposal's paths still have their links, and "/c/x" is already "C:\x" as the file tools open it.
    walked = [*(base / p for p in literal), *(Path(p).expanduser() for p in paths)]
    try:
        if any(_path_is_sensitive(name) for name in (*literal, *(n for p in walked for n in _names_on_the_way(p)))):
            return False
    except OSError:  # links that never end, or too many names to check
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


def _other_profile_refusal(tool_name: str, arguments: dict[str, Any], task_id: str) -> str | None:
    """The file tool's own refusal for a target that ``file_tools.allow_cross_profile`` closes to this profile. It
    comes before the proposal, which reads the target and shows it to the client."""
    if tool_name not in ("write_file", "patch"):
        return None
    from agent.display import edit_runs_on_local_backend
    if not edit_runs_on_local_backend(arguments, task_id):
        return None
    try:
        from tools.builtin.files.profile_scope import ProfileScope, other_profile_refusal
    except ImportError:  # an editor process from before an update, whose loaded file tools have no such setting
        return None
    v4a = tool_name == "patch" and patch_shape(arguments) is PatchShape.V4A
    targets = [str(arguments.get("path") or "")]
    if v4a:  # as the proposal reads the headers, and as the parser behind the per-file diffs does
        targets += _extract_v4a_patch_paths(arguments["patch"])
        targets += [path or "" for op in parse_v4a_patch(arguments["patch"])[0] for path in (op.file_path, op.new_path)]
    scope = ProfileScope(task_id)
    for target in filter(None, targets):
        # The proposal resolves by the default task, which may stand in another folder than the call's own.
        shown = os.path.realpath(_required_path({"path": target}))
        if refusal := other_profile_refusal(target, task_id) or scope.refusal(shown):
            return refusal
    return None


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
        if refusal := _other_profile_refusal(tool_name, arguments, task_id):
            return _denied(refusal)
        proposal = build_edit_proposal(tool_name, arguments, task_id)
        touched = _touched_files(tool_name, arguments, task_id) if proposal is not None else {}
    except Exception as exc:
        logger.warning("Could not build ACP edit approval proposal for %s: %s", tool_name, exc)
        return _denied(f"Edit approval denied: could not prepare diff ({exc})")
    if proposal is None:
        return None
    task = _EDIT_TASK_ID.set(task_id)
    try:
        approved = bool(requester(proposal))
    except Exception as exc:
        logger.warning("ACP edit approval requester failed: %s", exc)
        approved = False
    finally:
        _EDIT_TASK_ID.reset(task)
    if not approved:
        return _denied("Edit approval denied by ACP client; file was not modified.")
    # Names are resolved anew: a folder link may point elsewhere by now.
    now = _touched_files(tool_name, arguments, task_id) if touched else touched
    if changed := next((path for path, state in touched.items() if now.get(path) != state), None):
        return _denied(f"Edit approval no longer applies: {changed} changed while the approval was open. "
                       "Nothing was modified. Read the file again and propose the edit anew.")
    return None


def build_acp_edit_tool_call(proposal: EditProposal, changes: Iterable[FileChange] = ()):
    """Build the ToolCallUpdate payload for ACP request_permission: one diff per entry of *changes*, or
    the proposal's own single payload."""
    import acp
    from agent.redact import redact_approval_display

    # The title is display text; the diff keeps the raw path the client opens.
    return acp.update_tool_call(
        f"edit-approval-{next(_PERMISSION_REQUEST_IDS)}", title=f"Approve edit: {redact_approval_display(proposal.path)}",
        kind="edit",
        status="pending",
        content=[acp.tool_diff_content(path=path, old_text=old, new_text=new)
                 for path, old, new in changes or ((proposal.path, proposal.old_text, proposal.new_text),)],
        raw_input={"tool": proposal.tool_name, "arguments": proposal.arguments},
    )


def make_acp_edit_approval_requester(
    request_permission_fn: Callable, loop: asyncio.AbstractEventLoop, session_id: str,
    timeout: float | None = None, auto_approve_getter: Callable[[], tuple[str, str | None]] | None = None,
    send_update: Callable[[object], None] | None = None,
) -> EditApprovalRequester:
    """Return a sync requester that bridges edit proposals to ACP permissions.

    Nothing in this release calls it. Editor processes started on v0.21.6, v0.21.7, v0.22.0 or v0.22.2
    outlive ``hermes update`` and import it from this file on their first turn. When the import fails they
    bind no requester and run every edit without asking. Keep it, name and parameters, while
    ``hermes_agent/compat/required_names.py`` supports those releases."""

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
