"""Pre-dispatch approval for every tool call (``approvals.scope: all``), approval tools, and the
resolution of plugin ``pre_tool_call`` directives.

The verdict is composed with the user's ``approvals.tools`` policy in one place,
:func:`approval.tool_policy.tool_policy_block`, which both dispatch funnels enforce on the final
arguments (the agent loop's ``_dispatch_authorized_once``, and the innermost ``tools.calls`` dispatch
for execute_code, connector batches and the MCP bridge). A deny rule refuses before any card; then
:func:`decide_after_policy` puts at most one card: an ask rule's (the policy's exact-args grant), or
with no rule the full-scope gate's. The gate sees reads, writes, searches and meta tools alike,
always under the real tool name (``tool_call`` is unwrapped before dispatch).

A session grant is bound to a tool and a scope: file tools to the task workspace or the exact
out-of-workspace paths, ``terminal`` to one exact command in one working directory, everything
else to the tool. A terminal command the dangerous-command guard flags is left to that guard (one
prompt, with its transport and once-only rules); the gate asks for every other command.
Unattended contexts (-q / -z, cron, unattended platforms) keep the pattern-only behaviour; only a
present human is asked. A delegated child inherits the parent's approval context, so its calls
reach the same human (gateway) or the subagent callback (``delegation.subagent_auto_approve``).

Every decision is recorded: logged, and kept on the tool message's ``display_metadata`` as
``approval`` (see :func:`approval.decision_records.pop_record`), so the transcript shows who allowed or refused the call and
how (once, session grant, ...) without the model reading it.
"""

from contextlib import contextmanager
import copy
from dataclasses import dataclass, replace
import hashlib
import json
import logging
import os
from pathlib import Path, PurePosixPath
from shlex import quote
import threading
from typing import Any, Callable, Iterator, Optional

from agent.delegation_context import is_delegated_child_context
from agent.i18n import t
from agent.redact import redact_sensitive_text
from agent.subagents.config import _subagent_auto_approve
from approval import gate as approval
from approval import context as approval_context
from approval.context import (
    _should_fall_through_to_cli_approval, approval_owner, get_current_session_key,
    reset_current_observability_context, set_current_observability_context,
)
from approval.decision_records import record_decision as _record_decision
from terminal_backends import workspace_paths
from hermes_cli.plugins import _resolve_block_from_details
from tools.approval_gate import decisions as approval_decisions
from tools.approval_gate.preview import forget_plan
from tools.arg_coercion import coerce_tool_args
from tools.builtin.files.v4a import PatchShape, patch_shape
from tools.registry import _kwargs_accepted_by, registry
from tools.terminal_tool import _docker_has_host_access, _get_env_config, get_session_cwd

logger = logging.getLogger(__name__)

# Pure catalog reads / UI with no side effect. ``tool_call`` reaches the gate only when the
# executor kept the wrapper (connector batches, unresolvable calls); each entry is gated on
# its own dispatch.
_EXEMPT_TOOLS = frozenset({"tool_search", "tool_describe", "tool_call", "todo_list", "clarify"})

_PREVIEW_CHARS = 300

# ``ask(shown) -> (block_message, gate_result)``: the ``approvals.tools`` ask card, showing ``shown``
# (``None``: the policy's redacted arguments) and granting only these exact arguments.
PolicyAsk = Callable[[Optional[str]], tuple[Optional[str], dict]]


class _PolicyAskFailed(Exception):
    """The policy's own ask card raised: :func:`decide_after_policy` hands the error back to the policy,
    which reports it as a policy that could not be evaluated."""

    def __init__(self, error: Exception):
        super().__init__(error)
        self.error = error


@dataclass(frozen=True)
class _Scope:
    key: str           # allowlist grain, stored as ``tool_scope:<key>``
    target: str        # what the prompt shows
    grant: str         # what "allow for this session / always" covers
    preview: Optional[Callable[[], str]] = None  # replaces ``target``; built only when a human is asked

    def shown(self) -> str:
        if self.preview is None:
            return self.target
        try:
            return self.preview() or self.target
        except Exception:  # health: allow BLE001 -- best-effort preview; the prompt falls back to the paths
            logger.debug("approval preview failed for %s", self.target, exc_info=True)
            return self.target


def _backend_readlink(paths: list[str], task_id: str) -> list[str]:
    """``readlink -f`` for each path on the active SSH / container backend, where the file tools
    write (``_atomic_write`` follows a link there); ``""`` for a path it cannot resolve."""
    from tools.builtin.files.tool import _get_file_ops  # health: allow PLC0415 -- tools.builtin.files.tool imports this package, so a top-level import is a cycle
    script = "; ".join(f"readlink -f {quote(path)} 2>/dev/null || realpath {quote(path)} 2>/dev/null || echo"
                       for path in paths)
    try:
        result = _get_file_ops(task_id)._exec(script)
    except Exception:  # health: allow BLE001 -- an unreachable backend leaves every path unresolved (stricter grant)
        logger.debug("backend path resolution failed for the approval gate", exc_info=True)
        return [""] * len(paths)
    lines = result.stdout.splitlines() if result.exit_code == 0 and not result.cwd_error else []
    return [line.strip() for line in lines] if len(lines) == len(paths) else [""] * len(paths)


def _real_paths(paths: list, task_id: str) -> list:
    """Each path with symlinks resolved where the tool will act: ``realpath`` on host paths,
    ``readlink -f`` through the backend for the ``PurePosixPath`` of an SSH / container backend.
    ``None`` for a path that is ``None`` or cannot be resolved, so a link can never widen a grant."""
    real: list = [Path(os.path.realpath(path)) if isinstance(path, Path) else None for path in paths]
    remote = [i for i, path in enumerate(paths) if path is not None and not isinstance(path, Path)]
    if remote:
        for i, resolved in zip(remote, _backend_readlink([str(paths[i]) for i in remote], task_id)):
            real[i] = PurePosixPath(resolved) if resolved.startswith("/") else None
    return real


def _split_workspace(paths: list[str], task_id: str) -> tuple[str, list[str]]:
    """``(workspace_root, outside_paths)``; an unresolvable path counts as outside."""
    try:
        root = workspace_paths._resolve_base_dir(task_id)
    except Exception:  # health: allow BLE001 -- unknown root: every path is scoped on its own
        logger.debug("workspace root unresolvable for task %s", task_id, exc_info=True)
        root = None
    targets: list = []
    for raw in paths:
        try:
            targets.append(workspace_paths._resolve_path_for_task(raw, task_id))
        except Exception:  # health: allow BLE001 -- fall back to the raw path (stricter grant)
            logger.debug("path unresolvable for the approval gate: %s", raw, exc_info=True)
            targets.append(None)
    root, *real = _real_paths([root, *targets], task_id)
    outside: list[str] = []
    for raw, target, resolved in zip(paths, targets, real):
        if resolved is None:
            outside.append(raw if target is None else str(target))
        elif root is None or not (resolved == root or root in resolved.parents):
            outside.append(str(resolved))
    return ("" if root is None else str(root)), sorted(set(outside))


def _path_scope(tool_name: str, paths: list[str], task_id: str, preview=None) -> _Scope:
    root, outside = _split_workspace(paths, task_id)
    target = f"{tool_name} {', '.join(paths)}"
    if not outside:
        return _Scope(f"{tool_name}@ws:{root}", target, f"{tool_name} calls inside the workspace {root}",
                      preview=preview)
    return _Scope(f"{tool_name}@path:{'|'.join(outside)}", target,
                  f"{tool_name} calls on {', '.join(outside)} only", preview=preview)


def _patch_paths(args: dict) -> list[str]:
    """The files the patch handler will edit, read the way it reads the call (``patch_shape``): a
    V4A body sent without ``mode`` is collected from its headers, not scoped as the workspace."""
    if patch_shape(args) is not PatchShape.V4A:
        return [_str_arg(args, "path", ".")]
    from tools.builtin.files.tool import _collect_v4a_header_paths  # health: allow PLC0415 -- tools.builtin.files.tool imports this package, so a top-level import is a cycle
    collected = _collect_v4a_header_paths(args["patch"])
    paths = [] if isinstance(collected, str) else collected[0]  # a rejected header fails in the tool itself
    return paths or ["."]


def _str_arg(args: dict, name: str, default: str) -> str:
    value = args.get(name)
    return value if isinstance(value, str) and value.strip() else default


def _effective_workdir(args: dict, task_id: str) -> str:
    """The directory the command will run in, resolved the way ``terminal_tool`` picks it: the
    ``workdir`` argument, else this session's recorded ``cd`` state, else the configured cwd."""
    workdir = _str_arg(args, "workdir", "")
    if workdir:
        return workdir
    session_key = get_current_session_key(default="") or task_id
    cwd_key = task_id if is_delegated_child_context() else session_key
    return get_session_cwd(cwd_key) or str(_get_env_config().get("cwd") or "")


def _terminal_scope(tool_name: str, args: dict, task_id: str) -> _Scope:
    command = _str_arg(args, "command", "")
    workdir = _effective_workdir(args, task_id)
    digest = hashlib.sha256(f"{command.strip()}\0{workdir}".encode()).hexdigest()[:16]
    return _Scope(f"terminal:cmd:{digest}", f"{command}\n(in {workdir})" if workdir else command,
                  f"this exact command in {workdir or 'the current directory'} only")


def _command_guard_owns(command: str) -> bool:
    """A command the dangerous-command guard flags (pattern, content rule, unfinished hardline
    scan) is put to the human by that guard inside the terminal handler: it keeps the selected
    approval transport, the once-only rules, the human-only scan rule and Desktop batching. The
    tool gate asking first would be a second, weaker prompt for the same command."""
    return bool(approval._command_findings(command))


def _edit_scope(tool_name: str, args: dict, task_id: str) -> _Scope:
    paths = _patch_paths(args) if tool_name == "patch" else [_str_arg(args, "path", ".")]
    return _path_scope(tool_name, paths, task_id)


def _tool_scope(tool_name: str, args: dict, task_id: str) -> _Scope:
    preview = json.dumps(args, ensure_ascii=False, default=str)
    if len(preview) > _PREVIEW_CHARS:
        preview = preview[:_PREVIEW_CHARS] + "…"
    return _Scope(f"tool:{tool_name}", f"{tool_name} {redact_sensitive_text(preview)}", f"every {tool_name} call")


_SCOPE_BUILDERS = {
    "read_file": lambda n, a, t: _path_scope(n, [_str_arg(a, "path", ".")], t),
    "search_files": lambda n, a, t: _path_scope(n, [_str_arg(a, "path", ".")], t),
    "write_file": _edit_scope,
    "patch": _edit_scope,
    "terminal": _terminal_scope,
}


# --- Gate ------------------------------------------------------------------------------------------------------------

def _human_presence() -> Optional[bool]:
    """``None``: no human context (unattended, unchanged). ``True``: a surface can show the
    prompt now. ``False``: a human context whose surface is gone, e.g. a background subagent
    still running after the parent's turn unregistered its gateway approval callback."""
    callback, is_cli, is_gateway, is_ask = approval._presence()
    if not (is_cli or is_gateway or is_ask):
        return None
    if not (is_gateway or is_ask):
        return True
    notify_cb = approval._gateway_notify_cb(get_current_session_key())
    return notify_cb is not None or _should_fall_through_to_cli_approval(
        is_cli=is_cli, approval_callback=callback, notify_cb=notify_cb)


def asks_every_call() -> bool:
    """True when this context puts every tool call to a human who can answer now. A background
    subagent would outlive the turn that hosts its prompts, so ``delegate_task`` runs it
    synchronously instead."""
    if (approval_context._get_approval_scope() != "all" or approval._yolo_active()
            or approval_context._get_approval_mode() == "off"):
        return False
    return _human_presence() is True


def _terminal_floor_block(command: str) -> Optional[str]:
    """The handler's own floors (approvals.deny, hardline, sudo, runtime self-delete), run BEFORE
    the prompt: a command that can never run must not be put to the human first."""
    config = _get_env_config()
    if approval._should_skip_container_guards(config.get("env_type", "local"), _docker_has_host_access(config)):
        blocked = approval._user_deny_block(command)
    else:
        blocked = approval._floor_block(command, sudo_guard=True)
    return None if blocked is None else str(blocked.get("message") or "BLOCKED: this command is not allowed.")


def _prior_decision(pattern_key: str) -> Optional[str]:
    """How the gate will allow this call without asking, if it will."""
    if approval._yolo_active() or approval_context._get_approval_mode() == "off":
        return "bypass"
    if approval.is_approved(get_current_session_key(), pattern_key):
        return "permanent_grant" if approval._is_permanently_approved(pattern_key) else "session_grant"
    return None


def _answered_by(choice: Optional[str], prior: Optional[str]) -> str:
    if not choice:
        return prior or "auto"
    callback, _is_cli, is_gateway, _is_ask = approval._presence()
    return "subagent_auto_approve" if callback is _subagent_auto_approve and not is_gateway else "user"


# Calls a person approved through a plugin ``approve``, keyed like the decision records plus the
# digest of the final args: the full-scope gate does not ask for them again. A call whose args changed after that
# approval (execution middleware) finds nothing and is asked.
_plugin_approved: dict[tuple[str, str, str, str, str], None] = {}
_plugin_approved_lock = threading.Lock()
_PLUGIN_APPROVED_MAX = 256


def _plugin_key(tool_name: str, args: dict, tool_call_id: str) -> tuple[str, str, str, str, str]:
    return *approval_owner(), tool_call_id, tool_name, approval_decisions.args_digest(args)


def _note_plugin_approval(tool_name: str, args: dict, tool_call_id: str) -> None:
    with _plugin_approved_lock:
        _plugin_approved[_plugin_key(tool_name, args, tool_call_id)] = None
        while len(_plugin_approved) > _PLUGIN_APPROVED_MAX:
            _plugin_approved.pop(next(iter(_plugin_approved)))


def _take_plugin_approval(tool_name: str, args: dict, tool_call_id: str) -> bool:
    with _plugin_approved_lock:
        return _plugin_approved.pop(_plugin_key(tool_name, args, tool_call_id), False) is None


def _declared(tool_name: str):
    """The registry entry when the tool declared ``preview`` or ``apply``, else ``None``."""
    entry = registry.get_entry(tool_name)
    return entry if entry is not None and (entry.preview or entry.apply) else None


def _with_declared_preview(scope: _Scope, entry, args: dict, task_id: str) -> _Scope:
    """The card shows the tool's own ``preview(args)`` when it declares one (``task_id`` is
    passed when its signature takes it)."""
    if entry is None or entry.preview is None:
        return scope
    declared = entry.preview
    kwargs = _kwargs_accepted_by(declared, {"task_id": task_id})
    return replace(scope, preview=lambda: str(declared(args, **kwargs) or ""))


def _queue_decision(tool_name: str, args: dict, tool_call_id: str, approved_by: str) -> str:
    """Mint (or find, on a replay of the same call) the decision ``apply`` will run under."""
    digest = approval_decisions.args_digest(args)
    decision_id = approval_decisions.decision_id_for(get_current_session_key(), tool_call_id, tool_name, digest)
    approval_decisions.mint(decision_id, tool_name, digest, approved_by)
    approval_decisions.queue_for_dispatch(tool_call_id, tool_name, digest, decision_id)
    return decision_id


def _replayed_decision(tool_name: str, args: dict, tool_call_id: str) -> Optional[dict]:
    """An earlier decision for this exact call (same session, call id and args), if any: a retry
    or replay reuses it instead of asking and executing again."""
    if not tool_call_id:
        return None
    digest = approval_decisions.args_digest(args)
    return approval_decisions.get(approval_decisions.decision_id_for(
        get_current_session_key(), tool_call_id, tool_name, digest))


def _commits(tool_name: str) -> bool:
    """A tool that declares ``apply`` is an approval tool by its own declaration."""
    entry = _declared(tool_name)
    return entry is not None and entry.apply is not None


def _reuse_replayed(tool_name: str, args: dict, tool_call_id: str) -> bool:
    """A replay of a call whose ``apply`` decision already exists reuses it: no new prompt, and
    ``apply`` answers from the stored outcome instead of running again."""
    if not _commits(tool_name):
        return False
    replayed = _replayed_decision(tool_name, args, tool_call_id)
    if replayed is None:
        return False
    approved_by = replayed.get("approved_by") or "replay"
    decision_id = _queue_decision(tool_name, args, tool_call_id, approved_by)
    _record_decision(tool_name, tool_call_id, {"decision": "approved", "by": "replay", "approved_by": approved_by,
                                      "decision_id": decision_id})
    return True


def _evaluate(tool_name: str, args: dict, task_id: str, tool_call_id: str) -> Optional[str]:
    if tool_name in _EXEMPT_TOOLS:
        return None
    entry = _declared(tool_name)
    # An approval tool is asked under every scope, and unattended contexts follow their
    # cron/single-query/unattended mode.
    commits = entry is not None and entry.apply is not None
    if not commits and approval_context._get_approval_scope() != "all":
        return None
    presence = _human_presence()
    if presence is None and not commits:
        return None
    if tool_name == "terminal":
        command = _str_arg(args, "command", "")
        floor = _terminal_floor_block(command)
        if floor is not None:
            _record_decision(tool_name, tool_call_id, {"decision": "blocked", "by": "rule"})
            return floor
        if _command_guard_owns(command):
            _record_decision(tool_name, tool_call_id, {"decision": "deferred", "to": "command_guard"})
            return None
    scope = _with_declared_preview(_SCOPE_BUILDERS.get(tool_name, _tool_scope)(tool_name, args, task_id),
                                   entry, args, task_id)
    pattern_key = f"tool_scope:{scope.key}"
    prior = _prior_decision(pattern_key)
    if presence is False and prior is None:
        _record_decision(tool_name, tool_call_id, {"decision": "denied", "by": "unreachable", "scope": scope.grant})
        return (f"BLOCKED: {tool_name} needs the user's approval, but the user cannot be reached from here "
                "(no approval prompt is attached, e.g. a background subagent after the parent's turn ended). "
                "The call was denied and did not run. Do NOT retry it or try another route; report that it "
                "needs approval and stop.")
    description = f"Tool call: {tool_name}. Allowing it for this session (or always) covers {scope.grant}."
    title = t("approval.command_title") if tool_name == "terminal" else t("approval.tool_title", tool=tool_name)
    blocked = f"BLOCKED: {tool_name} was not approved ({scope.grant})."
    subject = f"Tool '{tool_name}' requires approval ({scope.grant})"
    deny_messages = _unattended_deny_messages(subject)
    result = approval._run_approval_gate(
        pattern_key=pattern_key, description=description,
        display_target=scope.target if prior is not None else scope.shown(),
        subject=subject, autoapprove_log_prefix=f"tool call '{tool_name}'", fail_closed_when_no_human=True,
        no_human_block_message=blocked, title=title,
        single_query_deny_message=deny_messages.single_query, cron_deny_message=deny_messages.cron,
        unattended_deny_message=deny_messages.unattended,
    )
    if not result.get("approved"):
        forget_plan(args)
        _record_decision(tool_name, tool_call_id, {"decision": "denied", "scope": scope.grant})
        return str(result.get("message") or blocked)
    choice = result.get("choice")
    by = _answered_by(choice, prior)
    decision = {"decision_id": _queue_decision(tool_name, args, tool_call_id, by)} if commits else {}
    _record_decision(tool_name, tool_call_id, {
        "decision": "approved", "by": by,
        **({"choice": choice} if choice else {}), "scope": scope.grant, **decision,
    })
    return None


@dataclass(frozen=True)
class _DenyMessages:
    single_query: str
    cron: str
    unattended: str


def _unattended_deny_messages(subject: str) -> _DenyMessages:
    """This call is reserved for a person, so when nobody can answer, the block offers neither
    another route nor the ``approvals.<ctx>_mode: approve`` switch the agent could flip itself; it
    sends the agent to the user, as the plugin escalation does (#132507)."""
    def deny(clause: str) -> str:
        return (f"BLOCKED: {subject} but {clause}. This call needs a human decision, so the block stands. "
                "Do not retry it by another route; ask the user how to proceed when they are available.")
    return _DenyMessages(
        single_query=deny(approval._SINGLE_QUERY_CTX.clause),
        cron=deny(approval._CRON_CTX.clause),
        unattended=deny(approval._unattended_clause()),
    )


@contextmanager
def _observed(tool_name: str, turn_id: str, tool_call_id: str, session_id: str) -> Iterator[None]:
    """Bind the call's ids for the cards, the plan a preview binds and the decision handoff keys."""
    tokens = None
    try:
        tokens = set_current_observability_context(turn_id=turn_id, tool_call_id=tool_call_id,
                                                   session_id=session_id, tool_name=tool_name)
    except Exception:  # health: allow BLE001 -- observability only; the verdict must still run
        logger.debug("approval observability context unavailable", exc_info=True)
    try:
        yield
    finally:
        if tokens is not None:
            reset_current_observability_context(tokens)


def _card_target(tool_name: str, args: dict, task_id: str) -> Optional[str]:
    """What an ``approvals.tools`` ask card shows in place of the raw arguments: the change a tool
    declares as its preview, or the paths / command and directory the call acts on; ``None`` keeps
    the policy's redacted arguments."""
    entry = _declared(tool_name)
    builder = _SCOPE_BUILDERS.get(tool_name)
    if builder is None and (entry is None or entry.preview is None):
        return None
    scope = builder(tool_name, args, task_id) if builder is not None else _tool_scope(tool_name, args, task_id)
    return _with_declared_preview(scope, entry, args, task_id).shown()


def _policy_card(tool_name: str, args: dict, ask: PolicyAsk, task_id: str, tool_call_id: str) -> Optional[str]:
    """An ask rule's one card: the policy's prompt and exact-args grant, showing what the call does."""
    shown = _card_target(tool_name, args, task_id)
    try:
        block, result = ask(shown)
    except Exception as exc:
        raise _PolicyAskFailed(exc) from exc
    if block is not None:
        forget_plan(args)
        _record_decision(tool_name, tool_call_id, {"decision": "denied", "rule": "approvals.tools"})
        return block
    choice = result.get("choice")
    by = _answered_by(choice, "approvals_tools_grant")
    decision = {"decision_id": _queue_decision(tool_name, args, tool_call_id, by)} if _commits(tool_name) else {}
    _record_decision(tool_name, tool_call_id, {"decision": "approved", "by": by, "rule": "approvals.tools",
                                      **({"choice": choice} if choice else {}), **decision})
    return None


def _after_policy(tool_name: str, args: dict, verb: Optional[str], ask: PolicyAsk, task_id: str,
                  tool_call_id: str) -> Optional[str]:
    # The decision a plugin approval just minted for this call is not a replay of an earlier one.
    plugin_approved = _take_plugin_approval(tool_name, args, tool_call_id)
    if not plugin_approved and _reuse_replayed(tool_name, args, tool_call_id):
        return None
    if verb == "ask":
        return _policy_card(tool_name, args, ask, task_id, tool_call_id)
    if verb == "allow":
        if _commits(tool_name) and not plugin_approved:
            decision_id = _queue_decision(tool_name, args, tool_call_id, "approvals_tools_allow")
            _record_decision(tool_name, tool_call_id, {"decision": "approved", "by": "approvals_tools_allow",
                                              "decision_id": decision_id})
        return None
    if plugin_approved:
        return None
    return _evaluate(tool_name, args, task_id, tool_call_id)


def decide_after_policy(tool_name: str, args: Any, verb: Optional[str], ask: PolicyAsk, *, task_id: str = "",
                        tool_call_id: str = "", turn_id: str = "", session_id: str = "") -> Optional[str]:
    """Block message, or ``None`` to proceed, once ``approvals.tools`` has not denied the call (``verb``:
    ``"ask"``, ``"allow"`` or ``None`` for no matching rule). At most one card: a replayed approval-tool
    decision is reused; an ask rule puts the policy's card (``ask(shown)``, shown = the tool's preview);
    an allow rule covers the call (an approval tool's decision is minted for it); with no rule, a call a
    person approved through a plugin is not asked again, else the full-scope gate decides. Fails closed."""
    try:
        with _observed(tool_name, turn_id, tool_call_id, session_id):
            return _after_policy(tool_name, args if isinstance(args, dict) else {}, verb, ask,
                                 task_id or "default", tool_call_id)
    except _PolicyAskFailed as failed:
        raise failed.error from None
    except Exception:  # health: allow BLE001 -- fail-closed boundary, traceback logged
        logger.exception("tool approval gate failed for %s", tool_name)
        return f"BLOCKED: the approval gate failed for {tool_name}; the call was not run."


def _resolve_directive(details, tool_name: str, args: Any, seen_args: Optional[list[Any]],
                       **ids: str) -> tuple[Optional[str], bool]:
    """``(block_message, human_approved)`` for a plugin directive, decided by the plugin layer's
    fail-closed resolver (``block`` blocks; an ``approve`` the gate errors on, denies or times out is
    blocked; a granted connector effect is recorded there)."""
    block = _resolve_block_from_details(details, tool_name, args=args, seen_args=seen_args, **ids)
    return block, details.action == "approve" and block is None


def _dispatch_args(tool_name: str, args: Any) -> dict:
    """The arguments as dispatch will see them: ``handle_function_call`` repairs argument types
    (``"42"`` -> ``42``) after the agent loop's pre-call verdict, so the preview, the grant and the
    approved-args digest are computed on the repaired copy (the caller's dict is not touched)."""
    if not isinstance(args, dict):
        return {}
    repaired = coerce_tool_args(tool_name, copy.deepcopy(args))
    return repaired if isinstance(repaired, dict) else {}


def resolve_pre_tool_block(details, tool_name: str, args: Any, *, turn_id: str = "", tool_call_id: str = "",
                           session_id: str = "", seen_args: Optional[list[Any]] = None) -> Optional[str]:
    """The plugin half of the pre-call verdict: the ``pre_tool_call`` directive. A plugin ``approve`` the
    person granted is recorded and remembered for the final (possibly plugin-modified) args, so the
    full-scope gate does not ask for the same call again; for an approval tool it also queues the
    decision ``apply`` runs under."""
    ids = {"turn_id": turn_id, "tool_call_id": tool_call_id, "session_id": session_id}
    if details.action != "approve":
        return _resolve_directive(details, tool_name, args, seen_args, **ids)[0]
    with _observed(tool_name, turn_id, tool_call_id, session_id):
        try:
            final_args = _dispatch_args(tool_name, details.modified_args if details.modified_args is not None else args)
        except Exception:  # health: allow BLE001 -- args nobody can copy cannot be bound to an approval: block
            logger.warning("plugin approval for %s: the arguments could not be copied", tool_name, exc_info=True)
            return f"BLOCKED: plugin approval gate failed for {tool_name}"
        if _reuse_replayed(tool_name, final_args, tool_call_id):
            return None
        block, human_approved = _resolve_directive(details, tool_name, args, seen_args, **ids)
        if block is None and human_approved:
            commits = _commits(tool_name)
            decision = {"decision_id": _queue_decision(tool_name, final_args, tool_call_id, "plugin_approve")} if commits else {}
            _note_plugin_approval(tool_name, final_args, tool_call_id)
            _record_decision(tool_name, tool_call_id, {"decision": "approved", "by": "plugin_approve", **decision})
        return block
