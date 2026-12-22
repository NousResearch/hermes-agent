"""Where a goal's quality gates run: this host for the local terminal backend, else the session's own backend.

The agent's commands already run in that backend, and what they leave in the project (scripts, test
config, ``conftest.py``) is what a gate executes, so the gate runs beside them rather than on the
Hermes host. Freeze digests are always taken on the host, so a frozen gate needs a directory both
sides see (a Docker bind mount of the workspace).
"""
from __future__ import annotations

import logging
import os
import posixpath
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, NamedTuple, Optional

logger = logging.getLogger(__name__)

# The frozen-gate bytecode prefix (see ``manager._gate_env``), made and removed inside the sandbox.
_PRIVATE_PYCACHE = (
    "PYTHONPYCACHEPREFIX=$(mktemp -d) || exit 1\n"
    "export PYTHONPYCACHEPREFIX\n"
    "trap 'rm -rf \"$PYTHONPYCACHEPREFIX\"' EXIT\n"
)
_UNSEEN = ("frozen paths are checked on the Hermes host, which cannot see {where} in the {backend} terminal backend; "
           "gates there work without --freeze")


class GateNotRun(Exception):
    """The gate's command said nothing about the work: it never started, or a stop request ended it."""


@dataclass(frozen=True)
class GateSandbox:
    """The session's non-local environment and the directory its gates start in."""
    acquire: Callable[[], Any]  # the live environment, started again if the idle reaper took it since the last gate
    env_type: str
    cwd: str
    keys: tuple[str, ...]  # env-cache keys, held so the idle reaper cannot take the sandbox mid-gate

    def run(self, command: str, *, timeout: int, private_pycache: bool) -> tuple[bool, int, str]:
        """``(passed, exit_code, output)``. A subshell, so nothing the gate exports or ``cd``s to
        becomes the agent's shell state; a timeout is exit code -1, as for a gate on the host."""
        from terminal_backends.lifecycle import _call_in_flight  # health: allow PLC0415 -- the terminal stack loads only when a gate runs

        script = f"(\n{_PRIVATE_PYCACHE if private_pycache else ''}{command}\n)"
        try:
            with _call_in_flight(*self.keys):
                env = self.acquire()
                result = env.execute(script, self.cwd, timeout=timeout, bounded_capture=True)
                # 126 is also what the shell wrapper answers when it cannot enter the directory.
                missing = (result.get("returncode") == 126
                           and env.execute(":", self.cwd, timeout=30).get("returncode") == 126)
        except Exception as exc:  # health: allow BLE001 -- any backend's transport failure is a failed gate the loop reports
            return False, -1, f"[gate could not run: {type(exc).__name__}: {exc}]"
        if missing:
            raise GateNotRun(f"the {self.env_type} terminal backend has no usable directory {self.cwd}")
        if result.get("hermes_interrupted"):
            raise GateNotRun("a stop request interrupted the gate")
        code = -1 if result.get("hermes_timed_out") else int(result.get("returncode", -1))
        output = str(result.get("output") or "")
        if code != 0:
            output += (f"\n[gate ran in the {self.env_type} terminal backend, in {self.cwd}, not on the Hermes host: "
                       "the tools, files and credentials it needs must exist there]")
        return code == 0, code, output


class GateTarget(NamedTuple):
    """``host_cwd`` is where the gates run on this host, or the host side of the sandbox directory
    (None when the host cannot see it). A ``refusal`` means no gate may run."""
    host_cwd: Optional[str]
    refusal: Optional[str]
    sandbox: Optional[GateSandbox] = None


def _local_workspace() -> GateTarget:
    """The host directory for this check's gates. A multi-session backend's process directory is not
    the session's project, so gates run in the scoped session workspace (#125369). A declared
    workspace that is not a directory on this host (deleted, remote, container) is a refusal: a
    relative gate run anywhere else would check a different project and could pass a failing goal,
    and no agent turn can fix it, so the caller pauses instead of retrying.
    No declared workspace keeps the classic resolution (TERMINAL_CWD, else the launch directory)."""
    from agent.runtime_cwd import resolve_agent_cwd, scoped_session_cwd

    declared = scoped_session_cwd()
    if declared:
        path = Path(declared).expanduser()
        if path.is_dir():
            return GateTarget(str(path), None)
        return GateTarget(None, f"the session workspace {declared} is not a directory on this host, "
                                "and running gates anywhere else would check a different project")
    try:
        return GateTarget(str(resolve_agent_cwd()), None)
    except OSError:
        return GateTarget(None, None)  # deleted launch directory: subprocess reports it per gate


def _start_directory(raw: str, plan: Any, env: Any, project: Optional[str] = None) -> Optional[str]:
    """The session's own start directory inside *env*, never where the agent last ``cd``-ed: a gate
    checks the same project on every turn. *project* is the session's host folder, when it has one;
    None when a shared container mounts another project's folder instead."""
    from terminal_backends.config import (_is_container_backend, _is_host_cwd, _is_unusable_container_cwd,
                                          coerce_ssh_remote_cwd, translate_mounted_host_path)
    from tools.terminal_tool import _container_visible_default, _under_refused_host_cwd

    if not _is_container_backend(plan.env_type):
        return coerce_ssh_remote_cwd(raw, plan.env_type)
    folder = project or raw
    if _under_refused_host_cwd(folder, env):
        return "/workspace"  # Docker declined to mount it and starts the agent's commands here
    if host := getattr(env, "host_cwd", None):
        if mounted := translate_mounted_host_path(os.path.realpath(folder), os.path.realpath(host), env.host_cwd_mount):
            return mounted
        if project or _is_host_cwd(raw):
            return None
    return _container_visible_default(
        plan.config["cwd"] if _is_unusable_container_cwd(raw) else raw, plan.env_type, env)


def _overlaid(env: Any, relative: Path) -> bool:
    """Whether another mount of the running container covers *relative* in the mounted project, or part of it."""
    from approval.boundary import _extra_args
    from utils.path_containment import is_within

    project = getattr(env, "host_cwd_mount", None) or ""
    path = posixpath.join(project, relative.as_posix())
    mounts = _extra_args({"docker_extra_args": getattr(env, "_all_run_args", ())}).mounts
    return any(is_within(t, project) and not is_within(project, t) and (is_within(path, t) or is_within(t, path))
               for t in (m.removesuffix(" (read-only)") for m in mounts))


def _shared(target: GateTarget, mount: str, frozen: Iterable[str], backend: str, env: Any = None) -> GateTarget:
    """*target*, or a refusal when a frozen path is not the same file on both sides: outside the host
    directory *mount* the sandbox sees, reached through a link or ``..``, which each side resolves for itself,
    or under another volume of the running container *env*."""
    root = os.path.realpath(mount)
    for path in frozen:
        typed = os.path.join(target.host_cwd or mount, os.path.expanduser(path))
        named = Path(os.path.normpath(typed))
        for project in (target.host_cwd or mount, mount):  # the project folder itself may be reached through a link
            if named.is_relative_to(project):
                named = Path(os.path.realpath(project), named.relative_to(project))
        if (".." in Path(path).parts or Path(os.path.realpath(typed)) != named or not named.is_relative_to(root)
                or _overlaid(env, named.relative_to(root))):
            where = f"{path} (outside the mounted project, through a link or .., or under another volume)"
            return GateTarget(None, _UNSEEN.format(where=where, backend=backend))
    return target


def freeze_workspace(session_id: str, frozen: Iterable[str]) -> GateTarget:
    """The host directory the *frozen* paths are read from, without starting the backend: a Docker backend
    that mounts the session's folder shares it with this host; any other sandbox's files are out of reach."""
    from tools.terminal_tool import _plan_execution

    plan = _plan_execution("", task_id=session_id, timeout=None, background=True, _host_local=False)
    if plan.env_type == "local":
        return _local_workspace()
    if plan.env_type == "docker" and plan.host_cwd:
        target = _local_workspace()
        return target if target.refusal else _shared(target, plan.host_cwd, frozen, plan.env_type)
    return GateTarget(None, _UNSEEN.format(where="the project", backend=plan.env_type))


def gate_target(session_id: str, *, frozen: Iterable[str]) -> GateTarget:
    """Resolve where *session_id*'s gates run. A backend that cannot be resolved or started is a
    refusal: the host is never its stand-in, and no agent turn can fix it."""
    from terminal_backends.config import translate_mounted_host_path
    from tools.context import clear_current_thread_interrupt
    from tools.terminal_tool import (_acquire_env, _plan_execution, _redact_terminal_error_text,
                                     _session_workspace_mount_source, resolve_task_overrides)

    try:
        # ``background``: only the backend is resolved here; the foreground command rules are the model's.
        plan = _plan_execution("", task_id=session_id, timeout=None, background=True, _host_local=False)
        if plan.env_type == "local":
            return _local_workspace()
        # Once per check: a stop left on this thread by an earlier turn is not for these gates.
        clear_current_thread_interrupt()
        env = _acquire_env(plan, session_id)
    except Exception as exc:  # health: allow BLE001 -- any backend's config or connect failure
        reason = _redact_terminal_error_text(f"{type(exc).__name__}: {exc}")
        logger.warning("goal gates: terminal backend unavailable: %s", reason)
        return GateTarget(None, f"the session's terminal backend is unavailable ({reason})")
    own = resolve_task_overrides(session_id).get("cwd")
    project = _session_workspace_mount_source(session_id) or (None if own else plan.host_cwd)
    cwd = _start_directory(own or plan.config["cwd"], plan, env, project)
    if cwd is None:
        return GateTarget(None, f"the shared {plan.env_type} container mounts {env.host_cwd}, not this session's "
                                f"project {project or own}")
    host_cwd = translate_mounted_host_path(
        cwd, getattr(env, "host_cwd_mount", None) or "", getattr(env, "host_cwd", None) or "")
    if frozen and host_cwd is None:
        return GateTarget(None, _UNSEEN.format(where=cwd, backend=plan.env_type))
    sandbox = GateSandbox(lambda: _acquire_env(plan, session_id), plan.env_type, cwd, (plan.effective_task_id, session_id))
    return _shared(GateTarget(host_cwd, None, sandbox), getattr(env, "host_cwd", None) or "", frozen, plan.env_type, env)
