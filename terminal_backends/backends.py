"""Execution-environment backends for the terminal tool: per-backend builders, config-to-kwargs
shapers, and requirement checkers, routed by dispatch/spec tables. Split out of ``tools/terminal_tool.py``;
the terminal tool imports the builders/checkers it uses from here."""

import functools
import importlib.util
import inspect
import logging
import subprocess
from typing import Any, Dict, Optional

from agent.secret_scope import get_secret, serves_routed_profile
from hermes_cli.plugin_host import is_hosted_object, is_retired_object
from terminal_backends.environment import BaseEnvironment
from terminal_backends.plugin import hosted_shell
from terminal_backends.device import build_device_environment
from terminal_backends.docker import DockerEnvironment as _DockerEnvironment
from terminal_backends.local import LocalEnvironment as _LocalEnvironment
from terminal_backends.managed_modal import ManagedModalEnvironment as _ManagedModalEnvironment
from terminal_backends.modal import ModalEnvironment as _ModalEnvironment
from terminal_backends.ssh import SSHEnvironment as _SSHEnvironment
from tools.managed_tool_gateway import is_managed_tool_gateway_ready
from terminal_backends.config import _get_plugin_env_provider
from tools.tool_backend_helpers import (has_direct_modal_credentials, managed_nous_tools_enabled,
                                        nous_tool_gateway_unavailable_message, resolve_modal_backend_state)

# Log-record parity with the origin module.
logger = logging.getLogger("tools.terminal_tool")

# Human reason for the most recent failed requirements check (None after a passing one). The CLI
# startup notice and `hermes doctor` read it through terminal_backend_unavailable_reason() so the user
# hears WHY the terminal tool is missing instead of discovering it on first use.
_last_unavailable_reason: Optional[str] = None


def _reject(reason: str) -> bool:
    """Log *reason*, remember it for the user-facing notice, and return False for the checker."""
    global _last_unavailable_reason
    _last_unavailable_reason = reason
    logger.error(reason)
    return False


def _record_unavailable_reason(reason: Optional[str]) -> None:
    """Store (or clear) the last failure reason without logging; used by check_terminal_requirements."""
    global _last_unavailable_reason
    _last_unavailable_reason = reason


def terminal_backend_unavailable_reason() -> Optional[str]:
    """Why the last terminal requirements check failed, in plain words; None when it passed."""
    return _last_unavailable_reason


_VERCEL_SANDBOX_DEFAULT_CWD = "/vercel/sandbox"
_SUPPORTED_VERCEL_RUNTIMES = ("node24", "node22", "python3.13")

# Config -> kwargs shapers, driven by (out_key, config_key, default) tables. The container table's
# (key, default) literal is intentionally greppable; tools/terminal_tool.py keeps its own for the AST test.
_SSH_KEYS = (("host", "ssh_host", ""), ("user", "ssh_user", ""), ("port", "ssh_port", 22),
             ("key", "ssh_key", ""), ("persistent", "ssh_persistent", True),
             ("sync_files", "ssh_sync_files", True), ("passthrough_env", "ssh_passthrough_env", True),
             ("allow_empty_user", "ssh_allow_empty_user", False))
_RESOURCE_KEYS = (("cpu", "container_cpu", 1), ("memory", "container_memory", 5120),
                  ("disk", "container_disk", 51200), ("persistent_filesystem", "container_persistent", True))
_CONTAINER_KEYS = (
    ("container_cpu", 1), ("container_memory", 5120), ("container_disk", 51200),
    ("container_persistent", True), ("modal_mode", "auto"), ("vercel_runtime", ""), ("vercel_image", ""),
    ("docker_volumes", []), ("docker_mount_cwd_to_workspace", False), ("docker_forward_env", []),
    ("docker_env", {}), ("docker_run_as_host_user", False), ("docker_extra_args", []),
    ("docker_shm_size", "1g"), ("docker_network", True), ("docker_persist_across_processes", True),
    ("docker_shared_container_key", ""), ("docker_orphan_reaper", True), ("docker_snap_compat", False),
    ("docker_image_pinned", False),
    ("kubernetes", {}),
)
_DOCKER_KWARGS = (
    ("volumes", "docker_volumes", []), ("auto_mount_cwd", "docker_mount_cwd_to_workspace", False),
    ("forward_env", "docker_forward_env", []), ("env", "docker_env", {}),
    ("run_as_host_user", "docker_run_as_host_user", False), ("network", "docker_network", True),
    ("extra_args", "docker_extra_args", []), ("persist_across_processes", "docker_persist_across_processes", True),
    ("shared_container_key", "docker_shared_container_key", ""), ("shm_size", "docker_shm_size", "1g"),
    ("snap_compat", "docker_snap_compat", False), ("image_pinned", "docker_image_pinned", False),
)


def _ssh_config_from_config(config: dict[str, Any]) -> dict:
    """``ssh_config`` for :func:`_create_environment` (shared with the lazy ``ensure_task_env``)."""
    return {out: config.get(key, default) for out, key, default in _SSH_KEYS}


def _local_config_from_config(config: dict[str, Any]) -> dict:
    """``local_config`` for :func:`_create_environment` (TERMINAL_LOCAL_PERSISTENT, default on)."""
    return {"persistent": config.get("local_persistent", True)}


def _container_config_from_config(config: dict[str, Any]) -> dict:
    """``container_config`` for :func:`_create_environment` (shared with the lazy ``ensure_task_env``)."""
    return {k: config.get(k, d) for k, d in _CONTAINER_KEYS}


def _resources(cc: dict[str, Any]) -> dict:
    """Common sandbox resource kwargs (cpu/memory in MB/disk in MB/persistence)."""
    return {out: cc.get(key, default) for out, key, default in _RESOURCE_KEYS}


def _is_supported_vercel_runtime(runtime: str) -> bool:
    return not runtime or runtime in _SUPPORTED_VERCEL_RUNTIMES


def _get_modal_backend_state(modal_mode: object | None) -> dict[str, Any]:
    """Resolve direct vs managed Modal backend selection."""
    return resolve_modal_backend_state(modal_mode, has_direct=has_direct_modal_credentials(),
                                       managed_ready=is_managed_tool_gateway_ready("modal"))


def _modal_unavailable_reason(modal_state: dict[str, Any]) -> tuple[str, str]:
    """(log message, ValueError message) for a modal_state with no selected backend.
    Single decision shared by the requirements checker and the env builder."""
    gateway = nous_tool_gateway_unavailable_message("managed Modal execution")
    if modal_state["managed_mode_blocked"] or modal_state["mode"] == "managed":
        tail = (("Nous Tool Gateway access is not currently available and no direct Modal credentials/config "
                 f"were found. {gateway} Choose TERMINAL_MODAL_MODE=direct/auto to use direct Modal credentials.")
                if modal_state["managed_mode_blocked"] else f"the managed tool gateway is unavailable. {gateway}")
        return (f"Modal backend selected with TERMINAL_MODAL_MODE=managed, but {tail}",
                f"Modal backend is configured for managed mode, but {tail}")
    managed = managed_nous_tools_enabled()
    if modal_state["mode"] == "direct":
        missing = "no direct Modal credentials/config were found"
        if serves_routed_profile():
            missing = ("this profile does not set both MODAL_TOKEN_ID and MODAL_TOKEN_SECRET (the ~/.modal.toml "
                       "login serves only a single-profile Hermes)")
        return (f"Modal backend selected with TERMINAL_MODAL_MODE=direct, but {missing}. "
                f"Configure Modal or choose TERMINAL_MODAL_MODE={'managed/auto' if managed else 'auto'}.",
                f"Modal backend is configured for direct mode, but {missing}.")
    found = "or managed tool gateway was found" if managed else "was found"
    fix = ", set up the managed gateway, or" if managed else " or"
    return (f"Modal backend selected but no direct Modal credentials/config {found}. "
            f"Configure Modal{fix} choose a different TERMINAL_ENV.",
            f"Modal backend selected but no direct Modal credentials/config {found}.")


# --- Environment builders. Signature: (*, image, cwd, timeout, cc, task_id, ssh_config, local_config, host_cwd)
# (env_type is only forwarded to the plugin-registry fallback, not to the built-in builders.)
def _build_local_env(*, cwd, timeout, local_config=None, **_):
    return _LocalEnvironment(cwd=cwd, timeout=timeout, persistent=(local_config or {}).get("persistent", True))


def _build_docker_env(*, image, cwd, timeout, cc, task_id, host_cwd, **_):
    from tools.terminal_tool import (_docker_session_isolation_enabled, _has_isolation_overrides,
                                     _maybe_reap_docker_orphans)
    # One-shot reaper for labeled containers orphaned by prior Hermes processes that died before
    # atexit (SIGKILL / OOM / closed terminal); ``terminal.docker_orphan_reaper: false`` disables it.
    _maybe_reap_docker_orphans(cc)
    # A session-keyed container must not outlive its session, so cross-process reuse/persist is
    # disabled for it (cleanup_vm()/idle reaper stop+rm it). The shared "default" container and
    # RL/benchmark override sandboxes keep their existing lifecycle.
    session_scoped = (_docker_session_isolation_enabled() and task_id != "default"
                      and not _has_isolation_overrides(task_id))
    kwargs = {out: cc.get(key, default) for out, key, default in _DOCKER_KWARGS}
    if session_scoped:
        kwargs["persist_across_processes"] = False
    docker_env_obj = _DockerEnvironment(image=image, cwd=cwd, timeout=timeout, task_id=task_id, host_cwd=host_cwd,
                                        **_resources(cc), **kwargs)
    # Marker read by is_persistent_env(): a session-scoped container survives BETWEEN turns (skip
    # per-turn teardown) but is removed at session close / idle timeout. Test doubles may reject attrs.
    if session_scoped:
        try:
            docker_env_obj._session_scoped = True
        except AttributeError:
            pass
    return docker_env_obj


def _build_modal_env(*, image, cwd, timeout, cc, task_id, **_):
    res = _resources(cc)
    sandbox_kwargs = {k: res[k] for k in ("cpu", "memory") if res[k] > 0}
    if res["disk"] > 0:
        try:
            import modal
            if "ephemeral_disk" in inspect.signature(modal.Sandbox.create).parameters:
                sandbox_kwargs["ephemeral_disk"] = res["disk"]
        except Exception:
            pass
    modal_state = _get_modal_backend_state(cc.get("modal_mode"))
    selected = modal_state["selected_backend"]
    if selected not in ("managed", "direct"):
        raise ValueError(_modal_unavailable_reason(modal_state)[1])
    cls = _ManagedModalEnvironment if selected == "managed" else _ModalEnvironment
    return cls(image=image, cwd=cwd, timeout=timeout, modal_sandbox_kwargs=sandbox_kwargs,
               persistent_filesystem=res["persistent_filesystem"], task_id=task_id)


# env_type -> (class getter, takes image, extra kwargs from (cc, resource kwargs)). SDK-backed modules
# (daytona/vercel) are imported lazily so they are only required when that backend is selected.
_SANDBOX_ROWS = {
    "daytona": (lambda: importlib.import_module("terminal_backends.daytona").DaytonaEnvironment, True,
                lambda cc, kw: {"cpu": int(kw["cpu"])}),
    "vercel_sandbox": (lambda: importlib.import_module("terminal_backends.vercel_sandbox").VercelSandboxEnvironment,
                       False, lambda cc, kw: {"runtime": cc.get("vercel_runtime") or None,
                                       "image": cc.get("vercel_image") or None}),
}


def _build_sandbox_env(env_type, *, image, cwd, timeout, cc, task_id, **_):
    cls, with_image, extra = _SANDBOX_ROWS[env_type]
    kwargs = dict(cwd=cwd, timeout=timeout, task_id=task_id, **_resources(cc),
                  **({"image": image} if with_image else {}))
    kwargs.update(extra(cc, kwargs))
    return cls()(**kwargs)


_build_daytona_env = functools.partial(_build_sandbox_env, "daytona")
_build_vercel_env = functools.partial(_build_sandbox_env, "vercel_sandbox")


def _build_ssh_env(*, cwd, timeout, ssh_config, probe_only=False, **_):
    if not ssh_config or not ssh_config.get("host") or (
            not ssh_config.get("user") and not ssh_config.get("allow_empty_user")):
        raise ValueError("SSH environment requires ssh_host and ssh_user to be configured")
    return _SSHEnvironment(host=ssh_config["host"], user=ssh_config.get("user", ""), port=ssh_config.get("port", 22),
                           key_path=ssh_config.get("key", ""), cwd=cwd, timeout=timeout, probe_only=probe_only,
                           sync_files=ssh_config.get("sync_files", True),
                           persistent=ssh_config.get("persistent", True),
                           passthrough_env=ssh_config.get("passthrough_env", True))


def _build_kubernetes_env(*, cwd, timeout, cc, task_id, probe_only=False, **_):
    from terminal_backends import kubernetes as k8s
    kcfg = k8s.merge_kubernetes_config(cc.get("kubernetes"))
    k8s.resolve_provisioner_kind(kcfg)
    errors, _warnings = k8s.preflight_spec(kcfg)
    if errors:
        raise ValueError("terminal.kubernetes.spec cannot serve a session: " + " ".join(errors))
    core_api = k8s.load_core_api(kcfg)
    namespace = k8s.resolve_namespace(kcfg)
    owner_ref = k8s.resolve_owner_reference(core_api, namespace, kcfg)
    provisioner = k8s.PodProvisioner(kcfg, namespace, api=core_api, owner_reference=owner_ref)
    return k8s.KubernetesEnvironment(
        provisioner=provisioner, task_id=task_id, cwd=cwd, timeout=timeout, api=core_api,
        probe_only=probe_only)


def _stamp_sandbox_home(env_obj, provider, cwd) -> None:
    """Record the provider's declared home on this environment: a declared absolute path whatever ``cwd`` the
    environment started in (``terminal.cwd`` may pick another directory), or, for ``~``, the path it resolved
    to inside THIS sandbox when it started there. Per environment, never per backend, so a second sandbox
    with a different home gets its own."""
    try:
        declared = provider.default_cwd
    except Exception:
        # A plugin's property must not take environment creation down; it just gets no home.
        logger.warning("%s.default_cwd raised; not recording a sandbox home", type(provider).__name__,
                       exc_info=True)
        declared = None
    if declared == "~":
        home = getattr(env_obj, "cwd", None) if cwd == "~" else None
    else:
        home = declared
    if isinstance(home, str) and home.startswith("/") and home != "/":
        try:
            env_obj._hermes_sandbox_home = home
        except AttributeError:
            pass


def is_retired_env(env) -> bool:
    """*env* wraps a hosted sandbox from before its plugin was reloaded, disabled or removed, or its host ended."""
    return isinstance(env, BaseEnvironment) and is_retired_object(env._shell_policy)


def _refuse_plugin_host_provider(provider, env_type) -> None:
    if is_hosted_object(provider):
        # The environment would come back as an opaque placeholder, and its execute() would run outside
        # this process's interrupt, activity and terminal-scope state: refuse before the host starts a
        # sandbox nothing here could use or clean up.
        raise ValueError(
            f"terminal.backend is {env_type}, a plugin that runs in the plugin host (plugins.isolation: host), "
            f"and the host cannot hand its environment to Hermes, so commands cannot run in it. Set "
            f"plugins.isolation: in_process to use this backend.")


def _stamp_plugin_env(env_obj, provider, cwd):
    # Stamp the backend name so path-resolution and progress surfaces can identify plugin
    # backends without class-name sniffing. Test doubles may reject attributes.
    try:
        env_obj._hermes_backend_name = provider.name.strip().lower()
    except AttributeError:
        pass
    _stamp_sandbox_home(env_obj, provider, cwd)
    return env_obj


def _build_plugin_env(*, task_id, **options):
    from terminal_backends.lifecycle import retire_env  # health: allow PLC0415 -- lifecycle imports this module
    share = retire_env(task_id)  # first: the new sandbox may resume the same container
    env_obj = None
    try:
        env_obj = _open_plugin_env(task_id=task_id, **options)
        return env_obj
    finally:
        if share is not None and getattr(env_obj, "_closing", None) is not None:
            env_obj._closing = share
        elif share is not None:
            share.leave()


def _open_plugin_env(*, env_type, image, cwd, timeout, cc, task_id, **_):
    provider = _get_plugin_env_provider(env_type)
    if provider is not None:
        if is_hosted_object(provider) and not getattr(provider, "_hermes_host_sandbox", False):
            _refuse_plugin_host_provider(provider, env_type)
        env_obj = provider.create_environment(cwd=cwd, timeout=timeout, task_id=task_id, image=image,
                                              container_config=cc)
        if is_hosted_object(provider):
            env_obj = hosted_shell(env_obj)
        return _stamp_plugin_env(env_obj, provider, cwd)
    try:
        from agent.terminal_env_registry import plugin_backend_names
        plugin_names = plugin_backend_names()
    except Exception:
        plugin_names = []
    known = ", ".join(f"'{n}'" for n in [*_ENV_BUILDERS, *plugin_names])
    from hermes_cli.left_core_migration import terminal_backend_install_hint
    raise ValueError(f"Unknown environment type: {env_type}. Use {known}{terminal_backend_install_hint(env_type)}")


def _build_device_env(*, cwd, timeout, task_id, **_):
    return build_device_environment(cwd=cwd, timeout=timeout, task_id=task_id)


# Built-in backend -> builder. Anything else is looked up in the plugin registry.
_ENV_BUILDERS = {"local": _build_local_env, "docker": _build_docker_env, "modal": _build_modal_env,
                 "daytona": _build_daytona_env, "vercel_sandbox": _build_vercel_env,
                 "kubernetes": _build_kubernetes_env, "ssh": _build_ssh_env,
                 "device": _build_device_env}

# Backends a task is BOUND to by its ``env_type`` override, never chosen by ``terminal.backend``:
# ``device`` (the user's computer, ``tools.user_device``). Its task must never fall back to the
# configured backend, which would run a command meant for the user's computer on this machine.
_BOUND_ENV_TYPES = frozenset({"device"})


def bound_env_type(overrides: dict[str, Any]) -> Optional[str]:
    """The bound backend a task's overrides name (``device``, or ``ssh`` with a bound host), else None."""
    bound = overrides.get("env_type")
    if bound in _BOUND_ENV_TYPES:
        return bound
    if bound == "ssh" and overrides.get("ssh_host"):
        return "ssh"
    return None


def task_env_type(config: dict[str, Any], overrides: dict[str, Any]) -> str:
    """The backend a task runs on: its bound backend override, else the configured one."""
    return bound_env_type(overrides) or config["env_type"]


def _build_hosted_env(*, env_type, image, cwd, timeout, cc, **_):
    """The bound hosted agent's sandbox. Only a plugin backend declaring ``serves_hosted_scopes`` can
    serve it; a built-in backend runs on this host or on a sandbox keyed by task, so it is refused.
    The caller's task id is not passed on: the sandbox is the scope's (``sandbox_scope``)."""
    from terminal_backends.hosted_scope import create_hosted_environment
    provider = None if env_type in _ENV_BUILDERS else _get_plugin_env_provider(env_type)
    if provider is not None:
        _refuse_plugin_host_provider(provider, env_type)
    env_obj = create_hosted_environment(env_type, provider, cwd=cwd, timeout=timeout, image=image,
                                        container_config=cc)
    return _stamp_plugin_env(env_obj, provider, cwd)


def _create_environment(env_type: str, image: str, cwd: str, timeout: int,
                        ssh_config: dict | None = None, container_config: dict | None = None,
                        local_config: dict | None = None, task_id: str = "default",
                        host_cwd: Optional[str] = None, probe_only: bool = False):
    """Create an execution environment (instance with ``execute()``) for *env_type*. ``image`` is ignored
    for local/ssh/vercel; ``container_config`` carries the container_*/docker_* resource keys; ``host_cwd`` is
    the host dir bound into Docker when cwd mounting is enabled. ``probe_only`` skips session setup and
    file sync for the SSH/Kubernetes prompt probe. Unknown types fall through to plugin backends.
    Inside a hosted scope the environment is always the bound agent's sandbox (:func:`_build_hosted_env`)."""
    from terminal_backends.hosted_scope import hosted_scope
    builder = _ENV_BUILDERS.get(env_type)
    kwargs = dict(image=image, cwd=cwd, timeout=timeout, cc=container_config or {}, task_id=task_id,
                  ssh_config=ssh_config, local_config=local_config, host_cwd=host_cwd, probe_only=probe_only)
    if hosted_scope() is not None:
        env = _build_hosted_env(env_type=env_type, **kwargs)
    elif builder is not None:
        env = builder(**kwargs)
    else:
        env = _build_plugin_env(env_type=env_type, **kwargs)
    # Backend tag for consumers that only hold the instance (cwd sanitizers on
    # live cached envs); __slots__ plugin providers simply keep going untagged.
    try:
        env.env_type = env_type
    except Exception:
        pass
    return env


# --- Requirement checkers: one generic path driven by _BACKEND_SPECS; optional fields, checked in order:
#   pre(config) -> True (satisfied) / False (rejected, already logged) / None (continue);
#   binary=(finder, version_arg, missing_log_or_None) runs ``<binary> <arg>``, ok iff rc == 0;
#   module=(find_spec name, log message when absent);  post(config) -> bool.
def _check_vercel(config: dict[str, Any]) -> bool:
    """Runtime -> disk -> SDK -> auth. A routed profile needs its own full TOKEN/PROJECT_ID/TEAM_ID
    triple, checked by the backend constructor's own rule; a single-profile Hermes accepts an OIDC
    token, else the full triple."""
    runtime = (config.get("vercel_runtime") or "").strip()
    disk = config.get("container_disk", 51200)
    if not _is_supported_vercel_runtime(runtime):
        return _reject(f"Vercel Sandbox runtime {runtime!r} is not supported. Set TERMINAL_VERCEL_RUNTIME to one of: "
                       f"{', '.join(_SUPPORTED_VERCEL_RUNTIMES)}.")
    if disk not in {0, 51200}:
        return _reject(f"Vercel Sandbox does not support custom TERMINAL_CONTAINER_DISK={disk}. "
                       "Use the default shared setting (51200 MB).")
    if importlib.util.find_spec("vercel") is None:

        return _reject("vercel is required for the Vercel Sandbox terminal backend. Run hermes setup terminal and select Vercel Sandbox.")
    if serves_routed_profile():
        # health: allow PLC0415 -- the Vercel backend module loads only when Vercel is the selected backend
        from terminal_backends.vercel_sandbox import _routed_credentials
        try:
            _routed_credentials()
        except ValueError as exc:
            return _reject(str(exc))
        return True
    if get_secret("VERCEL_OIDC_TOKEN"):
        return True
    present = [bool(get_secret(k)) for k in ("VERCEL_TOKEN", "VERCEL_PROJECT_ID", "VERCEL_TEAM_ID")]
    if all(present):
        return True
    head = ("selected with token auth, but VERCEL_TOKEN, VERCEL_PROJECT_ID, and VERCEL_TEAM_ID must all be "
            "set together." if any(present) else
            "selected but no supported auth configuration was found. Set VERCEL_TOKEN, VERCEL_PROJECT_ID, "
            "and VERCEL_TEAM_ID for normal use.")
    return _reject(f"Vercel Sandbox backend {head} VERCEL_OIDC_TOKEN is supported for one-off local development only.")


def _modal_pre(config: dict[str, Any]) -> Optional[bool]:
    modal_state = _get_modal_backend_state(config.get("modal_mode"))
    if modal_state["selected_backend"] == "managed":
        return True
    if modal_state["selected_backend"] != "direct":
        return _reject(_modal_unavailable_reason(modal_state)[0])
    return None


def _ssh_pre(config: dict[str, Any]) -> bool:
    if config.get("ssh_host") and config.get("ssh_user"):
        return True
    return _reject("the SSH host and user are not configured (TERMINAL_SSH_HOST / TERMINAL_SSH_USER); "
                   "run `hermes setup terminal` to enter them or pick the 'local' backend")


def _daytona_post(config: dict[str, Any]) -> bool:
    from daytona import Daytona
    from agent.secret_scope import get_secret
    return get_secret("DAYTONA_API_KEY") is not None


_BACKEND_SPECS: dict[str, dict[str, Any]] = {
    "local": {},
    "docker": {"binary": (lambda: importlib.import_module("terminal_backends.docker").find_docker(), "version",
                          "Docker is not installed — no docker executable in PATH or the usual install locations")},
    "ssh": {"pre": _ssh_pre},
    "modal": {"pre": _modal_pre,
              "module": ("modal", "modal is required for direct modal terminal backend. Run hermes setup terminal and select Modal.")},
    "vercel_sandbox": {"pre": _check_vercel},
    "daytona": {"post": _daytona_post},
    "kubernetes": {"module": (
        "kubernetes",
        "kubernetes backend selected but the client is not installed: pip install 'hermes-agent[kubernetes]'",
    )},
}


_PROBE_FAILED_REASONS = {
    "docker": "Docker is installed but the Docker daemon is not running",
}


def _check_requirements(env_type: str, config: dict[str, Any]) -> bool:
    _record_unavailable_reason(None)
    spec = _BACKEND_SPECS[env_type]
    verdict = spec["pre"](config) if "pre" in spec else None
    if verdict is not None:
        return verdict
    if "binary" in spec:
        finder, arg, missing_msg = spec["binary"]
        executable = finder()
        if not executable:
            return _reject(missing_msg or f"the {env_type!r} backend's executable was not found")
        probe = subprocess.run([executable, arg], capture_output=True, timeout=5, stdin=subprocess.DEVNULL, check=False)
        if probe.returncode != 0:
            return _reject(f"{_PROBE_FAILED_REASONS[env_type]} (`{executable} {arg}` exited with code {probe.returncode})")
        return True
    if "module" in spec and importlib.util.find_spec(spec["module"][0]) is None:
        return _reject(spec["module"][1])
    if "post" in spec and not spec["post"](config):
        return _reject(f"the {env_type!r} backend is missing its API key or SDK")
    return True


def _check_plugin_requirements(config: dict[str, Any]) -> bool:
    _record_unavailable_reason(None)
    env_type = config["env_type"]
    provider = _get_plugin_env_provider(env_type)
    if provider is not None:
        ok = bool(provider.check_requirements(config))
        return ok or _reject(f"the {env_type!r} plugin backend reported its requirements are not met")
    from hermes_cli.left_core_migration import terminal_backend_install_hint
    return _reject(f"Unknown TERMINAL_ENV '{env_type}'. Use one of: {', '.join(_ENV_BUILDERS)}, or a plugin-registered "
                   f"backend{terminal_backend_install_hint(env_type)}")


# Built-in backend -> requirements checker; unknown backends go to the plugin registry.
_REQUIREMENT_CHECKERS = {name: functools.partial(_check_requirements, name) for name in _BACKEND_SPECS}
_check_vercel_sandbox_requirements = _REQUIREMENT_CHECKERS["vercel_sandbox"]  # used by code_execution_tool
