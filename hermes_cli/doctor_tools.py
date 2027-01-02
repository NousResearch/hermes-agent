"""External-tool checks for hermes doctor: terminal backends, git/rg, Node + Chromium, pnpm/npm audit, tool availability.
Split out of ``hermes_cli/doctor.py``, which re-exports every name so ``hermes_cli.doctor.<name>`` keeps resolving (and monkeypatching)."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path
from hermes_cli.doctor_platform import _system_package_install_cmd
from hermes_cli.doctor_report import Finding, _fail_and_issue, check_bool, check_info, check_ok, check_warn, doctor_check
from hermes_cli.vercel_auth import describe_vercel_auth
from hermes_constants import is_termux as _is_termux
from hermes_platform.resolver.git import inspect_git
from terminal_backends.docker import docker_runtime_name, docker_runtime_start_hint, find_docker
from terminal_backends.remote_common import ssh_connect_timeout


def _safe_which(cmd: str) -> str | None:
    """shutil.which wrapper resilient to platform monkeypatching in tests."""
    try:
        return shutil.which(cmd)
    except Exception:
        return None


def _pm_tool_path(name: str) -> Path | None:
    """Use PM's current selection, including writable payload extensions.

    Old facts are diagnostic evidence, not an available runtime tool.
    """
    try:
        from pm import installed_package

        installed = installed_package(name)
    except Exception:
        return None
    return installed.binary if installed is not None else None


def _pm_package_for_command(command: str) -> str | None:
    """The pm package that provisions *command*, derived from pm's own
    package definitions (binary_rel → executable basename) — no restated
    name table, so new pm packages are covered without doctor changes."""
    try:
        import pm
        from pm import registry, store
        from pm.packages import BinaryPackage

        target = store.current_target()
        for package_name in registry.all_packages():
            package = registry.get_package(package_name)
            if isinstance(package, BinaryPackage):
                rel = package._rel(target)
                if rel and Path(rel).name.removesuffix(".exe").removesuffix(".cmd") == command:
                    return package_name
    except Exception:
        return None
    return None


def _pm_staged_command(name: str) -> Path | None:
    for package_name in (name, _pm_package_for_command(name)):
        if not package_name:
            continue
        staged = _pm_tool_path(package_name)
        if staged:
            return staged
    return None


def _doctor_tool(name: str) -> tuple[str | None, str]:
    """Resolve the tool Hermes would actually run: the pm store first
    (pinned installs run tools out of the store, which nothing puts on
    PATH), then PATH. *name* is the command ("rg"); its pm package
    ("ripgrep") is resolved from pm's own definitions. Returns
    ``(path, ok-row detail)``."""
    staged = _pm_staged_command(name)
    if staged:
        return str(staged), "(pm store)"
    return _safe_which(name), ""


def _run_ok(cmd: list[str], timeout: int, **kw) -> bool:
    """True when *cmd* exits 0 within *timeout*; a timeout counts as failure."""
    try:
        return subprocess.run(cmd, capture_output=True, timeout=timeout, **kw).returncode == 0  # noqa: PLW1510 -- forwarding wrapper: callers pass subprocess kwargs via **kwargs (check may arrive through it); an explicit check=False would raise TypeError
    except subprocess.TimeoutExpired:
        return False


_TERMUX_INSTALL_ALL_FALLBACK_NOTES = (
    "Termux uses the Hermes APT package: pkg install hermes-agent.",
    "Matrix E2EE extra is excluded on Termux (vodozemac ships no Android wheel; a source build needs Rust).",
    "Whisper models are not available on Termux; the default local speech-to-text (TinyASR) is.",
)


def _is_kanban_worker_env_gate(item: dict) -> bool:
    """Return True when Kanban is unavailable only because this is not a worker process."""
    tools = item.get("tools") or []
    return (item.get("name") == "kanban" and not os.environ.get("HERMES_KANBAN_TASK")
            and bool(tools) and all(str(tool).startswith("kanban_") for tool in tools))


def _doctor_tool_availability_detail(toolset: str) -> str:
    """Optional explanatory suffix for toolsets whose doctor status needs context."""
    if toolset == "kanban" and not os.environ.get("HERMES_KANBAN_TASK"):
        return "(runtime-gated; loaded only for dispatcher-spawned workers)"
    return ""


def _doctor_web_capability_rows() -> list[tuple[str, str, str]]:
    """Return ``(status, label, detail)`` rows (status ``ok``/``warn``) for web search/extract readiness.

    Uses the same active-provider resolvers as the tools but reports ``is_available()``
    readiness, so an explicitly selected but unconfigured backend does not look healthy.

    See #78412.
    """
    rows: list[tuple[str, str, str]] = []
    try:
        from agent.web_search_registry import get_active_extract_provider, get_active_search_provider
        from tools.web_tools import _ensure_web_plugins_loaded, _provider_is_ready
        # Fresh process: bundled web providers only register during plugin discovery (idempotent, cheap).
        _ensure_web_plugins_loaded()
    except Exception:
        return rows
    for capability, getter in (("web search", get_active_search_provider), ("web extract", get_active_extract_provider)):
        try:
            provider = getter()
        except Exception:
            provider = None
        if provider is None:
            rows.append(("warn", capability, "(no provider selected or registered)"))
            continue
        name = getattr(provider, "name", None) or type(provider).__name__
        rows.append(("ok", capability, f"({name})") if _provider_is_ready(provider)
                    else ("warn", capability, f"({name} selected; provider not configured)"))
    return rows


def _apply_doctor_tool_availability_overrides(available: list[str], unavailable: list[dict]) -> tuple[list[str], list[dict]]:
    """Adjust runtime-gated tool availability for doctor diagnostics."""
    updated_available, updated_unavailable = list(available), []
    for item in unavailable:
        if not _is_kanban_worker_env_gate(item):
            updated_unavailable.append(item)
        elif "kanban" not in updated_available:
            updated_available.append("kanban")
    return updated_available, updated_unavailable


def _enabled_cli_toolsets_for_doctor() -> set[str] | None:
    """Return toolsets enabled for the CLI, or None if config resolution fails."""
    try:
        from hermes_cli.config import load_config
        from tools.toolsets import _get_platform_tools
        return {str(toolset) for toolset in _get_platform_tools(load_config() or {}, "cli")}
    except Exception:
        return None


# Toolsets gated by a multi-path setup (several providers / managed auth) declare no single
# `requires_env`, so the generic branch would call a missing credential a "system dependency".
# Name the real fix instead (#9516).
_TOOLSET_SETUP_HINTS: dict[str, str] = {
    "image_gen": "(image generation unavailable — check the provider selection and its key or SDK with 'hermes tools')",
}


def _setup_gated(item: dict) -> bool:
    return bool(item.get("missing_vars") or item.get("env_vars") or item.get("name") in _TOOLSET_SETUP_HINTS)


def _missing_api_key_toolsets_for_summary(unavailable: list[dict]) -> list[dict]:
    """Filter unavailable setup-gated toolsets (missing key OR setup hint) to those enabled for the CLI."""
    api_key_unavailable = [item for item in unavailable if _setup_gated(item)]
    enabled_toolsets = _enabled_cli_toolsets_for_doctor()
    return api_key_unavailable if enabled_toolsets is None else [i for i in api_key_unavailable if str(i.get("name") or "") in enabled_toolsets]


@doctor_check()
def _check_git_and_rg(should_fix: bool, f: Finding) -> None:
    staged_git = _pm_staged_command("git")
    if staged_git:
        git, git_detail, git_clt_stub = str(staged_git), "(pm store)", False
    else:
        git_res = inspect_git(cached=False)
        git, git_detail, git_clt_stub = git_res.executable, "", git_res.status == "clt_stub"
    rg, rg_detail = _doctor_tool("rg")
    if git_clt_stub:
        check_warn("git not found", "(optional — macOS /usr/bin/git stub requires Command Line Tools)")
        check_info("Install git: run `xcode-select --install` or `brew install git`")
    else:
        check_bool(git, ("git", git_detail), ("git not found", "(optional)"))
    if not check_bool(rg, ("ripgrep (rg)", f"{rg_detail} (faster file search)".strip()),
                      ("ripgrep (rg) not found", "(file search uses grep fallback)")):
        check_info(f"Install for faster search: {_system_package_install_cmd('ripgrep')}")


_BUILTIN_TERMINAL_BACKENDS = {"local", "docker", "modal", "managed_modal", "daytona", "vercel_sandbox", "ssh"}


def _check_docker_backend(terminal_env: str, running_in_container: bool, issues: list[str]) -> None:
    docker_exe = find_docker()
    if terminal_env == "docker":
        if not docker_exe:
            _fail_and_issue("Docker or Podman not installed", "(needed for the 'docker' terminal backend)",
                            "Install Docker or Podman, or run `hermes setup terminal` to switch backend.", issues)
        else:
            runtime = docker_runtime_name(docker_exe)
            hint = docker_runtime_start_hint(docker_exe)
            unreachable = (
                f"{runtime} daemon not running" if runtime == "Docker" else f"{runtime} not reachable")
            # `<cli> version` hits /version, which socket proxies (tecnativa) allow by default; `docker info`
            # needs /info and is commonly blocked, giving a false "daemon not running". The backend itself
            # probes with `<cli> version` too (environments/docker.py).
            _require(_run_ok([docker_exe, "version"], timeout=10),
                     (runtime, "(daemon running)" if runtime == "Docker" else "(reachable)"),
                     (unreachable, "(needed for the 'docker' terminal backend)"),
                     f"{hint[0].upper()}{hint[1:]}, or run `hermes setup terminal` to switch backend.", issues)
    elif docker_exe:
        check_ok(docker_runtime_name(docker_exe), "(optional)")
    elif _is_termux():
        check_info("Docker backend is not available inside Termux (expected on Android)")
    elif not running_in_container:  # in-container case already explained by the caller
        check_warn("Docker/Podman not found", "(optional)")


def _check_ssh_backend(issues: list[str]) -> None:
    ssh_host = os.getenv("TERMINAL_SSH_HOST")
    if not ssh_host:
        return _fail_and_issue("SSH host not configured", "(needed for the 'ssh' terminal backend)",
                               "run `hermes setup terminal` and enter the SSH host and user.", issues)
    ssh_user, ssh_port, ssh_key = (os.getenv(f"TERMINAL_SSH_{k}") for k in ("USER", "PORT", "KEY"))
    # ``--``: a destination starting with a dash is a (bad) host name, never an ssh option.
    target = [*(["-p", ssh_port] if ssh_port else []), *(["-i", os.path.expanduser(ssh_key)] if ssh_key else []),
              "--", f"{ssh_user}@{ssh_host}" if ssh_user else ssh_host]
    connect_opts, connect_secs = ssh_connect_timeout(target, default=5)
    cmd = ["ssh", *connect_opts, "-o", "BatchMode=yes", *target, "echo ok"]
    _require(_run_ok(cmd, timeout=max(15, connect_secs + 10), text=True, encoding='utf-8', errors='replace'),
             f"SSH connection to {ssh_host}", (f"SSH connection to {ssh_host}", ""), f"Check SSH configuration for {ssh_host}", issues)


def _require(cond, ok, bad, issue: str, issues: list[str]) -> None:
    """``check_ok(*ok)`` when *cond*, else ``check_fail(*bad)`` and record *issue*."""
    if not check_bool(cond, ok, bad, fail=True):
        issues.append(issue)


def _check_daytona_backend(issues: list[str]) -> None:
    _require(os.getenv("DAYTONA_API_KEY"), ("Daytona API key", "(configured)"),
             ("Daytona API key missing", "(needed for the 'daytona' terminal backend)"),
             "run `hermes setup terminal` (Daytona) to enter it.", issues)
    try:
        from daytona import Daytona
        check_ok("daytona SDK", "(installed)")
    except ImportError:
        _fail_and_issue("daytona SDK not installed", "(run hermes setup terminal)", "Run hermes setup terminal and select Daytona, then restart Hermes", issues)


def _check_vercel_backend(issues: list[str]) -> None:
    from terminal_backends.backends import _SUPPORTED_VERCEL_RUNTIMES
    runtime = os.getenv("TERMINAL_VERCEL_RUNTIME", "node24").strip() or "node24"
    supported = ", ".join(_SUPPORTED_VERCEL_RUNTIMES)
    _require(runtime in _SUPPORTED_VERCEL_RUNTIMES, ("Vercel runtime", f"({runtime})"),
             ("Vercel runtime unsupported", f"({runtime}; use {supported})"), f"Set TERMINAL_VERCEL_RUNTIME to one of: {supported}", issues)
    _require(os.getenv("TERMINAL_CONTAINER_DISK", "51200").strip() in {"", "0", "51200"},
             ("Vercel disk setting", "(uses platform default)"), ("Vercel custom disk unsupported", "(reset terminal.container_disk to 51200)"),
             "Vercel Sandbox does not support custom container_disk; use the shared default 51200", issues)
    _require(importlib.util.find_spec("vercel") is not None, ("vercel SDK", "(installed)"),
             ("vercel SDK not installed", "(run hermes setup terminal)"),
             "Run hermes setup terminal and select Vercel Sandbox, then restart Hermes", issues)
    auth_status = describe_vercel_auth()
    if auth_status.ok:
        check_ok("Vercel auth", f"({auth_status.label})")
    elif auth_status.gateway_refuses:
        _fail_and_issue("Vercel auth refused by the multi-profile gateway", f"({auth_status.label})",
                        "Set VERCEL_TOKEN, VERCEL_PROJECT_ID, and VERCEL_TEAM_ID in this profile's .env or secret source; "
                        "the gateway ignores VERCEL_OIDC_TOKEN", issues)
    elif auth_status.label.startswith("partial"):
        _fail_and_issue("Vercel auth incomplete", f"({auth_status.label})", "Set VERCEL_TOKEN, VERCEL_PROJECT_ID, and VERCEL_TEAM_ID together", issues)
    else:
        _fail_and_issue("Vercel auth not configured", f"({auth_status.label})", "Configure Vercel Sandbox auth with VERCEL_TOKEN, VERCEL_PROJECT_ID, and VERCEL_TEAM_ID", issues)
    if auth_status.gateway_unknown:
        check_warn("Vercel auth under the multi-profile gateway unknown", f"({auth_status.gateway_unknown})")
        issues.append("Fix the default profile's config.yaml so doctor can check the multi-profile gateway's Vercel auth")
    for line in auth_status.detail_lines:
        check_info(f"Vercel auth {line}")
    persistent = os.getenv("TERMINAL_CONTAINER_PERSISTENT", "true").lower() in {"1", "true", "yes", "on"}
    check_info("Vercel persistence: snapshot filesystem only; live processes do not survive sandbox recreation"
               if persistent else "Vercel persistence: ephemeral filesystem")


def _check_plugin_backend(terminal_env: str, issues: list[str]) -> None:
    try:
        from hermes_cli.plugins import discover_plugins
        discover_plugins()
        from agent.terminal_env_registry import get_provider
        provider = get_provider(terminal_env)
    except Exception:
        provider = None
    if provider is None:
        return _fail_and_issue(f"Unknown terminal backend '{terminal_env}'", "(no built-in or plugin backend by that name)",
                               "Fix terminal.backend in config.yaml, or install/enable the plugin that provides it", issues)
    for ok, label, detail in provider.doctor_checks():
        _require(ok, (label, detail), (label, detail), detail.strip("()"), issues)


_BACKEND_CHECKS = {"ssh": _check_ssh_backend, "daytona": _check_daytona_backend, "vercel_sandbox": _check_vercel_backend}


def _dry_run_pod_template(kcfg, namespace, core_api, issues) -> None:
    """Ask the API server to validate the rendered session Pod without creating it."""
    from terminal_backends.kubernetes import PodProvisioner, STRICT_FIELD_VALIDATION, api_call
    try:
        body = PodProvisioner(kcfg, namespace, api=core_api).pod_manifest("doctor")
    except Exception as exc:
        return _fail_and_issue("kubernetes pod template unrenderable", f"({exc})",
                               "Fix terminal.kubernetes.spec in config.yaml", issues)
    from kubernetes.client.exceptions import ApiException
    try:
        api_call(core_api.create_namespaced_pod, namespace=namespace, body=body,
                 dry_run="All", **STRICT_FIELD_VALIDATION)
    except ApiException as exc:
        if exc.status in (400, 403, 422):
            _fail_and_issue("kubernetes pod template rejected", f"({exc.status} {exc.reason})",
                            "Fix terminal.kubernetes.spec or the cluster admission policy", issues)
        else:
            check_warn("kubernetes pod template dry-run skipped", f"({exc.status} {exc.reason})")
    except Exception as exc:
        check_warn("kubernetes pod template dry-run skipped", f"({exc})")
    else:
        check_ok("kubernetes pod template", "(accepted with fieldValidation=Strict)")


def _check_kubernetes_backend(issues: list[str]) -> None:
    if importlib.util.find_spec("kubernetes") is None:
        return _fail_and_issue("kubernetes client not installed", "",
                               "Install hermes-agent[kubernetes]", issues)
    from terminal_backends.kubernetes import (
        STRICT_FIELD_VALIDATION, api_call, load_core_api, merge_kubernetes_config,
        resolve_namespace, resolve_provisioner_kind,
    )
    from tools.terminal_tool import _get_env_config
    kcfg = merge_kubernetes_config(_get_env_config().get("kubernetes"))
    try:
        resolve_provisioner_kind(kcfg)
        core_api = load_core_api(kcfg)
        namespace = resolve_namespace(kcfg)
    except Exception as exc:
        return _fail_and_issue("kubernetes backend unavailable", f"({exc})",
                               "Check terminal.kubernetes configuration", issues)
    from kubernetes import client as k8s_client
    auth = k8s_client.AuthorizationV1Api(core_api.api_client)
    for group, resource, verb in (
        ("", "pods", "create"), ("", "pods", "get"), ("", "pods", "delete"),
        ("", "pods/exec", "get"), ("", "pods/exec", "create"),
    ):
        review = k8s_client.V1SelfSubjectAccessReview(
            spec=k8s_client.V1SelfSubjectAccessReviewSpec(
                resource_attributes=k8s_client.V1ResourceAttributes(
                    namespace=namespace, group=group, resource=resource, verb=verb)))
        result = api_call(auth.create_self_subject_access_review, review, **STRICT_FIELD_VALIDATION)
        if getattr(result.status, "allowed", False):
            check_ok(f"RBAC {verb} {resource}", f"(in {namespace})")
        else:
            _fail_and_issue(f"RBAC {verb} {resource}", "(denied)",
                            f"Grant {verb} on {resource} in {namespace}", issues)
    _dry_run_pod_template(kcfg, namespace, core_api, issues)


@doctor_check()
def _check_terminal_backend(should_fix: bool, f: Finding) -> None:
    """Docker/SSH/Daytona/Vercel/plugin terminal backends, gated on TERMINAL_ENV."""
    terminal_env = os.getenv("TERMINAL_ENV", "local")
    try:
        from hermes_constants import is_container as _is_container
        running_in_container = _is_container()
    except Exception:
        running_in_container = False
    # In our container docker-in-docker isn't set up, so local is intended: skip the noisy "Docker/Podman not found"
    # warning. An explicit TERMINAL_ENV=docker (mounted docker.sock) still gets checked.
    if running_in_container and terminal_env != "docker":
        check_info("Running inside a container — using local terminal backend (docker-in-docker is not configured by default)")
        terminal_env = "local"
    _check_docker_backend(terminal_env, running_in_container, f.issues)
    if terminal_env in _BACKEND_CHECKS:
        _BACKEND_CHECKS[terminal_env](f.issues)
    elif terminal_env == "kubernetes":
        _check_kubernetes_backend(f.issues)
    elif terminal_env not in _BUILTIN_TERMINAL_BACKENDS:
        _check_plugin_backend(terminal_env, f.issues)


def _chromium_not_needed_reason() -> str:
    """Why this profile's config needs no local Chromium (``""`` when it does). Config-only, no I/O: a CDP
    override attaches to the user's browser, Lightpanda is its own engine, and a cloud provider hosts one."""
    from hermes_cli.config import cfg_get, load_config_readonly

    config = load_config_readonly()
    if os.environ.get("BROWSER_CDP_URL") or cfg_get(config, "browser", "cdp_url"):
        return "a CDP override is set"
    if str(cfg_get(config, "browser", "engine") or "").strip().lower() == "lightpanda":
        return "browser.engine is lightpanda"
    provider = str(cfg_get(config, "browser", "cloud_provider") or "").strip().lower()
    return f"cloud provider {provider} is selected" if provider not in ("", "local") else ""


def _chromium_installs_on_first_use() -> bool:
    try:
        from browser.launcher import chromium_installs_on_first_use
    except ImportError:  # a broken browser module is surfaced by the tool-availability rows
        return False
    return chromium_installs_on_first_use()


def _check_chromium(should_fix: bool) -> None:
    """The Chromium browser_exec launches for a local session (``chromium_executable()``: browser.executable_path,
    pm, the Docker image's baked build, a Termux system build). Only --fix may acquire it through PM."""
    import pm
    from hermes_cli.browser_runtime import chromium_executable, chromium_missing_hint, resolved_chromium_executable

    # A pinned browser.executable_path, even a missing one, is the user's choice: never install over it.
    if should_fix and not chromium_executable() and not _is_termux():
        try:
            pm.ensure("chromium", explicit=True)
        except (RuntimeError, OSError) as exc:  # pm.InstallError, a download or worker failure
            check_warn("Chromium install failed", f"({exc})")
    found = resolved_chromium_executable()
    if found:
        check_ok("Chromium", f"({found})")
    elif reason := _chromium_not_needed_reason():
        check_info(f"Chromium not installed (not needed: {reason})")
    elif not should_fix and _chromium_installs_on_first_use():
        check_info("Chromium not installed yet (downloads on first browser use; `hermes doctor --fix` installs it now)")
    else:
        check_warn("Chromium not installed", "(browser_exec cannot start a local browser)")
        check_info(chromium_missing_hint())


def _check_lightpanda() -> None:
    """Lightpanda engine (browser.engine); browser_exec spawns ``lightpanda serve`` itself."""
    try:
        from browser.lightpanda import (
            LIGHTPANDA_INSTALL_HINT, find_lightpanda_binary, lightpanda_engine_status, using_lightpanda_engine)
    except ImportError:  # a broken browser module is surfaced by the tool-availability rows
        return
    # using_lightpanda_engine() is a cached config read — a failure there is exceptional, not hidden.
    if not using_lightpanda_engine():
        return
    try:
        used, reason = lightpanda_engine_status()
    except Exception as e:
        used, reason = False, f"status check failed: {e}"
    if not used:
        check_warn("browser.engine=lightpanda is shadowed", f"({reason})")
        check_info("Fix: pick Lightpanda in `hermes tools` → Browser Automation, or set browser.engine: auto")
    elif not check_bool(find_lightpanda_binary(), ("Lightpanda", f"({reason})"),
                        ("Lightpanda selected but binary not found", "(browser tools will fail until it is installed)")):
        check_info(LIGHTPANDA_INSTALL_HINT)


@doctor_check()
def _check_node_and_browser(should_fix: bool, f: Finding) -> None:
    """Node.js, the Chromium browser_exec launches, Lightpanda engine."""
    # Only PM's Node counts; Termux's APT distribution is the one that relies on `pkg install nodejs`.
    if _pm_tool_path("node") or (_is_termux() and _safe_which("node")):
        check_ok("Node.js")
    elif _is_termux():
        check_info("Node.js not found (optional; install on Termux with: pkg install nodejs)")
    else:
        check_warn("Node.js not found", "(optional; run: hermes pm install node)")
    _check_chromium(should_fix)
    _check_lightpanda()


def _plural(n: int) -> str:
    return "vulnerability" if n == 1 else "vulnerabilities"


def _audit_one(tool: str, cwd, label: str, audit_extra: list[str], manual_issues: list[str]) -> None:
    """Run one `pnpm audit --json` / `npm audit --json` and report; any failure is silently skipped.

    Every row here audits a tree whose versions come from a COMMITTED lockfile
    (the frozen install every `hermes update` runs reifies exactly that state),
    so a local `audit --fix` never persists — the next update's deterministic
    install restores the pinned (vulnerable) versions and the finding reappears.
    The durable remedy in every case is a lockfile bump on main (update
    `pnpm-lock.yaml` / `package-lock.json` and ship it); the doctor therefore
    never prescribes a local mutating fix command. See #116774.
    """
    import json
    from hermes_constants import with_hermes_node_path
    from pm.packages import pnpm_env
    env = with_hermes_node_path()
    if audit_extra:  # pnpm rows: its state and metadata cache stay Hermes-owned, not in the user's XDG dirs
        env = pnpm_env(env)
    try:
        # Resolved absolute path so Windows can execute npm.cmd (CreateProcessW can't run bare .cmd names).
        audit_result = subprocess.run([tool, "audit", "--json", *audit_extra], cwd=str(cwd),
                                      capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=30,
                                      env=env, check=False)
        # A failed audit (no lockfile, registry without the audit endpoint) prints its error to stderr
        # or as JSON without counts: never report that as "no known vulnerabilities".
        counts = json.loads(audit_result.stdout)["metadata"]["vulnerabilities"]
        critical, high, moderate = (counts.get(k, 0) for k in ("critical", "high", "moderate"))
        total = critical + high + moderate
        workspace_scoped = bool(audit_extra) and audit_extra[-1] != "."
        if total == 0:
            check_ok(f"{label} deps", "(no known vulnerabilities)")
        elif critical > 0 or high > 0:
            remedy = ("fix is an upstream lockfile bump — a local manual fix does not persist"
                      " (the next `hermes update` reinstalls from the committed lockfile)")
            check_warn(f"{label} deps", f"({critical} critical, {high} high, {moderate} moderate — {remedy})")
            if workspace_scoped:
                check_info("  ^ workspace audit includes runtime and build dependencies")
            else:
                lockfile = "pnpm-lock.yaml" if audit_extra else "package-lock.json"
                check_info(f"  ^ runtime dependency tree; report/pin the fix in {lockfile} — see #116774")
            manual_issues.append(
                f"{label} has {total} npm {_plural(total)}; wait for an upstream lockfile fix, then update "
                "your installation (Docker: pull a rebuilt image; recreating the same image restores the same dependencies)"
            )
        else:
            check_ok(f"{label} deps", f"({moderate} moderate {_plural(moderate)})")
    except Exception:
        pass


@doctor_check()
def _check_npm_audit(should_fix: bool, f: Finding) -> None:
    """pnpm audit per installed workspace (root, web, ui-tui); npm audit for the WhatsApp bridge.

    The workspaces are audited one --filter each, so the desktop app's tree (Electron, node-pty, ...) is
    never part of a routine check (#38772). The WhatsApp bridge may live under a writable HERMES_HOME
    mirror rather than the (possibly read-only) Docker install tree, hence the shared resolver.
    """
    from hermes_cli.doctor import PROJECT_ROOT
    staged = _pm_tool_path("npm")
    npm_bin = str(staged) if staged else (_safe_which("npm") if _is_termux() else None)
    # Termux has no pnpm: nothing installs the JS workspaces on device.
    pnpm_bin = _pm_tool_path("pnpm")
    try:
        # Read-only lookup: doctor must not write-probe a sealed bundle or mirror scripts into HERMES_HOME.
        from gateway.platforms.whatsapp_common import locate_whatsapp_bridge_dir
        whatsapp_bridge_dir = locate_whatsapp_bridge_dir(project_root=PROJECT_ROOT)
    except Exception:
        whatsapp_bridge_dir = PROJECT_ROOT / "scripts" / "whatsapp-bridge"
    for tool, tree, label, audit_extra in (
        # The root package.json itself (js-yaml, semver, eslint tooling). See #122223.
        (pnpm_bin, PROJECT_ROOT, "Root npm package", ["--filter", "."]),
        # `{./X}...`: the workspace and the sibling workspaces it depends on (apps/shared, hermes-ink).
        (pnpm_bin, PROJECT_ROOT / "web", "web workspace", ["--filter", "{./web}..."]),
        (pnpm_bin, PROJECT_ROOT / "ui-tui", "ui-tui workspace", ["--filter", "{./ui-tui}..."]),
        (npm_bin, whatsapp_bridge_dir, "WhatsApp bridge", []),
    ):
        # Only installed trees: pnpm links each installed workspace's own node_modules.
        if tool and (tree / "node_modules").exists():
            _audit_one(str(tool), PROJECT_ROOT if audit_extra else tree, label, audit_extra, f.manual_issues)
    if _is_termux():
        check_info("Termux compatibility fallbacks:")
        for note in _TERMUX_INSTALL_ALL_FALLBACK_NOTES:
            check_info(note)


@doctor_check("Could not check tool availability", "({e})")
def _check_tool_availability(should_fix: bool, f: Finding) -> None:
    from hermes_cli.doctor import PROJECT_ROOT
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from tools.schemas import check_tool_availability
    available, unavailable = _apply_doctor_tool_availability_overrides(*check_tool_availability())
    # Web is split into search/extract readiness rows so an explicitly
    # selected but unconfigured backend cannot look healthy.
    web_rows = []
    # See #78412.
    if "web" in available or any(item.get("name") == "web" for item in unavailable):
        web_rows = _doctor_web_capability_rows()
        if web_rows:
            available = [tid for tid in available if tid != "web"]
            unavailable = [item for item in unavailable if item.get("name") != "web"]
    for tid in available:
        check_ok(tid, _doctor_tool_availability_detail(tid))
    for status, label, detail in web_rows:
        (check_ok if status == "ok" else check_warn)(label, detail)
    for item in unavailable:
        env_vars = item.get("missing_vars") or item.get("env_vars") or []
        detail = f"(missing {', '.join(env_vars)})" if env_vars else _TOOLSET_SETUP_HINTS.get(item["name"], "(system dependency not met)")
        check_warn(item["name"], detail)
    # Only toolsets enabled for the CLI count toward the summary; default-off or
    # disabled toolsets may warn above but must not pollute it.
    api_disabled = _missing_api_key_toolsets_for_summary(unavailable)
    if api_disabled or any(status != "ok" for status, _, _ in web_rows):
        f.issues.append("Run 'hermes setup' to configure missing API keys for full tool access")
    _warn_partially_stripped_toolsets(f)


def _warn_partially_stripped_toolsets(f: Finding) -> None:
    """An enabled CLI toolset that agent.disabled_toolsets cuts down still reads as available above;
    name the missing tools and the entry removing them (#134593)."""
    from hermes_cli.config import load_config
    from hermes_cli.tools_config import toolsets_partially_stripped
    from tools.toolsets import _get_platform_tools
    config = load_config() or {}
    for ts, (tools, by, hint) in toolsets_partially_stripped(config, _get_platform_tools(config, "cli")).items():
        check_warn(f"{ts} (partly disabled)", f"({', '.join(tools)} removed by agent.disabled_toolsets: {', '.join(by)})")
        f.issues.append(f"{ts}: {hint[0].upper()}{hint[1:]} {', '.join(tools)}")
