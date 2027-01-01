"""Terminal-backend setup wizard (local/docker/modal/daytona/vercel/ssh/plugin).
setup.py names are resolved through the module object so test patches on ``hermes_cli.setup.<name>``
take effect; setup.py re-exports the public entry points."""

import json
import logging
import os
from pathlib import Path
from tools import tool_backend_helpers

logger = logging.getLogger("hermes_cli.setup")

from hermes_cli.config_defaults import DEFAULT_SANDBOX_IMAGE as _SANDBOX_IMAGE, DEFAULT_VERCEL_IMAGE
from hermes_cli.terminal_env import DAYTONA_LANGUAGES
_RUN_KW = dict(capture_output=True, text=True, encoding="utf-8", errors="replace")


def _prompt_vercel_sandbox_settings(config: dict):
    """Prompt for Vercel Sandbox settings without exposing unsupported disk sizing."""
    terminal = config.setdefault("terminal", {})
    _setup._info(None, "Vercel Sandbox settings:", "  Filesystem persistence uses Vercel snapshots.",
                 "  Snapshots restore files only; live processes do not continue after sandbox recreation.")
    current_image = terminal.get("vercel_image") or DEFAULT_VERCEL_IMAGE
    image = _setup.prompt("  Image (Vercel managed image or VCR repository[:tag])", current_image).strip() or current_image
    terminal["vercel_image"] = image
    _setup.save_env_value("TERMINAL_VERCEL_IMAGE", image)
    if terminal.get("vercel_runtime"):
        # Vercel deprecated runtimes; a pinned one still wins over the image until the user clears it.
        _setup.print_warning(f"terminal.vercel_runtime={terminal['vercel_runtime']!r} is deprecated by Vercel and "
                             "overrides the image; unset it to use the image above.")
    persist_label = "yes" if terminal.get("container_persistent", True) else "no"
    persist = _setup.prompt("  Persist filesystem with snapshots? (yes/no)", persist_label).lower()
    terminal["container_persistent"] = persist in {"yes", "true", "y", "1"}
    # (key, prompt label, default, parser) — unparseable input leaves the value untouched.
    for key, label, default, parse in (
        ("container_cpu", "  CPU cores", 1, float),
        ("container_memory", "  Memory in MB (5120 = 5GB)", 5120, int)):
        try:
            terminal[key] = parse(_setup.prompt(label, str(terminal.get(key, default))))
        except ValueError:
            pass
    if terminal.get("container_disk", 51200) not in {0, 51200}:
        _setup.print_warning(
            "Vercel Sandbox does not support custom disk sizing; resetting container_disk to 51200.")
    terminal["container_disk"] = 51200
    _setup._info(None, "Vercel authentication:", "  Use a long-lived Vercel access token plus project/team IDs.")
    linked = _read_nearest_vercel_project()
    if linked:
        _setup.print_info("  Found defaults in nearest .vercel/project.json.")
    _setup.remove_env_value("VERCEL_OIDC_TOKEN")
    # (label, env var, linked-project fallback key, secret) — prompted in order, saved when non-empty.
    for label, env_var, linked_key, secret in (
        ("    Vercel access token", "VERCEL_TOKEN", None, True),
        ("    Vercel project ID", "VERCEL_PROJECT_ID", "projectId", False),
        ("    Vercel team ID", "VERCEL_TEAM_ID", "orgId", False)):
        default = _setup.get_env_value(env_var) or (linked.get(linked_key, "") if linked_key else "")
        value = _setup.prompt(label, default, password=secret)
        if value:
            _setup.save_env_value(env_var, value)


def _read_nearest_vercel_project(start: Path | None = None) -> dict[str, str]:
    """Read project/team defaults from the nearest Vercel link file."""
    current = (start or Path.cwd()).resolve()
    if current.is_file():
        current = current.parent
    for directory in (current, *current.parents):
        project_file = directory / ".vercel" / "project.json"
        if not project_file.exists():
            continue
        try:
            data = json.loads(project_file.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError):
            return {}
        if not isinstance(data, dict):
            return {}
        return {key: data[key] for key in ("projectId", "orgId")
                if isinstance(data.get(key), str) and data[key].strip()}
    return {}


def _prompt_secret_env(label: str, env_var: str, *, confirm_msg: str = "") -> None:
    """Prompt for a secret and persist it to .env when non-empty."""
    value = _setup.prompt(label, password=True)
    if value:
        _setup.save_env_value(env_var, value)
        if confirm_msg:
            _setup.print_success(confirm_msg)


def _existing_secret_keeps(env_var: str, label: str, question: str) -> bool:
    """True when ``env_var`` is already set and the user declines to update it."""
    if not _setup.get_env_value(env_var):
        return False
    _setup.print_info(f"  {label}: already configured")
    return not _setup.prompt_yes_no(question, False)


def _ensure_sdk(extra: str) -> None:
    """Enable a declared SDK extra without mutating the running interpreter."""
    import pm

    try:
        __import__(extra)
    except ImportError:
        _setup.print_info(f"Installing {extra} SDK...")
        try:
            pm.sync_venv([extra], explicit=True)
        except (pm.InstallError, OSError, ValueError) as exc:
            _setup.print_warning(f"Install failed: {exc}")
            _setup.print_info("Retry with: hermes setup terminal")
        else:
            _setup.print_success(f"{extra} SDK installed. Restart Hermes to use it.")


def _report_binary(found: str | None, missing: str, install_hint: str, found_prefix: str = "Found: ") -> None:
    if found:
        _setup.print_info(f"{found_prefix}{found}")
    else:
        _setup.print_warning(missing)
        _setup.print_info(install_hint)


def _setup_backend_local(config: dict) -> None:
    _setup.print_success("Terminal backend: Local")
    _setup.print_info("Commands run directly on this machine.")
    # Gateway cwd defaults to home; sudo stays off. Both configurable via `hermes setup terminal`.
    config["terminal"].setdefault("cwd", str(Path.home()))


def find_docker() -> str | None:
    # Deferred: terminal_backends.docker is heavy and this module loads on every hermes_cli.setup import.
    from terminal_backends.docker import find_docker as _find_docker
    return _find_docker()


def _setup_backend_docker(config: dict) -> None:
    from terminal_backends.docker import docker_runtime_name
    _setup.print_success("Terminal backend: Docker / Podman")
    docker_exe = find_docker()
    _report_binary(docker_exe, "Docker or Podman not found in PATH!",
                   "Install Docker: https://docs.docker.com/get-docker/ "
                   "or Podman: https://podman.io/docs/installation",
                   f"{docker_runtime_name(docker_exe)} found: " if docker_exe else "")
    # Image and resource limits use defaults; tune via `hermes setup terminal`.
    config["terminal"].setdefault("docker_image", _SANDBOX_IMAGE)
    _setup._info(None, "Docker sandboxes can be protected with the egress credential firewall.",
                 "It routes sandbox traffic through iron-proxy so containers receive "
                 "proxy tokens instead of real API keys.",
                 "   Docker only for now; Modal, SSH, Daytona and plugin backends are not wired yet.")
    if _setup.prompt_yes_no("  Enable egress firewall for Docker sandboxes?", False):
        proxy_cfg = config.setdefault("proxy", {})
        proxy_cfg["enabled"] = True
        proxy_cfg.setdefault("enforce_on_docker", True)
        _setup.print_success("Egress firewall enabled in config")
        _setup.print_info(
            "Run `hermes egress setup` then `hermes egress start` to mint tokens and launch the proxy.")
    else:
        _setup.print_info("Skipping egress firewall. You can enable it later with `hermes egress setup`.")


def _setup_backend_modal(config: dict) -> None:
    _setup.print_success("Terminal backend: Modal")
    _setup.print_info("Serverless cloud sandboxes. Each session gets its own container.")
    from tools.managed_tool_gateway import is_managed_tool_gateway_ready
    from tools.tool_backend_helpers import coerce_modal_mode
    from hermes_cli import nous_subscription
    managed_modal_available = bool(
        tool_backend_helpers.managed_nous_tools_enabled()
        and nous_subscription.get_nous_subscription_features(config).nous_auth_present
        and is_managed_tool_gateway_ready("modal"))
    modal_mode = coerce_modal_mode(_setup.cfg_get(config, "terminal", "modal_mode"))
    use_managed_modal = False
    if managed_modal_available:
        # Default to the configured mode; when unset, to "direct" only if Modal creds exist.
        default_idx = {"managed": 0, "direct": 1}.get(modal_mode, 1 if _setup.get_env_value("MODAL_TOKEN_ID") else 0)
        use_managed_modal = _setup.prompt_choice(
            "Select how Modal execution should be billed:",
            ["Use my Nous subscription", "Use my own Modal account"], default_idx) == 0
    if use_managed_modal:
        config["terminal"]["modal_mode"] = "managed"
        _setup.print_info("Modal execution will use the managed Nous gateway and bill to your subscription.")
        if _setup.get_env_value("MODAL_TOKEN_ID") or _setup.get_env_value("MODAL_TOKEN_SECRET"):
            _setup.print_info(
                "Direct Modal credentials are still configured, but this backend is pinned to managed mode.")
        return
    config["terminal"]["modal_mode"] = "direct"
    _setup.print_info("Requires a Modal account: https://modal.com")
    _ensure_sdk("modal")
    _setup._info(None, "Modal authentication:", "  Get your token at: https://modal.com/settings")
    if _existing_secret_keeps("MODAL_TOKEN_ID", "Modal token", "  Update Modal credentials?"):
        return
    _prompt_secret_env("    Modal Token ID", "MODAL_TOKEN_ID")
    _prompt_secret_env("    Modal Token Secret", "MODAL_TOKEN_SECRET")


def _prompt_daytona_number(terminal: dict, key: str, label: str, default: int) -> None:
    current = terminal.get(key, default)
    try:
        value = int(_setup.prompt(f"  {label}", str(current)))
        if value < (1 if key.startswith("container_") else 0):
            raise ValueError
    except ValueError:
        _setup.print_warning(f"Invalid value for {key}. Keeping {current}.")
        return
    terminal[key] = value


def _prompt_daytona_source(terminal: dict) -> None:
    snapshot = _setup.prompt_choice(
        "Create new Daytona sandboxes from", ["Docker image", "Existing Daytona snapshot"],
        int(terminal.get("daytona_create_mode") == "snapshot")) == 1
    terminal["daytona_create_mode"] = "snapshot" if snapshot else "image"
    if snapshot:
        name = _setup.prompt("  Snapshot name", terminal.get("daytona_snapshot", "")).strip()
        while not name:
            _setup.print_warning("Snapshot mode requires a Daytona snapshot name.")
            name = _setup.prompt("  Snapshot name").strip()
        terminal["daytona_snapshot"] = name
        _setup.print_info("  The snapshot defines CPU, memory, disk and GPU resources.")
        return
    image = terminal.get("daytona_image") or _SANDBOX_IMAGE
    terminal["daytona_image"] = _setup.prompt("  Sandbox image", image).strip() or image
    for key, label, default in (
        ("container_cpu", "CPU cores", 1), ("container_memory", "Memory in MiB", 5120),
        ("container_disk", "Disk in MiB (maximum 10240)", 10240), ("daytona_gpu", "GPUs", 0),
    ):
        _prompt_daytona_number(terminal, key, label, default)
    if terminal.get("daytona_gpu"):
        _setup.print_warning("Daytona deletes GPU sandboxes when they stop.")


def _setup_backend_daytona(config: dict) -> None:
    _setup.print_success("Terminal backend: Daytona")
    _setup._info("Cloud sandboxes with optional filesystem persistence.",
                 "Sign up at: https://daytona.io")
    _ensure_sdk("daytona")
    print()
    had_key = bool(_setup.get_env_value("DAYTONA_API_KEY"))
    if not _existing_secret_keeps("DAYTONA_API_KEY", "Daytona API key", "  Update API key?"):
        _prompt_secret_env("    Daytona API key", "DAYTONA_API_KEY",
                           confirm_msg="    Updated" if had_key else "    Configured")
    terminal = config.setdefault("terminal", {})
    _prompt_daytona_source(terminal)
    languages = ("", *DAYTONA_LANGUAGES)
    language = str(terminal.get("daytona_language", "")).lower()
    terminal["daytona_language"] = languages[_setup.prompt_choice(
        "  Sandbox language", ["SDK default", *DAYTONA_LANGUAGES],
        languages.index(language) if language in languages else 0)]
    scopes = ("task", "profile", "global", "legacy")
    scope = terminal.get("daytona_name_scope")
    terminal["daytona_name_scope"] = scopes[_setup.prompt_choice(
        "  Sandbox name scope",
        ["Task", "Profile and task", "Global (shared across tasks)", "Legacy (hermes-<task>)"],
        scopes.index(scope) if scope in scopes else 0)]
    if terminal["daytona_name_scope"] != "legacy":
        terminal["daytona_name_prefix"] = _setup.prompt(
            "  Sandbox name prefix", terminal.get("daytona_name_prefix") or "hermes")
    _prompt_daytona_number(terminal, "daytona_auto_stop_interval", "Auto-stop after idle minutes (0 disables)", 0)
    terminal["daytona_ephemeral"] = _setup.prompt_yes_no(
        "  Delete the sandbox as soon as it stops?", terminal.get("daytona_ephemeral", False))
    if not terminal["daytona_ephemeral"] and not (terminal["daytona_create_mode"] == "image" and terminal.get("daytona_gpu")):
        for action in ("archive", "delete"):
            _prompt_daytona_number(terminal, f"daytona_auto_{action}_interval",
                                   f"Auto-{action} after stopped minutes (0 uses Daytona default)", 0)
    terminal["daytona_network_block_all"] = _setup.prompt_yes_no(
        "  Block all network access?", terminal.get("daytona_network_block_all", False))
    terminal["daytona_network_allow_list"] = _setup.prompt(
        "  Network allow list (comma-separated CIDR ranges)", terminal.get("daytona_network_allow_list", ""))
    _setup.print_info("  Configure volume mounts and optional project upload in config.yaml under terminal.")


def _setup_backend_vercel(config: dict) -> None:
    _setup.print_success("Terminal backend: Vercel Sandbox")
    _setup._info("Cloud microVM sandboxes with snapshot-backed filesystem persistence.",
                 "Requires the optional Vercel SDK (installed through Hermes PM).")
    _ensure_sdk("vercel")
    _prompt_vercel_sandbox_settings(config)


def _setup_backend_ssh(config: dict) -> None:
    _setup.print_success("Terminal backend: SSH")
    _setup.print_info("Run commands on a remote machine via SSH.")
    # (label, env var, fallback default when .env is empty); the port is only saved when not 22.
    fields = (
        ("  SSH host (hostname or IP)", "TERMINAL_SSH_HOST", ""),
        ("  SSH user", "TERMINAL_SSH_USER", os.getenv("USER", "")),
        ("  SSH port", "TERMINAL_SSH_PORT", "22"),
        ("  SSH private key path", "TERMINAL_SSH_KEY", str(Path.home() / ".ssh" / "id_rsa")))
    values = []
    for label, env_var, default in fields:
        value = _setup.prompt(label, _setup.get_env_value(env_var) or default)
        values.append(value)
        if value and (env_var != "TERMINAL_SSH_PORT" or value != "22"):
            _setup.save_env_value(env_var, value)
        elif env_var == "TERMINAL_SSH_PORT" and value == "22":
            # Answering the default must undo a previously saved non-default port:
            # skipping the save alone would leave the stale value in .env.
            _setup.remove_env_value(env_var)
    host, user, port, ssh_key = values
    if host and _setup.prompt_yes_no("  Test SSH connection?", True):
        _setup.print_info("  Testing connection...")
        import subprocess
        from terminal_backends.remote_common import ssh_connect_timeout  # health: allow PLC0415 -- importing the backends writes to the home; only this test needs them
        target = [*(["-i", ssh_key] if ssh_key else []), *(["-p", port] if port and port != "22" else []),
                  # ``--``: a destination starting with a dash is a (bad) host name, never an ssh option.
                  "--", f"{user}@{host}" if user else host]
        connect_opts, connect_secs = ssh_connect_timeout(target, default=5)
        ssh_cmd = ["ssh", "-o", "BatchMode=yes", *connect_opts, *target, "echo ok"]
        result = subprocess.run(ssh_cmd, timeout=max(10, connect_secs + 5), **_RUN_KW, check=False)
        if result.returncode == 0:
            _setup.print_success("  SSH connection successful!")
        else:
            _setup.print_warning(f"  SSH connection failed: {result.stderr.strip()}")
            _setup.print_info("  Check your SSH key and host settings.")


def _setup_backend_plugin(config: dict, backend: str) -> None:
    try:
        from agent.terminal_env_registry import get_provider
        provider = get_provider(backend)
        _setup.print_success(f"Terminal backend: {provider.display_name}")
        for line in provider.setup_instructions():
            _setup.print_info(line)
        from hermes_cli.plugin_sdk.cli import terminal_ui
        provider.post_setup_with_ui(terminal_ui())
    except Exception as exc:
        _setup.print_warning(f"Backend plugin setup hook failed: {exc}")


_BUILTIN_TERMINAL_BACKENDS = [
    ("local", "Local - run directly on this machine (default)"),
    ("docker", "Docker/Podman - isolated container with configurable resources"),
    ("modal", "Modal - serverless cloud sandbox"), ("ssh", "SSH - run on a remote machine"),
    ("daytona", "Daytona - persistent cloud development environment"),
    ("vercel_sandbox", "Vercel Sandbox - cloud microVM with snapshot filesystem persistence")]
_TERMINAL_BACKEND_SETUP = {
    "local": _setup_backend_local, "docker": _setup_backend_docker, "modal": _setup_backend_modal,
    "daytona": _setup_backend_daytona, "vercel_sandbox": _setup_backend_vercel, "ssh": _setup_backend_ssh}
# Backend -> env var mirrored from config after setup (config.yaml is the source of truth, but
# terminal_tool reads these from .env).
_BACKEND_ENV_MIRROR = {"modal": ("TERMINAL_MODAL_MODE", "modal_mode", "auto"),
                       "vercel_sandbox": ("TERMINAL_VERCEL_IMAGE", "vercel_image", DEFAULT_VERCEL_IMAGE)}


def setup_terminal_backend(config: dict):
    """Configure the terminal execution backend."""
    _setup.print_header("Terminal Backend")
    _setup._info("Choose where Hermes runs shell commands and code.",
                 "This affects tool execution, file access, and isolation.",
                 f"   Guide: {_setup._DOCS_BASE}/user-guide/configuration#terminal-backend-configuration", None)
    current_backend = _setup.cfg_get(config, "terminal", "backend", default="local")
    backends = list(_BUILTIN_TERMINAL_BACKENDS)
    # Plugin-registered backends (~/.hermes/plugins/). Fail-soft: a broken plugin must not take
    # the wizard down.
    plugin_backend_names = []
    try:
        from hermes_cli.plugins import discover_plugins
        discover_plugins()  # idempotent — plugin state may not be loaded yet
        from agent.terminal_env_registry import list_providers
        for provider in list_providers():
            pname = provider.name.strip().lower()
            backends.append((pname, f"{provider.display_name} - {provider.description}"))
            plugin_backend_names.append(pname)
    except Exception:
        pass
    terminal_choices = [label for _, label in backends] + [f"Keep current ({current_backend})"]
    terminal_idx = _setup.prompt_choice("Select terminal backend:", terminal_choices, len(backends))
    if terminal_idx == len(backends):
        _setup.print_info(f"Keeping current backend: {current_backend}")
        return
    selected_backend = backends[terminal_idx][0] if 0 <= terminal_idx < len(backends) else None
    config.setdefault("terminal", {})["backend"] = selected_backend
    # Plugin names shadow only the ssh built-in (dispatch order of the original chain).
    handler = _TERMINAL_BACKEND_SETUP.get(selected_backend)
    if handler is not None and (selected_backend != "ssh" or selected_backend not in plugin_backend_names):
        handler(config)
    elif selected_backend in plugin_backend_names:
        _setup_backend_plugin(config, selected_backend)
    _setup.save_env_value("TERMINAL_ENV", selected_backend)
    if selected_backend in _BACKEND_ENV_MIRROR:
        env_var, key, default = _BACKEND_ENV_MIRROR[selected_backend]
        _setup.save_env_value(env_var, config["terminal"].get(key, default))
    _setup.save_config(config)
    print()
    _setup.print_success(f"Terminal backend set to: {selected_backend}")


import hermes_cli.setup as _setup
