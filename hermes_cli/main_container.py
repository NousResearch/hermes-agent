"""NixOS container mode: route a ``hermes`` invocation into the managed container (``main()``)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys

from hermes_cli.env_loader import dotenv_lookup_from, dotenv_publication_lock, dotenv_publication_record

# ``.container-mode`` lives in HERMES_HOME, which the container itself can write. Its values therefore only
# select among runtimes the NixOS module offers (``container.backend``), resolved by bare name on the PATH
# this process was launched with, and fill argv slots where they cannot be read as options of that runtime.
# The home's ``.env`` is loaded before routing and sits in the same directory, so neither the lookup nor the
# runtime sees what it published (PATH, DOCKER_HOST, DOCKER_CONFIG, ...).
_RUNTIMES = frozenset({"docker", "podman"})
_FIELD_SHAPES = {
    "container_name": re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*"),
    "exec_user": re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*(?::[A-Za-z0-9_][A-Za-z0-9_.-]*)?"),
    "hermes_bin": re.compile(r"/[^\x00-\x1f]*"),
}


def _unusable_field(container_info: dict) -> str | None:
    """The first ``.container-mode`` field the host will not act on, or None when all are usable."""
    if container_info["backend"] not in _RUNTIMES:
        return "backend"
    return next((key for key, shape in _FIELD_SHAPES.items() if not shape.fullmatch(container_info[key])), None)


def _launch_environ() -> dict[str, str]:
    """``os.environ`` with what this process's dotenv passes published peeled back (``environ_before_dotenv``
    for every name at once)."""
    with dotenv_publication_lock():
        return dotenv_lookup_from(dict(os.environ), dotenv_publication_record())


def _probe_container(cmd: list, backend: str, env: dict[str, str], via_sudo: bool = False):
    """Run a container inspect probe, returning the CompletedProcess.

    Catches TimeoutExpired specifically for a human-readable message;
    all other exceptions propagate naturally.
    """
    try:
        return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15,
                              check=False, env=env)
    except subprocess.TimeoutExpired:
        label = f"sudo {backend}" if via_sudo else backend
        print(
            f"Error: timed out waiting for {label} to respond.\n"
            f"The {backend} daemon may be unresponsive or starting up.",
            file=sys.stderr,
        )
        sys.exit(1)


def container_exec_info() -> dict | None:
    """``hermes_cli.config.get_container_exec_info()`` for the entry point, or None for a profile a plugin
    runs elsewhere: that backend writes the file, and its ``backend=`` line names the program to start. The
    file is not opened for such a profile, whatever the backend left under its name, and the command stays
    a host command. A home with nothing under that name is not asked about; what its backend writes there
    after that look is read and not used."""
    from hermes_cli.config import get_container_exec_info
    from hermes_cli.profiles_run_elsewhere import run_elsewhere_refusal
    from hermes_constants import get_hermes_home

    if os.path.lexists(get_hermes_home() / ".container-mode") and run_elsewhere_refusal() is not None:
        return None
    info = get_container_exec_info()
    # The backend can write the file between the look above and this read, so the question is asked again.
    return None if info and run_elsewhere_refusal() is not None else info


def exec_in_container(container_info: dict, cli_args: list):
    """Replace the current process with a command inside the managed container.

    Probes whether sudo is needed (rootful containers), then os.execve
    into the container. On success the Python process is replaced entirely
    and the container's exit code becomes the process exit code (OS semantics).
    On failure, OSError propagates naturally.

    Args:
        container_info: dict with backend, container_name, exec_user, hermes_bin
        cli_args: the original CLI arguments (everything after 'hermes')
    """
    from hermes_constants import get_hermes_home

    unusable = _unusable_field(container_info)
    if unusable:
        # Not a native run either: this home is set up to be served from the container.
        print(
            f"Error: {get_hermes_home() / '.container-mode'} has {unusable}={container_info[unusable]!r}, "
            f"which container routing does not accept (backend is one of {', '.join(sorted(_RUNTIMES))}; "
            "container_name and exec_user are plain names; hermes_bin is an absolute path).\n"
            "Re-run the NixOS activation (nixos-rebuild switch) to rewrite the file.",
            file=sys.stderr,
        )
        sys.exit(1)

    backend = container_info["backend"]
    container_name = container_info["container_name"]
    exec_user = container_info["exec_user"]
    hermes_bin = container_info["hermes_bin"]
    launch_env = _launch_environ()
    launch_path = launch_env.get("PATH", os.defpath)

    runtime = shutil.which(backend, path=launch_path)
    if not runtime:
        print(
            f"Error: {backend} not found on PATH. Cannot route to container.",
            file=sys.stderr,
        )
        sys.exit(1)

    # Rootful containers (NixOS systemd service) are invisible to unprivileged
    # users — Podman uses per-user namespaces, Docker needs group access.
    # Probe whether the runtime can see the container; if not, try via sudo.
    inspect_cmd = [runtime, "inspect", "--format", "ok", container_name]
    cmd_prefix = [runtime]
    if _probe_container(inspect_cmd, backend, launch_env).returncode != 0:
        sudo_path = shutil.which("sudo", path=launch_path)
        if not sudo_path:
            print(
                f"Error: container '{container_name}' not found via {backend}.\n"
                f"The container may be running under root. Try: sudo hermes {' '.join(cli_args)}",
                file=sys.stderr,
            )
            sys.exit(1)
        cmd_prefix = [sudo_path, "-n", runtime]
        if _probe_container(cmd_prefix[:2] + inspect_cmd, backend, launch_env, via_sudo=True).returncode != 0:
            print(
                f"Error: container '{container_name}' not found via {backend}.\n"
                f"\n"
                f"The container is likely running as root. Your user cannot see it\n"
                f"because {backend} uses per-user namespaces. Grant passwordless\n"
                f"sudo for {backend} — the -n (non-interactive) flag is required\n"
                f"because a password prompt would hang or break piped commands.\n"
                f"\n"
                f"On NixOS:\n"
                f"\n"
                f"  security.sudo.extraRules = [{{\n"
                f'    users = [ "{os.getenv("USER", "your-user")}" ];\n'
                f'    commands = [{{ command = "{runtime}"; options = [ "NOPASSWD" ]; }}];\n'
                f"  }}];\n"
                f"\n"
                f"Or run: sudo hermes {' '.join(cli_args)}",
                file=sys.stderr,
            )
            sys.exit(1)

    env_flags = []
    for var in ("TERM", "COLORTERM", "LANG", "LC_ALL"):
        val = launch_env.get(var)
        if val:
            env_flags.extend(["-e", f"{var}={val}"])

    exec_cmd = (
        cmd_prefix
        + ["exec", "-it" if sys.stdin.isatty() else "-i", "-u", exec_user]
        + env_flags
        + [container_name, hermes_bin]
        + cli_args
    )
    os.execve(exec_cmd[0], exec_cmd, launch_env)  # the path checked above; no second PATH search
