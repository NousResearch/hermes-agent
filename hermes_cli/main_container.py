"""NixOS container mode: route a ``hermes`` invocation into the managed container (``main()``)."""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from typing import NoReturn

from hermes_cli import _startup_fast
from hermes_cli.env_loader import environ_before_dotenv_all
from hermes_platform.host.runtime import is_container_in
from hermes_constants import PROFILE_ID_RE, _account_home, hermes_root_for_environment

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

from hermes_cli.env_loader import environ_before_dotenv_all

def _unusable_field(container_info: dict) -> str | None:
    """The first ``.container-mode`` field the host will not act on, or None when all are usable."""
    if container_info["backend"] not in _RUNTIMES:
        return "backend"
    return next((key for key, shape in _FIELD_SHAPES.items() if not shape.fullmatch(container_info[key])), None)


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


def routing_off_at_launch() -> bool:
    """``HERMES_DEV=1``, or already inside a container, as this process was started: the home's ``.env``
    (loaded before routing, in the directory the container writes) does not count."""
    launch_env = environ_before_dotenv_all()
    return launch_env.get("HERMES_DEV") == "1" or is_container_in(launch_env)


def _fields(lines) -> dict[str, str]:
    """``key=value`` lines of a ``.container-mode`` file (``#`` comments skipped), as written."""
    info = {}
    for line in lines:
        line = line.strip()
        if "=" in line and not line.startswith("#"):
            key, _, value = line.partition("=")
            info[key.strip()] = value.strip()
    return info


def parse_container_mode(lines) -> dict:
    """The routing fields of a ``.container-mode`` file, with defaults."""
    info = _fields(lines)
    return {
        "backend": info.get("backend", "docker"),
        "container_name": info.get("container_name", "hermes-agent"),
        "exec_user": info.get("exec_user", "hermes"),
        "hermes_bin": info.get("hermes_bin", "/data/current-package/bin/hermes")}


def _names(root: Path, scope: str) -> bool:
    """*root* is *scope* by name alone (normalised), or is a link whose own target names it: no walk through
    the container-writable state directory, whose entries can change between two lookups."""
    if os.path.normpath(root) == scope:
        return True
    try:
        return os.path.normpath(os.path.join(root.parent, os.readlink(root))) == scope
    except OSError:
        return False


def _module_profile(home: Path, module_home: str) -> str | None:
    """The profile ID for a home in the module's layout (empty for its root), or None outside it.

    Compare both possible roots by name before walking real paths. For a profile, walk only
    the part above ``profiles/<name>``: a link left at that name cannot move it out of scope.
    """
    scope = os.path.normpath(module_home)
    home = Path(os.path.abspath(home))
    if os.fspath(home) == scope:
        return ""
    roots = [(home.parent.parent, home.name)] if home.parent.name == "profiles" else []
    roots.append((home, ""))
    for root, profile in roots:
        if _names(root, scope):
            return profile
    real_scope = _real_entry(scope)
    return next((profile for root, profile in roots if _reaches(os.fspath(root), real_scope)), None)


def _real_entry(path: str) -> str:
    """*path* with the links in its folders resolved and its last component kept as named."""
    return os.path.join(os.path.realpath(os.path.dirname(path)), os.path.basename(path))


def _reaches(path: str, real_scope: str) -> bool:
    """*path* names the module's entry, itself or through a chain of links, without following that entry:
    the container can turn ``<stateDir>/.hermes`` into a link naming any other home."""
    for _ in range(41):  # the start, then at most 40 links: the kernel's own limit in one lookup
        if _real_entry(path) == real_scope:
            return True
        try:
            path = os.path.join(os.path.dirname(path), os.readlink(path))
        except OSError:  # not a link: the chain ends here
            return False
        while os.path.basename(path) in ("", ".") and os.path.dirname(path) != path:  # "x/", "x/." name x
            path = os.path.dirname(path)
    return False


def _launch_home() -> Path | None:
    """The home the launch environment names, expanded from that environment alone: the home's ``.env``,
    loaded before routing, may set ``HOME``, ``HERMES_DATA_DIR_SUFFIX`` or any variable a launch
    ``HERMES_HOME`` spells with ``~`` or ``$NAME`` (expanded again on every read), and so move the live home
    elsewhere (no ``.env`` may set ``HERMES_HOME`` itself). Started without ``HOME`` (``env -i``, a unit
    without one), the account's home from the password database stands in, as it does for the live home."""
    launch_env = environ_before_dotenv_all()
    home = launch_env.get("HOME") or str(_account_home())  # what ``~`` stands for
    raw = launch_env.get("HERMES_HOME", "").strip()
    return _expand_in(raw, launch_env, home) if raw else hermes_root_for_environment({**launch_env, "HOME": home})


def _expand_in(raw: str, environ: dict[str, str], home: str) -> Path:
    """``hermes_constants._expand_hermes_home`` (``expandvars``, then a leading ``~``) against *environ*: an
    unset ``$NAME`` (``$HOME`` included) stays literal, as ``expandvars`` leaves it, and ``~`` is *home*."""
    expanded = re.sub(r"\$(\w+|\{[^}]*\})", lambda m: environ.get(m.group(1).strip("{}"), m.group(0)), raw,
                      flags=re.ASCII)
    if expanded == "~" or expanded.startswith("~/"):
        return Path(home + expanded[1:])
    return Path(os.path.expanduser(expanded))  # ``~user`` comes from the password database, not HOME


def read_root_copy() -> dict | None:
    """The NixOS module's root-owned routing file (``_startup_fast.ROOT_CONTAINER_MODE``) parsed, when it
    is there and this command's Hermes home, as resolved now or as the launch environment names it, is the
    module's home (its ``hermes_home=`` line) or a profile in it; else None. A copy that is not a regular
    file owned by root that only root can write (a symlink is not followed), or that has no absolute
    ``hermes_home=``, stops the command: it neither falls back to the home's copy nor runs natively."""
    from hermes_constants import get_hermes_home

    path = _startup_fast.ROOT_CONTAINER_MODE
    if os.name != "posix":  # the module is NixOS-only; O_NOFOLLOW is POSIX
        return None
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except FileNotFoundError:
        return None
    except OSError as exc:  # ELOOP: a symlink
        _refuse_root_copy(path, f"cannot be opened without following links ({exc.strerror})")
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode) or st.st_uid != 0 or st.st_mode & 0o022:
        os.close(fd)
        _refuse_root_copy(path, f"is not a regular file owned by root that only root can write "
                                f"(uid {st.st_uid}, mode {stat.filemode(st.st_mode)})")
    with os.fdopen(fd, encoding="utf-8-sig") as f:
        lines = f.read().splitlines()
    module_home = _fields(lines).get("hermes_home", "")
    if not os.path.isabs(module_home):  # the scope is unknown, so no home can be judged out of it
        _refuse_root_copy(path, f"has no absolute hermes_home= line (found {module_home!r})")
    module_profile = _module_profile(get_hermes_home(), module_home)
    if module_profile is None:  # dotenv may have moved the live home; judge the launch-named one
        launch_home = _launch_home()
        module_profile = None if launch_home is None else _module_profile(launch_home, module_home)
        if module_profile is None:
            return None
    return {**parse_container_mode(lines), "source": path, "module_profile": module_profile}


def _refuse_root_copy(path: str, why: str) -> NoReturn:
    print(f"Error: {path} {why}.\nRe-run the NixOS activation (nixos-rebuild switch) to rewrite it.", file=sys.stderr)
    sys.exit(1)


def container_exec_info() -> dict | None:
    """``hermes_cli.config.get_container_exec_info()`` for the entry point, or None for a profile a plugin
    runs elsewhere: that backend writes the file, and its ``backend=`` line names the program to start. The
    file is not opened for such a profile, whatever the backend left under its name, and the command stays
    a host command. A home with nothing under that name is not asked about; what its backend writes there
    after that look is read and not used. For the NixOS module's home (and its profiles) the module's
    root-owned copy decides instead: neither the home's file nor a marker in that shared home keeps the
    command here."""
    from hermes_cli.config import get_container_exec_info
    from hermes_cli.profiles_run_elsewhere import run_elsewhere_refusal
    from hermes_constants import get_hermes_home

    if not routing_off_at_launch() and (root_copy := read_root_copy()) is not None:
        return root_copy
    if os.path.lexists(get_hermes_home() / ".container-mode") and run_elsewhere_refusal() is not None:
        return None
    info = get_container_exec_info()
    # The backend can write the file between the look above and this read, so the question is asked again.
    return None if info and run_elsewhere_refusal() is not None else info


def exec_in_container(container_info: dict, cli_args: list, *, explicit_profile: str | None = None):
    """Replace the current process with a command inside the managed container.

    Probes whether sudo is needed (rootful containers), then os.execve
    into the container. On success the Python process is replaced entirely
    and the container's exit code becomes the process exit code (OS semantics).
    On failure, OSError propagates naturally.

    Args:
        container_info: dict with backend, container_name, exec_user, hermes_bin
        cli_args: CLI arguments after the host's profile pre-parse
        explicit_profile: profile selected with a flag, rather than via the environment or sticky file
    """
    from hermes_constants import get_hermes_home

    unusable = _unusable_field(container_info)
    if unusable:
        # Not a native run either: this home is set up to be served from the container.
        source = container_info.get("source") or get_hermes_home() / ".container-mode"
        print(
            f"Error: {source} has {unusable}={container_info[unusable]!r}, "
            f"which container routing does not accept (backend is one of {', '.join(sorted(_RUNTIMES))}; "
            "container_name and exec_user are plain names; hermes_bin is an absolute path).\n"
            "Re-run the NixOS activation (nixos-rebuild switch) to rewrite the file.",
            file=sys.stderr,
        )
        sys.exit(1)

    module_profile = container_info.get("module_profile")
    if module_profile and not PROFILE_ID_RE.fullmatch(module_profile):
        print(f"Error: cannot route invalid profile name {module_profile!r} into the container.", file=sys.stderr)
        sys.exit(1)

    backend = container_info["backend"]
    container_name = container_info["container_name"]
    exec_user = container_info["exec_user"]
    hermes_bin = container_info["hermes_bin"]
    launch_env = environ_before_dotenv_all()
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

    if module_profile and explicit_profile is None:
        # The NixOS module mounts its stateDir at /data. Map only the validated ID, not a host path.
        env_flags.extend(["-e", f"HERMES_HOME=/data/.hermes/profiles/{module_profile}"])
    profile_args = ["--profile", explicit_profile] if module_profile is not None and explicit_profile else []
    exec_cmd = (
        cmd_prefix
        + ["exec", "-it" if sys.stdin.isatty() else "-i", "-u", exec_user]
        + env_flags
        + [container_name, hermes_bin]
        + profile_args
        + cli_args
    )
    os.execve(exec_cmd[0], exec_cmd, launch_env)  # the path checked above; no second PATH search
