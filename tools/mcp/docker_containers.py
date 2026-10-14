"""Container hygiene for stdio MCP servers started with ``docker run`` (#138312).

The stdio child is only the ``docker run`` client: when Hermes dies hard, the client's death does not
stop the container. Every container is labelled with its server and its owning process, and before a
(re)connect the same server's containers whose owner is provably dead are removed. A container without
an owner label (started by the user or by an older Hermes) is never touched.
"""

import logging
import os
import re

from hermes_cli.process_identity import _pid_alive_matches, _process_create_time
from terminal_backends.docker import _docker_query, _sanitize_label_value

logger = logging.getLogger("tools.mcp.client")

_SERVER_LABEL = "hermes-mcp-server"
_OWNER_LABEL = "hermes-mcp-owner"
_USER_LABEL_RE = re.compile(rf"(?:--label=|-l=?)?(?:{_SERVER_LABEL}|{_OWNER_LABEL})=")


def is_docker_run_command(command: str, args: list) -> bool:
    """True for ``docker run ...`` argv (absolute path and ``docker.exe`` included)."""
    return os.path.basename(command).lower().removesuffix(".exe") == "docker" and bool(args) and args[0] == "run"


def inject_docker_run_labels(server_name: str, command: str, args: list) -> list:
    """*args* with the tracking labels right after ``run``; any other argv, and one whose user
    already sets these labels, passes through untouched."""
    if not is_docker_run_command(command, args) or any(_USER_LABEL_RE.match(str(a)) for a in args):
        return args
    owner = f"{os.getpid()}:{_process_create_time() or ''}"
    return [args[0], "--label", f"{_SERVER_LABEL}={_sanitize_label_value(server_name)}",
            "--label", f"{_OWNER_LABEL}={owner}", *args[1:]]


def _owner_is_dead(owner: str) -> bool:
    """Only positive proof counts: a malformed label or an unreadable process keeps the container."""
    pid, _, create = owner.partition(":")
    try:
        return int(pid) > 0 and _pid_alive_matches(int(pid), float(create)) is False
    except ValueError:
        return False


def reap_orphaned_docker_mcp_containers(server_name: str, docker_exe: str, *, timeout: float = 5.0) -> None:
    """Remove this server's containers whose owning Hermes process is provably dead."""
    fail = "MCP docker reaper: %s"
    listing = _docker_query(
        [docker_exe, "ps", "-a", "--filter", f"label={_SERVER_LABEL}={_sanitize_label_value(server_name)}",
         "--format", "{{.ID}}"], timeout=timeout, fail=fail)
    if listing is None or not listing.stdout.split():
        return
    owners = _docker_query(
        [docker_exe, "inspect", "--format", f'{{{{.Id}}}} {{{{index .Config.Labels "{_OWNER_LABEL}"}}}}',
         *listing.stdout.split()], timeout=timeout, fail=fail)
    rows = [line.partition(" ") for line in owners.stdout.splitlines()] if owners else []
    dead = [cid for cid, _, owner in rows if _owner_is_dead(owner)]
    if dead:
        _docker_query([docker_exe, "rm", "-f", "-v", *dead], timeout=timeout, fail=fail)
        logger.info("MCP server '%s': removed %d container(s) of a dead Hermes process", server_name, len(dead))
