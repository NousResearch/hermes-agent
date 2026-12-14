"""Profile-local cluster membership. No network discovery or credential inheritance."""
from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass, field
from pathlib import Path
import re
import subprocess

import httpx

from agent.safe_worker_policy import safe_worker_enabled
from agent.secret_scope import get_secret_str
from agent.subagents.cluster.store import links
from agent.subagents.config import _load_config
from agent.subagents.results import _CHILD_CONSTRUCTION_LOCK
from agent.subagents.worktree import _run_git, local_backend_active, resolve_repo_root
from hermes_cli._subprocess_compat import workspace_git
from hermes_cli.config import is_managed
from hermes_cli.worktree_archive import ArchiveError
from hermes_cli.worktree_retention import hidden_index_edits
from hermes_platform.host.facts import native_arch, os_family
from terminal_backends.terminal_scope import terminal_env
from tools import deferral, schemas
from tools.toolsets import resolve_toolset

_NAME = re.compile(r"[a-z][a-z0-9-]{0,47}")
_MODES = ("auto", "preferred", "idle", "paused")


def _address(value: str) -> str:
    if not value:
        return ""
    endpoint = httpx.URL(value)
    local = endpoint.scheme == "http" and endpoint.host in ("127.0.0.1", "::1")
    if (not endpoint.host or endpoint.userinfo or endpoint.query or endpoint.fragment
            or not (local or endpoint.scheme == "https")
            or not re.fullmatch(rb"(/p/[A-Za-z0-9_-]+)?/?", endpoint.raw_path)):
        raise ValueError("invalid cluster peer URL")
    return str(endpoint).rstrip("/")


@dataclass(frozen=True)
class Peer:
    name: str
    url: str
    accept: bool
    mode: str
    key: bytes = field(repr=False)
    saved: bool = False
    connection_id: str = ""
    fingerprint: str = ""

    def sign(self, source: str, target: str, method: str, path: str, timestamp: str, body: bytes) -> str:
        prefix = f"cluster-v1\n{source}\n{target}\n{method}\n{path}\n{timestamp}\n".encode()
        return hmac.new(self.key, prefix + body, hashlib.sha256).hexdigest()


def _peer(name: str, spec: dict) -> Peer | None:
    if not _NAME.fullmatch(name) or not isinstance(spec, dict) or spec.get("mode", "auto") not in _MODES:
        raise ValueError("invalid cluster peer")
    key = get_secret_str(f"HERMES_CLUSTER_{name.upper().replace('-', '_')}_KEY").strip()
    if len(key) < 32:
        return None
    return Peer(name, _address(spec.get("url", "")), spec.get("accept") is True, spec.get("mode", "auto"), key.encode())


@dataclass(frozen=True)
class Cluster:
    name: str
    slots: int
    projects: dict[str, Path]
    peers: dict[str, Peer]
    toolsets: tuple[str, ...]

    @property
    def tools(self) -> set[str]:
        return {tool for group in self.toolsets for tool in resolve_toolset(group, include_registry=False)
                if tool != "process_manage"}

    @property
    def outgoing(self) -> dict[str, Peer]:
        return {name: peer for name, peer in self.peers.items()
                if (peer.url or peer.connection_id) and peer.mode != "paused"}


def effective_tools(agent, definitions=None) -> set[str]:
    """Count only tools actually callable through this session's Tool Search bridge."""
    # At tool-build time valid_tool_names is not populated yet (or belongs to the previous snapshot).
    names: set[str] = ({tool["function"]["name"] for tool in definitions} if definitions is not None
                       else set(getattr(agent, "valid_tool_names", ()) or ()))
    if deferral.TOOL_CALL_NAME in names:
        with _CHILD_CONSTRUCTION_LOCK:
            previous = schemas._last_resolved_tool_names
            try:
                definitions = schemas.get_tool_definitions(
                    enabled_toolsets=agent.enabled_toolsets, disabled_toolsets=getattr(agent, "disabled_toolsets", None),
                    quiet_mode=True, skip_tool_search_assembly=True)
            finally:
                schemas._last_resolved_tool_names = previous
        names.update(deferral.scoped_deferrable_names(definitions))
    return names.difference(deferral.BRIDGE_TOOL_NAMES)


def _paired(*, incoming: bool) -> Cluster | None:
    rows = links(incoming=incoming)
    if not rows:
        return None
    first = rows[0]
    groups = ("file", "terminal") if first["terminal"] else ("file",)
    peers = {r["peer"]: Peer(r["peer"], r["url"], incoming or not r["saved"], "auto", r["material"],
                             bool(r["saved"]), r["connection_id"], r["fingerprint"]) for r in rows}
    return Cluster(first["name"], 1, {first["project"]: Path(first["root"])}, peers, groups)


def membership(*, incoming: bool = False) -> Cluster | None:
    raw = _load_config().get("cluster")
    if safe_worker_enabled():
        return None
    if raw == {}:
        return None if is_managed() else _paired(incoming=incoming)
    if not isinstance(raw, dict) or raw.get("enabled") is not True:
        return None
    try:
        name, slots = raw["name"], raw.get("slots", 1)
        groups = raw["toolsets"]
        if not _NAME.fullmatch(name) or type(slots) is not int or not 1 <= slots <= 64:
            return None
        if not isinstance(groups, list) or not groups or not set(groups) <= {"file", "terminal"}:
            return None
        projects = {k: Path(v) for k, v in raw["projects"].items()}
        if not projects or any(not _NAME.fullmatch(k) or not v.is_absolute() for k, v in projects.items()):
            return None
        peers = {k: p for k, v in raw["peers"].items() if (p := _peer(k, v)) is not None}
        if name in peers or len(peers) > 16 or len({p.key for p in peers.values()}) != len(peers):
            return None
        return Cluster(name, slots, projects, peers, tuple(sorted(set(groups))))
    except (AttributeError, KeyError, TypeError, ValueError, httpx.InvalidURL):
        return None


def project_revision(root: Path) -> str | None:
    """Only clean, explicitly shared Git roots on the local terminal backend are portable."""
    try:
        if not local_backend_active() or terminal_env("TERMINAL_ENV", "local") != "local":
            return None
        cwd = str(root.resolve(strict=True))
        if resolve_repo_root(cwd) != cwd or (guard := workspace_git(cwd)) is None:
            return None
        status = _run_git(["status", "--porcelain", "--untracked-files=normal"], cwd, timeout=4,
                          git=guard[0], env=guard[1])
        if status.returncode or status.stdout or hidden_index_edits(cwd):
            return None
        head = _run_git(["rev-parse", "--verify", "HEAD"], cwd, timeout=4)
        if not head.returncode and re.fullmatch("[a-f0-9]{40}|[a-f0-9]{64}", head.stdout.strip()):
            return head.stdout.strip()
    except (OSError, ValueError, ArchiveError, subprocess.SubprocessError):
        return None
    return None


def capabilities(cluster: Cluster, project: str, revision: str) -> dict:
    return {"protocol": "tools-v1", "project": project, "revision": revision, "system": os_family(), "arch": native_arch(),
            "toolsets": list(cluster.toolsets)}
