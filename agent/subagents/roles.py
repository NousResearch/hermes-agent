"""Worker roles: reviewed markdown files a delegation route compiles into a child's instructions and tool cap.

A role is ``<name>.md`` with YAML frontmatter (``name``, ``description``, optional ``toolsets``) and a body that
becomes the child's standing instructions. A route names one with its ``role`` key; the role never picks a model,
provider, key, profile or hook (those stay with the route and the profile), so a repository can describe a
specialist but can never widen what a child may reach.

Two places hold roles:

- ``<HERMES_HOME>/roles/`` - this profile's own roles, trusted like the rest of its home.
- ``<workspace>/.hermes/roles/`` - a project's roles, which ship with the repository and are therefore untrusted
  until ``hermes roles approve`` records the exact content (a SHA-256) in this profile's own approval record. An
  edit changes the digest, so a changed role is refused until it is reviewed again. The record lives in the
  profile home, never in the tree: a repository cannot ship its own approval.

A bare name that exists in both places is refused as ambiguous; ``profile:<name>`` or ``project:<name>`` picks one.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional

from agent.delegation_provider import DelegationRouteError

ROLE_DIR = "roles"
APPROVALS_FILE = "approvals.json"
SOURCES = ("profile", "project")
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_ROLE_KEYS = frozenset({"name", "description", "toolsets"})
# Keys that would let a role choose where or as whom a child runs: they belong to the route or the profile.
_ESCALATION_KEYS = frozenset({
    "model", "provider", "base_url", "api_key", "api_mode", "request_overrides", "reasoning_effort",
    "service_tier", "fallback_providers", "profile", "command", "args", "acp_command", "acp_args",
})


@dataclass(frozen=True)
class Role:
    """One compiled role: where it came from, its content digest, and what it adds to a route."""

    name: str
    source: str
    path: Path
    digest: str
    description: str
    instructions: str
    toolsets: Optional[tuple[str, ...]]

    @property
    def ref(self) -> str:
        return f"{self.source}:{self.name}"


def profile_roles_dir() -> Path:
    from hermes_constants import get_hermes_home
    return get_hermes_home() / ROLE_DIR


def project_roles_dir(workspace: Optional[str]) -> Optional[Path]:
    return Path(workspace) / ".hermes" / ROLE_DIR if workspace else None


def _approvals_path() -> Path:
    return profile_roles_dir() / APPROVALS_FILE


def _project_key(workspace: str) -> str:
    return str(Path(workspace).resolve())


def _load_approvals() -> dict[str, dict[str, str]]:
    try:
        data = json.loads(_approvals_path().read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _strict_frontmatter(text: str, name: str, path: Path) -> tuple[dict[str, Any], str]:
    """``(metadata, body)``; unlike the skills parser, YAML that does not parse to a mapping of string keys refuses
    the role instead of reading as empty metadata (which would drop the author's tool cap)."""
    from agent.skill_utils import yaml_load
    text = text.removeprefix("\ufeff")
    fence = re.search(r"\n---\s*\n", text[3:]) if text.startswith("---") else None
    if not fence:
        return {}, text
    try:
        meta = yaml_load(text[3:fence.start() + 3])
    except Exception as exc:
        raise DelegationRouteError(f"Role '{name}' ({path}) has frontmatter that is not valid YAML: {exc}") from exc
    if meta is None:
        meta = {}
    if not isinstance(meta, dict) or not all(isinstance(key, str) for key in meta):
        raise DelegationRouteError(f"Role '{name}' ({path}): the frontmatter must be a mapping of name, "
                                   f"description and toolsets.")
    return meta, text[fence.end() + 3:]


def compile_role(path: Path, source: str) -> Role:
    """Parse and check one role file. Raises :class:`DelegationRouteError` naming the file and the fix."""
    name = path.stem
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise DelegationRouteError(f"Role '{name}' ({path}) cannot be read: {exc}.") from exc
    meta, body = _strict_frontmatter(raw.decode("utf-8", errors="replace"), name, path)
    escalating = sorted(set(meta) & _ESCALATION_KEYS)
    if escalating:
        raise DelegationRouteError(
            f"Role '{name}' ({path}) sets {', '.join(escalating)}: a role cannot choose a model, provider, key or "
            f"profile. Put those on the delegation route that names the role.")
    unknown = sorted(set(meta) - _ROLE_KEYS)
    if unknown:
        raise DelegationRouteError(
            f"Role '{name}' ({path}) has unsupported keys {', '.join(map(str, unknown))}; a role carries only "
            f"name, description and toolsets (hooks and plugins are never loaded from a role).")
    if meta.get("name") not in (None, name):
        raise DelegationRouteError(f"Role file {path} declares name {meta.get('name')!r}; it must match '{name}'.")
    toolsets = meta.get("toolsets")
    if toolsets is not None and (not isinstance(toolsets, list) or not toolsets
                                 or not all(isinstance(t, str) and t.strip() for t in toolsets)):
        raise DelegationRouteError(f"Role '{name}' ({path}): 'toolsets' must be a non-empty list of toolset names.")
    instructions = body.strip()
    if not instructions:
        raise DelegationRouteError(f"Role '{name}' ({path}) has no instructions (the text after the frontmatter).")
    return Role(name, source, path, hashlib.sha256(raw).hexdigest(), str(meta.get("description") or "").strip(),
                instructions, tuple(t.strip() for t in toolsets) if toolsets else None)


def _candidates(name: str, workspace: Optional[str]) -> dict[str, Path]:
    found: dict[str, Path] = {}
    if not _NAME_RE.match(name):
        return found
    for source, folder in (("profile", profile_roles_dir()), ("project", project_roles_dir(workspace))):
        if folder is not None and (folder / f"{name}.md").is_file():
            found[source] = folder / f"{name}.md"
    return found


def approval_state(role: Role, workspace: Optional[str]) -> str:
    """``trusted`` (profile role), ``approved``, ``changed`` (approved, then edited) or ``unreviewed``."""
    if role.source == "profile":
        return "trusted"
    recorded = _load_approvals().get(_project_key(workspace or "."), {}).get(role.name)
    if recorded is None:
        return "unreviewed"
    return "approved" if recorded == role.digest else "changed"


def resolve_role(ref: Any, workspace: Optional[str]) -> Role:
    """The role a route's ``role`` value names, compiled and checked; refuses anything not safe to run."""
    if not isinstance(ref, str) or not ref.strip():
        raise DelegationRouteError("this route's 'role' must be a role name.")
    source, _, name = ref.strip().rpartition(":")
    if source and source not in SOURCES or not _NAME_RE.match(name):
        raise DelegationRouteError(f"Route role {ref!r} is not a role name (use <name>, profile:<name> or "
                                   f"project:<name>; names are lowercase letters, digits, '-' and '_').")
    found = _candidates(name, workspace)
    if source:
        found = {source: found[source]} if source in found else {}
    if not found:
        raise DelegationRouteError(f"Role {ref!r} was not found in {profile_roles_dir()} or in the project's "
                                   f".hermes/{ROLE_DIR}/ (see `hermes roles list`).")
    if len(found) > 1:
        raise DelegationRouteError(f"Role '{name}' exists as a profile role and as a project role. Name one on the "
                                   f"route: 'profile:{name}' or 'project:{name}'.")
    (src, path), = found.items()
    role = compile_role(path, src)
    state = approval_state(role, workspace)
    if state in ("unreviewed", "changed"):
        why = "changed since it was approved" if state == "changed" else "not approved in this profile"
        raise DelegationRouteError(f"Project role '{name}' ({path}) is {why}. Review it, then run "
                                   f"`hermes roles approve {name}` in {workspace}.")
    return role


def list_roles(workspace: Optional[str]) -> list[dict[str, Any]]:
    """Every role file visible from ``workspace`` with its state; a broken file is listed with its error."""
    rows: list[dict[str, Any]] = []
    names: dict[str, int] = {}
    for source, folder in (("profile", profile_roles_dir()), ("project", project_roles_dir(workspace))):
        for path in sorted(folder.glob("*.md")) if folder is not None and folder.is_dir() else ():
            names[path.stem] = names.get(path.stem, 0) + 1
            try:
                role = compile_role(path, source)
                row = {"ref": role.ref, "name": role.name, "source": source, "path": str(path),
                       "description": role.description, "toolsets": list(role.toolsets or ()),
                       "state": approval_state(role, workspace), "digest": role.digest}
            except DelegationRouteError as exc:
                row = {"ref": f"{source}:{path.stem}", "name": path.stem, "source": source, "path": str(path),
                       "state": "invalid", "error": str(exc)}
            rows.append(row)
    for row in rows:
        row["collides"] = names[row["name"]] > 1
    return rows


_approvals_lock_holder = threading.local()


@contextmanager
def _locked_approvals() -> Iterator[dict[str, dict[str, str]]]:
    """One read-change-write of this profile's approval record under a cross-process lock: an approve and a
    revoke racing in two processes can never write back the other's stale copy."""
    from hermes_cli.auth import _file_lock
    from utils.files import atomic_json_write
    path = _approvals_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with _file_lock(path.with_suffix(".lock"), _approvals_lock_holder, 30.0,
                    f"Timed out waiting for the role approval lock ({path}.lock)."):
        data = _load_approvals()
        before = json.dumps(data, sort_keys=True)
        yield data
        if json.dumps(data, sort_keys=True) != before:
            atomic_json_write(path, data)


def approve(name: str, workspace: str) -> Role:
    """Record the current content of project role ``name`` as reviewed in this profile."""
    folder = project_roles_dir(workspace)
    path = folder / f"{name}.md" if folder is not None and _NAME_RE.match(name) else None
    if path is None or not path.is_file():
        raise DelegationRouteError(f"No project role '{name}' in {folder}.")
    role = compile_role(path, "project")
    with _locked_approvals() as data:
        data.setdefault(_project_key(workspace), {})[name] = role.digest
    return role


def revoke(name: str, workspace: str) -> bool:
    with _locked_approvals() as data:
        return data.get(_project_key(workspace), {}).pop(name, None) is not None
