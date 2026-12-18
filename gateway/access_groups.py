"""Access groups: per-server lists of users and roles, each mapped to the Hermes profile its
messages run in (``gateway.access_groups`` in the configuration the runner reads
``profile_routes`` from).

A server with an entry is *governed*: its message runs in the profile of the first group that
matches the sender (listed ``users``, or one of the sender's ``roles`` in that server), or it is
refused. Groups are the server's whole admission: classic allowlists, pairing, ``allow_bots`` and
relay add nobody there. Groups are *restricted* unless they set ``restricted: false`` (a group with
roles always is): a restricted group's profile must pass the baseline check of
:mod:`gateway.access_check`, or that group's messages are refused. Servers without an entry, direct
messages, other platforms and secondary bots keep today's path.

Core code calls the functions here with the runner; a platform adapter reaches them only through
the runner's ``_access_group_*`` methods (``gateway.authz_mixin``). A source whose server is not
governed resolves to :data:`NOT_GOVERNED` without consulting the runner, and the callers refuse a
governed source on any error.

The table of governed servers is built once per change of the configuration file (its loader
signature) and of the registered field schemas, and only read per message; ``/policy`` builds the
table of the file it wrote off the event loop (:func:`rebuilt_after`). A file that stops
parsing keeps every server it governed governed and refused until it parses again; one that cannot be
read before any table of it was (the first lookup after a start) refuses every server until it can be.
A read that failed is tried again at the next check, a file that does not parse at its next change.
"""

from __future__ import annotations

import copy
import logging
import os
import re
import sys
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, NamedTuple, Optional

from gateway.platform_registry import platform_registry
from hermes_constants import PROFILE_ID_RE
from persistence.core.errors import AuthorityRefusal

logger = logging.getLogger(__name__)

# Why a governed source was refused (``Resolution.refusal``).
UNMATCHED = "unmatched"  # no group matches the sender
PAUSED = "paused"  # the server is paused and the sender is in no admin group
INVALID = "invalid"  # the server entry is invalid, the file does not parse, or the platform has no seam
UNSERVED = "unserved"  # the group's profile is not served by this gateway
CHECK_FAILED = "check_failed"  # a restricted group's profile fails the baseline check
UNKNOWN_ROLES = "unknown_roles"  # only a role group could match, and the sender's roles are unknown
RELAY = "relay"  # the source came over a relay connector
ERROR = "error"  # resolving the source raised

# Admin lists of the bot's own profile a group may name in ``users_from`` instead of repeating their
# ids in every server: ``<platform>.allow_admin_from`` lists the bot's owners.
USERS_FROM = frozenset({"allow_admin_from"})

_EMPTY: Mapping[str, Any] = MappingProxyType({})

MAX_GROUPS = 32
MAX_PROMPT = 4000
_GROUP_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
ID = re.compile(r"^[0-9]{1,20}$")  # a user, role or server id
# A ``${VAR}`` reference: the table is rebuilt only when the file changes, so it would never see a
# changed value. Same pattern as the config loader's expansion.
_ENV_REF = re.compile(r"\$\{[^}]+\}")
_SERVER_KEYS = frozenset({"paused", "enforce_checks", "groups"})
_GROUP_KEYS = frozenset({"name", "users", "roles", "users_from", "profile", "restricted", "admin", "prompt", "fields"})


@dataclass(frozen=True)
class AccessGroup:
    """One group of a server entry, validated."""

    name: str
    profile: str
    users: frozenset[str] = frozenset()
    roles: frozenset[str] = frozenset()
    restricted: bool = True
    admin: bool = False
    prompt: str = ""
    # Plugin id -> field name -> value, as configured (validated against registered schemas by
    # ``hermes_cli.access_fields``; namespaces without a schema are kept but never passed on).
    fields: Mapping[str, Mapping[str, Any]] = field(default=_EMPTY, compare=False)
    # Names from :data:`USERS_FROM`: that list of the bot's profile counts as ``users`` (expanded into
    # ``users`` whenever the table is built, so one edit of the list reaches every server).
    users_from: tuple[str, ...] = ()


@dataclass(frozen=True)
class ServerPolicy:
    """The entry of one governed server. ``error`` set: the entry is governed and refuses everyone."""

    platform: str
    scope_id: str
    paused: bool = False
    enforce_checks: bool = True
    groups: tuple[AccessGroup, ...] = ()
    error: Optional[str] = None


@dataclass(frozen=True)
class Resolution:
    """What access groups decide for one source.

    ``governed`` False: the server has no entry and today's path decides (every other field is
    unset). ``governed`` True: ``refusal`` names why the source is refused, else ``group`` matched
    and ``profile`` is the profile it runs in (``None`` = the bot's own profile, as a missing
    route reads). ``via_role``: the match depended on the sender's roles: the group matched through
    one of them, or a role group listed before the group naming the sender did not match (the
    adapter flags the source ``role_authorized`` so the roles are fetched again before a queued or
    native admission runs)."""

    governed: bool
    group: Optional[AccessGroup] = None
    profile: Optional[str] = None
    refusal: Optional[str] = None
    via_role: bool = False

    @property
    def admitted(self) -> bool:
        """Governed, a group matched, and nothing refuses it."""
        return self.governed and self.refusal is None and self.group is not None


NOT_GOVERNED = Resolution(governed=False)


@dataclass(frozen=True)
class AccessContext:
    """The access group serving the current turn (:func:`current_access`)."""

    platform: str
    scope_id: str
    group: str
    profile: Optional[str]
    restricted: bool
    admin: bool = False
    # Plugin id -> fields, only namespaces with a registered schema and valid values.
    fields: Mapping[str, Mapping[str, Any]] = field(default=_EMPTY, compare=False)

    def fields_for(self, plugin_id: str) -> Mapping[str, Any]:
        """The group's valid fields in *plugin_id*'s namespace, read-only; empty when it has none."""
        return self.fields.get(plugin_id) or _EMPTY


# --- the table ---------------------------------------------------------------------------------

_UNREAD = object()


@dataclass(frozen=True)
class _Table:
    """Governed servers of one configuration file: ``servers[platform][scope_id]``."""

    signature: Any = _UNREAD
    servers: Mapping[str, Mapping[str, ServerPolicy]] = _EMPTY
    restricted: frozenset[str] = frozenset()  # profiles a restricted group runs in
    error: Optional[str] = None  # the file does not parse (or cannot be read)
    from_file: bool = False  # built from (or kept for) a config.yaml that existed
    notes: tuple[str, ...] = ()  # keys that govern nothing as written (``_key_notes``)
    owners: Mapping[str, frozenset[str]] = _EMPTY  # platform -> the bot's owners (:func:`bot_owner_ids`)
    # Platform (``None``: every platform) -> why each of its servers refuses, listed or not: its key is not
    # a mapping of servers, or the file could not be read before any table of it was.
    refused: Mapping[Optional[str], str] = MappingProxyType({})
    holding: bool = False  # keeps servers a young file dropped, refused (:func:`_build`); built again when it settled


_NO_TABLE = _Table()
_TABLES: dict[str, _Table] = {}
_BUILD_LOCK = threading.Lock()
# The file's signature is checked at most this often per path; in between a resolution touches no
# file (adapters resolve several times per message, on the event loop). An edit reaches the next
# message at most this late.
SIGNATURE_INTERVAL_S = 1.0
_CHECKED_AT: dict[str, float] = {}
_PATHS: dict[tuple, tuple[float, Path]] = {}
# path -> until when readers keep its previous table while its writer replaces the file and builds the
# new table off the event loop (:func:`rebuilt_after`).
_PREBUILDING: dict[str, float] = {}
_WRITE_GRACE_S = 60.0  # while the write runs: the file changes only at its atomic replace
_monotonic = time.monotonic


def _table(runner: Any = None) -> _Table:
    from hermes_constants import get_hermes_home_override
    # Which file a runner reads changes with its multiplexing and HERMES_HOME only; remembered for
    # the signature interval, so a resolution in between computes no path either.
    memo = (id(runner), os.environ.get("HERMES_HOME"), get_hermes_home_override())
    now = _monotonic()
    remembered = _PATHS.get(memo)
    if remembered is None or now - remembered[0] >= SIGNATURE_INTERVAL_S:
        if len(_PATHS) > 64:
            _PATHS.clear()
        remembered = _PATHS[memo] = (now, policy_config_path(runner))
    return _table_at(remembered[1])


def _table_at(path: Path) -> _Table:
    """The table of *path*, rebuilt only when the loader's signature of the file (or the set of
    registered field schemas, which entries are validated against) changed."""
    from hermes_cli import access_fields, config as config_module
    key = str(path)
    current = _TABLES.get(key, _NO_TABLE)
    now = _monotonic()
    if current is not _NO_TABLE and now - _CHECKED_AT.get(key, now - SIGNATURE_INTERVAL_S) < SIGNATURE_INTERVAL_S:
        return current
    if current is not _NO_TABLE and now < _PREBUILDING.get(key, now):
        return current  # its writer builds the new table off the loop: neither its lock nor the file here
    _CHECKED_AT[key] = now
    try:
        with config_module._CONFIG_LOCK:
            user_sig, file_sig = config_module._load_config_cache_sig(path)
    except Exception as exc:  # the file exists but cannot be stat'ed: as if it stopped parsing
        logger.debug("Access groups: reading the signature of %s failed", path, exc_info=True)
        table = _TABLES[key] = _unreadable(current, _UNREAD, path, exc)
        return table
    signature = (file_sig, access_fields.generation())
    if current.signature == signature:
        return current
    with _BUILD_LOCK:
        current = _TABLES.get(key, _NO_TABLE)
        if current.signature != signature:
            # A file that disappears (a rename-then-write editor, a mount) stops parsing too.
            if user_sig is None and current.from_file and current.servers:
                _TABLES[key] = _unreadable(current, signature, path, FileNotFoundError(path.name))
            elif _settled(current, signature, user_sig, path):
                _TABLES[key] = replace(current, signature=signature)
            else:
                _TABLES[key] = _build(path, user_sig, signature, current)
        return _TABLES[key]


@contextmanager
def rebuilt_after(path: Path):
    """Around a write of *path* off the event loop (``/policy``): from just before the write until
    the table of the new file is installed, readers keep the previous table (during the write, which
    replaces the file atomically at its end; after it, for at most :data:`SIGNATURE_INTERVAL_S`, the
    delay an edit always had), and neither read the file nor wait for the build's lock. After the write the table is built on the calling thread and installed
    under the signature readers compute, so no message builds it on the loop. A failed write or
    build installs nothing, nor does a build a reader got ahead of: readers build then."""
    from hermes_cli import access_fields, config as config_module
    key = str(path)
    _PREBUILDING[key] = _monotonic() + _WRITE_GRACE_S
    try:
        yield
        _PREBUILDING[key] = _monotonic() + SIGNATURE_INTERVAL_S
        try:
            with config_module._CONFIG_LOCK:
                user_sig, file_sig = config_module._load_config_cache_sig(path)
            signature, previous = (file_sig, access_fields.generation()), _TABLES.get(key, _NO_TABLE)
            if user_sig is not None and previous.signature != signature:
                table = _build(path, user_sig, signature, previous, whole=True)
                with _BUILD_LOCK:
                    if _TABLES.get(key, _NO_TABLE) is previous:
                        _TABLES[key] = table
        except Exception:  # the readers build it, as without this
            logger.debug("Access groups: building the table of %s after a write failed", path, exc_info=True)
    finally:
        _PREBUILDING.pop(key, None)


def _settled(previous: _Table, signature: Any, user_sig: Any, path: Path) -> bool:
    """Whether *signature* is *previous*'s own, once the file settled: the loader signs a file
    changed in the last two seconds with a digest of its bytes and drops the digest later
    (``utils.racy_content_digest``). Bytes with that digest now are the bytes *previous* was built
    from: the table is kept, for one read of the file instead of a parse. The file backend only; a
    table of a read that failed is built again (a retry), not kept, nor one holding servers the young
    file dropped (:func:`_build`): their drop applies now."""
    from agent.safe_worker_policy import worker_config_snapshot
    from hermes_cli.config_backend import FileBackend, get_config_backend
    from utils import file_cache_version
    old = previous.signature
    if previous.holding:
        return False
    try:
        if not (previous.error is None and isinstance(old, tuple) and isinstance(old[0], tuple) and isinstance(signature[0], tuple)
                and isinstance(user_sig, tuple) and user_sig and old[1] == signature[1]
                and len(old[0]) == len(signature[0])):
            return False
        digest = len(user_sig) - 1  # the user file's signature ends in that digest
        moved = [index for index, (was, now) in enumerate(zip(old[0], signature[0])) if was != now]
        if moved != [digest] or signature[0][digest] != "" or not old[0][digest] \
                or worker_config_snapshot() is not None or type(get_config_backend()) is not FileBackend:
            return False
        return file_cache_version(path, always_digest=True) == (*user_sig[:-1], old[0][digest])
    except Exception:  # whatever stops the look, the table is built
        logger.debug("Access groups: comparing the bytes of %s failed, building its table", path, exc_info=True)
        return False


def _build(path: Path, user_sig: Any, signature: Any, previous: _Table, *, whole: bool = False) -> _Table:
    """The table of *path*. *whole*: the caller just replaced the file atomically (:func:`rebuilt_after`),
    so no half-written file dropped a server it no longer lists."""
    from hermes_cli import config as config_module, managed_scope
    from hermes_cli.config_effective import load_user_config_effective
    if not previous.servers and not _may_hold_section(path, user_sig):
        # Nothing governed to keep refused, and no layer can hold the section: an installation
        # without access groups does not parse its whole file here on every change.
        return _Table(signature=signature, from_file=user_sig is not None)
    effective = None
    try:
        effective = load_user_config_effective(path, fail_closed=True)
        # The user layer as written, to refuse ``${VAR}`` references the loader already expanded:
        # the parse the loader just cached, else (the file changed in between) one more read.
        raw = config_module._raw_config_cache_hit(str(path), user_sig) if user_sig is not None else {}
        if raw is None:
            raw = config_module.read_user_config_raw(path)
        section = _access_section(effective)
        managed = managed_scope.load_managed_config()
        layers = (raw, managed, _access_section(raw), _access_section(managed))
    except Exception as exc:  # whatever stops the read, the servers governed so far stay refused
        logger.debug("Access groups: reading %s failed", path, exc_info=True)
        if effective is None and not isinstance(exc, OSError) and not previous.servers and not _sets_section(path):
            # It does not parse and spells the key in a comment at most, as the shipped template does:
            # an installation without access groups keeps its own allowlists.
            return _Table(signature=signature, from_file=user_sig is not None)
        # A read that failed (EMFILE, EIO, a permission) is tried again at the next check; a file that does
        # not parse, or whose section is not a mapping, is parsed again when it changes.
        return _unreadable(previous, _UNREAD if isinstance(exc, OSError) else signature, path, exc)
    if previous.error is not None and (previous.servers or previous.refused):
        logger.info("Access groups: %s can be read again", path)
    servers: dict[str, dict[str, ServerPolicy]] = {}
    restricted: set[str] = set()
    refused: dict[Optional[str], str] = {}
    listed = {str(name) for name, block in effective.items() if isinstance(block, dict) and "allow_admin_from" in block}
    owners = {platform: owner_ids(effective, platform, layers[:2]) for platform in listed | set(section)}
    for platform, entries in section.items():
        if _transition(("owners", platform), owners[platform] is None) is not True and owners[platform] is None:
            logger.warning("Access groups: %s.allow_admin_from uses a ${...} reference; it names no bot owner "
                           "and users_from nobody", platform)
        if entries is _MALFORMED:
            refused[platform] = f"gateway.access_groups.{platform} is not a mapping of servers"
            continue
        built = servers.setdefault(platform, {})
        for scope_id, entry in entries.items():
            policy = built[scope_id] = _server(platform, scope_id, entry, layers[2:], owners[platform])
            restricted.update(_restricted_profiles_of(policy, entry))
            if _transition(("entry", platform, scope_id), policy.error) != policy.error and policy.error:
                logger.warning("Access groups: %s server %s is refused: %s", platform, scope_id, policy.error)
    # An in-place writer leaves the file empty or cut short for a moment, and that parses: while the file
    # is young, a server it no longer lists stays governed and refused with its last entry, until it settled.
    gone = f"{path.name} changed, its entry is gone; refused until the file settles"
    held = [(platform, scope_id, policy) for platform, entries in previous.servers.items()
            for scope_id, policy in entries.items() if scope_id not in servers.get(platform, {})] \
        if previous.servers and not whole and _young(user_sig) else []
    for platform, scope_id, policy in held:
        servers.setdefault(platform, {})[scope_id] = replace(policy, error=gone)
    if held:
        logger.info("Access groups: %s no longer lists %d governed servers; they refuse every message until it "
                    "settles", path, len(held))
    if refused or held:  # as for a file that cannot be read: the profiles the last table marked stay restricted
        restricted |= previous.restricted
    if _transition(("platforms", str(path)), refused) != refused and refused:
        logger.warning("Access groups: %s; every server of %s refuses every message", "; ".join(refused.values()),
                       ", ".join(map(str, refused)))
    notes = _key_notes(section)
    if _transition(("keys", str(path)), notes) != notes and notes:
        logger.warning("Access groups: %s; those entries govern nothing", "; ".join(notes))
    return _Table(signature=signature, servers=_frozen(servers), restricted=frozenset(restricted),
                  from_file=user_sig is not None, notes=notes,
                  owners=MappingProxyType({platform: ids or frozenset() for platform, ids in owners.items()}),
                  refused=MappingProxyType(refused), holding=bool(held))


def _young(user_sig: Any) -> bool:
    """Whether the user file changed in the last two seconds: the file backend then signs it with a
    digest of its bytes (``utils.racy_content_digest``) and drops the digest once the file settled."""
    from agent.safe_worker_policy import worker_config_snapshot
    from hermes_cli.config_backend import FileBackend, get_config_backend
    try:
        return isinstance(user_sig, tuple) and bool(user_sig) and isinstance(user_sig[-1], str) \
            and user_sig[-1] != "" and worker_config_snapshot() is None and type(get_config_backend()) is FileBackend
    except Exception:  # whatever stops the look, a server the file dropped stays refused for now
        logger.debug("Access groups: judging whether the user file settled failed", exc_info=True)
        return True


def _key_notes(section: Mapping[str, Mapping[str, Any]]) -> tuple[str, ...]:
    """Keys of *section* no message is ever looked up by: a platform no platform is called (one
    differing in case is named), a server key that is not a numeric id. They are kept as written,
    and govern nothing."""
    from gateway.config import Platform
    known = {member.value for member in Platform} | set(platform_registry.registered_names())
    notes: list[str] = []
    for platform, entries in section.items():
        if platform not in known:
            meant = next((name for name in sorted(known) if name.lower() == platform.strip().lower()), None)
            notes.append(f"platform key {platform!r} names no platform" + (f" (did you mean {meant!r}?)" if meant else ""))
        else:
            notes += [f"{platform} server key {key!r} is not a numeric id" for key in entries if not ID.match(key)]
    return tuple(notes)


def _may_hold_section(path: Path, user_sig: Any) -> bool:
    """Whether the loader could find ``gateway.access_groups`` for *path*. ``False`` only when the
    user layer is this local file (the file backend, no worker snapshot), its bytes are UTF-8 and
    never spell ``access_groups`` (escapes in a double-quoted key can, so a backslash together with
    a double quote counts as a spelling), and the managed layer has no such key; any error is ``True``."""
    from agent.safe_worker_policy import worker_config_snapshot
    from hermes_cli import managed_scope
    from hermes_cli.config_backend import FileBackend, get_config_backend
    try:
        if worker_config_snapshot() is not None or type(get_config_backend()) is not FileBackend:
            return True
        if user_sig is not None:
            data = path.read_bytes()  # config-reader: ok — the file backend's own file, looked at to skip its parse
            if b"access_groups" in data or (b"\\" in data and b'"' in data):
                return True
            data.decode("utf-8-sig")
        gateway = managed_scope.load_managed_config().get("gateway")
        return isinstance(gateway, dict) and "access_groups" in gateway
    except Exception:  # whatever stops the look, the loader decides
        logger.debug("Access groups: looking at %s failed, reading it in full", path, exc_info=True)
        return True


# ``access_groups`` where a key stands: at the start of a line, or after ``{`` or ``,`` in a flow mapping.
_SECTION_KEY = re.compile(r"""(?:^|[{,])\s*(["']?)access_groups\1\s*:""")


def _sets_section(path: Path) -> bool:
    """Whether a config.yaml that does not parse sets ``access_groups``: the key outside a comment in the
    text of *path*, or a layer :func:`_may_hold_section` cannot look at (another backend, the managed
    layer, an escape that could spell the key). Whatever stops the look reads as yes."""
    from agent.safe_worker_policy import worker_config_snapshot
    from gateway.config_loader import _uncommented
    from hermes_cli import managed_scope
    from hermes_cli.config_backend import FileBackend, get_config_backend
    try:
        if worker_config_snapshot() is not None or type(get_config_backend()) is not FileBackend:
            return True
        gateway = managed_scope.load_managed_config().get("gateway")
        if isinstance(gateway, dict) and "access_groups" in gateway:
            return True
        data = path.read_bytes()  # config-reader: ok — the file backend's own file, which does not parse
        if b"\\" in data and b'"' in data:
            return True
        return any(_SECTION_KEY.search(_uncommented(line)) for line in data.decode("utf-8-sig").splitlines())
    except Exception:  # whatever stops the look, the file is held to set it
        logger.debug("Access groups: looking at %s failed, held to set the section", path, exc_info=True)
        return True


def _unreadable(previous: _Table, signature: Any, path: Path, exc: Exception) -> _Table:
    """Every server *previous* governed stays governed and refuses everyone, and no one is a bot owner:
    owners act on every server and on the host, and the edit that broke the file may have removed one.
    A server's admins stay as last read, with its groups (they answer prompts of turns already running
    there). Before any table of the file was read, which servers it governs is unknown: every server of
    every platform refuses (the callers read the file only when it may hold the section)."""
    error = f"{path.name} cannot be read ({type(exc).__name__})"
    every = previous is _NO_TABLE or None in previous.refused
    if every and None not in previous.refused:
        logger.warning("Access groups: %s; every server refuses every message until it can be read", error)
    elif previous.error is None and previous.servers:
        logger.warning("Access groups: %s; the %d governed servers refuse every message until it parses",
                       error, sum(len(entries) for entries in previous.servers.values()))
    servers = {platform: {scope_id: replace(policy, error=error) for scope_id, policy in entries.items()}
               for platform, entries in previous.servers.items()}
    refused = {None: error} if every else dict.fromkeys(previous.refused, error)
    return _Table(signature=signature, servers=_frozen(servers), restricted=previous.restricted, error=error,
                  from_file=previous.from_file, refused=MappingProxyType(refused))


def _frozen(servers: dict[str, dict[str, ServerPolicy]]) -> Mapping[str, Mapping[str, ServerPolicy]]:
    return MappingProxyType({platform: MappingProxyType(entries) for platform, entries in servers.items()})


_MALFORMED: Mapping[str, Any] = MappingProxyType({})  # a platform key whose value is not a mapping of servers


def _access_section(config: Any) -> dict[str, Mapping[str, Any]]:
    """``gateway.access_groups`` as ``{platform: {scope id: entry}}`` (ids as text); a platform whose
    value is not a mapping of servers maps to :data:`_MALFORMED`. Raises ``ValueError`` when the
    section is not a mapping: nothing in it could be trusted."""
    gateway = config.get("gateway") if isinstance(config, dict) else None
    section = gateway.get("access_groups") if isinstance(gateway, dict) else None
    if section is None:
        return {}
    if not isinstance(section, dict):
        raise ValueError("gateway.access_groups is not a mapping of platforms to servers")
    return {str(platform): {str(scope_id): entry for scope_id, entry in (entries or {}).items()}
            if isinstance(entries, dict) or entries is None else _MALFORMED for platform, entries in section.items()}


def _server(platform: str, scope_id: str, entry: Any, raw_sections: tuple,
            owners: Optional[frozenset[str]]) -> ServerPolicy:
    """*entry* validated, refused when any layer it came from writes a ``${VAR}``, its
    ``users_from`` expanded with *owners* (``None``: written with a ``${VAR}``, nobody)."""
    if any(_has_env_ref(section.get(platform, {}).get(scope_id)) for section in raw_sections):
        return ServerPolicy(platform=platform, scope_id=scope_id, error="the entry contains a ${...} reference")
    policy = parse_server(platform, scope_id, entry)
    if policy.error or not any(group.users_from for group in policy.groups):
        return policy
    groups = tuple(replace(group, users=group.users | (owners or frozenset())) if group.users_from else group
                   for group in policy.groups)
    return replace(policy, groups=groups)


def _has_env_ref(node: Any) -> bool:
    if isinstance(node, str):
        return _ENV_REF.search(node) is not None
    if isinstance(node, dict):
        return any(_has_env_ref(key) or _has_env_ref(value) for key, value in node.items())
    if isinstance(node, (list, tuple)):
        return any(_has_env_ref(item) for item in node)
    return False


def owner_ids(config: dict, platform: str, layers: tuple) -> Optional[frozenset[str]]:
    """``<platform>.allow_admin_from`` of the bot's profile (the root ``<platform>:`` block of this
    file): a list, a comma separated text or a single id; anything that is not an id (``*``
    included) names nobody. ``None`` when a layer writes it with a ``${VAR}``: the table would not
    see the variable change, so ``users_from`` names nobody. Where the list is also written in a
    block the gateway's loader may prefer (an ``extra:`` block, ``platforms.<platform>``,
    ``gateway.platforms.<platform>``, ``gateway.<platform>``), only ids every one of them lists
    count: never an owner the gateway's own config does not name."""
    def listed(layer: Any) -> Any:
        block = layer.get(platform) if isinstance(layer, dict) else None
        return block.get("allow_admin_from") if isinstance(block, dict) else None

    def ids(raw: Any) -> frozenset[str]:
        items = raw.split(",") if isinstance(raw, str) else raw if isinstance(raw, (list, tuple)) else \
            (raw,) if isinstance(raw, int) and not isinstance(raw, bool) else ()
        return frozenset(text for item in items if ID.match(text := str(item).strip()))

    if any(_has_env_ref(listed(layer)) for layer in layers):
        return None
    gateway = config.get("gateway") if isinstance(config, dict) else None
    blocks = [config.get(platform) if isinstance(config, dict) else None]
    blocks += [section.get(platform) for section in (config.get("platforms") if isinstance(config, dict) else None,
                                                    gateway.get("platforms") if isinstance(gateway, dict) else None)
               if isinstance(section, dict)]
    blocks.append(gateway.get(platform) if isinstance(gateway, dict) else None)
    blocks += [block.get("extra") for block in list(blocks) if isinstance(block, dict)]
    owners = ids(listed(config))
    for block in blocks[1:]:
        if isinstance(block, dict) and "allow_admin_from" in block:
            owners &= ids(block["allow_admin_from"])
    return owners


def _restricted_profiles_of(policy: ServerPolicy, entry: Any) -> set[str]:
    """Profiles restricted groups of *policy* run in; for an invalid entry, those
    :func:`restricted_profiles_in` reads (it may still be meant to restrict them)."""
    if not policy.error:
        return {group.profile for group in policy.groups if group.restricted}
    return restricted_profiles_in(entry)


def restricted_profiles_in(entry: Any) -> set[str]:
    """The profile of every group *entry* (a server's entry as written, valid or not) lists that does
    not say ``restricted: false``."""
    groups = entry.get("groups") if isinstance(entry, dict) else None
    return {group["profile"] for group in groups if isinstance(group, dict) and isinstance(group.get("profile"), str)
            and group.get("restricted", True) is not False} if isinstance(groups, list) else set()


# --- validation ----------------------------------------------------------------------------------


class _Invalid(ValueError):
    pass


def parse_server(platform: str, scope_id: str, raw: Any) -> ServerPolicy:
    """Validate one server entry as configured into a :class:`ServerPolicy`. Never raises: an
    invalid entry comes back with ``error`` naming the first problem (the server is then governed
    and refuses everyone)."""
    platform, scope_id = str(platform), str(scope_id)
    try:
        if _has_env_ref(raw):
            raise _Invalid("the entry contains a ${...} reference")
        if not isinstance(raw, dict):
            raise _Invalid("the entry is not a mapping")
        _known_keys(raw, _SERVER_KEYS, "the entry")
        groups = raw.get("groups")
        if not isinstance(groups, list) or not 1 <= len(groups) <= MAX_GROUPS:
            raise _Invalid(f"groups must list 1 to {MAX_GROUPS} groups")
        parsed = tuple(_group(index, item) for index, item in enumerate(groups))
        _distinct(parsed)
        return ServerPolicy(platform=platform, scope_id=scope_id, paused=_flag(raw, "paused", False, "the entry"),
                            enforce_checks=_flag(raw, "enforce_checks", True, "the entry"), groups=parsed)
    except _Invalid as exc:
        return ServerPolicy(platform=platform, scope_id=scope_id, error=str(exc))
    except Exception as exc:  # a validation bug must not let the entry through, nor raise
        logger.warning("Access groups: validating %s server %s failed", platform, scope_id, exc_info=True)
        return ServerPolicy(platform=platform, scope_id=scope_id, error=f"the entry could not be validated ({type(exc).__name__})")


def _known_keys(raw: dict, known: frozenset[str], where: str) -> None:
    unknown = sorted(str(key) for key in raw if key not in known)
    if unknown:
        raise _Invalid(f"{where} has an unknown key {unknown[0]!r}")


def _flag(raw: dict, key: str, default: bool, where: str) -> bool:
    value = raw.get(key, default)
    if not isinstance(value, bool):
        raise _Invalid(f"{where}: {key} must be true or false")
    return value


def _ids(raw: dict, key: str, where: str) -> frozenset[str]:
    value = raw.get(key, [])
    if not isinstance(value, list) or not all(
            isinstance(item, (str, int)) and not isinstance(item, bool) and ID.match(str(item).strip())
            for item in value):
        raise _Invalid(f"{where}: {key} must be a list of numeric ids")
    return frozenset(str(item).strip() for item in value)


def _group(index: int, raw: Any) -> AccessGroup:
    where = f"group {index + 1}"
    if not isinstance(raw, dict):
        raise _Invalid(f"{where} is not a mapping")
    _known_keys(raw, _GROUP_KEYS, where)
    name = raw.get("name")
    if not isinstance(name, str) or not _GROUP_NAME.match(name):
        raise _Invalid(f"{where}: name must match {_GROUP_NAME.pattern}")
    where = f"group {name!r}"
    profile = raw.get("profile")
    if not isinstance(profile, str) or not PROFILE_ID_RE.match(profile):
        raise _Invalid(f"{where}: profile must name a profile")
    users, roles = _ids(raw, "users", where), _ids(raw, "roles", where)
    users_from = raw.get("users_from", [])
    if not isinstance(users_from, list) or not all(isinstance(n, str) and n in USERS_FROM for n in users_from):
        raise _Invalid(f"{where}: users_from may only name {', '.join(sorted(USERS_FROM))}")
    if not (users or roles or users_from):
        raise _Invalid(f"{where} lists no users, roles or users_from")
    restricted, admin = _flag(raw, "restricted", True, where), _flag(raw, "admin", False, where)
    if roles and not restricted:  # whoever hands out a role cannot hand out an unchecked profile
        raise _Invalid(f"{where}: a group with roles is restricted")
    if admin and (roles or restricted):  # admins are named people
        raise _Invalid(f"{where}: an admin group lists users only and sets restricted: false")
    prompt = raw.get("prompt", "")
    if not isinstance(prompt, str) or len(prompt) > MAX_PROMPT:
        raise _Invalid(f"{where}: prompt must be text of at most {MAX_PROMPT} characters")
    return AccessGroup(name=name, profile=profile, users=users, roles=roles, restricted=restricted, admin=admin,
                       prompt=prompt, fields=_fields(raw.get("fields", {}), where, profile),
                       users_from=tuple(users_from))


def _fields(raw: Any, where: str, profile: str) -> Mapping[str, Mapping[str, Any]]:
    """Plugin id -> values. A plugin with a schema registered from *profile*'s home must validate; one
    without is kept (and passed on nowhere, ``hermes_cli.access_fields.valid_namespaces``)."""
    from hermes_cli import access_fields
    from hermes_cli.profiles import get_profile_dir
    home = get_profile_dir(profile)
    if not isinstance(raw, dict) or not all(isinstance(plugin, str) and isinstance(values, dict)
                                            and all(isinstance(name, str) for name in values)
                                            for plugin, values in raw.items()):
        raise _Invalid(f"{where}: fields must map plugin ids to field values")
    for plugin, values in raw.items():
        if access_fields.schema_for(plugin, home=home) is not None and (
                problems := access_fields.validate(plugin, values, home=home)):
            raise _Invalid(f"{where}: fields.{problems[0]}")
    return MappingProxyType({plugin: MappingProxyType(dict(values)) for plugin, values in raw.items()})


def _distinct(groups: tuple[AccessGroup, ...]) -> None:
    """Group names are unique; groups sharing a profile share its prompt and fields (the
    session key carries the profile, not the group, so a shared thread would mix them)."""
    seen: dict[str, AccessGroup] = {}
    by_profile: dict[str, AccessGroup] = {}
    for group in groups:
        if group.name in seen:
            raise _Invalid(f"group {group.name!r} is listed twice")
        seen[group.name] = group
        first = by_profile.setdefault(group.profile, group)
        if (first.prompt, _plain(first.fields)) != (group.prompt, _plain(group.fields)):
            raise _Invalid(f"groups {first.name!r} and {group.name!r} run in profile {group.profile!r} "
                           "with different prompt or fields")


def _plain(fields: Mapping[str, Mapping[str, Any]]) -> dict:
    return {plugin: dict(values) for plugin, values in fields.items()}


# --- resolution ----------------------------------------------------------------------------------


class _Outcome(NamedTuple):
    access: Resolution
    policy: Optional[ServerPolicy] = None
    # Unknown roles: every group that could be the sender's first match (for checks that only ask
    # whether the source's profile is one of them).
    candidates: tuple[AccessGroup, ...] = ()


def server_policy(runner: Any, platform: Any, scope_id: Optional[str], *,
                  adapter_profile: Optional[str] = None) -> Optional[ServerPolicy]:
    """The entry of *platform* server *scope_id*, or ``None`` when that server is not governed: no
    ``scope_id``, a receiving bot other than the default profile's (*adapter_profile* set), or no
    entry. A platform with entries but without the access-group seam, an invalid entry, a platform key
    that is not a mapping of servers (every server of it), and a file that stopped parsing (for servers
    governed before; for every server while no table of it was read) come back with ``error`` set."""
    if not scope_id or adapter_profile is not None:
        return None
    platform = str(getattr(platform, "value", platform))
    table = _table(runner)
    entries = table.servers.get(platform)
    policy = entries.get(str(scope_id)) if entries else None
    if policy is None and (error := table.refused.get(platform) or table.refused.get(None)):
        return ServerPolicy(platform=platform, scope_id=str(scope_id), error=error)
    if policy is None or policy.error:
        return policy
    # Only the live registry entry declares the seam; a plugin that replaces the platform
    # without it, or a platform not registered yet, governs nothing and refuses its servers.
    seam = _has_seam(platform)
    if _transition(("seam", platform), seam) is not False and not seam:
        logger.warning("Access groups: platform %s does not support access groups; its listed servers are refused",
                       platform)
    return policy if seam else replace(policy, error=f"platform {platform} does not support access groups")


def _has_seam(platform: str) -> bool:
    try:
        return getattr(platform_registry.get(platform), "access_groups", False) is True
    except Exception:  # a registry that cannot answer declares nothing
        logger.warning("Access groups: looking up platform %s failed", platform, exc_info=True)
        return False


def resolve(runner: Any, source: Any, *, adapter_profile: Optional[str] = None,
            role_ids: Optional[frozenset[str]] = None) -> Resolution:
    """Resolve *source* against the current table. *role_ids*: the sender's roles in the source's
    server as a connector reported them (``None``: unknown, only ``users`` groups can match).
    *adapter_profile*: the profile owning the receiving bot (``None``: the default profile's bot,
    or derived from the source's transport). A source without a ``user_id`` matches no group.
    Never raises for a source whose server is not governed."""
    return _resolve(runner, source, adapter_profile, role_ids).access


def _resolve(runner: Any, source: Any, adapter_profile: Optional[str], role_ids: Any) -> _Outcome:
    platform = getattr(getattr(source, "platform", None), "value", None)
    policy = server_policy(runner, platform, getattr(source, "scope_id", None), adapter_profile=adapter_profile) \
        if platform else None
    if policy is None:
        return _Outcome(NOT_GOVERNED)
    try:
        # A secondary profile's own bot keeps its own allowlist (a restored source names it
        # only through its provenance).
        if _receiving_bot(runner, source) is not None:
            return _Outcome(NOT_GOVERNED)
        roles = None if role_ids is None else frozenset(str(role) for role in role_ids)
        outcome = _decide(runner, policy, source, roles)
        _transition(("error", platform, policy.scope_id), False)
        return outcome
    except Exception:
        first = _transition(("error", platform, policy.scope_id), True) is not True
        logger.log(logging.WARNING if first else logging.DEBUG, "Refusing %s server %s sender %s: resolving its "
                   "access group failed", platform, policy.scope_id, getattr(source, "user_id", None), exc_info=True)
        return _Outcome(Resolution(governed=True, refusal=ERROR), policy)


def _receiving_bot(runner: Any, source: Any) -> Optional[str]:
    """The profile owning the bot that received *source* (``None``: the default profile's):
    the live transport, else the identity pinned at ingress or restored from the session."""
    owner = receiving_profile(runner, source)
    if owner is not None:
        return owner
    from gateway.session_identity import identity_of
    identity = identity_of(source)
    if identity is None or not identity.multiplexed or identity.transport_profile == _primary_name(runner):
        return None
    return identity.transport_profile


def _decide(runner: Any, policy: ServerPolicy, source: Any, roles: Optional[frozenset[str]]) -> _Outcome:
    def refused(code: str, candidates: tuple = ()) -> _Outcome:
        return _Outcome(Resolution(governed=True, refusal=code), policy, candidates)

    if getattr(source, "delivered_via_upstream_relay", False) is True:
        return refused(RELAY)
    if policy.error:
        return refused(INVALID)
    user_id = getattr(source, "user_id", None)
    if not user_id:
        return refused(UNMATCHED)
    bot = bool(getattr(source, "is_bot", False))
    if bot:
        roles = frozenset()  # bots and webhooks only through a group naming their id, never by roles
    # A paused server admits its admin groups alone, wherever they are listed (/policy resume).
    groups = tuple(group for group in policy.groups if group.admin) if policy.paused else policy.groups
    group, via_role, possible = _match(groups, str(user_id), roles)
    if possible:
        return refused(UNKNOWN_ROLES, possible + ((group,) if group is not None else ()))
    if group is None:
        return refused(PAUSED if policy.paused else UNMATCHED)
    return _Outcome(_admit(runner, policy, group, via_role and not bot), policy, (group,))


def _match(groups: tuple[AccessGroup, ...], user_id: str,
           roles: Optional[frozenset[str]]) -> tuple[Optional[AccessGroup], bool, tuple[AccessGroup, ...]]:
    """The first group naming *user_id* or one of *roles*, and whether the match depended on roles:
    a role matched, or a role group listed before the group naming the user did not. With *roles*
    unknown, the role groups listed before the first group naming the user are returned as
    ``possible``: any of them may be the real first match."""
    possible: list[AccessGroup] = []
    passed_role_group = False
    for group in groups:
        if user_id in group.users:
            return group, passed_role_group, tuple(possible)
        if not group.roles:
            continue
        passed_role_group = True
        if roles is None:
            possible.append(group)
        elif roles & group.roles:
            return group, True, ()
    return None, False, tuple(possible)


def _admit(runner: Any, policy: ServerPolicy, group: AccessGroup, via_role: bool) -> Resolution:
    """*group* matched: served profile, and the baseline check for a restricted group."""
    home = _served_home(runner, group.profile)
    served = _transition(("served", policy.platform, policy.scope_id, group.name), home is not None)
    if home is None:
        if served is not False:
            logger.warning("Access groups: %s server %s group %r is refused: profile %r is not served",
                           policy.platform, policy.scope_id, group.name, group.profile)
        return Resolution(governed=True, group=group, refusal=UNSERVED)
    if group.restricted and not _passes_check(policy, group, home, group.profile == _primary_name(runner)):
        return Resolution(governed=True, group=group, refusal=CHECK_FAILED)
    profile = group.profile if _multiplexed(runner) else None
    return Resolution(governed=True, group=group, profile=profile, via_role=via_role)


def _passes_check(policy: ServerPolicy, group: AccessGroup, home: Path, own: bool) -> bool:
    """The baseline check of *group*'s profile (only this group's fields take part); *own*: that
    profile owns the receiving bot (governed servers are the default profile's bot's). A check that
    cannot judge refuses even with ``enforce_checks: false``."""
    from gateway import access_check
    key = ("check", policy.platform, policy.scope_id, group.name)
    try:
        result = access_check.check_restricted_profile(home, platform=policy.platform, groups=[group],
                                                       receiving_bot_profile=own)
        ok, waivable = result.ok is True, result.waivable is True
        finding = (tuple(result.findings) or ("",))[0]
    except Exception:
        first = _transition(("check-error",) + key[1:], True) is not True
        logger.log(logging.WARNING if first else logging.DEBUG, "Access groups: checking profile %r of %s server %s "
                   "group %r failed", group.profile, policy.platform, policy.scope_id, group.name, exc_info=True)
        ok, waivable, finding = False, False, "the check raised"
    if ok:
        if _transition(key, "ok") not in (_UNSEEN, "ok"):
            logger.info("Access groups: profile %r passes the baseline check again (%s server %s group %r)",
                        group.profile, policy.platform, policy.scope_id, group.name)
        return True
    if waivable and not policy.enforce_checks:
        _transition(key, "waived")
        if _due(key):
            logger.warning("Access groups: profile %r fails the baseline check (%s), running %s server %s group %r "
                           "anyway (enforce_checks: false)", group.profile, finding, policy.platform,
                           policy.scope_id, group.name)
        return True
    if _transition(key, ("failed", finding)) != ("failed", finding):
        logger.warning("Access groups: %s server %s group %r is refused: profile %r fails the baseline check (%s)",
                       policy.platform, policy.scope_id, group.name, group.profile, finding)
    return False


def _multiplexed(runner: Any) -> bool:
    return bool(getattr(getattr(runner, "config", None), "multiplex_profiles", False))


def _served_home(runner: Any, profile: str) -> Optional[Path]:
    """The home of *profile* if this gateway runs turns in it: the served set under multiplexing
    (the one ``profile_routes`` are checked against, read live), else the bot's own profile alone."""
    if _multiplexed(runner):
        from gateway.run import _multiplex_profile_homes
        return next((Path(home) for name, home in _multiplex_profile_homes(runner.config) if name == profile), None)
    return policy_config_path(runner).parent if profile == _primary_name(runner) else None


def _primary_name(runner: Any) -> str:
    """The name of the bot's own profile (the runner's launch identity)."""
    name = getattr(runner, "_primary_profile_name", None)
    if isinstance(name, str) and name:
        return name
    if _multiplexed(runner):
        return "default"
    from hermes_cli.profiles import get_active_profile_name
    return get_active_profile_name() or "default"


def _profile_key(runner: Any, profile: Optional[str]) -> str:
    """A profile name with ``None``/empty read as the bot's own (how ``source.profile`` reads)."""
    return profile or _primary_name(runner)


def _group_in(runner: Any, outcome: _Outcome, profile: str) -> Optional[AccessGroup]:
    """The group *outcome* admits the source with, when it runs in *profile*; with the sender's
    roles unknown, the first of the groups that could be its first match admitted there (groups
    of one profile share its prompt and fields)."""
    access = outcome.access
    if access.admitted:
        return access.group if _profile_key(runner, access.profile) == profile else None
    if access.refusal != UNKNOWN_ROLES or outcome.policy is None:
        return None
    return next((group for group in outcome.candidates
                 if (admitted := _admit(runner, outcome.policy, group, bool(group.roles))).admitted
                 and _profile_key(runner, admitted.profile) == profile), None)


def _role_checked(source: Any) -> bool:
    """A source whose role grant was checked against the connector before this admission and
    carries no roles itself: a queued row restored for execution (``reauthorize: roles``, checked
    by ``reauthorize_roles`` in the preflight). The flag requests that check; it never grants."""
    return getattr(source, "role_authorized", False) is True and getattr(source, "sender_role_ids", None) is None


def source_resolution(runner: Any, source: Any) -> Resolution:
    """:func:`resolve` with the roles the receiving adapter put on *source* (``sender_role_ids``)."""
    return resolve(runner, source, role_ids=getattr(source, "sender_role_ids", None))


def receiving_profile(runner: Any, source: Any, adapter_profile: Optional[str] = None) -> Optional[str]:
    """*adapter_profile*, else the profile owning the adapter *source* still carries as provenance
    (sources built outside ``build_source``); ``None`` = the default profile's bot."""
    if adapter_profile is None:
        owner = runner._transport_owner(source) if callable(getattr(source, "_transport_adapter_ref", None)) else None
        if isinstance(owner, tuple):
            adapter_profile = owner[1]
    return adapter_profile


def route(runner: Any, source: Any, *, adapter_profile: Optional[str] = None) -> Optional[Resolution]:
    """``_profile_name_for_source``'s first step: ``None`` when *source*'s server is not governed
    (``profile_routes`` decide), else its admitted resolution (``.profile`` is the profile to run in,
    ``None`` the bot's own). A refusal, or an error resolving the source, raises
    ``ProfileRouteRejected``: the message is dropped, never run in the bot's profile."""
    from gateway.profile_routing import ProfileRouteRejected
    try:
        access = resolve(runner, source, adapter_profile=adapter_profile,
                         role_ids=getattr(source, "sender_role_ids", None))
        if not access.governed:
            return None
        admitted = access.admitted
        _note_sender(source, access)
    except Exception as exc:
        logger.warning("Rejecting %s/%s: access group resolution failed",
                       getattr(source, "platform", None), getattr(source, "chat_id", None), exc_info=True)
        raise ProfileRouteRejected(ERROR) from exc
    if not admitted:
        raise ProfileRouteRejected(access.refusal or ERROR)
    return access


def _note_sender(source: Any, access: Resolution) -> None:
    """One INFO line when a sender's refusal reason changes (the drop itself logs at DEBUG); an
    admitted sender is forgotten, so only refused ones take room in the log state."""
    platform = getattr(getattr(source, "platform", None), "value", None)
    key = ("sender", platform, getattr(source, "scope_id", None), getattr(source, "user_id", None))
    if access.refusal is None:
        _forget(key)
    elif _transition(key, access.refusal) != access.refusal:
        logger.info("Access groups: refusing %s server %s sender %s (%s)", platform, key[2], key[3], access.refusal)


def authorize(runner: Any, source: Any, *, allow_adapter_delegation: bool = True,
              role_ids: Optional[frozenset[str]] = None) -> Optional[bool]:
    """The authorization verdict access groups give *source*; ``None`` when its server is not
    governed (today's allowlists decide). Governed: authorized exactly when a group admits the sender
    and runs it in ``source.profile`` (empty = the bot's profile); classic allowlists, pairing,
    ``allow_bots`` and relay grant nothing there. ``allow_adapter_delegation=False`` ignores the
    roles the adapter reported on the source (only ``users`` groups match); explicit *role_ids* are
    roles a connector reported just now (a queued admission's fresh member lookup), kept for the
    sender when a group admits it with them. A source flagged ``role_authorized`` without roles (a
    queued row restored for execution) is decided with those kept roles, never by its flag: a sender
    whose roles were not checked against the groups (its server was not governed during that check)
    has unknown roles."""
    fresh = role_ids is not None
    if role_ids is None and allow_adapter_delegation:
        role_ids = getattr(source, "sender_role_ids", None)
        if role_ids is None and _role_checked(source):
            role_ids = _checked_roles(source)
    outcome = _resolve(runner, source, None, role_ids)
    if not outcome.access.governed:
        return None
    admitted = outcome.access.admitted and _profile_key(runner, outcome.access.profile) == \
        _profile_key(runner, getattr(source, "profile", None))
    if admitted and fresh:
        _keep_checked_roles(source, role_ids)
    return admitted


# (platform, server, user) -> (when, roles) a group admitted the sender with after a fresh member
# lookup; the execution of a queued row follows its preflight's lookup within moments.
_CHECKED_ROLES: OrderedDict[tuple, tuple[float, frozenset[str]]] = OrderedDict()
CHECKED_ROLES_TTL_S = 60.0
_CHECKED_ROLES_MAX = 4096


def _sender(source: Any) -> tuple:
    return (getattr(getattr(source, "platform", None), "value", None), str(getattr(source, "scope_id", None)),
            str(getattr(source, "user_id", None)))


def _keep_checked_roles(source: Any, roles: Any) -> None:
    with _STATES_LOCK:
        _CHECKED_ROLES.pop(key := _sender(source), None)
        _CHECKED_ROLES[key] = (_monotonic(), frozenset(str(role) for role in roles))
        if len(_CHECKED_ROLES) > _CHECKED_ROLES_MAX:
            _CHECKED_ROLES.popitem(last=False)


def _checked_roles(source: Any) -> Optional[frozenset[str]]:
    """The roles a fresh member lookup admitted *source*'s sender with, if that was recent."""
    kept = _CHECKED_ROLES.get(_sender(source))
    return kept[1] if kept is not None and _monotonic() - kept[0] < CHECKED_ROLES_TTL_S else None


def admits_internal(runner: Any, source: Any) -> bool:
    """Whether an internal event (auto-resume, plugin injection, heartbeat) for *source* may run:
    always for an ungoverned server; for a governed one, only when a group the sender may match
    runs in the source's profile: not while the server is invalid or paused (admin groups aside),
    not when no such group runs there any more, not when that profile fails the baseline check.
    The sender's roles are not looked up again: an internal event carries no new input of theirs."""
    outcome = _resolve(runner, source, None, None)
    if not outcome.access.governed:
        return True
    policy = outcome.policy
    if policy is None:  # a governed outcome carries its entry; refuse should it ever not
        return False
    profile = _profile_key(runner, getattr(source, "profile", None))
    admitted = _group_in(runner, outcome, profile) is not None
    key = ("internal", policy.platform, policy.scope_id, profile)
    if _transition(key, admitted) is not False and not admitted:
        logger.info("Access groups: dropping internal events of %s server %s in profile %r: no group runs them there",
                    policy.platform, policy.scope_id, profile)
    return admitted


def ingress_profile(runner: Any, source: Any, *, adapter_profile: Optional[str], owner_name: str) -> Optional[str]:
    """The runtime profile the session authority's provenance check expects for *source*
    (``gateway.session_ingress_context._runtime_profile``, multiplexed only): ``None`` when its
    server is not governed (``profile_routes`` decide), else the group's profile, *owner_name*
    standing for the bot's own. *adapter_profile*: the receiving bot's profile (``None`` = the
    default's). Raises ``AuthorityRefusal`` for a governed source that is refused.

    A source restored from storage carries no roles: its stored profile is expected when one of
    the groups that could be its sender's first match runs there. That admits nobody by itself;
    the authorization of the admission (``authorize``, roles fetched again) decides."""
    outcome = _resolve(runner, source, adapter_profile, getattr(source, "sender_role_ids", None))
    access = outcome.access
    if not access.governed:
        return None
    if access.admitted:
        return access.profile or owner_name
    stored = getattr(source, "profile", None) or owner_name
    if access.refusal == UNKNOWN_ROLES:
        if _group_in(runner, outcome, _profile_key(runner, getattr(source, "profile", None))) is not None:
            return stored
        raise AuthorityRefusal("admission_conflict")
    raise AuthorityRefusal("profile_mismatch")


def current_access() -> Optional[AccessContext]:
    """The access group serving the current turn, also inside plugin hook callbacks; ``None``
    outside a turn and for a turn whose server is not governed. The gateway binds each turn's
    source when it binds the session (``gateway.session_context.session_access_source``); threads
    that copy the turn's context (tools, sub-agents) and ``/background`` see it too. Cron jobs and
    other runs outside a gateway turn get ``None``: a memory provider in a restricted profile then
    has no fields and reads and writes nothing."""
    from gateway.session_context import session_access_source
    from hermes_cli import access_fields
    source = session_access_source()
    if source is None:
        return None
    runner = _live_runner()
    outcome = _resolve(runner, source, None, getattr(source, "sender_role_ids", None))
    profile = _profile_key(runner, getattr(source, "profile", None))
    group = _group_in(runner, outcome, profile) if outcome.access.admitted or _role_checked(source) else None
    if group is None:
        return None
    # Only what the serving profile's plugins registered; read-only views of copies: a plugin cannot
    # change the group, nor what the next caller is given.
    try:
        home = _served_home(runner, group.profile)
    except Exception:  # the served set cannot be read: no plugin's fields
        logger.debug("Access groups: the home of profile %r is unknown, no fields", group.profile, exc_info=True)
        home = None
    fields = {plugin: MappingProxyType(copy.deepcopy(dict(values))) for plugin, values in
              (access_fields.valid_namespaces(group.fields, home=home) if home is not None else {}).items()}
    return AccessContext(platform=source.platform.value, scope_id=str(source.scope_id), group=group.name,
                         profile=profile, restricted=group.restricted, admin=group.admin,
                         fields=MappingProxyType(fields))


def _live_runner() -> Any:
    """This process's gateway runner, if one runs here; ``gateway.run`` is not imported for it
    (a CLI process has none)."""
    run = sys.modules.get("gateway.run")
    return run._gateway_runner_ref() if run is not None else None


def admin_ids(policy: ServerPolicy) -> frozenset[str]:
    """User ids of the server's admin groups (``admin: true``; those list ``users`` only)."""
    return frozenset(user for group in policy.groups if group.admin for user in group.users)


def bot_owner_ids(runner: Any, platform: Any) -> frozenset[str]:
    """The bot's owners on *platform*, as the table read them where ``users_from`` reads them:
    ``<platform>.allow_admin_from`` of the root block of the file :func:`policy_config_path` names
    (:func:`owner_ids`), so a change reaches them when it reaches the groups. Nobody while that list
    is written with a ``${VAR}`` or the file cannot be read. Every question about a governed server
    "is this sender one of the bot's owners" asks this, never the configuration the gateway started with."""
    return _table(runner).owners.get(str(getattr(platform, "value", platform)), frozenset())


def restricted_profiles(runner: Any = None) -> frozenset[str]:
    """Profiles some restricted group of a governed server runs in (the ``restricted_profile`` a
    memory provider is initialized with, on every path that builds an agent). Without *runner* the
    table of :func:`policy_config_path` is read; while it, or a platform's key in it, cannot be read,
    the profiles of the last table read count (none before a table of it was read)."""
    return _table(runner).restricted


def policy_config_path(runner: Any = None) -> Path:
    """The ``config.yaml`` holding ``gateway.access_groups``: the one the runner reads
    ``profile_routes`` from (the default root's under multiplexing, else the launching home's).
    Without *runner*: this process's gateway runner if one runs here, else the default root's
    (multiplexing is the gateway's topology; ``multiplex_profiles: false`` no longer opts out)."""
    from hermes_constants import get_default_hermes_root, get_hermes_home
    runner = runner if runner is not None else _live_runner()
    config = getattr(runner, "config", None) if runner is not None else None
    if runner is not None and not getattr(config, "multiplex_profiles", False):
        return Path(get_hermes_home()) / "config.yaml"
    return Path(get_default_hermes_root()) / "config.yaml"


def table_error(runner: Any = None) -> Optional[str]:
    """Why the table could not be read (the file does not parse), while that lasts; else ``None``.
    While no server is governed, a file that never spells ``access_groups`` is not parsed for the
    table and reports nothing."""
    return _table(runner).error


def table_notes(runner: Any = None) -> tuple[str, ...]:
    """Keys of ``gateway.access_groups`` that govern nothing as written: an unknown platform key, a
    server key that is not a numeric id."""
    return _table(runner).notes


# --- log state: one line per change, not per message ------------------------------------------

_UNSEEN = object()
# Server, group and platform states (bounded by the configuration), and refused senders (bounded
# here): many refused senders must not push a failing group's state out and re-log it.
_STATES: OrderedDict[tuple, Any] = OrderedDict()
_SENDERS: OrderedDict[tuple, Any] = OrderedDict()
_SENDERS_MAX = 4096
_STATES_MAX = 1 << 16
_STATES_LOCK = threading.Lock()
_WARNED_AT: dict[tuple, float] = {}
_WAIVED_WARNING_INTERVAL_S = 60.0


def _transition(key: tuple, state: Any) -> Any:
    """Record *state* for *key*; return the previous one (:data:`_UNSEEN` the first time)."""
    states = _SENDERS if key[0] == "sender" else _STATES
    if (previous := states.get(key, _UNSEEN)) == state and previous is not _UNSEEN:
        return previous  # unchanged: no reordering, no lock (the common case, per resolution)
    with _STATES_LOCK:
        previous = states.pop(key, _UNSEEN)
        states[key] = state
        if len(states) > (_SENDERS_MAX if states is _SENDERS else _STATES_MAX):
            states.popitem(last=False)
    return previous


def _forget(key: tuple) -> None:
    with _STATES_LOCK:
        (_SENDERS if key[0] == "sender" else _STATES).pop(key, None)


def _due(key: tuple) -> bool:
    """At most once per :data:`_WAIVED_WARNING_INTERVAL_S` per *key*."""
    now = time.monotonic()
    with _STATES_LOCK:
        if now - _WARNED_AT.get(key, -_WAIVED_WARNING_INTERVAL_S) < _WAIVED_WARNING_INTERVAL_S:
            return False
        _WARNED_AT[key] = now
    return True
