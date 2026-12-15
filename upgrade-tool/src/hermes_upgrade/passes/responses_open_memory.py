"""Read configuration and terminal proofs without starting an API adapter."""

import json
import sqlite3
from dataclasses import dataclass
from pathlib import PurePosixPath, PureWindowsPath

from ruamel.yaml import YAMLError as RuamelError
from yaml import YAMLError as PyYAMLError

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.api import HomeView
from hermes_upgrade.lib import effective_config as config
from hermes_upgrade.lib import sqlitex
from hermes_upgrade.lib.writers import config as raw_config
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.machine import Machine

DATUM = "response_store.db"
TRIMMED = RELEASES[RELEASES.index("0.21.1") :]
IDENTITIES = RELEASES[RELEASES.index("0.22.1") :]
PREFIX = "gateway.terminal_admission.v1."


@dataclass(frozen=True, slots=True)
class Memory:
    active: bool
    wal: bool
    tighten: bool
    mode_only: bool = False
    unresolved_owner: bool = False


@dataclass(slots=True)
class ResponseOpen:
    journal_attempted: bool = False
    constructor_ran: bool = False


type State = PassState[Memory]


def constructor_pending(state: State) -> bool:
    # One tagged open gets two canonical reads, not a convergence loop.
    invocation = state.invocation
    return state.extra.active and not state.extra.mode_only and not state.extra.unresolved_owner and not (
        isinstance(invocation, ResponseOpen) and invocation.constructor_ran
    )


def known_owner(home: HomeView, key: str, machine: Machine) -> bool:
    path = PureWindowsPath if machine.family == "win32" else PurePosixPath
    return path(home.location(key)).parent == path(home.location())


def _mapping(value: object) -> dict:
    return value if isinstance(value, dict) else {}


def gateway_launch_selected(home: HomeView) -> bool:
    # Independent selection of a named launch is not established by its store.
    if not home.is_root:
        return False
    try:
        status = json.loads(home.read_text("gateway_state.json"))
        if isinstance(status, dict) and status.get("desired_state") == "stopped":
            return False
    except (OSError, ValueError):
        pass  # lack of intent is not positive launch evidence
    try:
        if home.store_exists("state.db"):
            db = home.store_reader("state.db")
            if sqlitex.table_exists(db, "delivery_obligations") or (
                sqlitex.table_exists(db, "gateway_routing")
                and db.execute("SELECT 1 FROM gateway_routing LIMIT 1").fetchone() is not None
            ):
                return True
    except (OSError, ValueError, sqlite3.Error):
        pass
    try:
        mirror = json.loads(home.read_text("sessions/sessions.json"))
    except (OSError, ValueError):
        return False
    return isinstance(mirror, dict) and any(
        isinstance(entry, dict) and entry.get("session_key") == key
        and all(isinstance(entry.get(k), str) and entry[k]
                for k in ("session_id", "created_at", "updated_at"))
        for key, entry in mirror.items() if key != "_README"
    )


@dataclass(frozen=True, slots=True)
class ApiStartup:
    constructor: bool = False
    publication: bool = False
    usable_key: bool = False


def usable_config(home: HomeView, target: str, machine: Machine):
    # Interim: read_home may mask a cold parse error with defaults.
    try:
        if home.is_file("config.yaml"):
            raw_config.load(target, home.read_bytes("config.yaml"))
        return config.read_home(target, home, machine)
    except (OSError, ValueError, PyYAMLError, RuamelError):
        return config.NOT_REPRODUCIBLE


def sqlite_provider(home: HomeView, target: str, machine: Machine) -> bool:
    # v0.23.3:R:180-185 first binds the persistence reader (v0.23.2:R:188 still opens SQLite directly).
    if target not in RELEASES[RELEASES.index("0.23.3"):]:
        return True
    settings = usable_config(home, target, machine)
    provider = config.lookup(settings, "persistence.provider", default="sqlite")
    if provider is config.UNRESOLVED or provider is config.NOT_REPRODUCIBLE:
        return False
    # v0.23.3:persistence_assembly.py:162-169 treats a falsey provider as absent.
    return not provider or provider == "sqlite"


def api_dependency_available(target: str, home: HomeView, machine: Machine) -> bool | None:
    # The target interpreter must import `from aiohttp import web`. Even where
    # core requires aiohttp on Python >=3.14, the target can run on older Python.
    # The tool's own interpreter and installed extras do not answer that probe.
    return None


def api_startup(home: HomeView, target: str, machine: Machine) -> ApiStartup:
    if api_dependency_available(target, home, machine) is not True:
        return ApiStartup()
    data = usable_config(home, target, machine)
    if data is config.NOT_REPRODUCIBLE or data is config.UNRESOLVED:
        return ApiStartup()
    try:
        legacy = json.loads(home.read_text("gateway.json")) if home.is_file("gateway.json") else {}
        env = config.build_environment(target, home, machine)
    except (OSError, ValueError):
        return ApiStartup()
    raw = _mapping(config.lookup(legacy, "platforms.api_server")).copy()
    extra = _mapping(raw.get("extra")).copy()
    explicit = False
    for path in ("gateway.platforms.api_server", "platforms.api_server", "gateway.api_server"):
        value = config.lookup(data, path)
        if value is config.UNRESOLVED or value is config.NOT_REPRODUCIBLE:
            return ApiStartup()
        block = _mapping(value)
        explicit |= "enabled" in block
        raw.update(block)
        extra.update(_mapping(block.get("extra")))
    enabled_value = raw.get("enabled")
    key = extra.get("key", raw.get("key") if target in IDENTITIES else None)
    env_key = env.get("API_SERVER_KEY")
    if any(v is config.UNRESOLVED or v is config.NOT_REPRODUCIBLE for v in (enabled_value, env_key)):
        return ApiStartup()
    enabled = _enabled(enabled_value)
    if _usable(env_key):
        key = env_key
        enabled |= not explicit
        value = env.get("API_SERVER_HOST")
        if value is not None and (not isinstance(value, str) or value != ""):
            extra["host"] = value
        value = env.get("API_SERVER_PORT")
        if value is config.UNRESOLVED or value is config.NOT_REPRODUCIBLE or _port(value) is not None:
            extra["port"] = value
    # The tagged multiplex credential prefilter exempts port-binding adapters
    # (v1.0.2 gateway/run.py:1756-1766). Connect independently validates the key.
    credential = _usable(key)
    constructs = enabled
    flat_host = raw.get("host") if target in IDENTITIES else None
    host = extra.get("host", flat_host if flat_host is not None else env.get("API_SERVER_HOST", "127.0.0.1"))
    flat_port = raw.get("port") if target in IDENTITIES else None
    port = extra.get("port", flat_port if flat_port is not None else env.get("API_SERVER_PORT"))
    # The constructor coerces malformed ports to 8642. Integer ports outside
    # the socket range are still a known connect veto.
    unknown_port = port is config.UNRESOLVED or port is config.NOT_REPRODUCIBLE
    port_number = None if unknown_port else _port(port)
    usable_port = not unknown_port and (port_number is None or 0 <= port_number <= 65535)
    return ApiStartup(constructs, constructs and credential and isinstance(host, str) and usable_port,
                      credential)


def _enabled(value: object) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"true", "yes", "on", "1"}
    return isinstance(value, (bool, int, float)) and bool(value)


def _port(value: object) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _usable(key: object) -> bool:
    # v1.0.2 hermes_cli/auth.py:280-312; do not retain or expose the value.
    if not isinstance(key, str):
        return False
    cleaned = key.strip()
    if len(cleaned) < 16:
        return False
    key = cleaned.lower()
    if key.startswith("your_") and key.endswith("_here"):
        return False
    compact = key.replace(" ", "").replace("-", "").replace("_", "")
    if compact and set(compact) == {"x"}:
        return False
    return not any(
        key.startswith(prefix) and set(key[len(prefix) :]) == {"x"} for prefix in ("sk-", "ghp_", "hf_")
    )


def prefer_wal(home: HomeView, machine: Machine, target: str) -> bool:
    # v2026.8.13 hermes_state.py:876-929,998-1042; v0.23.3 sqlite_support.py:801-809.
    version = machine.sqlite_version
    if (3, 7, 0) <= version < (3, 51, 3) and not (
        (3, 50, 7) <= version < (3, 51, 0) or (3, 44, 6) <= version < (3, 45, 0)
    ):
        return False
    journal = config.lookup(usable_config(home, target, machine), "database.journal_mode")
    if journal is config.UNRESOLVED or journal is config.NOT_REPRODUCIBLE:
        return False
    if isinstance(journal, str) and journal.strip().lower() == "delete":
        return False
    mount = machine.mount_type(home.location(DATUM)).lower()
    return not mount.startswith(("nfs", "cifs", "smb", "9p", "virtiofs", "fuse.virtiofs"))


class InvalidResponseIdentity(Exception):
    """The tagged string operations rejected a stored ID."""


def terminal(home: HomeView, ids: list[str]) -> set[str]:
    # v0.22.1 gateway/platforms/api_server_response_store.py:151-172.
    if not ids or not home.store_exists("state.db"):
        return set()
    result = set()
    try:
        db = home.store_reader("state.db")
        for start in range(0, len(ids), 500):
            batch = ids[start : start + 500]
            marks = ",".join("?" for _ in batch)
            result.update(
                r[0]
                for r in db.execute(
                    "SELECT admission_id FROM session_admissions WHERE status='terminal' "
                    f"AND admission_id IN ({marks})",
                    batch,
                )
            )
            try:
                tombstones = [PREFIX + aid for aid in batch]
            except TypeError as exc:
                raise InvalidResponseIdentity from exc
            result.update(
                r[0][len(PREFIX) :]
                for r in db.execute(
                    f"SELECT key FROM state_meta WHERE key IN ({marks})",
                    tombstones,
                )
            )
    except sqlite3.Error, OSError:
        return set()
    return result
