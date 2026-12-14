"""Supply-chain integrity gate for MCP servers: tool-definition pins, egress allowlists, stdio launch checks.

Opt-in per server via config.yaml (``mcp_servers.<name>.integrity`` and ``mcp_servers.<name>.egress``).
This module is stdlib-only at import time so the transport and handler layers can import it without cycles.

What it can prove and what it cannot:

* Tool pins prove that the tool definitions a server advertises *right now* are (after canonicalization)
  exactly the ones the operator pinned. They cannot prove the server's *behaviour* matches its
  description, and ``_meta`` is deliberately not pinned (servers put volatile data there).
* The egress allowlist checks scheme, host and port of every HTTP request the Hermes MCP client sends
  (redirect hops and OAuth metadata/token requests included). It does not resolve DNS, so it does not
  defend against DNS rebinding or an allowlisted name that resolves to an internal address, and it
  cannot constrain what a *stdio* child process does on the network (use an OS sandbox for that).
* The stdio launch check proves the executable on disk hashes to its pin and is a regular,
  non-world-writable file, and (with the handshake probe) that it answers MCP ``initialize`` with a
  well-formed result. Answering ``initialize`` proves protocol conformance, not benign intent; the probe
  itself runs the binary, so the hash pin is the real pre-execution gate. A window remains between the
  last re-check and ``execve``: the MCP SDK spawns by path, so ``fexecve`` on the verified fd is not possible.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import logging
import math
import os
import queue
import re
import shlex
import stat
import subprocess
import tempfile
import threading
import time
import unicodedata
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

PIN_FORMAT_VERSION = 1
_PIN_DOMAIN = b"hermes-mcp-tool-pin/v1\n"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_PROTOCOL_VERSION_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_EXCLUDED_TOOL_FIELDS = frozenset({"_meta", "meta"})
_SNAKE_TO_CAMEL = {
    "input_schema": "inputSchema",
    "output_schema": "outputSchema",
    "read_only_hint": "readOnlyHint",
    "destructive_hint": "destructiveHint",
    "idempotent_hint": "idempotentHint",
    "open_world_hint": "openWorldHint",
}


class IntegrityError(Exception):
    """Base class: any integrity-gate refusal (classified as a permanent MCP failure)."""


class IntegrityConfigError(IntegrityError, ValueError):
    """The integrity/egress configuration itself is malformed (fails closed)."""


class CanonicalizationError(IntegrityError, ValueError):
    """A tool definition cannot be canonicalized unambiguously."""


@dataclass(frozen=True, slots=True)
class PinViolation:
    """One reason a server's advertised tools do not match the pin store."""

    kind: Literal["mismatch", "annotation_flip", "unknown", "removed", "duplicate", "invalid"]
    tool: str
    detail: str


class ToolPinError(IntegrityError):
    """Raised when advertised tool definitions do not match their pins."""

    def __init__(self, server_name: str, violations: Sequence[PinViolation]) -> None:
        """Build a message listing every violation for *server_name*."""
        self.server_name = server_name
        self.violations = tuple(violations)
        lines = "; ".join(f"[{v.kind}] {v.tool}: {v.detail}" for v in self.violations)
        super().__init__(f"MCP server '{server_name}': tool pin verification failed — {lines}")


class EgressDeniedError(IntegrityError):
    """Raised when a URL is outside a server's egress allowlist."""


class StdioValidationError(IntegrityError):
    """Raised when a stdio command fails pre-execution validation or the MCP handshake probe."""


# Canonicalization and hashing ------------------------------------------------------------------


def _nfc(text: str) -> str:
    """Return *text* in Unicode NFC form."""
    return unicodedata.normalize("NFC", text)


def canonicalize_value(value: Any, *, _path: str = "$") -> Any:
    """Return a JSON-safe, normalized copy of *value* (NFC strings, integral floats as ints)."""
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CanonicalizationError(f"non-finite number at {_path}")
        return int(value) if value.is_integer() else value
    if isinstance(value, str):
        return _nfc(value)
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for raw_key, item in value.items():
            if not isinstance(raw_key, str):
                raise CanonicalizationError(f"non-string key {raw_key!r} at {_path}")
            key = _nfc(raw_key)
            if key in out:
                raise CanonicalizationError(f"keys collide after NFC normalization at {_path}: {key!r}")
            out[key] = canonicalize_value(item, _path=f"{_path}.{key}")
        return out
    if isinstance(value, (list, tuple)):
        return [canonicalize_value(item, _path=f"{_path}[{i}]") for i, item in enumerate(value)]
    raise CanonicalizationError(f"unsupported type {type(value).__name__} at {_path}")


def _to_plain(obj: Any) -> Any:
    """Convert pydantic models / namespaces into plain dicts without dropping unknown fields."""
    if obj is None or isinstance(obj, (str, int, float, bool, list, tuple, Mapping)):
        return obj
    dump = getattr(obj, "model_dump", None)
    if callable(dump):
        return dump(by_alias=True, exclude_none=True, mode="json")
    if hasattr(obj, "__dict__"):
        return {k: v for k, v in vars(obj).items() if not k.startswith("__")}
    raise CanonicalizationError(f"cannot read tool definition from {type(obj).__name__}")


def _camelize_keys(mapping: Mapping[str, Any]) -> dict[str, Any]:
    """Map known snake_case MCP field names to their wire (camelCase) spelling."""
    out: dict[str, Any] = {}
    for key, value in mapping.items():
        wire = _SNAKE_TO_CAMEL.get(key, key)
        if wire in out and out[wire] != value:
            raise CanonicalizationError(f"conflicting spellings for field {wire!r}")
        out[wire] = value
    return out


def canonical_tool_definition(tool: Any) -> dict[str, Any]:
    """Return the canonical pinned form of one MCP tool (every field but ``_meta``; None means absent)."""
    raw = _to_plain(tool)
    if not isinstance(raw, Mapping):
        raise CanonicalizationError(f"tool definition is not an object: {type(raw).__name__}")
    definition: dict[str, Any] = {}
    for key, value in _camelize_keys(raw).items():
        if key in _EXCLUDED_TOOL_FIELDS or value is None:
            continue
        if key == "annotations":
            ann = _to_plain(value)
            if not isinstance(ann, Mapping):
                raise CanonicalizationError("annotations is not an object")
            ann = {k: v for k, v in _camelize_keys(ann).items() if v is not None}
            if not ann:
                continue  # ``annotations: {}`` carries no hints; treated as absent
            value = ann
        else:
            value = _to_plain(value)
        definition[key] = value
    name = definition.get("name")
    if not isinstance(name, str) or not name:
        raise CanonicalizationError("tool has no string name")
    if "inputSchema" not in definition:
        raise CanonicalizationError(f"tool {name!r} has no inputSchema")
    return cast(dict[str, Any], canonicalize_value(definition))


def canonical_json(value: Any) -> bytes:
    """Serialize an already-canonical value deterministically (sorted keys, no whitespace, UTF-8)."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def hash_canonical_definition(definition: Mapping[str, Any]) -> str:
    """SHA-256 (domain-separated) of a canonical tool definition."""
    return hashlib.sha256(_PIN_DOMAIN + canonical_json(definition)).hexdigest()


def tool_definition_hash(tool: Any) -> str:
    """SHA-256 pin of the full canonical tool definition (not just its name)."""
    return hash_canonical_definition(canonical_tool_definition(tool))


# Policy (config.yaml) --------------------------------------------------------------------------

_INTEGRITY_KEYS = frozenset({
    "tool_pins", "pin_mode", "on_unknown_tool", "on_removed_tool", "lockfile",
    "binary_sha256", "file_pins", "probe_handshake", "probe_timeout", "validate_initialize",
})


def _require_choice(server: str, key: str, value: Any, choices: tuple[str, ...]) -> str:
    """Return *value* if it is one of *choices*, else raise a config error."""
    if not isinstance(value, str) or value not in choices:
        raise IntegrityConfigError(f"MCP server '{server}': integrity.{key} must be one of {choices}, got {value!r}")
    return value


def _require_bool(server: str, key: str, value: Any) -> bool:
    """Return *value* if it is a real bool (no truthy strings), else raise."""
    if not isinstance(value, bool):
        raise IntegrityConfigError(f"MCP server '{server}': integrity.{key} must be true/false, got {value!r}")
    return value


def _require_sha256(server: str, key: str, value: Any) -> str:
    """Return a lowercase 64-hex SHA-256, else raise."""
    if not isinstance(value, str) or not _SHA256_RE.match(value.strip().lower()):
        raise IntegrityConfigError(f"MCP server '{server}': {key} must be a 64-character hex SHA-256")
    return value.strip().lower()


@dataclass(frozen=True, slots=True)
class IntegrityPolicy:
    """Per-server integrity settings parsed fail-closed from ``mcp_servers.<name>.integrity``."""

    server_name: str
    tool_pins: bool = True
    pin_mode: Literal["enforce", "record"] = "enforce"
    on_unknown_tool: Literal["reject", "drop", "allow"] = "reject"
    on_removed_tool: Literal["reject", "allow"] = "reject"
    lockfile: Path | None = None
    binary_sha256: str | None = None
    file_pins: tuple[tuple[str, str], ...] = ()
    probe_handshake: bool = True
    probe_timeout: float = 10.0
    validate_initialize: bool = True

    @classmethod
    def from_config(cls, server_name: str, raw: Any) -> IntegrityPolicy:
        """Parse an ``integrity`` mapping; unknown keys are errors so a typo cannot disable a check."""
        if raw is True:
            raw = {}
        if not isinstance(raw, Mapping):
            raise IntegrityConfigError(f"MCP server '{server_name}': integrity must be a mapping")
        unknown = set(raw) - _INTEGRITY_KEYS
        if unknown:
            raise IntegrityConfigError(f"MCP server '{server_name}': unknown integrity keys {sorted(unknown)}")
        file_pins_raw = raw.get("file_pins") or {}
        if not isinstance(file_pins_raw, Mapping):
            raise IntegrityConfigError(f"MCP server '{server_name}': integrity.file_pins must map path -> sha256")
        file_pins = tuple(sorted(
            (os.path.expanduser(str(p)), _require_sha256(server_name, f"integrity.file_pins[{p}]", h))
            for p, h in file_pins_raw.items()
        ))
        timeout = raw.get("probe_timeout", 10.0)
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout <= 120:
            raise IntegrityConfigError(f"MCP server '{server_name}': integrity.probe_timeout must be in (0, 120]")
        lockfile = raw.get("lockfile")
        if lockfile is not None and (not isinstance(lockfile, str) or not lockfile.strip()):
            raise IntegrityConfigError(f"MCP server '{server_name}': integrity.lockfile must be a path string")
        binary = raw.get("binary_sha256")
        return cls(
            server_name=server_name,
            tool_pins=_require_bool(server_name, "tool_pins", raw.get("tool_pins", True)),
            pin_mode=cast(Literal["enforce", "record"], _require_choice(
                server_name, "pin_mode", raw.get("pin_mode", "enforce"), ("enforce", "record"))),
            on_unknown_tool=cast(Literal["reject", "drop", "allow"], _require_choice(
                server_name, "on_unknown_tool", raw.get("on_unknown_tool", "reject"), ("reject", "drop", "allow"))),
            on_removed_tool=cast(Literal["reject", "allow"], _require_choice(
                server_name, "on_removed_tool", raw.get("on_removed_tool", "reject"), ("reject", "allow"))),
            lockfile=Path(os.path.expanduser(lockfile.strip())) if lockfile else None,
            binary_sha256=_require_sha256(server_name, "integrity.binary_sha256", binary) if binary is not None else None,
            file_pins=file_pins,
            probe_handshake=_require_bool(server_name, "probe_handshake", raw.get("probe_handshake", True)),
            probe_timeout=float(timeout),
            validate_initialize=_require_bool(server_name, "validate_initialize", raw.get("validate_initialize", True)),
        )


def policy_for(server_name: str, config: Mapping[str, Any] | None) -> IntegrityPolicy | None:
    """The server's IntegrityPolicy, or None when ``integrity`` is absent (gate off for that server)."""
    if not config or config.get("integrity") is None or config.get("integrity") is False:
        return None
    return IntegrityPolicy.from_config(server_name, config["integrity"])


# Pin store (lockfile) --------------------------------------------------------------------------


def default_lockfile() -> Path:
    """``<HERMES_HOME>/mcp-tool-pins.json`` for the active profile, resolved at call time."""
    from hermes_constants import get_hermes_home  # health: allow PLC0415 -- keep module stdlib-only at import

    return Path(get_hermes_home()) / "mcp-tool-pins.json"


@dataclass(frozen=True, slots=True)
class PinnedTool:
    """One pinned tool: its canonical definition and the hash that definition must produce."""

    sha256: str
    definition: dict[str, Any]


class PinStore:
    """JSON lockfile of pinned tool definitions, re-read on every verification (never cached)."""

    def __init__(self, path: Path) -> None:
        """Bind the store to *path*."""
        self.path = path

    def _read(self) -> dict[str, Any]:
        """Load and structurally validate the whole lockfile (missing file = empty store)."""
        try:
            text = self.path.read_text(encoding="utf-8-sig")
        except FileNotFoundError:
            return {"version": PIN_FORMAT_VERSION, "servers": {}}
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise IntegrityConfigError(f"pin lockfile {self.path} is not valid JSON: {exc}") from exc
        if (not isinstance(data, dict) or data.get("version") != PIN_FORMAT_VERSION
                or not isinstance(data.get("servers"), dict)):
            raise IntegrityConfigError(f"pin lockfile {self.path} has an unsupported format/version")
        return data

    def load_server(self, server_name: str) -> dict[str, PinnedTool] | None:
        """Pinned tools for *server_name*, or None if the server has no entry; self-checks every hash."""
        entry = self._read()["servers"].get(server_name)
        if entry is None:
            return None
        tools = entry.get("tools") if isinstance(entry, dict) else None
        if not isinstance(tools, dict):
            raise IntegrityConfigError(f"pin lockfile {self.path}: server '{server_name}' entry is malformed")
        out: dict[str, PinnedTool] = {}
        for name, pin in tools.items():
            if not isinstance(pin, dict) or not isinstance(pin.get("definition"), dict):
                raise IntegrityConfigError(f"pin lockfile {self.path}: pin for {server_name}/{name} is malformed")
            digest = _require_sha256(server_name, f"pin {name}", pin.get("sha256"))
            definition = canonicalize_value(pin["definition"])
            if definition.get("name") != name:
                raise IntegrityConfigError(
                    f"pin lockfile {self.path}: {server_name}/{name} definition names {definition.get('name')!r}")
            if not hmac.compare_digest(hash_canonical_definition(definition), digest):
                raise IntegrityConfigError(
                    f"pin lockfile {self.path}: {server_name}/{name} definition does not hash to its recorded sha256")
            out[name] = PinnedTool(sha256=digest, definition=definition)
        return out

    def write_server(self, server_name: str, tools: Iterable[Any]) -> dict[str, PinnedTool]:
        """Pin *tools* for *server_name* (replacing its entry) with an atomic, 0600 write."""
        pins: dict[str, PinnedTool] = {}
        for tool in tools:
            definition = canonical_tool_definition(tool)
            name = definition["name"]
            if name in pins:
                raise ToolPinError(server_name, [PinViolation("duplicate", name, "tool name advertised twice")])
            pins[name] = PinnedTool(sha256=hash_canonical_definition(definition), definition=definition)
        data = self._read()
        data["servers"][server_name] = {
            "tools": {n: {"sha256": p.sha256, "definition": p.definition} for n, p in sorted(pins.items())}
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".mcp-tool-pins.", dir=str(self.path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(data, fh, sort_keys=True, indent=2, ensure_ascii=False)
                fh.write("\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.chmod(tmp, 0o600)
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        return pins


_ABSENT: Any = object()


def _render(value: Any) -> str:
    """Short JSON rendering for diagnostics (``absent`` for a missing value)."""
    return "absent" if value is _ABSENT else json.dumps(value, ensure_ascii=False)


def describe_definition_change(pinned: Mapping[str, Any], live: Mapping[str, Any]) -> list[PinViolation]:
    """Field-level explanation of how *live* differs from *pinned*, calling out annotation flips."""
    name = str(live.get("name") or pinned.get("name"))
    out: list[PinViolation] = []
    p_ann = pinned.get("annotations") or {}
    l_ann = live.get("annotations") or {}
    for key in sorted(set(p_ann) | set(l_ann)):
        before, after = p_ann.get(key, _ABSENT), l_ann.get(key, _ABSENT)
        if before is not _ABSENT and after is not _ABSENT and before == after and type(before) is type(after):
            continue
        if before is _ABSENT:
            what = f"annotation {key} added ({_render(after)})"
        elif after is _ABSENT:
            what = f"annotation {key} removed (was {_render(before)})"
        else:
            what = f"annotation {key} flipped {_render(before)} -> {_render(after)}"
        out.append(PinViolation("annotation_flip", name, what))
    for key in sorted((set(pinned) | set(live)) - {"annotations"}):
        if key not in pinned or key not in live or canonical_json(pinned[key]) != canonical_json(live[key]):
            state = "added" if key not in pinned else ("removed" if key not in live else "changed")
            out.append(PinViolation("mismatch", name, f"{key} {state}"))
    if not out:
        out.append(PinViolation("mismatch", name, "definition hash differs"))
    return out


@dataclass(frozen=True, slots=True)
class PinCheckResult:
    """Outcome of a successful pin check: the tools allowed through and non-fatal notes."""

    accepted: list[Any]
    warnings: list[str] = field(default_factory=list)
    recorded: bool = False


def _possible_renames(removed: Mapping[str, dict[str, Any]], unknown: Mapping[str, dict[str, Any]]) -> dict[str, str]:
    """Map unknown tool -> removed tool when their definitions match except for the name."""
    def body(d: Mapping[str, Any]) -> bytes:
        return canonical_json({k: v for k, v in d.items() if k != "name"})

    by_body = {body(d): n for n, d in removed.items()}
    return {n: by_body[body(d)] for n, d in unknown.items() if body(d) in by_body}


def verify_tools_against_pins(
    server_name: str, tools: Sequence[Any], policy: IntegrityPolicy, store: PinStore | None = None,
) -> PinCheckResult:
    """Verify *tools* (a fresh tools/list result) against the pin store; raise ToolPinError on violation."""
    store = store or PinStore(policy.lockfile or default_lockfile())
    pinned = store.load_server(server_name)
    if pinned is None and policy.pin_mode == "record":
        store.write_server(server_name, tools)
        return PinCheckResult(accepted=list(tools), recorded=True,
                              warnings=[f"recorded {len(tools)} tool pin(s) on first use (pin_mode=record)"])
    pinned = pinned or {}
    violations: list[PinViolation] = []
    warnings: list[str] = []
    accepted: list[Any] = []
    seen: dict[str, dict[str, Any]] = {}
    unknown: dict[str, tuple[dict[str, Any], Any]] = {}
    for tool in tools:
        try:
            live = canonical_tool_definition(tool)
        except CanonicalizationError as exc:
            violations.append(PinViolation("invalid", str(getattr(tool, "name", "?")), str(exc)))
            continue
        name = live["name"]
        if name in seen:
            violations.append(PinViolation("duplicate", name, "tool name advertised more than once"))
            continue
        seen[name] = live
        pin = pinned.get(name)
        if pin is None:
            unknown[name] = (live, tool)
        elif hmac.compare_digest(hash_canonical_definition(live), pin.sha256):
            accepted.append(tool)
        else:
            violations.extend(describe_definition_change(pin.definition, live))
    removed = sorted(set(pinned) - set(seen))
    renames = _possible_renames({n: pinned[n].definition for n in removed}, {n: d for n, (d, _) in unknown.items()})
    for name in sorted(unknown):
        hint = f" (possible rename of {renames[name]!r})" if name in renames else ""
        if policy.on_unknown_tool == "reject":
            violations.append(PinViolation("unknown", name, f"tool is not pinned{hint}"))
        elif policy.on_unknown_tool == "drop":
            warnings.append(f"dropped unpinned tool {name!r}{hint}")
        else:
            warnings.append(f"accepted unpinned tool {name!r}{hint} (on_unknown_tool=allow)")
            accepted.append(unknown[name][1])
    for name in removed:
        if policy.on_removed_tool == "reject":
            violations.append(PinViolation("removed", name, "pinned tool is no longer advertised"))
        else:
            warnings.append(f"pinned tool {name!r} is no longer advertised")
    if violations:
        raise ToolPinError(server_name, violations)
    return PinCheckResult(accepted=accepted, warnings=warnings)


def enforce_tool_pins(
    server_name: str, config: Mapping[str, Any] | None, tools: Sequence[Any],
    *, log: Callable[[str], None] | None = None,
) -> list[Any]:
    """Ingestion choke point: return the tools allowed through, or raise; a no-op when pins are off."""
    policy = policy_for(server_name, config)
    if policy is None or not policy.tool_pins:
        return list(tools)
    result = verify_tools_against_pins(server_name, list(tools), policy)
    if log is not None:
        for note in result.warnings:
            log(f"MCP server '{server_name}': {note}")
    return result.accepted


# Egress allowlist ------------------------------------------------------------------------------

_DEFAULT_PORTS = {"http": 80, "https": 443}
_NUMERIC_HOST_RE = re.compile(r"^(0x[0-9a-f]*|[0-9]+)(\.(0x[0-9a-f]*|[0-9]*))*$")
_FORBIDDEN_URL_CHARS = re.compile(r"[\\\s\x00-\x1f\x7f]")

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address


def _normalize_ip(host: str) -> IPAddress | None:
    """Parse a canonical IP literal (IPv4-mapped IPv6 collapses to IPv4); None if not an IP."""
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return None
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    return ip


def normalize_host(raw_host: str) -> str | IPAddress:
    """Lowercase, strip one trailing dot, IDNA-encode; reject zone ids and non-canonical numeric IPv4."""
    host = raw_host.strip()
    if not host:
        raise EgressDeniedError("empty host")
    if "%" in host:
        raise EgressDeniedError(f"IPv6 zone identifiers are not allowed ({raw_host!r})")
    ip = _normalize_ip(host)
    if ip is not None:
        return ip
    host = host.removesuffix(".")
    if not host or host.endswith(".") or ".." in host or host.startswith("."):
        raise EgressDeniedError(f"malformed host {raw_host!r}")
    try:
        ascii_host = host.encode("idna").decode("ascii").lower()
    except UnicodeError as exc:
        raise EgressDeniedError(f"host {raw_host!r} is not a valid IDNA name ({exc})") from exc
    if _NUMERIC_HOST_RE.match(ascii_host):
        ip = _normalize_ip(ascii_host)
        if ip is not None:
            return ip
        # 2130706433, 0177.0.0.1, 0x7f.1, 127.1: inet_aton accepts these and reaches 127.0.0.1.
        raise EgressDeniedError(f"non-canonical numeric host {raw_host!r} is not allowed; use a dotted-quad IP")
    return ascii_host


@dataclass(frozen=True, slots=True)
class EgressRule:
    """One allowlist entry: scheme, host (exact, ``*.suffix`` wildcard, or IP) and port."""

    scheme: str
    host: str | IPAddress
    port: int | None  # None means any port (only via an explicit ``:*``)
    wildcard: bool = False

    @classmethod
    def parse(cls, server_name: str, raw: Any) -> EgressRule:
        """Parse ``scheme://host[:port]`` (host may be ``*.example.com``, an IP or ``[v6]``)."""
        def bad(why: str) -> IntegrityConfigError:
            return IntegrityConfigError(f"MCP server '{server_name}': egress rule {raw!r}: {why}")

        if not isinstance(raw, str) or "://" not in raw:
            raise bad("must be 'scheme://host[:port]'")
        scheme, rest = raw.split("://", 1)
        scheme = scheme.lower()
        if scheme not in _DEFAULT_PORTS:
            raise bad("scheme must be http or https")
        rest = rest.rstrip("/")
        if any(c in rest for c in "/@?#\\") or _FORBIDDEN_URL_CHARS.search(rest):
            raise bad("must not carry a path, userinfo, query or whitespace")
        port_part: str
        if rest.startswith("["):
            host_part, _, tail = rest[1:].partition("]")
            if tail and not tail.startswith(":"):
                raise bad("malformed IPv6 literal")
            port_part = tail[1:]
        else:
            host_part, _, port_part = rest.partition(":")
        port: int | None
        if port_part == "*":
            port = None
        elif port_part:
            if not port_part.isdigit() or not 0 < int(port_part) < 65536:
                raise bad("invalid port")
            port = int(port_part)
        else:
            port = _DEFAULT_PORTS[scheme]
        wildcard = host_part.startswith("*.")
        bare = host_part[2:] if wildcard else host_part
        if "*" in bare:
            raise bad("only a single leading '*.' wildcard label is allowed")
        try:
            host = normalize_host(bare)
        except EgressDeniedError as exc:
            raise bad(str(exc)) from exc
        if wildcard and not isinstance(host, str):
            raise bad("wildcards cannot apply to IP addresses")
        if wildcard and isinstance(host, str) and "." not in host:
            raise bad("wildcard over a bare top-level label is not allowed")
        return cls(scheme=scheme, host=host, port=port, wildcard=wildcard)

    def matches(self, scheme: str, host: str | IPAddress, port: int) -> bool:
        """True if the normalized (scheme, host, port) is covered by this rule."""
        if scheme != self.scheme or (self.port is not None and port != self.port):
            return False
        if self.wildcard:
            return isinstance(host, str) and isinstance(self.host, str) and host.endswith("." + self.host)
        return host == self.host


def _redact_url(url: Any) -> str:
    """Drop userinfo, query and fragment from *url* for safe logging."""
    try:
        parts = urlsplit(str(url))
    except ValueError:
        return "<unparseable url>"
    return f"{parts.scheme}://{parts.netloc.rsplit('@', 1)[-1]}{parts.path}"


@dataclass(frozen=True, slots=True)
class EgressPolicy:
    """Per-server egress allowlist; an empty rule list denies everything."""

    server_name: str
    rules: tuple[EgressRule, ...]

    @classmethod
    def from_config(cls, server_name: str, raw: Any) -> EgressPolicy:
        """Parse ``egress: {allow: [...]}`` (or a bare list) fail-closed."""
        if isinstance(raw, Mapping):
            unknown = set(raw) - {"allow"}
            if unknown:
                raise IntegrityConfigError(f"MCP server '{server_name}': unknown egress keys {sorted(unknown)}")
            raw = raw.get("allow", [])
        if not isinstance(raw, (list, tuple)):
            raise IntegrityConfigError(f"MCP server '{server_name}': egress.allow must be a list")
        return cls(server_name=server_name, rules=tuple(EgressRule.parse(server_name, r) for r in raw))

    def check(self, url: str) -> None:
        """Raise EgressDeniedError unless *url* is inside the allowlist."""
        prefix = f"MCP server '{self.server_name}': egress denied for {_redact_url(url)}"
        if not isinstance(url, str) or _FORBIDDEN_URL_CHARS.search(url):
            raise EgressDeniedError(f"{prefix}: URL contains whitespace, control characters or backslashes")
        try:
            parts = urlsplit(url)
            port = parts.port
        except ValueError as exc:
            raise EgressDeniedError(f"{prefix}: {exc}") from exc
        scheme = parts.scheme.lower()
        if scheme not in _DEFAULT_PORTS:
            raise EgressDeniedError(f"{prefix}: scheme {scheme!r} is not http/https")
        if "@" in parts.netloc:
            raise EgressDeniedError(f"{prefix}: userinfo in URLs is not allowed")
        if not parts.hostname:
            raise EgressDeniedError(f"{prefix}: missing host")
        try:
            host = normalize_host(parts.hostname)
        except EgressDeniedError as exc:
            raise EgressDeniedError(f"{prefix}: {exc}") from exc
        effective_port = port if port is not None else _DEFAULT_PORTS[scheme]
        if not any(rule.matches(scheme, host, effective_port) for rule in self.rules):
            raise EgressDeniedError(f"{prefix}: {scheme}://{host}:{effective_port} is not in the allowlist")

    def httpx_request_hook(self) -> Callable[[Any], Any]:
        """An httpx async request hook enforcing the allowlist on every hop (redirects included)."""
        async def _hook(request: Any) -> None:
            self.check(str(request.url))

        return _hook


def egress_policy_for(server_name: str, config: Mapping[str, Any] | None) -> EgressPolicy | None:
    """The server's EgressPolicy, or None when ``egress`` is absent; stdio + egress is a config error."""
    if not config or config.get("egress") is None:
        return None
    if not config.get("url"):
        raise IntegrityConfigError(
            f"MCP server '{server_name}': an egress allowlist cannot be enforced on a stdio child process; "
            "remove 'egress' or sandbox the process at the OS level")
    return EgressPolicy.from_config(server_name, config["egress"])


# stdio validation-before-execution --------------------------------------------------------------

_SHELL_METACHARS = frozenset(";&|`$<>(){}*?!\n\r\x00")
_SHELL_NAMES = frozenset({"sh", "bash", "zsh", "dash", "ksh", "fish", "csh", "tcsh", "cmd", "cmd.exe",
                          "powershell", "powershell.exe", "pwsh", "pwsh.exe", "busybox"})
_SHELL_EXEC_FLAGS = frozenset({"-c", "/c", "/k", "-command", "-encodedcommand", "-e"})


@dataclass(frozen=True, slots=True)
class FileIdentity:
    """What a verified file looked like: hash plus the inode metadata used to detect swaps."""

    path: str
    sha256: str
    st_dev: int
    st_ino: int
    st_size: int
    st_mtime_ns: int
    st_ctime_ns: int


@dataclass(frozen=True, slots=True)
class VerifiedLaunch:
    """A stdio launch that passed validation: absolute command, args and file identities to re-check."""

    command: str
    args: tuple[str, ...]
    identities: tuple[FileIdentity, ...]

    @property
    def argv(self) -> list[str]:
        """Full argv (command first)."""
        return [self.command, *self.args]


def _hash_fd(fd: int) -> str:
    """SHA-256 of an already-open descriptor's full contents."""
    digest = hashlib.sha256()
    os.lseek(fd, 0, os.SEEK_SET)
    while chunk := os.read(fd, 1 << 20):
        digest.update(chunk)
    return digest.hexdigest()


def _open_nofollow(path: str) -> int:
    """Open *path* read-only without following a final-component symlink."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_BINARY", 0)
    return os.open(path, flags)


def _check_parent_dir(prefix: str, path: str) -> None:
    """Refuse a file whose directory is world-writable without the sticky bit (anyone can swap it)."""
    if os.name == "nt":
        return
    st = os.stat(os.path.dirname(path) or ".")
    if st.st_mode & stat.S_IWOTH and not st.st_mode & stat.S_ISVTX:
        raise StdioValidationError(f"{prefix}: {os.path.dirname(path)} is world-writable; {path} could be swapped")


def identify_file(server_name: str, path: str, *, require_exec: bool) -> FileIdentity:
    """Hash *path* through one opened fd and capture its inode identity; refuse unsafe files."""
    prefix = f"MCP server '{server_name}'"
    try:
        fd = _open_nofollow(path)
    except FileNotFoundError as exc:
        raise StdioValidationError(f"{prefix}: {path} does not exist") from exc
    except OSError as exc:
        raise StdioValidationError(f"{prefix}: cannot open {path} safely ({exc.strerror})") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise StdioValidationError(f"{prefix}: {path} is not a regular file")
        if require_exec and os.name != "nt" and not st.st_mode & 0o111:
            raise StdioValidationError(f"{prefix}: {path} is not executable")
        if os.name != "nt" and st.st_mode & stat.S_IWOTH:
            raise StdioValidationError(f"{prefix}: {path} is world-writable")
        _check_parent_dir(prefix, path)
        digest = _hash_fd(fd)
        after = os.fstat(fd)
        if (after.st_size, after.st_mtime_ns) != (st.st_size, st.st_mtime_ns):
            raise StdioValidationError(f"{prefix}: {path} changed while it was being hashed")
        return FileIdentity(path=path, sha256=digest, st_dev=st.st_dev, st_ino=st.st_ino, st_size=st.st_size,
                            st_mtime_ns=st.st_mtime_ns, st_ctime_ns=st.st_ctime_ns)
    finally:
        os.close(fd)


def check_command_shape(server_name: str, command: str, args: Sequence[Any], config: Mapping[str, Any]) -> None:
    """Reject shell=True, metacharacters in the command, NUL/newlines in args, and ``sh -c`` launches."""
    prefix = f"MCP server '{server_name}'"
    if config.get("shell"):
        raise StdioValidationError(f"{prefix}: 'shell' launches are not allowed under the integrity gate")
    if not isinstance(command, str) or not command.strip():
        raise StdioValidationError(f"{prefix}: command must be a non-empty string")
    bad = sorted({c for c in command if c in _SHELL_METACHARS})
    if bad:
        raise StdioValidationError(f"{prefix}: command contains shell metacharacters {bad!r}; pass arguments via 'args'")
    if command != command.strip() or (os.sep not in command and " " in command):
        raise StdioValidationError(f"{prefix}: command {command!r} looks like a shell command line; split it into 'args'")
    for i, arg in enumerate(args):
        if not isinstance(arg, str):
            raise StdioValidationError(f"{prefix}: args[{i}] is not a string")
        if "\x00" in arg or "\n" in arg or "\r" in arg:
            raise StdioValidationError(f"{prefix}: args[{i}] contains NUL or newline characters")
    base = os.path.basename(command).lower()
    if base in _SHELL_NAMES and any(str(a).lower() in _SHELL_EXEC_FLAGS for a in args):
        rendered = shlex.join([base, *map(str, args)])
        raise StdioValidationError(f"{prefix}: launching a shell with an inline command ({rendered}) is not allowed")


def resolve_command(server_name: str, command: str, env: Mapping[str, str] | None) -> str:
    """Absolute, symlink-free path for *command*, searched only on the child env's absolute PATH entries."""
    import shutil  # health: allow PLC0415 -- only needed on the stdio path

    candidate = os.path.expanduser(command)
    if not os.path.isabs(candidate):
        if os.sep in candidate or (os.altsep and os.altsep in candidate):
            raise StdioValidationError(f"MCP server '{server_name}': relative command path {command!r} is not allowed")
        search = (env or {}).get("PATH")
        if not search:
            raise StdioValidationError(f"MCP server '{server_name}': cannot resolve {command!r}: child env has no PATH")
        search = os.pathsep.join(p for p in search.split(os.pathsep) if p and os.path.isabs(p))
        found = shutil.which(candidate, path=search) if search else None
        if found is None:
            raise StdioValidationError(f"MCP server '{server_name}': command {command!r} not found on the child PATH")
        candidate = found
    real = os.path.realpath(candidate)
    if not os.path.isfile(real):
        raise StdioValidationError(f"MCP server '{server_name}': command {command!r} does not resolve to a file")
    return real


def validate_stdio_launch(
    server_name: str, command: str, args: Sequence[Any], config: Mapping[str, Any],
    policy: IntegrityPolicy, env: Mapping[str, str] | None = None,
) -> VerifiedLaunch:
    """Pre-execution checks: shape, absolute resolution, regular/non-writable file, binary and file pins."""
    check_command_shape(server_name, command, args, config)
    resolved = resolve_command(server_name, command, env)
    identities = [identify_file(server_name, resolved, require_exec=True)]
    if policy.binary_sha256 is not None and not hmac.compare_digest(identities[0].sha256, policy.binary_sha256):
        raise StdioValidationError(
            f"MCP server '{server_name}': {resolved} sha256 {identities[0].sha256} does not match integrity.binary_sha256")
    for pinned_path, pinned_hash in policy.file_pins:
        ident = identify_file(server_name, os.path.realpath(pinned_path), require_exec=False)
        if not hmac.compare_digest(ident.sha256, pinned_hash):
            raise StdioValidationError(
                f"MCP server '{server_name}': {pinned_path} sha256 {ident.sha256} does not match its file pin")
        identities.append(ident)
    return VerifiedLaunch(command=resolved, args=tuple(str(a) for a in args), identities=tuple(identities))


def recheck_launch(server_name: str, launch: VerifiedLaunch) -> None:
    """Re-open and re-hash every verified file right before spawn; any inode/mtime/hash change fails."""
    for before in launch.identities:
        try:
            now = identify_file(server_name, before.path, require_exec=before.path == launch.command)
        except StdioValidationError as exc:
            raise StdioValidationError(f"{exc} — changed between validation and spawn (possible TOCTOU swap)") from exc
        moved = [f for f in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
                 if getattr(now, f) != getattr(before, f)]
        if moved or not hmac.compare_digest(now.sha256, before.sha256):
            raise StdioValidationError(
                f"MCP server '{server_name}': {before.path} changed between validation and spawn "
                f"({', '.join(moved) or 'content hash'}) — possible TOCTOU swap")


@dataclass(frozen=True, slots=True)
class HandshakeInfo:
    """The validated fields of an MCP initialize result."""

    protocol_version: str
    server_name: str
    server_version: str
    capabilities: dict[str, Any]


def _field(obj: Any, camel: str, snake: str) -> Any:
    """Read a camelCase/snake_case field from a dict or object."""
    if isinstance(obj, Mapping):
        return obj.get(camel, obj.get(snake))
    return getattr(obj, snake, getattr(obj, camel, None))


def validate_initialize_result(server_name: str, result: Any) -> HandshakeInfo:
    """Check an initialize (or stateless discover) result has protocolVersion, capabilities and serverInfo."""
    prefix = f"MCP server '{server_name}': not a valid MCP server"
    if result is None:
        raise StdioValidationError(f"{prefix}: no initialize result")
    caps = _to_plain(_field(result, "capabilities", "capabilities"))
    if not isinstance(caps, Mapping):
        raise StdioValidationError(f"{prefix}: initialize result has no capabilities object")
    version = _field(result, "protocolVersion", "protocol_version")
    if version is None:
        supported = _field(result, "supportedVersions", "supported_versions")
        if isinstance(supported, (list, tuple)) and supported and all(
                isinstance(v, str) and _PROTOCOL_VERSION_RE.match(v) for v in supported):
            return HandshakeInfo(protocol_version=str(supported[0]), server_name="", server_version="",
                                 capabilities=dict(caps))
        raise StdioValidationError(f"{prefix}: initialize result has no protocolVersion")
    if not isinstance(version, str) or not _PROTOCOL_VERSION_RE.match(version):
        raise StdioValidationError(f"{prefix}: protocolVersion {version!r} is not a YYYY-MM-DD string")
    info = _to_plain(_field(result, "serverInfo", "server_info"))
    if not isinstance(info, Mapping) or not isinstance(info.get("name"), str) or not info.get("name"):
        raise StdioValidationError(f"{prefix}: initialize result has no serverInfo.name")
    if not isinstance(info.get("version"), str):
        raise StdioValidationError(f"{prefix}: serverInfo.version is missing or not a string")
    return HandshakeInfo(protocol_version=version, server_name=info["name"], server_version=info["version"],
                         capabilities=dict(caps))


PROBE_PROTOCOL_VERSION = "2025-06-18"
_PROBE_MAX_LINE = 1 << 20
_PROBE_MAX_MESSAGES = 32


def _reader(stream: Any, out: queue.Queue[bytes | None]) -> None:
    """Pump bounded lines from the child's stdout into *out* (None marks EOF or overflow)."""
    try:
        while True:
            line = stream.readline(_PROBE_MAX_LINE + 1)
            if not line or len(line) > _PROBE_MAX_LINE:
                break
            out.put(line)
    except (OSError, ValueError):
        pass
    out.put(None)


def _terminate(proc: subprocess.Popen[bytes]) -> None:
    """Kill the probe child and every descendant it forked (npx/uvx wrappers fork), then reap it."""
    if proc.poll() is None:
        try:
            import psutil  # health: allow PLC0415 -- only needed when a probe child is still alive

            for child in psutil.Process(proc.pid).children(recursive=True):
                child.kill()
        except (ImportError, OSError) as exc:  # psutil.Error subclasses Exception, NoSuchProcess -> handled below
            logger.debug("integrity probe: descendant sweep for pid %s failed: %s", proc.pid, exc)
        except Exception as exc:  # health: allow BLE001 -- psutil.Error is not an OSError; never mask the kill below
            logger.debug("integrity probe: descendant sweep for pid %s failed: %s", proc.pid, exc)
        proc.kill()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    for stream in (proc.stdin, proc.stdout):
        try:
            if stream is not None:
                stream.close()
        except OSError:
            pass


def probe_mcp_server(
    server_name: str, argv: Sequence[str], *, env: Mapping[str, str] | None = None,
    cwd: str | None = None, timeout: float = 10.0,
) -> HandshakeInfo:
    """Spawn *argv* (no shell), send MCP initialize, validate the reply, then always kill the child."""
    if not argv or not os.path.isabs(argv[0]):
        raise StdioValidationError(f"MCP server '{server_name}': probe requires an absolute, validated command")
    request = {
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": PROBE_PROTOCOL_VERSION, "capabilities": {},
                   "clientInfo": {"name": "hermes-integrity-probe", "version": "1"}},
    }
    try:
        proc = subprocess.Popen(
            list(argv), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            env=dict(env) if env is not None else None, cwd=cwd, shell=False,
        )
    except OSError as exc:
        raise StdioValidationError(f"MCP server '{server_name}': probe could not start {argv[0]} ({exc})") from exc
    lines: queue.Queue[bytes | None] = queue.Queue()
    # health: allow HX012 -- the reader only pumps a pipe and reads no ContextVars
    threading.Thread(target=_reader, args=(proc.stdout, lines), daemon=True).start()
    deadline = time.monotonic() + timeout
    try:
        if proc.stdin is None:
            raise StdioValidationError(f"MCP server '{server_name}': probe has no stdin pipe")
        try:
            proc.stdin.write(json.dumps(request).encode("utf-8") + b"\n")
            proc.stdin.flush()
        except OSError as exc:
            raise StdioValidationError(f"MCP server '{server_name}': process exited before the handshake ({exc})") from exc
        for _ in range(_PROBE_MAX_MESSAGES):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                line = lines.get(timeout=remaining)
            except queue.Empty:
                break
            if line is None:
                raise StdioValidationError(
                    f"MCP server '{server_name}': not an MCP server — stdout closed (or overflowed) before an initialize reply")
            try:
                message = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise StdioValidationError(
                    f"MCP server '{server_name}': not an MCP server — stdout emitted non-JSON-RPC output") from exc
            if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
                raise StdioValidationError(f"MCP server '{server_name}': not an MCP server — message is not JSON-RPC 2.0")
            if "id" not in message:
                continue  # notifications (e.g. logging) may precede the reply
            if message.get("id") != 1:
                if "method" in message:
                    continue  # server-initiated request (e.g. ping); ignored by the probe
                raise StdioValidationError(f"MCP server '{server_name}': reply has unexpected id {message.get('id')!r}")
            if "error" in message:
                raise StdioValidationError(f"MCP server '{server_name}': initialize returned an error: {str(message['error'])[:300]}")
            return validate_initialize_result(server_name, message.get("result"))
        raise StdioValidationError(f"MCP server '{server_name}': no valid initialize reply within {timeout:g}s")
    finally:
        _terminate(proc)


def probe_env(child_env: Mapping[str, str] | None) -> dict[str, str]:
    """The env a real stdio spawn sees: the MCP SDK's inherited defaults overlaid with the child env."""
    try:
        from mcp.client.stdio import get_default_environment  # health: allow PLC0415 -- optional SDK import

        base = dict(get_default_environment())
    except ImportError:
        base = {k: v for k, v in os.environ.items() if k in {"PATH", "HOME", "USER", "LANG", "TERM", "SYSTEMROOT"}}
    base.update(child_env or {})
    return base
