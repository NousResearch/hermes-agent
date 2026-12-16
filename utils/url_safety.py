"""URL safety checks — blocks requests to private/internal network addresses (SSRF).

``security.allow_private_urls: true`` disables private-IP blocking (DNS that resolves public
names to private ranges); cloud metadata hostnames/IPs are **always** blocked. A local TUN proxy
that answers DNS with a fake-ip block (Mihomo/Clash fake-ip, Surge enhanced) declares that block
in ``security.fake_ip_ranges`` so its sentinel answers are dialable instead of looking private;
the list is empty by default, so the sentinel stays blocked for everyone else. An operator who
trusts a few internal hosts names them in ``security.allowed_private_networks`` (CIDR blocks that
excuse an otherwise-blocked answer, never a hostname) instead of opening all of them, or pins names to
the servers they may resolve to in ``security.allowed_private_hosts`` (any other answer is blocked and
logged as possible DNS spoofing, whatever ``allow_private_urls`` says). DNS rebinding
(TOCTOU) is closed for Hermes-owned httpx paths by ``create_ssrf_safe_[async_]client()``, which
re-apply the policy at TCP connect and dial the validated IP while preserving Host/SNI. Redirect
bypass is mitigated by response hooks re-validating each target (``redirect_target_from_response``).
"""

import ipaddress
import logging
import os
import socket
import asyncio
import re
from contextlib import contextmanager
from typing import Any, NamedTuple, Optional
from urllib.parse import quote, unquote, urljoin, urlparse, urlsplit, urlunsplit

from hermes_constants import get_hermes_home_override
from utils import is_truthy_value

logger = logging.getLogger(__name__)

# Proxy env vars: when set, the runtime should delegate DNS to the proxy.
_PROXY_ENV_VARS = ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy")
_HTTP_SCHEMES = frozenset({"http", "https"})
_IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address


def _proxy_is_configured() -> bool:
    return any(os.environ.get(v) for v in _PROXY_ENV_VARS)


def normalize_url_for_request(url: str) -> str:
    """ASCII-safe HTTP URL for Hermes-owned URL tools (IRI -> URI, e.g. ``https://wttr.in/Köln``).
    Preserves URL syntax and existing percent escapes while IDNA-encoding the host and
    percent-encoding non-ASCII path/query/fragment text. URL tool inputs only — never shell commands."""
    if not isinstance(url, str):
        return url
    raw = url.strip()
    if not raw:
        return raw

    # Repair model-emitted whitespace between scheme separator and authority
    # (``https:// docs.example``); that position is never meaningful in HTTP URLs.
    raw = re.sub(r"^([A-Za-z][A-Za-z0-9+.-]*://)\s+", r"\1", raw)
    try:
        parsed = urlsplit(raw)
    except ValueError:
        return raw
    if parsed.scheme.lower() not in _HTTP_SCHEMES:
        return raw
    netloc, hostname = parsed.netloc, parsed.hostname
    if hostname:
        try:
            ascii_host = hostname.encode("idna").decode("ascii")
        except UnicodeError:
            ascii_host = hostname
        if ascii_host != hostname:
            netloc = netloc.replace(hostname, ascii_host, 1)
    safe = "/%:@!$&'()*+,;="
    return urlunsplit((parsed.scheme, netloc, quote(parsed.path, safe=safe),
                       quote(parsed.query, safe=safe + "?"), quote(parsed.fragment, safe=safe + "?")))


# Cloud metadata hostnames — always blocked regardless of DNS or config toggle.
_BLOCKED_HOSTNAMES = frozenset({"metadata.google.internal", "metadata.goog"})

# Cloud metadata / credential endpoints (the #1 SSRF target) — always blocked, also in
# IPv4-mapped IPv6 form (resolvers may return ``::ffff:x.x.x.x``; ipaddress treats those as distinct).
_METADATA_V4 = (
    "169.254.169.254",  # AWS/GCP/Azure/DO/Oracle metadata
    "169.254.170.2",    # AWS ECS task metadata (task IAM creds)
    "169.254.169.253",  # Azure IMDS wire server
    "100.100.100.200",  # Alibaba Cloud metadata
)
_ALWAYS_BLOCKED_IPS = frozenset(
    {ipaddress.ip_address(ip) for ip in _METADATA_V4}
    | {ipaddress.ip_address("::ffff:" + ip) for ip in _METADATA_V4}
    | {ipaddress.ip_address(ip) for ip in (
        "fd00:ec2::254",  # AWS EC2 metadata (IPv6)
        "fd00:ec2::23",   # AWS EKS Pod Identity Agent (IPv6; 169.254.170.23 is link-local)
        "fd20:ce::254",   # GCP metadata (IPv6-only instances)
    )}
)
# Entire link-local range (no legit agent target), plus its IPv4-mapped form.
_ALWAYS_BLOCKED_NETWORKS = tuple(ipaddress.ip_network(n) for n in ("169.254.0.0/16", "::ffff:169.254.0.0/112"))

# Exact HTTPS hostnames allowed to resolve to private/benchmark-space IPs
# (QQ media legitimately resolves to 198.18.0.0/15 behind local proxy infra).
_TRUSTED_PRIVATE_IP_HOSTS = frozenset({"multimedia.nt.qq.com.cn"})
_MAX_SSRF_CONNECT_IPS = 8

# 100.64.0.0/10 (CGNAT, RFC 6598) is neither is_private nor is_global in
# ipaddress — must be blocked explicitly (Tailscale/WireGuard, cloud internal nets).
_CGNAT_NETWORK = ipaddress.ip_network("100.64.0.0/10")

# RFC 2765 IPv4-translated wrapper ``::ffff:0:a.b.c.d`` — the second form resolvers may use to
# answer an IPv4 name (on the reporting macOS host, fake-IP TUN DNS returns it alongside the
# plain address). ``ip.ipv4_mapped`` does not read it; ``_embedded_ipv4`` handles it explicitly.
_IPV4_TRANSLATED_NETWORK = ipaddress.ip_network("::ffff:0:0:0/96")

# IPv6 special-use ranges that are not general-purpose public destinations but that ipaddress
# reports as global on some or all supported Python versions (fec0::/10 and 2001:20::/28 on every
# 3.11-3.14 release). Listed explicitly so the verdict does not depend on the stdlib's tables.
_BLOCKED_IPV6_SPECIAL_USE_NETWORKS = tuple(ipaddress.ip_network(n) for n in (
    "100::/64",      # Discard-only (RFC 6666)
    "2001:2::/48",   # Benchmarking (RFC 5180)
    "2001:20::/28",  # ORCHIDv2 (RFC 7343)
    "fec0::/10",     # Deprecated site-local (RFC 3879)
))

# RFC 6052 NAT64 well-known prefix ``64:ff9b::a.b.c.d`` — on DNS64 networks resolvers answer
# AAAA-less names with the IPv4 embedded there, and ``ipaddress`` flags the whole block
# ``is_reserved``, which would block every public target behind the prefix. ``_embedded_ipv4``
# unwraps it so the embedded address's verdict decides (private/CGNAT/metadata keep blocking).
_NAT64_WELL_KNOWN_NETWORK = ipaddress.ip_network("64:ff9b::/96")

# More IPv6 forms that deliver to an embedded IPv4: the RFC 8215 local-use NAT64 block, 6to4
# (RFC 3056), IPv4-compatible (RFC 4291) and Teredo (RFC 4380). Only the metadata floor reads
# them (``_floor_ipv4_readings``): ``ipaddress`` reports each block private or reserved on current
# Python releases, so with ``allow_private_urls`` off they stay blocked whatever they carry.
_NAT64_LOCAL_USE_NETWORK = ipaddress.ip_network("64:ff9b:1::/48")
_IPV4_COMPATIBLE_NETWORK = ipaddress.ip_network("::/96")
# RFC 6052 prefix lengths a network can carve from 64:ff9b:1::/48. The IPv4 follows the prefix and
# skips bits 64-71 (the "u" octet): a /48 puts it in bits 48-63 and 72-87, a /96 in the last 32.
# Which length a network uses is not visible in the address, so the floor checks every reading.
_NAT64_LOCAL_USE_PREFIX_LENGTHS = (48, 56, 64, 96)

# Address classes a ``security.fake_ip_ranges`` declaration can never excuse: a local proxy owns
# none of them, and a declaration is trusted like ``allow_private_urls`` for whatever it names,
# so an entry overlapping one of these (including 0.0.0.0/0 and ::/0) would make real internal
# hosts dialable. Such entries are dropped with a warning instead.
_FAKE_IP_UNDECLARABLE_NETWORKS = tuple(ipaddress.ip_network(n) for n in (
    "0.0.0.0/32", "127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16",  # unspecified/loopback/RFC 1918
    "169.254.0.0/16", "100.64.0.0/10",  # link-local, CGNAT
    "::/128", "::1/128", "fc00::/7", "fe80::/10",  # unspecified, loopback, ULA, link-local
))

# Address classes a ``security.allowed_private_networks`` entry or ``allowed_private_hosts`` server
# can never open: the lists name the LAN, tailnet or ULA hosts an operator trusts, never Hermes' own
# loopback services or link-local space (where the metadata floor lives), and never an IPv6 form that
# carries an IPv4 address ``_embedded_ipv4`` does not unwrap (local-use NAT64, 6to4, Teredo,
# IPv4-compatible): its payload could be any of those classes, so ``64:ff9b:1::/96`` would open
# ``64:ff9b:1::7f00:1`` (127.0.0.1). An overlapping entry (including 0.0.0.0/0 and ::/0) is dropped.
_ALLOWLIST_UNDECLARABLE_NETWORKS = tuple(ipaddress.ip_network(n) for n in (
    "0.0.0.0/32", "127.0.0.0/8", "169.254.0.0/16",  # unspecified, loopback, link-local
    "::/128", "::1/128", "fe80::/10",
    "64:ff9b:1::/48", "2002::/16", "2001::/32", "::/96",  # local-use NAT64, 6to4, Teredo, IPv4-compatible
))

# Process-lifetime caches (see _global_allow_private_urls and _global_policy).
_allow_private_resolved, _cached_allow_private = False, False
_cached_policy: Optional["_Policy"] = None
# Policy warnings already logged, so a malformed entry warns once, not on every check (bounded).
_warned_policy_messages: set[str] = set()
_MAX_WARNED_POLICY_MESSAGES = 256

_HOSTS_KEY = "security.allowed_private_hosts"
# A pinned name: letters, digits, ``-`` and ``_`` in dot-separated labels, optionally led by ``*.``
# (any name under that suffix, never the suffix itself).
_PIN_NAME_RE = re.compile(r"^(\*\.)?[a-z0-9_]([a-z0-9_-]*[a-z0-9_])?(\.[a-z0-9_]([a-z0-9_-]*[a-z0-9_])?)*$")
# A last label a resolver reads as part of an IPv4 address (``3232248340``, ``0xc0a83214``,
# ``192.168.1``): such a "name" is an address, which a pin may not open.
_NUMERIC_LABEL_RE = re.compile(r"^(0x[0-9a-f]*|[0-9]+)$")
# Characters IDNA 2003 (Python's codec, used here) and IDNA 2008 (httpx at connect) encode
# differently: ``straße`` is ``strasse`` to one and ``xn--strae-oqa`` to the other, so a pin on
# such a name would be checked under one name and dialed under another.
_IDNA_DEVIATION_CHARS = frozenset("ßς‌‍")


def _warn_once(msg: str, *args: Any) -> None:
    text = msg % args
    if text in _warned_policy_messages:
        return
    if len(_warned_policy_messages) >= _MAX_WARNED_POLICY_MESSAGES:
        _warned_policy_messages.clear()
    _warned_policy_messages.add(text)
    logger.warning("%s", text)


def _global_allow_private_urls() -> bool:
    """True when the user has opted out of private-IP blocking. Priority: a managed-scope pin, then
    ``HERMES_ALLOW_PRIVATE_URLS`` env, ``security.allow_private_urls``, legacy
    ``browser.allow_private_urls``. Profile-scoped turns (``get_hermes_home_override()`` set) bypass the
    process-global cache — a multiplex gateway serves several profiles in one process; the first
    profile's opt-out must not disable blocking for later ones."""
    global _allow_private_resolved, _cached_allow_private
    if get_hermes_home_override() is not None:
        return _resolve_allow_private_urls()
    if not _allow_private_resolved:
        _allow_private_resolved, _cached_allow_private = True, _resolve_allow_private_urls()
    return _cached_allow_private


def _resolve_allow_private_urls() -> bool:
    """Resolve the effective private-URL toggle from the active config scope."""
    pinned = _managed_allow_private_urls()
    if pinned is not None:
        return pinned  # an administrator's pin outranks the environment variable and the profile's keys
    env_val = os.getenv("HERMES_ALLOW_PRIVATE_URLS", "").strip().lower()
    if env_val in {"true", "1", "yes"}:
        return True
    if env_val in {"false", "0", "no"}:
        return False  # explicit false does not fall through to config
    try:
        # The profile's own keys, not the managed scope laid over them: it pinned neither spelling
        # (decided above), and a null there, which pins nothing, would erase the profile's value.
        # health: allow HX018 -- the SSRF guard reads the profile's own allow_private_urls keys
        from hermes_cli.config import read_raw_config
        cfg = read_raw_config()
        for section in ("security", "browser"):  # preferred, then legacy
            block = cfg.get(section, {})
            if isinstance(block, dict) and is_truthy_value(block.get("allow_private_urls"), default=False):
                return True
    except Exception:
        pass  # config unavailable (tests, early import) — keep default
    return False


def _toggle_pinned_in(managed: dict) -> Optional[bool]:
    """The managed scope's own ``allow_private_urls`` (``security`` first, then the legacy
    ``browser`` spelling), or None when it pins neither; a null value pins nothing."""
    for section in ("security", "browser"):  # preferred, then legacy
        block = managed.get(section)
        value = block.get("allow_private_urls") if isinstance(block, dict) else None
        if value is not None:
            return is_truthy_value(value, default=False)
    return None


def _managed_allow_private_urls() -> Optional[bool]:
    """The managed scope's own value for the toggle, or None when it pins neither spelling.

    Read apart from the profile so a pin is resolved before everything the user controls:
    ``HERMES_ALLOW_PRIVATE_URLS`` (shell or profile ``.env``) and the profile's two keys, either of
    which opts in.
    """
    try:
        # health: allow HX018 -- a managed pin of allow_private_urls outranks the env and the profile
        from hermes_cli.managed_scope import apply_managed_overlay
    except ImportError:
        return None  # managed scope unavailable (early import): nothing is pinned
    return _toggle_pinned_in(apply_managed_overlay({}))  # fail-open: {} without a scope or unreadable


class _PinLayer(NamedTuple):
    """One scope's ``security.allowed_private_hosts``: ``(servers, exact names, suffixes)`` entries.
    ``grants``: an answer at a listed server is dialable; otherwise the layer only restricts (an
    answer elsewhere is refused, one at a listed server still meets the ordinary private verdict)."""
    entries: tuple
    grants: bool

    def servers_for(self, hostname: str) -> Optional[frozenset]:
        matched = [servers for servers, exact, suffixes in self.entries
                   if hostname in exact or any(hostname.endswith(s) for s in suffixes)]
        return frozenset().union(*matched) if matched else None


class _Pin(NamedTuple):
    """Where a pinned name may land: *servers* (empty: nowhere) and whether landing there opens it."""
    servers: frozenset
    grants: bool


class _Policy(NamedTuple):
    """The ``security.*`` URL policy one check applies, read once for the whole check.

    ``unknown``: the config could not be read (no last good copy), so pins and lists are unknown;
    the guard then refuses only with ``allow_private_urls`` in effect, where losing them opens
    private space (without it, private answers stay blocked; only a pin's hold on public answers is lost). ``malformed``: a pin setting is present but unusable, so every
    request is refused until it is fixed (a pin the operator wrote must never silently vanish)."""
    fake_ip_ranges: tuple = ()
    allowed_networks: tuple = ()
    pin_layers: tuple = ()
    unknown: str = ""
    malformed: str = ""

    def pin_for(self, hostname: str) -> Optional[_Pin]:
        """None when *hostname* is pinned in no layer (or is a literal IP). Pinned in several
        layers, it must satisfy each (servers intersect) and opens when any of them grants."""
        if not hostname or _parse_ip(hostname) is not None:
            return None
        servers: Optional[frozenset] = None
        grants = False
        for layer in self.pin_layers:
            found = layer.servers_for(hostname)
            if found is not None:
                servers = found if servers is None else servers & found
                grants = grants or layer.grants
        return None if servers is None else _Pin(servers, grants)

    def refusal(self, allow_private: bool) -> str:
        return self.malformed or (self.unknown if allow_private else "")


def _reset_allow_private_cache() -> None:
    """Reset the cached toggle, the cached policy and the warn-once memory — only for tests."""
    global _allow_private_resolved, _cached_allow_private, _cached_policy
    _allow_private_resolved = _cached_allow_private = False
    _cached_policy = None
    _warned_policy_messages.clear()


def _is_set(value: Any) -> bool:
    """A key that names something: not absent, null or an empty string/list/mapping (``save_config``
    can leave ``{}`` where a stripped managed value was)."""
    return value is not None and value not in ("", [], (), {})


def _security_section(config: Any, label: str) -> dict:
    block = config.get("security") if isinstance(config, dict) else None
    if block is None:
        return {}
    if not isinstance(block, dict):
        _warn_once("Ignoring %s security section: expected a mapping, got %s", label, type(block).__name__)
        return {}
    return block


def _has_no_host_bits(text: str) -> bool:
    try:
        ipaddress.ip_network(text)  # strict: refuses a block written with host bits set
    except ValueError:
        return False
    return True


def _parse_network_entries(raw: Any, key: str, undeclarable: tuple, *, exact: bool = False) -> tuple:
    """CIDR entries of ``security.<key>`` (a string or a list), minus unparseable ones and ones
    that overlap a network in *undeclarable*; each dropped entry is logged, none widens the guard.
    *exact* also drops (and logs) a value of the wrong type and an entry with host bits set
    (``192.168.50.20/24``: the host or the /24?) instead of widening it to its network."""
    entries = [raw] if isinstance(raw, str) else raw if isinstance(raw, (list, tuple)) else ()
    if exact and _is_set(raw) and not entries:
        _warn_once("Ignoring security.%s: expected a list of CIDR blocks, got %s", key, type(raw).__name__)
    networks = []
    for entry in entries:
        text = str(entry).strip()
        try:
            net = ipaddress.ip_network(text, strict=False)
        except ValueError:
            _warn_once("Ignoring unparseable security.%s entry: %r", key, entry)
            continue
        if exact and not _has_no_host_bits(text):
            _warn_once("Ignoring security.%s entry %r: host bits are set; write %s for the block or %s for "
                       "the one host", key, entry, net, ipaddress.ip_interface(text).ip)
            continue
        clash = next((r for r in undeclarable if r.version == net.version and net.overlaps(r)), None)
        if clash is not None:
            _warn_once("Ignoring security.%s entry %r: it overlaps %s, which stays blocked", key, entry, clash)
            continue
        networks.append(net)
    return tuple(networks)


def _parse_pin_server(server: Any) -> Optional[_IPAddress]:
    """The address of one ``allowed_private_hosts`` entry's ``server``, or None (logged): the
    entry's names are then pinned to no server, so they stay blocked until it is fixed."""
    try:
        ip = _embedded_ipv4(ipaddress.ip_address(str(server).strip()))
    except ValueError:
        _warn_once("Blocking the names under %s server %r: not a single IP address", _HOSTS_KEY, server)
        return None
    if (_is_always_blocked_ip(ip) or ip.is_multicast or ip.is_reserved
            or any(ip in net for net in _ALLOWLIST_UNDECLARABLE_NETWORKS)):
        _warn_once("Blocking the names under %s server %r: that address cannot be a pin server", _HOSTS_KEY, server)
        return None
    return ip


def _pin_name(raw: Any) -> str:
    """*raw* as ``_url_hostname()`` reads a URL's host (IDNA-encoded, lowercased), or "" if it is not
    a name a pin can hold: not a string, an IDNA deviation, an IP address in any spelling."""
    if not isinstance(raw, str) or _IDNA_DEVIATION_CHARS.intersection(raw):
        return ""
    name = _normalize_hostname(raw)
    star, bare = ("*.", name[2:]) if name.startswith("*.") else ("", name)
    try:
        name = star + bare.encode("idna").decode("ascii")
    except UnicodeError:
        return ""
    if (not _PIN_NAME_RE.match(name) or _parse_ip(bare) is not None
            or _NUMERIC_LABEL_RE.match(name.rsplit(".", 1)[-1])):
        return ""
    return name


def _parse_pin_names(server: Any, names: Any) -> tuple[frozenset, tuple]:
    """(exact names, ``*.`` suffixes) listed under one server; invalid names are logged and dropped."""
    exact, suffixes = set(), []
    for raw in [names] if isinstance(names, str) else names if isinstance(names, (list, tuple)) else ():
        name = _pin_name(raw)
        if not name:
            _warn_once("Ignoring %s name %r under %s: not a hostname", _HOSTS_KEY, raw, server)
        elif name.startswith("*."):
            suffixes.append(name[1:])  # ".lan": matches a.lan, never lan itself
        else:
            exact.add(name)
    return frozenset(exact), tuple(suffixes)


def _parse_pin_entry(entry: dict) -> Optional[tuple]:
    """``(servers, exact, suffixes)`` for one ``{server, names}`` entry; None when it pins no name."""
    stray = sorted(str(k) for k in entry if k not in ("server", "names"))
    if stray:
        _warn_once("Ignoring unknown keys %s in a %s entry (expected server and names)", stray, _HOSTS_KEY)
    server = entry.get("server")
    exact, suffixes = _parse_pin_names(server, entry.get("names"))
    if not exact and not suffixes:
        _warn_once("Ignoring the %s entry for server %r: it lists no names", _HOSTS_KEY, server)
        return None
    ip = _parse_pin_server(server)
    return (frozenset() if ip is None else frozenset({ip}), exact, suffixes)


def _parse_pin_layer(raw: Any, *, grants: bool, label: str) -> tuple[Optional[_PinLayer], str]:
    """One scope's pins, or ``(None, why)`` when the value's shape is unusable (refuse all)."""
    if not isinstance(raw, (list, tuple)):
        _warn_once("%s %s must be a list of {server, names} entries, got %s", label, _HOSTS_KEY, type(raw).__name__)
        return None, f"{_HOSTS_KEY} in {label} is not a list of {{server, names}} entries"
    entries = []
    for entry in raw:
        if not isinstance(entry, dict):
            _warn_once("%s %s entry %r is not a {server, names} mapping", label, _HOSTS_KEY, entry)
            return None, f"{_HOSTS_KEY} in {label} has an entry that is not a {{server, names}} mapping"
        parsed = _parse_pin_entry(entry)
        if parsed is not None:
            entries.append(parsed)
    return _PinLayer(tuple(entries), grants), ""


def _read_policy_sources() -> tuple[dict, dict, dict, str]:
    """(managed config, managed ``security``, profile ``security`` with ``${VAR}`` expanded, why the
    policy is unknown or ""). An unreadable profile config.yaml serves its last good copy."""
    # health: allow HX018, PLC0415 -- the SSRF policy keys live in config.yaml; hermes_cli.config stays lazy (~40ms import)
    from hermes_cli.config import _expand_env_vars, read_raw_config
    # health: allow HX018, PLC0415 -- the last good copy of an unreadable config.yaml, as load_config() serves it
    from hermes_cli.config_effective import load_user_config_raw_last_good
    # health: allow HX018, PLC0415 -- tells an unreadable config.yaml from an empty one
    from hermes_cli.config_read_errors import FailedConfigRead
    # health: allow HX018, PLC0415 -- the managed scope's own policy keys, read strictly
    from hermes_cli.managed_scope import apply_managed_overlay

    unknown = ""
    try:
        managed = apply_managed_overlay({}, strict=True)
    # health: allow BLE001 -- any read or parse failure of the managed file leaves its policy unknown (logged, fails closed)
    except Exception as exc:
        _warn_once("Managed config.yaml cannot be read (%s): private-network policy unknown", type(exc).__name__)
        managed, unknown = {}, "the managed config.yaml cannot be read, so the private-network policy is unknown"
    try:
        profile = read_raw_config()
        failed = isinstance(profile, FailedConfigRead)
        if failed:
            profile = load_user_config_raw_last_good()
    # health: allow BLE001 -- a config read that raises leaves the policy unknown, like an unreadable file (logged)
    except Exception as exc:
        _warn_once("config.yaml cannot be read (%s): private-network policy unknown", type(exc).__name__)
        profile, failed = {}, True
    if failed and not profile:
        unknown = unknown or "config.yaml cannot be read and has no last good copy, so the private-network policy is unknown"
    return (managed, _security_section(managed, "managed"),
            _expand_env_vars(_security_section(profile, "config.yaml")), unknown)


def _load_policy() -> _Policy:
    """Build the policy from the managed scope and the profile, once per check.

    A managed value of a list replaces the profile's. A managed ``allow_private_urls: false`` closes
    private space to the profile, so its ``allowed_private_networks`` no longer apply and its pins
    only restrict; a managed ``allowed_private_hosts`` likewise leaves the profile's pins
    restrict-only (both bind: a name pinned in both must reach a server both list)."""
    managed_full, managed, profile, unknown = _read_policy_sources()
    closed = _toggle_pinned_in(managed_full) is False

    def layered(key: str, *, closable: bool) -> Any:
        if managed.get(key) is not None:
            return managed[key]
        return None if closable and closed else profile.get(key)

    layers, malformed = [], ""
    for raw, grants, label in ((managed.get("allowed_private_hosts"), True, "the managed config"),
                               (profile.get("allowed_private_hosts"),
                                not closed and managed.get("allowed_private_hosts") is None, "config.yaml")):
        if _is_set(raw):
            layer, why = _parse_pin_layer(raw, grants=grants, label=label)
            malformed = malformed or why
            if layer is not None:
                layers.append(layer)
    return _Policy(
        fake_ip_ranges=_parse_network_entries(layered("fake_ip_ranges", closable=False), "fake_ip_ranges",
                                              _FAKE_IP_UNDECLARABLE_NETWORKS),
        allowed_networks=_parse_network_entries(layered("allowed_private_networks", closable=True),
                                                "allowed_private_networks", _ALLOWLIST_UNDECLARABLE_NETWORKS,
                                                exact=True),
        pin_layers=tuple(layers), unknown=unknown, malformed=malformed)


def _global_policy() -> _Policy:
    """Process-lifetime cache with the same profile-scope bypass as ``_global_allow_private_urls``:
    a multiplex gateway must not apply the first profile's policy to later ones. A policy that is
    unknown or malformed is not cached, so a fixed config.yaml applies without a restart."""
    global _cached_policy
    if get_hermes_home_override() is not None:
        return _load_policy()
    if _cached_policy is None:
        policy = _load_policy()
        if policy.unknown or policy.malformed:
            return policy
        _cached_policy = policy
    return _cached_policy


def _normalize_hostname(host: Optional[str]) -> str:
    return (host or "").strip().lower().rstrip(".")


# urllib.parse and WHATWG parsers (browsers, Node-based fetch backends, also urllib3) can take a
# different host from one string: WHATWG ends the authority at ``\``, percent-decodes the host and
# accepts ``http:\\host`` or ``http:///host``; urlsplit does none of these. So
# ``http://127.0.0.1:8080\@1.1.1.1`` is 1.1.1.1 here and 127.0.0.1:8080 in a browser. Such
# URLs are refused rather than guessed at. WHATWG strips every C0 control from the ends, but urlsplit
# keeps a trailing one in the host, so only ordinary whitespace is stripped before looking for controls.
_URL_EDGE_WHITESPACE = " \t\n\r\x0b\x0c"
# Dots IDNA maps to "." (ideographic, fullwidth, halfwidth ideographic); used when IDNA encoding fails.
_IDNA_DOTS = str.maketrans(dict.fromkeys("。．｡", "."))


def _url_hostname(url: str, *, percent_decode: bool = False) -> str:
    """The host of *url* in the form a WHATWG client dials it: IDNA-encoded (so ``169.254.169.254。``
    is ``169.254.169.254``), lowercased, trailing dot dropped, optionally percent-decoded first."""
    host = urlsplit(url.strip(_URL_EDGE_WHITESPACE)).hostname or ""
    if percent_decode:
        host = unquote(host)
    try:
        host = host.encode("idna").decode("ascii")
    except UnicodeError:
        host = host.translate(_IDNA_DOTS)
    return _normalize_hostname(host)


def _authority_ambiguity(url: str, *, floor: bool = False) -> Optional[str]:
    """Why another client could read a different host or port from an http(s) *url* than urlsplit
    does, else None. ``\\`` and ``@`` after the authority (path, query, fragment) are accepted: every
    parser has fixed the host by then, and WHATWG's ``\\`` -> ``/`` rewrite only changes the path.
    ``floor`` keeps only what can move the host itself (controls, no ``//``, ``\\`` in the authority):
    userinfo and an unparseable port (templated ``{port}``/``%d`` literals) leave the host as is, and
    the floor checks a percent-encoded host after decoding it."""
    url = url.strip(_URL_EDGE_WHITESPACE)
    parts = urlsplit(url)
    if parts.scheme.lower() not in _HTTP_SCHEMES:
        return None
    if any(ord(c) < 0x20 or ord(c) == 0x7F for c in url):
        return "control character in URL"  # urlsplit silently drops tab/CR/LF anywhere
    if not parts.netloc:
        return "authority not introduced by //"
    if "\\" in parts.netloc:
        return "backslash in authority"
    if floor:
        return None
    _, at, host = parts.netloc.rpartition("@")
    if at:
        return "userinfo in authority"
    if "%" in host:
        return "percent-encoding in host"
    if any(c.isspace() for c in host):
        return "whitespace in host"
    try:
        _ = parts.port
    except ValueError:
        return "invalid port"
    return None


# One DNS label after IDNA: letters, digits, hyphen, underscore (seen in real CDN/service names), 1-63 chars.
_HOST_LABEL = re.compile(r"[a-z0-9_-]{1,63}")


def http_url_syntax_error(url: str) -> Optional[str]:
    """Why *url* is not a well-formed http(s) URL with a dialable host, else None. Pure syntax: no
    DNS, no fetch; path and query (signed URLs) are untouched. After every :func:`_authority_ambiguity`
    rule, the host must be either a bracketed IPv6 address that parses as one, or a name that IDNA
    encodes to dot-separated labels of ``[a-z0-9_-]{1,63}`` (253 characters at most, one trailing dot
    allowed). That allowlist is the whole rule: any other ASCII character in a host is refused."""
    try:
        parts = urlsplit(url.strip(_URL_EDGE_WHITESPACE))
        _ = parts.port
    except ValueError as exc:
        return f"malformed URL ({exc})"
    if parts.scheme.lower() not in _HTTP_SCHEMES:
        return "not an http(s) URL"
    if not parts.hostname:
        return "URL has no host"
    if problem := _authority_ambiguity(url):
        return problem
    raw_host = parts.netloc.rpartition("@")[2]
    if raw_host.startswith("["):
        try:
            ipaddress.IPv6Address(parts.hostname)
        except ValueError:
            return "bracketed host is not an IPv6 address"
        return None
    try:
        host = parts.hostname.encode("idna").decode("ascii")
    except UnicodeError:
        return "host is not a valid internationalized domain name"
    labels = host[:-1].split(".") if host.endswith(".") else host.split(".")
    if len(host.rstrip(".")) > 253 or not all(_HOST_LABEL.fullmatch(label) for label in labels):
        return "invalid character or empty label in host"
    if not all(_is_valid_a_label(label) for label in labels if label.startswith("xn--")):
        return "host has an invalid punycode label"
    return None


def _is_valid_a_label(label: str) -> bool:
    """An ``xn--`` label must decode to a non-ASCII U-label (``xn--`` alone or ``xn--a-`` do not)."""
    try:
        decoded = label[4:].encode("ascii").decode("punycode")
    except UnicodeError:
        return False
    return bool(decoded) and not decoded.isascii()


def _parse_ip(hostname: str) -> Optional[_IPAddress]:
    """IP object for a literal-IP hostname, else None."""
    try:
        return ipaddress.ip_address(hostname)
    except ValueError:
        return None


def _iter_resolved_ips(addr_info: Any):
    """Yield ``(raw, ip_str, ip)`` per getaddrinfo answer. ``ip_str`` has any IPv6 scope ID
    (``%eth0``) stripped; ``ip`` is None when still unparseable — each caller decides skip/fail/raise."""
    for _family, _, _, _, sockaddr in addr_info:
        raw = sockaddr[0]
        ip_str = raw.split("%")[0]
        yield raw, ip_str, _parse_ip(ip_str)


def _getaddrinfo(hostname: str, port: Optional[int] = None):
    return socket.getaddrinfo(hostname, port, socket.AF_UNSPEC, socket.SOCK_STREAM)


def _embedded_ipv4(ip: _IPAddress) -> _IPAddress:
    """The IPv4 address an IPv6 wrapper stands for — IPv4-mapped (``::ffff:x.x.x.x``),
    IPv4-translated (``::ffff:0:x.x.x.x``) or NAT64 well-known-prefix (``64:ff9b::x.x.x.x``);
    *ip* unchanged otherwise. ``ipaddress`` reads these wrappers as distinct IPv6 addresses (it
    even flags the NAT64 block ``is_reserved``), so every classification must see through them,
    or a resolver's sentinel / a cloud-metadata answer arrives as unrelated IPv6 space."""
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return ip.ipv4_mapped
        if ip in _IPV4_TRANSLATED_NETWORK or ip in _NAT64_WELL_KNOWN_NETWORK:
            return ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
    return ip


def _rfc6052_ipv4(ip: ipaddress.IPv6Address, prefix_len: int) -> ipaddress.IPv4Address:
    """The IPv4 address RFC 6052 embeds after a *prefix_len*-bit NAT64 prefix (32-64 or 96)."""
    value = int(ip)
    if prefix_len == 96:
        return ipaddress.IPv4Address(value & 0xFFFFFFFF)
    without_u_octet = (value >> 64) << 56 | (value & ((1 << 56) - 1))  # bits 64-71 dropped: 120 bits
    return ipaddress.IPv4Address((without_u_octet >> (88 - prefix_len)) & 0xFFFFFFFF)


def _floor_ipv4_readings(ip: _IPAddress) -> list[_IPAddress]:
    """*ip* (unwrapped by ``_embedded_ipv4``) plus every IPv4 address it carries as a 6to4,
    Teredo (server and client), IPv4-compatible or local-use NAT64 address, for the metadata floor."""
    ip = _embedded_ipv4(ip)
    readings = [ip]
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.sixtofour is not None:
            readings.append(ip.sixtofour)
        if ip.teredo is not None:
            readings.extend(ip.teredo)
        if ip in _IPV4_COMPATIBLE_NETWORK:
            readings.append(_rfc6052_ipv4(ip, 96))
        if ip in _NAT64_LOCAL_USE_NETWORK:
            readings.extend(_rfc6052_ipv4(ip, n) for n in _NAT64_LOCAL_USE_PREFIX_LENGTHS)
    return readings


def _is_always_blocked_ip(ip: _IPAddress) -> bool:
    return any(
        addr in _ALWAYS_BLOCKED_IPS or any(addr in net for net in _ALWAYS_BLOCKED_NETWORKS)
        for addr in _floor_ipv4_readings(ip)
    )


def _is_declared_fake_ip(ip: _IPAddress, policy: Optional[_Policy] = None) -> bool:
    """True when *ip* falls in a block declared in ``security.fake_ip_ranges``. The dial still goes
    to the local proxy, which resolves and connects to the real target, so a declared block grants
    no reach an attacker lacks through the proxy's own DNS; undeclared ranges keep the private verdict."""
    # A NAT64 address matches by its embedded IPv4 (an IPv4 entry) and as itself (an IPv6 entry
    # such as ``64:ff9b::c612:0/112``), unless the embedded IPv4 is a class no entry may name.
    embedded = _embedded_ipv4(ip)
    readings = [embedded]
    if ip in _NAT64_WELL_KNOWN_NETWORK and not any(embedded in net for net in _FAKE_IP_UNDECLARABLE_NETWORKS):
        readings.append(ip)
    ranges = (_global_policy() if policy is None else policy).fake_ip_ranges  # None: the browser router
    return any(addr in net for addr in readings for net in ranges)


def _is_allowed_private_network(ip: _IPAddress, policy: _Policy) -> bool:
    """True when *ip* falls in a block listed in ``security.allowed_private_networks``. An IPv6
    wrapper matches by the IPv4 it carries only, so an entry over a wrapper prefix (such as
    ``64:ff9b::/96``) cannot excuse whatever address is embedded in it."""
    embedded = _embedded_ipv4(ip)
    return any(embedded in net for net in policy.allowed_networks)


def _is_blocked_ip(ip: _IPAddress) -> bool:
    """Return True if the IP should be blocked for SSRF protection."""
    # IPv4-wrapped IPv6 (mapped ``::ffff:x.x.x.x`` or translated ``::ffff:0:x.x.x.x``) is
    # classified by its embedded IPv4.
    ip = _embedded_ipv4(ip)
    return (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved
            or ip.is_multicast or ip.is_unspecified or ip in _CGNAT_NETWORK
            or any(ip in net for net in _BLOCKED_IPV6_SPECIAL_USE_NETWORKS))


def is_always_blocked_url(url: str) -> bool:
    """True when the URL targets the always-blocked floor (cloud metadata) — only the sentinel
    hostnames/IPs, regardless of backend, routing, or ``allow_private_urls``. For callers that
    deliberately bypass the full check (e.g. hybrid cloud browser routing private URLs to a local
    sidecar) but must still enforce the floor. False for ordinary private/loopback URLs, DNS
    failures and parse errors (the caller's ordinary fail-closed path handles those); True for an
    http(s) URL whose host another client could read differently, which may hide a metadata target.
    A percent-encoded host is judged decoded, as WHATWG clients read it."""
    try:
        reason = _authority_ambiguity(url, floor=True)
        if reason is not None:
            logger.warning("Blocked request — ambiguous URL authority (always-blocked floor): %s", reason)
            return True
        hostname = _url_hostname(url, percent_decode=True)
        if not hostname:
            return False
        if hostname in _BLOCKED_HOSTNAMES:
            logger.warning("Blocked request to internal hostname (always-blocked floor): %s", hostname)
            return True
        ip = _parse_ip(hostname)
        if ip is not None:
            if _is_always_blocked_ip(ip):
                logger.warning("Blocked request to cloud metadata address (always-blocked floor): %s", hostname)
                return True
            return False
        try:
            addr_info = _getaddrinfo(hostname)
        except socket.gaierror:
            return False  # DNS failure is not part of the floor; caller's path handles it
        for raw, ip_str, resolved in _iter_resolved_ips(addr_info):
            if resolved is None:
                logger.warning("Unparseable IP address %r for hostname %s — skipping address", raw, hostname)
                continue
            if _is_always_blocked_ip(resolved):
                logger.warning(
                    "Blocked request to cloud metadata address (always-blocked floor): %s -> %s", hostname, ip_str
                )
                return True
        return False
    except Exception as exc:
        # Parse/unexpected errors are not "always blocked"; caller decides fail-open/closed.
        logger.debug("is_always_blocked_url error for %s: %s", url, exc)
        return False


def _allows_private_ip_resolution(hostname: str, scheme: str) -> bool:
    """Return True when a trusted HTTPS hostname may bypass IP-class blocking."""
    return scheme == "https" and hostname in _TRUSTED_PRIVATE_IP_HOSTS


def _resolved_ip_block_reason(ip: _IPAddress, allow_private: bool, policy: _Policy, hostname: str = "",
                              pin: Optional[_Pin] = None) -> Optional[str]:
    """Why a resolved answer for *hostname* must be rejected, or None if it may be dialed. The
    metadata floor ignores everything else; a name pinned in ``allowed_private_hosts`` (*pin*, from
    ``policy.pin_for`` once per resolution) may land only on its servers, whatever ``allow_private``
    says, and a pin that grants opens them; otherwise ordinary private/internal classes are blocked
    only when ``allow_private`` is False and the answer is neither a declared fake-ip sentinel nor
    inside an allowed private network."""
    if _is_always_blocked_ip(ip):
        return "cloud metadata address"
    if pin is not None and _embedded_ipv4(ip) not in pin.servers:
        if _is_declared_fake_ip(ip, policy):
            # The local proxy dials the real target; its answer is not visible here to check.
            logger.warning("Blocked pinned host %s: it resolved to %s, a security.fake_ip_ranges address, "
                           "so its pin cannot be checked", hostname, ip)
            return "pinned host behind a fake-ip proxy (pin cannot be checked)"
        logger.warning("Possible DNS spoofing: %s is pinned to %s in security.allowed_private_hosts "
                       "but resolved to %s", hostname,
                       ", ".join(sorted(map(str, pin.servers))) or "no usable server", ip)
        return "pinned host outside its listed servers (possible DNS spoofing)"
    if pin is not None and pin.grants:
        return None
    if (not allow_private and _is_blocked_ip(ip)
            and not _is_declared_fake_ip(ip, policy) and not _is_allowed_private_network(ip, policy)):
        return "private/internal address"
    return None


def is_safe_url(url: str) -> bool:
    """True if the URL target is not a private/internal address. Resolves the hostname and checks
    every answer; fails closed on DNS errors, unexpected exceptions and URLs whose authority other
    clients could parse differently (userinfo included). ``allow_private_urls`` skips private-IP
    blocking, but cloud metadata endpoints remain blocked regardless."""
    try:
        scheme = (urlparse(url).scheme or "").strip().lower()
        if scheme not in _HTTP_SCHEMES:
            logger.warning("Blocked request — unsupported URL scheme: %s", scheme or "<empty>")
            return False
        reason = _authority_ambiguity(url)
        if reason is not None:
            # The reason only: the URL may carry userinfo credentials.
            logger.warning("Blocked request — ambiguous URL authority: %s", reason)
            return False
        hostname = _url_hostname(url)
        if not hostname:
            return False

        # Metadata hostnames are blocked BEFORE consulting the toggle.
        if hostname in _BLOCKED_HOSTNAMES:
            logger.warning("Blocked request to internal hostname: %s", hostname)
            return False
        allow_all_private = _global_allow_private_urls()
        allow_private_ip = _allows_private_ip_resolution(hostname, scheme)
        allow_private = allow_all_private or allow_private_ip
        policy = _global_policy()
        refusal = policy.refusal(allow_all_private)
        if refusal:
            logger.warning("Blocked request — %s", refusal)
            return False
        pin = policy.pin_for(hostname)
        try:
            addr_info = _getaddrinfo(hostname)
        except socket.gaierror:
            if pin is not None:
                # A proxy would resolve the name where no pin check can see the answer.
                logger.warning("Blocked request — DNS resolution failed for pinned host: %s", hostname)
                return False
            # Sandbox/proxy environments may block direct DNS; when a proxy is
            # configured, delegate resolution to it (metadata hostnames were already
            # rejected above). Literal IPs need no DNS, so a failure on one is not a
            # proxy symptom — keep them fail-closed.
            if _parse_ip(hostname) is None and _proxy_is_configured():
                logger.debug(
                    "DNS resolution failed for %s — proxy configured, allowing through for proxy-side resolution",
                    hostname)
                return True
            logger.warning("Blocked request — DNS resolution failed for: %s", hostname)
            return False
        for raw, ip_str, ip in _iter_resolved_ips(addr_info):
            if ip is None:
                logger.warning("Blocked request — unparseable IP address %r for hostname %s", raw, hostname)
                return False
            reason = _resolved_ip_block_reason(ip, allow_private, policy, hostname, pin)
            if reason is not None:
                logger.warning("Blocked request to %s: %s -> %s", reason, hostname, ip_str)
                return False
        if allow_all_private:
            logger.debug("Allowing private/internal resolution (security.allow_private_urls=true): %s", hostname)
        elif allow_private_ip:
            logger.debug("Allowing trusted hostname despite private/internal resolution: %s", hostname)
        return True
    except Exception as exc:
        # Fail closed: parsing edge cases must not become SSRF bypass vectors.
        logger.warning("Blocked request — URL safety check error for %s: %s", url, exc)
        return False


async def async_is_safe_url(url: str) -> bool:
    """:func:`is_safe_url` with the blocking DNS work off the event loop."""
    return await asyncio.to_thread(is_safe_url, url)


class SSRFConnectionBlocked(ValueError):
    """Raised when connect-time DNS resolution violates the URL safety policy."""


def _resolved_http_connect_ips(host: str, port: int, scheme: str, *, public_only: bool = False) -> list[str]:
    """Resolve and validate *host* at TCP-connect time; return dialable IP strings. Closes the
    DNS-rebinding gap between pre-flight validation and connect for direct httpx clients. The
    result is capped at ``_MAX_SSRF_CONNECT_IPS``, but EVERY answer is validated."""
    hostname = _normalize_hostname(host)
    if not hostname:
        raise SSRFConnectionBlocked("Blocked request with empty hostname")
    if hostname in _BLOCKED_HOSTNAMES:
        raise SSRFConnectionBlocked(f"Blocked request to internal hostname: {hostname}")
    allow_all_private = not public_only and _global_allow_private_urls()
    allow_private = allow_all_private or (not public_only and _allows_private_ip_resolution(hostname, scheme))
    policy = _global_policy()
    refusal = policy.refusal(allow_all_private)
    if refusal:
        raise SSRFConnectionBlocked(f"Blocked request - {refusal}")
    pin = policy.pin_for(hostname)
    try:
        addr_info = _getaddrinfo(hostname, port)
    except socket.gaierror as exc:
        raise SSRFConnectionBlocked(f"Blocked request - DNS resolution failed for: {hostname}") from exc
    safe_ips: list[str] = []
    for raw, ip_str, ip in _iter_resolved_ips(addr_info):
        if ip is None:
            raise SSRFConnectionBlocked(
                f"Blocked request - unparseable IP address {raw!r} for hostname {hostname}"
            ) from ValueError(f"{ip_str!r} does not appear to be an IPv4 or IPv6 address")
        if public_only and any(_is_blocked_ip(addr) or not addr.is_global for addr in _floor_ipv4_readings(ip)):
            raise SSRFConnectionBlocked("File transfers require public addresses")
        reason = _resolved_ip_block_reason(ip, allow_private, policy, hostname, pin)
        if reason is not None:
            raise SSRFConnectionBlocked(f"Blocked request to {reason} during connect: {hostname} -> {ip_str}")
        if ip_str not in safe_ips and len(safe_ips) < _MAX_SSRF_CONNECT_IPS:
            safe_ips.append(ip_str)
    if not safe_ips:
        raise SSRFConnectionBlocked(f"Blocked request - DNS returned no results for: {hostname}")
    return safe_ips


class _SSRFGuardedBackendBase:
    """httpcore backend that re-resolves + validates at connect time and dials a vetted IP.
    Host/SNI stay on the original hostname; Unix sockets are refused outright. Candidate IPs are
    tried in order and the last connect error is re-raised so callers see the real failure."""

    def __init__(self, backend: Any, schemes_by_origin_var: Any, *, public_only: bool = False):
        self._public_only = public_only
        self._backend = backend
        self._schemes_by_origin_var = schemes_by_origin_var

    def _connect_ips(self, host: str, port: int) -> list[str]:
        scheme = self._schemes_by_origin_var.get({}).get((host, port)) or ("https" if port == 443 else "http")
        return _resolved_http_connect_ips(host, port, scheme, public_only=self._public_only)

    @staticmethod
    def _connect_errors() -> tuple:
        import httpcore
        return (httpcore.ConnectError, httpcore.ConnectTimeout)

    @staticmethod
    def _no_usable_ips(host: str, last_exc: Exception | None) -> Exception:
        if last_exc is not None:
            return last_exc
        return SSRFConnectionBlocked(f"Blocked request - DNS returned no usable IPs for: {host}")

    def connect_unix_socket(self, path: str, timeout: float | None = None, socket_options: Any = None) -> Any:
        raise SSRFConnectionBlocked("Blocked Unix socket connection in SSRF-safe transport")


class _SSRFGuardedAsyncNetworkBackend(_SSRFGuardedBackendBase):
    def __init__(self, schemes_by_origin_var: Any, *, public_only: bool = False):
        from httpcore._backends.auto import AutoBackend
        super().__init__(AutoBackend(), schemes_by_origin_var, public_only=public_only)

    async def connect_tcp(self, host: str, port: int, timeout: float | None = None,
                          local_address: str | None = None, socket_options: Any = None) -> Any:
        last_exc: Exception | None = None
        for ip in await asyncio.to_thread(self._connect_ips, host, port):
            try:
                return await self._backend.connect_tcp(
                    ip, port, timeout=timeout, local_address=local_address, socket_options=socket_options)
            except self._connect_errors() as exc:
                last_exc = exc
        raise self._no_usable_ips(host, last_exc)

    async def connect_unix_socket(self, path: str, timeout: float | None = None, socket_options: Any = None) -> Any:
        raise SSRFConnectionBlocked("Blocked Unix socket connection in SSRF-safe transport")

    async def sleep(self, seconds: float) -> None:
        await self._backend.sleep(seconds)


class _SSRFGuardedNetworkBackend(_SSRFGuardedBackendBase):
    def __init__(self, schemes_by_origin_var: Any, *, public_only: bool = False):
        from httpcore._backends.sync import SyncBackend
        super().__init__(SyncBackend(), schemes_by_origin_var, public_only=public_only)

    def connect_tcp(self, host: str, port: int, timeout: float | None = None,
                    local_address: str | None = None, socket_options: Any = None) -> Any:
        last_exc: Exception | None = None
        for ip in self._connect_ips(host, port):
            try:
                return self._backend.connect_tcp(
                    ip, port, timeout=timeout, local_address=local_address, socket_options=socket_options)
            except self._connect_errors() as exc:
                last_exc = exc
        raise self._no_usable_ips(host, last_exc)

    def sleep(self, seconds: float) -> None:
        self._backend.sleep(seconds)


def _origin_scheme_context(request: Any) -> dict[tuple[str, int], str]:
    host, port, scheme = request.url.host, request.url.port, request.url.scheme
    return {(host, port): scheme} if host and port is not None and scheme in _HTTP_SCHEMES else {}


@contextmanager
def _origin_scope(schemes_by_origin_var: Any, request: Any):
    """Expose the request's origin scheme to the connect-time backend for this request only."""
    token = schemes_by_origin_var.set(_origin_scheme_context(request))
    try:
        yield
    finally:
        schemes_by_origin_var.reset(token)


def _install_ssrf_guard_on_transport(transport: Any, schemes_by_origin_var: Any, *, is_async: bool = False, public_only: bool = False) -> None:
    """Swap the transport's pool network backend for the SSRF-guarded one (idempotent). Only the
    direct transport is guarded; proxy mounts delegate final-target resolution to the trusted proxy."""
    state = getattr(transport, "__dict__", {}) if transport is not None else {}
    if transport is None or state.get("_hermes_ssrf_guarded", False):
        return
    label = "async httpx transport" if is_async else "httpx transport"
    pool = state.get("_pool")
    if pool is None or not hasattr(pool, "_network_backend"):
        raise SSRFConnectionBlocked(f"Unsupported {label} cannot be made SSRF-safe")
    backend_cls = _SSRFGuardedAsyncNetworkBackend if is_async else _SSRFGuardedNetworkBackend
    pool._network_backend = backend_cls(schemes_by_origin_var, public_only=public_only)
    method_name = "handle_async_request" if is_async else "handle_request"
    handle = getattr(transport, method_name, None)
    if handle is None:
        raise SSRFConnectionBlocked(f"Unsupported {label} cannot be made SSRF-safe")

    async def guarded_async(request: Any) -> Any:
        with _origin_scope(schemes_by_origin_var, request):
            return await handle(request)

    def guarded_sync(request: Any) -> Any:
        with _origin_scope(schemes_by_origin_var, request):
            return handle(request)
    setattr(transport, method_name, guarded_async if is_async else guarded_sync)
    transport._hermes_ssrf_guarded = True


def _install_ssrf_guard_on_client(client: Any, *, is_async: bool = False, public_only: bool = False) -> None:
    """Guard ``client._transport`` only; ``_mounts`` (env/explicit proxies) stay untouched."""
    import contextvars
    var_name = "hermes_ssrf_async_origin_schemes" if is_async else "hermes_ssrf_origin_schemes"
    _install_ssrf_guard_on_transport(
        getattr(client, "__dict__", {}).get("_transport"), contextvars.ContextVar(var_name),
        is_async=is_async, public_only=public_only)


# Identifying UA for Hermes-owned direct downloads: CDNs with basic bot detection
# (upload.wikimedia.org, #89260) 403 the bare ``python-httpx/x`` default. Names the agent
# rather than spoofing a browser (Wikimedia's User-Agent policy asks clients to identify).
DEFAULT_USER_AGENT = "Mozilla/5.0 (compatible; HermesAgent/1.0)"


def _with_default_user_agent(kwargs: dict) -> dict:
    """``kwargs`` with a client-level ``User-Agent`` default; a caller's own UA (any case, any
    ``headers=`` form) wins, and a caller-supplied headers object is never mutated."""
    import httpx
    headers = httpx.Headers(kwargs.get("headers"))
    headers.setdefault("User-Agent", DEFAULT_USER_AGENT)
    return {**kwargs, "headers": headers}


def create_ssrf_safe_async_client(**kwargs: Any) -> Any:
    """``httpx.AsyncClient`` with connect-time SSRF validation: direct HTTP(S) connections are
    resolved, validated, and dialed by IP while the hostname is preserved for Host, SNI, and
    certificate verification. Proxied requests delegate resolution to the proxy. Sends
    ``DEFAULT_USER_AGENT`` unless the caller sets a ``User-Agent``."""
    import httpx
    client = httpx.AsyncClient(**_with_default_user_agent(kwargs))
    _install_ssrf_guard_on_client(client, is_async=True)
    return client


def create_ssrf_safe_client(*, public_only: bool = False, **kwargs: Any) -> Any:
    """Create an ``httpx.Client`` with connect-time SSRF validation (same UA default)."""
    import httpx
    client = httpx.Client(**_with_default_user_agent(kwargs))
    _install_ssrf_guard_on_client(client, public_only=public_only)
    return client


def redirect_target_from_response(response: Any) -> Optional[str]:
    """Redirect target visible from inside an httpx response hook. ``response.next_request`` is
    frequently ``None`` inside hooks (populated later by the follower), which would make an SSRF
    redirect guard silently never fire — so resolve from ``Location`` first, then ``next_request``."""
    if not getattr(response, "is_redirect", False):
        return None
    location = (getattr(response, "headers", {}) or {}).get("location")
    if location:
        return urljoin(str(getattr(response, "url", "")), str(location))
    next_request = getattr(response, "next_request", None)
    return str(next_request.url) if next_request else None
