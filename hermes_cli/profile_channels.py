"""Messaging-channel settings a profile clone must NOT inherit.

A ``--clone``d profile that keeps the source's bot tokens, allowlists and platform state makes two
gateways fight over one bot (standalone) or blocks ``hermes gateway migrate --multiplex`` with a
duplicate-credential finding per platform.

The inventory is OWNERSHIP-based and evaluated in the SOURCE profile's plugin scope: every adapter
(built-in ``Platform`` member, a platform that left core — its ``LEFT_CORE`` row, plugin installed or
not — or a plugin registered under the source's ``HERMES_HOME``) owns the env
keys it declares outright (``required_env``, allowlist / allow-all / home-channel names, its
``env_overrides`` / ``env_enable_credentials``, core's ``config_env._ENV_ENABLE_CREDENTIALS``) plus every key
under its canonical ``<PLATFORM>_`` prefix and its historical alias prefixes. Gateway-wide channel
policy (``GATEWAY_ALLOW_ALL_USERS`` / ``GATEWAY_ALLOWED_USERS``) and relay enrollment identity
(``GATEWAY_RELAY_*``) are channel settings too. A prefix an adapter SHARES with a non-channel
capability (``TWILIO_*`` is also the telephony skill, ``EMAIL_*`` mail-sending scripts, and a plugin
platform's ``shared_env_prefixes`` its own tools) is stripped only when the source actually runs that adapter — the credential is
then the bot's identity; otherwise it is a tool key and survives. Model/provider keys, tool keys,
memory and general config are never touched.
"""

from __future__ import annotations

import contextlib
import logging
import re
from functools import partial
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

# Historical env prefixes that do not match a platform's config id. They SUPPLEMENT the canonical
# ``<PLATFORM>_`` prefix (``SMS_WEBHOOK_PORT`` is an sms key too).
_PLATFORM_ENV_PREFIX_ALIASES: dict[str, tuple[str, ...]] = {
    "email": ("EMAIL_",),
    "qqbot": ("QQ_",),
    "relay": ("GATEWAY_RELAY_",),
    "sms": ("TWILIO_",),
}

# Pseudo-platform for gateway-wide channel policy: not an adapter, but a clone that inherits the
# source's allow-all / allowlist boundary hands a freshly configured bot the source's authorization.
GATEWAY_POLICY_ID = "gateway"
_GATEWAY_POLICY_KEYS = ("GATEWAY_ALLOW_ALL_USERS", "GATEWAY_ALLOWED_USERS")

# Prefixes a messaging adapter shares with a NON-channel capability. Their credentials belong to the
# channel only while the source runs that adapter; the adapter's policy keys are channel-only always.
_SHARED_WITH_TOOLS: dict[str, tuple[str, ...]] = {
    "sms": ("TWILIO_",),           # telephony skill reads TWILIO_ACCOUNT_SID / TWILIO_AUTH_TOKEN
    "email": ("EMAIL_",),          # mail-sending skills read EMAIL_ADDRESS / EMAIL_PASSWORD / EMAIL_SMTP_*
}
_POLICY_MARKERS = ("_ALLOWED_USERS", "_ALLOW_ALL_USERS", "_ALLOWED_CHATS", "_HOME_CHANNEL", "_HOME_ADDRESS")

# Multiplexer-owner settings: a clone of the default that inherits them and is then started
# standalone tries to be a second multiplexer for every profile on the host.
_GATEWAY_OWNER_KEYS = ("multiplex_profiles", "profile_routes")

_ENV_LINE_RE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=")


@contextlib.contextmanager
def _plugin_scope(source_dir: Optional[Path]):
    """Evaluate adapter discovery in ``source_dir``'s plugin scope (its private ``plugins/``), not the
    ambient profile's. ``None`` keeps the ambient scope."""
    if source_dir is None:
        yield
        return
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    token = set_hermes_home_override(str(source_dir))
    try:
        yield
    finally:
        reset_hermes_home_override(token)


def platform_env_prefixes(platform_id: str) -> tuple[str, ...]:
    """Env-var prefixes owned by one messaging platform: canonical ``<PLATFORM>_`` plus aliases."""
    canonical = platform_id.upper().replace("-", "_") + "_"
    return (canonical, *_PLATFORM_ENV_PREFIX_ALIASES.get(platform_id, ()))


def _registry_entries() -> list:
    with contextlib.suppress(Exception):
        from hermes_cli.plugins import discover_plugins
        discover_plugins()  # idempotent per profile scope
        from gateway.platform_registry import platform_registry
        return list(platform_registry.all_entries())
    return []


def _left_core_platforms() -> list:
    """Rows of platforms that left core for a catalog plugin (``hermes_cli.left_core_migration``).
    Their channel ownership comes from the row, so it holds while the plugin is absent."""
    from hermes_cli.left_core_migration import LEFT_CORE
    return [feature for feature in LEFT_CORE if feature.platform]


def _shared_with_tools(source_dir: Optional[Path] = None) -> dict[str, tuple[str, ...]]:
    """``_SHARED_WITH_TOOLS``, left-core platforms' prefixes, and every plugin platform's
    ``shared_env_prefixes`` in ``source_dir``'s scope."""
    shared = dict(_SHARED_WITH_TOOLS)
    shared.update({f.platform: f.channel_env_prefixes for f in _left_core_platforms() if f.channel_env_prefixes})
    with _plugin_scope(source_dir):
        for entry in _registry_entries():
            prefixes = tuple(getattr(entry, "shared_env_prefixes", ()) or ())
            if prefixes:
                shared[entry.name] = prefixes
    return shared


def platform_ids(source_dir: Optional[Path] = None) -> list[str]:
    """Every messaging platform id: built-in ``Platform`` members, platforms that left core, plus the
    plugin adapters registered in ``source_dir``'s scope (ambient scope when ``None``)."""
    from gateway.config import Platform
    ids = {m.value for m in Platform.__members__.values() if m.value != "local"}
    ids.update(feature.platform for feature in _left_core_platforms())
    with _plugin_scope(source_dir):
        ids.update(entry.name for entry in _registry_entries())
    return sorted(ids)


def _cred_row_envs(row) -> set[str]:
    """Every env name a ``gateway.platform_env.EnvCred`` row reads."""
    names: set[str] = set()

    def _flatten(spec) -> None:
        if isinstance(spec, str):
            names.add(spec)
        elif isinstance(spec, (tuple, list)):
            for item in spec:
                _flatten(item)

    _flatten(row.creds)
    if row.token:
        names.add(row.token)
    for key_env in (*row.fixed, *row.optional, *row.optional_stripped):
        _flatten(key_env[1])
    if row.warn_missing:
        names.add(row.warn_missing[0])
    if row.home:
        names.update({row.home, f"{row.home}_NAME", f"{row.home}_THREAD_ID"})
    return names


def config_env_table_keys(entries: Iterable = ()) -> dict[str, str]:
    """``{ENV_KEY: platform_id}`` for the names the gateway env overrides read outright: core's
    enable-credential sets plus, for each given registry entry, its ``env_enable_credentials`` and
    every ``EnvCred`` row of its ``env_overrides``. With no *entries* it is registry-free (core rows
    only), so it stays cheap at import time; raises if the core table cannot be read."""
    from gateway import config_env
    from gateway.platform_env import EnvCred
    keys: dict[str, str] = {}
    for platform, names in config_env._ENV_ENABLE_CREDENTIALS.items():
        keys.update(dict.fromkeys(names, platform.value))
    for entry in entries:
        keys.update(dict.fromkeys(getattr(entry, "env_enable_credentials", ()) or (), entry.name))
        for step in getattr(entry, "env_overrides", ()) or ():
            if isinstance(step, EnvCred):
                keys.update(dict.fromkeys(_cred_row_envs(step), step.platform.value))
    return keys


def _env_override_steps(entries: Iterable) -> list:
    """Every step a registry entry declares in ``env_overrides``."""
    return [step for entry in entries for step in getattr(entry, "env_overrides", ()) or ()]


def declared_channel_env_keys(source_dir: Optional[Path] = None) -> dict[str, str]:
    """``{ENV_KEY: platform_id}`` for every env name an adapter declares outright (registry entry
    fields, the gateway env-override table) plus gateway-wide channel policy. Prefix matching covers
    the rest."""
    keys: dict[str, str] = dict.fromkeys(_GATEWAY_POLICY_KEYS, GATEWAY_POLICY_ID)
    for feature in _left_core_platforms():
        keys.update(dict.fromkeys(feature.enable_env, feature.platform))
    with _plugin_scope(source_dir):
        entries = _registry_entries()
        for entry in entries:
            for name in (*entry.required_env, entry.allowed_users_env, entry.allow_all_env, entry.cron_deliver_env_var):
                if name:
                    keys[name] = entry.name
    with contextlib.suppress(Exception):
        keys.update(config_env_table_keys(entries))
        for step in _env_override_steps(entries):
            if isinstance(step, partial):
                platform = step.keywords.get("platform")
                for kw in ("env", "env_base"):
                    if step.keywords.get(kw) and platform is not None:
                        keys[step.keywords[kw]] = platform.value
    return keys


def _policy_env_keys(source_dir: Optional[Path] = None) -> set[str]:
    """Allowlist / allow-all / home-channel names adapters declare — channel-only by nature."""
    names: set[str] = set(_GATEWAY_POLICY_KEYS)
    with _plugin_scope(source_dir):
        entries = _registry_entries()
        for entry in entries:
            names.update(n for n in (entry.allowed_users_env, entry.allow_all_env, entry.cron_deliver_env_var) if n)
    with contextlib.suppress(Exception):
        from gateway.platform_env import EnvCred
        for step in _env_override_steps(entries):
            if isinstance(step, EnvCred) and step.home:
                names.update({step.home, f"{step.home}_NAME", f"{step.home}_THREAD_ID"})
            elif isinstance(step, partial) and step.keywords.get("env_base"):
                base = step.keywords["env_base"]
                names.update({base, f"{base}_NAME", f"{base}_THREAD_ID"})
    return names


def non_exclusive_platforms(home: Optional[Path], names: Iterable[str]) -> frozenset[str]:
    """The *names* that declare ``credential_exclusive=False`` in ``home``'s plugin scope (ambient when
    ``None``): every profile may hold that credential and the multiplexer never parks it. Resolves only
    *names*, never the whole registry, so a check imports no unrelated adapter. A parked profile's
    plugins are never discovered here (#123386), so it declares none."""
    from hermes_cli.profiles import profile_is_parked
    wanted = set(names)
    if not wanted or (home is not None and profile_is_parked(home)):
        return frozenset()
    with _plugin_scope(home):
        with contextlib.suppress(Exception):
            from hermes_cli.plugins import discover_plugins
            discover_plugins()  # idempotent per profile scope
        from gateway.platform_registry import platform_registry
        return frozenset(name for name in wanted
                         if not getattr(platform_registry.get(name), "credential_exclusive", True))


_CREDENTIAL_SUFFIXES = (
    "_TOKEN", "_SECRET", "_KEY", "_PASSWORD", "_APP_ID", "_CLIENT_ID", "_BOT_ID", "_ACCOUNT_SID",
    "_SERVICE_ACCOUNT_JSON", "_PROJECT_ID",
)


def credential_env_keys() -> dict[str, str]:
    """``{ENV_KEY: platform_id}`` for the keys that make an adapter CONNECT AS a bot (token / app id /
    client id / secret — the shape ``GatewayRunner._adapter_credential_fingerprint`` hashes). Enable
    flags, URLs and hosts are excluded: two profiles pointing at one Mattermost server collide only
    when they also share the token."""
    keys: dict[str, str] = {}
    for feature in _left_core_platforms():
        keys.update(dict.fromkeys(feature.enable_env, feature.platform))
    entries = _registry_entries()
    for entry in entries:
        keys.update(dict.fromkeys(entry.required_env, entry.name))
    with contextlib.suppress(Exception):
        from gateway import config_env
        from gateway.platform_env import EnvCred
        for platform, names in config_env._ENV_ENABLE_CREDENTIALS.items():
            keys.update(dict.fromkeys(names, platform.value))
        for entry in entries:
            keys.update(dict.fromkeys(entry.env_enable_credentials, entry.name))
        for step in _env_override_steps(entries):
            if isinstance(step, EnvCred):
                creds: set[str] = set()
                for group in step.creds:
                    creds.update((group,) if isinstance(group, str) else group)
                if step.token:
                    creds.add(step.token)
                keys.update(dict.fromkeys(creds, step.platform.value))
    return {key: pid for key, pid in keys.items() if key.endswith(_CREDENTIAL_SUFFIXES)}


def _env_values(env_path: Path, wanted: Optional[dict[str, str]] = None) -> dict[str, str]:
    """Non-blank resolved assignments in ``env_path`` (restricted to ``wanted`` keys when given).

    Uses ``hermes_cli.env_loader.resolve_home_dotenv`` without the managed layer (satellite-safe lookup,
    ``home_runs_elsewhere`` respected) so ``KEY=${OTHER}`` expands identically for launch and
    routed profiles without leaking launch ``os.environ`` secrets into another profile.
    """
    values: dict[str, str] = {}
    if not env_path.is_file():
        return values
    from hermes_cli.env_loader import resolve_home_dotenv  # health: allow PLC0415 -- env_loader is heavy (60+ modules) and this module imports without it
    with contextlib.suppress(Exception):
        resolved = resolve_home_dotenv(env_path.parent, include_managed=False)
        for key, value in resolved.items():
            if (wanted is None or key in wanted) and value and value.strip():
                values[key] = value.strip()
    return values


def _explicit_enabled(raw: dict, pid: str) -> Optional[bool]:
    """``platforms.<pid>.enabled`` (either nesting) when the source config states it, else None."""
    gateway = raw["gateway"] if isinstance(raw.get("gateway"), dict) else {}
    for section in (raw.get("platforms"), gateway.get("platforms")):
        block = section.get(pid) if isinstance(section, dict) else None
        if isinstance(block, dict) and "enabled" in block:
            return bool(block["enabled"])
    return None


def _shared_adapters_active(source_dir: Optional[Path], shared: dict[str, tuple[str, ...]]) -> set[str]:
    """Shared-prefix platforms the SOURCE runs as a channel: explicitly enabled in its config.yaml, or
    auto-enabled by a complete credential set in its ``.env`` and not explicitly disabled — the same
    gate ``gateway.platform_env.EnvCred`` applies at gateway start."""
    from hermes_cli.config_backend import config_exists
    if source_dir is None:
        return set(shared)  # no source to consult: the historical (strip) behaviour
    raw: dict = {}
    if config_exists(source_dir / "config.yaml"):
        from hermes_cli.config import read_user_config_raw
        with contextlib.suppress(Exception):
            raw = read_user_config_raw(source_dir / "config.yaml") or {}
    env = _env_values(source_dir / ".env")
    creds_by_platform: dict[str, set[str]] = {}
    with contextlib.suppress(Exception):
        from gateway import config_env
        for platform, names in config_env._ENV_ENABLE_CREDENTIALS.items():
            creds_by_platform[platform.value] = set(names)
    with _plugin_scope(source_dir):
        entries = _registry_entries()
    # A declared enable-credential set beats a left-core row and the manifest ``required_env``.
    for entry in entries:
        if entry.env_enable_credentials:
            creds_by_platform.setdefault(entry.name, set(entry.env_enable_credentials))
    for feature in _left_core_platforms():
        creds_by_platform.setdefault(feature.platform, set(feature.enable_env))
    for entry in entries:
        creds_by_platform.setdefault(entry.name, set(entry.required_env))
    active: set[str] = set()
    for pid in shared:
        explicit = _explicit_enabled(raw, pid)
        if explicit is not None:
            if explicit:
                active.add(pid)
            continue
        creds = creds_by_platform.get(pid) or set()
        if creds and all(env.get(name) for name in creds):
            active.add(pid)
    return active


class ChannelKeyIndex:
    """Resolves an env key to the messaging platform that owns it (``None`` = not a channel key),
    evaluated in ``source_dir``'s plugin scope with the ownership rule for shared prefixes."""

    def __init__(self, source_dir: Optional[Path] = None) -> None:
        self.source_dir = source_dir
        self.platforms = platform_ids(source_dir)
        self.declared = declared_channel_env_keys(source_dir)
        self.policy = _policy_env_keys(source_dir)
        self.shared = _shared_with_tools(source_dir)
        self.shared_active = _shared_adapters_active(source_dir, self.shared)
        self._prefixes: list[tuple[str, str]] = sorted(
            ((prefix, pid) for pid in self.platforms
             for prefix in dict.fromkeys((*platform_env_prefixes(pid), *self.shared.get(pid, ())))),
            key=lambda item: -len(item[0]),  # longest prefix wins: a longer platform prefix before its shorter sibling
        )

    def platform_for(self, key: str) -> Optional[str]:
        pid = self.declared.get(key) or next((pid for prefix, pid in self._prefixes if key.startswith(prefix)), None)
        if pid is None:
            return None
        shared = self.shared.get(pid)
        if shared and key.startswith(shared) and pid not in self.shared_active and not self._is_policy(key):
            return None  # a tool credential the source never used as a bot: keep it
        return pid

    def _is_policy(self, key: str) -> bool:
        return key in self.policy or any(marker in key for marker in _POLICY_MARKERS)


def _env_key_of_line(line: str) -> Optional[str]:
    match = _ENV_LINE_RE.match(line)
    return match.group(1) if match else None


def strip_channel_env_file(env_path: Path, index: Optional[ChannelKeyIndex] = None) -> dict[str, list[str]]:
    """Drop every messaging-channel assignment from ``env_path`` in place; comments, blank lines and
    every other key survive verbatim. Returns ``{platform: [keys removed]}``."""
    if not env_path.is_file():
        return {}
    index = index or ChannelKeyIndex()
    removed: dict[str, list[str]] = {}
    kept: list[str] = []
    text = env_path.read_text(encoding="utf-8-sig", errors="replace")
    for line in text.splitlines():
        key = _env_key_of_line(line)
        platform = index.platform_for(key) if key else None
        if key is None or platform is None:
            kept.append(line)
        else:
            removed.setdefault(platform, []).append(key)
    if removed:
        env_path.write_text("\n".join(kept) + ("\n" if text.endswith("\n") or kept else ""), encoding="utf-8")
    return removed


def _channel_config_paths(raw: dict, platforms: Iterable[str]) -> list[tuple[str, ...]]:
    """Dotted paths in a raw config.yaml mapping that hold platform identity: ``platforms``, every
    top-level ``<platform>:`` block, ``gateway.platforms`` / ``gateway.<platform>``, and the
    multiplexer-owner keys (both spellings the gateway loader accepts)."""
    paths: list[tuple[str, ...]] = []
    gateway: dict = raw["gateway"] if isinstance(raw.get("gateway"), dict) else {}
    if "platforms" in raw:
        paths.append(("platforms",))
    if "platforms" in gateway:
        paths.append(("gateway", "platforms"))
    for key in _GATEWAY_OWNER_KEYS:
        if key in raw:
            paths.append((key,))
        if key in gateway:
            paths.append(("gateway", key))
    for pid in platforms:
        if pid in raw:
            paths.append((pid,))
        if pid in gateway:
            paths.append(("gateway", pid))
    return paths


def strip_channel_config(config_path: Path, index: Optional[ChannelKeyIndex] = None) -> list[str]:
    """Remove platform sections from a raw ``config.yaml`` in place. Returns the dotted paths removed."""
    from hermes_cli.config_backend import config_exists
    if not config_exists(config_path):
        return []
    from hermes_cli.config import atomic_config_replace, read_user_config_raw
    index = index or ChannelKeyIndex()
    raw = read_user_config_raw(config_path)
    paths = _channel_config_paths(raw, index.platforms)
    if not paths:
        return []
    for path in paths:
        node = raw
        for seg in path[:-1]:
            node = node[seg]
        node.pop(path[-1], None)
    if isinstance(raw.get("gateway"), dict) and not raw["gateway"]:
        raw.pop("gateway")
    atomic_config_replace(config_path, raw)
    return [".".join(path) for path in paths]


def strip_cloned_room_link_url(config_path: Path) -> bool:
    """Remove inherited ``gateway.room_link_url`` from a cloned profile's ``config.yaml``.

    A named profile carrying the source's bare URL advertises it verbatim instead of the
    multiplexed listener's ``/p/<profile>`` mirror, causing room-grant verification to fail
    with ``401 invalid_room_grant``. Returns True when the key was removed.
    """
    from hermes_cli.config_backend import config_exists
    if not config_exists(config_path):
        return False
    from hermes_cli.config import atomic_config_replace, read_user_config_raw
    raw = read_user_config_raw(config_path)
    gateway = raw.get("gateway")
    if not isinstance(gateway, dict) or "room_link_url" not in gateway:
        return False
    gateway.pop("room_link_url")
    if not gateway:
        raw.pop("gateway")
    atomic_config_replace(config_path, raw)
    return True


def channel_state_entries(root: Path, index: Optional[ChannelKeyIndex] = None) -> list[Path]:
    """Root entries of a profile that hold per-bot runtime identity: pairing approvals and the
    WhatsApp device session (``platforms/`` + legacy dirs), the gateway's per-platform ledgers,
    channel directories and every ``<platform>_*`` file OR directory an adapter writes beside
    config.yaml (Google Chat keeps user tokens in ``google_chat_user_tokens/``)."""
    if not root.is_dir():
        return []
    index = index or ChannelKeyIndex()
    fixed = {"platforms", "pairing", "whatsapp", "gateway", "channel_directory.json", "channel_aliases.json"}
    prefixes = tuple(f"{pid}_" for pid in index.platforms)
    return sorted(entry for entry in root.iterdir() if entry.name in fixed or entry.name.startswith(prefixes))


def _remove_entry(entry: Path) -> None:
    """Remove a state entry without following symlinks (``rmtree`` refuses a symlinked dir and would
    otherwise leave the copied link in place; unlinking the link never touches the source)."""
    import shutil
    if entry.is_symlink() or not entry.is_dir():
        entry.unlink(missing_ok=True)
    else:
        shutil.rmtree(entry, ignore_errors=True)


def strip_channel_settings(profile_dir: Path, *, include_state: bool, source_dir: Optional[Path] = None) -> dict[str, list[str]]:
    """Strip channel credentials/identity from a freshly cloned profile, judged in ``source_dir``'s
    plugin scope. ``include_state`` also drops the runtime state ``--clone-all`` copied. Returns
    ``{platform|"config"|"state": [what]}``."""
    index = ChannelKeyIndex(source_dir)
    stripped: dict[str, list[str]] = dict(strip_channel_env_file(profile_dir / ".env", index))
    config_paths = strip_channel_config(profile_dir / "config.yaml", index)
    if config_paths:
        stripped["config"] = config_paths
    if include_state:
        dropped = []
        for entry in channel_state_entries(profile_dir, index):
            _remove_entry(entry)
            dropped.append(entry.name)
        if dropped:
            stripped["state"] = dropped
    return stripped


def strip_cloned_profile_settings(
    profile_dir: Path,
    profile_name: str,
    *,
    source_dir: Path,
    clone_channels: bool,
    clone_all: bool,
) -> None:
    """Strip settings a cloned profile must never inherit: messaging channels unless
    ``clone_channels`` is set, and ``gateway.room_link_url`` on every clone so a multiplexed
    named profile inherits the root listener's ``/p/<profile>`` mirror instead of failing
    target_profile verification with ``401 invalid_room_grant`` (#168557)."""
    if not clone_channels:
        stripped = strip_channel_settings(profile_dir, include_state=clone_all, source_dir=source_dir)
        if stripped:
            logger.info("profile %s: cloned without messaging channels %s", profile_name, stripped)
    if strip_cloned_room_link_url(profile_dir / "config.yaml"):
        logger.info("profile %s: dropped inherited gateway.room_link_url on clone", profile_name)


def channel_platforms_configured(profile_dir: Path) -> list[str]:
    """Platform ids with any channel setting in ``profile_dir`` (.env keys or config.yaml sections) —
    what a channel-less clone of it leaves behind. Pure read, in ``profile_dir``'s plugin scope."""
    from hermes_cli.config_backend import config_exists
    index = ChannelKeyIndex(profile_dir)
    found: set[str] = set()
    env_path = profile_dir / ".env"
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            key = _env_key_of_line(line)
            platform = index.platform_for(key) if key else None
            if platform and platform != GATEWAY_POLICY_ID:
                found.add(platform)
    config_path = profile_dir / "config.yaml"
    if config_exists(config_path):
        from hermes_cli.config import read_user_config_raw
        raw = read_user_config_raw(config_path)
        for path in _channel_config_paths(raw, index.platforms):
            node = raw
            for seg in path:
                node = node[seg]
            if path[-1] == "platforms" and isinstance(node, dict):
                found.update(str(k) for k in node)
            elif path[-1] in index.platforms:
                found.add(path[-1])
    return sorted(found)


def clone_channels_refusal(source_dir: Path, source_label: str) -> Optional[str]:
    """Why ``--clone-channels`` must be refused for ``source_dir``: a live multiplexer already serves
    the source, so the copied bot would be parked as a duplicate credential at once (the same finding
    the migrate preflight reports). ``None`` when the copy is allowed. Shared by CLI, REST and TUI
    through :func:`hermes_cli.profiles.create_profile`."""
    from hermes_cli.gateway_multiplex_served import recorded_served_profiles
    from hermes_cli.profiles import normalize_profile_name
    served = recorded_served_profiles()
    if not served or len(served) < 2 or normalize_profile_name(source_label) not in {
        normalize_profile_name(p) for p in served
    }:
        return None
    configured = channel_platforms_configured(source_dir)
    shareable = non_exclusive_platforms(source_dir, configured)
    platforms = [p for p in configured if p not in shareable]
    if not platforms:
        return None
    return (
        f"--clone-channels would copy {', '.join(platforms)} from '{source_label}', which the running "
        "multiplexed gateway already serves: the bot can only belong to one profile, so the copy would be "
        "parked as a duplicate credential. Clone without --clone-channels and give the new profile its own bot "
        "(hermes -p <name> setup), or route its chats with gateway.profile_routes instead."
    )


def _config_platform_tokens(config_path: Path) -> dict[str, str]:
    """``{platform: token}`` from ``platforms.<p>.token|api_key`` (both nesting spellings)."""
    from hermes_cli.config_backend import config_exists
    tokens: dict[str, str] = {}
    if not config_exists(config_path):
        return tokens
    from hermes_cli.config import read_user_config_raw
    raw = read_user_config_raw(config_path)
    gateway: dict = raw["gateway"] if isinstance(raw.get("gateway"), dict) else {}
    for section in (raw.get("platforms"), gateway.get("platforms")):
        if not isinstance(section, dict):
            continue
        for pid, block in section.items():
            if isinstance(block, dict):
                token = block.get("token") or block.get("api_key")
                if isinstance(token, str) and token.strip():
                    tokens[str(pid)] = token.strip()
    return tokens


def shared_channel_credentials(profile_dir: Path, source_dir: Path) -> list[str]:
    """Platforms whose CONNECTING credential (bot token / app id / account) in ``profile_dir`` is
    byte-identical to ``source_dir``'s — the bots that will collide. Pure file reads: no secret
    manager, no gateway config load, so ``hermes profile list`` can afford it per profile. A platform
    declaring ``credential_exclusive=False`` (a push relay key) never collides: the multiplexer runs
    one adapter per profile with it, so it is not reported."""
    wanted = credential_env_keys()
    mine = _env_values(profile_dir / ".env", wanted)
    theirs = _env_values(source_dir / ".env", wanted)
    shared = {wanted[key] for key in mine if theirs.get(key) == mine[key]}
    mine_cfg = _config_platform_tokens(profile_dir / "config.yaml")
    theirs_cfg = _config_platform_tokens(source_dir / "config.yaml")
    shared.update(pid for pid, token in mine_cfg.items() if theirs_cfg.get(pid) == token)
    # Parked only when BOTH adapters claim the credential, so either profile's declaration clears it.
    shareable = non_exclusive_platforms(profile_dir, shared) | non_exclusive_platforms(source_dir, shared)
    return sorted(shared - shareable)


def shared_credential_warning(profile: str, platforms: list[str], source: str = "default") -> str:
    return (
        f"⚠ Profile '{profile}' shares its {', '.join(platforms)} credential with {source}: the bot can "
        f"only belong to one profile. Give '{profile}' its own bot (hermes -p {profile} setup, or the "
        f"dashboard Messaging page) or remove the token from '{profile}'; a multiplexed gateway parks "
        f"the duplicate and `hermes gateway migrate --multiplex` refuses until it is gone."
    )


def format_stripped_notice(profile: str, platforms: list[str], clone_flag: str = "--clone") -> list[str]:
    """Lines printed after a channel-less clone so the user knows what was left behind and how to
    configure the new profile's own bots."""
    if not platforms:
        return []
    return [
        f"Messaging channels were NOT cloned ({', '.join(platforms)}): a copied bot token or allowlist "
        "would make two gateways fight over one bot.",
        f"  Configure this profile's own bots:  hermes -p {profile} setup   (or the dashboard Messaging page)",
        f"  To copy the source's channels anyway:  hermes profile create {profile} {clone_flag} --clone-channels",
    ]
