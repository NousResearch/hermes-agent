"""config.yaml / gateway.json → ``GatewayConfig.from_dict`` schema (the ``load_gateway_config`` phases).

Precedence for top-level keys: key-presence at the TOP LEVEL of config.yaml wins; the nested
``gateway.<key>`` form (what ``hermes config set gateway.<key>`` produces) is consulted only when the
top-level key is absent — not merely falsy/mistyped — so a present-but-empty top-level value is never
silently replaced by the nested one. Both overwrite whatever legacy gateway.json set.
"""

import contextlib
import copy
import functools
import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, TypeVar

from gateway.config import UNAUTHORIZED_DM_BEHAVIORS, Platform, PlatformConfig, _coerce_dict, _dict_slot, _normalize_choice

# Logger name parity with the origin module: records stay under "gateway.config".
logger = logging.getLogger("gateway.config")

T = TypeVar("T")


def load_legacy_gateway_json(home: Path) -> Any:
    """Legacy ``gateway.json`` base layer (config.yaml keys always win). Malformed → ``{}`` + warning."""
    path = home / "gateway.json"
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            data = json.load(f) or {}
        logger.info("Loaded legacy %s — consider moving settings to config.yaml", path)
        return data
    except Exception as e:
        logger.warning("Failed to load %s: %s", path, e)
        return {}


# --- top-level key bridging ----------------------------------------------------
#
# Top-level settings are also accepted nested under ``gateway:`` (what ``hermes config set
# gateway.<key>`` produces). This loader builds gw_data FLAT and never forwards the yaml ``gateway:``
# section, so even keys GatewayConfig.from_dict can fall back on itself (loop_watchdog*,
# multiplex_profiles, ...) must be bridged here or they are silently ignored on real startup.
#
# Fallback modes (how the nested ``gateway.<key>`` form is consulted):
#   "presence": top-level key present → its value; else nested key present.
#   "gwdata":   like "presence", but nested only when NOTHING (config.yaml or gateway.json) set it yet.
#   "none":     top-level VALUE is None → nested value.
#   "dict":     top-level value is not a mapping → nested value; accepted only if a mapping.
#   "nested":   nested form only (no top-level spelling is bridged).

# True while GATEWAY_ALLOW_ALL_USERS in os.environ is the bridge's own write (from config.yaml), not an
# operator's env var: only then may a reload overwrite/clear it, and restart env builders drop it so a
# child gateway re-derives the grant from its config.yaml instead of inheriting a stale open posture.
_BRIDGED_ALLOW_ALL_USERS = False


def bridged_allow_all_users() -> Optional[str]:
    """``os.environ['GATEWAY_ALLOW_ALL_USERS']`` when it is the bridge's own write, else None."""
    return os.environ.get("GATEWAY_ALLOW_ALL_USERS") if _BRIDGED_ALLOW_ALL_USERS else None


def _set_bridged_allow_all(owned: bool) -> None:
    global _BRIDGED_ALLOW_ALL_USERS
    _BRIDGED_ALLOW_ALL_USERS = owned


def drop_bridged_env(env: dict) -> dict:
    """Remove the bridge-owned ``GATEWAY_ALLOW_ALL_USERS`` from a child-process env (operator-set stays)."""
    if bridged_allow_all_users() is not None:
        env.pop("GATEWAY_ALLOW_ALL_USERS", None)
    return env

def _quick_commands_ok(value: Any) -> bool:
    if isinstance(value, dict):
        return True
    logger.warning(
        "Ignoring invalid quick_commands in config.yaml (expected mapping, got %s)",
        type(value).__name__,
    )
    return False


def _dm_behavior_choice(value: Any, default: str = "pair") -> str:
    return _normalize_choice(value, UNAUTHORIZED_DM_BEHAVIORS, default)


def _presence(*keys: str) -> tuple:
    return tuple((k, k, "presence", None, None) for k in keys)


# (yaml key, gw_data key, mode, accept(value) -> bool, transform(value))
_TOPLEVEL_BRIDGE: tuple = (
    ("quick_commands", "quick_commands", "none", _quick_commands_ok, None),
    ("stt", "stt", "presence", lambda v: isinstance(v, dict), None),
    *_presence("stt_echo_transcripts", "group_sessions_per_user", "thread_sessions_per_user"),
    ("multiplex_profiles", "multiplex_profiles", "gwdata", None, None),
    *_presence("room_link_url"),
    ("profile_routes", "profile_routes", "none", lambda v: isinstance(v, list), None),
    ("require_profile_route", "require_profile_route", "none", None, None),
    *_presence("max_concurrent_sessions"),
    ("systemd_watchdog_seconds", "systemd_watchdog_seconds", "nested", None, None),
    ("streaming", "streaming", "dict", None, None),
    *_presence(
        "reset_triggers", "always_log_local", "write_sessions_json", "loop_watchdog",
        "loop_watchdog_probe_interval_s", "loop_watchdog_probe_timeout_s", "loop_watchdog_max_strikes",
        "filter_silence_narration", "session_store_max_age_days",
    ),
    ("unauthorized_dm_behavior", "unauthorized_dm_behavior", "presence", None, _dm_behavior_choice),
    *_presence("unauthorized_dm_decline_message"),
)


def _bridge_lookup(yaml_cfg: dict, gateway_section: Any, gw_data: dict, key: str, mode: str) -> tuple:
    """Return ``(found, value)`` for *key* under the given fallback *mode*."""
    nested = isinstance(gateway_section, dict)
    if mode in ("presence", "gwdata"):
        if key in yaml_cfg:
            return True, yaml_cfg[key]
        if nested and key in gateway_section and (mode == "presence" or key not in gw_data):
            return True, gateway_section[key]
        return False, None
    if mode == "nested":
        return (True, gateway_section[key]) if nested and key in gateway_section else (False, None)
    value = yaml_cfg.get(key)
    if mode == "none":
        if value is None and nested:
            value = gateway_section.get(key)
        return value is not None, value
    # "dict"
    if not isinstance(value, dict) and nested:
        value = gateway_section.get(key)
    return isinstance(value, dict), value


def bridge_toplevel_keys(yaml_cfg: dict, gateway_section: Any, gw_data: dict) -> None:
    for yaml_key, gw_key, mode, accept, transform in _TOPLEVEL_BRIDGE:
        found, value = _bridge_lookup(yaml_cfg, gateway_section, gw_data, yaml_key, mode)
        if not found or (accept is not None and not accept(value)):
            continue
        gw_data[gw_key] = transform(value) if transform else value


# --- platform sections -----------------------------------------------------------

def merge_platform_sections(yaml_cfg: dict, gateway_cfg: Any, gw_data: dict, *, also: frozenset = frozenset()) -> dict:
    """Merge every place a platform block may live into ``gw_data["platforms"]`` and return it.

    Order (later wins on shared keys, ``extra`` deep-merged so gateway.json defaults survive):
    ``gateway.platforms.*`` → top-level ``platforms.*`` → ``gateway.<platform>`` subsections (nested
    first so top-level config keeps precedence, matching the gateway.streaming fallback). An
    ``enabled`` key in any block sets the ``_enabled_explicit`` marker consumed by the env pass.
    Top-level adapter keys (``gateway.api_server.port: 8642``) reach ``extra`` in
    ``PlatformConfig.from_dict``. *also* names platforms whose ``gateway.<platform>`` shorthand counts
    even while no adapter is registered (a platform that left core, read before its plugin loads).
    """
    platforms_data = _dict_slot(gw_data, "platforms")

    def merge(source_platforms: Any) -> None:
        if not isinstance(source_platforms, dict):
            return
        for plat_name, plat_block in source_platforms.items():
            if not isinstance(plat_block, dict):
                continue
            existing = platforms_data.get(plat_name, {})
            existing = existing if isinstance(existing, dict) else {}
            merged_extra = {**_coerce_dict(existing.get("extra")), **plat_block.get("extra", {})}
            if "enabled" in plat_block:
                merged_extra["_enabled_explicit"] = True
            merged = {**existing, **plat_block}
            if merged_extra:
                merged["extra"] = merged_extra
            platforms_data[plat_name] = merged

    nested_gateway = gateway_cfg if isinstance(gateway_cfg, dict) else {}
    merge(nested_gateway.get("platforms"))
    merge(yaml_cfg.get("platforms"))
    merge({k: v for k, v in nested_gateway.items()
           if k != "platforms" and isinstance(v, dict) and (k in also or _is_platform_name(k))})
    return platforms_data


def _is_platform_name(key: Any) -> bool:
    try:
        Platform(key)
    except (ValueError, AttributeError):
        return False
    return True


def platform_section(yaml_cfg: dict, name: str, gateway_platforms: Any) -> tuple:
    """``(section, is_toplevel)`` for platform *name*: a top-level ``<name>:`` block wins; otherwise
    the block under ``gateway.platforms`` / ``platforms`` so shared-key bridging and adapter hooks
    still run for nested-only configs."""
    section = yaml_cfg.get(name)
    toplevel = isinstance(section, dict)
    if not toplevel:
        nested = (src[name] for src in (gateway_platforms, yaml_cfg.get("platforms")) if isinstance(src, dict) and isinstance(src.get(name), dict))
        section = next(nested, section)
    return section, toplevel


def _str_keyed(value: Any) -> Any:
    return {str(k): v for k, v in value.items()} if isinstance(value, dict) else value


_TELEGRAM = frozenset({Platform.TELEGRAM})
_DISCORD_SLACK = frozenset({Platform.DISCORD, Platform.SLACK})

def _plain(*keys: str) -> tuple:
    """Keys copied verbatim into ``extra`` for every platform."""
    return tuple((k, None, None) for k in keys)


# (key, platforms-or-None, transform-or-None), in ``extra`` insertion order.
# ``"dm"`` defers to the global unauthorized_dm_behavior.
_SHARED_KEYS: tuple = (
    ("unauthorized_dm_behavior", None, "dm"),
    ("notice_delivery", None, lambda v: _normalize_choice(v, {"public", "private"}, "public")),
    *_plain("reply_prefix", "reply_in_thread", "cron_continuable_surface", "require_mention", "send_read_receipts"),
    ("allowed_chats", _TELEGRAM, None),
    ("group_allowed_chats", _TELEGRAM, None),
    ("allowed_topics", _TELEGRAM, None),
    *_plain("free_response_channels", "mention_patterns", "voice_mention_patterns", "exclusive_bot_mentions"),
    ("observe_unmentioned_group_messages", _TELEGRAM, None),
    *_plain(
        "dm_policy", "allow_from", "allow_admin_from", "user_allowed_commands",
        "group_policy", "group_allow_from", "group_allow_admin_from", "group_user_allowed_commands",
    ),
    ("channel_skill_bindings", _DISCORD_SLACK, None),
    ("channel_prompts", None, _str_keyed),
    *_plain("gateway_restart_notification", "typing_indicator", "typing_status_text"),
)

def _bridged_keys(plat: Platform, platform_cfg: dict, gw_data: dict, *, root_block: bool = False) -> dict:
    """Shared-key bridge; a ROOT-level ``<platform>:`` block (which ``merge_platform_sections``
    never copies into ``platforms_data``) also gets its adapter keys promoted into ``extra``, with
    the same typed-key exclusion and explicit-``extra`` precedence as ``PlatformConfig.from_dict``."""
    bridged: dict = {}
    if root_block:
        typed = PlatformConfig._TYPED_KEYS | {"channel_overrides"}
        bridged.update({k: v for k, v in platform_cfg.items() if k not in typed})
        bridged.update(_coerce_dict(platform_cfg.get("extra", {})))
    for key, only, transform in _SHARED_KEYS:
        if key not in platform_cfg or (only is not None and plat not in only):
            continue
        if transform == "dm":
            bridged[key] = _dm_behavior_choice(platform_cfg[key], gw_data.get("unauthorized_dm_behavior", "pair"))
        else:
            bridged[key] = transform(platform_cfg[key]) if transform else platform_cfg[key]
    return bridged


def shared_loop_targets(registry, entries=None) -> list:
    """Built-in platforms plus registered plugin platforms (so plugin authors get shared-key bridging).

    *entries* are the plugin entries to bridge (``load_yaml_layer`` passes only the configured
    ones, see ``gateway.platform_activation``); None means every registered plugin platform."""
    targets: list = list(Platform)
    if entries is None:
        entries = registry.plugin_entries() if registry is not None else ()
    for entry in entries:
        with contextlib.suppress(ValueError, KeyError):
            if (plat := Platform(entry.name)) not in targets:
                targets.append(plat)
    return targets


def snapshot_authored_extra(platforms_data: dict) -> dict:
    """``{plat_name: extra}`` as the user authored it under ``platforms.<plat>.extra``, captured
    right after ``merge_platform_sections`` and BEFORE either copy site runs. Reading
    ``platforms_data`` live at a copy site would mistake values the earlier site bridged from the
    block's own ``extra:`` sub-dict for authored ones (``telegram: {reply_to_mode: all, extra:
    {reply_to_mode: off}}`` must still resolve to ``all``). Copies, never creates slots."""
    return {
        name: dict(_coerce_dict(plat.get("extra")))
        for name, plat in platforms_data.items() if isinstance(plat, dict)
    }


def _apply_managed_extra(authored: dict, managed: dict, platforms_data: dict) -> dict:
    """Remove from *authored* (in place) every key the administrator pinned in a managed ``<plat>:``
    block: the user's ``platforms.<plat>.extra`` must not outrank it. A key the managed layer itself
    sets under ``platforms.<plat>.extra`` stays authored."""
    if not managed:
        return {}
    from hermes_cli.config import _deep_merge

    managed_platforms = merge_platform_sections(managed, managed.get("gateway"), {})
    hook_pins = {}
    for name, extra in authored.items():
        root = _coerce_dict(managed.get(name))
        nested = _coerce_dict(managed_platforms.get(name))
        pinned = set(root) | set(_coerce_dict(root.get("extra"))) | set(nested)
        for key in (pinned - set(_coerce_dict(nested.get("extra")))) & set(extra):
            del extra[key]
        # Cross-shape merges can replace managed gateway.platforms.extra with the
        # user platforms.extra. Restore values, not just their key membership.
        managed_extra = _coerce_dict(nested.get("extra"))
        extra.update(_deep_merge(extra, managed_extra))
        # Restore at the destination too: an unrelated root block need not mention
        # any pinned key, so the authored-conflict overlay alone cannot carry it.
        if managed_extra:
            destination = _dict_slot(_dict_slot(platforms_data, name), "extra")
            destination.update(_deep_merge(destination, managed_extra))
            hook_pins[name] = {key: extra[key] for key in managed_extra
                               if key not in PlatformConfig._TYPED_KEYS}
    return hook_pins


def _authored_wins(extra: dict, block: dict, plat_name: str, *, toplevel: bool, warned: Optional[set] = None) -> dict:
    """Effective ``<plat>:`` block for YAML→extra/env bridging: *block* (top-level or
    nested) overlaid with the keys the user authored in ``platforms.<plat>.extra``.

    Returns a NEW dict and never mutates *block* or *extra*. For every key present in
    both with DIFFERENT values, ONE warning logs that the authored extra took precedence
    (equal values are silent). *warned* dedupes across both copy sites within one
    ``load_yaml_layer`` pass; ``None`` gives the caller a fresh local set.
    """
    if warned is None:
        warned = set()
    where = f"the top-level '{plat_name}:' block" if toplevel else f"platforms.{plat_name}"

    def overlay_onto(source: dict) -> dict:
        overlay = {k: extra[k] for k in source if k in extra}
        for key, value in overlay.items():
            if source[key] != value and (plat_name, key) not in warned:
                warned.add((plat_name, key))
                logger.warning(
                    "%s set in both %s and platforms.%s.extra; platforms.%s.extra took precedence",
                    key, where, plat_name, plat_name,
                )
        return {**source, **overlay}

    effective = overlay_onto(block)
    # A root block may carry its own ``extra:`` sub-dict (``_bridged_keys`` merges it with
    # ``PlatformConfig.from_dict`` semantics); the authored extra outranks that too.
    if isinstance(block.get("extra"), dict):
        effective["extra"] = overlay_onto(block["extra"])
        # Hooks consume direct keys before global fallbacks. Expose the resolved
        # authored subdict values there too, without promoting typed platform fields.
        effective.update({k: extra[k] for k in block["extra"]
                          if k in extra and k not in PlatformConfig._TYPED_KEYS})
    return effective


def bridge_platform_shared_keys(
    yaml_cfg: dict, gateway_platforms: Any, gw_data: dict, platforms_data: dict, targets: list,
    warned: Optional[set] = None, authored: Optional[dict] = None,
) -> None:
    """Copy shared keys (allow_from, require_mention, …) from each platform's YAML section into ``extra``.

    ``enabled`` is only written from a TOP-LEVEL block: for nested-only configs ``merge_platform_sections``
    already merged it with the correct precedence. An explicit top-level enable/disable sets
    ``_enabled_explicit`` so the env pass honors ``enabled: false`` for migrated plugin platforms
    instead of re-enabling them on token/SDK presence.
    """
    if authored is None:
        authored = snapshot_authored_extra(platforms_data)
    for plat in targets:
        if plat == Platform.LOCAL:
            continue
        platform_cfg, cfg_toplevel = platform_section(yaml_cfg, plat.value, gateway_platforms)
        if not isinstance(platform_cfg, dict):
            continue
        # An authored ``platforms.<plat>.extra`` key beats the same key in the (top-level or
        # nested) block, so the shared-key bridge works on the effective block.
        effective = _authored_wins(
            authored.get(plat.value, {}), platform_cfg, plat.value, toplevel=cfg_toplevel, warned=warned)
        bridged = _bridged_keys(plat, effective, gw_data, root_block=cfg_toplevel)
        has_channel_overrides = "channel_overrides" in platform_cfg
        if has_channel_overrides and isinstance(platform_cfg.get("channel_overrides"), dict):
            plat_data = _dict_slot(platforms_data, plat.value)
            _dict_slot(plat_data, "extra")
            plat_data["channel_overrides"] = {
                str(cid): ov_data
                for cid, ov_data in platform_cfg["channel_overrides"].items()
                if isinstance(ov_data, dict)
            }
        enabled_was_explicit = cfg_toplevel and "enabled" in platform_cfg
        if not bridged and not enabled_was_explicit and not has_channel_overrides:
            continue
        plat_data = _dict_slot(platforms_data, plat.value)
        extra = _dict_slot(plat_data, "extra")
        if enabled_was_explicit:
            plat_data["enabled"] = platform_cfg["enabled"]
            extra["_enabled_explicit"] = True
        extra.update(bridged)


def apply_plugin_yaml_hooks(
    yaml_cfg: dict, gateway_platforms: Any, platforms_data: dict, registry,
    warned: Optional[set] = None, authored: Optional[dict] = None, managed_extra: Optional[dict] = None,
    entries: Optional[list] = None,
) -> None:
    """Plugin-owned YAML→env config bridges (``PlatformEntry.apply_yaml_config_fn``). Order: shared-key
    loop → this dispatch → core-only bridges (require_mention/signal) → ``_apply_env_overrides()``.
    *entries* limits the dispatch to those platforms (None = every registered entry)."""
    if registry is None:
        return
    if authored is None:
        authored = snapshot_authored_extra(platforms_data)
    for entry in registry.all_entries() if entries is None else entries:
        # Plugin-owned YAML→env config bridges (#24836). See ``PlatformEntry.apply_yaml_config_fn`` for the
        # hook contract. Order: shared-key loop (above) → this dispatch → legacy hardcoded blocks (below;
        # no-op when a hook already set their env var) → ``_apply_env_overrides()`` after
        # ``GatewayConfig.from_dict``.
        if entry.apply_yaml_config_fn is None:
            continue
        platform_cfg, cfg_toplevel = platform_section(yaml_cfg, entry.name, gateway_platforms)
        if not isinstance(platform_cfg, dict):
            continue
        # Overlay the authored extra BEFORE the hook so the block the hook sees — and
        # therefore the values it bridges to env — already carry the authored nested
        # value for keys present in both (adapter readers are env-first).
        effective = _authored_wins(
            authored.get(entry.name, {}), platform_cfg, entry.name, toplevel=cfg_toplevel, warned=warned)
        # Restored managed pins must reach hooks before raw-YAML/global fallbacks
        # can seed a stale env value. Other authored-only keys keep existing behavior.
        effective.update((managed_extra or {}).get(entry.name, {}))
        try:
            seeded = entry.apply_yaml_config_fn(yaml_cfg, effective)
        except Exception as e:
            from gateway.platforms._shared import cancel_yaml_env_refresh
            cancel_yaml_env_refresh()
            logger.debug("apply_yaml_config_fn for %s raised: %s", entry.name, e)
            continue
        if isinstance(seeded, dict) and seeded:
            # Safe: seeded values already equal the authored ones for keys present in both.
            _dict_slot(_dict_slot(platforms_data, entry.name), "extra").update(seeded)


def bridge_core_env_settings(yaml_cfg: dict, platforms_data: dict) -> None:
    """The YAML→env bridges that stay in core (per-platform ones live in plugin hooks).

    Top-level ``require_mention`` → Telegram when the ``telegram:`` section has none: users write it
    alongside ``group_sessions_per_user`` expecting it to work, and the telegram plugin's hook only
    runs when a telegram block exists. Signal ``require_mention`` → ``SIGNAL_REQUIRE_MENTION`` (env wins).
    ``allow_all_users`` (top-level or ``gateway.allow_all_users``) → ``GATEWAY_ALLOW_ALL_USERS``: every
    allow-all reader (authz mixin, startup access check, own-policy adapters, plugin gates) consults
    that env var, so the bridge is the one seam that makes the YAML key reach all of them (#110690).

    Platform values are ALWAYS seeded into the owning platform's ``extra`` (the adapters read extra
    first); the process-env write is skipped while a multiplexed secondary profile's scope is active —
    the loader runs inside ``_profile_runtime_scope`` for every secondary, and a first-writer-wins write
    there would make the secondary's policy the DEFAULT profile's (#80099 class). A secondary profile
    sets ``GATEWAY_ALLOW_ALL_USERS`` in its own ``.env`` like every other scoped authorization gate.
    """
    global _BRIDGED_ALLOW_ALL_USERS
    from gateway.platforms._shared import bridge_env_skipped, record_yaml_env_prior, yaml_env_setter

    skip_env_bridge = bridge_env_skipped()
    set_env = yaml_env_setter(fallback=True)
    gateway_section = yaml_cfg.get("gateway")
    allow_all = yaml_cfg.get("allow_all_users")
    if allow_all is None and isinstance(gateway_section, dict):
        allow_all = gateway_section.get("allow_all_users")
    # Only a value this bridge wrote may be overwritten/cleared by a later load (config flipped to
    # false + reload); an operator's explicit env var still wins. Only a truthy grant is exported:
    # presence-based readers treat any non-empty value as "auth configured".
    if not skip_env_bridge and (_BRIDGED_ALLOW_ALL_USERS or not os.getenv("GATEWAY_ALLOW_ALL_USERS")):
        record_yaml_env_prior("GATEWAY_ALLOW_ALL_USERS", functools.partial(_set_bridged_allow_all, _BRIDGED_ALLOW_ALL_USERS))
        _BRIDGED_ALLOW_ALL_USERS = str(allow_all).lower() in {"true", "1", "yes"}
        if _BRIDGED_ALLOW_ALL_USERS:
            os.environ["GATEWAY_ALLOW_ALL_USERS"] = "true"
            # The key was inert before it was bridged, so a forgotten line silently flips the
            # posture to open — name the grant source at startup.
            logger.warning(
                "config.yaml allow_all_users: true grants every sender on every platform access "
                "(bridged to GATEWAY_ALLOW_ALL_USERS; an explicit env var wins)."
            )
        else:
            os.environ.pop("GATEWAY_ALLOW_ALL_USERS", None)
    seed_core_bridge_extra(yaml_cfg, platforms_data, set_env)


def seed_core_bridge_extra(yaml_cfg: dict, platforms_data: dict, set_env: Callable[[str, str], Any]) -> None:
    """``bridge_core_env_settings``' platform part: seed the top-level / Signal ``require_mention`` into
    the platform's ``extra`` in *platforms_data* and hand each env value to *set_env*. Raises where that
    bridge does (a non-mapping ``telegram:`` section, a legacy platform slot or ``extra`` that is not a
    mapping), which falls the gateway loader back to gateway.json; ``read_systemd_watchdog_setting`` runs
    it with ``check_bridged_env`` (the setter's own checks, exporting nothing) so its unit agrees with
    that fallback."""
    tl_require_mention = yaml_cfg.get("require_mention")
    if tl_require_mention is not None and "require_mention" not in (yaml_cfg.get("telegram") or {}):
        tg_plat = platforms_data.setdefault(Platform.TELEGRAM.value, {})
        tg_plat.setdefault("extra", {}).setdefault("require_mention", tl_require_mention)
        # Also bridge to the TELEGRAM_REQUIRE_MENTION env var that the adapter reads at runtime. This used
        # to live in the telegram_cfg block in core; it stays in core because it keys off the TOP-LEVEL
        # require_mention (not a telegram: block), so the telegram plugin's apply_yaml_config_fn hook —
        # which only runs when a telegram config block exists — can't cover the no-telegram-block case
        # (#3979).
        set_env("TELEGRAM_REQUIRE_MENTION", str(tl_require_mention).lower())

    # Telegram settings → env vars / extra: migrated to the telegram plugin's apply_yaml_config_fn hook
    # (plugins/platforms/telegram/adapter.py). #41112 / #3823.
    # WhatsApp settings → env vars: migrated to the whatsapp plugin's apply_yaml_config_fn hook
    # (plugins/platforms/whatsapp/adapter.py). #41112 / #3823.
    signal_cfg = yaml_cfg.get("signal", {})
    if isinstance(signal_cfg, dict) and "require_mention" in signal_cfg:
        sig_plat = platforms_data.setdefault(Platform.SIGNAL.value, {})
        sig_plat.setdefault("extra", {}).setdefault("require_mention", signal_cfg["require_mention"])
        set_env("SIGNAL_REQUIRE_MENTION", str(signal_cfg["require_mention"]).lower())


def read_yaml_layers(home: Path, *, strict_managed: bool = False, local_file: bool = False) -> dict:
    """User ``config.yaml`` with the managed overlay applied — the YAML the gateway loader sees.

    Raises on a malformed user file (the loader then falls back to env + gateway.json WITHOUT the
    managed layer). An ABSENT user file is an empty layer, not a reason to skip the administrator's
    values: a fleet host with no ``config.yaml`` must still honor them. Any pre-activation predicate
    (``gateway.relay.relay_explicitly_disabled``) reads through here so it cannot disagree with
    ``load_gateway_config()`` on which files count. *strict_managed* raises instead of silently
    dropping an unreadable or malformed managed layer. *local_file* reads the file on disk instead of
    the selected config backend, whose client may lock or refresh credentials in *home*.
    """
    from hermes_cli.config_backend import config_exists, local_file_layer, read_config_doc

    config_path = Path(home) / "config.yaml"
    yaml_cfg: dict = {}
    if local_file:
        backend, base = local_file_layer(config_path)
        if backend.exists(base):
            yaml_cfg = backend.read_user_doc(base) or {}
    elif config_exists(config_path):
        yaml_cfg = read_config_doc(config_path) or {}

    from hermes_cli.config import _expand_env_vars

    # ${VAR} / ${env:VAR} expansion — the same primitive the CLI loader applies, so platform
    # adapter settings (webhook secret, api_server key, teams credentials) arrive resolved
    # instead of as literal refs. User layer first: the managed overlay is expanded by
    # apply_managed_overlay itself and must not be re-resolved (config_effective._effective order).
    yaml_cfg = _expand_env_vars(yaml_cfg)

    # Managed scope: overlay administrator-pinned values (this loader bypasses
    # hermes_cli.config.load_config, so managed quick_commands / stt would otherwise be ignored).
    from hermes_cli import managed_scope
    return managed_scope.apply_managed_overlay(yaml_cfg, strict=strict_managed)


def with_yaml_fallback(home: Path, read: Callable[[], T], fallback: Callable[[], T], *, strict: bool = False) -> T:
    """``read()``, under the gateway loader's rule for a config.yaml it cannot process: any failure
    (unreadable or invalid YAML, a malformed platform block such as ``extra: null``) is warned about
    and answered by ``fallback()``, the view without config.yaml (gateway.json + env); *strict*
    re-raises instead. Every reader that merges config.yaml's platform blocks outside the loader
    goes through here, so a block the gateway itself shrugs off cannot fail a standalone reader
    (cron delivery, the left-core migration, a routed profile's channel overrides)."""
    try:
        return read()
    except Exception as e:
        if strict:
            raise
        logger.warning(
            "Failed to process config.yaml — falling back to .env / gateway.json values. "
            "Check %s for syntax errors. Error: %s",
            Path(home) / "config.yaml", e,
        )
        return fallback()


def with_required_routes(home: Path, gw_data: dict) -> dict:
    """*gw_data* plus ``gateway.require_profile_route`` from a config.yaml the loader could not process:
    the file itself when it still parses, else its last good copy (``load_user_config_effective``). The
    gateway.json fallback drops the whole YAML layer, and with it the routes, but must not drop the
    refusal of unrouted messages. A file that does not parse yet sets the key (:func:`_names_required_routes`),
    with no copy that holds it, reads as every platform, as a value Hermes cannot read does; a file that
    does not set it, or cannot be read at all, leaves *gw_data* as it is."""
    from hermes_cli.config_effective import load_user_config_effective
    path = Path(home) / "config.yaml"
    parsed = True
    try:
        raw = load_user_config_effective(path, fail_closed=True)
    except Exception:  # whatever stops the file itself, its last good copy answers
        logger.debug("Reading %s for gateway.require_profile_route failed", path, exc_info=True)
        parsed = False
        try:
            raw = load_user_config_effective(path)  # the last good copy, else {}
        except Exception:
            logger.warning("Could not re-read %s for gateway.require_profile_route", path, exc_info=True)
            raw = {}
    found, value = _bridge_lookup(raw, raw.get("gateway"), gw_data, "require_profile_route", "none")
    if found:
        return {**gw_data, "require_profile_route": value}
    if not parsed and _names_required_routes(path):
        from gateway.profile_routing import EVERY_PLATFORM
        logger.warning("%s does not parse and sets gateway.require_profile_route, which no good copy of it "
                       "holds: read as every platform", path)
        return {**gw_data, "require_profile_route": [EVERY_PLATFORM]}
    return gw_data


# ``require_profile_route`` where a key stands: at the start of a line, or after ``{`` or ``,`` in a flow mapping.
_ROUTE_KEY = re.compile(r"""(?:^|[{,])\s*(["']?)require_profile_route\1\s*:""")


def _names_required_routes(path: Path) -> bool:
    """Whether the text of *path*, a config.yaml that does not parse, sets ``require_profile_route``: the
    key outside a comment (the shipped template carries it commented out), on a line that does not set
    it to an explicit none (``[]``, ``false``, an empty text). Only the file backend's own file has text
    to look at; any error reads as no."""
    from hermes_cli.config_backend import FileBackend, get_config_backend
    try:
        if type(get_config_backend()) is not FileBackend:
            return False
        data = path.read_bytes()  # config-reader: ok — the file backend's own file, which does not parse
        text = data.decode("utf-16") if data[:2] in (b"\xff\xfe", b"\xfe\xff") else data.decode("utf-8-sig", errors="replace")
    except Exception:
        logger.debug("Looking at %s for gateway.require_profile_route failed", path, exc_info=True)
        return False
    lines = (_uncommented(line) for line in text.splitlines())
    return any(_ROUTE_KEY.search(line) and not _sets_none(line) for line in lines)


def _uncommented(line: str) -> str:
    """*line* up to its YAML comment: a ``#`` at its start or after whitespace, outside quotes."""
    quote = None
    for i, char in enumerate(line):
        if quote is not None:
            quote = None if char == quote else quote
        elif char in "\"'":
            quote = char
        elif char == "#" and (i == 0 or line[i - 1].isspace()):
            return line[:i]
    return line


def _sets_none(line: str) -> bool:
    """*line* is the key alone with an explicit none (``require_profile_route: []``). A key whose value
    follows on later lines (a block list) is not."""
    import hermes_yaml as yaml
    from agent.skill_utils import parse_platform_names
    try:
        entry = yaml.safe_load(line.strip())
    except yaml.YAMLError:
        return False
    value = entry.get("require_profile_route") if isinstance(entry, dict) and len(entry) == 1 else None
    return value is not None and parse_platform_names(value) == frozenset()


def read_systemd_watchdog_setting(home: Path, *, local_file: bool = False) -> Any:
    """``systemd_watchdog_seconds`` as ``load_gateway_config`` would resolve it for *home*, uncoerced.

    Read-only: a root ``gateway install --system`` reads the service user's home here, so this must
    not discover that home's plugins, bridge its settings into this process's env, back up its
    config.yaml or create its directory skeleton — the full loader does all four. *local_file*
    (another account's home) reads config.yaml on disk rather than through the selected config
    backend (``read_yaml_layers``).

    Same fallbacks as the loader: a non-mapping gateway.json leaves the setting off (the loader's
    YAML merge cannot land on it and ``GatewayConfig.from_dict`` drops it), and a config.yaml that
    ``_yaml_platform_blocks`` cannot merge (a platform block with ``extra: null``, including a
    ``gateway.<name>`` shorthand of a platform that left core) leaves the gateway.json value, as does
    one the core env bridge rejects (``seed_core_bridge_extra`` on the same parsed document, writing no
    env: a non-mapping ``telegram:`` next to a top-level ``require_mention``, or a legacy Telegram /
    Signal slot it cannot seed, or a value its environment write rejects). Not seen here, because only the loader's
    plugin activation raises it: a failure merging a discovered plugin's YAML hook result; the loader
    then falls back to gateway.json while this reader keeps config.yaml's value. This account's own
    active home therefore goes through the loader itself (``gateway_service_owner.watchdog_setting``).
    """
    from gateway.bridged_env import check_bridged_env  # not gateway.platforms: importing it reads config here
    from hermes_cli.left_core_migration import LEFT_CORE

    key = "systemd_watchdog_seconds"
    gw_data = load_legacy_gateway_json(home)
    if not isinstance(gw_data, dict):
        return None
    moved = frozenset(f.platform for f in LEFT_CORE if f.platform)  # as the loader's shorthand set

    def overlay() -> dict:
        layered = copy.deepcopy(gw_data)
        yaml_cfg = read_yaml_layers(home, local_file=local_file)
        platforms = _merge_yaml_platform_blocks(yaml_cfg, moved, layered)
        if yaml_cfg:  # the loader runs its bridges only for a non-empty config.yaml
            seed_core_bridge_extra(yaml_cfg, platforms, check_bridged_env)
        return layered

    data = with_yaml_fallback(home, overlay, lambda: gw_data)
    return data[key] if key in data else _coerce_dict(data.get("gateway")).get(key)


def load_yaml_layer(home: Path, gw_data: dict) -> None:
    """Overlay YAML and retract missing bridge-owned settings only after a successful load."""
    from gateway.platforms._shared import yaml_env_refresh

    with yaml_env_refresh():
        _load_yaml_layer(home, gw_data)


def _load_yaml_layer(home: Path, gw_data: dict) -> None:
    """Overlay ``read_yaml_layers`` onto *gw_data* in place. Raises on any failure (caller warns + falls back)."""
    yaml_cfg = read_yaml_layers(home)
    if not yaml_cfg:
        return

    gateway_section = yaml_cfg.get("gateway")
    bridge_toplevel_keys(yaml_cfg, gateway_section, gw_data)
    gateway_platforms = gateway_section.get("platforms") if isinstance(gateway_section, dict) else None
    # A platform that left core is not a Platform() name before its plugin registers it below: its
    # ``gateway.<name>`` shorthand counts by name, as in ``platform_blocks``.
    from hermes_cli.left_core_migration import LEFT_CORE
    moved = frozenset(f.platform for f in LEFT_CORE if f.platform)
    platforms_data = merge_platform_sections(yaml_cfg, gateway_section, gw_data, also=moved)

    try:
        from hermes_cli.plugins import discover_plugins
        discover_plugins()  # idempotent
        from gateway.platform_registry import platform_registry as registry
    except Exception as e:
        from gateway.platforms._shared import cancel_yaml_env_refresh
        cancel_yaml_env_refresh()
        logger.debug("plugin discovery skipped: %s", e, exc_info=True)
        registry = None

    # Only platforms this profile configures (a block above, a gateway.json row, their env/.env) are
    # materialized: importing every deferred adapter to read its hooks cost each cold start ~0.5 s.
    entries = None
    if registry is not None:
        from gateway.platform_activation import activation_predicate
        entries, unresolved = registry.configured_load(activation_predicate(
            yaml_cfg=yaml_cfg, platform_names=platforms_data, home=home, registry=registry))
        if unresolved:  # a configured platform that did not load has not had its settings deleted
            from gateway.platforms._shared import cancel_yaml_env_refresh
            cancel_yaml_env_refresh()
    targets = shared_loop_targets(registry, None if entries is None else [e for e in entries if e.source == "plugin"])
    # "Authored" is config.yaml only: a scratch merge leaves out the legacy gateway.json extra
    # already in ``platforms_data``, which stays the base layer every config.yaml key overrides.
    authored = snapshot_authored_extra(merge_platform_sections(yaml_cfg, gateway_section, {}, also=moved))
    from hermes_cli import managed_scope
    managed_extra = _apply_managed_extra(authored, managed_scope.apply_managed_overlay({}), platforms_data)
    warned: set = set()  # one warning per conflicting (platform, key) across both copy sites
    bridge_platform_shared_keys(
        yaml_cfg, gateway_platforms, gw_data, platforms_data, targets, warned=warned, authored=authored)
    apply_plugin_yaml_hooks(yaml_cfg, gateway_platforms, platforms_data, registry,
                            warned=warned, authored=authored, managed_extra=managed_extra, entries=entries)
    bridge_core_env_settings(yaml_cfg, platforms_data)


@dataclass(frozen=True)
class _UnregisteredPlatform:
    """A bridge target for a platform no plugin registers here yet (one that left core, read before its plugin
    loads): ``bridge_platform_shared_keys`` reads only its ``value``."""
    value: str


def platform_blocks(home: Path, *, also: frozenset = frozenset()) -> dict[str, dict]:
    """Every saved platform block of *home* keyed by platform (``gateway.config.platform_value``), as
    ``GatewayConfig.from_dict`` receives them: the legacy ``gateway.json`` base layer, then config.yaml's
    top-level gateway keys (:func:`bridge_toplevel_keys`, the defaults a platform's shared keys fall back
    to), its ``gateway.platforms`` / ``platforms`` / ``gateway.<name>`` blocks (:func:`merge_platform_sections`),
    the managed overlay and a top-level ``<name>:`` block bridged into its platform's own slot
    (:func:`bridge_platform_shared_keys`), ``${VAR}`` expanded. ``from_dict`` maps every key through
    ``Platform()``, case-blind and alias-aware, so the LAST key naming a platform in merged order is its block.
    A config.yaml the loader cannot read or merge (a block with ``extra: null``) contributes nothing, as in
    the gateway (:func:`with_yaml_fallback`: gateway.json alone). *also* names platforms whose
    ``gateway.<name>`` shorthand counts while nothing registers them. Read-only: no discovery, no env writes,
    no plugin YAML hooks. THE reader for a saved platform block outside the gateway (cron, left-core migration)."""
    from gateway.config import platform_value

    def gateway_json() -> dict:  # a fresh copy each time: a failed merge may have half-filled the last one
        gw_data = load_legacy_gateway_json(home)
        return gw_data if isinstance(gw_data, dict) else {}

    platforms = with_yaml_fallback(home, lambda: _yaml_platform_blocks(home, frozenset(also), gateway_json()),
                                   lambda: merge_platform_sections({}, None, gateway_json()))
    blocks: dict[str, dict] = {}
    for key, block in platforms.items():
        if (value := platform_value(key)) and isinstance(block, dict):
            blocks[value] = block
    return blocks


def _yaml_platform_blocks(home: Path, also: frozenset, gw_data: dict, *, local_file: bool = False) -> dict:
    """:func:`platform_blocks`' merged map over every layer, in the loader's order (:func:`_load_yaml_layer`);
    raises where it would. *local_file*: as :func:`read_yaml_layers`."""
    return _merge_yaml_platform_blocks(read_yaml_layers(home, local_file=local_file), also, gw_data)


def _merge_yaml_platform_blocks(yaml_cfg: Any, also: frozenset, gw_data: dict) -> dict:
    """:func:`_yaml_platform_blocks` over an already parsed config.yaml document *yaml_cfg*."""
    from gateway.config import platform_value
    from hermes_cli import managed_scope
    yaml_cfg = yaml_cfg if isinstance(yaml_cfg, dict) else {}
    gateway_section = yaml_cfg.get("gateway")
    bridge_toplevel_keys(yaml_cfg, gateway_section, gw_data)
    shorthand = frozenset(k for k in (gateway_section if isinstance(gateway_section, dict) else {})
                          if platform_value(k) in also)
    platforms = merge_platform_sections(yaml_cfg, gateway_section, gw_data, also=shorthand)
    authored = snapshot_authored_extra(merge_platform_sections(yaml_cfg, gateway_section, {}, also=shorthand))
    managed = managed_scope.apply_managed_overlay({})
    # Reconcile cross-shape pins before the root bridge, even before this platform is registered.
    managed["platforms"] = merge_platform_sections(managed, managed.get("gateway"), {}, also=shorthand)
    _apply_managed_extra(authored, managed, platforms)
    # The gateway bridges every platform it loads (``shared_loop_targets``); here: the built-ins, every platform
    # a block names, a bundled plugin platform's top-level block and *also*.
    bundled = Platform._bundled_plugin_platforms()[0]
    named = {platform_value(k) for k in platforms} | {k for k, v in yaml_cfg.items() if isinstance(v, dict) and k in bundled}
    targets: list = list(Platform)
    targets += [_UnregisteredPlatform(v) for v in sorted((named | also) - {t.value for t in targets} - {""})]
    gateway_platforms = gateway_section.get("platforms") if isinstance(gateway_section, dict) else None
    bridge_platform_shared_keys(yaml_cfg, gateway_platforms, gw_data, platforms, targets, authored=authored)
    return platforms


def load_gateway_config_file(gateway_config_file: str):
    """``gateway --config <file>``: a ``GatewayConfig`` from an explicit local YAML file. Refused
    when the config backend has no file tooling (Remote Config: config comes only from the plane)."""
    import hermes_yaml as yaml
    from gateway.config import GatewayConfig
    from hermes_cli.config_backend import require_file_tooling
    require_file_tooling("gateway --config <file>")
    with open(gateway_config_file, encoding="utf-8-sig") as f:
        return GatewayConfig.from_dict(yaml.safe_load(f) or {})
