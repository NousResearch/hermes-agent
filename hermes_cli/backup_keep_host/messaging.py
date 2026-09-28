"""Merge host dotenv assignments and detect which messaging platforms to switch off."""
from __future__ import annotations

import copy
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Optional

from gateway.config import Platform, platform_value
from gateway.config_env import _enable_credential_names
from hermes_cli.config import (
    _ENV_REF_RE,
    DEFAULT_CONFIG,
    _env_ref_var_name,
    _known_top_level_keys,
)
from hermes_cli.config_env_refs import split_env_ref_default
from hermes_cli.dotenv_parser import parse_dotenv_text, resolve_dotenv_assignments
from hermes_cli.env_loader import dotenv_text_for_load
from hermes_cli.profile_channels import (
    _left_core_platforms,
    _registry_entries,
    platform_ids,
)
from utils import is_truthy_value

# .env names the host provisions: the Nous sign-in and portal endpoints, the Tool Gateway, Hermes'
# own deployment switches, and the container's generated API server key (docker/stage2-hook.sh).
_HOST_ENV_PREFIXES = ("NOUS_", "HERMES_", "TOOL_GATEWAY_")
_HOST_ENV_NAMES = frozenset({"API_SERVER_KEY"})

# Inbound HTTP endpoints, not bots: two agents can serve them at once, and the API server is the host's.
_NOT_BOTS = frozenset({"api_server", "webhook", "msgraph_webhook", "local"})


def host_env_key(name: str) -> bool:
    return name in _HOST_ENV_NAMES or name.startswith(_HOST_ENV_PREFIXES)


def _env_name(line: str) -> str:
    # The host merge operates on physical lines, not complete dotenv documents.
    body = line.strip()
    if not body or body.startswith("#") or "=" not in body:
        return ""
    return body.removeprefix("export ").split("=", 1)[0].strip()


def _host_lines(text: str) -> list[str]:
    """Every host-owned assignment, in order: .env loading takes the last, so all of them count."""
    return [line for line in text.splitlines() if host_env_key(_env_name(line))]


def merge_env(archive_text: str, host_text: str) -> str:
    """The archive's .env with every host-owned name set to the destination's line (in place),
    dropped when the destination lacks it, and the destination's other host-owned lines appended.
    The archive's text unchanged when both already agree on the host-owned lines (an undo)."""
    archive = archive_text.removeprefix("\ufeff")
    host_lines = _host_lines(host_text.removeprefix("\ufeff"))
    if _host_lines(archive) == host_lines:
        return archive_text
    host = {_env_name(line): line for line in host_lines}
    out = []
    for line in archive.splitlines():
        name = _env_name(line)
        if host_env_key(name):
            if name in host:
                out.append(host.pop(name))
        else:
            out.append(line)
    return "\n".join(out + list(host.values())) + "\n"


def _bot_platforms() -> dict[str, tuple[str, tuple[str, ...]]]:
    """``{platform_id: (card name, env names that turn it on)}`` for every messaging bot."""
    entries = {entry.name: entry for entry in _registry_entries()}
    left = {feature.platform: feature for feature in _left_core_platforms()}
    bots = {}
    for pid in platform_ids():
        if pid in _NOT_BOTS:
            continue
        entry, names = entries.get(pid), set(getattr(left.get(pid), "enable_env", ()))
        names.update(getattr(entry, "required_env", None) or ())
        try:
            names.update(_enable_credential_names(Platform(pid)))
        except ValueError:
            pass  # a platform that left core and whose plugin is absent: its LEFT_CORE row names it
        label = (entry and (entry.dashboard_label or entry.label)) or getattr(left.get(pid), "label", "") or pid.title()
        bots[pid] = (label, tuple(sorted(names)))
    return bots


def _env_on(values: Mapping[str, str | None]) -> set[str]:
    """Names set to a value (an ``*_ENABLED`` switch only when it is truthy)."""
    on = set()
    for name, value in values.items():
        if value and (not name.endswith("_ENABLED") or is_truthy_value(value)):
            on.add(name)
    return on


def _platform_blocks(cfg: dict[str, Any], pid: str) -> list[dict[str, Any]]:
    """Every block the gateway reads ``enabled`` from for ``pid`` (gateway/config_loader.py)."""
    gateway = cfg["gateway"] if isinstance(cfg.get("gateway"), dict) else {}
    holders = (cfg.get("platforms"), cfg, gateway, gateway.get("platforms"))
    return [h[pid] for h in holders if isinstance(h, dict) and isinstance(h.get(pid), dict)]


def _declared_platforms(cfg: dict[str, Any], legacy: Optional[dict[str, Any]]) -> set[str]:
    # Profile-only plugins aren't registered in the importing home. Trust explicit platform
    # namespaces, not arbitrary top-level sections like cron, without running imported code. An id
    # that names a Hermes config section is never one: its shorthand block is that section.
    ids = set(legacy or {})
    for section in (cfg, cfg.get("gateway")):
        if isinstance(section, dict) and isinstance(section.get("platforms"), dict):
            ids.update(pid for pid in section["platforms"] if isinstance(pid, str))
    gateway_keys = DEFAULT_CONFIG["gateway"] if isinstance(DEFAULT_CONFIG.get("gateway"), dict) else {}
    # The gateway reads these keys case-blind (``platform_value``): ``API_SERVER`` is the inbound endpoint.
    sections = _known_top_level_keys() | set(gateway_keys)
    return {pid for pid in ids if pid not in sections and platform_value(pid) not in _NOT_BOTS}


def _legacy_flags(raw: bytes) -> dict[str, Any]:
    """The gateway.json base layer, before any config.yaml switches override it."""
    try:
        data = json.loads(raw.decode("utf-8-sig"))
    except ValueError:
        return {}  # The gateway ignores malformed legacy files.
    platforms = data.get("platforms") if isinstance(data, dict) else None
    if not isinstance(platforms, dict):
        return {}
    return {pid: block["enabled"] for pid, block in platforms.items()
            if isinstance(block, dict) and "enabled" in block}


def messaging_off(cfg: dict[str, Any], env_text: str | bytes,
                  bots: Optional[dict[str, tuple[str, tuple[str, ...]]]] = None, *,
                  legacy: Optional[dict[str, Any]] = None) -> tuple[dict[str, Any], list[str]]:
    """``cfg`` with every messaging bot it would run switched off, and the names switched off.

    A bot runs when a block sets ``enabled: true``, or when none sets ``enabled`` and ``env_text``
    holds its token (the gateway enables it from env). Off is ``platforms.<id>.enabled: false``, the
    switch the Messaging page writes, and no ``enabled`` in any other block: a later block wins in the
    gateway's merge, so a ``false`` left there would outvote the page's switch. Tokens and every other
    setting are left as they are."""
    bots = _bot_platforms() if bots is None else bots
    raw = env_text.encode("utf-8") if isinstance(env_text, str) else env_text
    assignments = parse_dotenv_text(dotenv_text_for_load(raw))
    # Only interpret switch values, and never against the importing process's environment.
    values = resolve_dotenv_assignments(assignments, lookup_env={})

    def expand_ref(match):
        name = _env_ref_var_name(match[1])
        value = values.get(name) if name else None
        default = split_env_ref_default(match[1])[1]
        if default is not None:
            return value or default
        return match[0] if value is None else value

    def enabled(flag: Any) -> bool:
        return is_truthy_value(_ENV_REF_RE.sub(expand_ref, flag) if isinstance(flag, str) else flag)

    out, env, off = copy.deepcopy(cfg), _env_on(values), []
    extra = _declared_platforms(cfg, legacy) - bots.keys()
    for pid in [*bots, *sorted(extra)]:
        label, names = bots.get(pid, (pid, ()))
        blocks = _platform_blocks(out, pid)
        flags = [block["enabled"] for block in blocks if "enabled" in block]
        # gateway.json is the base layer: its ``true`` turns a bot on, but only a config.yaml
        # ``false`` is explicit to the gateway, so an env token still enables over a legacy ``false``.
        legacy_on = bool(legacy) and is_truthy_value(legacy.get(pid))
        if not (any(enabled(flag) for flag in flags)
                or (not flags and (legacy_on or env.intersection(names)))):
            continue
        for block in blocks:
            block.pop("enabled", None)
        if not isinstance(out.get("platforms"), dict):
            out["platforms"] = {}
        if not isinstance(out["platforms"].get(pid), dict):
            out["platforms"][pid] = {}
        out["platforms"][pid]["enabled"] = False
        off.append(label)
    return out, off


@dataclass(frozen=True)
class _EnvWrite:
    previous: bytes
    data: bytes
    merged: bool


def _merged_env_write(raw: bytes, previous: bytes) -> _EnvWrite:
    archive = raw.decode("utf-8")
    merged = merge_env(archive, previous.decode("utf-8"))
    # Unchanged archives are binary copies. A merge used the native text writer.
    data = raw if merged == archive else merged.replace("\n", os.linesep).encode("utf-8")
    return _EnvWrite(previous, data, merged != archive)
