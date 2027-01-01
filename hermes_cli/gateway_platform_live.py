"""Tell the running gateway that a profile's platform configuration changed, so it starts, restarts or
stops that profile's adapters now (``reconcile-platforms`` control verb) instead of at a restart.

Shared by the dashboard/Desktop messaging save (``web_routers/messaging.py``) and ``hermes config set``.
The gateway that serves a profile is the live multiplexing gateway serving it (whichever profile
hosts it), else the profile's own gateway. ``None`` = no gateway answered, or one predating the verb.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def reconcile_running_gateway_platforms(profile_name: str, home: str | Path, *,
                                        timeout: float = 15.0,
                                        actor_subject: Optional[str] = None,
                                        credential: Optional[str] = None) -> Optional[dict]:
    """``reconcile-platforms`` answer of the gateway serving ``profile_name`` (whose home is ``home``,
    a ``str`` or ``Path``, ``~`` and environment variables expanded and made absolute); ``None`` when
    no gateway answered. ``timeout`` is the per-operation socket timeout. Published for plugins.
    ``actor_subject``: the dashboard login forwarded for the gateway owner gate (Req 17); None keeps
    the control-socket peer path (CLI callers). ``credential``: the login's access token the gateway
    re-verifies before signing the forward token (Req 21b); never logged."""
    from hermes_constants import _expand_hermes_home
    resolved_home = _expand_hermes_home(str(home)).resolve()
    return _ask_serving_gateway(profile_name, resolved_home, "reconcile-platforms", {}, timeout,
                                actor_subject=actor_subject, credential=credential)


def reconcile_running_plugin_platforms(profile_name: str, home: str | Path, plugin_key: str, *,
                                       timeout: float = 15.0,
                                       actor_subject: Optional[str] = None,
                                       credential: Optional[str] = None) -> Optional[dict]:
    """Like :func:`reconcile_running_gateway_platforms`, for the platforms the plugin ``plugin_key``
    registers and no other. Its own verb: a gateway predating it answers nothing instead of reconciling
    the whole profile."""
    from hermes_constants import _expand_hermes_home
    resolved_home = _expand_hermes_home(str(home)).resolve()
    return _ask_serving_gateway(profile_name, resolved_home, "reconcile-plugin-platforms",
                                {"plugin": plugin_key}, timeout, actor_subject=actor_subject,
                                credential=credential)


def serving_gateway_home(profile_name: str, resolved_home: Path) -> Path:
    """The home whose control socket answers for ``profile_name``; no proof that a gateway runs there."""
    from gateway.host_attach import host_gateway_serving, launched_by_other_tenant
    from hermes_cli.gateway import named_profile_served_by_running_multiplexer
    from hermes_constants import get_default_hermes_root
    try:
        host = host_gateway_serving(profile_name)
    except Exception:
        logger.debug("Host gateway probe failed for %r", profile_name, exc_info=True)
        host = None
    if host is not None and getattr(host, "home", None) and not launched_by_other_tenant(host.home, resolved_home):
        return Path(host.home)
    if profile_name != "default" and named_profile_served_by_running_multiplexer(profile_name):
        return get_default_hermes_root()
    return resolved_home


def _ask_serving_gateway(profile_name: str, resolved_home: Path, verb: str, params: dict,
                         timeout: float, *, actor_subject: Optional[str] = None,
                         credential: Optional[str] = None) -> Optional[dict]:
    from gateway.control_socket import query_gateway_control
    gateway_home = serving_gateway_home(profile_name, resolved_home)
    request_params = {"home": str(resolved_home), **params}
    if actor_subject is None:
        return query_gateway_control(gateway_home, verb, params=request_params, timeout=timeout)
    from gateway.control_socket import query_gateway_control_response, signed_forward_params
    from gateway.toolset_access import OwnerRequired, is_owner_refusal
    request_params = signed_forward_params(gateway_home, request_params, actor_subject, credential,
                                           timeout=timeout)
    answer, _reached, error = query_gateway_control_response(
        gateway_home, verb, params=request_params, timeout=timeout)
    if is_owner_refusal(error):
        raise OwnerRequired("owner-only action")
    return answer


def set_config_value_live(key: str, value: str, force: bool = False) -> None:
    """``hermes config set``: write the value, then print what a running gateway did with it, if anything."""
    from hermes_cli.config import set_config_value
    set_config_value(key, value, force)
    note = config_set_live_note(key)
    if note:
        print(note)


def config_set_live_note(key: str) -> Optional[str]:
    """After ``hermes config set <key>``: nudge the running gateway only when the key can change a
    platform (a platform's env setting such as a bot token, or a ``platforms.*`` / ``gateway.*`` path)
    and describe only what it did. Any other key (``model``, ``terminal.backend``) never contacts a
    gateway. None when nothing ran or changed, so no hint is printed that is not true."""
    if not _can_change_a_platform(key):
        return None
    from hermes_cli.gateway import _current_profile_name
    from hermes_constants import get_hermes_home
    answer = reconcile_running_gateway_platforms(_current_profile_name() or "default", get_hermes_home())
    if answer is None:
        return None
    # What the gateway's plugin recovery said for this profile (installed, or why not and the command
    # that installs it), now instead of at the next turn someone sees.
    from hermes_cli.left_core_migration import claim_kept_notices
    lines = [f"  {notice}" for notice in claim_kept_notices()]
    if answer.get("reason") == "config_unreadable":
        lines.append(f"  ⚠ Running gateway did not apply it: {answer.get('error')}")
    elif answer.get("pending"):
        lines.append(_pending_note(answer))
    elif answer.get("changed"):
        lines.append(_live_note(answer))
    elif not lines:
        lines.append(_unserved_note(key, answer, get_hermes_home()))
    return "\n".join(line for line in lines if line) or None


def _unserved_note(key: str, answer: dict, home: Path) -> str:
    """The key belongs to a platform that left core whose plugin this profile lacks, and the gateway
    neither serves it nor installed it now: say so and how it arrives, instead of a bare "✓ Set"."""
    from hermes_cli.left_core_migration import LEFT_CORE, platform_install_hint, plugin_present
    from hermes_cli.profile_channels import declared_channel_env_keys, platform_env_prefixes
    name = key.upper()
    owner = declared_channel_env_keys().get(name)
    feature = next((f for f in LEFT_CORE if f.platform and (f.platform == owner or name.startswith(
        platform_env_prefixes(f.platform)))), None)
    if feature is None or feature.platform in (answer.get("platforms") or {}) or plugin_present(feature.plugin, home):
        return ""
    return f"  Running gateway does not serve {feature.label} yet{platform_install_hint(feature.platform)}."


def _can_change_a_platform(key: str) -> bool:
    """A ``platforms.*`` / ``gateway.*`` path, or an env setting a messaging platform owns: declared
    outright by an adapter, or under a platform's env prefixes (what a platform's build print reads)."""
    if "." in key:
        return key.split(".", 1)[0] in {"platforms", "gateway"}
    from hermes_cli.config_env_routing import is_env_setting_key
    if not is_env_setting_key(key):
        return False
    from hermes_cli.profile_channels import declared_channel_env_keys, platform_env_prefixes, platform_ids
    name = key.upper()
    return name in declared_channel_env_keys() or any(
        name.startswith(prefix) for pid in platform_ids() for prefix in platform_env_prefixes(pid))


def _pending_note(answer: dict) -> str:
    """The gateway's verb window closed before its apply finished: say what it is still doing."""
    if answer.get("installing"):
        return ("  Running gateway is installing the plugin this platform needs; it starts the platform when "
                "the install finishes (`hermes logs` shows the outcome)")
    parts = [f"{verb} {', '.join(names)}" for verb, names in (
        ("starting", answer.get("starting")), ("restarting", answer.get("restarting")),
        ("stopping", answer.get("stopping"))) if names]
    if not parts:
        return "  Running gateway is still applying it; `hermes logs` shows the outcome"
    still = "still connecting" if parts[0].startswith("starting") and len(parts) == 1 else "still in progress"
    return f"  Running gateway is {'; '.join(parts)} ({still})"


def _live_note(answer: dict) -> str:
    """One truthful line per outcome from the gateway's own verdict: what it now serves, then (separately)
    what it tried and could not bring up, with its reason when it gave one."""
    states, reasons = answer.get("platforms") or {}, answer.get("reasons") or {}
    down = [p for p in (*(answer.get("started") or ()), *(answer.get("restarted") or ()))
            if states.get(p) == "unavailable"]
    parts = [f"{verb} {', '.join(applied)}" for verb, names in (
        ("started", answer.get("started")), ("restarted", answer.get("restarted")),
        ("stopped", answer.get("stopped"))) if (applied := [p for p in names or () if p not in down])]
    lines = [f"  Running gateway applied it now: {'; '.join(parts)}"] if parts else []
    lines += [f"  ⚠ Running gateway could not start {p}: {reasons.get(p) or 'see `hermes logs`'}" for p in down]
    return "\n".join(lines)
