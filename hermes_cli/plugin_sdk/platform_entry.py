"""Turn an SDK platform declaration into the fields of the gateway's ``PlatformEntry``."""

import logging
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from gateway.platform_adapter import AdapterFactory, PlatformSettings, PolicyEnv, Receipt, platform_settings
from hermes_cli.plugin_host_wire import restore
from hermes_cli.plugins_manifest import require_declared_env
from hermes_sdk.platform import PlatformDashboard, PlatformTraits, SendPolicy

if TYPE_CHECKING:
    from gateway.config import PlatformConfig
    from gateway.platform_adapter import Outbound, PlatformAdapter
    from gateway.platforms.plugin_webhook import WebhookEndpoint
    from hermes_cli.plugins_manifest import PluginManifest

logger = logging.getLogger("hermes_cli.plugins")


def required_env_names(manifest: "PluginManifest", declared: Sequence[str]) -> list[str]:
    """``PlatformEntry.required_env``: the names the platform declares, each also declared in the manifest. The
    manifest's ``requires_env`` is never copied: it covers the whole plugin, so a name may be a tool's key."""
    for name in declared:
        require_declared_env(manifest, name)
    return list(declared)


_WEBHOOK_RULE = ("platform webhooks are accepted only from plugins bundled with Hermes or installed from the Hermes "
                 "plugin catalog at tier verified or official")


def webhook_refusal(manifest: "PluginManifest", traits: object, owner_home: Path) -> str:
    """Why this plugin may not declare ``PlatformTraits.webhook``, or "" when it may or does not. The install
    record is the owning profile's, whichever profile is active."""
    from hermes_cli.plugins_cmd_catalog import login_backend_provenance_error
    from hermes_cli.plugins_loader import _plugin_home_scope

    if restore(traits, PlatformTraits).webhook is None:
        return ""
    with _plugin_home_scope(owner_home):
        return login_backend_provenance_error(manifest, rule=_WEBHOOK_RULE)


def _webhook(traits: PlatformTraits, binds: Callable[[Any], bool] | None,
             ) -> Callable[["PlatformConfig"], "WebhookEndpoint | None"] | None:
    """``AdapterFactory.webhook``: where to listen, or ``None`` while the settings open no port."""
    spec, listen_port = traits.webhook, traits.listen_port
    if spec is None or listen_port is None:
        return None

    def endpoint(config: "PlatformConfig") -> "WebhookEndpoint | None":
        from gateway.platforms.plugin_webhook import webhook_endpoint

        extra = config.extra or {}
        return webhook_endpoint(spec, listen_port, extra) if binds is None or binds(extra) else None

    return endpoint


def _seed(home_env: str, read: Callable[[], Mapping[str, object]] | None) -> dict[str, object] | None:
    """``PlatformEntry.env_enablement_fn``: the plugin's own values, then the home chat named by the environment."""
    from gateway.config import _getenv_str

    seed = dict(read() or {}) if read is not None else {}
    if home_env and (chat_id := _getenv_str(home_env).strip()):
        seed["home_channel"] = {
            "chat_id": chat_id,
            "name": _getenv_str(f"{home_env}_NAME", "Home"),
            "thread_id": _getenv_str(f"{home_env}_THREAD_ID") or None,
        }
    return seed or None


def _standalone(send: Callable[..., Any], opus_voice: bool) -> Callable[..., Any]:
    from gateway.platforms.plugin_send import StandaloneSender

    async def deliver(message: "Outbound", settings: PlatformSettings) -> Receipt:
        receipt = restore(await send(message, settings), Receipt)
        if not isinstance(receipt, Receipt):
            raise TypeError("standalone_send must return a Receipt")
        return receipt

    return StandaloneSender(deliver, opus_voice=opus_voice)


def _target(parse: Callable[[str], object], ref: str) -> object:
    parsed = parse(ref)
    return tuple(parsed) if isinstance(parsed, list) else parsed  # a pair that crossed the plugin host


def _config_connected(check: Callable[..., bool], platform: str) -> Callable[["PlatformConfig"], bool]:
    """``PlatformEntry.config_connected_fn``. Core calls it for every platform at once, without a guard."""
    def connected(config: "PlatformConfig") -> bool:
        try:
            return check(platform_settings(config)) is True
        except Exception:  # health: allow BLE001 -- plugin code; the other platforms must still be listed
            logger.warning("config_connected for %s raised; treating it as not connected", platform, exc_info=True)
            return False

    return connected


def _dashboard_fields(dashboard: PlatformDashboard | None) -> dict[str, Any]:
    if dashboard is None:
        return {}
    return {"dashboard_label": dashboard.label, "dashboard_description": dashboard.description,
            "docs_url": dashboard.docs_url, "dashboard_env_vars": tuple(dashboard.env_vars)}


def _send_fields(label: str, send: Callable[..., Any], policy: SendPolicy | None, opus_voice: bool) -> dict[str, Any]:
    from gateway.platforms.send_targets import StandaloneSendPolicy

    fields: dict[str, Any] = {"standalone_sender_fn": _standalone(send, opus_voice)}
    if policy is not None:
        fields["standalone_max_message_length"] = policy.max_length
        fields["standalone_send"] = StandaloneSendPolicy(
            label=label, media=policy.media, all_sends=policy.all_sends, captionable=policy.captionable,
            sends_while_disabled=policy.while_disabled, forward_force_document=True, text_direct=policy.text_direct,
        )
    return fields


def _trait_fields(traits: PlatformTraits) -> tuple[dict[str, Any], dict[str, object]]:
    """The declared traits as ``PlatformEntry`` fields and as the attributes core reads from an adapter."""
    entry: dict[str, Any] = {
        "max_message_length": traits.max_message_length,
        "display_tier": traits.display_tier,
        "platform_hint": traits.platform_hint,
        "pii_safe": traits.pii_safe,
        "thread_reply_anchor": traits.thread_reply_anchor,
        "opus_voice": traits.opus_voice,
        "listen_port": tuple(traits.listen_port or ()),
    }
    if traits.emoji:
        entry["emoji"] = traits.emoji
    adapter: dict[str, object] = {
        "splits_long_messages": traits.splits_long_messages,
        "SUPPORTS_MESSAGE_EDITING": traits.supports_message_editing,
        "typed_command_prefix": traits.command_prefix,
        "supports_code_blocks": traits.supports_code_blocks,
        "serial_receive_loop": traits.serial_receive_loop,
        "serves_profile_prefix": traits.serves_profile_prefix or traits.webhook is not None,
        "opus_voice": traits.opus_voice,
    }
    if traits.max_message_length:
        adapter["MAX_MESSAGE_LENGTH"] = traits.max_message_length
    return entry, adapter


def platform_entry(
    name: str, label: str, create: Callable[[PlatformSettings], "PlatformAdapter"], *, cards: bool,
    access_policy: bool, streaming_voice: bool, limits_chats: bool, callbacks: Mapping[str, Callable[..., Any]],
    env: Mapping[str, str], allowlist_suppresses_pairing: bool, send_policy: object, traits: Any,
    install_hint: str, dashboard: object, env_value_rules: Mapping[str, Sequence[Any]],
    env_enable_credentials: Sequence[str], shared_env_prefixes: Sequence[str], policy_matching: Mapping[str, bool],
) -> tuple[AdapterFactory, dict[str, Any]]:
    """The adapter factory and the remaining entry fields. ``callbacks`` holds only what the plugin declared;
    in ``plugins.isolation: host`` each one runs beside the plugin, the records arrive as mappings and the tuples
    as lists."""
    from gateway.platforms.plugin import allow_all_env, credential_digest

    traits = restore(traits, PlatformTraits)
    fields, attributes = _trait_fields(traits)
    fields.update(
        allowed_users_env=env["allowed_users_env"], allow_all_env=env["allow_all_env"],
        allow_bots_env=env["allow_bots_env"], group_allowed_chats_env=env["group_allowed_chats_env"],
        cron_deliver_env_var=env["home_channel_env"], allowlist_suppresses_pairing=allowlist_suppresses_pairing,
        install_hint=install_hint, env_value_rules={key: tuple(rule) for key, rule in env_value_rules.items()},
        env_enable_credentials=tuple(env_enable_credentials), shared_env_prefixes=tuple(shared_env_prefixes),
        **_dashboard_fields(restore(dashboard, PlatformDashboard)),
    )
    policy_env = PolicyEnv()
    if access_policy:
        fields["allow_all_env"] = env["allow_all_env"] or allow_all_env(name)
        fields["own_policy_env"] = (env["dm_policy_env"], env["group_policy_env"])
        policy_env = PolicyEnv(*fields["own_policy_env"], env["allowed_users_env"], env["group_allowed_chats_env"],
                               fields["allow_all_env"], **policy_matching)
    if (configured := callbacks.get("configured")) is not None:
        fields["is_connected"] = lambda config: configured(platform_settings(config)) is True
        fields["is_connected_reads_config"] = True
    seed = callbacks.get("seed")
    if seed is not None or env["home_channel_env"]:
        fields["env_enablement_fn"] = lambda: _seed(env["home_channel_env"], seed)
    if (send := callbacks.get("standalone_send")) is not None:
        fields.update(_send_fields(label, send, restore(send_policy, SendPolicy), fields["opus_voice"]))
    if (parse := callbacks.get("parse_target")) is not None:
        fields["parse_target_ref_fn"] = lambda ref: _target(parse, ref)
    if (syntax := callbacks.get("target_ref_syntax")) is not None:
        fields["target_ref_syntax_fn"] = lambda ref: _target(syntax, ref)
    if (binds := callbacks.get("binds_port")) is not None:
        fields["binds_port_fn"] = lambda extra: binds(PlatformSettings(extra=extra)) is True
    if (connected := callbacks.get("config_connected")) is not None:
        fields["config_connected_fn"] = _config_connected(connected, name)
    if (setup := callbacks.get("setup")) is not None:
        from hermes_cli.plugin_sdk.cli import run_setup

        fields["setup_fn"] = lambda: run_setup(setup)
    digest = None
    if (credential := callbacks.get("credential")) is not None:
        def digest(config: "PlatformConfig") -> str | None:
            return credential_digest(name, credential(platform_settings(config)))

    factory = AdapterFactory(
        name, lambda config: create(platform_settings(config)), cards, access_policy, streaming_voice,
        policy_env, attributes, digest, _webhook(traits, fields.get("binds_port_fn")), limits_chats,
    )
    return factory, fields
