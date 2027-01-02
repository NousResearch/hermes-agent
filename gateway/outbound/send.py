"""Send Message Tool -- cross-channel messaging via platform APIs; works in both CLI and
gateway contexts."""

import asyncio
import contextlib
import json
import logging
import os
import re
from pathlib import Path
from typing import cast


logger = logging.getLogger(__name__)

from gateway import platform_registry as _registry
from gateway.config_env import seeded_platform_config
from gateway.early_attach import still_connecting
from gateway.outbound.targets import (
    _HOME_CHANNEL_ENV_OVERRIDES, resolve_send_target, unknown_platform_error,
)
from gateway.outbound.senders import (
    _AUDIO_EXTS, _DEFAULT_CAPTION_LIMIT, _IMAGE_EXTS, _NO_DELIVERABLE, _VIDEO_EXTS, _VOICE_EXTS,
    SharedBotTargetRefused, _adapter_media_method, _error, _live_adapter, _media_caption_split,
    _optional_sender_kwargs, _plugin_standalone_sender, _registry_standalone_send, _resolve_slack_user_target,
    _sanitize_error_text, _send_matrix_via_adapter)
from gateway.platform_adapter import AdapterFactory
from gateway.platforms._shared import PARTIAL, is_peer_wait
from gateway.platforms.docker_media_paths import stage_docker_media
from gateway.platforms.plugin import PluginAdapter
from gateway.platforms.plugin_send import StandaloneSender
from tools.context import run_async
from tools.registry import tool_error
from hermes_cli.profile_env import load_env_file

# A bare Slack user id (session metadata / home-channel config) is opened as a DM; same shape the
# slack plugin's target parser turns into ``user:U...``.
_SLACK_USER_ID_RE = re.compile(r"^\s*(U[A-Z0-9]{8,})\s*$")

# NOTE: ``send_message`` is intentionally NOT registered as an agent-callable model tool
# (the agent must not fire cross-platform messages on its own); cron delivery, the
# ``hermes send`` CLI, the kanban notifier and the opt-in MCP server import the helpers.


def prepare_send_message_platforms() -> None:
    """Load enabled standalone plugins before tool schemas/cache keys are built."""
    from hermes_cli.plugins import discover_plugins
    discover_plugins()


def send_message_tool(args, **kw):
    """Handle cross-channel send_message tool calls."""
    action = args.get("action", "send")
    if action != "send":
        return tool_error(f"Unknown action '{action}': send_message only sends. "
                          "List targets with `hermes send --list`.")
    return _handle_send(args)


def _resolve_tool_target(target: str, *, pass_unresolved_references: bool = False):
    """``(platform_name, chat_id, thread_id, error)``; ``chat_id`` is None when no ref was given
    (caller falls back to the home channel)."""
    platform_name, _, target_ref = target.partition(":")
    platform_name, target_ref = platform_name.strip().lower(), target_ref.strip() or None
    prepare_send_message_platforms()
    if not target_ref:
        return platform_name, None, None, None
    return platform_name, *resolve_send_target(platform_name, target_ref,
                                               pass_unresolved_references=pass_unresolved_references)


_TOKEN_UNSET = object()


def _authorize_relay_target(platform_name: str, chat_id, thread_id=None, *,
                            native_token=_TOKEN_UNSET) -> str | None:
    """Relay egress-authorization guard (P5a); None when the send may proceed.

    Thin delegate to ``gateway.relay.egress`` so the tool keeps working in
    environments where the gateway package can't be imported.

    THE TWO FAILURES ARE NOT THE SAME, and conflating them disabled the
    boundary. A missing gateway module means there is no relay egress to
    authorize, so proceeding is correct. A fault INSIDE the guard means
    authorization did not happen — and returning None there means "authorized",
    so a single runtime bug in the guard silently switched the whole P5(a)
    boundary off. Review found this by making the guard raise and watching the
    send go through.

    So: the import is tolerated, the CALL is not. A guard that cannot answer
    refuses, which is the only safe polarity for an authorization check.
    """
    try:
        from gateway.relay.egress import authorize_relay_target
    except ImportError as exc:
        # ABSENCE ONLY, and absence means the gateway relay module ITSELF is
        # missing — `exc.name` says which module was not found. An ImportError
        # naming a NESTED dependency is a broken installation, i.e. a fault,
        # and returning None here means "authorized". Review probed exactly
        # that (`ImportError.name = "gateway.relay.dependency"`) and got an
        # authorized verdict, so `except ImportError` alone was still fail-open.
        # ABSENCE has one shape and it is checkable: a genuinely missing module
        # raises ModuleNotFoundError with `.name` set to the module that was not
        # found (verified: `import gateway.relay.x` -> ModuleNotFoundError,
        # name="gateway.relay.x"). So a plain ImportError, or a nameless one, is
        # an unattributable FAULT — never proof that there is no relay here.
        # I previously admitted the nameless case to protect the CLI/cron path;
        # that reasoning was wrong, because that path does not produce one.
        if not isinstance(exc, ModuleNotFoundError) or (
            exc.name != "gateway.relay.egress" and not "gateway.relay.egress".startswith(f"{exc.name}.")
        ):
            logger.exception(
                "relay egress module failed to import for %s — refusing the send",
                platform_name,
            )
            return (
                f"Refusing to send to relay target '{platform_name}': the egress "
                "authorization module could not be loaded, so this destination "
                "could not be verified."
            )
        logger.debug("relay target authorization unavailable", exc_info=True)
        return None
    except Exception:
        logger.exception(
            "relay egress module failed to import for %s — refusing the send",
            platform_name,
        )
        return (
            f"Refusing to send to relay target '{platform_name}': the egress "
            "authorization module could not be loaded, so this destination "
            "could not be verified."
        )

    try:
        # ONE SNAPSHOT. `native_token` is the token from the SAME pconfig the
        # dispatch below will actually send with. Letting the guard reload
        # config independently allowed a transition where authorization saw a
        # connector-only setup (exemption granted) while dispatch still held a
        # native token and sent the unattested handle itself.
        if native_token is _TOKEN_UNSET:
            # A caller that forgets the snapshot must NOT silently look like
            # "no native token", which would grant the @handle exemption.
            return authorize_relay_target(platform_name, chat_id, thread_id)
        return authorize_relay_target(
            platform_name, chat_id, thread_id, native_token=native_token
        )
    except Exception:
        logger.exception(
            "relay target authorization FAILED for %s — refusing the send",
            platform_name,
        )
        return (
            f"Refusing to send to relay target '{platform_name}': the egress "
            "authorization check failed, so this destination could not be "
            "verified. This is a bug — the send was blocked rather than "
            "allowed through unchecked."
        )


def _reconcile_media_receipt(result, total, dropped, preserve_result=False):
    """Keep native receipt counts honest after generic path filtering, without touching handlers."""
    if preserve_result or not total or not isinstance(result, dict):
        return result
    ids = result.get("message_ids") or result.get("delivered_message_ids") or (
        [result["message_id"]] if result.get("message_id") else [])
    delivered = result.get("delivered_media", total - len(dropped) if result.get("media_delivered") else 0)
    error = result.get("error")
    if dropped:
        error = error or "Not all requested media were accepted for delivery"
    return {**result, "success": not bool(error), "message_id": ids[-1] if ids else None,
            "message_ids": list(ids), "total_media": total, "delivered_media": delivered,
            "failed_media": total - delivered, "media_delivered": bool(delivered),
            "partial_failure": bool(error and ids), **({"error": error} if error else {})}


def _native_media_receipts(entry):
    policy = getattr(entry, "standalone_send", None)
    return bool(policy and policy.media_via_adapter and entry.send_message_handler is None)


def _dropped_only_receipt(media, text, dropped, native_receipts):
    if native_receipts and dropped and not media and not text:
        result = _reconcile_media_receipt({"error": _NO_DELIVERABLE}, len(dropped), dropped)
        return {**result, "media_dropped": dropped}
    return None


def _handle_send(args):
    target, message = args.get("target", ""), args.get("message", "")
    if not target or not message:
        return tool_error("Both 'target' and 'message' are required")
    # Lone surrogates reach the outbound body via surrogateescape-decoded argv
    # (`hermes send` MESSAGE) and crash the UTF-8 marshal inside platform SDK
    # request bodies (feishu/lark, #113799). Every send_message caller (model tool
    # call, `hermes send`, dashboard console) enters here, so scrub once before the
    # media extraction, the session mirror and the platform sender see the text.
    # Model output delivered by the gateway/cron is already scrubbed upstream
    # (``agent/turn_finalizer.py::finalize_turn``, ``gateway/run.py``).
    from agent.message_sanitization import _sanitize_surrogates
    message = _sanitize_surrogates(message)
    platform_name, chat_id, thread_id, resolution_error = _resolve_tool_target(target)
    if resolution_error:
        return tool_error(resolution_error)
    from tools.context import is_interrupted
    if is_interrupted():
        return tool_error("Interrupted")
    try:
        from gateway.config import load_gateway_config
        config = load_gateway_config()
    except Exception as e:
        return json.dumps(_error(f"Failed to load gateway config: {e}"))
    platform, pconfig, entry, err = _resolve_platform_config(platform_name, config)
    if err:
        return tool_error(err)
    from gateway.platforms.base import BasePlatformAdapter
    # Capture [[as_document]] before extract_media strips it (images keep original bytes via send_document).
    force_document_attachments = "[[as_document]]" in message
    media_files, cleaned_message = BasePlatformAdapter.extract_media(message)
    requested_media_count = len(media_files)
    native_receipts = _native_media_receipts(entry)
    media_dropped: list = []
    media_files = BasePlatformAdapter.filter_media_delivery_paths(media_files, dropped=media_dropped)
    unpinned: set[str] = set()
    used_home_channel = not chat_id
    if used_home_channel:
        chat_id, home_thread_id, err = _home_chat_id(config, platform, platform_name, pconfig)
        if err:
            return tool_error(err)
        thread_id = thread_id if thread_id is not None else home_thread_id
    early_result = _dropped_only_receipt(media_files, cleaned_message, media_dropped, native_receipts)
    if early_result or (early_result := _maybe_skip_cron_duplicate_send(platform_name, chat_id, thread_id)):
        return json.dumps(early_result)
    # Slack: resolve user targets to DM channel IDs before sending. _parse_target_ref emits internal
    # ``user:U...`` / ``user_name:@handle`` targets; a bare U... id can also arrive from session metadata or
    # the home-channel config. All are opened via conversations.open (fixes #19236).
    if platform_name == "slack" and chat_id:
        chat_id, resolve_err = _slack_dm_chat_id(pconfig, chat_id)
        if resolve_err:
            return json.dumps(resolve_err)
    # POSITION IS LOAD-BEARING — this must stay BELOW Slack user→DM resolution.
    # `_parse_target_ref` emits internal pseudo-ids (`user_name:ben`,
    # `user:U...`) that no provenance can ever contain, because provenances
    # record RESOLVED conversation ids. Authorizing above the resolver compared
    # a handle against a set of `D...` ids and refused every Slack DM — a fix
    # that caused the outage it was meant to prevent. Pinned by
    # test_slack_user_targets_resolve_then_authorize; moving this call back up
    # turns those cases red.
    # thread_id is part of the DESTINATION: on Discord the thread is the literal
    # REST target, so an attested parent must not vouch for an arbitrary thread.
    _relay_denial = _authorize_relay_target(platform_name, chat_id, thread_id,
                                            native_token=getattr(pconfig, "token", None))
    if _relay_denial:
        return tool_error(_relay_denial)

    try:
        # Only custom plugin handlers receive the complete typed request. ``mentions`` is only for platforms
        # whose StandaloneSendPolicy declares it (WhatsApp; the CLI rejects it elsewhere); other platforms'
        # standalone senders don't accept the kwarg.
        handler_args = {"args": args} if entry is not None and entry.send_message_handler is not None else {}
        mentions = args.get("mentions")
        if mentions and entry is not None and entry.standalone_send is not None and entry.standalone_send.mentions:
            handler_args["mentions"] = [mentions] if isinstance(mentions, str) else list(mentions)
        result = run_async(_send_pinned_to_platform(platform, pconfig, chat_id, cleaned_message, thread_id=thread_id,
                                                    media_files=media_files, force_document=force_document_attachments,
                                                    dropped_paths=unpinned, **handler_args))
        media_files = _record_staging_losses(media_files, unpinned, media_dropped)
        # Mirror what the sender confirmed before counting attachments dropped before dispatch.
        mirror_text = cleaned_message.strip() or _describe_media_for_mirror(media_files)
        if isinstance(result, dict) and result.get("success"):
            if used_home_channel:
                result["note"] = f"Sent to {platform_name} home channel (chat_id: {chat_id})"
            _mirror_delivery(result, platform_name, chat_id, mirror_text, thread_id)
            if media_dropped:
                # The text went out but an attachment the caller asked for did not: a script reading
                # ``success`` / exit 0 must not book a delivery that never happened (#115908).
                result["success"] = False
                result["partial_success"] = True
                result["error"] = (f"Delivery incomplete: {len(media_dropped)} requested MEDIA attachment(s) "
                                   "dropped before delivery (see media_dropped)")
        result = _reconcile_media_receipt(result, requested_media_count, media_dropped, preserve_result=not native_receipts)
        if isinstance(result, dict) and media_dropped:
            result["media_dropped"] = media_dropped
        if isinstance(result, dict) and "error" in result:
            result["error"] = _sanitize_error_text(result["error"])
        return json.dumps(result)
    except Exception as e:
        return json.dumps(_error(f"Send failed: {e}"))


def _platform_enum(platform_name):
    """``(Platform, None)`` or ``(None, error)`` for a platform name."""
    from gateway.config import Platform
    try:
        return Platform(platform_name), None
    except (ValueError, KeyError):
        return None, f"Unknown platform: {platform_name}"


def _resolve_platform_config(platform_name, config):
    """``(platform, pconfig, registry_entry, error)``. Plugin platforms must be registered;
    disabled/missing platforms error, unless the plugin's ``StandaloneSendPolicy.sends_while_disabled``
    lets its standalone sender deliver from the credentials it still sees."""
    from gateway.config import Platform
    from gateway.platform_registry import platform_registry
    entry = platform_registry.get(platform_name)
    if entry is None and platform_name not in {member.value for member in Platform}:
        return None, None, None, unknown_platform_error(platform_name)
    platform, err = _platform_enum(platform_name)
    if err:
        return None, None, None, err
    pconfig = config.platforms.get(platform)
    if not pconfig or not pconfig.enabled:
        pconfig = _send_only_pconfig(entry, pconfig)
    if pconfig is None:
        return None, None, None, _not_configured_error(platform_name, platform, entry)
    return platform, pconfig, entry, None


def _send_only_pconfig(entry, pconfig):
    """The disabled/absent platform's own config, enabled, for a plugin whose policy sends while disabled
    and routes every send through its registered standalone sender (``all_sends``), when its
    ``is_connected`` sees credentials (config or the profile's env); else None. The gateway applies no
    environment values to a platform it leaves off, so an entry that reads them there gets them here."""
    import dataclasses
    from gateway.config import PlatformConfig
    policy = getattr(entry, "standalone_send", None)
    if not (policy is not None and policy.sends_while_disabled and policy.all_sends
            and entry.standalone_sender_fn is not None and entry.is_connected is not None):
        return None
    try:
        if entry.is_connected_reads_config:
            candidate = seeded_platform_config(entry, pconfig)
        else:
            candidate = dataclasses.replace(pconfig or PlatformConfig(), enabled=True)
        connected = entry.is_connected(candidate)
    except Exception as exc:  # health: allow BLE001 -- a plugin's credential probe must not escape send's JSON errors
        logger.debug("is_connected for %s raised: %s", entry.name, exc)
        return None
    return candidate if connected else None


def _not_configured_error(platform_name, platform, entry):
    """Name the resolved home and what each credential source held, so the user edits the file this
    process actually read (a hardcoded ``~/.hermes`` does not exist on a Windows or profile home)."""
    from gateway.config import _getenv
    from gateway.config_env import _ENV_ENABLE_CREDENTIALS
    from hermes_constants import get_hermes_home
    from hermes_cli.config_backend import config_exists
    home = get_hermes_home()
    env_names = list(_ENV_ENABLE_CREDENTIALS.get(platform) or (entry.required_env if entry else ()))
    names = "/".join(env_names) or "credentials"
    env_path, config_path = home / ".env", home / "config.yaml"
    dotenv_keys = load_env_file(env_path)
    dotenv_state = (f"{names} present" if any(n in dotenv_keys for n in env_names) else f"no {names}") \
        if env_path.exists() else "missing"
    try:
        from hermes_cli.config_effective import load_user_config_effective
        user_config = load_user_config_effective(config_path) or {}
        block = user_config.get("platforms", {}).get(platform_name)
    except Exception:
        user_config, block = {}, None
    if not config_exists(config_path):
        config_state = "missing"
    elif not isinstance(block, dict):
        config_state = f"no platforms.{platform_name} block"
    elif block.get("enabled") is False:
        config_state = f"platforms.{platform_name}.enabled: false"
    else:
        config_state = f"platforms.{platform_name} has no token"
    env_state = f"{names} set" if any(_getenv(n) for n in env_names) else f"{names} unset"
    msg = (f"Platform '{platform_name}' is not configured. Looked in: {env_path} ({dotenv_state}), "
           f"{config_path} ({config_state}), environment ({env_state}), "
           f"external secret sources ({_secret_sources_state(user_config)}).")
    # The gateway can hold a token only in its own process environment; a fresh CLI cannot see it. A
    # gateway started from the default root (the reporter's shell had HERMES_HOME=<root>/profiles/<p>)
    # never reads this profile's .env at all.
    try:
        from gateway.status import read_runtime_status, runtime_status_pid_is_live
        from hermes_constants import get_default_hermes_root, hermes_home_key
        root = get_default_hermes_root()
        gateways = [(home, read_runtime_status())]
        if hermes_home_key(root) != hermes_home_key(home):
            gateways.append((root, read_runtime_status(root / "gateway_state.json")))
        for gw_home, record in gateways:
            state = ((record or {}).get("platforms") or {}).get(platform_name, {}).get("state")
            if state != "connected" or "present" in dotenv_state or not runtime_status_pid_is_live(record):
                continue
            msg += f" A gateway (pid {record.get('pid')}) running from {gw_home} has {platform_name} connected"
            msg += (f", so its credentials live only in that process's environment; add {names} to {env_path}."
                    if gw_home is home else
                    f"; this shell is scoped to profile home {home} whose .env has no {names}.")
    except Exception:
        pass
    return msg


def _secret_sources_state(user_config):
    """``name: enabled|disabled`` for every registered secret source with a ``secrets.<name>`` section,
    or ``none configured``; names only, never values."""
    try:
        from agent.secret_sources.registry import list_sources
        secrets_cfg = user_config.get("secrets") if isinstance(user_config.get("secrets"), dict) else {}
        states = [f"{s.name}: {'enabled' if s.is_enabled(secrets_cfg[s.name]) else 'disabled'}"
                  for s in list_sources() if isinstance(secrets_cfg.get(s.name), dict)]
    except Exception:
        states = []
    return ", ".join(states) or "none configured"


def _home_chat_id(config, platform, platform_name, pconfig):
    """``(home chat_id, home thread_id, None)`` or ``(None, None, actionable error)``; the thread is
    where /sethome ran (a Telegram topic). A send while disabled uses the home of the *pconfig* it sends with."""
    send_only = pconfig is not config.platforms.get(platform)
    home = pconfig.home_channel if send_only else config.get_home_channel(platform)
    if home:
        return home.chat_id, getattr(home, "thread_id", None) or None, None
    home_env = _HOME_CHANNEL_ENV_OVERRIDES.get(platform_name, f"{platform_name.upper()}_HOME_CHANNEL")
    return None, None, (f"No home channel set for {platform_name} to determine where to send the message. "
                  f"Either specify a channel directly with '{platform_name}:CHANNEL_NAME', "
                  f"or set a home channel via: hermes config set {home_env} <channel_id>")


def _slack_dm_chat_id(pconfig, chat_id):
    """Open Slack user targets (``user:``/``user_name:`` from the parser, or a bare U... id from
    session metadata / home-channel config) as DM conversations. ``(chat_id, None)`` or ``(None, error_dict)``."""
    dm_target = f"user:{chat_id}" if chat_id.startswith("U") and _SLACK_USER_ID_RE.fullmatch(chat_id) else chat_id
    if not dm_target.startswith(("user:", "user_name:")):
        return chat_id, None
    return run_async(_resolve_slack_user_target(pconfig.token, dm_target))


def _mirror_delivery(result, platform_name, chat_id, mirror_text, thread_id):
    """Use the thread root confirmed by Mattermost instead of a targeted reply ID."""
    if platform_name == "mattermost":
        thread_id = result.pop("_mattermost_root", thread_id)
    if mirror_text and _mirror_sent_message(platform_name, chat_id, mirror_text, thread_id):
        result["mirrored"] = True


def _mirror_sent_message(platform_name, chat_id, mirror_text, thread_id):
    """Best-effort mirror of the sent message into the target's gateway session."""
    try:
        from gateway.mirror import mirror_to_session
        from gateway.session_context import get_session_env
        return bool(mirror_to_session(
            platform_name, chat_id, mirror_text, thread_id=thread_id,
            source_label=get_session_env("HERMES_SESSION_PLATFORM", "cli"),
            user_id=get_session_env("HERMES_SESSION_USER_ID", "") or None))
    except Exception:
        return False


def _describe_media_for_mirror(media_files):
    """Return a human-readable mirror summary when a message only contains media."""
    if not media_files:
        return ""
    if len(media_files) != 1:
        return f"[Sent {len(media_files)} media attachments]"
    media_path, is_voice = media_files[0]
    ext = os.path.splitext(media_path)[1].lower()
    if is_voice and ext in _VOICE_EXTS:
        return "[Sent voice message]"
    kind = next((k for exts, k in ((_IMAGE_EXTS, "image"), (_VIDEO_EXTS, "video"), (_AUDIO_EXTS, "audio"))
                 if ext in exts), "document")
    return f"[Sent {kind} attachment]"


def _maybe_skip_cron_duplicate_send(platform_name: str, chat_id: str, thread_id: str | None):
    """Skip redundant cron send_message calls when the scheduler will auto-deliver there."""
    from gateway.session_context import get_session_env
    auto_platform = get_session_env("HERMES_CRON_AUTO_DELIVER_PLATFORM", "").strip().lower()
    auto_chat_id = get_session_env("HERMES_CRON_AUTO_DELIVER_CHAT_ID", "").strip()
    if not (auto_platform and auto_chat_id and auto_platform == platform_name and auto_chat_id == str(chat_id)
            and (get_session_env("HERMES_CRON_AUTO_DELIVER_THREAD_ID", "").strip() or None) == thread_id):
        return None
    target_label = f"{platform_name}:{chat_id}" + (f":{thread_id}" if thread_id is not None else "")
    return {"success": True, "skipped": True, "reason": "cron_auto_delivery_duplicate_target", "target": target_label,
        "note": (f"Skipped send_message to {target_label}. This cron job will already auto-deliver "
                 "its final response to that same target. Put the intended user-facing content in "
                 "your final response instead, or use a different target if you want an additional message.")}


def _bounded_send_error(detail, max_chars=900):
    """Bound untrusted adapter/plugin error detail returned by send_message."""
    text = str(detail or "send failed")
    return text if len(text) <= max_chars else f"{text[: max_chars - 3]}..."


def _adapter_message_ids(result):
    """All acknowledged posts of one adapter send, oldest first (message_id is the last)."""
    return [str(i) for i in (*(getattr(result, "continuation_message_ids", None) or ()),
                             getattr(result, "message_id", None)) if i and isinstance(i, (str, int))]


async def _send_live_adapter_media(adapter, chat_id, message, media_files, *, thread_id=None, metadata=None,
                                   force_document=False, group_images=False):
    """Deliver text and every media descriptor through adapter media APIs; adapters that only
    inherit the BasePlatformAdapter stub for a kind are unsupported, not no-op'd."""
    from gateway.platforms.base import BasePlatformAdapter  # health: allow PLC0415 -- outbound import must stay adapter-free
    paths = [item.get("path") if isinstance(item, dict) else (item[0] if item else None) if isinstance(item, (list, tuple)) else item
             for item in media_files]
    batch_sender = getattr(type(adapter), "send_multiple_images", None)
    if (group_images and not force_document and batch_sender is not None
            and batch_sender is not BasePlatformAdapter.send_multiple_images
            and all(isinstance(path, str) and os.path.splitext(path)[1].lower() in _IMAGE_EXTS for path in paths)):
        images = await asyncio.to_thread(lambda: [
            (Path(cast(str, path)).absolute().as_uri(), message if index == 0 else "")
            for index, path in enumerate(paths)])
        batch = await adapter.send_multiple_images(chat_id, images, metadata=metadata)
        raw = batch.raw_response
        if isinstance(raw, dict) and "delivered_media" in raw:
            return dict(raw)
        ids = [*batch.continuation_message_ids, *([batch.message_id] if batch.message_id else [])]
        return {"success": batch.success, "message_id": batch.message_id, "message_ids": ids,
                "media_delivered": batch.success and not batch.link_fallback,
                **({"error": _bounded_send_error(batch.error)} if not batch.success else {})}
    caption, separate_text = _media_caption_split(message, media_files, max_caption_len=_DEFAULT_CAPTION_LIMIT)
    last_result = None
    message_ids = []
    delivered = 0

    def record(sent):
        if group_images:
            message_ids.extend([*sent.continuation_message_ids, *([sent.message_id] if sent.message_id else [])])

    def receipt(result):
        if not group_images:
            return result
        result = {**result, "message_ids": list(message_ids), "delivered_media": delivered}
        if delivered != len(media_files):
            result.setdefault("error", "Not all requested media were delivered")
        result = _reconcile_media_receipt(result, len(media_files), [])
        if result.get("error"):
            result["delivery"] = "partial" if message_ids else "uncertain"
        return result

    if separate_text and separate_text.strip():
        last_result = await adapter.send(chat_id=chat_id, content=separate_text, metadata=metadata)
        record(last_result)
        if not last_result.success:
            return receipt({"error": f"Adapter send failed: {_bounded_send_error(last_result.error)}"})
    total = len(media_files)
    unconfirmed = []
    for index, descriptor in enumerate(media_files):
        media_path = descriptor[0] if isinstance(descriptor, (list, tuple)) and descriptor else None
        if not isinstance(media_path, str) or not media_path:
            return receipt({"error": f"Adapter media send failed: invalid media descriptor {index + 1}/{total}"})
        is_voice = len(descriptor) > 1 and bool(descriptor[1])
        if not os.path.exists(media_path):
            return receipt({"error": f"Adapter media send failed: media file {index + 1}/{total} was not found"})
        ext = os.path.splitext(media_path)[1].lower()
        method_name, media_kind = _adapter_media_method(ext, is_voice or ext in _AUDIO_EXTS, force_document)
        adapter_method = getattr(type(adapter), method_name, None)
        if adapter_method is None or adapter_method is getattr(BasePlatformAdapter, method_name):
            return receipt({"error": (f"Live adapter does not implement native {media_kind} delivery; "
                                      f"media file {index + 1}/{total} was not sent")})
        send_file = getattr(adapter, method_name)
        # Only an explicit request: without the flag each adapter keeps its own default for plain audio.
        voice = _optional_sender_kwargs(send_file, is_voice=True) if is_voice and method_name == "send_voice" else {}
        try:
            last_result = await send_file(chat_id, media_path, caption=caption if index == 0 else None,
                                          reply_to=thread_id, metadata=metadata, **voice)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            detail = _bounded_send_error(exc)
        else:
            record(last_result)
            if last_result.success:
                delivered += int(group_images and not last_result.link_fallback)
                raw = last_result.raw_response
                if isinstance(raw, dict) and raw.get("ambiguous"):
                    unconfirmed.append(index + 1)
                continue
            detail = _bounded_send_error(last_result.error or "media send failed")
            # A caption is one logical send, but its earlier posts can already be visible.
            raw = getattr(last_result, "raw_response", None)
            if caption and isinstance(raw, dict) and raw.get("delivery") == PARTIAL:
                return receipt({"error": f"Adapter media send failed after {index}/{total} files: {detail}",
                                "delivery": PARTIAL, "delivered_message_ids": _adapter_message_ids(last_result)})
        landed = is_peer_wait(detail) and (index or (separate_text and separate_text.strip()))
        return receipt({"error": f"Adapter media send failed after {index}/{total} files: {detail}",
                    **({"delivery": PARTIAL} if landed else {})})
    if last_result is None:
        return receipt({"error": _NO_DELIVERABLE})
    result = {"success": True, "message_id": last_result.message_id, "media_delivered": True}
    if caption and len(ids := _adapter_message_ids(last_result)) > 1:
        result["delivered_message_ids"] = ids
    if unconfirmed:
        # Frame sent, ack lost: possibly delivered. A failure here would invite a duplicate re-send.
        result["delivery_unconfirmed"] = (
            f"media file(s) {unconfirmed} of {total} were sent but the platform never confirmed "
            "receipt; they may already be in the chat, so do not resend them")
    return receipt(result)


async def _dispatch_on_gateway_loop(runner, make_coro, log_message):
    """Await ``make_coro()`` on the gateway's loop: adapter.send() uses queues/tasks bound to it,
    so awaiting from another loop (the tool worker thread) deadlocks."""
    gateway_loop = getattr(runner, "_gateway_loop", None)
    if gateway_loop is None or asyncio.get_running_loop() is gateway_loop:
        return await make_coro()  # same loop / no gateway loop (CLI, tests)
    if not gateway_loop.is_running():
        return {"error": "Gateway loop is not running; cannot dispatch adapter send"}
    from agent.async_utils import safe_schedule_threadsafe
    fut = safe_schedule_threadsafe(make_coro(), gateway_loop, logger=logger, log_message=log_message)
    if fut is None:
        return {"error": "Gateway loop unavailable for send dispatch"}
    # shield: a cancelled caller must not cancel the enqueued send (a retry would duplicate it).
    # No timeout: the adapter and outer run_async bound the wait.
    return await asyncio.shield(asyncio.wrap_future(fut))


async def _send_via_adapter(platform, pconfig, chat_id, chunk, *, thread_id=None, media_files=None,
                            force_document=False, notify=None, job_id=None, session_id=None, live=None):
    """Live in-process gateway adapter first, else the plugin's ``standalone_sender_fn`` (cron),
    else an error naming both; media uses the adapter's native media APIs under the same rules.
    ``live`` is a ``_live_adapter`` answer the caller already holds. ``notify``, ``job_id`` and
    ``session_id`` (the cron run's own) reach only an SDK platform's adapter or a standalone sender
    that takes them."""
    platform_name = platform.value if hasattr(platform, "value") else str(platform)
    try:
        runner, adapter = live or _live_adapter(platform, chat_id, thread_id)
    except SharedBotTargetRefused as e:
        return {"error": str(e)}  # no standalone fallback: that would be the same refusal's bypass
    if adapter is not None:
        try:
            # Cron's fallback may find a live adapter again: an SDK platform keeps its run link either way.
            facts = {} if not isinstance(adapter, PluginAdapter) else {
                key: value for key, value in (("notify", notify), ("job_id", job_id), ("session_id", session_id))
                if value is not None}
            metadata = {**facts, **({"thread_id": thread_id} if thread_id else {}),
                        **({"publish_topic": chat_id} if platform_name == "ntfy" and chat_id else {})} or None
            native_media = _native_media_receipts(_registry.platform_registry.get(platform_name))
            if native_media and thread_id:
                metadata = {**(metadata or {}), "explicit_thread": True}
            if media_files:  # always a dict result, returned as-is below
                make_coro = lambda: _send_live_adapter_media(
                    adapter, chat_id, chunk, media_files, thread_id=thread_id, metadata=metadata,
                    force_document=force_document, group_images=native_media)
            else:
                make_coro = lambda: adapter.send(chat_id=chat_id, content=chunk, metadata=metadata)
            result = await _dispatch_on_gateway_loop(
                runner, make_coro, f"send_message: failed to schedule{' media send' if media_files else ''} on gateway loop")
        except asyncio.CancelledError:
            raise
        except Exception as e:
            return {"error": f"Plugin platform send failed: {_bounded_send_error(e)}"}
        root = (metadata or {}).get("_mattermost_root") if platform_name == "mattermost" else None
        mirror = {"_mattermost_root": root} if root else {}
        if isinstance(result, dict):
            return {**result, **mirror} if mirror else result
        # An adapter that split the text acknowledges several messages (``message_id`` is the last):
        # keep every one, also on a failure after some landed (``gateway.platforms._shared`` contract).
        ids = _adapter_message_ids(result)
        if result.success:
            return {"success": True, "message_id": result.message_id, **mirror,
                    **({"delivered_message_ids": ids} if len(ids) > 1 else {})}
        from gateway.platforms._shared import NONE, PARTIAL, UNCERTAIN, DeliveryOutcome  # health: allow PLC0415 -- lazy like _send_chunks: importing send_message must not load gateway.platforms
        # An adapter that classified its own acknowledgement (``raw_response["delivery"]``) is projected
        # like a standalone sender's result, so a known-not-sent send stays replayable and an uncertain one never.
        raw = getattr(result, "raw_response", None)
        known = raw.get("delivery") if isinstance(raw, dict) else None
        error = {"error": f"Adapter send failed: {_bounded_send_error(result.error)}",
                 **({"delivery": known} if known in (NONE, PARTIAL, UNCERTAIN) else {})}
        if not ids and "delivery" not in error:
            return error
        outcome = DeliveryOutcome()
        for message_id in ids:
            outcome.landed(message_id)
        return outcome.failure(error)
    try:
        # Discover first: a fresh process (cron/CLI) has not registered plugin platforms yet.
        sender, _ = _plugin_standalone_sender(platform_name)
    except Exception:
        sender = None
    if sender is None:
        if waiting := still_connecting(platform):
            return {"error": waiting}
        return {"error": (f"No live adapter for platform '{platform_name}'. Is the gateway running with this platform "
                          f"connected? For out-of-process delivery (e.g. cron in a separate process), the platform "
                          f"plugin must register a standalone_sender_fn on its PlatformEntry.")}
    try:
        result = await sender(pconfig, chat_id, chunk, thread_id=thread_id, media_files=media_files,
                              force_document=force_document,
                              **_optional_sender_kwargs(sender, notify=notify, job_id=job_id, session_id=session_id))
    except asyncio.CancelledError:
        raise
    except Exception as e:
        logger.debug("Plugin standalone send for %s raised", platform_name, exc_info=True)
        return {"error": f"Plugin standalone send failed: {_bounded_send_error(e)}"}
    if isinstance(result, dict) and (result.get("success") or result.get("error")):
        return {**result, "error": _bounded_send_error(result["error"])} if result.get("error") else result
    return {"error": (f"Plugin standalone send for '{platform_name}' returned an invalid result: "
                      f"expected a dict with 'success' or 'error' keys, got {type(result).__name__}")}


async def _send_chunks(chunks, send_one):
    """``send_one(chunk, is_last)`` in order; stop at the first error dict, else last result. An
    error after a chunk landed is a PARTIAL delivery (``gateway.platforms._shared`` contract): it
    loses ``retryable`` (replaying the whole payload would post the landed head twice) and carries
    the landed chunks' ids."""
    from gateway.platforms._shared import DeliveryOutcome
    outcome = DeliveryOutcome()
    result = None
    # --- Matrix: route ALL sends through the native adapter so text is encrypted in E2EE rooms too (issue:
    # text-only sends arrived with a red padlock because they took the raw-HTTP standalone path). The
    # adapter reuses the live gateway's E2EE session when available (#46310) and falls back to an
    # encryption-aware ephemeral adapter for standalone/cron. ---
    for i, chunk in enumerate(chunks):
        result = await send_one(chunk, i == len(chunks) - 1)
        if isinstance(result, dict) and result.get("error"):
            if outcome.has_landed:
                result = outcome.failure(result)
            break
        outcome.landed(result.get("message_id") if isinstance(result, dict) else None)
    if isinstance(result, dict) and not result.get("error"):
        result = {**result, **outcome.split_fields()}
    return result


def _platform_max_length(platform, *, standalone=False):
    """Chunking limit: the registry's ``max_message_length`` for plugins, else None (no chunking).
    ``standalone``: the standalone sender's own limit first."""
    try:
        from gateway.platform_registry import platform_registry
        entry = platform_registry.get(platform.value)
        if entry and standalone and entry.standalone_max_message_length > 0:
            return entry.standalone_max_message_length
        return entry.max_message_length if entry and entry.max_message_length > 0 else None
    except Exception:
        return None


def _live_max_length(platform, entry, adapter, chat_id):
    """Chunking limit for a connected adapter. An SDK adapter carries its declared one itself."""
    declared = _platform_max_length(platform)
    if declared and isinstance(entry.adapter_factory, AdapterFactory):
        return adapter.max_message_length_for_chat(chat_id)
    return declared


def _standalone_send_policy(platform_name):
    """The plugin's ``StandaloneSendPolicy`` (None = generic routing). Cron calls
    ``_send_to_platform`` directly, so discover first when the name is not yet registered
    (idempotent manifest scan; only this platform's adapter is materialized)."""
    from gateway.platform_registry import platform_registry
    if not platform_registry.is_registered(platform_name):
        from hermes_cli.plugins import discover_plugins
        discover_plugins()
    entry = platform_registry.get(platform_name)
    return entry.standalone_send if entry is not None else None


async def _send_plugin_standalone(platform_name, pconfig, chat_id, message, chunks, media_files, *, thread_id,
                                  max_len, force_document, mentions=None, notify=None, job_id=None,
                                  session_id=None):
    """Chunked send through a plugin's standalone_sender_fn; one captionable file + short text
    rides as the media caption. WhatsApp re-pings recipients on every message that carries
    ``mentions``, so only the first payload of a logical send gets them."""
    from gateway.platforms.send_targets import StandaloneSendPolicy
    policy = _standalone_send_policy(platform_name) or StandaloneSendPolicy()
    sender, err = _plugin_standalone_sender(platform_name, label=policy.label or None)
    if err:
        return err
    extra = _optional_sender_kwargs(sender, notify=notify, job_id=job_id, session_id=session_id)
    if policy.forward_force_document:
        extra["force_document"] = force_document
    first_only = {"mentions": mentions} if mentions else {}
    empty_media = [] if policy.empty_list_between_chunks else None
    if policy.captionable:
        # Cap on the platform's own message limit so the caption is deliverable.
        caption, _ = _media_caption_split(message, media_files, max_caption_len=(max_len or _DEFAULT_CAPTION_LIMIT))
        if caption is not None:
            return await sender(pconfig, chat_id, "", thread_id=thread_id, media_files=media_files,
                                caption=caption, **extra, **first_only)

    if policy.reply_file_over and not media_files and len(chunks) > policy.reply_file_over:
        as_file, thread_id = await _send_reply_file_standalone(sender, pconfig, chat_id, message, thread_id, extra)
        if as_file is not None:
            return as_file

    def send_one(chunk, is_last):
        kwargs = {**extra, **first_only}
        first_only.clear()
        return sender(pconfig, chat_id, chunk, thread_id=thread_id,
                      media_files=media_files if is_last else empty_media, **kwargs)
    return await _send_chunks(chunks, send_one)


async def _send_reply_file_standalone(sender, pconfig, chat_id, message, thread_id, extra):
    """The whole ``message`` as one ``reply-<id>.md`` upload with the localized caption, before any
    split (#152012). Return the result (None on failure) and the thread for any text fallback."""
    import secrets
    import shutil
    import tempfile
    from agent.i18n import t
    folder = await asyncio.to_thread(tempfile.mkdtemp, prefix="hermes-reply-")
    try:
        path = os.path.join(folder, f"reply-{secrets.token_hex(4)}.md")
        def write() -> None:
            with open(path, "w", encoding="utf-8") as f:
                f.write(message)
        await asyncio.to_thread(write)
        result = await sender(pconfig, chat_id, "", thread_id=thread_id, media_files=[(path, False)],
                              caption=t("platform.shared.response_as_file"), **extra)
    finally:
        await asyncio.to_thread(shutil.rmtree, folder, True)
    if not isinstance(result, dict) or result.get("error") or result.get("warnings"):
        logger.warning("Long message could not be sent as a file; sending it as messages")
        # A forum starter may have posted just the caption. Keep the fallback in that thread.
        if isinstance(result, dict) and result.get("success"):
            thread_id = thread_id or result.get("thread_id")
        return None, thread_id
    return {**result, "warnings": ["Message was longer than the split cap; sent it as a file"]}, thread_id


def _via_adapter_route(p, pc, cid, chunk, media, tid, fd, **facts):
    return _send_via_adapter(p, pc, cid, chunk, thread_id=tid, media_files=media, force_document=fd, **facts)


# Native-media chunked routes for built-in platforms; media rides on the final chunk, non-final
# chunks get the sentinel. platform -> (media required, sentinel, sender(platform, pconfig,
# chat_id, chunk, media, thread_id, force_document, **notify, job_id and session_id)). Matrix: ALL sends
# use the native adapter (E2EE text). Slack text: live adapter (multi-workspace, ignored_channels gates) else the plugin's
# standalone sender. A plugin whose media needs the running gateway declares
# ``StandaloneSendPolicy.media_via_adapter`` (WeCom). Names resolve at call time so tests can
# monkeypatch the senders.
_CHUNKED_ROUTES = {
    "matrix": (False, [], lambda p, pc, cid, chunk, media, tid, fd, **_facts: _send_matrix_via_adapter(
        pc, cid, chunk, media_files=media, thread_id=tid)),
    "slack": (False, [], _via_adapter_route)}
_MEDIA_VIA_ADAPTER_ROUTE = (True, None, _via_adapter_route)

_MEDIA_PLATFORMS_NOTE = "telegram, discord, matrix, weixin, signal, feishu, whatsapp and slack"


def _record_staging_losses(media_files, unpinned, media_dropped):
    """Keep the mirror on original paths, excluding files that never reached the sender."""
    if not unpinned:
        return media_files
    # Report the filename, not the gateway's resolved host directory.
    media_dropped.extend({"path": os.path.basename(path), "reason": "changed after validation"}
                         for path, _ in media_files if path in unpinned)
    return [media for media in media_files if media[0] not in unpinned]


async def _send_pinned_to_platform(platform, pconfig, chat_id, message, *, media_files, dropped_paths=None, **kwargs):
    """``_send_to_platform`` with each Docker attachment swapped for a copy pinned where validation
    resolved it (the container can relink its mounts until the upload opens the file); the copies
    last until the send returns."""
    async with contextlib.AsyncExitStack() as cleanup:
        pinned, _ = await stage_docker_media(media_files, [], cleanup, dropped_paths=dropped_paths)
        result = await _send_to_platform(platform, pconfig, chat_id, message, media_files=pinned, **kwargs)
    if len(pinned) < len(media_files) and isinstance(result, dict) and result.get("success"):
        result["warnings"] = [*result.get("warnings", []), f"{len(media_files) - len(pinned)} attachment(s) "
                              "changed after validation and were not sent"]
    return result


async def _send_to_platform(platform, pconfig, chat_id, message, thread_id=None, media_files=None,
                            force_document=False, mentions=None, args=None, notify=None, job_id=None, session_id=None):
    """Route to the platform sender, chunking long text with the adapters' splitter. Order matters:
    Telegram (chunks itself), plugin standalone sends, native chunked, generic text. The transport is
    settled before the text is split: a live adapter and a standalone sender can have different limits."""
    from gateway.config import Platform
    platform_name = platform.value if hasattr(platform, "value") else str(platform)
    media_files = media_files or []
    # Telegram's plugin sender chunks internally on the *formatted* text (escaping inflates length).
    if platform == Platform.TELEGRAM:
        sender, err = _plugin_standalone_sender(platform_name)
        return err or await sender(pconfig, chat_id, message, thread_id=thread_id, media_files=media_files,
                                   force_document=force_document, **_optional_sender_kwargs(sender, notify=notify))
    from gateway.platforms.base import BasePlatformAdapter
    facts = {key: value for key, value in (("notify", notify), ("job_id", job_id), ("session_id", session_id))
             if value is not None}
    policy = _standalone_send_policy(platform_name)

    def split(limit):
        return BasePlatformAdapter.truncate_message(message, limit) if limit else [message]
    if policy is not None and (policy.all_sends or (policy.mentions and mentions) or (media_files and policy.media)):
        max_len = _platform_max_length(platform, standalone=True)
        return await _send_plugin_standalone(platform_name, pconfig, chat_id, message, split(max_len), media_files,
                                             thread_id=thread_id, max_len=max_len, force_document=force_document,
                                             mentions=mentions, **facts)
    route = _CHUNKED_ROUTES.get(platform_name) or (
        _MEDIA_VIA_ADAPTER_ROUTE if _native_media_receipts(_registry.platform_registry.get(platform_name)) else None)
    if route is not None and (media_files or not route[0]):
        _, empty_media, sender = route
        return await _send_chunks(split(_platform_max_length(platform)), lambda chunk, is_last: sender(
            platform, pconfig, chat_id, chunk, media_files if is_last else empty_media, thread_id, force_document,
            **facts))

    # Generic path: text only. Buzz and SDK standalone senders deliver media via _send_via_adapter, so no warning.
    entry = _registry.platform_registry.get(platform_name)
    takes_media = platform_name == "buzz" or (
        entry is not None and isinstance(entry.standalone_sender_fn, StandaloneSender))
    warning = None
    if media_files and not takes_media:
        if not message.strip():
            return {"error": (f"send_message MEDIA delivery is currently only supported for {_MEDIA_PLATFORMS_NOTE}; "
                              f"target {platform_name} had only media attachments")}
        warning = (f"MEDIA attachments were omitted for {platform_name}; "
                   f"native send_message media delivery is currently only supported for {_MEDIA_PLATFORMS_NOTE}")
    if policy is not None and policy.text_direct:
        # Text-only straight to the plugin's standalone sender (media dropped with the warning above).
        max_len = _platform_max_length(platform, standalone=True)
        send_one = lambda chunk, is_last: _registry_standalone_send(platform_name, pconfig, chat_id, chunk, thread_id)
    else:
        if entry is not None and entry.send_message_handler is not None:
            # Custom handler receives the full typed request once (not per chunk).
            try:
                import inspect
                result = entry.send_message_handler(args or {}, chat_id, platform_name, pconfig)
                return await result if inspect.isawaitable(result) else result
            except Exception as e:
                return {"error": f"Plugin send_message handler failed: {e}"}
        # Plugin platform: live gateway adapter if available, else standalone_sender_fn.
        try:
            live = _live_adapter(platform, chat_id, thread_id)
        except SharedBotTargetRefused as e:
            return {"error": str(e)}  # no standalone fallback: that would be the same refusal's bypass
        max_len = _platform_max_length(platform, standalone=True) if live[1] is None else _live_max_length(
            platform, entry, live[1], chat_id)
        send_one = lambda chunk, is_last: _via_adapter_route(
            platform, pconfig, chat_id, chunk, media_files if is_last else [], thread_id, force_document,
            live=live, **facts)
    last_result = await _send_chunks(split(max_len), send_one)
    if (warning and isinstance(last_result, dict) and last_result.get("success")
            and not last_result.get("media_delivered")):
        last_result["warnings"] = [*last_result.get("warnings", []), warning]
    return last_result
