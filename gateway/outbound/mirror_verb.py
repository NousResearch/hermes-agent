"""``mirror-delivery``: copy a message sent from another process into the target chat's transcript, in the gateway
that serves the profile. A plugin command sends outside the gateway (``gateway.outbound.chats``), and only the
gateway writes session storage, so without one there is no copy."""

import base64
import logging
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from hermes_constants import get_hermes_home

logger = logging.getLogger(__name__)

MIRROR_VERB = "mirror-delivery"
# Base64 of this fits the control socket's 64 KiB request beside the other fields. Longer text is not copied.
MAX_TEXT_BYTES = 40 * 1024
_WAIT_SECS = 10.0


def mirror_delivery(runner: Any, params: dict) -> dict[str, object]:
    """``{"mirrored": bool}``, with ``error`` for a refused request. Blocks on the store: call off the loop."""
    from gateway.mirror import mirror_to_session
    from gateway.run_platform_reconcile import requested_profile
    from hermes_cli.plugin_sdk.policy import owner_profile_scope

    home, platform, chat_id = params.get("home"), params.get("platform"), params.get("chat_id")
    if not (isinstance(home, str) and home and isinstance(platform, str) and platform
            and isinstance(chat_id, str) and chat_id):
        return {"mirrored": False, "error": "home, platform and chat_id are required"}
    if requested_profile(runner, params)[1] is not None:
        return {"mirrored": False, "error": "this gateway does not serve the profile"}
    text = base64.b64decode(params["text"], validate=True).decode("utf-8")
    with owner_profile_scope(Path(home)):
        return {"mirrored": mirror_to_session(
            platform, chat_id, text, source_label=str(params.get("source") or "cli"),
            thread_id=params.get("thread_id"), user_id=params.get("user_id"))}


def mirror_delivery_verb(runner: Any) -> Callable[[dict], dict]:
    """Control-socket handler, run on the socket executor."""
    def _handler(params: dict) -> dict:
        return mirror_delivery(runner, params)

    return _handler


def mirror_through_gateway(platform: str, chat_id: str, text: str, thread_id: str | None) -> bool:
    """Whether the gateway serving the bound profile confirmed the copy. The message is already sent, so this
    never raises."""
    from gateway.run_platform_reconcile import requested_profile
    from gateway.session_context import get_session_env
    from hermes_cli.gateway import _current_profile_name
    from hermes_cli.gateway_platform_live import _ask_serving_gateway

    try:
        data = text.encode("utf-8", "replace")
        if len(data) > MAX_TEXT_BYTES:
            logger.info("A sent message of %d bytes is too long to copy into its chat's transcript", len(data))
            return False
        home = get_hermes_home().resolve()
        params = {
            "home": str(home), "platform": platform, "chat_id": str(chat_id), "thread_id": thread_id,
            "text": base64.b64encode(data).decode("ascii"),
            "source": get_session_env("HERMES_SESSION_PLATFORM", "cli"),
            "user_id": get_session_env("HERMES_SESSION_USER_ID", "") or None}
        # Only a process that imported the runner's module can hold a gateway; importing it to ask is slow.
        module = sys.modules.get("gateway.run")
        runner = module._gateway_runner_ref() if module is not None else None
        if runner is not None and requested_profile(runner, params)[1] is None:
            answer = mirror_delivery(runner, params)
        else:
            answer = _ask_serving_gateway(_current_profile_name() or "default", home, MIRROR_VERB, params, _WAIT_SECS)
    except Exception:  # health: allow BLE001 -- the send succeeded and must not be reported as failed
        logger.warning("Could not copy a sent message into its chat's transcript", exc_info=True)
        return False
    return answer is not None and answer.get("mirrored") is True
