"""Opt-in, ID-only delivery for inbound messages from named A2A peers."""

import hashlib
import json
import logging
from pathlib import Path

from hermes_cli.profiles import get_profile_dir, profile_exists
from hermes_constants import get_hermes_home

logger = logging.getLogger(__name__)


def notification_targets(config, named_peers) -> dict[str, Path]:
    """Resolve only profiles selected by config for token-authenticated identities."""
    if not isinstance(config, dict):
        logger.warning("A2A: platforms.a2a.extra.peers must be a mapping")
        return {}
    targets = {}
    for peer, settings in config.items():
        if not isinstance(settings, dict) or "notify_bot_chat" not in settings:
            continue
        profile = settings["notify_bot_chat"]
        if peer not in named_peers:
            logger.warning("A2A: Bot Chat notification peer %r needs a named A2A_PEER_TOKENS credential", peer)
        elif not isinstance(profile, str) or not profile.strip() or not profile_exists(profile):
            logger.warning("A2A: notify_bot_chat for peer %r must name an existing local profile", peer)
        else:
            targets[peer] = get_profile_dir(profile).resolve()
    return targets


def notify(target: Path | None, *, scope: tuple[str, str], peer: str, context_id: str, message_id: str) -> None:
    """Admit a fixed pointer through the target's canonical session owner."""
    if target is None:
        return

    from bots.live_delivery import deliver_to_live_owner, find_canonical_live_owner, read_delivery_result
    from websockets.exceptions import WebSocketException

    delivery_id = hashlib.sha256(json.dumps(
        ["a2a", str(get_hermes_home().resolve()), *scope, peer, context_id, message_id],
        separators=(",", ":"),
    ).encode()).hexdigest()
    try:
        if read_delivery_result(target, delivery_id) is not None:
            return
        owner = find_canonical_live_owner(target)
        if owner is None:
            logger.warning("A2A: cannot notify Bot Chat in profile %r: no running profile store", target.name)
            return
        receipt = deliver_to_live_owner(
            target, owner, f"A2A message waiting; context_id {context_id}.", delivery_id=delivery_id,
        )
        if receipt["status"] not in {"queued", "claimed", "settled"}:
            logger.warning("A2A: Bot Chat notification in profile %r was not accepted: %s",
                           target.name, receipt["status"])
    except (OSError, ValueError, WebSocketException):
        logger.warning("A2A: Bot Chat notification in profile %r failed; check its gateway and Bot Chat",
                       target.name, exc_info=True)
