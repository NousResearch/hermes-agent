"""Route free-form Matrix reactions into the agent loop (``matrix.reaction_triggers``).

Reactions that no approval / model-picker / choice-picker prompt claims are dropped unless
``reaction_triggers`` opts in. The semantics mirror Slack's
``reaction_triggers``: ``true``/``all`` routes any emoji placed on the bot's OWN messages; an
explicit emoji list routes only those emoji, on any message. The routed turn uses the shared
``reaction:added:<emoji>`` convention (Slack, Photon) with the reacted-to message as the reply
context, so the gateway renders ``[Replying to your previous message: "..."]`` above it.

To say which message was reacted to, the adapter remembers a short summary of the events it sends
(text excerpt or ``[image: name.png]``) plus their thread root. A reaction to an event sent before
the last restart falls back to fetching it from the homeserver (decrypting it in E2EE rooms).
Reaction redactions (a user removing a reaction) are not routed: a redaction carries only the
reaction event id, and an "un-approve" turn is rarely meant as an instruction.
"""

from __future__ import annotations

import logging
import re
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Outbound events remembered for reaction context; older ones fall back to a homeserver fetch.
OUTBOUND_CACHE_MAX = 512
EXCERPT_MAX_CHARS = 300
_MEDIA_LABELS = {"m.image": "image", "m.video": "video", "m.audio": "audio", "m.file": "file"}
_TRUE_WORDS = frozenset({"true", "1", "yes", "on", "all", "*"})
_FALSE_WORDS = frozenset({"", "false", "0", "no", "off"})


def normalize_emoji(key: str) -> str:
    """Drop variation selectors so ``👍`` and ``👍️`` (U+FE0F, sent by some clients) match."""
    return (key or "").replace("\ufe0f", "").strip()


def parse_reaction_triggers(raw: Any) -> Optional[frozenset[str]]:
    """None = routing off (default); empty set = any emoji on the bot's own messages;
    non-empty = only these emoji, on any message. Accepts YAML bool/list or a CSV string.
    A list with no usable entry is off: clearing the allowlist must not admit every emoji."""
    if raw is None:
        return None
    if isinstance(raw, bool):
        return frozenset() if raw else None
    if isinstance(raw, (list, tuple, set, frozenset)):
        items = [normalize_emoji(str(item)) for item in raw]
    else:
        text = str(raw).strip()
        if text.lower() in _FALSE_WORDS:
            return None
        if text.lower() in _TRUE_WORDS:
            return frozenset()
        items = [normalize_emoji(part) for part in re.split(r"[,\s]+", text)]
    return frozenset(item for item in items if item) or None


@dataclass(frozen=True)
class ReactionTarget:
    """The reacted-to event: who sent it, a one-line summary, and its thread root (if any)."""
    sender: str
    summary: str
    thread_id: Optional[str]


def target_from_content(sender: str, content: dict) -> ReactionTarget:
    """Summarise an ``m.room.message`` content dict: media as ``[image: name]``, text as an excerpt."""
    body = str(content.get("body") or "").strip()
    label = _MEDIA_LABELS.get(str(content.get("msgtype") or ""))
    if label:
        summary = f"[{label}: {body or 'attachment'}]"
    elif len(body) > EXCERPT_MAX_CHARS:
        summary = body[:EXCERPT_MAX_CHARS].rstrip() + "…"
    else:
        summary = body
    relates_to = content.get("m.relates_to") or {}
    thread_id = relates_to.get("event_id") if relates_to.get("rel_type") == "m.thread" else None
    return ReactionTarget(sender=sender, summary=summary, thread_id=thread_id or None)


def _content_dict(content: Any) -> dict:
    if isinstance(content, dict):
        return content
    serialize = getattr(content, "serialize", None)
    return serialize() if callable(serialize) else {}


class MatrixReactionTriggers:
    """Opt-in state plus the outbound-event summaries used as reaction context."""

    def __init__(self, raw_setting: Any) -> None:
        self.triggers = parse_reaction_triggers(raw_setting)
        self._outbound: OrderedDict[str, ReactionTarget] = OrderedDict()

    @property
    def enabled(self) -> bool:
        return self.triggers is not None

    def admits_emoji(self, key: str) -> bool:
        return self.enabled and (not self.triggers or normalize_emoji(key) in self.triggers)

    def admits_target(self, target: Optional[ReactionTarget], is_own: bool) -> bool:
        """Without an explicit allowlist only reactions on the bot's own messages route; with one,
        any message does. So a target that cannot be loaded is dropped in ``true``/``all`` mode
        (ownership is unknown) but routes without context under an allowlist."""
        if self.triggers:
            return True
        return target is not None and is_own

    def remember_outbound(self, event_id: Any, sender: str, content: dict) -> None:
        if not self.enabled or not event_id:
            return
        key, target = str(event_id), target_from_content(sender, content)
        relates_to = content.get("m.relates_to") or {}
        if relates_to.get("rel_type") == "m.replace":
            # Users react to the original event id, so an edit refreshes that entry; m.new_content
            # carries no thread relation, so the root stays the original's.
            key = str(relates_to.get("event_id") or "")
            original = self._outbound.get(key)
            if original is None:
                return  # not cached: resolve_target fetches the original, with its thread root
            edited = target_from_content(sender, content.get("m.new_content") or content)
            target = replace(original, summary=edited.summary)
        self._outbound[key] = target
        self._outbound.move_to_end(key)
        while len(self._outbound) > OUTBOUND_CACHE_MAX:
            self._outbound.popitem(last=False)

    async def resolve_target(self, client: Any, room_id: str, event_id: str) -> Optional[ReactionTarget]:
        """Cached summary of an event we sent, else the event fetched (and decrypted) from the
        homeserver. None when it cannot be read (redacted, no keys, offline)."""
        cached = self._outbound.get(event_id)
        if cached is not None or client is None or not event_id:
            return cached
        try:
            event = await client.get_event(room_id, event_id)
            crypto = getattr(client, "crypto", None)
            if str(getattr(event, "type", "")) == "m.room.encrypted" and crypto is not None:
                event = await crypto.decrypt_megolm_event(event)
        except Exception:  # admits_target decides whether it still routes, without context
            logger.debug("Matrix: could not load reacted-to event %s", event_id, exc_info=True)
            return None
        return target_from_content(str(getattr(event, "sender", "")), _content_dict(getattr(event, "content", None)))
