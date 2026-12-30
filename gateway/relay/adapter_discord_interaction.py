"""Forwarded Discord interaction -> ``MessageEvent`` normalization for the relay adapter.

``RelayAdapter`` mixes this in; the passthrough path (``_on_passthrough``) calls
``_discord_interaction_to_event`` for every connector-forwarded Discord interaction body and gives it
the chat labels the text lane last carried (``_remember_discord_labels``).
"""

from __future__ import annotations

import asyncio
import json
import logging
import re

from gateway.config import Platform
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource

logger = logging.getLogger(__name__)

# Connector promptCodec.decodePromptCallback id alphabet ([A-Za-z0-9_.-], <=32).
_PROMPT_ID_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,32}$")


class RelayDiscordInteractionMixin:
    """Decode connector-forwarded Discord interactions into normalized inbound events."""

    _DISCORD_LABELS_MAX = 2048

    def _capture_ingress_scope(self, event) -> None:
        """``_capture_scope`` for a connector-delivered event, on every Relay ingress path. A
        single-profile gateway serves the connector's profile route from its one profile, so once the
        stamp is kept for egress (persona attribution) it is cleared before admission, command
        dispatch or a passthrough turn. A bare adapter with no runner keeps it."""
        self._capture_scope(event)
        config = getattr(getattr(self._message_handler, '__self__', None), 'config', None)
        if config is not None and not getattr(config, 'multiplex_profiles', False):
            event.source.profile = None

    async def _remember_discord_labels(self, source) -> None:
        """Keep the text lane's Discord chat labels for the interaction lane: the pinned
        session-context prompt renders them, so a slash turn without them re-rendered the cached
        prefix and the next message rendered it back."""
        # A message carrying no labels is an observation too (a topic or name removed upstream):
        # the interaction must render what the text lane last rendered, not an older label.
        if getattr(source, "platform", None) != Platform.DISCORD or not source.chat_id:
            return
        key, labels = (str(source.scope_id or ""), str(source.chat_id)), (source.chat_name, source.chat_topic)
        self._discord_chat_labels[key] = labels
        self._evict_oldest(self._discord_chat_labels, self._DISCORD_LABELS_MAX)
        store = getattr(self, "_session_store", None)
        if store is None or self._discord_labels_recorded.get(key) == labels:
            return
        # Recorded when observed, so the interaction lane has them after a restart whatever order
        # the chat's sessions were created or reset in. Awaited before dispatch (the reader delivers
        # events one at a time, so records land in observation order) but off the loop: disk write.
        try:
            recorded = await asyncio.to_thread(store.record_chat_labels, source)
        except Exception:
            logger.debug("relay: Discord chat labels not recorded", exc_info=True)
            recorded = False
        if not recorded:
            # Not written (store fault, or no database handle right now): leave the key out so the
            # next message with these labels tries again.
            self._discord_labels_recorded.pop(key, None)
            return
        self._discord_labels_recorded[key] = labels
        self._evict_oldest(self._discord_labels_recorded, self._DISCORD_LABELS_MAX)

    async def _discord_chat_labels_for(self, scope: str, chat_id: str) -> tuple:
        """The text lane's last (chat_name, chat_topic) for a chat. After a restart (or eviction) the
        map is empty until the text lane speaks again, so ask the session store for what that lane
        last recorded; otherwise a first interaction re-renders the prompt the cache still holds."""
        key = (scope, chat_id)
        if key in self._discord_chat_labels:
            return self._discord_chat_labels[key]
        store = getattr(self, "_session_store", None)
        try:
            # Off the loop: the read takes the database's writer lock, which a write may be holding.
            recorded = (await asyncio.to_thread(store.chat_labels, Platform.DISCORD, scope, chat_id)
                        if store is not None else None)
        except Exception:
            # Labels only keep the prompt cache warm; a store fault must not drop the interaction.
            # Not cached either: the next interaction asks the store again.
            logger.debug("relay: recorded Discord chat labels unreadable", exc_info=True)
            return (None, None)
        if recorded is not None:
            self._discord_labels_recorded[key] = recorded
            self._evict_oldest(self._discord_labels_recorded, self._DISCORD_LABELS_MAX)
        self._discord_chat_labels[key] = recorded or (None, None)
        self._evict_oldest(self._discord_chat_labels, self._DISCORD_LABELS_MAX)
        return self._discord_chat_labels[key]

    async def _on_passthrough(self, forward, buffer_id=None) -> None:
        """Handle a connector-forwarded passthrough request. The connector answered the
        provider's latency-critical ACK at the edge, verified the signature and vaulted
        any shared-identity credential; the agent later acts via the token-less
        ``send_follow_up`` path. A Discord interaction becomes a normalized
        ``MessageEvent`` on the SAME agent path as chat; other forwards are logged and
        dropped. NEVER raises: a malformed forward must not kill the read loop."""
        try:
            platform = getattr(forward, "platform", "") or ""
            if platform == "discord":
                event = self._discord_interaction_to_event(forward)
                if event is not None:
                    self._capture_ingress_scope(event)
                    # A prompt-token component press is consumed (same gate as _on_inbound).
                    if await self._consume_prompt_response(event):
                        return
                    if not self._interaction_admitted(event):
                        logger.info("relay: Discord interaction from a sender not admitted here dropped")
                        return
                    from datetime import UTC, datetime
                    # Retries carry one provider identity and fingerprint, just like relayed text.
                    event.message_id = event.source.message_id
                    event.timestamp = datetime.fromtimestamp(0, UTC)
                    src = event.source
                    src.chat_name, src.chat_topic = await self._discord_chat_labels_for(
                        str(src.scope_id or ""), src.chat_id)
                    from gateway.session_ingress_context import relay_passthrough_event
                    with relay_passthrough_event(self._transport, forward, event):
                        await self.handle_message(event)
                    return
            logger.info(
                "relay passthrough_forward dropped (no handler): platform=%s method=%s path=%s",
                platform, getattr(forward, "method", "?"), getattr(forward, "path", "?"),
            )
        except Exception:
            logger.warning("relay passthrough_forward handling failed", exc_info=True)

    def _interaction_admitted(self, event) -> bool:
        from gateway.approval_actor import runner_answer_policy
        from gateway.relay.admitted_authors import interaction_admitted

        # Identity first, as for a prompt press: the admin lookup reads the bot-owning profile's policy.
        self._canonicalize(event.source)
        return interaction_admitted(event, runner_answer_policy(event.source).admin_user_ids)

    def _discord_interaction_to_event(self, forward):
        """Convert a forwarded Discord interaction body to a MessageEvent, or None for
        an unusable body (a PING is answered at the edge and never forwarded). The
        session source mirrors the connector's ``interactionSessionSource`` so the
        session key matches the one the follow-up capability was bound under."""
        try:
            payload = json.loads(bytes(getattr(forward, "body", b"")).decode("utf-8"))
        except Exception:
            return None
        if not isinstance(payload, dict):
            return None
        # type 2 = APPLICATION_COMMAND; 3 = MESSAGE_COMPONENT; 5 = MODAL_SUBMIT.
        itype = payload.get("type")
        data = payload.get("data") or {}
        message_type = MessageType.TEXT
        if itype == 2:
            # Normalize both chat-input and context-menu commands to a leading-slash
            # command string ("/name arg…"), the shape the dispatcher and the
            # connector's Slack slash lane expect. A context-menu interaction carries
            # its target separately from the command name; include it so relaying does
            # not silently turn a targeted command into a target-less one.
            text = ("/" + str(data.get("name") or "")).rstrip("/") or ""
            if text:
                parts = [text] + self._render_interaction_options(data.get("options"))
                target = self._render_context_target(data)
                if target:
                    parts.append(target)
                text = " ".join(parts).strip()
                message_type = MessageType.COMMAND
        elif itype == 3:
            text = str(data.get("custom_id") or "")
            # A select menu's chosen values travel beside the custom_id; without them
            # the relayed text names the menu but not what the user picked.
            values = data.get("values")
            if isinstance(values, list):
                selected = [str(value).strip() for value in values if str(value).strip()]
                if selected:
                    text = " ".join(part for part in (text, *selected) if part)
        elif itype == 5:
            text = self._render_modal_submit(data)
        else:
            text = ""
        member = payload.get("member") or {}
        user = (member.get("user") if isinstance(member, dict) else None) or payload.get("user") or {}
        if not isinstance(user, dict):
            user = {}
        guild_id = payload.get("guild_id")
        # The text lane's user_display_name is the native author.display_name: guild nick, else
        # global name, else username. The interaction carries all three as of now, so derive the
        # same name from it; a remembered one would outlive a nickname change.
        user_name = next(
            (str(v) for v in ((member.get("nick") if isinstance(member, dict) else None),
                              user.get("global_name"), user.get("username")) if v), None)
        chat_id = str(payload.get("channel_id") or "")
        # The text lane keys a message inside a thread on chat_type "thread" + thread_id (both session-key
        # fields), so an interaction sent there must carry the same or it lands in a per-user "group"
        # session beside the thread's. The partial channel object marks a thread by type (10 announcement,
        # 11 public, 12 private: what discord.py's Thread covers) and names the parent.
        channel = payload.get("channel") if isinstance(payload.get("channel"), dict) else {}
        is_thread = bool(guild_id) and channel.get("type") in (10, 11, 12)
        source = SessionSource(
            # The LOGICAL platform, not RELAY: session keys must match the connector's
            # capability binding (platform="discord"), /sethome must file under the
            # logical platform, and _capture_scope skips the generic "relay".
            platform=Platform.DISCORD,
            chat_id=chat_id,
            # "group", not "channel": both the connector's capability binding and the
            # native Discord adapter key guild channels as "group".
            chat_type="thread" if is_thread else ("group" if guild_id else "dm"),
            thread_id=chat_id if is_thread else None,
            parent_chat_id=str(channel["parent_id"]) if is_thread and channel.get("parent_id") else None,
            user_id=str(user["id"]) if user.get("id") else None,
            user_name=user_name,
            # chat_name / chat_topic: filled by _on_passthrough from what the text lane recorded.
            scope_id=str(guild_id) if guild_id else None,
            message_id=str(payload.get("id")) if payload.get("id") else None,
            # Same upstream-trust marker the relay text lane stamps. Set locally, never
            # read off the wire (engages /sethome's via_relay guard).
            delivered_via_upstream_relay=True,
            # Profile routing (multiplex mode), mirroring _event_from_wire.
            # The HERMES profile this interaction is routed to (multiplex mode) — mirrors _event_from_wire's
            # profile stamping for plain relayed messages (#60586). Without this, a Team-Gateway's Discord
            # slash-command/button/modal always fell back to the legacy agent:main namespace even when the
            # connector resolved a specific profile for it.
            profile=getattr(forward, "profile", None),
        )
        event = MessageEvent(text=text, message_type=message_type, source=source)
        if itype == 3:
            # A component press whose custom_id is a Hermes prompt token
            # (hp1:<prompt_id>:<option_id>) becomes a STRUCTURED prompt answer;
            # foreign custom_ids keep the best-effort TEXT shape. Decode the
            # custom_id itself: ``text`` may carry appended select values.
            decoded = self._decode_prompt_token(str(data.get("custom_id") or ""))
            if decoded:
                prompt_id, option_id = decoded
                msg = payload.get("message") or {}
                prompt_message_id = str(msg["id"]) if isinstance(msg, dict) and msg.get("id") else None
                event.prompt_response = {
                    "prompt_id": prompt_id,
                    "option_id": option_id,
                    "prompt_message_id": prompt_message_id,
                }
                event.text = f"/{option_id}"
                event.message_type = MessageType.COMMAND
        return event

    @staticmethod
    def _decode_prompt_token(token: str):
        """Decode an hp1:<prompt_id>:<option_id> callback token, or None (mirrors the connector's promptCodec)."""
        parts = (token or "").split(":")
        if len(parts) != 3 or parts[0] != "hp1":
            return None
        if not _PROMPT_ID_RE.match(parts[1]) or not _PROMPT_ID_RE.match(parts[2]):
            return None
        return parts[1], parts[2]

    @staticmethod
    def _safe_context_value(value, limit: int = 512) -> str:
        """Keep resolved Discord fields compact and single-line before relaying them."""
        text = " ".join(str(value or "").split())
        if len(text) > limit:
            return text[: limit - 1].rstrip() + "…"
        return text

    @classmethod
    def _render_context_target(cls, data) -> str:
        """A context-menu command's target as text parts: the target id, then what the
        interaction's ``resolved`` block says about it (user, member or message)."""
        target_id = cls._safe_context_value(data.get("target_id"), 128)
        if not target_id:
            return ""
        resolved = data.get("resolved") or {}
        target: dict = {}
        target_kind = ""
        for collection in ("messages", "users", "members"):
            values = resolved.get(collection) if isinstance(resolved, dict) else None
            found = values.get(target_id) if isinstance(values, dict) else None
            if isinstance(found, dict):
                target = found
                target_kind = collection
                break

        parts = [f"target={target_id}"]
        if target_kind == "users":
            display = target.get("global_name") or target.get("username")
            username = target.get("username")
            if display:
                parts.append(f"user={cls._safe_context_value(display)}")
            if username and username != display:
                parts.append(f"username={cls._safe_context_value(username)}")
        elif target_kind == "members":
            user = target.get("user") if isinstance(target.get("user"), dict) else {}
            display = target.get("nick") or user.get("global_name") or user.get("username")
            if display:
                parts.append(f"user={cls._safe_context_value(display)}")
        elif target_kind == "messages":
            content = cls._safe_context_value(target.get("content"))
            if content:
                parts.append(f"content={content}")
            author = target.get("author") if isinstance(target.get("author"), dict) else {}
            author_name = author.get("global_name") or author.get("username")
            if author_name:
                parts.append(f"author={cls._safe_context_value(author_name)}")
            attachments = target.get("attachments")
            filenames = []
            if isinstance(attachments, list):
                for attachment in attachments:
                    if not isinstance(attachment, dict):
                        continue
                    name = attachment.get("filename") or attachment.get("url")
                    if name:
                        filenames.append(cls._safe_context_value(name, 256))
            if filenames:
                parts.append(f"attachments={','.join(filenames)}")
            embeds = target.get("embeds")
            embed_values = []
            if isinstance(embeds, list):
                for embed in embeds:
                    if not isinstance(embed, dict):
                        continue
                    value = " ".join(
                        cls._safe_context_value(embed.get(field), 256)
                        for field in ("title", "description", "url")
                        if embed.get(field)
                    )
                    if value:
                        embed_values.append(value)
            if embed_values:
                parts.append(f"embeds={' | '.join(embed_values)}")
        return " ".join(parts)

    @staticmethod
    def _render_modal_submit(data) -> str:
        """A MODAL_SUBMIT as text: the modal's custom_id, then one ``input_id: value`` line per
        submitted input. Inputs sit in action rows (``components``) or labels (``component``);
        an empty optional input is left out."""
        lines = [str(data.get("custom_id") or "")]
        stack = list(reversed(data.get("components") or []))
        while stack:
            comp = stack.pop()
            if not isinstance(comp, dict):
                continue
            nested = comp.get("components") or ([comp["component"]] if comp.get("component") else [])
            stack.extend(reversed(nested if isinstance(nested, list) else []))
            value = comp.get("value", comp.get("values"))
            if isinstance(value, list):
                value = ", ".join(str(v) for v in value)
            if value is not None and str(value).strip():
                lines.append(f"{comp.get('custom_id') or ''}: {value}")
        return "\n".join(lines).strip()

    @staticmethod
    def _render_interaction_options(options) -> list:
        """Render Discord interaction options to text parts: scalars contribute their
        value (native ``f"/model {name}"`` shape); SUB_COMMAND (1) / SUB_COMMAND_GROUP
        (2) contribute their name then recurse into nested options."""
        parts: list = []
        if not isinstance(options, list):
            return parts
        for opt in options:
            if not isinstance(opt, dict):
                continue
            if opt.get("type") in (1, 2):
                sub_name = str(opt.get("name") or "").strip()
                if sub_name:
                    parts.append(sub_name)
                parts.extend(RelayDiscordInteractionMixin._render_interaction_options(opt.get("options")))
            else:
                value = opt.get("value")
                if value is not None and str(value).strip():
                    parts.append(str(value).strip())
        return parts
