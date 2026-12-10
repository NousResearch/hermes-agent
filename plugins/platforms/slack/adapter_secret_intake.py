"""The Slack card for a Portal secret intake: an author-locked button that opens a private modal.

The gateway asks through ``send_portal_secret_intake`` (``gateway/session_portal_secret_intake.py``) with
the Portal link Portal's ``secret_intake`` tool minted. The card shows the env name and what it is for;
its button carries only an opaque local correlation id (never the link's ``#intake=`` token, the
intent or the session). Only the turn's author, in the workspace the card was posted to, may open the
native modal (``views.open``). On ``view_submission`` the adapter posts ``{token, value}`` straight to
Portal's write-only ``/api/v1/secrets/intake/<intentId>``: the value is never posted, echoed, logged or
handed to the agent, which gets only ``stored`` and the stored version. The card then reads "Stored
securely (vN)"; when the wait ends any other way (``/stop``, the turn ending) the card retires at once.
"""
from __future__ import annotations

import asyncio
import logging
import secrets
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

from gateway.platforms.base import SendResult

logger = logging.getLogger("plugins.platforms.slack.adapter")

OPEN_ACTION = "hermes_secret_intake_open"
VIEW_CALLBACK = "hermes_secret_intake_submit"
_BLOCK_ID = "hermes_secret_intake_block"
_INPUT_ACTION = "hermes_secret_intake_value"
_TEXT_LIMIT = 300
_MODAL_TITLE_LIMIT = 24  # Slack caps modal title / submit / close text at 24 characters
_INPUT_MAX = 3000  # Slack's plain_text_input max_length ceiling
_CARDS_MAX = 200
#: Portal refusals after which the same link can never store (the card retires).
_FINAL_CODES = {"already_used": "already_used", "expired": "expired", "revoked": "revoked", "not_found": "expired"}


class _DropSecretIntakeFrames(logging.Filter):
    """slack_sdk's Socket Mode client logs every received frame at DEBUG before Bolt dispatches it, so a
    modal submit would put the secret in agent.log with ``logging.level: DEBUG``. Drop those frames."""

    def filter(self, record: logging.LogRecord) -> bool:
        return VIEW_CALLBACK not in record.getMessage()


for _name in ("slack_bolt.AsyncApp", "slack_sdk.socket_mode.aiohttp", "slack_sdk.socket_mode.async_client"):
    _logger = logging.getLogger(_name)
    if not any(isinstance(f, _DropSecretIntakeFrames) for f in _logger.filters):
        _logger.addFilter(_DropSecretIntakeFrames())


@dataclass
class _IntakeCard:
    request: Any  # gateway.session_portal_secret_intake.IntakeRequest (token inside, never rendered)
    finish: Callable[[dict], bool]
    user_id: str
    team_id: str
    channel_id: str = ""
    message_ts: str = ""
    text: str = ""
    expires_at: float = 0.0
    submitting: bool = False


def t(key: str, **kwargs: Any) -> str:
    """The adapter facade's ``t``: plugins reach core i18n only through the facade's baselined import."""
    from plugins.platforms.slack.adapter import t as facade_t
    return facade_t(key, **kwargs)


def _mrkdwn_escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class SlackSecretIntakeMixin:
    """``send_portal_secret_intake``: the capability the gateway detects to offer Portal intake here."""

    _app: Any
    #: The ``surface`` Portal's link carries for Slack: Portal records the intent as a Slack modal intake
    #: (audit and metadata); Hermes still posts the value itself, and the link opens Portal's browser page.
    portal_secret_intake_surface = "slack"

    def _secret_intake_cards(self) -> dict:
        return self._lazy_attr("_secret_intake_requests", dict)  # ty: ignore[missing-attribute]  # SlackAdapter mixin

    def _register_secret_intake_handlers(self, app) -> None:
        app.action(OPEN_ACTION)(self._handle_secret_intake_open)
        app.view(VIEW_CALLBACK)(self._handle_secret_intake_submit)

    async def send_portal_secret_intake(self, chat_id: str, request: Any, *, user_id: str,
                                        finish: Callable[[dict], bool], timeout_s: float,
                                        metadata: Optional[dict] = None) -> SendResult:
        correlation = secrets.token_urlsafe(18)
        card = _IntakeCard(request=request, finish=finish, user_id=str(user_id),
                           team_id=str(self._metadata_team_id(metadata) or ""), expires_at=time.monotonic() + timeout_s)  # ty: ignore[missing-attribute]  # SlackAdapter mixin
        title = t("platform.shared.secret_intake.title", env_name=request.env_name or "secret")
        lines = [f"*{_mrkdwn_escape(title)}*"]
        lines += [_mrkdwn_escape(part[:_TEXT_LIMIT]) for part in (request.purpose, request.hint) if part]
        lines.append(_mrkdwn_escape(t("platform.shared.secret_intake.body")))
        card.text = "\n".join(lines)[:3000]

        def _build() -> tuple[str, list]:
            blocks = [
                {"type": "section", "text": {"type": "mrkdwn", "text": card.text}},
                {"type": "actions", "elements": [self._button(  # ty: ignore[missing-attribute]  # SlackAdapter mixin
                    t("platform.shared.secret_intake.button")[:75], OPEN_ACTION, correlation, style="primary")]}]
            return title, blocks

        result = await self._send_interactive_prompt(chat_id, metadata, _build, "send_portal_secret_intake",  # ty: ignore[missing-attribute]  # SlackAdapter mixin
                                                     sanitize=False)
        if result.success and result.message_id:
            card.channel_id = str((result.raw_response or {}).get("channel") or chat_id)
            card.message_ts = result.message_id
            cards = self._secret_intake_cards()
            cards[correlation] = card
            self._trim_oldest_dict_entries(cards, _CARDS_MAX)  # ty: ignore[missing-attribute]  # SlackAdapter mixin
            asyncio.get_running_loop().call_later(
                timeout_s, lambda: asyncio.ensure_future(self._retire_secret_intake_card(
                    correlation, t("platform.shared.secret_intake.ended"))))
        return result

    async def settle_portal_secret_intake(self, request: Any, outcome: dict) -> None:
        """The gateway's wait ended (``/stop``, the turn ending, the link's lifetime): retire the card now,
        so its button can no longer open a modal for a value the agent stopped waiting for. A submit
        already in flight retires the card itself with Portal's answer."""
        status = (outcome or {}).get("status")
        version = (outcome or {}).get("stored_version")
        notice = (t("platform.shared.secret_intake.stored", version=version) if status == "stored" and version is not None
                  else t("platform.shared.secret_intake.ended"))
        for correlation, card in list(self._secret_intake_cards().items()):
            if card.request.intent_id == request.intent_id and not card.submitting:
                await self._retire_secret_intake_card(correlation, notice)

    def _live_secret_intake_card(self, correlation: str) -> Optional[_IntakeCard]:
        card = self._secret_intake_cards().get(correlation)
        if card is None or time.monotonic() >= card.expires_at:
            return None
        return card

    async def _retire_secret_intake_card(self, correlation: str, notice: str) -> None:
        card = self._secret_intake_cards().pop(correlation, None)
        if card is None:
            return
        await self._finalize_interactive_message(card.channel_id, card.message_ts, card.text, notice,  # ty: ignore[missing-attribute]  # SlackAdapter mixin
                                                 "Secret request", "secret intake", card.team_id or None,
                                                 sanitize=False)

    def _secret_intake_author_matches(self, card: _IntakeCard, user_id: str, team_id: str) -> bool:
        # Stricter than the vault-code card: a click whose workspace resolves to none of ours never matches.
        return bool(user_id) and user_id == card.user_id and (not card.team_id or team_id == card.team_id)

    async def _secret_intake_ephemeral(self, channel_id: str, team_id: str, user_id: str, text: str,
                                       thread_ts: Optional[str] = None) -> None:
        try:
            await self._get_client(channel_id, team_id=team_id or None).chat_postEphemeral(  # ty: ignore[missing-attribute]  # SlackAdapter mixin
                channel=channel_id, user=user_id, text=text, thread_ts=thread_ts)
        except Exception:  # health: allow BLE001 -- a refused notice must not fail the interaction
            logger.debug("[Slack] secret intake notice failed", exc_info=True)

    async def _handle_secret_intake_open(self, ack, body, action) -> None:
        """Open the private modal for the card's author; anyone else is told so, privately."""
        started = await self._begin_interaction(ack, body, action, "secret intake")  # ty: ignore[missing-attribute]  # SlackAdapter mixin
        if started is None:
            return
        team_id, _action_id, correlation, message, _msg_ts, channel_id, _name, user_id = started
        card = self._live_secret_intake_card(correlation)
        refusal = ("platform.shared.secret_intake.ended" if card is None
                   else None if self._secret_intake_author_matches(card, user_id, team_id)
                   else "platform.shared.secret_intake.not_author")
        if refusal is not None or card is None:
            await self._secret_intake_ephemeral(channel_id, team_id, user_id, t(refusal or "platform.shared.secret_intake.ended"), (message or {}).get("thread_ts"))
            return
        request = card.request
        host = request.portal_host
        about = "\n".join(_mrkdwn_escape(p[:_TEXT_LIMIT]) for p in (request.purpose, request.hint) if p)
        view = {
            "type": "modal", "callback_id": VIEW_CALLBACK, "private_metadata": correlation,
            "title": {"type": "plain_text", "text": t("platform.shared.secret_intake.modal_title")[:_MODAL_TITLE_LIMIT]},
            "submit": {"type": "plain_text", "text": t("platform.shared.secret_intake.modal_submit")[:_MODAL_TITLE_LIMIT]},
            "blocks": [
                {"type": "section", "text": {"type": "mrkdwn", "text": (
                    f"*{_mrkdwn_escape(request.env_name or 'secret')}*" + (f"\n{about}" if about else ""))[:3000]}},
                {"type": "input", "block_id": _BLOCK_ID,
                 "label": {"type": "plain_text", "text": t("platform.shared.secret_intake.input_label")[:2000]},
                 "element": {"type": "plain_text_input", "action_id": _INPUT_ACTION, "max_length": _INPUT_MAX}},
                {"type": "context", "elements": [{"type": "mrkdwn", "text": _mrkdwn_escape(
                    t("platform.shared.secret_intake.modal_note", host=host))}]},
            ],
        }
        try:
            await self._get_client(channel_id, team_id=team_id or None).views_open(  # ty: ignore[missing-attribute]  # SlackAdapter mixin
                trigger_id=str(body.get("trigger_id") or ""), view=view)
        except Exception:  # health: allow BLE001 -- any Web API failure leaves the card live for a retry
            logger.warning("[Slack] Could not open the secret intake modal", exc_info=True)

    async def _handle_secret_intake_submit(self, ack, body, view) -> None:
        """Post the modal value straight to Portal; only the receipt reaches the agent."""
        correlation = str((view or {}).get("private_metadata") or "")
        values = ((view or {}).get("state") or {}).get("values") or {}
        value = str(((values.get(_BLOCK_ID) or {}).get(_INPUT_ACTION) or {}).get("value") or "")
        user_id = str(((body or {}).get("user") or {}).get("id") or "")
        team_id = self._event_team_id({}, body or {}, install_set=getattr(self, "_team_clients", None))  # ty: ignore[missing-attribute]  # SlackAdapter mixin
        card = self._live_secret_intake_card(correlation)
        if card is None or not self._secret_intake_author_matches(card, user_id, team_id) or card.submitting:
            key = "platform.shared.secret_intake.not_author" if card is not None and not \
                self._secret_intake_author_matches(card, user_id, team_id) else "platform.shared.secret_intake.ended"
            value = ""
            await ack(response_action="errors", errors={_BLOCK_ID: t(key)})
            return
        if not value.strip():
            await ack(response_action="errors", errors={_BLOCK_ID: t("platform.shared.secret_intake.input_label")})
            return
        await ack()  # Slack wants the ack within 3 s; Portal's answer updates the card instead
        card.submitting = True
        try:
            outcome = await asyncio.to_thread(card.request.submit, value)
        finally:
            value = ""
            card.submitting = False
        if outcome.get("status") == "stored":
            card.finish(outcome)
            await self._retire_secret_intake_card(
                correlation, t("platform.shared.secret_intake.stored", version=outcome["stored_version"]))
            return
        code = str(outcome.get("error") or "failed")
        if outcome.get("retryable"):  # the link may still work: keep the card for another try
            await self._secret_intake_ephemeral(card.channel_id, team_id, user_id,
                                                t("platform.shared.secret_intake.retry"))
            return
        card.finish({"status": _FINAL_CODES.get(code, "failed"), "error": code})
        await self._retire_secret_intake_card(correlation, t("platform.shared.secret_intake.failed", code=code))
