"""Portal secret intake on Microsoft Teams: an author-locked card that opens Portal's page as a Teams dialog.

The gateway asks through ``send_portal_secret_intake`` (``gateway/session_portal_secret_intake.py``) with a
link Portal minted for ``surface=teams``. The Adaptive Card names the env var and what it is for; its
``Action.Submit`` button is a Teams dialog launcher (``msteams: {type: task/fetch}``) whose data carries
only the dialog id and an opaque local correlation id, never the link or its ``#intake=`` token.

- ``task/fetch`` from the card: only the turn's author (``aad_object_id``) gets a URL Task Module pointing
  at the intent link; anyone else gets a refusal message. Portal's page takes the secret and stores it
  in the Secrets Plane itself.
- ``task/submit`` from that dialog: Portal's page submits ONLY ``status`` (``"stored"``), optionally
  ``intentId`` and ``storedVersion``. Any other key is refused unread, so no secret bytes ever cross Bot
  Framework. The submit is a client's claim: ``stored`` is reported only once Portal's own status read
  confirms it (with Portal's version, never the dialog's).
- ``settle_portal_secret_intake``: when the gateway's wait ends (stored, ``/stop``, timeout ...) the dialog
  is dropped at once, so a later ``task/fetch`` can never hand out the link again.

``secret_intake_open_url_fallback: true`` (``platforms.teams.extra``) adds an ``Action.OpenUrl`` button for
clients without dialog support, only in a personal (1:1) chat: in a group chat every member could open it.
Portal's origin must be in the Teams app manifest's ``validDomains`` for the dialog to load.
"""
from __future__ import annotations

import asyncio
import logging
import secrets
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

import httpx

from gateway.platforms.base import SendResult

logger = logging.getLogger(__name__)

DIALOG_ID = "hermes_secret_intake"
_CORRELATION_KEY = "hermes_secret_intake"
_SUBMIT_KEYS = frozenset({"status", "intentId", "storedVersion"})
_TEXT_LIMIT = 300
_DIALOGS_MAX = 200
_CONFIRM_ATTEMPTS = 3  # Portal's status read, ~1 s apart, before a dialog's "stored" claim is believed
_CONFIRM_DELAY_S = 1.0
_SETTLED = frozenset({"stored", "expired", "failed", "revoked", "already_used"})


@dataclass
class _IntakeDialog:
    request: Any  # gateway.session_portal_secret_intake.IntakeRequest (token inside, never rendered)
    finish: Callable[[dict], bool]
    user_id: str
    chat_id: str
    expires_at: float
    opened: bool = False


def _message(text: str) -> dict:
    """A Task Module ``message`` response (shown to the clicker; the wire shape Bot Framework expects)."""
    return {"task": {"type": "message", "value": text}}


def _clicker(activity: Any) -> str:
    sender = getattr(activity, "from_", None)
    return str(getattr(sender, "aad_object_id", None) or getattr(sender, "id", "") or "")


def _conversation(activity: Any) -> str:
    return str(getattr(getattr(activity, "conversation", None), "id", "") or "")


def _data(activity: Any) -> dict:
    value = getattr(activity, "value", None)
    data = getattr(value, "data", None) if value is not None else None
    if data is None and isinstance(value, dict):
        data = value.get("data")
    return data if isinstance(data, dict) else {}


class TeamsSecretIntakeMixin:
    """``send_portal_secret_intake`` plus the ``task/fetch`` / ``task/submit`` dialog handlers."""

    #: The ``surface`` Portal's link must carry here: Portal's page inside a Teams dialog.
    portal_secret_intake_surface = "teams"

    def _t(self, key: str, **kwargs: Any) -> str:
        """The adapter facade's ``t`` (its module, under whatever name the plugin loader gave it):
        plugins reach core i18n only through the facade's baselined import."""
        return sys.modules[type(self).__module__].t(key, **kwargs)

    def _secret_intake_dialogs(self) -> dict:
        dialogs = getattr(self, "_secret_intake_dialog_state", None)
        if dialogs is None:
            dialogs = self._secret_intake_dialog_state = {}
        return dialogs

    def _register_secret_intake_handlers(self, app) -> None:
        # Dialog routing needs microsoft-teams-apps with on_dialog_open / on_dialog_submit.
        if not (callable(getattr(app, "on_dialog_open", None)) and callable(getattr(app, "on_dialog_submit", None))):
            logger.info("[teams] this Teams SDK has no dialog routing; Portal secret intake is unavailable")
            return

        async def _open(ctx):
            return await self._on_secret_intake_open(ctx)

        async def _submit(ctx):
            return await self._on_secret_intake_submit(ctx)

        app.on_dialog_open(DIALOG_ID, _open)
        app.on_dialog_submit(_submit)

    async def send_portal_secret_intake(self, chat_id: str, request: Any, *, user_id: str,
                                        finish: Callable[[dict], bool], timeout_s: float,
                                        metadata: Optional[dict] = None) -> SendResult:
        if not getattr(self, "_app", None):
            return SendResult(success=False, error="Teams app not initialized")
        from microsoft_teams.cards import AdaptiveCard, OpenUrlAction, SubmitAction, TextBlock
        correlation = secrets.token_urlsafe(18)
        dialogs = self._secret_intake_dialogs()
        dialogs[correlation] = _IntakeDialog(request=request, finish=finish, user_id=str(user_id), chat_id=str(chat_id),
                                             expires_at=time.monotonic() + timeout_s)
        while len(dialogs) > _DIALOGS_MAX:
            dialogs.pop(next(iter(dialogs)))
        body = [TextBlock(text=self._t("platform.shared.secret_intake.title", env_name=request.env_name or "secret"),
                          wrap=True, weight="Bolder")]
        body += [TextBlock(text=part[:_TEXT_LIMIT], wrap=True) for part in (request.purpose, request.hint) if part]
        body.append(TextBlock(text=self._t("platform.shared.secret_intake.body"), wrap=True, isSubtle=True))
        actions = [SubmitAction(title=self._t("platform.shared.secret_intake.button"), data={
            "msteams": {"type": "task/fetch"}, "dialog_id": DIALOG_ID, _CORRELATION_KEY: correlation})]
        if self._secret_intake_open_url_allowed(chat_id):
            actions.append(OpenUrlAction(title=self._t("platform.shared.secret_intake.button"), url=request.url))
        card = AdaptiveCard().with_version("1.4").with_body(body).with_actions(actions)
        sent = False
        try:
            result = await self._send_card(chat_id, card)  # ty: ignore[missing-attribute]  # TeamsAdapter mixin
            sent = True
        except (httpx.HTTPError, OSError, RuntimeError, ValueError) as exc:  # transport / HTTP status / SDK refusal
            logger.warning("[teams] secret intake card failed: %s", type(exc).__name__)
            return SendResult(success=False, error=type(exc).__name__, retryable=True)
        finally:
            if not sent:  # no card on screen: nothing may open this dialog
                dialogs.pop(correlation, None)
        return SendResult(success=True, message_id=getattr(result, "id", None) if result else None)

    async def settle_portal_secret_intake(self, request: Any, outcome: dict) -> None:
        """The gateway's wait ended (stored, ``/stop``, timeout ...): drop every dialog for this intent now,
        so ``task/fetch`` can no longer serve the link."""
        dialogs = self._secret_intake_dialogs()
        for correlation in [k for k, d in dialogs.items() if d.request.intent_id == request.intent_id]:
            dialogs.pop(correlation, None)

    async def _portal_confirmed(self, request: Any) -> Optional[dict]:
        """Portal's settled outcome for ``request`` (a few reads, ~1 s apart), or None while pending."""
        for attempt in range(_CONFIRM_ATTEMPTS):
            if attempt:
                await asyncio.sleep(_CONFIRM_DELAY_S)
            outcome = await asyncio.to_thread(request.read_status)
            if outcome and outcome.get("status") in _SETTLED:
                return outcome
        return None

    def _secret_intake_open_url_allowed(self, chat_id: str) -> bool:
        """The ``Action.OpenUrl`` fallback carries the link itself: only when configured, and only in a
        personal (1:1) conversation, where the author is the only one who can see the card."""
        if (getattr(self, "_extra", None) or {}).get("secret_intake_open_url_fallback") is not True:
            return False
        ref = (getattr(self, "_conv_refs", None) or {}).get(chat_id)
        return getattr(getattr(ref, "conversation", None), "conversation_type", None) == "personal"

    def _live_secret_intake_dialog(self, correlation: str) -> Optional[_IntakeDialog]:
        dialog = self._secret_intake_dialogs().get(correlation)
        if dialog is None or time.monotonic() >= dialog.expires_at:
            return None
        return dialog

    async def _on_secret_intake_open(self, ctx) -> dict:
        """``task/fetch``: the intent link as a URL Task Module, for the card's author in its conversation only."""
        activity = ctx.activity
        dialog = self._live_secret_intake_dialog(str(_data(activity).get(_CORRELATION_KEY) or ""))
        if dialog is None:
            return _message(self._t("platform.shared.secret_intake.ended"))
        conversation = _conversation(activity)
        if _clicker(activity) != dialog.user_id or (conversation and dialog.chat_id and conversation != dialog.chat_id):
            return _message(self._t("platform.shared.secret_intake.not_author"))
        dialog.opened = True
        return {"task": {"type": "continue", "value": {
            "title": self._t("platform.shared.secret_intake.modal_title"), "url": dialog.request.url,
            "height": "medium", "width": "medium"}}}

    def _submitted_dialog(self, activity, data: dict) -> Optional[tuple[str, _IntakeDialog]]:
        clicker, conversation = _clicker(activity), _conversation(activity)
        intent_id = data.get("intentId")
        live = [(k, d) for k, d in self._secret_intake_dialogs().items()
                if d.opened and time.monotonic() < d.expires_at and d.user_id == clicker
                and (not conversation or d.chat_id == conversation)
                and (intent_id is None or d.request.intent_id == intent_id)]
        return live[-1] if live else None

    async def _on_secret_intake_submit(self, ctx):
        """``task/submit`` from Portal's page: metadata only; anything else never reaches the agent."""
        activity = ctx.activity
        data = _data(activity)
        found = self._submitted_dialog(activity, data)
        if found is None:
            return await ctx.next()  # another dialog's submit (or not the author's): not ours to answer
        correlation, dialog = found
        version = data.get("storedVersion")
        if set(data) - _SUBMIT_KEYS or data.get("status") != "stored" or (
                version is not None and (not isinstance(version, int) or isinstance(version, bool))):
            logger.warning("[teams] secret intake dialog submitted an unexpected payload; ignored unread")
            return _message(self._t("platform.shared.secret_intake.ended"))
        confirmed = await self._portal_confirmed(dialog.request)
        if confirmed is None:
            # Portal has no store on record (yet): never report one. The gateway keeps polling Portal.
            logger.warning("[teams] secret intake dialog claimed a store Portal has not confirmed")
            return _message(self._t("platform.shared.secret_intake.retry"))
        self._secret_intake_dialogs().pop(correlation, None)
        dialog.finish(confirmed)
        if confirmed.get("status") != "stored":
            return _message(self._t("platform.shared.secret_intake.ended"))
        stored = confirmed.get("stored_version")
        return _message(self._t("platform.shared.secret_intake.stored", version=stored if stored is not None else "?"))
