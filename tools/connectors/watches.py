"""``manage_connections`` actions ``watch``, ``unwatch`` and ``watches``: wake this conversation when something happens
in one of the person's apps.

Three places each own one part. The Portal owns the watch: it checks the person's permission and makes the trigger at
the vendor. The events service owns the rule, and keeps events until Hermes has them. ``event_inbox`` on this computer
owns which conversation wakes. A watch starts only from a press, on the Watch card or on the Portal's page.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from approval.context import _is_unattended_turn_approval_context, _no_user_can_answer
from tools.cards.model import CardAnswer, CardState
from tools.cards.run import Card, CardChannel, channel_for, run_card
from tools.cards.watch import WATCH, WatchData, WatchedElsewhere
from tools.connectors.event_inbox import EventInbox, LocalWatch, event_inbox, inbox_path
from tools.connectors.events_plane import EventsPlaneClient, agent_id_of, subscription_id_of
from tools.connectors.gateway.errors import GatewayUnavailable, RateLimited, ToolGatewayError
from tools.connectors.grants import WAIT_SECONDS, request_access
from tools.connectors.portal.client import PortalConnectorClient
from tools.connectors.portal.wire import Watch
from tools.connectors.targets import HostedTarget
from tools.managed_gateway_identity import calling_profile
from tools.registry import tool_error
from tools.tool_labels import app_title

logger = logging.getLogger(__name__)

_NOT_AVAILABLE = "This Nous Portal cannot watch apps yet. Tell the user; do not retry."
_NOBODY_TO_ASK = ("Nobody can press a card here, and a watch starts only from a press. Tell the user to ask for it in Hermes "
                  "Desktop, in a terminal chat or in a messaging app.")
_NO_CONVERSATION = "There is no conversation here that an event could wake."
_SIGN_IN_AGAIN = "This Nous Portal login does not name an agent yet. Ask the user to sign in to Nous Portal again."
_NOT_WITHOUT_A_PERSON = ("No person started this turn. A watch can be started, changed or ended only when the user asks for "
                         "it. If one should change, suggest it to them in your reply.")
_DO_NOT_ASK_AGAIN = "Do not ask again unless the user brings it up."

_ENDINGS = {
    CardState.declined: f"The user said not now. {_DO_NOT_ASK_AGAIN}",
    CardState.dismissed: "The user closed the card, or sent a message instead of answering. Read the message if there is "
                         "one. A yes there does not start the watch: they must press the card.",
    CardState.expired: f"Nobody answered in time. {_DO_NOT_ASK_AGAIN}",
    CardState.withdrawn: "The card was closed before the user answered.",
}


class WatchAsk(BaseModel):
    """The ``watch`` argument."""

    model_config = ConfigDict(extra="forbid", strict=True)

    trigger: str = Field(pattern=r"^[A-Z][A-Z0-9_]{2,127}$")
    what: str = Field(min_length=1)
    config: dict[str, Any] = {}
    rule: dict[str, Any] | None = None
    item_field: str | None = None

    @property
    def line(self) -> str:
        return " ".join(self.what.split())[:200]


@dataclass(frozen=True)
class Services:
    portal: PortalConnectorClient
    events: EventsPlaneClient
    inbox: Callable[[], EventInbox]


def services() -> Services:
    return Services(PortalConnectorClient(), EventsPlaneClient(), lambda: event_inbox(inbox_path()))


def start_watch(target: HostedTarget, raw: Any, *, session_key: str, card_channel: Callable[[], CardChannel | None] | None,
                tool_call_id: str | None = None, using: Services | None = None) -> str:
    try:
        ask = WatchAsk.model_validate(raw)
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(map(str, error['loc'])) or 'watch'}: {error['msg']}" for error in exc.errors()[:5])
        return tool_error(f"'watch' is not valid: {problems}")
    if not session_key:
        return tool_error(_NO_CONVERSATION)
    using = using or services()
    return _answering(lambda: _Start(using, target, ask, session_key, card_channel, tool_call_id).run())


def stop_watch(watch_id: Any, *, using: Services | None = None) -> str:
    using = using or services()
    return _answering(lambda: _stop(using, watch_id))


def list_watches(*, using: Services | None = None) -> str:
    using = using or services()
    return _answering(lambda: _list(using))


class _Refused(Exception):
    """Ends the action with a result the agent reads."""

    def __init__(self, result: str):
        super().__init__(result)
        self.result = result


def _answering(act: Callable[[], dict[str, Any]]) -> str:
    try:
        return json.dumps(act(), ensure_ascii=False)
    except _Refused as refused:
        return refused.result
    except GatewayUnavailable:
        return tool_error(_NOT_AVAILABLE)
    except RateLimited as exc:
        return tool_error(f"Rate limited, retry after {math.ceil(exc.retry_after)}s. Nothing was changed.")
    except ToolGatewayError as exc:
        logger.warning("app watch failed: %s %s (HTTP %s)", type(exc).__name__, exc.code, exc.status)
        return tool_error(_said(exc))


def _said(exc: ToolGatewayError) -> str:
    match exc.code:
        case "CONNECTOR_NOT_ALLOWED":
            return "The user, their team or their role turned this app off. Asking for access does not help; tell the user."
        case "invalid_request":
            return f"The watch was refused as it is written: {exc}"
        case "too_many" | "too_many_watches":
            return "This agent has as many watches as it can have. End one with action unwatch first."
    if exc.status == 503 or exc.retryable:
        return "Watching apps is not turned off, but the service could not answer just now. Try once more in a minute."
    return "The watch could not be changed. Tell the user; try again only if they ask."


class _Start:
    def __init__(self, using: Services, target: HostedTarget, ask: WatchAsk, session_key: str,
                 card_channel: Callable[[], CardChannel | None] | None, tool_call_id: str | None):
        self._using, self._target, self._ask, self._session_key = using, target, ask, session_key
        self._card_channel, self._tool_call_id = card_channel, tool_call_id
        self._profile = calling_profile()
        self._app = app_title(target.name)

    def run(self) -> dict[str, Any]:
        if _nobody_present():
            raise _Refused(tool_error(_NOT_WITHOUT_A_PERSON))
        agent_id = agent_id_of(self._using.portal.authorization_token())
        if agent_id is None:
            raise _Refused(tool_error(_SIGN_IN_AGAIN))
        self._agent_id = agent_id
        self._account = _account_of(self._using.portal, self._target)
        same = [watch for watch in self._using.portal.watches(self._profile) if self._is_same(watch)]
        mine = next((watch for watch in same if watch.agent.is_you and watch.profile == self._profile), None)
        if mine is not None:
            # The person agreed to this watch before. Its rule and its conversation can change without a new press.
            return self._create(is_new=False)
        # One of this Hermes's own profiles first: that watch can move.
        return self._ask_person(min(same, key=lambda watch: not watch.agent.is_you, default=None))

    def _is_same(self, watch: Watch) -> bool:
        return (watch.connection_id, watch.trigger_slug, watch.trigger_config) == (
            self._account["connectionId"], self._ask.trigger, self._ask.config)

    def _ask_person(self, other: Watch | None) -> dict[str, Any]:
        channel = channel_for(WATCH.type, self._card_channel)
        if channel is None:
            return self._ask_on_portal(other)
        elsewhere = other and WatchedElsewhere(agent=_name_of(other), movable=other.agent.is_you)
        data = WatchData(connector=self._target.name, app=self._app, account=self._account["label"], what=self._ask.line,
                         elsewhere=elsewhere)
        outcome: list[dict[str, Any] | _Refused | ToolGatewayError] = []

        def pressed(card: Card[WatchData], _answer: CardAnswer) -> None:
            try:
                outcome.append(self._create(replaces=other))
            except (_Refused, ToolGatewayError) as problem:
                outcome.append(problem)
                card.change(state=CardState.withdrawn, outcome=f"Watch didn't start: {self._app}")
            else:
                card.change(state=CardState.done, outcome=f"Watch started: {self._app} · {self._ask.line}")

        card = run_card(Card(WATCH, data, timeout_seconds=WAIT_SECONDS, tool_call_id=self._tool_call_id), channel,
                        on_answer=pressed)
        match outcome:
            case [Exception() as problem]:
                raise problem
            case [dict() as started]:
                return started
        if elsewhere is not None and card.state is CardState.declined:
            return {"status": "kept_there", "note": f"The user keeps it with {elsewhere.agent}. {_DO_NOT_ASK_AGAIN}"}
        return {"status": card.state.value, "note": _ENDINGS[card.state]}

    def _ask_on_portal(self, other: Watch | None) -> dict[str, Any]:
        """In a messaging app a press proves nothing about who pressed, so the person allows it on the Portal's page."""
        if channel_for("grant", self._card_channel) is None:
            raise _Refused(tool_error(_NOBODY_TO_ASK))
        if other is not None:
            return {"status": "already_watched", "by": _name_of(other), "note":
                    "Nothing was started. Tell the user who watches it. To have it here instead, they ask in Hermes "
                    "Desktop or a terminal chat, where a card lets them choose."}
        self._request_access()
        return self._create()

    def _request_access(self) -> None:
        reason = f"Watch {self._ask.line} · {self._account['label']}"
        answer = request_access(self._target.name, ["read", "watch"], reason, tool_call_id=self._tool_call_id,
                                channel=channel_for("grant", self._card_channel), client=self._using.portal)
        if json.loads(answer).get("status") != "approved":
            raise _Refused(answer)

    def _create(self, *, replaces: Watch | None = None, is_new: bool = True) -> dict[str, Any]:
        try:
            watch = self._create_on_portal()
        except ToolGatewayError as exc:
            if exc.code != "ACCESS_REQUIRED":
                raise
            self._request_access()
            watch = self._create_on_portal()
        result = self._subscribe(watch, is_new=is_new)
        if replaces is None or not replaces.agent.is_you:
            return result
        try:
            _end(self._using, replaces.watch_id)
        except ToolGatewayError as exc:
            logger.warning("a moved app watch goes on at its old place too: %s (HTTP %s)", exc.code, exc.status)
            return {**result, "note": f"{result['note']} {_name_of(replaces)} still watches it too: end that one with action "
                                      f"unwatch and watch_id {replaces.watch_id}."}
        return result

    def _create_on_portal(self) -> Watch:
        return self._using.portal.create_watch(self._account["connectionId"], self._ask.trigger, self._ask.config,
                                               profile=self._profile)

    def _subscribe(self, watch: Watch, *, is_new: bool) -> dict[str, Any]:
        if watch.status == "refused":
            if is_new:
                self._using.portal.delete_watch(watch.watch_id)
            raise _Refused(tool_error(f"{self._app} refused the trigger: {watch.detail or 'no reason given'}. "
                                      "Correct 'trigger' or 'config' before asking again."))
        ask, subscription_id, inbox = self._ask, subscription_id_of(watch.watch_id), self._using.inbox()
        before = next((known for known in inbox.watches() if known.subscription_id == subscription_id), None)
        # Before the service knows it, so that an event can never arrive for a watch this computer does not know.
        inbox.add_watch(LocalWatch(subscription_id, watch.watch_id, self._agent_id, self._profile, self._session_key,
                                   self._app, ask.line))
        try:
            self._using.events.subscribe(subscription_id, {
                "triggerId": watch.trigger_id, "accountId": watch.account_id, "profile": self._profile, "target": "",
                **({"rule": ask.rule} if ask.rule else {}), **({"itemField": ask.item_field} if ask.item_field else {})})
        except ToolGatewayError:
            if is_new:
                inbox.end_watch(subscription_id)
                self._using.portal.delete_watch(watch.watch_id)
            elif before is not None:
                inbox.add_watch(before)
            raise
        return {"status": "watching", **_row(watch), "note": _note(watch)}


def _account_of(portal: PortalConnectorClient, target: HostedTarget) -> dict[str, Any]:
    accounts = [account for account in portal.list_accounts()
                if account["connector"] == target.name and account["status"] == "active" and not account["disabled"]
                and target.alias in (None, account["alias"])]
    if not accounts:
        # The Portal does not say whether there is an account this agent may not use.
        raise _Refused(tool_error(
            f"This agent may use no {app_title(target.name)} account{f' named {target.alias}' if target.alias else ''}. "
            "Ask for one with action request_access and permissions [\"read\", \"watch\"], then watch again."))
    if len(accounts) > 1:
        names = ", ".join(str(account["alias"] or account["label"]) for account in accounts)
        raise _Refused(tool_error(f"There are several {app_title(target.name)} accounts ({names}). Name one with 'alias'."))
    return accounts[0]


def _name_of(watch: Watch) -> str:
    return f"your {watch.profile} profile" if watch.agent.is_you else watch.agent.name


def _row(watch: Watch) -> dict[str, Any]:
    return {"watch_id": watch.watch_id, "app": watch.connector, "trigger": watch.trigger_slug, "state": watch.status,
            **({"detail": watch.detail} if watch.detail else {})}


def _note(watch: Watch) -> str:
    if watch.status == "reconnect":
        return "Nothing arrives until the user signs in to the account again: use action reconnect."
    checked = (f"The app is checked every {watch.polling_interval_minutes} minutes. " if watch.polling_interval_minutes else "")
    return f"{checked}Events wake this conversation by themselves. Do not poll for them."


def _list(using: Services) -> dict[str, Any]:
    here = {watch.watch_id: watch.what for watch in using.inbox().watches()} if inbox_path().exists() else {}
    return {"watches": [
        {**_row(watch), "by": "this agent" if watch.agent.is_you and watch.profile == calling_profile() else _name_of(watch),
         **({"what": here[watch.watch_id]} if watch.watch_id in here else {})}
        for watch in using.portal.watches(calling_profile())]}


def _nobody_present() -> bool:
    """An event's text comes from outside and starts turns by itself. If such a turn could change a watch, that text could
    silence it, move it to another conversation, or write the line that every later wake shows as the user's own."""
    return _is_unattended_turn_approval_context() or _no_user_can_answer()


def _stop(using: Services, watch_id: Any) -> dict[str, Any]:
    if _nobody_present():
        raise _Refused(tool_error(_NOT_WITHOUT_A_PERSON))
    if not isinstance(watch_id, str) or not any(
            watch.watch_id == watch_id and watch.agent.is_you for watch in using.portal.watches(calling_profile())):
        raise _Refused(tool_error("'watch_id' is not one of this agent's watches. Action watches lists them. Another agent's "
                                  "watch can be ended only by that agent."))
    _end(using, watch_id)
    return {"status": "ended", "watch_id": watch_id}


def _end(using: Services, watch_id: str) -> None:
    subscription_id = subscription_id_of(watch_id)
    # The Portal last: until it is gone there the watch is still listed, and can be ended again after a failure.
    using.events.unsubscribe(subscription_id)
    using.inbox().end_watch(subscription_id)
    using.portal.delete_watch(watch_id)
