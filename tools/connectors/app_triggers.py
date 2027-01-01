"""Triggers on connected apps for Hermes code: no model, no chat, typed answers.

A trigger set up here belongs to the calling profile and to no chat, so its events arrive with ``session_key`` None.
The functions block for the network: from async code, use ``await asyncio.to_thread(ensure_trigger, ...)``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from gateway.session_context import scoped_session_key
from hermes_constants import get_hermes_home
from tools.connectors.gateway.bridge import run_remote
from tools.connectors.gateway.merge import partition_calls
from tools.skill_usage import skill_file_lock

_MANAGE = "connectors__triggers__MANAGE"


class TriggerError(Exception):
    """Nothing usable came back. ``code``: "NOT_SAVED" (``details`` says what to correct: ``accounts``, ``needs``,
    ``settings`` or ``fields``), "CONNECTION_REQUIRED", "CONNECTION_EXPIRED", "OUTCOME_UNKNOWN" (calling again is
    safe), "LIST_CUT", "OTHER_PROFILE", or another code of the tool gateway."""

    def __init__(self, code: str, message: str, details: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code, self.details = code, dict(details or {})


class TriggerStatus(BaseModel):
    model_config = ConfigDict(frozen=True)

    state: str  # "on", "starting", "paused", "reconnect", "refused"; events come only while "on"
    reason: str = ""


class Trigger(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str  # AppEvent.trigger.id
    version: int
    type: str  # "GMAIL_NEW_GMAIL_MESSAGE"
    app: str  # "gmail"
    account: str  # the name the person sees
    what: str
    settings: dict[str, Any]  # without those that equal the app's default
    filter: dict[str, Any]
    status: TriggerStatus


def list_triggers() -> tuple[Trigger, ...]:
    """The triggers of this profile, those set up in a chat included; not those of other profiles or agents."""
    answer = _manage(action="read")
    try:
        rows = answer["triggers"]
        mine = tuple(Trigger.model_validate(row) for row in rows if row["agent"]["is_you"])
    except (KeyError, TypeError, ValidationError) as exc:
        raise _unreadable() from exc
    if answer.get("more_triggers") and len(mine) == len(rows):  # the gateway sends this profile's first
        raise TriggerError("LIST_CUT", "This profile has more triggers than one answer holds.")
    return mine


def ensure_trigger(
    type: str, what: str, *, account: str | None = None, settings: Mapping[str, Any] | None = None,
    filter: Mapping[str, Any] | None = None,
) -> Trigger:
    """The trigger with exactly these values, set up if this profile has none. Look at its ``status``: an existing one
    can be paused. ``account`` may be left out while the app has only one."""
    wanted = {"type": type.strip().upper(), "what": what.strip(), "filter": dict(filter or {}),
              "settings": {key: value for key, value in (settings or {}).items() if value is not None}}
    with skill_file_lock(get_hermes_home() / "cache" / "app_triggers.lock"):  # the gateway would save both of two
        before = list_triggers()
        for trigger in before:
            if (wanted.items() <= trigger.model_dump().items()
                    and (account is None or trigger.account.casefold() == account.strip().casefold())):
                return trigger
        try:
            written = Trigger.model_validate(
                _manage(action="write", **wanted, **({"account": account} if account is not None else {})))
        except ValidationError as exc:
            raise _unreadable() from exc
        # Only the answer shows the account's listed name and which settings were defaults: it may have been here.
        same = {"id", "version", "status"}
        for trigger in before:
            if trigger.model_dump(exclude=same) == written.model_dump(exclude=same):
                _manage(action="delete", id=written.id)
                return trigger
        return written


def remove_trigger(id: str) -> None:
    """End a trigger of this profile. One that is gone already is no error. An event that has arrived before can still
    be handed over afterwards."""
    try:
        row = _manage(action="read", id=id)
        try:
            mine = row["agent"]["is_you"]
        except (KeyError, TypeError) as exc:
            raise _unreadable() from exc
        if not mine:  # the gateway would end it: it asks only for the agent, which all its profiles share
            raise TriggerError("OTHER_PROFILE", "This trigger belongs to another profile.")
        _manage(action="delete", id=id)
    except TriggerError as exc:
        if exc.code != "NOT_FOUND":
            raise


def read_event(id: str, contains: str) -> tuple[dict[str, Any], tuple[str, ...]]:
    """The newest event of trigger *id* whose content has *contains*, with the fields that were left out when it was
    delivered, and the ``data_use`` it came with. Empty when there is none or it is too big for one answer."""
    entry = _call(action="read", id=id, events={"contains": contains, "full": True})
    try:
        event = dict(entry["response"]["events"][0]["event"]) if entry["response"]["events"] else {}
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise _unreadable() from exc
    return event, tuple(entry.get("data_use") or ())


def _manage(**arguments: Any) -> Any:
    return _call(**arguments)["response"]


def _call(**arguments: Any) -> dict[str, Any]:
    planned = partition_calls([{"name": _MANAGE, "arguments": arguments}]).remote
    with scoped_session_key(""):
        [entry] = run_remote(planned, None, availability=None, client_factory=None)
    if error := entry.get("error"):
        raise TriggerError(error["code"], error["message"], error)
    answer = entry["response"]
    if isinstance(answer, dict) and answer.get("saved") is False:
        raise TriggerError("NOT_SAVED", answer["error"], answer)
    return entry


def _unreadable() -> TriggerError:
    return TriggerError("INVALID_RESPONSE", "The tool gateway's answer about triggers could not be read.")
