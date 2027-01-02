"""Canonical projections with demonstrated differences from standalone wire."""
from typing import Literal

from .base import JsonValue, Params, Result
from .common import ProfileParams
from .canonical_sessions import CanonicalSessionParams
from .config_free_tier_control import ConfigGetParams, ConfigGetResult, ConfigSetResult
from .groups_bot_relay import (
    BotRelayDeliverResult, GroupsApproveResult, GroupsCreateResult, GroupsRetryResult, RoomMemberInput, RoomParams,
)
from .prompt_voice import AttachedImageResult, ImageAttachBytesParams
from .profiles_vault_complete_foreign_subagents import ProfileCanonicalSession, ProfileRow, ProfilesListResult
from .registry import canonical_method, method


class CanonicalConfigGetResult(ConfigGetResult):
    key: str | None = None
    scope: str | None = None
    options: list[Literal['normal', 'fast', 'auto', 'cold', 'ultrafast']] | None = None


class CanonicalConfigSetParams(ProfileParams):
    """Session controls (``busy`` / ``verbose`` / ``yolo`` / ``show_reasoning`` / ``service_tier``, which
    need ``session_id``) and the TUI's profile preferences (``gateway/session_tui_config.py``;
    ``session_id`` optional). ``model`` is recognised only to be refused with
    ``use_session_mutation_model``: a model pick is the revision-fenced ``session.mutate`` operation,
    never a config write."""

    session_id: str | None = None
    key: str
    value: JsonValue = None
    confirm_expensive_model: bool | None = None
    # ``reasoning`` (``global`` = ``/reasoning --global``) and ``yolo`` (``global`` = approvals.mode).
    scope: Literal['session', 'global'] | None = None


class CanonicalAttachedImageResult(AttachedImageResult):
    mime: str


class CanonicalProfileRow(ProfileRow):
    last_session: ProfileCanonicalSession | None = None


class CanonicalProfilesResult(ProfilesListResult):
    profiles: list[CanonicalProfileRow]


class CanonicalProfilesParams(ProfileParams):
    include_sessions: bool = True


class CanonicalRoomCreateParams(RoomParams):
    name: str
    members: list[RoomMemberInput]


class CanonicalRoomWorkspaceParams(RoomParams):
    event_id: str
    cwd: str


class CanonicalRoomWorkspaceResult(Result):
    workspace: str


method('groups.workspace.set', params=CanonicalRoomWorkspaceParams, result=CanonicalRoomWorkspaceResult,
       doc='Forward a working directory change to the gateway that owns the group chat.')


class CanonicalRoomAttemptParams(RoomParams):
    member_id: str
    task_id: str
    execution_generation: int


class CanonicalRoomApproveParams(CanonicalRoomAttemptParams):
    choice: Literal['once', 'deny']
    request_id: str


class CanonicalBotDeliverParams(Params):
    profile: str | None = None
    message: str
    id: str
    session_id: str | None = None
    author: dict[str, JsonValue] | None = None
    notification_category: str | None = None
    presentation: str | None = None  # 'notice': a producer's (cron's) delivery; none: a person's words


class CanonicalBotCancelParams(Params):
    profile: str | None = None
    id: str
    author_id: str | None = None


class CanonicalBotCancelResult(Result):
    """``gateway/session_bot_cancel.py``: ``cancelled`` (withdrawn before it ran, or its pending
    automatic retry withdrawn), ``stopping`` (its running turn was told to stop), or ``finished``
    (nothing left to cancel); ``receipt_status`` is the delivery receipt's status after it."""

    delivery_id: str
    status: Literal['cancelled', 'stopping', 'finished']
    receipt_status: str


class CanonicalChatMessageParams(Params):
    """One of the user's own chats messages another (``gateway/session_chat_messages.py``)."""

    profile: str | None = None
    id: str
    sender: str
    to: str
    kind: Literal['message', 'ask', 'watch']
    body: str
    wake: bool
    hops: int
    wait_seconds: int


class CanonicalChatMessageResult(Result):
    """``filed_as`` is ``answer`` when the target had asked the sender and this is the reply it is owed; ``state``
    is the target's (``idle``, ``working``, ``waiting_approval``, ``waiting_clarify``, ``paused``); ``woke``: a
    turn was started for it."""

    chat: str
    title: str
    filed_as: Literal['message', 'ask', 'watch', 'answer']
    state: str
    woke: bool


for _name, _params, _result in (
    ('config.get', ConfigGetParams, CanonicalConfigGetResult),
    ('config.set', CanonicalConfigSetParams, ConfigSetResult),
    ('profiles.list', CanonicalProfilesParams, CanonicalProfilesResult),
    ('image.attach_bytes', ImageAttachBytesParams, CanonicalAttachedImageResult),
    ('groups.retry', CanonicalRoomAttemptParams, GroupsRetryResult),
    ('groups.create', CanonicalRoomCreateParams, GroupsCreateResult),
    ('groups.workspace.set', CanonicalRoomWorkspaceParams, CanonicalRoomWorkspaceResult),
    ('groups.approve', CanonicalRoomApproveParams, GroupsApproveResult),
    ('bot_relay.deliver', CanonicalBotDeliverParams, BotRelayDeliverResult),
    # The sender's finalize of a refusal marked ``admitted: false``: the same identity, answered
    # with the id's terminal not-sent receipt or its existing admission (``gateway/session_bot.py``).
    ('bot_relay.settle', CanonicalBotDeliverParams, BotRelayDeliverResult),
    # The sender's own cancel by delivery id, decided on the owner beside its one retry.
    ('bot_relay.cancel', CanonicalBotCancelParams, CanonicalBotCancelResult),
    ('chat_message.send', CanonicalChatMessageParams, CanonicalChatMessageResult),
):
    canonical_method(_name, params=_params, result=_result)
