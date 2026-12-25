"""A connection operation as events and calls, for whoever has no ``card`` for it: the Connectors page, whose
operations belong to the account, and clients of a chat that draw no cards (``tools/connectors/event_clients.py``).

In a chat the operation is the ``connect`` card (``tools/cards/connect.py``), which owns the row types. Shapes are
typed from ``tools/connectors/operation.py`` (``_snapshot_locked``) and ``tui_gateway/methods_connectors.py``
(``_operation_view``, ``_connection_update``); every frame carries the full target snapshot.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from tools.cards.connect import ConnectionDisplay, ConnectionOperationTarget, ConnectionTargetState

from .base import Params, Payload, Result, WireEnum
from .common import ConnectorOwner, ProfileParams
from .registry import event, method


class ConnectionActor(WireEnum):
    """``tools/connectors/contract.py::Actor``."""

    user = "user"
    backend_watcher = "backend_watcher"
    clock = "clock"


class ConnectionSettleReason(WireEnum):
    """``tools/connectors/contract.py::SettleReason``."""

    all_resolved = "all_resolved"
    continue_ = "continue"
    deadline = "deadline"
    interrupt = "interrupt"


class ConnectionRequestPayload(Payload):
    """``event_clients.request_payload``: a Connect card for a client that draws none; also the ``pending_connection``
    a resume restores it from."""

    # The card this repeats. A client that draws cards has it already and ignores the frame.
    card_id: str
    op_id: str
    # Monotonic write counter for the operation; a frame whose seq is not higher than the one the
    # renderer holds is older and moves no row.
    seq: int
    deadline_at: float
    timeout_seconds: float
    targets: list[ConnectionOperationTarget]
    # The model's id for the call that opened the operation; the card binds to that tool row only.
    tool_call_id: str | None = None
    # Present on a display operation, which has no targets.
    display: ConnectionDisplay | None = None


event("connection.request", ConnectionRequestPayload,
      doc="A Connect card opened on this session, for clients that do not draw cards.")


class ConnectionOperationStatus(Result):
    """``methods_connectors._operation_view``: the operation's full snapshot."""

    op_id: str
    seq: int
    deadline_at: float
    settled: bool
    settled_at: float | None = None
    settled_by: ConnectionSettleReason | None = None
    targets: list[ConnectionOperationTarget]


class ConnectionUpdatePayload(ConnectionOperationStatus, Payload):
    """``methods_connectors._connection_update``: one target transition (``target``/``from``/``to``/
    ``actor``) or the settlement (none of those), with the full snapshot."""

    owner: ConnectorOwner
    # On a chat's operation: the card this repeats (see ``ConnectionRequestPayload``).
    card_id: str | None = None
    target: str | None = None
    from_: ConnectionTargetState | None = Field(default=None, alias="from")  # ``from`` is a keyword
    to: ConnectionTargetState | None = None
    actor: ConnectionActor | None = None
    detail: str | None = None

event("connection.update", ConnectionUpdatePayload,
      doc="One transition or the settlement of an open connection operation.")


class ConnectionOperationParams(ProfileParams):
    owner: ConnectorOwner
    op_id: str


method("connectors.operation.status", params=ConnectionOperationParams, result=ConnectionOperationStatus,
       doc="The current snapshot of one open session or account operation.")


class ConnectionWakeResult(Result):
    status: Literal["ok"]


method("connectors.operation.wake", params=ConnectionOperationParams, result=ConnectionWakeResult,
       doc="The browser leg came back (hermes://connections/done): read the accounts now, not at the next tick.")


class ConnectionAnswerStatus(WireEnum):
    """What the user said about one row."""

    approved = "approved"
    skipped = "skipped"


class ConnectionAnswerTarget(Params):
    """One row's answer from the card. ``env`` carries the credential values an install asked for
    through ``required_env``."""

    name: str
    status: ConnectionAnswerStatus
    detail: str | None = None
    env: dict[str, str] | None = None


class ConnectionAnswer(Params):
    """The card's answer: per-target outcomes and an optional Continue
    (``settled_by: "continue"``). Settlement is derived from target states afterwards."""

    targets: list[ConnectionAnswerTarget] = Field(default_factory=list)
    settled_by: ConnectionSettleReason | None = None
    # A display card answered by the user's words typed in the composer; it settles the card like Continue.
    said: str | None = None

    def rows(self) -> list[tuple[str, dict[str, str] | None]]:
        """Each answered row with the values to run it with, or None for a skipped one."""
        return [(target.name, (target.env or {}) if target.status == ConnectionAnswerStatus.approved else None)
                for target in self.targets]


class ConnectionRespondParams(ConnectionOperationParams):
    result: ConnectionAnswer


class ConnectionRespondResult(Result):
    status: Literal["ok"]
    settled: bool


method("connection.respond", params=ConnectionRespondParams, result=ConnectionRespondResult,
       doc="Per-target outcomes from the card, and an optional Continue.")
