"""A TUI turn's claim on ``running`` (``session["_turn_claim"]``) and the per-turn state it owns.

The user's Stop cancels the claim (it is an ``InterruptScope``) and never frees ``running``: only the claim's
owner releases it. Whatever the turn took when it claimed belongs to the claim, so a turn that ends before
its body runs (``prompt_turn._settle_unstarted_turn``) settles exactly that, before ``running`` is released,
and never anything staged for the next prompt since.
"""

from __future__ import annotations

from typing import Any, Callable

from agent.interrupt_scope import InterruptScope

#: ``moa_restore`` when no /moa one-shot was pending at claim time (a pending restore may itself be None).
_ABSENT: Any = object()


class TurnClaim(InterruptScope):
    """Built under ``history_lock`` in the same step that sets ``running``.

    - ``images`` / ``media``: what a prompt.submit took from staging (None: the gate reads staging itself).
    - ``one_turn_restore`` / ``moa_restore``: the one-shot model and /moa restores pending at claim time, by
      identity: one requested after this claim (after a Stop) belongs to the next turn.
    - ``terminal_callback``: a hosted room's receipt. ``auto_continue``: ``(attempt, original prompt)`` for the
      crash marker. ``start_text``: the human text ``message.start`` shows for a drained batch with notes.
      ``loop_tick``: the /loop manager whose fired tick this turn answers. ``unready_error``: why the agent is
      still missing (a build wait that gave up), the error the admission gate ends this turn with if it is.
    """

    def __init__(self, session: dict | None = None, *, take_attachments: bool = False) -> None:
        """``session``: a user prompt's claim (prompt.submit, a drained batch), which owns the one-shots pending
        now. A synthesized turn (notification, heartbeat, goal follow-up, auto-continue) passes none: the user
        armed those for their own next prompt."""
        super().__init__()
        self.images: list[str] | None = None
        self.media: list[str] | None = None
        self.one_turn_restore: Any = None
        self.moa_restore: Any = _ABSENT
        self.terminal_callback: Callable[[dict[str, Any]], None] | None = None
        self.auto_continue: tuple[int, Any] | None = None
        self.start_text: Any = None
        self.loop_tick: Any = None
        self.unready_error: str | None = None
        if session is None:
            return
        self.own_one_shots(session)
        if take_attachments:
            self.images = list(session.get("attached_images") or ())
            self.media = list(session.get("attached_media") or ())
            session["attached_images"] = []
            session["attached_media"] = []

    @staticmethod
    def one_shot_marks(session: dict) -> tuple[Any, Any]:
        """The one-shot restores pending now, for ``own_one_shots(armed_before=...)``."""
        return session.get("one_turn_model_restore"), session.get("moa_one_shot_restore", _ABSENT)

    def own_one_shots(self, session: dict, *, armed_before: tuple[Any, Any] = (None, _ABSENT)) -> None:
        """Under ``history_lock``: own the one-shot model / MoA restores pending now, except those already pending
        at ``armed_before`` (``one_shot_marks``): a /loop command's own override, never the user's."""
        one_turn, moa = self.one_shot_marks(session)
        self.one_turn_restore = None if one_turn is armed_before[0] else one_turn
        self.moa_restore = _ABSENT if moa is armed_before[1] else moa

    def take_attachments(self) -> list[str] | None:
        """The attachments this claim took, handed to its turn once (images, then audio/video)."""
        if self.images is None and self.media is None:
            return None
        taken = [*(self.images or ()), *(self.media or ())]
        self.images = self.media = []
        return taken

    def hand_back_attachments(self, session: dict) -> None:
        """Under ``history_lock``: a refused turn returns what it took, ahead of anything staged since."""
        for key, taken in (("attached_images", self.images), ("attached_media", self.media)):
            if taken:
                session[key] = [*taken, *(session.get(key) or ())]
        self.images = self.media = []

    def take_one_shot_restores(self, session: dict) -> tuple[Any, tuple[Any] | None]:
        """Under ``history_lock``: pop the one-shot restores this claim captured, while they are still the same
        objects. Returns ``(one_turn_restore or None, (moa_restore,) or None)``."""
        one_turn = None
        if self.one_turn_restore is not None and session.get("one_turn_model_restore") is self.one_turn_restore:
            one_turn = session.pop("one_turn_model_restore")
        moa = None
        if self.moa_restore is not _ABSENT and session.get("moa_one_shot_restore", _ABSENT) is self.moa_restore:
            moa = (session.pop("moa_one_shot_restore"),)
        return one_turn, moa
