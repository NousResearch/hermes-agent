"""Skill write-origin provenance: a ContextVar separating background-review skill writes from foreground
user-directed writes (the curator only curates skills the self-improvement review fork created; skills a user
asked for belong to the user). run_agent.py binds the origin before each tool loop, mirroring
AIAgent._memory_write_origin: ``token = set_current_write_origin(...)`` / ``reset_current_write_origin(token)``."""

import contextvars
from contextlib import contextmanager
from typing import Iterator

_write_origin: contextvars.ContextVar[str] = contextvars.ContextVar("skill_write_origin", default="foreground")
BACKGROUND_REVIEW = "background_review"  # sentinel used by run_agent._spawn_background_review


def set_current_write_origin(origin: str) -> contextvars.Token[str]:
    return _write_origin.set(origin or "foreground")


def reset_current_write_origin(token: contextvars.Token[str]) -> None:
    _write_origin.reset(token)


def get_current_write_origin() -> str:
    """"foreground" for any regular agent (CLI, gateway, cron, subagent); "background_review" for the review fork."""
    return _write_origin.get()


def is_background_review() -> bool:
    return get_current_write_origin() == BACKGROUND_REVIEW


_curator_archives: contextvars.ContextVar[dict[str, str] | None] = contextvars.ContextVar(
    "curator_archives", default=None)


def is_curator_consolidation() -> bool:
    return _curator_archives.get() is not None


@contextmanager
def capture_curator_archives() -> Iterator[dict[str, str]]:
    """Share successful archive records with the consolidation fork's tool workers."""
    archives: dict[str, str] = {}
    token = _curator_archives.set(archives)
    try:
        yield archives
    finally:
        _curator_archives.reset(token)


def record_curator_archive(source: str, umbrella: str) -> None:
    archives = _curator_archives.get()
    if archives is not None:
        # A skill can be restored and archived again. Keep the latest event in order.
        archives.pop(source, None)
        archives[source] = umbrella


# Attendedness is orthogonal to origin: an explicit ``/refine`` fork IS a background review (every
# curator / skill-ledger / approval guard keyed on ``is_background_review()`` must still apply), but a
# user asked for it, so the unattended-only memory delete gate (#105921) does not.
_review_attended: contextvars.ContextVar[bool] = contextvars.ContextVar("review_attended", default=False)


def set_review_attended(attended: bool) -> contextvars.Token[bool]:
    return _review_attended.set(bool(attended))


def reset_review_attended(token: contextvars.Token[bool]) -> None:
    _review_attended.reset(token)


def is_unattended_review() -> bool:
    return is_background_review() and not _review_attended.get()
