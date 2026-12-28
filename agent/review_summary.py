"""Scope and deliver a review's display-only receipt at the owning conversation."""
from __future__ import annotations

import contextvars
import logging
import time
import uuid
import weakref
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReviewOwner:
    session_id: str | None
    scope: Any
    legacy_callback: Any
    event_callback: Any
    callbacks_are_weak: tuple[bool, bool]


REVIEW_OWNER: contextvars.ContextVar[ReviewOwner | None] = contextvars.ContextVar("review_receipt_owner", default=None)


def capture_owner(agent: Any) -> ReviewOwner:
    from agent.agent_init_session import agent_interface
    store = agent_interface(agent)
    callbacks = [getattr(agent, name, None) for name in ("background_review_callback", "background_review_event_callback")]
    weak = []
    for i, callback in enumerate(callbacks):
        # A deferred metadata capture must not re-own the otherwise weak parent.
        use_weak = getattr(callback, "__self__", None) is agent
        if use_weak:
            try:
                callbacks[i] = weakref.WeakMethod(callback)
            except TypeError:
                use_weak = False
        weak.append(use_weak)
    return ReviewOwner(getattr(agent, "session_id", None),
                       store.scope if store is not None and not getattr(agent, "_persist_disabled", False) else None,
                       callbacks[0], callbacks[1], tuple(weak))


def review_owner_matches(owner: ReviewOwner, agent: Any) -> bool:
    from agent.agent_init_session import agent_interface
    if owner.session_id != getattr(agent, "session_id", None):
        return False
    if owner.scope is None:
        return True
    store = agent_interface(agent)
    return store is not None and store.scope == owner.scope


def _callback(owner: ReviewOwner, index: int):
    value = (owner.legacy_callback, owner.event_callback)[index]
    return value() if owner.callbacks_are_weak[index] else value


def publish_review_summary(agent: Any, actions: list[str], *, owner: ReviewOwner | None = None, store: Any = None) -> None:
    if not actions:
        return
    from agent.i18n import t
    summary = " · ".join(dict.fromkeys(actions))
    text = t("display.review.summary_callback", summary=summary)
    owner = owner or REVIEW_OWNER.get() or capture_owner(agent)
    event = {"text": text, "review_id": uuid.uuid4().hex, "timestamp": time.time()}
    # A failed durable write still belongs to the origin, not whichever chat
    # now occupies the callback's live runtime. A resolved compression tip can
    # refine this identity, but never erase it on an append failure.
    if owner.session_id:
        event["stored_session_id"] = owner.session_id
    owns_store = False
    if owner.scope is not None and owner.session_id:
        try:
            from persistence_assembly import open_persistence
            from persistence.core.errors import CompressionClosed
            from persistence.conversation.messages import NewMessage
            if store is None or store.scope != owner.scope:
                store = open_persistence(owner.scope)
                owns_store = True
            for attempt in range(3):
                target = store.lineage.resolve_resume_target(owner.session_id)
                if target:
                    event["stored_session_id"] = target
                try:
                    row_id = store.messages.append(target, NewMessage(
                        role="system", content=text, timestamp=event["timestamp"],
                        display_kind="review_summary", message_uid=event["review_id"],
                        display_metadata={"review_id": event["review_id"], "source_session_id": owner.session_id},
                    ))
                    event.update(row_id=row_id, stored_session_id=target)
                    break
                except CompressionClosed:
                    if attempt == 2:
                        raise
        except Exception:
            logger.warning("Could not persist review receipt", exc_info=True)
        finally:
            if owns_store:
                store.close()
    event["persisted"] = "row_id" in event
    agent._safe_print(t("display.review.summary_cli", summary=summary))
    structured, legacy = _callback(owner, 1), _callback(owner, 0)
    try:
        if callable(structured):
            structured(event)
        elif callable(legacy):
            legacy(text)
    except Exception:
        logger.warning("Could not deliver review receipt", exc_info=True)
