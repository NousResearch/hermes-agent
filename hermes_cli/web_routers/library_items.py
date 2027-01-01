"""The Library's per-chat item cache over HTTP (``hermes_cli.library_items_cache``).

``GET`` answers the items a client extracted earlier, or ``items: null`` with the revision to file them under;
``PUT`` files them. The gateway computes the revision itself, so a list read from a transcript that has since
changed is refused rather than served.
"""

from __future__ import annotations

import hashlib
from typing import Annotated, Literal, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from hermes_cli import library_items_cache as cache
from hermes_cli.web_routers._common import log as _log
from hermes_cli.web_routers.sessions import (
    _NOT_FOUND, _history_session_id, _on_transcript_pool, _resolve_session_id, _serving_profile, _with_db)
from persistence.conversation.messages import TranscriptView

router = APIRouter()

#: The Library's own per-chat and per-value limits (``item-index-snapshot.ts``); a chat past them is not filed.
MAX_ITEMS = 400
MAX_VALUE_CHARS = 2048

_Text = Annotated[str, Field(min_length=1, max_length=MAX_VALUE_CHARS)]


class LibraryItem(BaseModel):
    kind: Literal["image", "file", "link"]
    value: _Text
    label: _Text
    timestamp: float = Field(ge=0, allow_inf_nan=False)
    on_user_device: bool = False
    explicit: bool = False


class LibraryItemsWrite(BaseModel):
    version: int = Field(ge=1)
    revision: str = Field(min_length=1, max_length=128)
    items: list[LibraryItem] = Field(max_length=MAX_ITEMS)
    indexed_count: Optional[int] = Field(None, ge=0)
    last_row_id: Optional[int] = Field(None, ge=0)
    profile: Optional[str] = None


def _revision(store, session_id: str) -> str:
    """Moves with every append, rewind, compaction or in-place rewrite of the rows the Desktop's transcript
    page reads: the DISPLAY set, compaction-archived rows and the lineage across an overflow reset included."""
    found = store.messages.conversation_revision(session_id, include_lineage=True, view=TranscriptView.DISPLAY)
    return hashlib.sha256(repr(found.as_tuple()).encode("utf-8", "surrogatepass")).hexdigest()


def _locate(store, session_id: str, profile: Optional[str]) -> tuple[str, str]:
    """The transcript ``/messages`` would read for *session_id*, and its revision; 404 as that route does."""
    found = _resolve_session_id(store, session_id)
    if not found:
        raise HTTPException(status_code=404, detail=_NOT_FOUND)
    _shown, target = _history_session_id(store, found, _serving_profile(profile))
    return target, _revision(store, target)


@router.get("/api/sessions/{session_id}/library-items")
async def get_library_items(session_id: str, version: int = Query(..., ge=1), profile: Optional[str] = None):
    def _read(store):
        target, revision = _locate(store, session_id, profile)
        entry = cache.read_entry(store.scope.profile_dir, target, version=version, revision=revision) or {}
        return {"revision": revision, "items": entry.get("items"),
                "indexed_count": entry.get("indexed_count"), "last_row_id": entry.get("last_row_id")}

    return await _on_transcript_pool(_with_db, profile, _read, read_only=True)


@router.put("/api/sessions/{session_id}/library-items")
async def put_library_items(session_id: str, body: LibraryItemsWrite, profile: Optional[str] = None):
    owner = body.profile or profile

    def _write(store):
        target, revision = _locate(store, session_id, owner)
        if revision != body.revision:
            raise HTTPException(status_code=409, detail="The chat changed since it was read")
        try:
            cache.write_entry(store.scope.profile_dir, target, body.model_dump(exclude={"profile"}))
        except OSError:
            _log.warning("could not keep the Library items of a chat", exc_info=True)
            return {"stored": False}
        return {"stored": True}

    # The transcript store is only read; the entry is a file of its own.
    return await _on_transcript_pool(_with_db, owner, _write, read_only=True)
