"""Internal metadata attached to durable conversation messages."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from time import time as wall_time
from typing import overload, Any, List, Mapping, MutableMapping, Optional, TypeVar

from session_rules.reply_media import REPLY_DISPLAY_KEYS
from session_rules.turns import (
    ABSORBED_MESSAGE_UIDS, INFLIGHT_TASK_RESTATEMENT, MERGED_DURABLE_ROWS, MERGED_TURN_PREFIX, MERGED_TURN_SPANS, MESSAGE_UID,
    RETIRED_DURABLE_ROWS, TOOL_CALL_UID, TOOL_CALL_UIDS, TURN_TOKEN, TYPED_ASK, UNNAMED_DURABLE_ROWS, WITHHELD_PROMPT,
    _display_metadata_str, index_tool_call_uids, resolve_tool_call_uid, stamp_message_uid, withheld_prompt_text,
)
from session_rules.voice_transcripts import VOICE_TRANSCRIPT_METADATA_KEY


# These fields describe Hermes' durable record and timeline display, not
# provider-visible message content. The request builder strips them from every
# outgoing copy and the token estimator ignores them: one set, so an estimate
# never prices bytes the provider never receives (an edit's inline_diff in
# display_metadata is ~9KB and would trigger premature compaction).
# Transcript-repair bookkeeping riding on batch rows / live dicts (agent/transcript_repair.py): the
# stored-row CAS digest and the durable row adopted onto the live dict. Never transcript payload.
DB_ROW_SNAPSHOT = "_db_row_snapshot"
CANONICAL_ROW = "_canonical_row"
# Set on a batch row, never a live dict, for a known durable UID or a retry of a locally reserved
# UID. The writer still checks the active row and payload; a copied UID proves nothing.
RESTORED_FROM_STORE = "_restored_from_store"
# Set beside it, on a batch row only, while the reserved write it retries is unacknowledged (any batch:
# the name predates tool-free reservations and stays, being the store's wire key).
TOOL_WRITE_RETRY = "_tool_write_retry"
REPAIR_BOOKKEEPING_FIELDS = frozenset({DB_ROW_SNAPSHOT, CANONICAL_ROW, RESTORED_FROM_STORE, TOOL_WRITE_RETRY})

# The producing turn's token on a row the agent appends during that turn (in memory only): a flush collects the uid
# of a row into ``_current_turn_uids`` only when it carries the current turn's token, never by position or text.
_CURRENT_TURN_TOKEN: ContextVar[Optional[str]] = ContextVar("hermes_current_turn_token", default=None)
PERSISTENCE_ONLY_MESSAGE_FIELDS = frozenset(
    # Membership is the real contract, NOT the leading underscore: the chat-completions transport happens
    # to sweep underscore keys, but turn_context.py pops this set from every outgoing copy and a strict
    # backend 400s on any key it does not know.
    {"timestamp", "display_kind", "display_metadata", "_row_id", "_submit_row_session_id",
     MERGED_TURN_PREFIX, MERGED_TURN_SPANS, TURN_TOKEN, MESSAGE_UID, ABSORBED_MESSAGE_UIDS, TOOL_CALL_UIDS, TOOL_CALL_UID,
     # The alternation repair's row counts: an in-place compaction reads them off the live dict.
     MERGED_DURABLE_ROWS, UNNAMED_DURABLE_ROWS, RETIRED_DURABLE_ROWS}
) | REPAIR_BOOKKEEPING_FIELDS


# Connector data-use requirement on a tool message; persisted inside ``display_metadata``, never sent to a model.
DATA_USE = "data_use"
# Request-local recall ownership (memory_context.recall_spans): set on a request's own copy of a row whose provenance
# attests the recall it injected, carried by merged_user_copy, read by native retention; never sent, never priced.
RECALL_SPANS = "_recall_spans"


def _set_display_metadata_key(message: MutableMapping[str, Any], key: str, value: Any) -> None:
    """Set *key* in *message*'s ``display_metadata`` as a new dict (a non-dict value starts empty)."""
    metadata = message.get("display_metadata")
    message["display_metadata"] = {**(metadata if isinstance(metadata, dict) else {}), key: value}


def data_use_requirement(messages: Any) -> frozenset[str]:
    """The union of ``data_use`` over *messages*: what the model receiving them must guarantee."""
    return frozenset(r for m in messages or () if isinstance(m, Mapping) for r in m.get(DATA_USE) or ())


def merged_user_copy(first: dict, second: dict, content: Any) -> dict:
    """Keep both rows' request requirements without changing the stored history."""
    merged = {**first, "content": content}
    if second.get("_delegated_brief"):
        merged["_delegated_brief"] = True
    if second.get(DATA_USE):
        merged[DATA_USE] = sorted(data_use_requirement((first, second)))
    if RECALL_SPANS in first or RECALL_SPANS in second:
        from agent.memory_context import merged_recall_spans

        merged.pop(RECALL_SPANS, None)  # only the spans this request minted carry over (a foreign value never does)
        if spans := merged_recall_spans(first, second, content):
            merged[RECALL_SPANS] = spans
    return merged


def without_data_use(messages: list) -> list:
    """*messages* with each row's ``data_use`` key dropped (copies only where present): strict wires 400 on it."""
    if not any(isinstance(m, Mapping) and DATA_USE in m for m in messages or ()):
        return messages
    return [{k: v for k, v in m.items() if k != DATA_USE} if isinstance(m, Mapping) and DATA_USE in m else m
            for m in messages]


def stamp_data_use(message: MutableMapping[str, Any], requires: list[str]) -> None:
    """Mark a tool message with its requirement. The ``display_metadata`` copy is the durable one: that
    column already rides every writer, branch and compaction copy, and replay lifts it back (the session store)."""
    if not requires:
        return
    message[DATA_USE] = list(requires)
    _set_display_metadata_key(message, DATA_USE, list(requires))



def stamp_typed_ask(message: MutableMapping[str, Any], text: str) -> None:
    """Record *text* as the ask ``previous_message`` reads for *message*."""
    _set_display_metadata_key(message, TYPED_ASK, text)


def typed_ask_text(message: Any) -> Optional[str]:
    """The typed ask stamped on *message*, else None."""
    return _display_metadata_str(message, TYPED_ASK)


def without_withheld_prompts(messages: Any) -> Any:
    """*messages* with the vetoed text dropped from each row's ``display_metadata`` (copies only where
    one is present), for hand-offs that leave the host with whole row dicts (memory providers)."""
    if not isinstance(messages, list) or not any(withheld_prompt_text(m) is not None for m in messages):
        return messages
    return [
        {**m, "display_metadata": {k: v for k, v in m["display_metadata"].items() if k != WITHHELD_PROMPT}}
        if withheld_prompt_text(m) is not None else m
        for m in messages
    ]


def lift_data_use(message: MutableMapping[str, Any]) -> None:
    """Restore a replayed row's ``data_use`` key from its durable ``display_metadata`` copy."""
    metadata = message.get("display_metadata")
    if isinstance(metadata, dict) and metadata.get(DATA_USE):
        message[DATA_USE] = list(metadata[DATA_USE])


# Reasoning tokens the provider billed for an assistant turn (``usage.*_tokens_details.reasoning_tokens``),
# kept inside ``display_metadata`` so it rides every writer, branch and compaction copy without a column.
# Encrypted reasoning (Codex/xAI ``encrypted_content``, Claude ``signature``) cannot be sized from its
# bytes, but the provider bills its replay as input at almost exactly this count (live A/B: gpt-5.6-sol
# 2,765 reported -> +2,767 billed; claude-opus-5.5 3,959 -> +3,959 while its summary text was ~1,016).
REPLAYED_REASONING_TOKENS = "reasoning_tokens"
# The same count on a per-call request copy: ``build_api_messages`` drops ``display_metadata`` from every
# outgoing copy, so the request estimate would lose it. ``assemble_api_request`` pops this key from the
# request once it is measured; it never reaches a provider.
REQUEST_REASONING_TOKENS = "_replayed_reasoning_tokens"


# The model that wrote an assistant row. A session row names only its CURRENT model, so after ``/model`` or an
# automatic fallback nothing else says who wrote the earlier replies (#174350).
REPLY_MODEL = "model"


def stamp_reply_model(message: MutableMapping[str, Any], model: Any) -> None:
    if isinstance(model, str) and model:
        _set_display_metadata_key(message, REPLY_MODEL, model)


def copied_reply_model(message: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    """The ``display_metadata`` a /branch copy keeps: who wrote the reply, none of the parent's other row state."""
    model = (message.get("display_metadata") or {}).get(REPLY_MODEL)
    return {REPLY_MODEL: model} if model else None


def stamp_reasoning_tokens(message: MutableMapping[str, Any], tokens: Any) -> None:
    """Record *tokens* as the provider-reported reasoning size of assistant *message*. An unknown or
    zero count clears any earlier stamp: it priced reasoning the row no longer carries."""
    if isinstance(tokens, int) and not isinstance(tokens, bool) and tokens > 0:
        _set_display_metadata_key(message, REPLAYED_REASONING_TOKENS, tokens)
        return
    metadata = message.get("display_metadata")
    if isinstance(metadata, dict) and REPLAYED_REASONING_TOKENS in metadata:
        message["display_metadata"] = {k: v for k, v in metadata.items() if k != REPLAYED_REASONING_TOKENS}


def stamped_reasoning_tokens(message: Any) -> int:
    """The provider-reported reasoning size stamped on *message* (stored row or request copy), else 0."""
    if not isinstance(message, Mapping):
        return 0
    value = message.get(REQUEST_REASONING_TOKENS)
    if value is None:
        metadata = message.get("display_metadata")
        value = metadata.get(REPLAYED_REASONING_TOKENS) if isinstance(metadata, Mapping) else None
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def drop_request_reasoning_tokens(messages: Any) -> None:
    """Pop the request-only reasoning count from every request copy in *messages* (in place)."""
    for message in messages if isinstance(messages, list) else ():
        if isinstance(message, dict):
            message.pop(REQUEST_REASONING_TOKENS, None)


# Replay carriers the preflight estimate prices at 0, exactly as the compaction tail walk does (opaque signatures,
# duplicate reasoning copies, ordered sidecars); a mismatch between the two estimates loops compaction.
_UNPRICED_CORE_FIELDS = frozenset({"_anthropic_content_blocks", "reasoning_details", "extra_content",
                                   "bedrock_content_blocks", DATA_USE, REQUEST_REASONING_TOKENS, RECALL_SPANS})


def unpriced_replay_fields() -> frozenset[str]:
    """The core unpriced carriers plus every message carrier key a registered profile declares
    (``ProviderProfile.message_carrier_*``). Resolve once per message, never per key."""
    from agent.reasoning_carriers import declared_carrier_keys

    opaque, text = declared_carrier_keys()
    return _UNPRICED_CORE_FIELDS.union(opaque, text)


@overload
def without_persistence_fields(msg: dict[str, Any]) -> dict[str, Any]: ...
@overload
def without_persistence_fields(msg: Mapping[str, Any]) -> Mapping[str, Any]: ...
def without_persistence_fields(msg: Mapping[str, Any]) -> Mapping[str, Any]:
    """*msg* itself when it carries no persistence-only field, else a shallow copy without them."""
    if PERSISTENCE_ONLY_MESSAGE_FIELDS.isdisjoint(msg):
        return msg
    return {k: v for k, v in msg.items() if k not in PERSISTENCE_ONLY_MESSAGE_FIELDS}


# Producer-owned provenance for the compressor's standalone in-flight-task restatement
# (session_rules.turns.INFLIGHT_TASK_RESTATEMENT). It rides in display_metadata (persisted by the session store,
# popped from every wire copy) so gateway replay can send the row unstamped, as the compaction turn did, and
# transcripts show it once, unframed; a human pasting the header text carries no flag.


def mark_inflight_restatement(msg: MutableMapping[str, Any]) -> None:
    _set_display_metadata_key(msg, INFLIGHT_TASK_RESTATEMENT, True)


# Set by the compressor on a tool row whose body it replaced with a head/tail excerpt because the model had not
# read it yet. A later prune pass must not excerpt the excerpt; the flag, not the row's text, says so: a tool can
# return any text, including the excerpt's own framing lines.
UNREAD_EXCERPT = "unread_excerpt"


def mark_unread_excerpt(msg: MutableMapping[str, Any]) -> None:
    _set_display_metadata_key(msg, UNREAD_EXCERPT, True)


def is_unread_excerpt(msg: Mapping[str, Any]) -> bool:
    metadata = msg.get("display_metadata")
    return isinstance(metadata, Mapping) and metadata.get(UNREAD_EXCERPT) is True


def scaffolding_replay_fields(msg: Mapping[str, Any]) -> dict:
    """The compaction-provenance fields replay keeps (summary flag, restatement flag), else ``{}``. A proactive
    prune re-persists the replayed view, so a dropped flag would get the row stamped on the next replay."""
    metadata = msg.get("display_metadata")
    fields: dict = {"_compressed_summary": True} if msg.get("_compressed_summary") else {}
    if isinstance(metadata, dict) and metadata.get(INFLIGHT_TASK_RESTATEMENT):
        fields["display_metadata"] = {INFLIGHT_TASK_RESTATEMENT: True}
    return fields


def typed_ask_fields(msg: Mapping[str, Any]) -> Optional[dict]:
    """``{TYPED_ASK: ...}`` when *msg* carries the stamp, else None: the only key a row rewrite that backfills
    the stamp writes (merge-patched, so other writers' keys stay as committed)."""
    typed = typed_ask_text(msg)
    return None if typed is None else {TYPED_ASK: typed}


def replay_metadata_fields(msg: Mapping[str, Any]) -> dict:
    """``scaffolding_replay_fields`` plus the typed-ask stamp (``previous_message`` must not read a
    multimodal turn's flattened injected context back), a live-voice row's spoken transcript,
    which in-agent compaction reads (session_rules/voice_transcripts.py::user_row_content), and what a
    reply is shown with (session_rules/reply_media.py), which a compaction writes onto the row's new copy."""
    fields = scaffolding_replay_fields(msg)
    if (typed := typed_ask_text(msg)) is not None:
        fields["display_metadata"] = {**fields.get("display_metadata", {}), TYPED_ASK: typed}
    metadata = msg.get("display_metadata")
    if isinstance(metadata, dict) and isinstance(spoken := metadata.get(VOICE_TRANSCRIPT_METADATA_KEY), str):
        fields["display_metadata"] = {**fields.get("display_metadata", {}), VOICE_TRANSCRIPT_METADATA_KEY: spoken}
    if msg.get("role") == "assistant" and isinstance(metadata, dict) and (
            shown := {key: metadata[key] for key in REPLY_DISPLAY_KEYS if metadata.get(key)}):
        fields["display_metadata"] = {**fields.get("display_metadata", {}), **shown}
    return fields


def replayed_display_fields(msg: Mapping[str, Any]) -> dict:
    """``replay_metadata_fields`` plus the row's own display marks. A compaction writes the replayed view back,
    so a hidden reply or a background notice must still say so there; no request ever carries these fields."""
    marks = {key: msg[key] for key in ("display_kind", "display_metadata") if msg.get(key)}
    return {**replay_metadata_fields(msg), **marks}


def is_compaction_scaffolding(msg: Mapping[str, Any]) -> bool:
    """Compaction sent its summary and restatement rows unstamped; a replay stamp would break the cached prefix."""
    return bool(scaffolding_replay_fields(msg))


_IDENTITY_FIELD_TYPES = ((MESSAGE_UID, str), (ABSORBED_MESSAGE_UIDS, list), (TOOL_CALL_UIDS, dict), (TOOL_CALL_UID, str))


def copy_identity_fields(src: Mapping[str, Any], dst: MutableMapping[str, Any]) -> None:
    """Copy the non-empty identity fields (uid, merge witness, tool-call uids) from *src* onto *dst*: the
    live dict to its flush row, and the committed row back onto the live dict."""
    for key, kind in _IDENTITY_FIELD_TYPES:
        value = src.get(key)
        if isinstance(value, kind) and value:
            dst[key] = kind(value)


def message_identity(msg: MutableMapping[str, Any], *, with_tool_uids: bool = False) -> dict:
    """The identity fields a new row copied from *msg* must carry, minting *msg*'s uid first when it has none:
    a branch/seed copy writes fresh rows from the live dicts the new session keeps using, and a row without
    them would restore with a different uid than the live dict carries. ``with_tool_uids`` only for a copy
    that also carries ``tool_calls`` / ``tool_call_id``; a uid map on a row without its calls pairs nothing."""
    stamp_message_uid(msg)
    identity: dict = {}
    copy_identity_fields(msg, identity)
    if not with_tool_uids:
        identity.pop(TOOL_CALL_UIDS, None)
        identity.pop(TOOL_CALL_UID, None)
    return identity


def tool_call_uid_from_history(messages: list[dict], tool_index: int, owners: dict) -> Optional[str]:
    """Resolve a tool-result dict's uid from the nearest preceding assistant dict in ``messages`` that
    named its ``tool_call_id`` (the cross-flush case: the assistant row landed in an earlier batch).
    ``owners`` memoizes each assistant's (named variants, uid index) across one flush's results, so K
    parallel results of one assistant cost O(K) variant work instead of O(K^2)."""
    tool_call_id = messages[tool_index].get("tool_call_id")
    if not isinstance(tool_call_id, str) or not tool_call_id:
        return None
    from session_rules.turns import tool_result_id_variants

    result_variants = set(tool_result_id_variants(tool_call_id))
    tool_row = messages[tool_index] if isinstance(messages[tool_index], dict) else {}
    tool_name = tool_row.get("tool_name") or tool_row.get("name")
    prior_index = tool_index - 1
    while prior_index >= 0:
        prior = messages[prior_index]
        if not isinstance(prior, dict):
            prior_index -= 1
            continue
        if prior.get("role") == "user":
            return None  # a tool result never pairs across a user turn
        if prior.get("role") != "assistant":
            prior_index -= 1
            continue
        # Collect the full contiguous assistant run ending at prior_index so separate-row and
        # folded-row representations resolve identically.
        run_start = prior_index
        while run_start > 0 and isinstance(messages[run_start - 1], dict) and messages[run_start - 1].get("role") == "assistant":
            run_start -= 1
        cache_key = id(messages[run_start]) if run_start == prior_index else (id(messages[run_start]), id(prior))
        if (entry := owners.get(cache_key)) is None:
            index: dict = {}
            named_acc: set = set()
            for idx_o, offset in enumerate(range(run_start, prior_index + 1)):
                named_acc.update(index_tool_call_uids(index, messages[offset], extend=(idx_o > 0)))
            entry = owners[cache_key] = (frozenset(named_acc), index)
        named, index = entry
        if result_variants.isdisjoint(named):
            prior_index = run_start - 1
            continue
        return resolve_tool_call_uid(index, tool_call_id, tool_name=tool_name)
    return None

_Message = TypeVar("_Message", bound=MutableMapping[str, Any])


def stamp_message_timestamp(
    message: _Message,
    *,
    timestamp: Optional[float] = None,
) -> _Message:
    """Attach a creation timestamp without replacing source-provided time.

    Gateway adapters can supply the platform event time; all other callers use
    the local wall clock. Returns the same mapping for use at append sites.
    """
    if message.get("timestamp") is None:
        message["timestamp"] = wall_time() if timestamp is None else timestamp
    return message


def append_message(
    messages: list[Any],
    message: _Message,
    *,
    timestamp: Optional[float] = None,
) -> _Message:
    """Stamp and append one live transcript message."""
    messages.append(tag_turn_row(stamp_message_timestamp(message, timestamp=timestamp)))
    return message


def begin_turn_token(agent: Any) -> None:
    """A fresh token for the turn ``agent`` starts; rows it appends on this thread carry it (``append_message``)."""
    from session_rules.turns import mint_uid

    agent._current_turn_token = token = mint_uid()
    _CURRENT_TURN_TOKEN.set(token)


@contextmanager
def turn_token_scope() -> Generator[None, None, None]:
    """Scope the running turn's token (``begin_turn_token``) to one turn: the enclosing value is restored after."""
    outer = _CURRENT_TURN_TOKEN.set(_CURRENT_TURN_TOKEN.get())
    try:
        yield
    finally:
        _CURRENT_TURN_TOKEN.reset(outer)


def current_turn_token() -> Optional[str]:
    """The token of the turn running on this thread (captured by code that appends from worker threads)."""
    return _CURRENT_TURN_TOKEN.get()


def tag_turn_row(message: Any, token: Optional[str] = None) -> Any:
    """``message`` marked as produced by the running turn (``token`` or this thread's); a row keeps the first mark."""
    if (token := token or _CURRENT_TURN_TOKEN.get()) and isinstance(message, MutableMapping):
        message.setdefault(TURN_TOKEN, token)
    return message
