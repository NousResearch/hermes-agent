"""The worker family's shared vocabulary: the execution-id grammar, the message fields the worker wire carries, the row annotation keys, the names of the ``model_config`` keys a worker writes, the sidecar and constructor key sets and the receipt bounds.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

__all__ = [
    "ADMISSION_WORKER_PREFIX",
    "ANTHROPIC_REJECTED_THINKING_MODEL_CONFIG_KEY",
    "CHILD_SEPARATOR",
    "CODEX_THREAD_ID_MODEL_CONFIG_KEY",
    "CONTEXT_ROUTE_MODEL_CONFIG_KEY",
    "FALLBACK_PROBE_AT_MODEL_CONFIG_KEY",
    "HANDOFF_MESSAGE_FIELDS",
    "PREPARED_SUMMARY_MODEL_CONFIG_KEY",
    "PROACTIVE_PRUNE_COLD_CREDIT_MODEL_CONFIG_KEY",
    "PROACTIVE_PRUNE_REARM_MODEL_CONFIG_KEY",
    "REASONING_REJECTED_CARRIERS_MODEL_CONFIG_KEY",
    "RECEIPT_ANNOTATION_PAGE_BYTES",
    "RECEIPT_PAYLOAD_MAX_BYTES",
    "RECEIPT_RESULT_MAX_BYTES",
    "ROW_ANNOTATION_KEYS",
    "SIDECAR_KEYS",
    "TOOL_CALL_ID_MAX_CHARS",
    "USAGE_ANCHOR_MODEL_CONFIG_KEY",
    "WORKER_CONSTRUCTOR_CONFIG_KEYS",
    "WORKER_MESSAGE_FIELDS",
    "WORKTREES_MODEL_CONFIG_KEY",
    "admission_id_from_worker_execution_id",
    "admission_worker_execution_id",
    "row_annotations",
]

#: A delegated child's execution id is its parent's id, this separator and a random suffix, so every descendant of an execution shares one id prefix.
CHILD_SEPARATOR = "/child:"

#: The execution id of the one worker an admission reserves is this prefix and the admission id. The worker's delegated children share the prefix, so a rule about all of them tests the prefix, never the parser.
ADMISSION_WORKER_PREFIX = "admission-worker:"

#: The persistence-only keys every persisted message dict may carry (agent/message_metadata.py:42-52): row identity, repair bookkeeping and the alternation repair's row counts.
_PERSISTENCE_ONLY_FIELDS = frozenset({
    "timestamp", "display_kind", "display_metadata", "_row_id", "_submit_row_session_id", "_merged_turn_prefix",
    "message_uid", "_absorbed_message_uids", "_tool_call_uids", "_tool_call_uid",
    "_merged_durable_rows", "_unnamed_durable_rows", "_retired_durable_rows",
    "_db_row_snapshot", "_canonical_row", "_restored_from_store", "_tool_write_retry",
})

#: The keys a transcript row on the worker wire may carry; the owner refuses any other key.
WORKER_MESSAGE_FIELDS = frozenset({
    "role", "content", "tool_name", "tool_calls", "tool_call_id", "token_count",
    "finish_reason", "reasoning", "reasoning_content", "reasoning_details",
    "codex_reasoning_items", "codex_message_items", "platform_message_id", "message_id",
    "observed", "effect_disposition", "_compressed_summary", "timestamp", "api_content",
    "display_kind", "display_metadata", "_row_id", "_canonical_content", "_db_row_snapshot", "_canonical_row", "data_use",
}) | _PERSISTENCE_ONLY_FIELDS | {"_absorbed_row_ids"}

#: Compaction and publication handoff rows also carry the summary's user-turn flag.
HANDOFF_MESSAGE_FIELDS = WORKER_MESSAGE_FIELDS | {"_compressed_summary_has_user_turn"}

#: The row state the owner stamps on each written message and returns to the worker, ``None`` meaning absent.
ROW_ANNOTATION_KEYS = ("_row_id", "timestamp", "_db_row_snapshot", "_canonical_row", "message_uid", "_tool_call_uids", "_tool_call_uid")

# Each ``model_config`` key that code running in a managed worker writes is named here once, and its writer
# imports the name, so a new worker-written key is added where SIDECAR_KEYS is built. A key written under any
# other name is refused by the owner and fails the worker.
USAGE_ANCHOR_MODEL_CONFIG_KEY = "_usage_anchor"
# The route the session's last API call ran on (model, provider, base_url): an idle reader's endpoint, which
# the runtime resolver chose with credentials and env no reader without a turn should repeat.
CONTEXT_ROUTE_MODEL_CONFIG_KEY = "_context_route"
PROACTIVE_PRUNE_REARM_MODEL_CONFIG_KEY = "_proactive_prune_rearm_tokens"
PROACTIVE_PRUNE_COLD_CREDIT_MODEL_CONFIG_KEY = "_proactive_prune_cold_credit"
ANTHROPIC_REJECTED_THINKING_MODEL_CONFIG_KEY = "_anthropic_rejected_thinking"
WORKTREES_MODEL_CONFIG_KEY = "_worktrees"
FALLBACK_PROBE_AT_MODEL_CONFIG_KEY = "_fallback_probe_at"
CODEX_THREAD_ID_MODEL_CONFIG_KEY = "codex_thread_id"
REASONING_REJECTED_CARRIERS_MODEL_CONFIG_KEY = "reasoning_rejected_carriers"
# The completed summary a closing chat's prepared compaction saved for the session's next agent
# (agent/compaction/modes/prepared.py): restored once, then deleted with a {key: None} patch.
PREPARED_SUMMARY_MODEL_CONFIG_KEY = "_prepared_compaction_summary"

#: The ``model_config`` keys a worker may patch (``patch_session_sidecars`` and a compaction's ``model_config_patch``).
SIDECAR_KEYS = frozenset({
    USAGE_ANCHOR_MODEL_CONFIG_KEY, CONTEXT_ROUTE_MODEL_CONFIG_KEY, PROACTIVE_PRUNE_REARM_MODEL_CONFIG_KEY,
    PROACTIVE_PRUNE_COLD_CREDIT_MODEL_CONFIG_KEY, ANTHROPIC_REJECTED_THINKING_MODEL_CONFIG_KEY,
    WORKTREES_MODEL_CONFIG_KEY, FALLBACK_PROBE_AT_MODEL_CONFIG_KEY, CODEX_THREAD_ID_MODEL_CONFIG_KEY,
    REASONING_REJECTED_CARRIERS_MODEL_CONFIG_KEY, PREPARED_SUMMARY_MODEL_CONFIG_KEY,
})

#: The ``model_config`` keys the worker's constructor upsert accepts.
WORKER_CONSTRUCTOR_CONFIG_KEYS = frozenset({"max_iterations", "max_tokens", "reasoning_config", "yolo_mode"})

#: The largest encoded payload one worker receipt accepts. A prune or compaction hands the whole
#: kept transcript over in one receipt, so this bounds a real session, not one message: it stays well
#: inside the owner listener's frame cap (384 MiB, ``hermes_cli/web_server_boundary.py``) and the
#: worker journal holds two such entries (``agent/runtime_session_store.py``). No row-count cap: a
#: long transcript is no larger for having more rows (#150588).
RECEIPT_PAYLOAD_MAX_BYTES = 64 * 1024 * 1024

#: The largest stored result one worker receipt may commit. The reply carries one annotation per row
#: (identity, digest and possibly the stored row), so it is not bounded by the request: the owner
#: measures it inside the receipt transaction and refuses (``receipt_result_too_large``) before
#: anything commits. It is the worker's receive cap (the owner listener's 384 MiB frame) less 8 MiB
#: for the reply's envelope, so no reply the worker could receive before is refused now.
RECEIPT_RESULT_MAX_BYTES = 376 * 1024 * 1024

#: A receipt's per-row annotations travel inline up to this many encoded bytes. A longer list (one
#: per row of a long append or archive) is committed in pages beside the receipt, in its own
#: transaction, and the reply carries only ``annotation_pages`` / ``annotation_count``; the worker
#: reads the pages back with ``receipt.annotations`` (one page per receipt). The reply is then the
#: same size however many rows the batch had.
RECEIPT_ANNOTATION_PAGE_BYTES = 4 * 1024 * 1024

#: The largest ``tool_call_id`` a ``tool.dispatch`` receipt accepts. OpenAI-compatible proxies such as
#: LiteLLM embed opaque provider reasoning signatures (e.g. Gemini ``__thought__`` base64 payloads,
#: often 1–22+ KiB) inside ``tool_call_id``, so it cannot share the generic 1024-character text cap.
TOOL_CALL_ID_MAX_CHARS = 1_048_576


def admission_worker_execution_id(admission_id: str) -> str:
    """The execution id of the worker reserved for ``admission_id``."""
    return ADMISSION_WORKER_PREFIX + admission_id


def admission_id_from_worker_execution_id(execution_id: str) -> Optional[str]:
    """The admission an execution id was reserved for, else None: another kind of worker, or a delegated child, which runs under its parent's admission but was never admitted itself."""
    if not execution_id.startswith(ADMISSION_WORKER_PREFIX) or CHILD_SEPARATOR in execution_id:
        return None
    return execution_id[len(ADMISSION_WORKER_PREFIX):] or None


def row_annotations(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The annotation of each written message dict: its :data:`ROW_ANNOTATION_KEYS` values, ``None`` where absent."""
    return [{key: message.get(key) for key in ROW_ANNOTATION_KEYS} for message in messages]
