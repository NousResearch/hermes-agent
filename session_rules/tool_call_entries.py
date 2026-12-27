"""The ``tool_call`` bridge vocabulary: reserved names, legacy tool aliases, and the envelope parser.

A module of its own, not part of ``session_rules.recovery``: a v1.0.8 gateway or kanban worker still
running when ``hermes update`` replaces the files keeps its old ``recovery`` in memory, then loads
``tools.calls`` from the new files on its next tool call. Names added to ``recovery`` are missing there
and the ImportError kills the live turn; a module that release never had is read fresh from disk.
"""
import json

TOOL_SEARCH_NAME = "tool_search"
TOOL_DESCRIBE_NAME = "tool_describe"
TOOL_CALL_NAME = "tool_call"
BRIDGE_TOOL_NAMES = frozenset({TOOL_SEARCH_NAME, TOOL_DESCRIBE_NAME, TOOL_CALL_NAME})
# Legacy tool-name aliases accepted at every dispatch seam (single owner shared with replay matching).
LEGACY_TOOL_ALIASES: dict[str, str] = {
    "todo": "todo_list", "cronjob": "cronjob_manage", "process": "process_manage",
    "tour": "gui_tour", "tip": "show_tip",
}


def normalize_tool_call_entries(args: dict | list) -> tuple[list[dict], str | None]:
    """Validate and normalize ``tool_call`` arguments into a non-empty list of
    ``{"name": str, "arguments": dict}`` entries.

    Accepts the advertised batch shape ``{"calls": [...]}``, the legacy
    ``{"name": ..., "arguments": ...}`` shape (a single call is a batch of one),
    and a bare list (the model emits the calls array directly, dropping the
    ``{"calls": ...}`` envelope — #122711 routing tolerance).
    Each entry's ``arguments`` is coerced to a dict (JSON strings parsed,
    ``None`` → ``{}``). Returns ``(entries, None)`` or ``([], error_message)``.
    """
    if isinstance(args, list):
        # Bare-list batch shape: the model emits the calls array directly, dropping
        # the {"calls": ...} envelope -- treat the list itself as the calls array
        # (#122711 routing tolerance).
        raw_calls = args
    else:
        raw_calls = args.get("calls")
        if raw_calls is None:
            # Legacy single shape.
            if not str(args.get("name") or "").strip():
                return [], "tool_call requires 'calls' (an array of {name, arguments})"
            raw_calls = [{"name": args.get("name"), "arguments": args.get("arguments")}]
    if isinstance(raw_calls, str):
        # Tolerate the model emitting the batch envelope as a JSON string —
        # mirror the per-entry `arguments` handling below (#114484). Repair via
        # the native path's _repair_tool_call_arguments (close unclosed
        # structures, strip trailing commas) so the bridge is never stricter
        # than the native path (#122711). The envelope must still parse to a
        # list; a garbage envelope (repair yields the "{}" sentinel) keeps the
        # clear "not valid JSON" rejection.
        try:
            raw_calls = json.loads(raw_calls, strict=False)
        except json.JSONDecodeError as first_err:
            # Lazy import: a top-level import would close the cycle
            # tool_call_entries → message_sanitization → message_metadata → turns
            # → recovery → tool_call_entries (recovery imports this module's names
            # at top level). The native-path repair primitive is only needed on this
            # rare malformed-envelope path, so resolve it at call time (#122711).
            from agent.message_sanitization import _repair_tool_call_arguments

            repaired = _repair_tool_call_arguments(raw_calls, "calls")
            try:
                parsed = json.loads(repaired, strict=False)
            except json.JSONDecodeError:
                return [], f"tool_call 'calls' is not valid JSON: {first_err}"
            if not isinstance(parsed, list):
                return [], f"tool_call 'calls' is not valid JSON: {first_err}"
            raw_calls = parsed
    if isinstance(raw_calls, dict):
        raw_calls = [raw_calls]
    if not isinstance(raw_calls, list) or not raw_calls:
        return [], "tool_call 'calls' must be a non-empty array of {name, arguments}"

    entries: list[dict] = []
    for position, raw in enumerate(raw_calls):
        if not isinstance(raw, dict):
            return [], f"tool_call calls[{position}] must be an object with 'name' and 'arguments'"
        name = str(raw.get("name") or "").strip()
        if not name:
            return [], f"tool_call calls[{position}] requires a 'name'"
        if name in BRIDGE_TOOL_NAMES:
            return [], f"tool_call cannot invoke '{name}' (it is itself a bridge tool)"
        raw_args = raw.get("arguments")
        if raw_args is None or (isinstance(raw_args, str) and not raw_args.strip()):
            # "" / whitespace is how some OpenAI-compatible gateways spell "no arguments" for a
            # parameterless tool (#83937); the loop already treats an empty outer arguments string
            # as {} (turn_tool_validation), and a missing required param still surfaces below via
            # validate_deferred_call_args instead of an opaque JSON parse error.
            raw_args = {}
        if isinstance(raw_args, str):
            try:
                # Per-entry arguments: fail-closed (no repair). Structural repair at
                # this level would complete truncated content into misleadingly valid
                # JSON (e.g., '{"todos": [' → '{"todos": []}'), turning a detectable
                # parse error into a destructive empty write. The schema validation
                # layer (validate_deferred_call_args) surfaces missing required params
                # as structured errors — the repair function must not bypass it.
                raw_args = json.loads(raw_args, strict=False)
            except json.JSONDecodeError as e:
                return [], f"tool_call calls[{position}].arguments is not valid JSON: {e}"
        if not isinstance(raw_args, dict):
            return [], f"tool_call calls[{position}].arguments must be an object"
        entries.append({"name": name, "arguments": raw_args})
    return entries, None
