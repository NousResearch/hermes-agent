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
# Fields of the call wrapper itself, in the spellings models use. Beside an empty ``arguments`` they are not
# clearly the tool's parameters, so such a call is read as sent.
_WRAPPER_FIELDS = frozenset({"calls", "id", "type", "index", "function", "parameters", "args", "input"})


def is_no_arguments(raw: object) -> bool:
    """True for every spelling of "no arguments" models and gateways emit for a parameterless
    tool: missing, ``""``/whitespace, and JSON ``null`` (#83937, #159689). A missing required
    param on ``{}`` still surfaces as the tool's own "missing required" hint."""
    return raw is None or (isinstance(raw, str) and raw.strip() in ("", "null"))


def normalize_tool_call_entries(args: dict) -> tuple[list[dict], str | None]:
    """Validate and normalize ``tool_call`` arguments into a non-empty list of
    ``{"name": str, "arguments": dict}`` entries.

    Accepts both the current ``{"calls": [...]}`` shape and the legacy
    ``{"name": ..., "arguments": ...}`` shape (a single call is a batch of one).
    Each entry's ``arguments`` is coerced to a dict (JSON strings parsed,
    ``None`` → ``{}``). An empty or missing ``arguments`` takes the parameters the model put beside
    it instead; a filled one is never merged with them. Returns ``(entries, None)`` or
    ``([], error_message)``.
    """
    raw_calls = args.get("calls")
    if raw_calls is None:
        if not str(args.get("name") or "").strip():
            return [], "tool_call requires 'calls' (an array of {name, arguments})"
        raw_calls = [{k: v for k, v in args.items() if k != "calls"}]
    if isinstance(raw_calls, str):
        # Tolerate the model emitting the batch envelope as a JSON string —
        # mirror the per-entry `arguments` handling below (#114484). strict=False at
        # both sites: models leave literal newlines/tabs inside long string values.
        try:
            raw_calls = json.loads(raw_calls, strict=False)
        except json.JSONDecodeError as e:
            return [], f"tool_call 'calls' is not valid JSON: {e}"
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
            return [], (
                f"tool_call calls[{position}] requires a 'name'. "
                "Resend each entry as {\"name\": \"<tool>\", \"arguments\": {...}}. "
                "If a long arguments payload was cut off, retry with one named call or a smaller body."
            )
        if name in BRIDGE_TOOL_NAMES:
            return [], f"tool_call cannot invoke '{name}' (it is itself a bridge tool)"
        raw_args = raw.get("arguments")
        if is_no_arguments(raw_args):
            # "" / whitespace is how some OpenAI-compatible gateways spell "no arguments" for a
            # parameterless tool (#83937); the loop already treats an empty outer arguments string
            # as {} (turn_tool_validation), and a missing required param still surfaces below via
            # validate_deferred_call_args instead of an opaque JSON parse error.
            raw_args = {}
        if isinstance(raw_args, str):
            try:
                raw_args = json.loads(raw_args, strict=False)
            except json.JSONDecodeError as e:
                return [], f"tool_call calls[{position}].arguments is not valid JSON: {e}"
        if raw_args == {}:
            # Some local models emit an empty (or missing) wrapper while flattening the real parameters to the
            # top level beside ``name``; those must reach the tool instead of ``{}`` (openclaw/openclaw#143729).
            beside = {k: v for k, v in raw.items() if k not in ("name", "arguments")}
            if _WRAPPER_FIELDS.isdisjoint(beside):
                raw_args = beside
        if not isinstance(raw_args, dict):
            return [], f"tool_call calls[{position}].arguments must be an object"
        entries.append({"name": name, "arguments": raw_args})
    return entries, None
