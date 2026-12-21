"""Todo tool: in-memory, revisioned task list for multi-step work. State lives on the
AIAgent (one per session), is re-injected after context compression, and every write bumps
a monotonic revision so UI clients can reject stale updates. One ``todo_list`` tool: pass
``todos`` to write, omit to read; every call returns the full list. No system-prompt mutation."""

import json
from typing import Any, Dict, List, Optional

VALID_STATUSES = {"pending", "in_progress", "completed", "cancelled"}
# Targeted operations (TodoStore.apply_op); writing ``todos`` stays the way to lay out a plan.
TODO_OPS = ("start", "done", "drop", "append", "view")
# The list is re-read after every compression (format_for_injection), so unbounded
# content/count would defeat the compression it rides through. Caps apply equally to
# model-authored items and caller-replayed API history.
MAX_TODO_CONTENT_CHARS = 4000
MAX_TODO_ITEMS = 256
# Max single todo tool-result payload accepted during history hydration, so a forged
# oversized result is dropped before parsing (AIAgent._hydrate_todo_store).
MAX_TODO_RESULT_CHARS = 512_000
_TRUNCATION_MARKER = "… [truncated]"
# Persisted as ordinary message content; ContextCompressor keys on this stable header to
# tell the synthetic post-compaction row from a real user message.
TODO_INJECTION_HEADER = "[Your active task list was preserved across context compression]"
# Closes a folded snapshot block (after any skill-reload notice), so stripping a stale block keeps user
# text merged after it (agent/conversation_compression_todo.py).
TODO_INJECTION_FOOTER = "[End of preserved task list]"
_STATUS_MARKERS = {"completed": "[x]", "in_progress": "[>]", "pending": "[ ]", "cancelled": "[~]"}
_ACTIVE_STATUSES = {"pending", "in_progress"}


class TodoStore:
    """In-memory todo list, one per AIAgent. List position is priority; items are
    ``{id, content, status, parent?}`` — ``parent`` nests a subtask."""

    def __init__(self):
        self._items: list[dict[str, str]] = []
        self._revision = 0

    def _fresh_items(self, todos: list[dict[str, Any]]) -> list[dict[str, str]]:
        """Validate, dedupe and order a whole new list (replace / restore)."""
        return self._normalize_order([self._validate(t) for t in self._dedupe_by_id(todos)])

    def write(self, todos: list[dict[str, Any]], merge: bool = False) -> list[dict[str, str]]:
        """Replace the list (default) or merge by id; returns the full list after writing.
        Raises ValueError (leaving the list untouched) if any item is invalid."""
        return self.write_with_overflow(todos, merge)[0]

    def write_with_overflow(self, todos: list[dict[str, Any]], merge: bool) -> tuple[list[dict[str, str]], int]:
        """Count omitted entries after merging and deduplication, before enforcing the store bound."""
        before = self.read()
        try:
            if merge:
                self._merge(todos)
            else:
                self._items = self._fresh_items(todos)
        except ValueError:
            self._items = before  # rejected write must not leave a partial list behind
            raise
        requested = len(self._items)
        self._settle()
        if self._items != before:
            self._revision += 1
        return self.read(), requested - len(self._items)

    def _settle(self) -> None:
        """Trim and sanitize the list; shared by write() and restore() so a restored snapshot can't
        carry a dangling parent or cycle that hides its items from format_for_injection."""
        del self._items[MAX_TODO_ITEMS:]  # keep the priority head; replays can't grow unbounded
        self._sanitize_parents(self._items)

    def _merge(self, todos: list[dict[str, Any]]) -> None:
        """Update existing items only in the fields provided; append new ones (validated)."""
        existing = {item["id"]: item for item in self._items}
        for t in self._dedupe_by_id(todos):
            item_id = str(t.get("id", "")).strip()
            if not item_id:
                continue  # can't merge without an id
            cur = existing.get(item_id)
            if cur is None:
                validated = self._validate(t)
                existing[validated["id"]] = validated
                self._items.append(validated)
                continue
            if t.get("content"):
                cur["content"] = self._cap_content(str(t["content"]).strip())
            if t.get("status") and str(t["status"]).strip().lower() in VALID_STATUSES:
                cur["status"] = str(t["status"]).strip().lower()
            if "parent" in t:
                parent = str(t["parent"] or "").strip()
                if parent:
                    cur["parent"] = parent
                else:
                    cur.pop("parent", None)
        # Rebuild preserving original order for existing items (first occurrence wins).
        rebuilt = {item["id"]: existing.get(item["id"], item) for item in self._items}
        self._items = self._normalize_order(list(rebuilt.values()))

    def read(self) -> list[dict[str, str]]:
        return [item.copy() for item in self._items]

    def apply_op(self, op: Any, task: Any = None, items: Any = None,
                 parent: Any = None) -> tuple[list[dict[str, str]], list[str]]:
        """One targeted change without re-sending the list -> ``(full list, errors)``.

        ``start`` one item, ``done``/``drop`` one or more, ``append`` new pending items, ``view``.
        ``task`` names items by id or exact text. Any error changes nothing (a retry never meets a
        half-applied list). After ``done``/``drop`` with nothing in progress, the first pending
        item (list order) starts."""
        op = str(op or "").strip().lower()
        if op not in TODO_OPS:
            return self.read(), [f"Unknown op {op!r}; use one of {', '.join(TODO_OPS)}"]
        if op == "view":
            return self.read(), []
        working, errors = self.read(), []
        if op == "append":
            texts = _string_list(items)
            parent_id = str(parent or "").strip()
            if not texts:
                return self.read(), ["append needs items: a list of task texts"]
            if parent_id and parent_id not in {i["id"] for i in working}:
                return self.read(), [f"Parent {parent_id!r} not found"]
            seen_text, used_ids = {i["content"] for i in working}, {i["id"] for i in working}
            for text in texts:
                content = self._cap_content(text)
                if content in seen_text:
                    errors.append(f"Task {content!r} already exists")
                    continue
                new_id = _next_free_id(used_ids)
                used_ids.add(new_id)
                seen_text.add(content)
                working.append({"id": new_id, "content": content, "status": "pending",
                                **({"parent": parent_id} if parent_id else {})})
        else:
            targets = _string_list(task)
            if not targets:
                errors.append(f"{op} needs task: an item id or its exact text")
            elif op == "start" and len(targets) > 1:
                errors.append("start takes a single task: only one item can be in progress")
            hits = []
            for target in targets:
                hit, err = _resolve_item(working, target)
                errors.extend([err] if err else [])
                hits.extend([hit] if hit is not None else [])
            if not errors:
                if op == "start":
                    for item in working:
                        if item["status"] == "in_progress":
                            item["status"] = "pending"
                    hits[0]["status"] = "in_progress"
                else:
                    for item in hits:
                        item["status"] = "completed" if op == "done" else "cancelled"
                    _start_first_pending(working)
        if errors:
            if any(e.endswith("not found") and e.startswith("Task ") for e in errors):
                errors.append(_open_items_hint(self._items))
            return self.read(), errors
        return self.write(working), []

    def has_items(self) -> bool:
        return bool(self._items)

    def snapshot(self) -> dict[str, Any]:
        """Full state clients can reconcile atomically."""
        return {"todos": self.read(), "revision": self._revision}

    def restore(self, todos: list[dict[str, Any]], *, revision: Any = 0) -> list[dict[str, str]]:
        """Restore a trusted snapshot without manufacturing a new revision."""
        self._items = self._fresh_items(todos)
        self._settle()
        try:
            self._revision = max(0, int(revision or 0))
        except (TypeError, ValueError):
            self._revision = 0
        return self.read()

    def format_for_injection(self) -> Optional[str]:
        """Render the list for post-compression injection, or None if nothing active. Only
        pending/in_progress items are injected — finished ones make the model re-do work after
        compression. A parent is kept (with its real status marker) when any descendant is
        active so subtasks keep context."""
        if not self._items:
            return None
        children: dict[str, list[dict[str, str]]] = {}
        for item in self._items:
            if item.get("parent"):
                children.setdefault(item["parent"], []).append(item)

        def render(item: dict[str, str], depth: int, out: list[str]) -> bool:
            kid_lines: list[str] = []
            has_active_kid = False
            for kid in children.get(item["id"], []):
                has_active_kid |= render(kid, depth + 1, kid_lines)
            keep = item["status"] in _ACTIVE_STATUSES or has_active_kid
            if keep:
                marker = _STATUS_MARKERS.get(item["status"], "[?]")
                out.append(f"{'  ' * depth}- {marker} {item['id']}. "
                           f"{item['content']} ({item['status']})")
                out.extend(kid_lines)
            return keep

        lines = [TODO_INJECTION_HEADER]
        for item in self._items:
            if not item.get("parent"):
                render(item, 0, lines)
        return "\n".join(lines) if len(lines) > 1 else None

    @staticmethod
    def _cap_content(content: str) -> str:
        """Truncate to MAX_TODO_CONTENT_CHARS keeping the head (the actionable part) + marker."""
        if len(content) > MAX_TODO_CONTENT_CHARS:
            return content[:MAX_TODO_CONTENT_CHARS - len(_TRUNCATION_MARKER)] + _TRUNCATION_MARKER
        return content

    @staticmethod
    def _validate(item: dict[str, Any]) -> dict[str, str]:
        """Normalize one item to ``{id, content, status, parent?}`` (placeholders when missing)."""
        if not isinstance(item, dict):
            return {"id": "?", "content": "(invalid item)", "status": "pending"}
        item_id = str(item.get("id", "")).strip() or "?"
        content = str(item.get("content", "")).strip()
        if not content:
            raise ValueError(
                f"Todo item '{item_id}' has empty or missing content. "
                "Each item must have a non-empty description."
            )
        status = str(item.get("status", "pending")).strip().lower()
        result = {"id": item_id,
                  "content": TodoStore._cap_content(content),
                  "status": status if status in VALID_STATUSES else "pending"}
        parent = str(item.get("parent") or "").strip()
        if parent and parent != item_id:
            result["parent"] = parent
        return result

    @staticmethod
    def _sanitize_parents(items: list[dict[str, str]]) -> None:
        """Drop dangling parent refs and break cycles in place (such items become roots)."""
        by_id = {item["id"]: item for item in items}
        for item in items:
            if item.get("parent") and item["parent"] not in by_id:
                item.pop("parent", None)
        for item in items:
            walked, node = {item["id"]: item}, item
            while node.get("parent"):
                if node["parent"] in walked:
                    # Cut at the node the loop returns to, taken from this walk: ``item``
                    # may hang below the cycle and keeps its link (#156671), and a by_id
                    # lookup can land on a same-id ``?`` placeholder outside the loop.
                    walked[node["parent"]].pop("parent", None)
                    break
                node = by_id[node["parent"]]
                walked[node["id"]] = node

    @staticmethod
    def _dedupe_by_id(todos: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Collapse duplicate ids, keeping the last occurrence in its position."""
        last_index: dict[str, int] = {}
        for i, item in enumerate(todos):  # non-dicts get a synthetic key; _validate handles them
            key = str(item.get("id", "")).strip() if isinstance(item, dict) else f"__invalid_{i}"
            last_index[key or "?"] = i
        return [todos[i] for i in sorted(last_index.values())]

    @staticmethod
    def _normalize_order(items: list[dict[str, str]]) -> list[dict[str, str]]:
        """Lift the in_progress step ahead of any earlier pending placeholder. Nested lists
        keep authored order — reordering would tear a subtask from its siblings."""
        statuses = [item["status"] for item in items]
        if any(item.get("parent") for item in items) or "in_progress" not in statuses:
            return items
        active_index = statuses.index("in_progress")
        if "pending" not in statuses[:active_index]:
            return items
        normalized = items.copy()
        normalized.insert(statuses.index("pending"), normalized.pop(active_index))
        return normalized


def _string_list(value: Any) -> list[str]:
    """A string or list of strings, blanks dropped."""
    values = [value] if isinstance(value, (str, int)) else value if isinstance(value, list) else []
    return [str(v).strip() for v in values if isinstance(v, (str, int)) and str(v).strip()]


def _resolve_item(items: list[dict[str, str]], target: str) -> tuple[Optional[dict[str, str]], Optional[str]]:
    """Find an item by id, then by exact text; ambiguous text must use the id."""
    for item in items:
        if item["id"] == target:
            return item, None
    matches = [item for item in items if item["content"] == target]
    if len(matches) == 1:
        return matches[0], None
    if matches:
        return None, f"Task {target!r} matches several items ({', '.join(m['id'] for m in matches)}); use the id"
    return None, f"Task {target!r} not found"


def _start_first_pending(items: list[dict[str, str]]) -> None:
    """Keep one item in progress: start the first pending one if none is."""
    if not any(item["status"] == "in_progress" for item in items):
        first = next((item for item in items if item["status"] == "pending"), None)
        if first is not None:
            first["status"] = "in_progress"


def _next_free_id(used: set) -> str:
    numbers = [int(i) for i in used if str(i).isdigit()]
    candidate = (max(numbers) + 1) if numbers else len(used) + 1
    while str(candidate) in used:
        candidate += 1
    return str(candidate)


def _open_items_hint(items: list[dict[str, str]]) -> str:
    still_open = [i for i in items if i["status"] in _ACTIVE_STATUSES]
    if not still_open:
        return "Open items: none."
    return "Open items: " + "; ".join(f"{i['id']}: {i['content']}" for i in still_open)


def todo_tool(todos: Optional[list[dict[str, Any]]] = None, merge: bool = False,
              store: Optional[TodoStore] = None, op: Optional[str] = None, task: Any = None,
              items: Any = None, parent: Optional[str] = None) -> str:
    """Write ``todos`` (replace, or ``merge`` by id), apply one ``op`` (start/done/drop/append/view),
    or read when neither is given -> list + summary JSON."""
    if store is None:
        return tool_error("TodoStore not initialized")
    omitted = 0
    if isinstance(op, str) and op.strip():
        if todos is not None:
            return tool_error("Send either todos (whole list) or op (one change), not both")
        listed, errors = store.apply_op(op, task=task, items=items, parent=parent)
        if errors:
            return tool_error("; ".join(errors))
        return _list_result(store, listed)
    if todos is None:
        items = store.read()
    else:
        if not isinstance(todos, list):
            return tool_error(f"todos must be a list, got {type(todos).__name__}")
        try:
            items, omitted = store.write_with_overflow(todos, merge)
        except ValueError as e:
            return tool_error(str(e))
    return _list_result(store, items, omitted)


def _list_result(store: TodoStore, items: list[dict[str, str]], omitted: int = 0) -> str:
    summary = {"total": len(items)}
    for status in ("pending", "in_progress", "completed", "cancelled"):
        summary[status] = sum(1 for i in items if i["status"] == status)
    result: dict[str, Any] = {}
    if omitted:
        # Put the notice before the list so a head preview still shows it.
        result["not_saved"] = {
            "count": omitted,
            "note": f"The list holds {MAX_TODO_ITEMS} items including finished ones. Check which tasks are "
                    "missing. Group related work or omit finished tasks, then replace the list with merge=false.",
        }
    active = next((i for i in items if i["status"] == "in_progress"), None)
    result.update(todos=items, revision=store.snapshot()["revision"], summary=summary,
                  active={"id": active["id"], "content": active["content"]} if active else None)
    # On a full list the removed separator spaces more than pay for the notice,
    # so it cannot push an otherwise restorable snapshot past MAX_TODO_RESULT_CHARS.
    return json.dumps(result, ensure_ascii=False, separators=(",", ":") if omitted else None)


def check_todo_requirements() -> bool:
    """Todo tool has no external requirements -- always available."""
    return True


# Behavioral guidance is baked into the (static, cached) description; item shape and merge
# semantics live ONLY in the parameter schema.
TODO_SCHEMA = {
    "name": "todo_list",
    "description": (
        # See #95681.
        "Track a task list for multi-step work (3+ steps). Use for complex tasks "
        "with 3+ steps or when the user provides multiple tasks. "
        "For 'all N items' tasks, enumerate every instance as its own checklist "
        "item so none are silently dropped. "
        "Call with no parameters to read the current list.\n"
        "Write todos to lay out or replace the plan; use op to change one "
        "thing (done, start, drop, append) without re-sending the list. "
        "Never spend a response on todo_list alone: send it beside your next "
        "real tool call.\n"
        "List order is priority. Only ONE item in_progress at a time. "
        "Break large phases into subtasks via parent. "
        "Mark an item completed only after the work is verified done, never "
        "based on intent, and right away, not in a batch at the end. If "
        "something fails, cancel it and add a revised item. Always returns "
        "the full current list."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "todos": {
                "type": "array",
                "description": "Task items to write.",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {
                            "type": "string"
                        },
                        "content": {
                            "type": "string",
                            "description": "Task description"
                        },
                        "status": {
                            "type": "string",
                            "enum": ["pending", "in_progress", "completed", "cancelled"]
                        },
                        "parent": {
                            "type": "string",
                            "description": "Optional id of another item, making this a nested subtask. Omit for top-level."
                        }
                    },
                    "required": ["id", "content", "status"]
                }
            },
            "merge": {
                "type": "boolean",
                "description": (
                    "true: update existing items by id, add new ones. "
                    "false: replace the entire list with a fresh plan."
                ),
                "default": False
            },
            "op": {
                "type": "string",
                "enum": list(TODO_OPS),
                "description": (
                    "Change one thing instead of writing todos: start or done/drop a task, append "
                    "items, or view. done/drop starts the next pending item."
                ),
            },
            "task": {
                "description": "For start/done/drop: an item id or its exact text; done/drop also take a list.",
                "anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}],
            },
            "items": {
                "type": "array",
                "items": {"type": "string"},
                "description": "For append: new task texts, added as pending.",
            },
            "parent": {
                "type": "string",
                "description": "For append: id of the item the new tasks nest under.",
            },
        },
        "required": []
    }
}

# Pre-rename names that replay as the Todo tool, derived from the canonical alias map in
# session_rules.tool_call_entries so dispatch, replay, and transcript/TUI predicates cannot drift.
from session_rules.tool_call_entries import LEGACY_TOOL_ALIASES as _LEGACY_TOOL_ALIASES

TODO_LEGACY_ALIASES = tuple(k for k, v in _LEGACY_TOOL_ALIASES.items() if v == TODO_SCHEMA["name"])
TODO_TOOL_NAMES = frozenset((TODO_SCHEMA["name"], *TODO_LEGACY_ALIASES))


def is_todo_tool_name(name: Any) -> bool:
    """True for the Todo tool's current name or a legacy alias (an already-unwrapped dispatch name)."""
    return isinstance(name, str) and name in TODO_TOOL_NAMES


def is_todo_tool_call(tool_call: Any) -> bool:
    """True when a transcript tool_call entry (dict or object) invoked the Todo tool.

    Covers the current name, legacy aliases, and the ``tool_call`` bridge (``todo_list`` is deferred by
    default, and the transcript keeps the bridge name). The bridge is peeled from the recorded arguments
    only, never live tool-search config, and must wrap exactly one call. Keep this module free of model_tools / agent.tool_executor
    imports: TUI resume and run_agent call this without loading either.
    """
    from session_rules.turns import _tc_field

    fn = _tc_field(tool_call, "function")
    name, raw_args = _tc_field(fn, "name") or "", _tc_field(fn, "arguments")
    if is_todo_tool_name(name):
        return True
    # Cheap heuristic before the bridge modules load: skip args without a literal "todo". Only a
    # unicode-escaped name slips past, which json.dumps never writes for ASCII.
    if isinstance(raw_args, str) and "todo" not in raw_args:
        return False
    from session_rules.tool_call_entries import TOOL_CALL_NAME

    if name != TOOL_CALL_NAME:
        return False
    try:
        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
    except json.JSONDecodeError:
        return False
    if not isinstance(args, dict):
        return False
    from session_rules.tool_call_entries import normalize_tool_call_entries

    entries, error = normalize_tool_call_entries(args)
    return not error and len(entries) == 1 and is_todo_tool_name(entries[0]["name"])


from tools.registry import registry, tool_error

registry.register(
    name="todo_list", toolset="todo", schema=TODO_SCHEMA, check_fn=check_todo_requirements,
    handler=lambda args, **kw: todo_tool(
        todos=args.get("todos"), merge=args.get("merge", False), store=kw.get("store"),
        op=args.get("op"), task=args.get("task"), items=args.get("items"), parent=args.get("parent")),
    emoji="📋")
