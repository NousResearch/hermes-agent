"""Watchers Hermes writes for apps with no built-in row: the spec as data, its read-only check, its store.

A spec is JSON, never code: which read tool lists the app's recent items and with which arguments,
where the items sit in its response, and where each item's id, time, title, sender, excerpt and link
sit in an item (dotted paths, ``*`` for every element of a list). It compiles to the same
``WatcherDefinition`` the built-in Gmail, Calendar and Slack watchers are, so the tick, the filter
step, the queue, triage and the wake limits treat an authored watcher like a built-in one.

Read-only is the shared rule, never the spec's say-so: a hosted tool must be on the curated read
allowlist AND marked read by the Portal (``tools.connectors.reads.hosted_is_read``), an MCP tool
marked ``readOnlyHint`` on a server that is not ``trust: untrusted``
(``tools.mcp.policy.classify_retry_safety``). A spec naming anything else is refused when it is
saved and again before every tick (:func:`require_read_only`); every read the tick makes then goes
through ``connector_read``, which applies the same rule a third time, on the live call.

Stored per profile and watched account in ``awareness_watch_specs`` (the queue's database), with the
time the user approved it and how many ticks in a row failed (:func:`record_run`).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

from awareness.consent import WatchAccount
from awareness.queue import transaction
from awareness.watchers import Call, CursorFrom, WatcherDefinition
from hermes_time import now as _hermes_now

__all__ = ["FIELDS", "PAUSE_AFTER_FAILURES", "SpecError", "SpecRefused", "WatchSpec", "delete_spec", "load_spec",
           "read_only_refusal", "record_run", "require_read_only", "save_spec"]

# The fields a spec maps; ``id``, ``time`` and ``title`` are required.
FIELDS = ("id", "time", "title", "from", "excerpt", "url", "status")
_REQUIRED = ("id", "time", "title")
_SUMMARY_KEY = {"excerpt": "body_excerpt"}
# Placeholders a list call's arguments may use: the start of the last check (the cursor) and now.
_PLACEHOLDERS = {"{since}": "{cursor}", "{now}": "{now}"}
_SEGMENT = re.compile(r"^(\*|[A-Za-z0-9_$@-]{1,64})$")
_KIND = re.compile(r"^[a-z][a-z0-9_]{0,23}$")
_TOOL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_MAX_PATH = 8
_MAX_ARGS_BYTES = 2048
_KEYS = frozenset({"app", "what", "kind", "list", "items", "fields", "next_page", "page_arg", "skip_if"})
# A watcher Hermes wrote that failed this many ticks in a row is paused; the broken-watcher notice says why.
PAUSE_AFTER_FAILURES = 3


class SpecError(ValueError):
    """The spec is malformed: what is wrong with it, in words the authoring turn can fix."""


class SpecRefused(ValueError):
    """The spec names a tool the shared read-only rule does not clear."""


def _path(raw: Any, where: str) -> tuple[str, ...]:
    if not isinstance(raw, str) or not raw.strip():
        raise SpecError(f"{where} must be a dotted path such as 'data.issues.*'.")
    steps = tuple(raw.strip().split("."))
    if len(steps) > _MAX_PATH or not all(_SEGMENT.match(step) for step in steps):
        raise SpecError(f"{where} {raw!r} is not a dotted path of up to {_MAX_PATH} keys (letters, digits, "
                        "_ - $ @) or '*'.")
    return steps


def _scalar(value: Any, where: str) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str) and len(value) <= 200:
        return value
    raise SpecError(f"{where} must be a short string, a number, true/false or null.")


def _arguments(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise SpecError("list.args must be an object.")
    if len(json.dumps(raw, default=str)) > _MAX_ARGS_BYTES:
        raise SpecError(f"list.args is longer than {_MAX_ARGS_BYTES} bytes.")

    def check(value: Any) -> Any:
        if isinstance(value, str) and value.startswith("{") and value.endswith("}"):
            if value not in _PLACEHOLDERS:
                raise SpecError(f"list.args placeholder {value!r} is unknown; use {{since}} or {{now}}.")
            return _PLACEHOLDERS[value]
        if isinstance(value, Mapping):
            return {str(k): check(v) for k, v in value.items()}
        if isinstance(value, list):
            return [check(v) for v in value]
        if value is None or isinstance(value, (str, bool, int, float)):
            return value
        raise SpecError("list.args may hold only JSON values.")

    return {str(k): check(v) for k, v in raw.items()}


@dataclass(frozen=True)
class WatchSpec:
    """A parsed spec. ``raw`` is the JSON it came from (stored and shown as given)."""

    app: str
    what: str
    kind: str
    tool: str
    args: Mapping[str, Any]
    items: tuple[str, ...]
    fields: Mapping[str, tuple[str, ...]]
    next_page: tuple[str, ...] = ()
    page_arg: str = ""
    skip_if: tuple[tuple[tuple[str, ...], Any], ...] = ()
    raw: Mapping[str, Any] = field(default_factory=dict, compare=False)

    @classmethod
    def parse(cls, raw: Any) -> WatchSpec:
        """The spec ``raw`` describes; any malformed field is a :class:`SpecError`, never a guess."""
        if not isinstance(raw, Mapping):
            raise SpecError("A watch spec is an object.")
        if unknown := sorted(set(raw) - _KEYS):
            raise SpecError(f"Unknown spec key(s): {', '.join(unknown)}. Keys: {', '.join(sorted(_KEYS))}.")
        listing = raw.get("list")
        if not isinstance(listing, Mapping) or set(listing) - {"tool", "args"}:
            raise SpecError("list must be {\"tool\": <read tool>, \"args\": {...}}.")
        tool = listing.get("tool")
        if not isinstance(tool, str) or not _TOOL.match(tool):
            raise SpecError("list.tool must be the read tool's name.")
        what, kind = raw.get("what"), raw.get("kind") or "update"
        if not isinstance(what, str) or not 3 <= len(what.strip()) <= 80:
            raise SpecError("what must say in 3-80 characters what is watched, e.g. 'issues assigned to you'.")
        if not isinstance(kind, str) or not _KIND.match(kind):
            raise SpecError("kind must be one short lowercase word, e.g. 'issue'.")
        fields_raw = raw.get("fields")
        if not isinstance(fields_raw, Mapping) or (unknown := set(fields_raw) - set(FIELDS)):
            raise SpecError(f"fields maps {', '.join(FIELDS)} to dotted paths"
                            + (f" (unknown: {', '.join(sorted(unknown))})." if isinstance(fields_raw, Mapping) else "."))
        if missing := [name for name in _REQUIRED if name not in fields_raw]:
            raise SpecError(f"fields needs {', '.join(missing)}.")
        skip = raw.get("skip_if") or {}
        if not isinstance(skip, Mapping) or len(skip) > 4:
            raise SpecError("skip_if maps up to 4 dotted paths to the value that marks the user's own item.")
        page_arg = raw.get("page_arg") or ""
        if not isinstance(page_arg, str) or (page_arg and not _SEGMENT.match(page_arg)) or (
                bool(page_arg) != bool(raw.get("next_page"))):
            raise SpecError("next_page (where the next page token sits) and page_arg (the argument taking it) "
                            "come together.")
        return cls(
            app=str(raw.get("app") or "").strip(), what=what.strip(), kind=kind, tool=tool,
            args=_arguments(listing.get("args")), items=_path(raw.get("items"), "items"),
            fields={name: _path(path, f"fields.{name}") for name, path in fields_raw.items()},
            next_page=_path(raw["next_page"], "next_page") if raw.get("next_page") else (), page_arg=page_arg,
            skip_if=tuple((_path(path, "skip_if"), _scalar(value, f"skip_if.{path}")) for path, value in skip.items()),
            raw=json.loads(json.dumps(raw)))

    def definition(self) -> WatcherDefinition:
        """The watcher this spec describes. Each item is queued once per revision (its id and its time),
        like a Calendar event; the cursor is the start of the last tick, so ``{since}`` asks for what
        changed after it and the filter drops anything older."""
        # "excerpt" is the item's own text: the same bounded body excerpt a mail's summary keeps.
        summary = {_SUMMARY_KEY.get(name, name): (path,) for name, path in self.fields.items() if name != "id"}
        return WatcherDefinition(
            app=self.app, feed=Call(self.tool, dict(self.args)), items=self.items,
            item_id=((self.fields["id"],), (self.fields["time"],)), cursor_from=CursorFrom.tick_start,
            summary=summary, next_page=self.next_page, page_arg=self.page_arg, item_time=(self.fields["time"],),
            authored=True, change_kind=self.kind, skip_if=self.skip_if)

    def to_json(self) -> str:
        return json.dumps(dict(self.raw), ensure_ascii=False, sort_keys=True)


def _account_app(account: WatchAccount) -> str:
    return str(account.mcp_server or account.app)


def read_only_refusal(account: WatchAccount, definition: WatcherDefinition) -> Optional[str]:
    """Why a tool ``definition`` calls is not a read on ``account``, else None. MCP: the server must be
    connected in this process (its hints are read from the live session)."""
    from tools.connectors.reads import hosted_is_read
    from tools.mcp.policy import RetrySafety, classify_retry_safety

    for call in definition.calls():
        if account.mcp_server is not None:
            if classify_retry_safety(account.mcp_server, call.tool) is not RetrySafety.SAFE_READ_ONLY:
                return (f"{account.mcp_server} {call.tool} is not marked read-only (no readOnlyHint: true, or the "
                        "server is trust: untrusted), so Hermes will not watch with it.")
        elif not hosted_is_read(str(account.app), call.tool):
            return (f"{account.app} {call.tool} is not one of the read-only {account.app} tools Hermes may call, "
                    "so Hermes will not watch with it.")
    return None


def require_read_only(account: WatchAccount, definition: WatcherDefinition) -> None:
    if (refusal := read_only_refusal(account, definition)) is not None:
        raise SpecRefused(refusal)


def save_spec(account: WatchAccount, spec: WatchSpec) -> None:
    """Store the approved spec for ``account`` (replacing an older one), after the read-only check."""
    if spec.app != _account_app(account):
        raise SpecError(f"This spec is for {spec.app!r}, not {_account_app(account)!r}.")
    require_read_only(account, spec.definition())
    with transaction() as conn:
        conn.execute("""INSERT INTO awareness_watch_specs (account, spec, approved_at, failures) VALUES (?, ?, ?, 0)
                        ON CONFLICT(account) DO UPDATE SET spec=excluded.spec, approved_at=excluded.approved_at,
                        failures=0""", (account.key, spec.to_json(), _hermes_now().isoformat()))


def load_spec(account_key: str) -> Optional[WatchSpec]:
    """The approved spec of a watched account, or None. A stored spec that no longer parses is None:
    the tick then reports the account as having no watcher, never runs a half-read spec."""
    with transaction() as conn:
        row = conn.execute("SELECT spec FROM awareness_watch_specs WHERE account=?", (account_key,)).fetchone()
    if row is None:
        return None
    try:
        return WatchSpec.parse(json.loads(row["spec"]))
    except (SpecError, ValueError):
        return None


def delete_spec(account_key: str) -> bool:
    with transaction() as conn:
        return conn.execute("DELETE FROM awareness_watch_specs WHERE account=?", (account_key,)).rowcount > 0


def record_run(account_key: str, ok: bool) -> int:
    """Count a tick of an authored watcher; returns how many ticks in a row have now failed (0 after a
    good one). A built-in watcher's account has no row and always counts 0."""
    with transaction() as conn:
        conn.execute("UPDATE awareness_watch_specs SET failures = CASE WHEN ? THEN 0 ELSE failures + 1 END "
                     "WHERE account=?", (ok, account_key))
        row = conn.execute("SELECT failures FROM awareness_watch_specs WHERE account=?", (account_key,)).fetchone()
    return int(row["failures"]) if row is not None else 0
