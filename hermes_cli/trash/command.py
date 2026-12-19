"""``hermes trash put|list|restore``: recoverable removal for people and agents on this machine."""

from __future__ import annotations

import json
import shlex
import socket
import sys
from collections.abc import Callable

from hermes_cli.trash.freedesktop import (
    TrashedItem, TrashError, TrashPartialError, TrashUnavailableError, list_items, put, restore,
)
from hermes_platform.host.facts import os_family

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_UNAVAILABLE = 3  # nothing was moved or deleted
EXIT_PARTIAL = 4  # some items moved (receipts printed), the rest left in place

# A `put` that did not move everything: the person decides whether anything is deleted for good, never a
# fallback. list / restore failures delete nothing and get no such advice.
_PUT_NEXT = "Nothing was deleted. Ask the user before removing {what} permanently."

# OSes whose desktop Trash is not the freedesktop.org one; writing the spec's folders there would
# hide items from Finder / the Recycle Bin, so the command refuses instead.
_OTHER_TRASH = {"darwin": "macOS", "win32": "Windows", "cygwin": "Windows"}


def _row(item: TrashedItem) -> dict[str, str]:
    return {"original": str(item.original), "trashed": str(item.trashed), "deleted_at": item.deleted_at,
            "restore": f"hermes trash restore {shlex.quote(str(item.original))}"}


def _put(args) -> list[dict[str, str]]:
    return [_row(item) for item in put(args.paths)]


def _list(args) -> list[dict[str, str]]:
    return [_row(item) for item in list_items(args.near or ["."])]


def _restore(args) -> list[dict[str, str]]:
    return [_row(restore(args.path))]


_ACTIONS: dict[str, Callable] = {"put": _put, "list": _list, "restore": _restore}


def _print_moved(host: str, rows: list[dict[str, str]]) -> None:
    for row in rows:
        print(f"Moved to the Trash on {host}: {row['original']}")
        print(f"  restore with: {row['restore']}")


def _print_text(action: str, host: str, rows: list[dict[str, str]]) -> None:
    if action == "put":
        _print_moved(host, rows)
        print(f"All {len(rows)} item(s) moved; nothing was deleted.")
    elif action == "restore":
        print(f"Restored on {host}: {rows[0]['original']}")
    elif not rows:
        print(f"The Trash on {host} is empty here.")
    else:
        for row in rows:
            print(f"{row['deleted_at']}  {row['original']}")


def _failure(action: str, exc: TrashError) -> tuple[int, dict]:
    """Exit code and JSON fields for a refusal, a failure or a partial move."""
    if isinstance(exc, TrashPartialError):
        left = [str(path) for path in exc.left]
        return EXIT_PARTIAL, {"reason": "partial", "items": [_row(item) for item in exc.moved], "left_in_place": left,
                              "next": _PUT_NEXT.format(what="the items left in place")}
    code, reason = (EXIT_UNAVAILABLE, "unavailable") if isinstance(exc, TrashUnavailableError) else (EXIT_FAILED, "failed")
    fields: dict = {"reason": reason}
    if action == "put":
        fields["next"] = _PUT_NEXT.format(what="anything")
    return code, fields


def cmd_trash(args) -> int:
    action = args.trash_action
    host = socket.gethostname()
    other = _OTHER_TRASH.get(os_family())
    try:
        if other:
            raise TrashUnavailableError(f"moving items to the {other} Trash from hermes is not supported yet; "
                                        "nothing was moved or deleted")
        rows = _ACTIONS[action](args)
    except TrashError as exc:
        code, fields = _failure(action, exc)
        if args.json:
            print(json.dumps({"ok": False, "host": host, "message": str(exc), **fields}))
            return code
        if code == EXIT_PARTIAL:
            _print_moved(host, fields["items"])
            print(f"hermes trash on {host}: {exc}\nNot moved (left in place): {', '.join(fields['left_in_place'])}",
                  file=sys.stderr)
        else:
            print(f"hermes trash on {host}: {exc}", file=sys.stderr)
        if "next" in fields:
            print(fields["next"], file=sys.stderr)
        return code
    if args.json:
        print(json.dumps({"ok": True, "host": host, "items": rows}))
    else:
        _print_text(action, host, rows)
    return EXIT_OK
