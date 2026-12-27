"""CLI handlers for the built-in encrypted secret store (``hermes secrets set/list/rm``).

Values are read from a masked prompt (or stdin with ``--stdin``) and never accepted
as argv, so they stay out of shell history and process listings. ``list`` prints
names only; nothing here ever prints a stored value.
"""

from __future__ import annotations

import sys


def _error(message: str) -> int:
    print(f"Error: {message}", file=sys.stderr)
    return 1


def cmd_set(args) -> int:
    from agent.secret_store import SecretStoreError, get_secret_store, normalize_secret_name
    from hermes_cli.secret_prompt import masked_secret_prompt

    try:
        name = normalize_secret_name(args.name)
    except ValueError as exc:
        return _error(str(exc))
    if args.stdin:
        value = sys.stdin.read().removesuffix("\n").removesuffix("\r")
    else:
        value = masked_secret_prompt(f"Value for {name} (hidden): ")
    try:
        if not value:
            return _error("no value provided; nothing stored")
        get_secret_store().set(name, value)
    except (SecretStoreError, ValueError, OSError) as exc:
        return _error(str(exc))
    finally:
        del value
    print(f"Stored secret {name}. Reference it as $HERMES_SECRET_{name}.")
    return 0


def cmd_list(args) -> int:
    from agent.secret_store import SecretStoreError, get_secret_store

    try:
        names = get_secret_store().names()
    except (SecretStoreError, OSError) as exc:
        return _error(str(exc))
    if not names:
        print("No stored secrets.")
        return 0
    for name in names:
        print(name)
    return 0


def cmd_rm(args) -> int:
    from agent.secret_store import SecretStoreError, get_secret_store, normalize_secret_name

    try:
        name = normalize_secret_name(args.name)
    except ValueError as exc:
        return _error(str(exc))
    try:
        removed = get_secret_store().delete(name)
    except (SecretStoreError, OSError) as exc:
        return _error(str(exc))
    if not removed:
        print(f"No stored secret named {name}.")
        return 1
    print(f"Removed secret {name}.")
    return 0
