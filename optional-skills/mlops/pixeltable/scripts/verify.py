#!/usr/bin/env python3
"""Verify Pixeltable in a throwaway catalog namespace.

Creates a uuid-suffixed directory, inserts two rows, then drops only that
directory. Existing tables in the active catalog are left untouched.
"""

from __future__ import annotations

import uuid
from typing import Any


def _norm(name: str) -> str:
    return name.replace("/", ".")


def run_verification(pxt: Any | None = None) -> None:
    if pxt is None:
        import pixeltable as pxt

    existing_tables = {_norm(name) for name in pxt.list_tables()}
    existing_dirs = {_norm(name) for name in pxt.list_dirs()}
    ns = f"pxtverify_{uuid.uuid4().hex}"
    table_name = f"{ns}.probe"
    if ns in existing_dirs or table_name in existing_tables:
        raise RuntimeError(f"scratch path already exists: {ns}")

    pxt.create_dir(ns)
    try:
        table = pxt.create_table(table_name, {"text": pxt.String})
        table.insert([{"text": "hello"}, {"text": "world"}])
        if table.count() != 2:
            raise AssertionError(f"expected 2 rows, got {table.count()}")
    finally:
        # Drop only the directory this run created.
        pxt.drop_dir(ns, force=True, if_not_exists="ignore")

    remaining = {_norm(name) for name in pxt.list_tables()}
    missing = existing_tables - remaining
    if missing:
        raise AssertionError(
            "verification removed existing tables: " + ", ".join(sorted(missing))
        )


def main() -> None:
    run_verification()
    print("Pixeltable verification passed")


if __name__ == "__main__":
    main()
