"""What is known about the saved SSH machines beside how to reach them: the user's description and the
measured hardware facts, in ``<root>/gateway-connection-notes.json``.

They are not fields of ``gateway-connections.json`` because every writer of that file rebuilds its rows from
the fields it knows: a Desktop or Webapp one version behind would delete them on its next save, whatever it
was saving. Document: ``{"version": 1, "machines": {<connection id>: {"description", "facts", "target"}}}``;
``target`` is the address the facts were measured on, and facts of another address are never shown. Same lock
contract as the registry; the Electron twin (descriptions only) is ``electron/machine-notes.ts``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional

from hermes_cli.machine_facts import normalize_description, normalize_facts

NOTES_NAME = "gateway-connection-notes.json"


def ssh_target(row: Mapping[str, Any]) -> str:
    return f"{row.get('user') or ''}@{row.get('host') or ''}:{row.get('port') or 22}"


def _machines(doc: Optional[dict]) -> dict[str, dict]:
    raw = (doc or {}).get("machines")
    return {key: dict(note) for key, note in raw.items() if isinstance(note, dict)} if isinstance(raw, dict) else {}


def with_notes(rows: list[dict], root: Path) -> list[dict]:
    """*rows* with ``description`` and ``facts`` on each ssh row that has them. Unreadable notes are no notes:
    they never stop a machine from being listed."""
    from hermes_cli.gateway_connections import ConnectionStoreBusy, _read_doc

    try:
        notes = _machines(_read_doc(root / NOTES_NAME)[0])
    except ConnectionStoreBusy:
        notes = {}
    return [{**row, **_known(notes.get(row["id"], {}), row)} if row["kind"] == "ssh" else row for row in rows]


def _known(note: dict, row: dict) -> dict[str, Any]:
    description = normalize_description(note.get("description"))
    facts = normalize_facts(note.get("facts")) if note.get("target") == ssh_target(row) else {}
    return {**({"description": description} if description else {}), **({"facts": facts} if facts else {})}


def update_note(connection_id: str, root: Path, *, replace: bool = False, **fields: Any) -> None:
    """Set *fields* on the machine's note; *replace* starts it over (a new or removed machine: ids are
    recycled label slugs, so a note must not reach the next machine of that name)."""
    from hermes_cli.gateway_connections import _locked, _read_doc, _replace

    path = root / NOTES_NAME
    if not fields and not path.exists():
        return
    with _locked(path) as still_ours:
        doc, corrupt = _read_doc(path)
        machines = _machines(doc)
        before = machines.get(connection_id, {})
        note = {key: value for key, value in {**({} if replace else before), **fields}.items() if value}
        if note == before:
            return
        machines.pop(connection_id, None)
        if note:
            machines[connection_id] = note
        _replace(path, {"version": 1, "machines": machines}, corrupt, still_ours)
