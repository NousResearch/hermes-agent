"""What is known about the saved SSH machines beside how to reach them: the user's description and the
measured hardware facts, in ``<root>/gateway-connection-notes.json``.

They are not fields of ``gateway-connections.json`` because every writer of that file rebuilds its rows from
the fields it knows: a Desktop or Webapp one version behind would delete them on its next save, whatever it
was saving. Document: ``{"version": 1, "machines": {<connection id>: {"description", "facts", "target",
"noHermesAt"}}}``; ``target`` is the address the facts were measured on, ``noHermesAt`` the one found to have no
Hermes, and neither is ever applied to another address. Same lock contract as the registry; the Electron twin
(descriptions and ``noHermesAt``) is ``electron/machine-notes.ts``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional

from hermes_cli.machine_facts import normalize_description, normalize_facts

NOTES_NAME = "gateway-connection-notes.json"

#: Whether anything of Hermes is on a POSIX host: the places a connection looks for the launcher, plus an install
#: or a config, so a launcher missing mid-update is not "no Hermes". Same text in ``electron/remote-lifecycle.ts``.
HERMES_PRESENCE_SH = (
    'h="${HERMES_HOME:-$HOME/.hermes}"; if bash -lc "command -v hermes" >/dev/null 2>&1 || '
    '[ -x "$HOME/.local/bin/hermes" ] || [ -x /usr/local/bin/hermes ] || [ -d "$h/hermes-agent" ] || '
    '[ -e "$h/config.yaml" ]; then echo HERMES_PRESENT; else echo HERMES_ABSENT; fi'
)


def hermes_presence(lines: list[str]) -> Optional[bool]:
    """What :data:`HERMES_PRESENCE_SH` answered, or None when it did not."""
    return True if "HERMES_PRESENT" in lines else False if "HERMES_ABSENT" in lines else None


def ssh_target(row: Mapping[str, Any]) -> str:
    return f"{row.get('user') or ''}@{row.get('host') or ''}:{row.get('port') or 22}"


def _machines(doc: Optional[dict]) -> dict[str, dict]:
    raw = (doc or {}).get("machines")
    return {key: dict(note) for key, note in raw.items() if isinstance(note, dict)} if isinstance(raw, dict) else {}


def with_notes(rows: list[dict], root: Path) -> list[dict]:
    """*rows* with ``description`` and ``facts`` on each ssh row that has them, and ``agentToolsOnly`` on a
    machine saved for agent tools that has no Hermes (an explicit Hermes path is the user saying it has). Unreadable notes are no notes:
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
    tools_only = (row.get("agentExec") is True and not row.get("remoteHermesPath")
                  and note.get("noHermesAt") == ssh_target(row))
    return {**({"description": description} if description else {}), **({"facts": facts} if facts else {}),
            **({"agentToolsOnly": True} if tools_only else {})}


def note_hermes(row: Mapping[str, Any], root: Path, present: bool) -> None:
    """A look at the ssh machine *row* settled whether Hermes is on it."""
    update_note(row["id"], root, noHermesAt="" if present else ssh_target(row))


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
