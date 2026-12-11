"""JSON call sites. Supply projected SDK, credential, session and notice rows in writer order."""

import hashlib
import json
import sqlite3
from contextlib import closing

from ..release_data import literal
from . import Image, atomic_mode, direct_mode, encode, since


def load(target: str, original: bytes, *, family: str, strict=True):
    """Use jobs, auth, gateway or the common store policy. strict=False only for jobs recovery."""
    if family in {"schema_columns", "sync_state"}:
        return json.loads(original.decode("utf-8"), strict=strict)
    start = {"jobs": "0.20.0", "auth": "0.20.1", "gateway": "0.23.6"}.get(family, "0.21.6")
    return json.loads(original.decode("utf-8-sig" if since(target, start) else "utf-8"), strict=strict)


# Copied from hermes-agent v1.0.2 utils/files.py:493-506; changes: return image, support earlier dumpers.
def _dump(data, *, ascii_only=False, retry=False, lf=False, mode=0o600, indent: int | None = 2, **options):
    def render(escaped):
        text = json.dumps(data, indent=indent, ensure_ascii=escaped, **options)
        return Image(encode(text + ("\n" if lf else "")), mode)

    try:
        return render(ascii_only)
    except UnicodeEncodeError:
        if not retry:
            raise
        return render(True)


def _private(target, data, **options):
    modern = since(target, "0.21.3")
    return _dump(data, ascii_only=not modern, retry=modern, **options)


def jobs(target: str, rows: list, updated_at: str) -> Image:
    return _dump({"jobs": rows, "updated_at": updated_at}, ascii_only=not since(target, "0.20.1"))


def suggestions(target: str, rows: list, updated_at: str) -> Image:
    return _private(target, {"suggestions": rows, "updated_at": updated_at})


def pending(target: str, data: dict) -> Image:
    return _private(target, data)


def sessions(target: str, entries: dict, *, filtered=False) -> Image:
    """Use filtered=True only for strip_retired_mirror_routes (no README injection)."""
    return _private(target, entries if filtered else {"_README": literal(target, "README"), **entries})


def auth(target: str, data: dict, updated_at: str) -> Image:
    return _private(target, {**data, "version": 1, "updated_at": updated_at}, lf=not since(target, "0.21.3"))


def corrupt_auth(target: str, original: bytes, old: int) -> tuple[str, Image]:
    """Independent parse-failure copy, never paired with a fallback auth save."""
    return "auth.json.corrupt", Image(original, old)


def anthropic(target: str, data: dict) -> Image:
    return _private(
        target,
        {
            "accessToken": data.get("accessToken") or "",
            "refreshToken": data.get("refreshToken"),
            "expiresAt": data.get("expiresAt"),
        },
    )


def nous(target: str, data: dict) -> Image:
    return _private(target, data, sort_keys=True)


def oauth_clean(target: str, marks: dict) -> Image:
    return _dump(marks, retry=since(target, "0.21.3"))


def mcp(target: str, data: dict) -> Image:
    """Client (after SDK projection), raw token or client-binding evidence."""
    return _private(target, data, default=str)


def pairing(target: str, alternate: dict, active: dict) -> Image:
    return _dump({**alternate, **active}, retry=since(target, "0.21.3"))


def _index(target, data, old, umask):
    return _dump(
        data, retry=since(target, "0.21.3"), mode=atomic_mode(target, old, preserve=True, umask=umask)
    )


# Copied from hermes-agent v1.0.2 agent/prompt_builder.py:1458-1462; changes: gate schema, take rows.
def skills_prompt(
    target: str,
    manifest: dict,
    skills: list,
    category_descriptions: dict | None = None,
    *,
    desc_limit=None,
    old=None,
    umask=0o022,
) -> Image:
    """The manifest contains the observed file stats, not stats of the staging area."""
    version = 2 + sum(since(target, start) for start in ("0.21.5", "0.21.6", "0.22.6"))
    data: dict = {"version": version}
    if since(target, "0.23.4"):
        if desc_limit is None:
            raise ValueError("supply the effective skill description limit")
        data["desc_limit"] = desc_limit
    data.update(manifest=manifest, skills=skills)
    if version < 5:
        if category_descriptions is None:
            raise ValueError("supply the category descriptions")
        data["category_descriptions"] = category_descriptions
    return _index(target, data, old, umask)


def channel_directory(target: str, updated_at: str, platforms: dict, *, old=None, umask=0o022) -> Image:
    return _index(target, {"updated_at": updated_at, "platforms": platforms}, old, umask)


def board(target: str, metadata: dict, *, old=None, umask=0o022) -> Image:
    """Ordered board fields before the runtime-only db_path is attached."""
    return _dump(metadata, lf=True, mode=direct_mode(old, umask))


# Copied from hermes-agent v1.0.2 hermes_cli/ui_preferences.py:335-338; changes: caller supplies merge, clock.
def preferences(
    target: str,
    generation: str,
    revision: int,
    values: dict,
    *,
    corrupt: Image | None = None,
    stamp="{unix_ms}",
) -> Image:
    document = {"version": 1, "generation": generation, "revision": revision, "values": values}
    return _desktop(target, "ui-preferences.json", document, corrupt, stamp)


def _desktop(target, name, document, corrupt, stamp):
    result = _private(target, document)
    if corrupt is None:
        return result
    return Image(result.data, result.mode, ((f"{name}.corrupt-{stamp}", corrupt),))


def gateway_connections(
    target: str, document: dict, *, tokens=False, corrupt: Image | None = None, stamp="{unix_ms}"
) -> Image:
    """Both gateway-connections and gateway-connection-tokens use the private document writer."""
    name = "gateway-connection-tokens.json" if tokens else "gateway-connections.json"
    return _desktop(target, name, document, corrupt, stamp)


def gateway_seed(target: str, timestamp: int, *, umask=0o022) -> Image:
    return _dump(
        {
            "gateway_state": "running",
            "desired_state": "running",
            "timestamp": timestamp,
            "migrated_from": "legacy-container-cmd",
        },
        indent=None,
        ascii_only=True,
        lf=True,
        mode=direct_mode(None, umask),
    )


def gateway_intent(target: str, data: dict, *, old: int) -> Image:
    return _dump(
        {**data, "desired_state": "running"}, retry=True, indent=None, separators=(",", ":"), mode=old
    )


def plugin_metadata(target: str, data: dict, *, old=None, umask=0o022) -> Image:
    return _dump(data, sort_keys=True, ascii_only=True, lf=True, mode=atomic_mode(target, old, umask=umask))


def sync_state(target: str, data: dict, *, old=None, umask=0o022) -> Image:
    return _dump(
        {"head": None, "skills": {}, **data}, sort_keys=True, mode=atomic_mode(target, old, umask=umask)
    )


def append(target: str, original: bytes, record: dict | str, *, old=None, umask=0o022) -> Image | None:
    """Cron recovery/catchup record or deduplicated left-core notice string."""
    line = json.dumps(record)
    if isinstance(record, str) and line in original.decode("utf-8-sig").splitlines():
        return None
    return Image(original + encode(line + "\n"), direct_mode(old, umask))


def schema_columns(target: str, schema_hash: str, tables: dict) -> Image:
    return _dump({"schema_hash": schema_hash, "tables": tables}, indent=None, ascii_only=True)


# Copied from hermes-agent v1.0.2 persistence/sqlite/_schema.py:796-840; changes: trusted DDL input, no I/O.
def build_schema_columns(target: str, schema_sql: str) -> Image:
    """Use only the target's bundled SCHEMA_SQL, never user SQL or a live database."""
    tables = {}
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(schema_sql)
        for (name,) in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ):
            columns = {}
            for _, column, kind, required, default, pk in db.execute(
                "SELECT * FROM pragma_table_info(?)", (name,)
            ):
                parts = [kind] if kind else []
                if required and not pk:
                    parts.append("NOT NULL")
                if default is not None:
                    parts.append(f"DEFAULT {default}")
                columns[column] = " ".join(parts)
            tables[name] = columns
    return schema_columns(target, hashlib.sha256(schema_sql.encode()).hexdigest(), tables)
