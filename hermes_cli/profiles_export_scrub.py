"""What a profile export scrubs from its staged copy, the saved-gateways stores profiles never
carry, and how a profile copy snapshots SQLite databases without dropping a live holder's locks.

Split out of :mod:`hermes_cli.profiles` (its facade over the clone/export paths).
"""
from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path

# The machine's saved-gateways list and its OAuth sign-ins (``hermes_cli.gateway_connections``), with
# their ``.lock`` dir and ``.corrupt-<ms>`` sidecars: machine-wide root state every profile reads at the
# root, holding plaintext session tokens. A copy in a clone is dead weight, and an export must not ship it.
GATEWAY_CONNECTION_STORES = ("gateway-connections.json", "gateway-connection-tokens.json")
GATEWAY_CONNECTION_STORE_RE = re.compile(r"gateway-connections?(?:-tokens)?\.json(?:\..+)?")


# Text/config suffixes secret-scrubbed on export; binary DBs, images etc. are left alone.
_EXPORT_REDACT_SUFFIXES = frozenset({
    ".md", ".txt", ".yaml", ".yml", ".json", ".jsonl", ".toml", ".ini", ".cfg", ".conf", ".py", ".sh",
    ".bash", ".zsh", ".js", ".ts", ".tsx", ".jsx", ".css", ".html", ".xml", ".csv",
})
# ``Path(".cursorrules").suffix`` is "" — name-match; ``*.env.example`` uses endswith; a hand-named
# config copy (``config.yaml.bak-my-note``) holds config.yaml's secrets under a suffix of its own.
_EXPORT_REDACT_NAMES = frozenset({".cursorrules"})


def copy_unless_vanished(src, dst):
    """``copytree`` copy function for a live profile: a file deleted after its directory was listed is
    skipped, as one gone before it was listed is. SQLite drops ``cron/executions.db-wal`` whenever its last
    connection closes, which failed the whole export (#170264)."""
    try:
        return shutil.copy2(src, dst)
    except FileNotFoundError:
        if os.path.lexists(src):
            raise
        return dst


def _should_redact_export_file(path: Path) -> bool:
    name = path.name
    return (
        name in _EXPORT_REDACT_NAMES
        or name.lower().endswith(".env.example")
        or name.lower().startswith("config.yaml.")
        or path.suffix.lower() in _EXPORT_REDACT_SUFFIXES
    )


def _masked_envelopes(node):
    """*node* with the value of every ``{"encoding", "value"}`` secret envelope masked."""
    if isinstance(node, list):
        return [_masked_envelopes(item) for item in node]
    if not isinstance(node, dict):
        return node
    if set(node) == {"encoding", "value"} and isinstance(node["value"], str) and node["value"]:
        return {"encoding": node["encoding"], "value": "***"}
    return {key: _masked_envelopes(value) for key, value in node.items()}


def _mask_secret_envelopes(text: str) -> str:
    """Hermes stores secrets as ``{"encoding": "plain", "value": ...}`` envelopes, whose key names
    no secret: the text redactor cannot see them, so JSON documents are masked structurally."""
    try:
        doc = json.loads(text)
    except ValueError:
        return text
    masked = _masked_envelopes(doc)
    return text if masked == doc else json.dumps(masked, indent=2)


def scrub_export_secrets(staged: Path) -> None:
    """Force-redact secret-shaped strings in a staged export tree (same pass as ``hermes
    sessions export --redact``). Runs on the staged copy only; symlinks to text files are
    materialized when content changes so redaction never follows a link back into the source."""
    from agent.redact import redact_sensitive_text
    for path in staged.rglob("*"):
        try:
            is_link = path.is_symlink()
            if not path.is_file():  # broken links, symlinked dirs, non-files
                continue
        except OSError:
            continue
        if not _should_redact_export_file(path):
            continue
        try:
            text = path.read_text(encoding="utf-8-sig")
        except (UnicodeDecodeError, OSError):
            continue
        redacted = redact_sensitive_text(_mask_secret_envelopes(text), force=True)
        if redacted == text:
            continue
        if is_link:
            path.unlink()
        path.write_text(redacted, encoding="utf-8")


# SQLite databases a profile copy (export, --clone-all, cloned plugins/skills) must snapshot
# rather than plain-copy, and the sidecars that must never travel beside the snapshot: pairing
# a fresh snapshot with the live -wal/-shm/-journal is a torn restore (hermes_cli.backup drops
# them for the same reason), and merely opening a sidecar to copy it is itself the lock hazard
# below.
_SQLITE_DB_SUFFIXES = (".db", ".sqlite", ".sqlite3")
_SQLITE_SIDECAR_SUFFIXES = tuple(
    f"{suffix}-{sidecar}" for suffix in _SQLITE_DB_SUFFIXES for sidecar in ("wal", "shm", "journal"))


def is_sqlite_sidecar(name: str) -> bool:
    """True for a SQLite ``-wal``/``-shm``/``-journal`` sidecar name (any case spelling)."""
    return name.casefold().endswith(_SQLITE_SIDECAR_SUFFIXES)


def _looks_like_sqlite(path: Path) -> bool:
    """True when *path* carries the SQLite header magic, or is empty (SQLite's own spelling of
    an empty database, whose committed rows may still live only in its ``-wal``). The caller
    holds the lock guard, so this raw open/close cannot cancel a live holder's locks."""
    with open(path, "rb") as handle:
        header = handle.read(16)
    return not header or header == b"SQLite format 3\x00"


def copy_profile_file(src: str, dst: str) -> str:
    """``shutil.copytree`` copy function for profile trees: plain copy, except SQLite databases.

    A plain copy of a database this process holds open (a plugin store during ``/export`` or a
    dashboard clone) cancels that connection's POSIX locks — ``close()`` drops them process-wide
    (sqlite.org/howtocorrupt.html §2.2) — so the next foreign process to close the database
    unlinks the still-live ``-wal`` and later commits land in a nameless file. Snapshotting with
    SQLite's backup API alone does not fix that: the snapshot connection's own ``close()``
    cancels the same locks. So the holder's ranges are first re-held as OFD locks
    (``persistence.sqlite._state.lockguard``, the guard ``state.db`` already carries), which a
    stray close cannot cancel; releasing afterwards swaps them back for the POSIX locks SQLite
    believes it holds. A database that cannot be snapshotted fails the copy rather than
    shipping a torn or lock-stripping plain copy; a ``.db``-named file without the SQLite
    header is not a database and copies plainly. A source deleted after its directory was
    listed is skipped (#170264), whichever kind of file it was.
    """
    source, dest = Path(src), Path(dst)
    if not os.path.lexists(src):
        return dst
    try:
        if source.suffix.casefold() not in _SQLITE_DB_SUFFIXES:
            return shutil.copy2(src, dst)
        from hermes_cli.backup_sqlite import _safe_copy_db
        from persistence.sqlite._state import lockguard

        held = lockguard.hold(source)
        try:
            if not _looks_like_sqlite(source):
                return shutil.copy2(src, dst)
            copied = _safe_copy_db(source, dest)
            # A connection opened while the snapshot ran had its POSIX locks cancelled by the
            # snapshot's close without ever being guarded; guard it now so release() re-takes
            # its POSIX locks instead of leaving it unlocked.
            lockguard.hold(source, held)
        finally:
            lockguard.release(held)
        if not copied:
            if not os.path.lexists(source):  # vanished mid-snapshot, like copy_unless_vanished
                dest.unlink(missing_ok=True)
                return dst
            raise OSError(
                f"could not snapshot SQLite database {source} for the profile copy; "
                "refusing to plain-copy a live database")
        shutil.copystat(src, dst)
        return dst
    except FileNotFoundError:
        # Deleted after its directory was listed (copy_unless_vanished, #170264): skip it, as
        # one gone before it was listed is skipped. A source that still exists is a real error.
        if os.path.lexists(src):
            raise
        return dst
