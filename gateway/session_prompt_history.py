"""``prompt.history.list`` / ``prompt.history.add``: the profile's typed-prompt history, for Desktop and the TUI.

The classic CLI keeps the prompts the owner typed in ``<profile home>/.hermes_history`` (prompt_toolkit's
``FileHistory`` format) and ghost-complete new input from it. Desktop and the TUI read and append the same
file through the owner, so a prompt typed on any surface completes on every other. Only the machine owner
reads it: it spans every chat, so a peer or bot principal never does.
A prompt with a credential shape is the exception: through this module Desktop and the TUI neither serve nor
add it. (The classic CLI writes the file itself.)
"""
import asyncio
import os
import stat
from pathlib import Path

from persistence.core.errors import AuthorityRefusal

# Newest unique entries returned; a ghost suggestion of a huge paste helps no one.
_MAX_ENTRIES = 1000
_MAX_ENTRY_CHARS = 2000


async def _history_file(connection, params) -> Path:
    authority, actor = connection.authority, connection.actor
    from gateway.owner_identity import host_owner_subject, same_owner
    if ('session:submit' not in actor.capabilities or actor.profile_id != authority.profile_id
            or not same_owner(host_owner_subject(), actor.subject)):
        raise AuthorityRefusal('permission_denied')
    from gateway.session_tui_ops import _profile_home
    home = _profile_home(authority)
    if params.get('profile'):
        from hermes_cli.profiles import profile_matches_home
        if not profile_matches_home(params['profile'], home):
            raise AuthorityRefusal('profile_mismatch')
    path = home / '.hermes_history'
    # Every handler resolves the file here, after the owner check, so an older broader file is narrowed on first
    # contact whatever the call then does (a read, a kept add, an add that is refused, an empty add). The stat
    # and the chmod run off the event loop, as the reads and the writes do.
    await asyncio.to_thread(_narrow_existing, path)
    return path


def _narrow_existing(path: Path) -> None:
    """Narrow an existing broader history file to owner-only (0600, POSIX). Never creates one."""
    try:
        if os.name == 'posix' and stat.S_IMODE(os.stat(path).st_mode) & 0o077:
            os.chmod(path, 0o600)
    except OSError:
        pass


def _carries_credential(text: str) -> bool:
    """A suggestion is painted beside the caret in every chat of the profile, on whatever screen is
    shared, so a prompt with a credential shape is never one. The shapes are the redactor's: no vault
    value and no redaction setting decides, and a prompt that only looks like one is left out too."""
    from agent.redact import redact_credential_shapes
    return redact_credential_shapes(text, force=True, redact_url_credentials=True, keep_phone_numbers=True) != text


def _read(path: Path) -> list[str]:
    from prompt_toolkit.history import FileHistory
    seen, entries = set(), []
    for text in FileHistory(str(path)).load_history_strings():  # newest first
        text = text.strip()
        if not text or len(text) > _MAX_ENTRY_CHARS or text in seen or _carries_credential(text):
            continue
        seen.add(text)
        entries.append(text)
        if len(entries) >= _MAX_ENTRIES:
            break
    return entries


def _ensure_owner_only(path: Path) -> None:
    """Create the history file owner-only (0600) and tighten an existing broader one (POSIX)."""
    try:
        os.close(os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600))
    except OSError:
        return
    _narrow_existing(path)


def _append(path: Path, text: str) -> bool:
    """True when the file now holds ``text`` as its newest entry, False when it was left out."""
    from prompt_toolkit.history import FileHistory
    # The file is plaintext and every surface completes from it: Desktop adds no credential to it.
    if _carries_credential(text):
        return False
    # Creates the file 0600 when it is missing, and narrows one that another writer made broader since
    # `_history_file` looked (an older TUI or CLI that runs beside the owner).
    _ensure_owner_only(path)
    history = FileHistory(str(path))
    # The CLI never stores the same prompt twice in a row; neither does Desktop.
    if next(iter(history.load_history_strings()), None) != text:
        history.store_string(text)
    return True


async def list_history(connection, ref, params):
    if set(params) - {'profile'}:
        raise AuthorityRefusal('invalid_params')
    path = await _history_file(connection, params)
    return {'entries': await asyncio.to_thread(_read, path)}


async def add_history(connection, ref, params):
    text = params.get('text')
    if set(params) - {'profile', 'text'} or not isinstance(text, str):
        raise AuthorityRefusal('invalid_params')
    path = await _history_file(connection, params)
    # `remembered: False` tells the sender to drop the prompt it already cached for instant completion.
    remembered = bool(text.strip()) and await asyncio.to_thread(_append, path, text.strip())
    return {'ok': True, 'remembered': remembered}


def handlers(connection):
    from functools import partial
    return {'prompt.history.list': partial(list_history, connection),
            'prompt.history.add': partial(add_history, connection)}
