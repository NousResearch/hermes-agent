"""``prompt.history.list`` / ``prompt.history.add``: the profile's typed-prompt history for Desktop.

The classic CLI and the TUI keep every prompt the owner typed in ``<profile home>/.hermes_history``
(prompt_toolkit's ``FileHistory`` format) and ghost-complete new input from it. Desktop reads and
appends the same file through the owner, so a prompt typed on any surface completes on every other.
Only the machine owner reads it: it spans every chat, so a peer or bot principal never does.
A prompt with a credential shape is the exception: it is neither served nor added.
"""
import asyncio
import os
import stat
from pathlib import Path

from persistence.core.errors import AuthorityRefusal

# Newest unique entries returned; a ghost suggestion of a huge paste helps no one.
_MAX_ENTRIES = 1000
_MAX_ENTRY_CHARS = 2000


def _history_file(connection, params) -> Path:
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
    return home / '.hermes_history'


def _carries_credential(text: str) -> bool:
    """A suggestion is painted beside the caret in every chat of the profile, on whatever screen is
    shared, so a prompt with a credential shape is never one. The shapes are the redactor's: no vault
    value and no redaction setting decides. A field that plainly holds none (``password: str``, ``API_KEY=``)
    does not count; any other prompt that only looks like one is left out too."""
    from agent.redact import redact_credential_shapes
    from agent.redaction.plain_values import drop_plain_fields

    def masked(value: str) -> bool:
        return redact_credential_shapes(
            value, force=True, redact_url_credentials=True, keep_phone_numbers=True) != value
    return masked(text) and masked(drop_plain_fields(text))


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
    """Create the history file owner-only (0600) and tighten an existing broader one (POSIX). A home its
    group shares and closes to everyone else (setgid, the NixOS module's 2770) keeps its modes: other
    members use this file too. In a 2755 home anyone could read it, so there it is tightened."""
    try:
        if os.name == 'posix':
            home = os.stat(path.parent).st_mode
            if home & stat.S_ISGID and not home & stat.S_IRWXO:
                return
        os.close(os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600))
        if os.name == 'posix' and stat.S_IMODE(os.stat(path).st_mode) & 0o077:
            os.chmod(path, 0o600)
    except OSError:
        pass


def _append(path: Path, text: str) -> bool:
    """True when the file now holds ``text`` as its newest entry, False when it was left out."""
    from prompt_toolkit.history import FileHistory
    # The file is plaintext and every surface completes from it: Desktop adds no credential to it.
    if _carries_credential(text):
        return False
    _ensure_owner_only(path)  # before the repeat check: a repeated prompt still tightens an older 0644 file
    history = FileHistory(str(path))
    # The CLI never stores the same prompt twice in a row; neither does Desktop.
    if next(iter(history.load_history_strings()), None) != text:
        history.store_string(text)
    return True


async def list_history(connection, ref, params):
    if set(params) - {'profile'}:
        raise AuthorityRefusal('invalid_params')
    path = _history_file(connection, params)
    return {'entries': await asyncio.to_thread(_read, path)}


async def add_history(connection, ref, params):
    text = params.get('text')
    if set(params) - {'profile', 'text'} or not isinstance(text, str):
        raise AuthorityRefusal('invalid_params')
    path = _history_file(connection, params)
    # `remembered: False` tells the sender to drop the prompt it already cached for instant completion.
    remembered = bool(text.strip()) and await asyncio.to_thread(_append, path, text.strip())
    return {'ok': True, 'remembered': remembered}


def handlers(connection):
    from functools import partial
    return {'prompt.history.list': partial(list_history, connection),
            'prompt.history.add': partial(add_history, connection)}
