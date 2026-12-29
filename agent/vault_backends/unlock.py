"""Per-process unlock state for external password managers.

An unlock is a session token minted by the manager's CLI from the master
password (``op signin --raw`` / ``bw unlock --raw``). The token lives in
process memory only, keyed by (profile home, backend). Settings unlocks last
until Lock or process exit; chat unlocks also end with their owner. It is held
inside a closure, so no module attribute exposes it to a plain import or a
dump of module state, and it reaches only the manager CLI call that uses it
(as that child's ``BW_SESSION`` / ``OP_SESSION*``), never ``os.environ``.
That stops casual and accidental access, not code running in this process,
which can always read its memory: the boundary for third-party plugins is
``plugins.isolation: host``. The master password itself is consumed by the
CLI call and dropped; no secret is written to disk or env. A user's Lock leaves an
empty marker file beside the vault, so it still holds after a restart.

The surface owns the prompt: ``set_unlock_prompt_callback`` is installed by
the CLI panel / TUI gateway bridge for the current thread, exactly like the
sudo-password callback. Headless contexts (cron, webhook, api_server,
single-query) can use an existing unlock but cannot prompt for one.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, NamedTuple, Optional

from hermes_dir_acl import make_user_dir

_callback_tls = threading.local()

# Every prompt below raises VaultPromptUnavailable when no one answered it (see the class).
UnlockPrompt = Callable[[str, str], str]  # (backend_name, display_name) -> master password ("" = cancelled)
# (origin, site label) -> {"identifier": str, "password": str} or None when the user declines. The
# surface owns the masked fields; the tool stores the answer in the local vault and fills at once.
SaveLoginPrompt = Callable[[str, str], Optional[dict[str, str]]]


def set_unlock_prompt_callback(cb: Optional[UnlockPrompt]) -> None:
    """Register the current surface's masked master-password prompt (per-thread slot)."""
    _callback_tls.prompt = cb


def get_unlock_prompt_callback() -> Optional[UnlockPrompt]:
    return getattr(_callback_tls, "prompt", None)


# (site, hint) -> the one-time code the user reads off their phone/email/app, "" when declined.
CodePrompt = Callable[[str, str], str]


def set_code_prompt_callback(cb: Optional[CodePrompt]) -> None:
    """Register the surface's "enter the code {site} sent you" prompt, per thread."""
    _callback_tls.code = cb


def get_code_prompt_callback() -> Optional[CodePrompt]:
    return getattr(_callback_tls, "code", None)


class VaultPromptUnavailable(Exception):
    """Any vault prompt (unlock, save login, one-time code) raises this when nobody answered it: no
    client attached, a client without the card (an error response), a timeout. An answered decline stays
    ``""`` / ``None``, so the tool never blames the user for a prompt they never saw or never answered."""


def set_save_login_prompt_callback(cb: Optional[SaveLoginPrompt]) -> None:
    """Register the surface's "save this login" prompt (identifier + masked password), per thread."""
    _callback_tls.save_login = cb


def get_save_login_prompt_callback() -> Optional[SaveLoginPrompt]:
    return getattr(_callback_tls, "save_login", None)


def _key(backend: str) -> tuple[str, str]:
    # Tokens are profile-scoped: a Desktop gateway hosts several profiles in one process and
    # profile B must never reuse (or lock) profile A's manager session.
    from hermes_constants import get_hermes_home
    return (str(get_hermes_home()), backend)


_current_session_tls = threading.local()


def set_current_session_id(session_id: Optional[str]) -> None:
    """Gateway surfaces bind the session running on this thread so an unlock records its owner."""
    _current_session_tls.sid = session_id


def get_current_session_id() -> Optional[str]:
    """The session bound on this thread (``tools.context`` carries it to tool workers)."""
    return getattr(_current_session_tls, "sid", None)


_Key = tuple[str, str]  # (profile home, backend)


@dataclass(slots=True)
class _Token:
    value: str = field(repr=False)
    owner: Optional[str]


class _TokenOps(NamedTuple):
    live: Callable[[_Key], Optional[str]]
    begin: Callable[[_Key], int]
    commit: Callable[[_Key, str, Optional[int], Optional[str]], bool]
    lock_profile: Callable[[str, Optional[str]], None]
    release: Callable[[str], None]
    lock_everything: Callable[[], None]
    expire: Callable[[_Key], None]
    held: Callable[[_Key], bool]


def _token_store() -> _TokenOps:
    """The token state, reachable only through the closures returned here.

    The lock generation per key is bumped by every lock, and an unlock that started before the bump
    must not commit its token afterwards (a slow `bw unlock` child would otherwise silently undo an
    acknowledged Lock). Sibling sessions in a profile never release each other's tokens.
    """
    guard = threading.Lock()
    tokens: dict[_Key, _Token] = {}
    generations: dict[_Key, int] = {}

    def user_lock(key: _Key) -> Path:
        """Exists while the user's Lock holds; only an unlock removes it. On disk because the manager's app
        remembers its approval across a Hermes restart."""
        return Path(key[0]) / "vault" / f"{key[1]}.locked"

    def forget(key: _Key) -> None:
        tokens.pop(key, None)
        generations[key] = generations.get(key, 0) + 1

    def live(key: _Key) -> Optional[str]:
        with guard:
            token = tokens.get(key)
            return token.value if token else None

    def begin(key: _Key) -> int:
        with guard:
            return generations.get(key, 0)

    def commit(key: _Key, value: str, generation: Optional[int], owner: Optional[str]) -> bool:
        with guard:
            if generation is not None and generation != generations.get(key, 0):
                return False
            tokens[key] = _Token(value, owner)
            user_lock(key).unlink(missing_ok=True)
            return True

    def lock_profile(home: str, backend: Optional[str]) -> None:
        with guard:
            # Bump the generation for every key the lock names (not only the ones holding a token):
            # an unlock that is still running for this backend must see the lock when it returns.
            keys = {k for k in [*tokens, *generations] if k[0] == home and (backend is None or k[1] == backend)}
            if backend is not None:
                keys.add((home, backend))
            for key in keys:
                forget(key)
            if backend is not None:  # the user named it; locking all is a session ending
                marker = user_lock((home, backend))
                make_user_dir(marker.parent, mode=0o700, parents=True, exist_ok=True)
                marker.touch(mode=0o600)

    def release(session_id: str) -> None:
        with guard:
            for key in [k for k, token in tokens.items() if token.owner == session_id]:
                forget(key)

    def lock_everything() -> None:
        with guard:
            for key in list(tokens):
                forget(key)

    def expire(key: _Key) -> None:
        with guard:
            forget(key)

    def held(key: _Key) -> bool:
        with guard:
            return user_lock(key).exists()

    return _TokenOps(live, begin, commit, lock_profile, release, lock_everything, expire, held)


_tokens = _token_store()


def get_session_token(backend: str) -> Optional[str]:
    return _tokens.live(_key(backend))


def begin_unlock(backend: str) -> int:
    """Snapshot the lock generation before spawning the manager CLI; pass it to ``store_session_token``."""
    return _tokens.begin(_key(backend))


def store_session_token(backend: str, token: str, generation: Optional[int] = None) -> bool:
    """Commit an unlock. Returns False (and drops the token) when a Lock happened since ``begin_unlock``."""
    return _tokens.commit(_key(backend), token, generation, get_current_session_id())


def lock(backend: Optional[str] = None) -> None:
    """The user locks one backend: forget its session and hold until they unlock, across restarts too.
    None = a CLI session ended: forget every session of the profile, hold nothing."""
    _tokens.lock_profile(_key("")[0], backend)


def expire(backend: str) -> None:
    """The manager itself rejected the session. Unlike ``lock``, not the user's decision."""
    _tokens.expire(_key(backend))


def locked_by_user(backend: str) -> bool:
    """The user pressed Lock and has not unlocked since, so the agent must not unlock without asking."""
    return _tokens.held(_key(backend))


def release_session(session_id: str) -> None:
    """A gateway session ended: drop only the tokens that session unlocked."""
    _tokens.release(session_id)


def lock_all_profiles() -> None:
    """Process shutdown: drop every token."""
    _tokens.lock_everything()


def is_unlocked(backend: str) -> bool:
    return get_session_token(backend) is not None


def can_prompt_here(prompt: Optional[Callable] = None) -> bool:
    """False in contexts where no human can answer (cron, webhook, api_server, -q). ``prompt`` is the
    callback the caller is about to use (default: the unlock prompt): a chat surface installs only the
    one-time-code prompt, and keying off the unlock prompt would report that nobody can answer."""
    from approval.context import _no_user_can_answer
    if _no_user_can_answer():
        return False
    return (prompt if prompt is not None else get_unlock_prompt_callback()) is not None
