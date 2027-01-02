"""Signing a profile out of Nous, with the login the profiles share."""

from __future__ import annotations

import sys
from typing import Any, Callable

from hermes_cli import auth
from hermes_cli.anon_auth import is_guest_state
from hermes_cli.auth_nous import _clear_shared_nous_state, _nous_shared_store_path
from hermes_cli.login_inheritance import inherits_default_logins


def disconnect() -> tuple[bool, str | None]:
    """Sign this profile out of Nous for a Disconnect button: whether it was signed in, and what to tell the user
    if the login the profiles share stayed behind. Ending a free-tier guest is no logout, so that keeps the file."""
    guest = is_guest_state(auth.get_provider_auth_state("nous"))
    cleared = auth.clear_provider_auth("nous")
    return cleared, _remove_shared_login() if cleared and not guest else None


def clear_shared_login(reset_config: Callable[[], Any] | None) -> None:
    """Remove the login the profiles share, finish the logout with *reset_config*, then end the command with an
    error that names the shared file if it is still there."""
    left_behind = _remove_shared_login()
    try:
        if reset_config is not None:
            reset_config()
    except Exception:
        # The config error ends the command, and a retry may never get here: say it now or never.
        if left_behind:
            print(left_behind, file=sys.stderr)
        raise
    if left_behind:
        raise SystemExit(left_behind)


def _remove_shared_login() -> str | None:
    """Remove the login the profiles share; what to tell the user if it is still there.

    ``_clear_shared_nous_state`` only logs a failure, which is right for a token that is already dead. After a
    logout the file still holds a working login, and the next start would sign this profile in with it again.
    A profile on its own logins never does that: the file is the other profiles' login and stays.
    """
    if not inherits_default_logins():
        return None
    _clear_shared_nous_state("logout")
    return _left_behind()


def _left_behind() -> str | None:
    """What to tell the user unless the shared file is known to be gone. A file that cannot be read now may be
    readable at the next start, so only its absence counts, not a failed read."""
    path = _nous_shared_store_path()
    try:
        path.lstat()
    except FileNotFoundError:
        return None
    except OSError as exc:
        return (f"Signed out of this profile, but Hermes could not check that the Nous login shared by your profiles "
                f"is gone from {path}: {exc.strerror}. If that file is still there, delete it to finish logging out.")
    return (f"Signed out of this profile, but the Nous login shared by your profiles is still in {path}, and Hermes "
            f"could sign in with it again. Delete that file to finish logging out.")
