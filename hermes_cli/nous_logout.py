"""The shared Nous login's part of ``hermes logout``."""

from __future__ import annotations

from typing import Any, Callable

from hermes_cli.auth_nous import _clear_shared_nous_state, _nous_shared_store_path, _read_shared_nous_state


def clear_shared_login(reset_config: Callable[[], Any] | None) -> None:
    """Remove the login the profiles share, finish the logout with *reset_config*, then end the command with an
    error that names the shared file if it is still there.

    ``_clear_shared_nous_state`` only logs a failure, which is right for a token that is already dead. After a
    logout the file still holds a working login, and the next start would sign this profile in with it again.
    """
    _clear_shared_nous_state("logout")
    if reset_config is not None:
        reset_config()
    if _read_shared_nous_state() is not None:
        path = _nous_shared_store_path()
        raise SystemExit(
            f"Signed out of this profile, but the Nous login shared by your profiles is still in {path}: it could "
            f"not be removed, and Hermes would sign in with it again. Delete that file to finish logging out."
        )
