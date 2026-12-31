"""The terminal settings in effect for the code that asks, read as the terminal tool itself reads them."""

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path

# Each readable setting, with its value when nothing sets it.
TERMINAL_SETTINGS = {
    "terminal.backend": "local", "terminal.cwd": ".", "terminal.home_mode": "auto", "terminal.sandbox_dir": "",
}


def terminal_setting(key: str, configured: object, home: Path,
                     owner_scope: Callable[[Path], AbstractContextManager[None]]) -> str:
    """*key* for the calling session of the profile at *home*, else that profile's own value.

    A session's bound policy is complete, so a key it lacks has its default there: the profile's *configured*
    value may belong to a backend the session does not use. Raises `RuntimeError` when the policy cannot be read.
    """
    from agent.runtime_scope import bind_profile_scope
    from agent.secret_scope import is_multiplex_active
    from hermes_cli.profile_env import is_process_home
    from hermes_cli.terminal_env import terminal_config_env_var_for_key
    from terminal_backends.hosted_scope import hosted_scope
    from terminal_backends.terminal_scope import TerminalPolicyUnavailable, get_terminal_scope, terminal_env

    default = TERMINAL_SETTINGS[key]
    profile_value = default if configured is None else str(configured)
    if hosted_scope() is not None:  # it has no terminal policy, and may not bind a profile's
        return profile_value
    with owner_scope(home):
        # The process environment holds the launch profile's settings, and once several profiles are served
        # not even reliably those. A caller bound without a policy gets the owner's instead.
        ambient = get_terminal_scope() is None
        unbound = ambient and (is_multiplex_active() or not is_process_home(home))
        with bind_profile_scope(home, hydrate_secrets=False, defer_terminal=True) if unbound else nullcontext():
            try:
                value = terminal_env(terminal_config_env_var_for_key(key) or "")
            except TerminalPolicyUnavailable as exc:
                raise RuntimeError(str(exc)) from exc
    return value or (profile_value if ambient and not unbound else default)
