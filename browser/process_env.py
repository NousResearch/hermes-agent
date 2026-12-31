"""Environment of the browser processes Hermes starts (Chromium, ``lightpanda serve``)."""

from __future__ import annotations

from browser import session


def browser_process_env() -> dict[str, str]:
    """:func:`browser.session.build_browser_env` without the AWS variables.

    The shared child policy keeps the user's ``AWS_*`` variables for the terminal
    (``terminal_backends.local_env_policy``). A browser runs web pages and has no use for them. The whole prefix
    goes, because the credential variables have many names. ``browser_exec``'s Python gets what the terminal gets.
    """
    return {name: value for name, value in session.build_browser_env().items()
            if not name.upper().startswith("AWS_")}
