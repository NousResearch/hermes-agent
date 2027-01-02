"""Launch flags that become process environment for the CLI or its session.

Split out of ``hermes_cli/main.py``. Each value set here is either a process-wide opt-in
(``--safe-mode``, ``--ignore-user-config``) or a behaviour value the gateway reads per session from
the launching shell's ``client_env`` (``--append-system-prompt``; see ``agent.session_client_env``).
"""

import os
import sys

APPEND_PROMPT_ENV = "HERMES_APPEND_SYSTEM_PROMPT"
_PROMPT_LIMIT = 128 * 1024


def check_prompt_env_size(name: str, value: str) -> None:
    # A Linux exec environment entry includes the name, equals sign and trailing NUL.
    if len(os.fsencode(value)) + len(name) + 2 > _PROMPT_LIMIT:
        print(f"Error: --append-system-prompt makes {name} exceed the 128 KiB launch limit; "
              "shorten the instructions.", file=sys.stderr)
        sys.exit(2)


def _apply_safe_mode(args) -> None:
    if not getattr(args, "safe_mode", False):
        return
    os.environ["HERMES_SAFE_MODE"] = "1"
    os.environ["HERMES_IGNORE_USER_CONFIG"] = "1"
    os.environ["HERMES_IGNORE_RULES"] = "1"


def _apply_user_config_bypass(args) -> None:
    """Apply the explicit config bypass before any startup config reads."""
    if getattr(args, "ignore_user_config", False):
        os.environ["HERMES_IGNORE_USER_CONFIG"] = "1"


def _apply_append_system_prompt(args) -> None:
    """``--append-system-prompt TEXT`` / ``--append-system-prompt-file PATH`` (both may be given; text
    first): this launch's addition after the session's system-prompt overlay. It rides the new
    session's ``client_env``, so it reaches only the sessions this process creates, never the shared
    gateway's other sessions."""
    resuming = getattr(args, "resume", None) or getattr(args, "continue_last", None)
    text = getattr(args, "append_system_prompt", None)
    path = getattr(args, "append_system_prompt_file", None)
    if resuming and (text or path):
        print("Note: --append-system-prompt applies only if this launch creates a new session; "
              "a resumed session keeps the prompt it was created with.", file=sys.stderr)
        if not getattr(args, "create_if_missing", False):
            return  # Even the file used to create this session may be gone.

    parts = [text]
    if path:
        try:
            expanded = os.path.expanduser(path)
            with open(expanded, "rb") as fh:
                raw = fh.read(_PROMPT_LIMIT + 1)
            if len(raw) > _PROMPT_LIMIT:
                print("Error: --append-system-prompt-file exceeds the 128 KiB launch limit; "
                      "shorten the instructions.", file=sys.stderr)
                sys.exit(2)
            parts.append(raw.decode("utf-8-sig", errors="replace").replace("\r\n", "\n").replace("\r", "\n"))
        except OSError as exc:
            print(f"Error: cannot read --append-system-prompt-file {path}: {exc}", file=sys.stderr)
            sys.exit(2)
    text = "\n\n".join(part.strip() for part in parts if part and part.strip())
    if text:
        try:
            check_prompt_env_size(APPEND_PROMPT_ENV, text)
            os.environ[APPEND_PROMPT_ENV] = text
        except ValueError as exc:
            print(f"Error: invalid --append-system-prompt: {exc}", file=sys.stderr)
            sys.exit(2)
