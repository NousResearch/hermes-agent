"""A call the server refused with HTTP 403 ``insufficient_scope``: the sign-in is valid but was not given that access.

Separate from ``errors`` and ``call_failures``: a process that outlives ``hermes update`` keeps those in
memory and loads newer modules beside them, so a name added to them would fail its next MCP call.
"""

import re
from typing import Optional

from hermes_constants import display_hermes_home, profile_cli_selector

_MISSING_SCOPE_MSG = (
    "MCP server '{s}' refused this call because the current sign-in was not given the access it needs{scopes}. The "
    "call did NOT run. The sign-in is still valid and other tools on this server keep working. Do NOT retry this tool "
    "— {ask}")
_ALLOW_IT = (
    "ask the user whether to allow it. If so, they first {first}, then run `hermes {p}mcp login {s}`. If the server "
    "still refuses after that, their account does not have this access.")
_ASK_ELSEWHERE = (
    "tell the user that the server {why}, so signing in again will not help: the server's documentation or its admin "
    "has to say which permission this tool needs.")
APPROVAL_PENDING_MSG = (
    "The call to MCP server '{s}' timed out while it waited for the user to allow more access in the browser. The "
    "outcome is UNKNOWN: if they approve now, the call may still run. Do NOT call it again before checking whether it "
    "took effect.")
# The server wrote these names and the user is asked to run them, so only plain ones reach a command.
_PLAIN_SCOPES = re.compile(r"[\w.:/+*@ -]{1,1000}", re.ASCII)
# ``name="quoted"`` or ``name=token`` (RFC 9110 section 11.2).
_AUTH_PARAMS = re.compile(r'(?<![\w-])([\w-]+)\s*=\s*(?:"((?:[^"\\]|\\.)*)"|([^\s,"]+))', re.ASCII)


def insufficient_scope(response) -> Optional[str]:
    """The scopes a 403 ``insufficient_scope`` challenge asks for (``""`` when it names none), else None.

    Not read with the SDK's helpers: they miss ``Scope=``, take ``scope=`` inside a description for the parameter
    and return an empty one as two quote marks."""
    if response.status_code != 403:
        return None
    challenge: dict[str, str] = {}
    for name, quoted, token in _AUTH_PARAMS.findall(response.headers.get("WWW-Authenticate", "")):
        challenge.setdefault(name.lower(), quoted or token)
    return challenge.get("scope", "") if challenge.get("error") == "insufficient_scope" else None


def missing_scope_message(server_name: str, missing: str, known: str) -> str:
    """What to tell the model. A plain re-login asks for the same scopes again, so the fix first sets
    ``oauth.scope`` to the *known* scopes (configured, then granted) plus the *missing* ones."""
    if not _PLAIN_SCOPES.fullmatch(missing):
        why = "named the permission in a form that is not safe to show" if missing else "did not name the permission"
        return _MISSING_SCOPE_MSG.format(s=server_name, scopes="", ask=_ASK_ELSEWHERE.format(why=why))
    profile = profile_cli_selector()
    if _PLAIN_SCOPES.fullmatch(known) and re.fullmatch(r"[\w-]+", server_name, re.ASCII):
        wanted = " ".join(dict.fromkeys([*known.split(), *missing.split()]))
        first = f'run `hermes {profile}config set mcp_servers.{server_name}.oauth.scope "{wanted}"`'
    else:
        first = (f"set `oauth.scope` for '{server_name}' in {display_hermes_home()}/config.yaml to the scopes it already "
                 "uses plus the missing ones")
    ask = _ALLOW_IT.format(first=first, p=profile, s=server_name)
    return _MISSING_SCOPE_MSG.format(s=server_name, scopes=f" ({missing})", ask=ask)
