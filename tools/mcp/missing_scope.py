"""A call the server refused with HTTP 403 ``insufficient_scope``: the sign-in is valid but was not given that access.

Separate from ``errors`` and ``call_failures``: a process that outlives ``hermes update`` keeps those in
memory and loads newer modules beside them, so a name added to them would fail its next MCP call.
"""

import re
from typing import Optional

_MISSING_SCOPE_MSG = (
    "MCP server '{s}' refused this call because the current sign-in was not given the access it needs{scopes}. The "
    "call did NOT run. The sign-in is still valid and other tools on this server keep working. Do NOT retry this tool "
    "— ask the user whether to allow it. If so, they first {first}, then run `hermes mcp login {s}`. If the server "
    "still refuses after that, their account does not have this access.")
# The server wrote these names and the user is asked to run them, so only plain ones reach a command.
_PLAIN_SCOPES = re.compile(r"[\w.:/+*@ -]{1,1000}", re.ASCII)


def insufficient_scope(response) -> Optional[str]:
    """The scopes a 403 ``insufficient_scope`` challenge asks for (``""`` when it names none), else None."""
    if response.status_code != 403:
        return None
    from mcp.client.auth.utils import (  # health: allow PLC0415 -- the MCP SDK is an optional, lazy import
        extract_field_from_www_auth, extract_scope_from_www_auth)
    if extract_field_from_www_auth(response, "error") != "insufficient_scope":
        return None
    return extract_scope_from_www_auth(response) or ""


def missing_scope_message(server_name: str, missing: str, granted: Optional[str]) -> str:
    """What to tell the model. A plain re-login asks for the same scopes again, so the fix sets ``oauth.scope``
    to the *granted* scopes plus the *missing* ones first."""
    plain = _PLAIN_SCOPES.fullmatch(missing) is not None
    if plain and granted and _PLAIN_SCOPES.fullmatch(granted) and re.fullmatch(r"[\w-]+", server_name, re.ASCII):
        wanted = " ".join(dict.fromkeys([*granted.split(), *missing.split()]))
        first = f'run `hermes config set mcp_servers.{server_name}.oauth.scope "{wanted}"`'
    else:
        first = f"set `oauth.scope` for '{server_name}' in config.yaml to the scopes it already uses plus the missing ones"
    return _MISSING_SCOPE_MSG.format(s=server_name, scopes=f" ({missing})" if plain else "", first=first)
