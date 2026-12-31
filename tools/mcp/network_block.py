"""A web page where an MCP or sign-in server should have answered: something on the way blocked the request.

Separate from ``errors``, and its page check separate from ``agent.api_error_summary``: a process that outlives
``hermes update`` keeps those in memory and loads newer modules beside them, so a name added to them would fail it.
"""

import re
from typing import Optional

_BLOCKED = "A network filter, proxy, VPN or firewall is probably blocking this"


def blocked_notice(text: str) -> Optional[str]:
    """What to tell the user when *text* is an HTML page, else None. Servers refuse a credential in JSON, in
    plain text or with no body; the caller decides which statuses can still be the server's own page."""
    if not re.search(r"<!doctype html|<html", text, re.IGNORECASE):
        return None
    title = re.search(r"<title[^>]*>([^<]+)</title>", text, re.IGNORECASE)
    titled = f' titled "{" ".join(title[1].split())[:120]}"' if title else ""
    return f"{_BLOCKED}: a web page{titled} answered instead of the server"


def names_block(text: str) -> bool:
    """Whether *text* already carries a :func:`blocked_notice`."""
    return _BLOCKED in text
