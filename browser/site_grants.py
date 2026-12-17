"""Restricted website access for the agent's browser (``browser.site_access: ask``).

In restricted mode the agent may only observe pages from origins the user granted. An origin is the exact
scheme, host and port (``http://localhost:3000`` and ``http://localhost:4000`` are two origins). Every
browser tool call runs inside the same :class:`browser.sensitive_pages.ShieldWatch` the sensitive-page shield
uses, which sees every tab, popup and frame, and every document a call opened on the way (redirect pages
included):

- before a call, each origin open in the browser that holds no grant is put to the user (once, for this
  session, or always); a call never runs while one is refused;
- after a call, any origin the call reached without a grant withholds the WHOLE result (output dropped,
  files and screenshots it wrote deleted); the next call asks for it.

``security.website_blocklist`` wins over any grant: a blocked origin is never offered and never observed.
Grants are ordinary approval keys (``browser-site:<origin>``): a session grant ends with the session, an
always grant is a ``command_allowlist`` entry in the profile's config.yaml, and removing that entry revokes it.
Grants are re-read on every call, so a revoked origin stops being readable in tabs that are already open.
"""

from __future__ import annotations

from typing import Iterable, Optional
from urllib.parse import urlsplit

from agent.i18n import t

RESTRICTED_MODE = "ask"
GRANT_PREFIX = "browser-site:"
_DEFAULT_PORTS = {"http": 80, "https": 443}


def restricted() -> bool:
    """True when this profile's ``browser.site_access`` is ``ask`` (default ``open``)."""
    from browser.session_cloud import browser_cfg
    return browser_cfg("site_access", "open", lambda v: str(v).strip().lower()) == RESTRICTED_MODE


def origin_of(url: str) -> Optional[str]:
    """``scheme://host[:port]`` for a page that loads content from a site; None for browser-internal and
    inline documents (``about:``, ``data:``, ``chrome:``, error pages), whose content comes from a page that
    is itself checked."""
    raw = (url or "").strip()
    if raw.lower().startswith("blob:"):
        raw = raw[5:]
    try:
        parts = urlsplit(raw)
        port = parts.port
    except ValueError:
        return None
    scheme = parts.scheme.lower()
    if scheme == "file":
        return "file://"
    if scheme not in _DEFAULT_PORTS or not parts.hostname:
        return None
    host = parts.hostname.lower().rstrip(".")
    if ":" in host:
        host = f"[{host}]"
    return f"{scheme}://{host}" + (f":{port}" if port and port != _DEFAULT_PORTS[scheme] else "")


def origins_of(urls: Iterable[str]) -> set[str]:
    return {o for u in urls if (o := origin_of(u))}


def grant_key(origin: str) -> str:
    return GRANT_PREFIX + origin


def _session_key() -> str:
    from approval import context
    return context.get_current_session_key()


def granted(origin: str) -> bool:
    """A session or always grant for ``origin``, read fresh (a revoked grant is gone on the next call)."""
    from approval import gate
    return gate.is_approved(_session_key(), grant_key(origin))


def denied(origin: str) -> Optional[str]:
    """The website-policy message when ``security.website_blocklist`` blocks ``origin`` (deny wins)."""
    from tools.website_policy import check_website_access
    block = check_website_access(origin)
    return block.get("message") if block else None


def _ask(origin: str) -> bool:
    from approval.prompt import request_elicitation_consent
    return request_elicitation_consent(
        t("approval.browser_site_message", origin=origin), t("approval.browser_site_description", origin=origin),
        surface="browser-site-access", title=t("approval.browser_site_title"),
        remember_key=grant_key(origin)) == "accept"


def admit(origins: set[str], once: set[str]) -> Optional[str]:
    """Before a call: ask for each open origin without a grant. A one-time answer is added to ``once`` (it
    covers this call only). Returns why the call may not run, or None."""
    for origin in sorted(origins):
        if message := denied(origin):
            return message
        if origin in once or granted(origin):
            continue
        if not _ask(origin):
            return f"the user did not grant access to {origin}"
        if not granted(origin):
            once.add(origin)
    return None


def unadmitted(origins: set[str], once: set[str]) -> list[str]:
    """After a call: origins it reached that are blocked or hold no grant for this call."""
    return sorted(o for o in origins if denied(o) or not (o in once or granted(o)))


def refusal(origins: list[str], reason: Optional[str], *, ran: bool) -> dict:
    """Tool result for a call withheld or refused for lack of a site grant (never the page content)."""
    if ran:
        error = (f"This call reached {', '.join(origins)}, which the user has not granted. Hermes discarded "
                 "its output and the files it wrote. Run your next step again: Hermes will ask the user about "
                 "that site first. Do not try to reach it another way.")
    else:
        error = (f"Hermes did not run this call: {reason}. Ask the user whether you may use that site, or "
                 "continue without it.")
    return {"success": False, "code": "site_not_granted", "error": error}
