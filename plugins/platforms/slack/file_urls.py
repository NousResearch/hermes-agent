"""Which URLs a Slack file download may send the bot token to.

Downloads send the bot token as a Bearer header to a URL taken from the event payload
(``url_private[_download]``), so a forged URL could exfiltrate it to ANY host; the private-IP
SSRF check cannot close that hole. Every Slack host also serves the Web API, and Slack's router
rewrites paths in undocumented ways (``\\`` as ``/``, ``..;x`` as ``..``, ``/intl/<locale>/``
stripped), so only the file routes ``url_private[_download]`` and thumbnails use may carry it.
"""

import re
from urllib.parse import SplitResult, unquote, urlsplit

# Slack CDN hosts (``files.slack.com``, Enterprise Grid ``*.slack.com``, legacy
# ``*.slack-files.com``).
_HOST_SUFFIXES = (".slack.com", ".slack-files.com")
_EXACT_HOSTS = frozenset({"slack.com", "slack-files.com"})
_FILE_PATH_ROOTS = frozenset({"files-pri", "files-tmb"})


def is_slack_file_url(url: str) -> bool:
    """True when *url* is an https URL on a Slack CDN host with a Slack file path."""
    try:
        parsed = urlsplit(url)  # urlparse would hide a last segment's ";..." from .path
    except ValueError:
        return False
    return _is_slack_host(parsed) and _is_slack_file_path(parsed.path)


def is_slack_signin_redirect(url: str) -> bool:
    """Slack answers a file the token can't read with a redirect to ``https://<team>.slack.com/?redir=...``."""
    parsed = urlsplit(url)
    return _is_slack_host(parsed) and parsed.path in ("", "/")


def is_slack_signin_page(body: bytes) -> bool:
    """True when an HTML body links to Slack's sign-in page, as the page Slack serves in place of an
    unreadable file does. An uploaded page may link there too: compare the declared size first."""
    return re.search(rb"slack\.com/(workspace-)?signin", body) is not None


def _is_slack_host(parsed: SplitResult) -> bool:
    host = (parsed.hostname or "").lower().rstrip(".")
    return bool(host) and parsed.scheme == "https" and (
        host in _EXACT_HOSTS or host.endswith(_HOST_SUFFIXES))


def _is_slack_file_path(path: str) -> bool:
    """True for ``/files-pri/<id>...`` or ``/files-tmb/<id>...`` with no dot segment, read the way
    Slack reads it (%-decoded, ``\\`` as ``/``, ``;params`` dropped from each segment below the
    root). The root must match exactly: Slack sends a bare or ``;``-prefixed root to its web app."""
    path = re.sub(r"[/\\]+", "/", unquote(path))
    root, _, rest = path.lstrip("/").partition("/")
    segments = re.sub(r";[^/]*", "", rest).split("/")
    return root in _FILE_PATH_ROOTS and any(segments) and not {".", ".."} & set(segments)
