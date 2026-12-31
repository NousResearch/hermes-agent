"""Masks the key a failed request was sent with when the provider's error repeats it.

The shape rules of ``agent.redact`` know vendor prefixes and header or field names. A key of a custom endpoint has
neither, and an error may repeat it percent-encoded (``my%2Dkey``) or JSON-escaped (``my\\u002dkey``). Here the
value itself is known: it is in the request the error carries, or on the agent that sent it.
"""

import logging
import re
from collections.abc import Callable
from contextlib import suppress
from typing import Any, Optional

# Headers and query parameters that carry a credential, by the word their name ends in: a proxy in front of the
# endpoint has its own (``CF-Access-Client-Secret``, ``?key=``), and ``extra_headers`` can name any.
_CREDENTIAL_NAME_RE = re.compile(
    r"(?!idempotency)(?:.*[-_])?(?:api|access|auth)?(?:authorization|key|token|secret|password)", re.IGNORECASE)
_SCHEME_RE = re.compile(r"(?:bearer|basic|token)\s+", re.IGNORECASE)
# Local servers take any key, so people type a word there (``ollama``, ``not-needed``). Masking that word would
# remove it from the provider's sentence and protect nothing.
_WORDS_RE = re.compile(r"(?:[A-Z]?[a-z]{1,15}|[A-Z]{1,15})(?:[-_ ](?:[A-Z]?[a-z]{1,15}|[A-Z]{1,15}))*")
_MIN_CHARS = 8
_MIN_PREVIEWED_CHARS = 18  # the shortest key ``agent.redact`` shows the ends of


def request_of(response: Any) -> Any:
    """The request *response* answers; None when it was built without one, where httpx's property raises."""
    with suppress(Exception):
        return response.request
    return None


def _credentials(request: Any) -> list[Any]:
    """The values of *request*'s credential headers and query parameters."""
    values: list[Any] = []
    for fields in (lambda: request.headers, lambda: request.url.params):
        with suppress(Exception):  # no request, or a stand-in without these
            values += [value for name, value in fields().items() if _CREDENTIAL_NAME_RE.fullmatch(name)]
    return values


def configured_credentials(agent: Any) -> list[Any]:
    """The credentials config adds to every request of *agent* (``extra_headers``, a query in the endpoint's URL). A
    reply that reports the failure itself carries no request, and such a header can replace ``agent.api_key``."""
    values: list[Any] = []
    for field in ("default_headers", "default_query"):
        with suppress(Exception):  # no client settings, or a stand-in agent
            values += [value for name, value in agent._client_kwargs[field].items() if _CREDENTIAL_NAME_RE.fullmatch(name)]
    return values


def _sent_values(error: Any) -> list[Any]:
    """The credentials of every request *error* (or a response) or an exception it was raised from carries."""
    values: list[Any] = []
    seen: set[int] = set()
    link: Any = error
    while link is not None and id(link) not in seen:
        seen.add(id(link))
        values += _credentials(request_of(link))
        with suppress(Exception):  # ``response`` can be a property that raises, too
            values += _credentials(link.response.request)
        link = getattr(link, "__cause__", None) or getattr(link, "__context__", None)
    return values


def sent_keys(error: Optional[BaseException], *known: Any) -> list[str]:
    """The credentials *error*'s request was sent with, and those of *known* that are strings; longest first."""
    values = _sent_values(error)
    keys = {_SCHEME_RE.sub("", value.strip(), count=1) for value in (*values, *known) if isinstance(value, str)}
    return sorted((key for key in keys if len(key) >= _MIN_CHARS and not _WORDS_RE.fullmatch(key)),
                  key=len, reverse=True)


def spelled(key: str) -> "re.Pattern[str]":
    """*key* with any of its characters percent-encoded or JSON-escaped (``\\uXXXX``, ``\\/``)."""
    return re.compile("".join(
        rf"(?:\\{{0,2}}{re.escape(char)}|(?i:%{ord(char):02x}|\\{{1,2}}u{ord(char):04x}))" if ord(char) < 128 else re.escape(char)
        for char in key))


def hide_sent_keys(hide: Callable[[str], str], error: Optional[BaseException], *known: Any) -> Callable[[str], str]:
    """*hide* that also masks *known* and the credentials *error*'s request was sent with, whatever ``security.redact_secrets``
    says. They go first: a shape rule that masks part of a key would leave the rest unrecognised. A key *hide*
    knows keeps the short form it gives it, which tells the user which of their keys was refused."""
    masks = []
    for key in sent_keys(error, *known):
        shown = hide(key)
        # Only the short form of the whole key: a rule that knows part of it (``name=value``) leaves the rest readable.
        previewed = len(key) >= _MIN_PREVIEWED_CHARS and shown == f"{key[:6]}...{key[-4:]}"
        masks.append((spelled(key), shown if previewed else "***"))
    if not masks:
        return hide

    def hidden(text: str) -> str:
        for pattern, mask in masks:
            text = pattern.sub(lambda _match, mask=mask: mask, text)
        return hide(text)

    return hidden


def hide_logged_keys(hide: Callable[[str], str], record: logging.LogRecord) -> Callable[[str], str]:
    """*hide* that also masks the credentials of the failed requests *record* logs: exceptions among its arguments
    and the one its traceback is of."""
    args = record.args if isinstance(record.args, tuple) else ()
    with suppress(Exception):  # an argument or exception with odd attributes must not cost the log line
        for error in (*args, record.exc_info[1] if record.exc_info else None):
            if isinstance(error, BaseException):
                hide = hide_sent_keys(hide, error)
    return hide
