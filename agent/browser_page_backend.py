"""Browser page backend ABC: a browser that owns its pages outside Hermes's CDP session.

``browser_vault`` inspects and fills the page the agent is driving. For ``browser_exec`` that page sits
behind the task's CDP supervisor. A plugin browser with its own transport (Camofox's REST server) has
no CDP endpoint, so it registers one of these via :meth:`PluginContext.register_browser_page_backend`
and the vault evaluates its inspection, origin-check and fill scripts through it instead.

Core keeps the secret contract: it wraps every secret-bearing script so a page exception never reaches
the backend's error text, replaces any failure on that path with fixed text, and registers the filled
value with the browser-result redaction boundary. The backend only carries the script to its page, and
core refuses an answer that is not a :data:`PageValue`.
"""

import abc
from math import isfinite
from typing import Protocol, TypeAlias, TypeGuard

from agent.provider_base import ProviderBase

PageValue: TypeAlias = None | bool | int | float | str | list["PageValue"] | dict[str, "PageValue"]
"""A plain JSON value returned from page JavaScript."""


def is_page_value(value: object) -> TypeGuard[PageValue]:
    """True when ``value`` is plain JSON data: built-in scalars, lists, and dicts keyed by strings."""
    if type(value) is float:
        return isfinite(value)
    if value is None or type(value) in (bool, int, str):
        return True
    if type(value) is list:
        return all(is_page_value(item) for item in value)
    if type(value) is dict:
        return all(type(key) is str and is_page_value(item) for key, item in value.items())
    return False


class BrowserBackend(Protocol):
    """A live page transport. Registration and page ownership stay with the host."""

    @property
    def name(self) -> str:
        """The backend's name."""
        ...

    def has_page(self, task_id: str) -> bool:
        """Whether this task already has a live page."""
        ...

    def evaluate(self, task_id: str, expression: str, *, secret: bool) -> PageValue:
        """Evaluate JavaScript on the task's current page. `secret` marks an expression that holds a credential."""
        ...


class BrowserPageBackend(ProviderBase):
    """A plugin browser whose live page ``browser_vault`` can evaluate JavaScript on."""

    @abc.abstractmethod
    def has_page(self, task_id: str) -> bool:
        """True when this backend already holds a live page for ``task_id`` (the agent navigated it).

        Cheap and side-effect free: never open a tab or a session to answer. ``False`` lets the vault
        fall back to the CDP session."""

    @abc.abstractmethod
    def evaluate(self, task_id: str, expression: str, *, secret: bool) -> PageValue:
        """Evaluate ``expression`` on the task's current page and return its value; raise on failure.

        Never open a tab. With ``secret=True`` the expression embeds a credential: send it only over a
        transport that keeps it out of argv and off the network in clear text (loopback or HTTPS), never
        follow a redirect with it, and never log it. Exception text on that path is discarded by core.

        Return the expression's own value as plain JSON data (:data:`PageValue`); core refuses anything
        else. Do not resolve it as a promise or thenable. Every vault script answers synchronously with a
        null-prototype object, so a transport that awaits still gets the script's verdict, but a
        non-null-prototype value it awaited would be resolved through the page's
        ``Object.prototype.then``, i.e. answered by the page."""
