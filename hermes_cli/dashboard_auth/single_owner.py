"""Hermes has one owner: every account a dashboard sign-in admits acts as that owner.

Sign-in only decides whether a browser may open the dashboard or Webapp; it never creates a second
identity, so a signed-in person gets the owner's chats, memory, agent and terminal. A provider that
cannot promise a single account (``DashboardAuthProvider.single_account`` unset: self-hosted OIDC,
whose IdP app decides who signs in, and any third-party provider) is named here, so the serve
startup log, ``hermes doctor`` and Desktop's Web Access pane can say so and point at the docs.
"""
from __future__ import annotations

from hermes_cli.dashboard_auth.registry import list_session_providers

DOCS_URL = "https://hermes-agent.nousresearch.com/docs/user-guide/features/web-dashboard#one-owner-per-hermes"


def multi_account_providers() -> list[str]:
    """Names of the registered sign-in providers that may admit more than one account."""
    return [p.name for p in list_session_providers() if not p.single_account]


def multi_account_warning(names: list[str]) -> str:
    """The warning for *names* (from :func:`multi_account_providers`, non-empty)."""
    return (
        f"Dashboard sign-in through {', '.join(names)} can admit more than one account. Hermes has "
        "one owner: everyone who signs in acts as you, with the same chats, memory, agent and "
        "terminal. Give each person their own Hermes profile or instance. "
        f"See {DOCS_URL}")
