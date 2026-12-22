"""Which provider accounts may connect, judged only by the email domain the provider verified.

``tools.connectors.allowed_account_domains`` lists the domains an organization accepts. An account's
label and alias are names a person typed or the vendor guessed, so they are never evidence: only
``verifiedEmailDomain`` on the account record counts, and an account without one cannot be judged.
A connect or reconnect under the policy is refused unless that domain is listed. Accounts that
already exist are never deleted here; they carry a review status the user and Desktop can read.
"""

from __future__ import annotations

from typing import Any, Literal, Mapping, Optional

from tools.connectors.gateway import config as gateway_config

DomainReview = Literal["allowed", "refused", "unverified"]


def allowed_domains() -> frozenset[str]:
    return gateway_config.load_config().allowed_account_domains


def normalize_domain(value: Any) -> str:
    return str(value or "").strip().lower().lstrip("@").rstrip(".")


def domain_review(account: Mapping[str, Any], allowed: frozenset[str]) -> Optional[DomainReview]:
    """``None`` when no policy is set. ``label`` and ``alias`` are deliberately not read."""
    if not allowed:
        return None
    domain = normalize_domain(account.get("verifiedEmailDomain"))
    if not domain:
        return "unverified"
    return "allowed" if domain in allowed else "refused"


def connect_refusal(account: Optional[Mapping[str, Any]], allowed: frozenset[str]) -> Optional[str]:
    """Why a just-connected account may not be used, or ``None`` when it may."""
    if not allowed:
        return None
    review = domain_review(account or {}, allowed)
    if review == "allowed":
        return None
    listed = ", ".join(sorted(allowed))
    if review == "refused":
        domain = normalize_domain((account or {}).get("verifiedEmailDomain"))
        return f"This account's verified email domain ({domain}) is not one your organization allows ({listed})."
    return (f"Only accounts from {listed} may connect, and the provider did not report a verified "
            "email domain for this account, so it cannot be accepted.")


def review_text(review: Optional[DomainReview], account: Mapping[str, Any]) -> str:
    if review == "allowed":
        return "domain allowed"
    if review == "refused":
        return f"needs review: {normalize_domain(account.get('verifiedEmailDomain'))} not allowed"
    if review == "unverified":
        return "needs review: no verified domain"
    return ""
