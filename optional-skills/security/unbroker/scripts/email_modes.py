"""Email modes A/B/C helpers + anti-phishing verification-link extraction.

Mode A (default): render a ready-to-send draft to disk; the operator sends it.
Mode B/C: the agent SENDS via a Hermes email mechanism (IMAP/SMTP gateway,
`himalaya`, AgentMail, or Gmail via `google-workspace`) and READS the reply to
resolve the verification link with `extract_verification_link`. Those transports
are driven by the agent through native tools; this module stays network-free so
the hermetic tests pass.
"""
from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import urlsplit

import legal
import paths

_LINK_RE = re.compile(r"https?://[^\s\"'<>)\]]+", re.IGNORECASE)
_VERIFY_HINTS = ("opt", "remov", "verif", "confirm", "unsubscrib", "suppress", "delete", "privacy")


def render_draft(broker: dict, fields: dict, out_dir: Path | None = None) -> Path:
    """Mode A: write a ready-to-send opt-out email for the operator to send."""
    body = legal.render_optout_email(broker, fields)
    out_dir = out_dir or (paths.data_dir() / "drafts")
    out_dir.mkdir(parents=True, exist_ok=True)
    fp = out_dir / f"{broker.get('id', 'broker')}.txt"
    fp.write_text(body, encoding="utf-8")
    return fp


def render_request_draft(broker: dict, fields: dict, kind: str = "generic",
                         out_dir: Path | None = None) -> Path:
    """Mode A: write a ready-to-send request of a specific KIND.

    kind: generic | ccpa | ccpa_agent | ccpa_indirect | gdpr. Used for indirect-exposure
    (ccpa_indirect) and explicit legal requests, where the generic opt-out wording is wrong.
    The filename is suffixed with the kind so an indirect request does not overwrite an opt-out draft.
    """
    body = legal.render_request(kind, broker, fields)
    out_dir = out_dir or (paths.data_dir() / "drafts")
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if kind == "generic" else f"-{kind}"
    fp = out_dir / f"{broker.get('id', 'broker')}{suffix}.txt"
    fp.write_text(body, encoding="utf-8")
    return fp


def broker_domains(broker: dict) -> list[str]:
    """Domains this broker legitimately mails from (site domains + optout email domain)."""
    domains: list[str] = []
    for section in ("optout", "search"):
        url = ((broker.get(section) or {}).get("url")) or ""
        m = re.search(r"https?://([^/]+)", url)
        if m:
            domains.append(m.group(1).lower().removeprefix("www."))
    opt_email = (broker.get("optout") or {}).get("email")
    if opt_email and "@" in opt_email:
        domains.append(opt_email.rsplit("@", 1)[-1].lower())
    # strip subdomains to the registrable-ish tail (mailer.intelius.com -> intelius.com)
    tails = {".".join(d.split(".")[-2:]) for d in domains if d}
    return sorted(tails)


def _on_broker_domain(link: str, domains: list[str]) -> bool:
    """True when the link's host is one of the broker's domains or a subdomain of one.

    The host is what a browser would open, so a spelling that parsers read differently
    (a backslash, a host with other characters) never counts.
    """
    try:
        # sentence punctuation right after a bare host is captured with the link
        host = (urlsplit(link).hostname or "").rstrip(".,;!")
    except ValueError:
        return False
    if "\\" in link or not re.fullmatch(r"[a-z0-9.-]+", host):
        return False
    return any(host == d or host.endswith("." + d) for d in domains)


def extract_verification_link(email_body: str, broker: dict | None = None) -> str | None:
    """Return the most likely opt-out/verification link from an email body.

    Anti-phishing: a link is only returned if its host is on one of the broker's own
    domains; an opt-out hint in the URL ranks it higher. The broker's name elsewhere in
    a URL, or in the email text, never makes a link on another host eligible.
    """
    domains = broker_domains(broker or {})
    best_score, best_link = 0, None
    for link in _LINK_RE.findall(email_body or ""):
        if not _on_broker_domain(link, domains):
            continue
        score = 3
        if any(h in link.lower() for h in _VERIFY_HINTS):
            score += 2
        if score > best_score:
            best_score, best_link = score, link
    return best_link
