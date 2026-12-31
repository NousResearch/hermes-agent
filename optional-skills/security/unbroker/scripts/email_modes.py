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
WEAK_LINK = 1  # score of a link on a broker domain that nothing ties to the opt-out

# A declared address on one of these does not make the domain the broker's: anyone can get a page
# (told apart only by its path), a subdomain, or a mailbox there.
_SHARED_HOSTS = {"google.com", "forms.gle", "office.com", "cloud.microsoft", "jotform.com", "airtable.com",
                 "surveymonkey.com", "smartsheet.com", "hsforms.com", "onetrust.com", "trustarc.com"}
_TENANT_HOSTS = {"zendesk.com", "freshdesk.com", "typeform.com", "formstack.com", "wufoo.com",
                 "github.io", "wixsite.com", "wordpress.com"}
_COUNTRY_SUFFIX = r"(ac|co|com|edu|gob|gov|gv|ltd|me|ne|net|or|org|plc)\.[a-z]{2}"  # co.uk, com.au
_FREEMAIL = {"gmail.com", "googlemail.com", "outlook.com", "hotmail.com", "live.com", "yahoo.com", "aol.com",
             "icloud.com", "me.com", "fastmail.com", "proton.me", "protonmail.com", "gmx.com", "zoho.com"}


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


def _host(address: str) -> str:
    """Lower-case hostname of a URL or email address, without port, path or query; "" when it has none."""
    try:
        absolute = re.match(r"https?://", address, re.IGNORECASE)
        host = (urlsplit(address if absolute else "//" + address).hostname or "").rstrip(".")
    except ValueError:
        return ""
    return host if re.fullmatch(r"[a-z0-9.-]+\.[a-z0-9-]+", host) else ""


def _own_domain(host: str) -> str:
    """The part of a declared host that belongs to the broker alone; "" when none of it does."""
    labels = host.split(".")
    tail = ".".join(labels[-2:])
    if tail in _SHARED_HOSTS:
        return ""
    if tail in _TENANT_HOSTS or re.fullmatch(_COUNTRY_SUFFIX, tail):
        return ".".join(labels[-3:]) if len(labels) > 2 else ""
    return tail  # mailer.intelius.com -> intelius.com


def _declared_host(url: str | None) -> str:
    """Hostname of a URL as a broker record holds it: maybe inside a sentence or without a scheme."""
    m = re.search(r"(?<![=/])https?://\S+", url or "", re.IGNORECASE)  # not one inside a query or path
    return _host((m.group(0) if m else url or "").rstrip(".,;!)"))


def broker_domains(broker: dict) -> list[str]:
    """Domains this broker legitimately mails from: its site, opt-out and deletion pages, and the
    domains of the addresses `emailer.broker_addresses` lets us write to."""
    optout = broker.get("optout") or {}
    deletion = optout.get("deletion") or {}
    urls = (optout.get("url"), (broker.get("search") or {}).get("url"), deletion.get("url"))
    hosts = [_declared_host(url) for url in urls]
    links = [link.get("url") or "" for link in optout.get("links") or []]
    mailtos = [url[7:] for url in links if url.lower().startswith("mailto:")]
    for address in (optout.get("email"), deletion.get("email"), *mailtos):
        # may hold a display name, several recipients or ?subject=
        mail_hosts = (_host(h.rstrip(".")) for h in re.findall(r"@([\w.-]+)", (address or "").split("?")[0]))
        hosts += [h for h in mail_hosts if h not in _FREEMAIL]
    return sorted({_own_domain(h) for h in hosts if h} - {""})


def _on_broker_domain(link: str, domains: list[str]) -> bool:
    """True when the link's host is one of the broker's domains or a subdomain of one.

    The host is what a browser would open, so a spelling that parsers read differently
    (a backslash, a host with other characters) never counts.
    """
    host = _host(link)
    return "\\" not in link and any(host == d or host.endswith("." + d) for d in domains)


def is_plain_home_page(link: str) -> bool:
    """True for a link with nothing after the host that could identify a request, unless a subdomain
    holds an opt-out hint. A hint in the broker's own name (beenverified.com) does not count."""
    parts, host = urlsplit(link), _host(link)
    subdomain = host.removesuffix(_own_domain(host))
    return not (parts.path.strip("/") or parts.query or parts.fragment or any(h in subdomain for h in _VERIFY_HINTS))


def score_verification_link(email_body: str, broker: dict | None = None) -> tuple[int, str | None]:
    """Return (score, link) for the best opt-out/verification link in an email body, or (0, None).

    Anti-phishing: a link is only returned if its host is on one of the broker's own
    domains. The broker's name elsewhere in a URL, or in the email text, never makes a link
    on another host eligible. The opt-out page's own host and an opt-out hint in the URL rank
    a link higher; one with neither scores WEAK_LINK (it may be any page of the broker's site).
    """
    broker = broker or {}
    domains = broker_domains(broker)
    page = (broker.get("optout") or {}).get("url") or (broker.get("search") or {}).get("url")
    page_host = _declared_host(page).removeprefix("www.")
    best_score, best_link = 0, None
    for found in _LINK_RE.findall(email_body or ""):
        link = found.rstrip(".,;!")  # sentence punctuation, not part of the URL
        if not _on_broker_domain(link, domains):
            continue
        score = WEAK_LINK
        if page_host and _on_broker_domain(link, [page_host]):
            score += 3
        if any(h in link.lower() for h in _VERIFY_HINTS):
            score += 2
        if score > best_score:
            best_score, best_link = score, link
    return best_score, best_link


def extract_verification_link(email_body: str, broker: dict | None = None) -> str | None:
    """Return the most likely opt-out/verification link from an email body."""
    return score_verification_link(email_body, broker)[1]
