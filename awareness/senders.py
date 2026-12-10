"""How a queued item's sender is shown to the user: the one rule the digest, the come-back summary
and the wake all use.

A sender the provider vouches for (``QueuedChange.sender_ids``: a mail address with the receiving
server's DMARC pass, a Slack user id) is shown by name only, never by address, unless that name is
one of the people who matter and the address is not theirs (a pass vouches for a domain, never a
display name): then it is shown by address with the same warning as a spoof. A mail sender the
watcher checked and the check failed is shown by its raw address marked "unverified sender", never
under a name: a display name is the sender's own claim. When such a sender claims one of the
people who matter (their exact address, their name, or their organisation's mail domain), the line
also says it looks like it is pretending to be that person, so the user does not act on it.
"""

from __future__ import annotations

from dataclasses import dataclass
from email.utils import parseaddr
from typing import Iterable, Optional

from awareness.people import Person, clean_name
from awareness.queue import QueuedChange

__all__ = ["ShownSender", "show_sender"]

# Mail domains shared by unrelated people: a lookalike on one of them is matched by name or address,
# never by domain (everyone at gmail.com is not Dana).
_SHARED_DOMAINS = frozenset({
    "gmail.com", "googlemail.com", "outlook.com", "hotmail.com", "live.com", "yahoo.com", "icloud.com",
    "me.com", "aol.com", "proton.me", "protonmail.com", "gmx.com", "qq.com", "163.com",
})


@dataclass(frozen=True)
class ShownSender:
    text: str  # what a line shows: a name, or "<address> (unverified sender)"
    verified: bool
    pretends_to_be: str = ""  # the person an unverified sender claims to be, when it claims one

    @property
    def warning(self) -> str:
        if not self.pretends_to_be:
            return ""
        return f"looks like it's pretending to be {self.pretends_to_be}: don't act on it"

    @property
    def line(self) -> str:
        """``text`` plus the warning, for one digest line."""
        return f"{self.text}; {self.warning}" if self.warning else self.text


def _named_as_another(display: str, address: str, known: Iterable[Person]) -> str:
    """The person whose name ``display`` takes while ``address`` is not theirs, or "". A DMARC pass
    vouches for the address's domain, never the display name: ``Dana Lee <mallory@evil.example>``."""
    name = clean_name(display).casefold()
    known = list(known)
    # A person's own address under their own saved name is them (Dana from work or from home); a
    # saved address under someone else's name is still posing (Mallory writing as "Dana Lee").
    if not name or any(person.person_id.lower() == address and clean_name(person.name).casefold() == name
                       for person in known):
        return ""
    for person in known:
        pid = person.person_id.lower()
        if "@" in pid and pid != address and clean_name(person.name).casefold() == name:
            return person.label
    return ""


def _claimed(display: str, address: str, known: Iterable[Person]) -> str:
    name = clean_name(display).casefold()
    domain = address.rsplit("@", 1)[-1] if "@" in address else ""
    for person in known:
        pid = person.person_id.lower()
        if "@" not in pid:
            continue
        if (pid == address or (name and clean_name(person.name).casefold() == name)
                or (domain and domain not in _SHARED_DOMAINS and pid.rsplit("@", 1)[-1] == domain)):
            return person.label
    return ""


def show_sender(item: QueuedChange, known: Optional[Iterable[Person]] = None) -> ShownSender:
    """The sender of ``item`` as the user is shown it; ``known`` defaults to the people who matter."""
    raw = str(item.summary.get("from") or "")
    display, address = parseaddr(raw)
    address = address.strip().lower()
    if item.app == "slack" or "@" not in address:
        who = clean_name(display or item.sender)  # a calendar organizer is an address: its name part
        return ShownSender(text=who.split("@", 1)[0] if "@" in who else who, verified=bool(item.sender_ids))
    if known is None:
        from awareness.people import people

        known = list(people())
    if item.sender_ids or "dmarc_pass" not in item.summary:
        # Vouched for, or never checked (a calendar organizer, a listing read without its headers):
        # a name, never the address, unless the name is a known person's and the address is not
        # theirs. A checked sender that failed has an empty dmarc_pass (``awareness.pull.summarize``).
        posing_as = _named_as_another(display, address, known)
        if posing_as:
            return ShownSender(text=address, verified=bool(item.sender_ids), pretends_to_be=posing_as)
        return ShownSender(text=clean_name(display) or clean_name(address.split("@", 1)[0]),
                           verified=bool(item.sender_ids))
    return ShownSender(text=f"{address} (unverified sender)", verified=False,
                       pretends_to_be=_claimed(display, address, known))
