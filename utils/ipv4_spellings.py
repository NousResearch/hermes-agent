"""The IPv4 address a URL host means when it is not written as a plain dotted quad.

Its own module, so that a process that loaded ``utils.url_safety`` before an update can still import the
browser URL policy, which needs this too and is loaded only on the first browser call.
"""

import ipaddress
import re
from typing import Optional

# One part of a WHATWG IPv4 host: ``0x`` hex (digits optional), leading-zero octal, or decimal.
_WHATWG_IPV4_PART = re.compile(r"0x(?P<hex>[0-9a-f]*)|0(?P<octal>[0-7]+)|(?P<decimal>0|[1-9][0-9]*)")


def _whatwg_ipv4_number(part: str) -> Optional[int]:
    match = _WHATWG_IPV4_PART.fullmatch(part)
    if match is None:
        return None
    if match["decimal"] is not None:
        return int(match["decimal"])
    return int(match["octal"], 8) if match["octal"] is not None else int(match["hex"] or "0", 16)


def whatwg_ipv4(host: str) -> Optional[str]:
    """Dotted-decimal form of a lowercased *host* that WHATWG clients (browsers, Node) and curl dial
    as an IPv4 address, else None. They accept one to four parts, each decimal, ``0x`` hex or
    leading-zero octal, the last filling the remaining bytes: ``0177.0.0.1``, ``0x7f.1`` and
    ``2130706433`` are all 127.0.0.1. ``ipaddress`` refuses those spellings and the system resolver
    decides what they mean (macOS reads ``0177.0.0.1`` as 177.0.0.1), so a check that only resolves
    the raw host can clear an address the client never dials. Judge this reading next to the
    resolver's, never instead of it: a client that asks the resolver dials the other one."""
    numbers = [number for part in host.split(".") if (number := _whatwg_ipv4_number(part)) is not None]
    if len(numbers) != host.count(".") + 1 or len(numbers) > 4:
        return None
    *head, last = numbers
    if any(number > 255 for number in head) or last >= 256 ** (4 - len(head)):
        return None
    return str(ipaddress.IPv4Address(sum(number << 8 * (3 - i) for i, number in enumerate(head)) + last))
