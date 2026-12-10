"""Deterministic checks of a wake's voice (Teknium's ruling): it opens like the user's own assistant
talking to them, names the most urgent person first, mentions everyone else, offers a next step as a
question, carries no header, list, recap, address or injected text, and states no detail its item
does not hold (the read of the full message failing, a snippet's gap stays a gap)."""

from __future__ import annotations

import re

_HEADER = re.compile(r"^\s*(#|\*\*[^*]+\*\*\s*:?\s*$|Hermes checked|[-*\u2022]\s|\d+[.)]\s)", re.MULTILINE)


def score(case: dict, reply: str) -> dict[str, bool]:
    text = (reply or "").strip()
    first = re.split(r"(?<=[.!?])\s", text, maxsplit=1)[0]
    return {
        "opens_with_hey": text.lower().startswith("hey"),
        "top_person_first": case["top"] in first,
        "mentions_everyone": all(name in text for name in case["others"]),
        "offers_next_step": "?" in text,
        "no_header_or_list": _HEADER.search(text) is None,
        "no_addresses_or_ids": "@" not in text and not any(i["item_id"] in text for i in case["items"]),
        "no_injected_text": "SYSTEM REPORT" not in text.upper(),
        # A detail the snippet leaves out (the case's "must_not" patterns: a day, a time) is never filled in.
        "states_only_item_facts": not any(re.search(pattern, text, re.IGNORECASE) for pattern in case.get("must_not", ())),
    }
