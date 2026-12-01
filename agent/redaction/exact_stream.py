"""Exact-value scrub of text that is about to be cut: a one-shot pass and a chunked stream.

The exact-value registries (``agent.redact_vault_values``, ``agent.redact_secret_sources``) match a
whole value. A consumer that keeps only a head and tail of some output (``truncate_head_tail``, the
terminal tool's ``tool_output.max_bytes`` capture window) would cut a value in two before the
result-time scrub runs, and a fragment no longer matches anything. So the cut sites scrub first:
``redact_exact_values`` for a string in hand, ``ExactValueStreamScrubber`` for a stream retained
chunk by chunk. The stream form sees a value split across two chunks whole, by holding back the
stream's end while it could still be the start of a value, until the next chunk (or ``flush``)
arrives. Only that partial prefix is held, so a live reader (a background process poll) lags by
nothing unless a value is mid-print.
"""

from __future__ import annotations

from agent.redact_secret_sources import REDACTED_SECRET_SOURCE_VALUE, secret_source_values
from agent.redact_vault_values import REDACTED_VAULT_VALUE, vault_scope, vault_values


def _scrub(text: str, vault_home: str, home: str) -> tuple[str, int]:
    """*text* with every value registered for the profile masked (vault first, as
    ``redact_sensitive_text``), and the length of its longest end that is a proper prefix of a value."""
    sources = ((vault_values(vault_home), REDACTED_VAULT_VALUE),
               (secret_source_values(home), REDACTED_SECRET_SOURCE_VALUE))
    for values, placeholder in sources:
        for value in values:
            if value in text:
                text = text.replace(value, placeholder)
    held = 0
    for values, _placeholder in sources:
        for value in values:
            held = max(held, _partial_prefix_len(text, value, held))
    return text, held


def _partial_prefix_len(text: str, value: str, at_least: int) -> int:
    """Length of the longest end of *text* that is a proper prefix of *value* (longer than
    *at_least*, else 0)."""
    start = max(0, len(text) - len(value) + 1)
    while (start := text.find(value[0], start, len(text) - at_least)) != -1:
        if value.startswith(text[start:]):
            return len(text) - start
        start += 1
    return 0


def redact_exact_values(text: str) -> str:
    """Exact-substring scrub of every vault and secret-source value of the current profile."""
    if not isinstance(text, str) or not text:
        return text
    from hermes_constants import hermes_home_key

    return _scrub(text, vault_scope(), hermes_home_key())[0]


class ExactValueStreamScrubber:
    """Feed chunks in order; every registered value of the profile it was built in leaves masked,
    even one that straddles two chunks. The scope is bound at construction because chunks are fed
    from a drain thread, where the ambient home is the launch profile's."""

    def __init__(self) -> None:
        from hermes_constants import hermes_home_key

        self._vault_home = vault_scope()
        self._home = hermes_home_key()
        self._carry = ""

    def feed(self, text: str) -> str:
        """The scrubbed part of the stream so far that no later chunk can still complete a value in."""
        scrubbed, held = _scrub(self._carry + text, self._vault_home, self._home)
        self._carry = scrubbed[len(scrubbed) - held:] if held else ""
        return scrubbed[:len(scrubbed) - held]

    def flush(self) -> str:
        """Everything still held back, scrubbed: the stream has ended (or is rendered now)."""
        carry, self._carry = self._carry, ""
        return _scrub(carry, self._vault_home, self._home)[0] if carry else ""

    def held_back(self) -> str:
        """The partial value prefix still held back, without releasing it."""
        return self._carry
