"""Exact-value scrub of text that is about to be cut: a one-shot pass and a chunked stream.

The exact-value registries (``agent.redact_vault_values``, ``agent.redact_secret_sources``) match a
whole value. A consumer that keeps only a head and tail of some output (``truncate_head_tail``, the
terminal tool's ``tool_output.max_bytes`` capture window) would cut a value in two before the
result-time scrub runs, and a fragment no longer matches anything. So the cut sites scrub first:
``redact_exact_values`` for a string in hand, ``ExactValueStreamScrubber`` for a stream retained
chunk by chunk. The stream form sees a value split across two chunks whole, by holding back the
last ``longest value - 1`` characters until the next chunk (or ``flush``) arrives.
"""

from __future__ import annotations

from agent.redact_secret_sources import REDACTED_SECRET_SOURCE_VALUE, secret_source_values
from agent.redact_vault_values import REDACTED_VAULT_VALUE, vault_scope, vault_values


def _scrub(text: str, vault_home: str, home: str) -> tuple[str, int]:
    """*text* with every value registered for the profile masked (vault first, as
    ``redact_sensitive_text``), and the longest registered value's length."""
    longest = 0
    for values, placeholder in ((vault_values(vault_home), REDACTED_VAULT_VALUE),
                                (secret_source_values(home), REDACTED_SECRET_SOURCE_VALUE)):
        for value in values:
            longest = max(longest, len(value))
            if value in text:
                text = text.replace(value, placeholder)
    return text, longest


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
        scrubbed, longest = _scrub(self._carry + text, self._vault_home, self._home)
        held = min(len(scrubbed), max(0, longest - 1))
        self._carry = scrubbed[len(scrubbed) - held:] if held else ""
        return scrubbed[:len(scrubbed) - held]

    def flush(self) -> str:
        """Everything still held back, scrubbed: the stream has ended (or is rendered now)."""
        carry, self._carry = self._carry, ""
        return _scrub(carry, self._vault_home, self._home)[0] if carry else ""
