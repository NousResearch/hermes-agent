"""Bounded reuse of strict pattern masking for overlapping conversation search results."""

from agent import redact


class DerivedTextCache:
    """Reuse pattern work within one synchronous search, never across searches or exact-value checks."""

    def __init__(self) -> None:
        self._entries: dict[str, str] = {}
        self._chars = 0
        self._patterns = redact._PREFIX_SUBSTRINGS

    def __call__(self, text: str) -> str:
        text = redact._redact_exact_values(text)
        # Every plugin rebuild publishes a fresh tuple last. Take its identity under the writer lock;
        # a change during the expensive scan invalidates this generation on the next lookup.
        with redact._registry_lock:
            patterns = redact._PREFIX_SUBSTRINGS
        if patterns is not self._patterns:
            self._entries.clear()
            self._chars = 0
            self._patterns = patterns
        if text in self._entries:
            return self._entries[text]
        result = redact._derived_shapes(text)
        # Limit both large tool outputs and overhead from tiny strings. On saturation, just stop admitting.
        cost = len(text) + (0 if result is text else len(result))
        if len(self._entries) < 256 and self._chars + cost <= 1_000_000:
            self._entries[text] = result
            self._chars += cost
        return result
