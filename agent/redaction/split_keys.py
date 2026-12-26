"""Assignment key names split by invisible characters.

An invisible format character inside a key name (``PASS\\u200bWORD=hunter2``) hides the keyword from
every assignment pass while the value stays readable. ``agent.redact_control_split`` covers the same
trick inside a value.
"""

import re

# Soft hyphen, zero-width space/joiners/marks, BiDi embeddings, overrides and isolates, word joiner, BOM,
# TAG characters. No ASCII controls: a newline between two identifiers is a line break, not a split key.
_INVISIBLE = r"\u00ad\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff\U000e0000-\U000e007f"
_INVISIBLE_RE = re.compile(rf"[{_INVISIBLE}]")
# A whole run of name and invisible characters right before ``=`` / ``:`` (the optional quote closes a JSON or
# Python-repr key). Possessive, with one start per run, so a long run without a separator stays linear.
_KEY_RUN_RE = re.compile(
    rf"(?<![A-Za-z0-9_.\-{_INVISIBLE}])[A-Za-z0-9_.\-{_INVISIBLE}]++(?=['\"]?\s*[=:])")


def join_split_keys(text: str, key_has_secret_keyword) -> str:
    """Drop invisible characters from each key that then names a secret; other text keeps every byte.
    The keyword policy is agent.redact's own, passed in so this module never imports the facade back."""
    if text.isascii() or not _INVISIBLE_RE.search(text):
        return text

    def _sub(m: "re.Match[str]") -> str:
        joined = _INVISIBLE_RE.sub("", m.group(0))
        return joined if key_has_secret_keyword(joined) else m.group(0)

    return _KEY_RUN_RE.sub(_sub, text)
