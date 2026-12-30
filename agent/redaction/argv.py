"""Credentials written as the item after a flag in an argument list: ``["--token", "…"]``, ``['docker', 'login', '-p', '…']``."""

import re

from agent.redaction.gates import CLI_FLAG_LITERALS, CONTAINER_CLI_LITERALS, FoldedText

_QUOTE_OR_ESCAPE_RE = re.compile(r"[\\\"']+")


def redact_argv_secrets(text: str, folded: FoldedText, mask=None, *, in_json: bool = False) -> str:
    """Mask such items. Each keeps its quotes: without them it is no list item, in JSON and in Python.

    ``in_json``: *text* is a JSON document. A value in other quotes than its flag is then the ``","`` between two
    strings (``["'--token',","x"]``), not an item.
    """
    from agent.redact import _CLI_SECRET_ARGV_RE, _CLI_SECRET_FLAG_GATE, _mask_flag_value

    def sub(m: re.Match[str]) -> str:
        same_quotes = m["value"][0] == m["q"]
        if in_json and not same_quotes:
            return m[0]
        out = _mask_flag_value(m, mask)
        if out == m[0] or not same_quotes:  # plain text can be JSON too: no new quotes at what may be such a boundary
            return out
        start, end = m.start("value") - m.start(), m.end("value") - m.end()
        # A mask that ends inside an escape pair would open the string again.
        masked = _QUOTE_OR_ESCAPE_RE.sub("", out[start:end or None])
        return out[:start] + m["value"][0] + masked + m["value"][-1] + out[len(out) + end:]

    if ("," in text and folded.contains(text, CLI_FLAG_LITERALS + CONTAINER_CLI_LITERALS)
            and _CLI_SECRET_FLAG_GATE.search(text)):
        text = _CLI_SECRET_ARGV_RE.sub(sub, text)
    return text
