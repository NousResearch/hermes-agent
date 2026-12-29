"""Infisical static service-token pattern for agent.redact."""

import re

from agent.redaction.gates import INFISICAL_GATE_RE

# ``st.<uuid>.<32 hex>.<32 hex>``. The whole shape is the rule: a bare ``st.`` + length also matches URL
# hosts such as ``247wallst.com``. It is its own gated pass and not a key-prefix pattern, because that
# list's pre-gate looks for each pattern's literal prefix and ``st`` is in nearly every text. The shape
# needs no boundary on its left, so a token right after a JSON-escaped ``\n`` or a letter is found too.
_INFISICAL_SERVICE_TOKEN_RE = re.compile(
    r"st\.[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}(?:\.[0-9a-fA-F]{32}){2}")


def mask_infisical_tokens(text: str, mask) -> str:
    """*text* with every Infisical static service token replaced by ``mask(token)``."""
    if "-" not in text or INFISICAL_GATE_RE.search(text) is None:  # the uuid has dashes: most dash-free text ends here
        return text
    return _INFISICAL_SERVICE_TOKEN_RE.sub(lambda m: mask(m.group()), text)
