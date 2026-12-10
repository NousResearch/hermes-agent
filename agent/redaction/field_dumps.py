"""Colon-config secret-name vocabulary and the labelled field-dump shape.

A script that prints secret records one field per line (``field password: CONCEALED = "v"``,
the usual 1Password Connect dump) puts a label before the key and a type between the colon and
the value, so the line-anchored YAML pass never sees the value (#157615). Only the explicit
``field`` / ``db field`` label is accepted; the YAML pass's prose anchor stays strict. The pass
runs outside the source-code and URL gates of the assignment passes: a script that prints the
dump runs as ``python dump.py``, whose output takes the ``code_file`` path.
"""

import re

from agent.redact_credential_stores import _LINE_NUMBER_GUTTER
from agent.redact_db_url import _DSN_PW_PLACEHOLDER_RE
from agent.redaction.lazy_pattern import lazy_compile

_YAML_CFG_NAMES = (
    r"(?:api[ _.\-]?key|token|secret|passwd|password|credential"
    r"|client[ _.\-]?key[ _.\-]?data|(?:private|signing|encryption|master|hmac)[ _.\-]?key)"
)

_LABELLED_FIELD_RE = lazy_compile(
    rf"(^[ \t]{{0,64}}{_LINE_NUMBER_GUTTER}(?:db[ \t]{{1,8}})?field[ \t]{{1,8}}"
    rf"[A-Za-z0-9_.\-]{{0,64}}{_YAML_CFG_NAMES}[A-Za-z0-9_.\-]{{0,64}})"
    r"(:[ \t]{0,16}(?:[A-Za-z][A-Za-z0-9_\[\],.]{0,63}[ \t]{0,16}=[ \t]{0,16}|(?=['\"])))"
    r"(\"(?:\\[^\r\n]|[^\"\\\r\n])*+\"|'(?:''|[^'\r\n])*+'|['\"][^\r\n]*+"
    r"|<[^<>\r\n]{1,128}>|\$\{[^}\r\n]{1,128}\}|[^\s&]++)",
    re.IGNORECASE | re.MULTILINE,
)


def redact_labelled_fields(text: str, mask, key_has_secret_keyword, has_password_keyword,
                           should_redact_assignment) -> str:
    """Mask the value of each labelled field dump whose key names a secret; keep the rest verbatim.

    The key/value policy helpers are agent.redact's own, passed in by its caller so this module
    never imports the facade back.
    """
    if ":" not in text or not _LABELLED_FIELD_RE.search(text):
        return text

    def _sub(m: "re.Match[str]") -> str:
        key, sep, value = m.groups()
        quote = value[0] if len(value) >= 2 and value[0] in "\"'" and value[-1] == value[0] else ""
        inner = value[1:-1] if quote else value
        # Empty, docs-placeholder and Helm/Jinja values are not credentials (the YAML pass's rule).
        if not inner or _DSN_PW_PLACEHOLDER_RE.fullmatch(inner) or (inner.startswith("{{") and inner.endswith("}}")):
            return m.group(0)
        if not key_has_secret_keyword(key):
            return m.group(0)
        # A typed dump's ``= value`` is judged as a token value, whatever its key's name exemptions.
        policy_key = "api_token" if "=" in sep and not has_password_keyword(key) else key
        if not should_redact_assignment(policy_key, inner, check_keyword=True):
            return m.group(0)
        return f"{key}{sep}{quote}{mask(inner)}{quote}"

    return _LABELLED_FIELD_RE.sub(_sub, text)
