"""Colon-config secret-name vocabulary and the labelled field-dump shape.

A script that prints secret records one field per line (``field password: CONCEALED = "v"``,
the usual 1Password Connect dump) puts a label before the key and a type between the colon and
the value, so the line-anchored YAML pass never sees the value (#157615). Only the explicit
``field`` / ``db field`` label is accepted; the YAML pass's prose anchor stays strict.
"""

import re

from agent.redact_credential_stores import _LINE_NUMBER_GUTTER

_YAML_CFG_NAMES = (
    r"(?:api[ _.\-]?key|token|secret|passwd|password|credential"
    r"|client[ _.\-]?key[ _.\-]?data|(?:private|signing|encryption|master|hmac)[ _.\-]?key)"
)

_LABELLED_FIELD_RE = re.compile(
    rf"(^[ \t]{{0,64}}{_LINE_NUMBER_GUTTER}(?:db[ \t]{{1,8}})?field[ \t]{{1,8}}"
    rf"[A-Za-z0-9_.\-]{{0,64}}{_YAML_CFG_NAMES}[A-Za-z0-9_.\-]{{0,64}})"
    r"(:[ \t]{0,16}(?:[A-Za-z][A-Za-z0-9_\[\],.]{0,63}[ \t]{0,16}=[ \t]{0,16}|(?=['\"])))"
    r"(\"(?:\\[^\r\n]|[^\"\\\r\n])*+\"|'(?:''|[^'\r\n])*+'|['\"][^\r\n]*+"
    r"|<[^<>\r\n]{1,128}>|\$\{[^}\r\n]{1,128}\}|[^\s&]++)",
    re.IGNORECASE | re.MULTILINE,
)
