"""Output-shape gate for ``redact_terminal_output`` (#157915 part 2).

Commands outside the file-read allowlist (``python -c``, ``jq``, ``base64``,
``dd``, …) still print credential stores to the terminal. The command-content
gate in redact.py can never recognise every interpreter, so this gate inspects
the OUTPUT: a line carrying a credential keyword in assignment/JSON shape with
an opaque value is treated as secret-file output and gets the full masking
pass regardless of which command produced it.

False positives here flip source dumps into the masking pass — the exact
regression #138715's negative tests pin — so the triple gate is deliberate:
word-bounded keyword + assignment operator + opaque value (>=16 chars, and
never an ALL-CAPS identifier, a placeholder, or a short literal).
"""
import re

from agent.redact_credential_stores import _LINE_NUMBER_GUTTER

_CRED_KEYWORD = (
    r"(?:access[-_ ]?token|refresh[-_ ]?token|auth[-_ ]?token|session[-_ ]?token|"
    r"api[-_ ]?key|apikey|client[-_ ]?secret|secret|password|passwd|credential[s]?|private[-_ ]?key)"
)
_CRED_VALUE = r'("[^"\n]{16,}"|\'[^\']{16,}\'|[A-Za-z0-9+/_.=-]{16,})'
_CRED_OUTPUT_LINE_RE = re.compile(
    # ``"?``: JSON output quotes the KEY too (``"access_token": "…"``), so the
    # closing quote must not break the keyword→operator chain (#157915).
    rf"\b{_CRED_KEYWORD}\b\"?[ \t]*[:=][ \t]*{_CRED_VALUE}", re.IGNORECASE)
_BARE_CONST_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")            # source-code identifiers
_PLACEHOLDER_RE = re.compile(
    r"^\W*(?:\$\{\w+\}?|<[a-z_ -]{2,}>|\*{3,}|\{\{[^}]*\}\})\W*$", re.IGNORECASE)


def output_is_credential_dump(output: str) -> bool:
    """True when ``output`` itself carries a credential-shaped assignment."""
    if not output:
        return False
    for line in output.splitlines():
        m = _CRED_OUTPUT_LINE_RE.search(line)
        if m and not _BARE_CONST_RE.match(m.group(1)) and not _PLACEHOLDER_RE.match(m.group(1)):
            return True
    return False



# The labelled untyped/unquoted dump shape: ``db field password: <opaque>``.
# ``_YAML_ASSIGN_RE``'s key anchor cannot cross the ``field``/``db field``
# gutter (spaces), and ``redact_field_dumps._LABELLED_FIELD_RE`` deliberately
# claims only typed or quoted values (its prose anchor must survive). This
# pattern owns exactly the leftover intersection - untyped, UNQUOTED,
# value-to-end-of-line - so the three passes stay disjoint. ``agent.redact``
# applies it only under ``secret_file`` (secret context already established);
# ``cfg_names`` is agent.redact's _YAML_CFG_NAMES (kept there to avoid a cycle).
_LABELLED_DUMP_PREFIX = r"(?:db[ \t]{1,8})?field[ \t]{1,8}"


def mask_labelled_untyped_yaml(text: str, mask, should_redact_assignment, cfg_names: str) -> str:
    labelled_re = re.compile(
        rf"(^[ \t]*+{_LINE_NUMBER_GUTTER}{_LABELLED_DUMP_PREFIX}"
        rf"[A-Za-z0-9_.\-]*{cfg_names}[A-Za-z0-9_.\-]*+)"
        r"(:[ \t]++)(?![\"'])"
        r"([^\"'\s&][^\s&]*)"
        r"[ \t]*\r?$",
        re.IGNORECASE | re.MULTILINE,
    )

    def _sub(m):
        key, sep, value = m.groups()
        # Opaque only: >=16 chars, not an ALL-CAPS placeholder, no leading
        # ``<``/``$`` template marker, and at least one digit or separator -
        # prose like ``debug: password is required`` never reaches the mask.
        if len(value) < 16 or value.isupper() or value[0] in "<$":
            return m.group(0)
        if not any(ch.isdigit() or ch in "_." for ch in value):
            return m.group(0)
        if not should_redact_assignment(key, value, check_keyword=True):
            return m.group(0)
        return f"{key}{sep}{mask(value)}"

    return labelled_re.sub(_sub, text)
