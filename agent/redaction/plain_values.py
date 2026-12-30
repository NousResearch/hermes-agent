"""Credential-named fields whose value is plainly not a credential, for the prompt history check.

The redactor masks by field name: hiding ``password: str`` in a log costs one word. The history check
(``gateway/session_prompt_history.py``) leaves the whole prompt out, so ordinary code and questions went
missing from recall. ``drop_plain_fields`` removes the fields a reader can tell hold no credential, and the
redactor judges what is left: anything not recognized here still counts as a credential.
"""
import re

from agent.redact_db_url import _is_userinfo_placeholder
from agent.redact_headers import is_reference_value

# ``password: str``, ``token: Optional[str] = None``, ``password: string; token: string``. The type ends its
# line or statement (``password: any horse battery`` is a passphrase) and has no real default.
_TYPE = r"(?:str|string|bytes|bytearray|int|integer|float|number|bool|boolean|any|object|unknown|SecretStr|SecretBytes)"
_TYPES = rf"{_TYPE}(?:\[\])?(?:[ \t]*\|[ \t]*(?:{_TYPE}|None|null|undefined))*"
_ANNOTATION_RE = re.compile(
    rf"(?:{_TYPES}|(?:Optional|List|Array|Sequence|Mapped)[\[<]{_TYPES}[\]>])"
    r"(?:[ \t]*=[ \t]*(?:None|null|undefined|\"\"|''|\.\.\.))?(?=[ \t]*(?:$|[;,)}\]]|#|//))",
    re.IGNORECASE | re.MULTILINE)

# ``Password: how do I change it?``: the value would be the first word, so that word must open a sentence and
# another common word must follow. ``correct horse battery staple`` has neither.
_SENTENCE_OPENERS = frozenset(
    "a an the how what why when where who which can could should would do does did is are will i we you my our"
    " your it this that these there please if".split())
_COMMON_WORDS = _SENTENCE_OPENERS | frozenset(
    "am be been was were has have had not no and or but to of in on at for from with by as so me us he she they"
    " them its his her their".split())
_SENTENCE_RE = re.compile(r"[^\n.?!]{1,300}+(?:[.?!]+(?=\s|$)|$)", re.MULTILINE)
_WORD_RE = re.compile(r"(?:[A-Z]?[a-z]{1,19}|[A-Z]{1,5})(?:['’][a-z]{1,2})?[,;:]?")

# ``api_key=settings.api_key``: an attribute path to a field of the same kind. Letters only, so an opaque
# value that happens to hold dots never reads as one.
_ATTRIBUTE_PATH_RE = re.compile(r"[A-Za-z_]{1,40}(?:\.[A-Za-z_]{1,40}){1,6}")
_PLACEHOLDER_RE = re.compile(
    r"(?:[a-z]{2,4}[-_])?(?:x{3,}|\*{3,}|\.{3}|…)"
    r"|change[-_]?me|replace[-_]?me|placeholder|redacted|todo"
    r"|<[a-z]+(?:[ _-][a-z]+)*>"
    r"|your[-_](?:[a-z]{1,12}[-_]){0,4}(?:key|token|password|secret|here)",
    re.IGNORECASE)

_FIELD_RE = re.compile(
    r"(?<![\w.\-])(?P<key>[A-Za-z_][\w.\-]{0,63}+)(?P<kq>[\"']?)(?P<sep>[ \t]*(?:=(?![=>~])|:(?![:/]))[ \t]*)")
# Capped: a longer value is never plain, and uncapped ``password=password=…`` rescans the rest per field.
_VALUE_RE = re.compile(r"(?P<q>[\"'])(?P<quoted>[^\"'\n]{0,200}+)(?P=q)|<[A-Za-z _-]{1,40}>|\$?\{[^\s{}]{0,200}+\}"
                       r"|[^\s\"'`,;&)\]}]{0,200}+")
# Closers, then whitespace: ``password=xxx,hunter2`` is one value to the redactor and stays one here.
_VALUE_END_RE = re.compile(r"[\"'`)\]},;]*+(?=\s|$)|&(?=[\w.\-]+=)")
_LINE_END_RE = re.compile(r"[\"'`)\]},;]*+[ \t\r]*+$", re.MULTILINE)
# A comment or another assignment can follow an empty field. Trailing base64 padding
# alone is not an assignment, and a pasted value may contain a colon or a hash.
_PASTED_BELOW_RE = re.compile(
    r"[ \t\r]*+\n\s*+(?!#|[A-Z_][A-Z0-9_]*=(?!=)|[A-Za-z_][\w.\-]*=+[^=\s])\S++[ \t\r]*+(?:\n|$)")

# SSH signs in with a key, so the name before ``@`` is an account: ``ssh://git@host/path``.
_SSH_USER_RE = re.compile(r"(?<![\w+.\-])((?:git\+)?ssh://)[a-z_][a-z_.\-]{0,20}\d{0,3}@(?=[^\s@/])")

# ``postgres://user:password@localhost``: docs name the password instead of filling it in.
_URL_PASSWORD_RE = re.compile(r"(://)(?:[A-Za-z_][A-Za-z_.\-]{0,20}\d{0,3})?:([^\s/?#@:]{1,60})@")


def _is_sentence(text: str) -> bool:
    words = text.rstrip(".?! \t\r").split()
    bare = [w.rstrip(",;:").lower() for w in words]
    if len(words) < 3 or bare[0] not in _SENTENCE_OPENERS or not all(_WORD_RE.fullmatch(w) for w in words):
        return False
    if bare[-2] in {"is", "was", "be"} and bare[-1] not in _COMMON_WORDS:  # ``the word is swordfish``
        return False
    return sum(w in _COMMON_WORDS for w in bare) >= 2


def _is_plain_value(key: str, value: str) -> bool:
    from agent.redact import _key_has_secret_keyword
    if value.lower() == key.lower() or _PLACEHOLDER_RE.fullmatch(value):
        return True
    # ODBC also uses single braces to delimit literal passwords.
    if value.startswith("{") and (any(c.isdigit() for c in value) or not _key_has_secret_keyword(
            value.strip("{}").rpartition(".")[2])):
        return False
    if value[0] in "${%" and is_reference_value(value):  # ``$DB_PASSWORD``, ``${TOKEN}``
        return True
    return bool(_ATTRIBUTE_PATH_RE.fullmatch(value)) and _key_has_secret_keyword(value.rpartition(".")[2])


def _plain_value_end(text: str, field: "re.Match[str]") -> int | None:
    """Where the plain value of ``field`` ends, or None when the value may be a credential."""
    start, colon = field.end(), ":" in field.group("sep")
    if colon and (annotation := _ANNOTATION_RE.match(text, start)):
        return annotation.end()
    if colon and (sentence := _SENTENCE_RE.match(text, start)) and _is_sentence(sentence.group()):
        return sentence.end()
    value = _VALUE_RE.match(text, start)
    # An unquoted colon value is the rest of its line (``password: changeme now``), any other one word.
    ends_line = colon and not field.group("kq")
    if value is None or not (_LINE_END_RE if ends_line else _VALUE_END_RE).match(text, value.end()):
        return None
    inner = value.group("quoted") if value.group("q") else value.group()
    if not inner:  # an empty ``DB_PASSWORD=``, unless its value was pasted on the next line
        following = text[value.end():value.end() + 1]
        if following.isspace() and following not in "\r\n":
            return None
        pasted_below = not value.group("q") and _PASTED_BELOW_RE.match(text, value.end())
        return None if pasted_below else value.end()
    return value.end() if _is_plain_value(field.group("key"), inner) else None


def drop_plain_fields(text: str) -> str:
    """``text`` without its credential-named fields that plainly hold no credential."""
    from agent.redact import _key_has_secret_keyword
    kept, pos = [], 0
    while field := _FIELD_RE.search(text, pos):
        end = _plain_value_end(text, field) if _key_has_secret_keyword(field.group("key")) else None
        kept.append(text[pos:field.start()])
        # Keep the pair structure the redactor uses to recognize adjacent form fields.
        replacement = "x" + field.group("kq") if field.group("kq") else "x=x"
        kept.append(field.group() if end is None else replacement)
        pos = field.end() if end is None else end
    text = _SSH_USER_RE.sub(r"\1", "".join(kept) + text[pos:])
    return _URL_PASSWORD_RE.sub(
        lambda m: m.group(1) if _is_userinfo_placeholder(m.group(2)) or _PLACEHOLDER_RE.fullmatch(m.group(2))
        else m.group(), text)
