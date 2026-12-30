"""What a profile export scrubs from its staged copy, and the saved-gateways stores profiles never carry.

Split out of :mod:`hermes_cli.profiles` (its facade over the clone/export paths).
"""
from __future__ import annotations

import codecs
import json
import os
import re
import shutil
import stat
from io import StringIO
from pathlib import Path

# The machine's saved-gateways list and its OAuth sign-ins (``hermes_cli.gateway_connections``), with
# their ``.lock`` dir and ``.corrupt-<ms>`` sidecars: machine-wide root state every profile reads at the
# root, holding plaintext session tokens. A copy in a clone is dead weight, and an export must not ship it.
GATEWAY_CONNECTION_STORES = ("gateway-connections.json", "gateway-connection-tokens.json")
GATEWAY_CONNECTION_STORE_RE = re.compile(r"gateway-connections?(?:-tokens)?\.json(?:\..+)?")


# Text/config suffixes secret-scrubbed on export whatever their size; any other file is scrubbed
# when it is small text (_is_small_text_file), so binary DBs, images etc. are left alone.
_EXPORT_REDACT_SUFFIXES = frozenset({
    ".md", ".txt", ".yaml", ".yml", ".json", ".jsonl", ".toml", ".ini", ".cfg", ".conf", ".py", ".sh",
    ".bash", ".zsh", ".js", ".ts", ".tsx", ".jsx", ".css", ".html", ".xml", ".csv",
})
# ``Path(".cursorrules").suffix`` is "" — name-match; ``*.env.example`` uses endswith; a hand-named
# config copy (``config.yaml.bak-my-note``) holds config.yaml's secrets under a suffix of its own.
_EXPORT_REDACT_NAMES = frozenset({".cursorrules"})
_UNLISTED_TEXT_MAX_BYTES = 1024 * 1024
_BUNDLED_MANIFEST_RE = re.compile(r"(?:[^:\n]+:(?:[0-9a-f]{32})?\n)*")  # tools.skills_sync's ``name:md5`` lines


def copy_unless_vanished(src, dst):
    """``copytree`` copy function for a live profile: a file deleted after its directory was listed is
    skipped, as one gone before it was listed is. SQLite drops ``cron/executions.db-wal`` whenever its last
    connection closes, which failed the whole export (#170264)."""
    try:
        return shutil.copy2(src, dst)
    except FileNotFoundError:
        if os.path.lexists(src):
            raise
        return dst


def _is_config_yaml(path: Path) -> bool:
    return path.name == "config.yaml" or path.name.lower().startswith("config.yaml.")


def _should_redact_export_file(path: Path) -> bool:
    name = path.name
    return (
        name in _EXPORT_REDACT_NAMES
        or name.lower().endswith(".env.example")
        or _is_config_yaml(path)
        or path.suffix.lower() in _EXPORT_REDACT_SUFFIXES
        or _is_small_text_file(path)
    )


def _is_small_text_file(path: Path) -> bool:
    """A file outside the suffix list still holds text when it is a hand-named dotenv copy
    (``.env.old``), a key file or an extensionless script. A NUL byte in the first block marks the
    databases, images and archives that stay untouched; the size bound keeps rotated logs (already
    redacted when written) from being re-read whole on every export. A link stays a link: scrubbing
    would replace it with a copy of its target, which may lie outside the profile."""
    try:
        if path.is_symlink() or path.stat().st_size > _UNLISTED_TEXT_MAX_BYTES:
            return False
        with path.open("rb") as handle:
            return b"\0" not in handle.read(8192)
    except OSError:
        return False


# A web URL, the start of a query or fragment parameter in it, and the characters its value may end at.
_URL_RE = re.compile(r"(?:https?|wss?|ftp)://[^\s\"'<>`]+", re.IGNORECASE)
_URL_PARAM_RE = re.compile(r"([?#&;])([\w.~+%-]+)=")
_URL_VALUE_STOP_RE = re.compile(r"[#&;\\，。；：！？、）】」』》“”’（【「『《]|\?(?=[\w.~+%-]+=)|\[(?=\^?\d{1,3}\](?!\w))|[)\]},|]|([(\[{])")
# Behind ``,`` or ``|``: the rest of a token (``12|AbCd1234…``, an app id and its hex secret), of a password cut short.
_TOKEN_PART_RE = re.compile(r"(?=\w*\d)(?=\w*[A-Z])\w{8,}|(?=[a-z]*\d)(?=\d*[a-z])[a-z0-9]{20,}")
_SHORT_VALUE_REST_RE = re.compile(r"(?!\w+=|\d{4}-\d\d)[^\s,|]*\d")
_NEXT_ITEM_RE = {",": re.compile(r"(?:https?|wss?|ftp)://", re.IGNORECASE),
                 "|": re.compile(r"(?:https?|wss?|ftp)://|\||[a-z]{1,12}\d{0,3}(?:sum)?(?![\w.~+/=:@$!*%-])")}  # ``…|jq``
# A value that holds no secret but is completed later.
_URL_TEMPLATE_RE = re.compile("|".join((
    r"\Aop://|\A(!!?)[A-Z][A-Z0-9_]+\1\Z|…",  # a reference, a batch variable, an elided sample
    r"\A\$\$?\w+(?![\w!*@^,|])",  # ``$token``, a Makefile's ``$$token``
    r"\A[\w.:+/%-]*(?:[-_.:+/]|%20)\$\$?(?:[A-Z][A-Z0-9_]*|[A-Za-z_]+)(?![\w!*@^,|])",  # ``Bearer%20$OAUTH2_TOKEN``
    r"\A[A-Za-z]+\$\$?(?:[{(]|(?:[A-Z][A-Z0-9]*_[A-Z0-9_]+|[A-Z]{3,}|[a-z]+(?:_[a-z]+)+)(?![\w!*@^,|]))",  # ``Bearer$API_KEY``
    # At the start or behind a delimiter (``-``, ``%20``, ``%7C``) only: ``my%pass%word`` and ``Str0ng%d!99`` are passwords.
    r"(?:(?<![^-_.:+/=])|(?<=%[2-7][0-9A-Fa-f]))(?:\$?\$[{(]|%?%[A-Za-z_]\w*%(?![0-9A-Fa-f]{2}))",  # ``${VAR}``, ``$(cmd)``, ``%VAR%``
    r"(?:(?<![^-_.:+/=])|(?<=%[2-7][0-9A-Fa-f]))%?%(?![0-9A-Fa-f]{2})(?:(?:\d\$|[-.\d]*)[sdrvqxXif@](?![A-Za-z0-9])|\w*\(\w)",  # ``%s``, ``%(token)s``
    r"%7[Bb][\w.-]+%7[Dd]|%3[Cc][\w.-]+%3[Ee]",  # URL-encoded ``{name}``, ``<name>``
    r"\A[(\[]|\[\^?\w-\w",  # a regex, ``[your key]``
)))
# ``{token}``, ``{creds["token"]}``, ``v{major}-{token}``, not ``P4ss{word``: the ``}`` of ``{"url": "…?password=P4ss{word(1"}`` closes no field of it.
_FIELD_START_RE = re.compile(r"(?:(?<![^-_.:+/=}])|(?<=%[2-7][0-9A-Fa-f]))%?\{")
_FIELD_RE = re.compile(r"\{[\w.$#{!:+*/,~-]*(?:\}|[\[( ?|][^\n]{0,200}?\})")
# The words a script or a docs sample fills in: ``PASSWORD``, ``YOUR_API_KEY``, ``__API_KEY__``, ``REPLACEME``.
_PLACEHOLDER_RE = re.compile(
    r"__[A-Za-z]\w*__|[A-Z]+(?:[_-][A-Z]+)+|@@[A-Z][A-Z0-9_]*@@|API_(?:KEY|TOKEN)_\d{1,2}"
    r"|YOUR(?:[_-][A-Z0-9]+)+[_-](?:KEY|TOKEN|SECRET|PASSWORD)"
    r"|(?i:(?:your|the|api|app|access|auth|client|bearer|secret|token|key|password|here|replace|insert|me|v\d)[_-]?)+")
_JOINED_PREFIX_RE = re.compile(r"[A-Za-z]+\d{0,2}(?:[-_.:][A-Za-z]+\d{0,2})*(?:[-_.:]|%20)")
# ``"…?api_key=application-" + key``, also with the line broken behind the operator or, indented, before it. Across a
# line a ``.`` joins only a ``$variable``: it also ends a sentence, and ``pip install … .`` names a directory.
_JOIN_RE = re.compile(r"[\"'`](?:[ \t]*(?:\+|\.\.?)[ \t]*[A-Za-z_$(]|[\"']?\$"
                      r"|[ \t]*(?:\n[ \t]+)?(?:(?:\+|\.\.)\s*[A-Za-z_$(]|\.\s*\$\S))")
# A list item with only prose and one opening quote before the URL: an indented ``+`` line below it is its sub-item.
# With any other character (``=``, ``(``, ``{{``, a second quote) it is a YAML entry that holds a script's code.
_LIST_ITEM_RE = re.compile(r"\s*(?:[-*]|\d+[.)])\s[\w\s.,:?*-]*[\"'`][\w\s.,:?*-]*\Z")
_REPLACED_WORD_RE = re.compile(r"\.replace(?:All)?\(\s*([\"'`])([^\"'`\n]+)\1\s*,(?!\s*[\"'])")  # by a variable
_PAGE_PARAM_RE = re.compile(r"(?:next|prev|previous)?[_-]?page[_-]?token|continuation[_-]?token", re.IGNORECASE)


def _url_value_end(text: str, start: int, end: int, lead: str) -> int:
    """Where the parameter value at *start* ends, in a URL that ends at *end* and follows *lead* on its line.
    Brackets, ``,`` and ``|`` occur in passwords and tokens too, so they end a value only where they close or
    separate something: Markdown, a YAML or CSV list, a table row, a shell pipe."""
    if text[end:end + 1] in ("\"", "'"):
        lead = re.split("[\"']", lead)[-1]  # brackets outside the string do not close in it
    is_open = {close: lead.count(mark) > lead.count(close) for mark, close in ("()", "[]", "{}")}
    separates = {",": lead.rstrip().endswith(",") or is_open["]"] or is_open["}"], "|": lead.lstrip().startswith("|")}
    depth = 0  # of the brackets the value opens itself: ``P4ss{word}12`` does not end at its ``}``
    for stop in _URL_VALUE_STOP_RE.finditer(text, start, end):
        char, after = stop[0], stop.end()
        own = bool(stop[1] or (depth and char in is_open))
        depth += (1 if stop[1] else -1) if own else 0
        if own or (after < end and char in is_open and not is_open[char] and text[after].isascii() and text[after].isalnum()):
            continue
        if after < end and char in separates and not separates[char] and not _NEXT_ITEM_RE[char].match(text, after):
            short = char == "," and stop.start() - start < 8 and text[start] != "$"  # too short to be masked alone
            if (_SHORT_VALUE_REST_RE if short else _TOKEN_PART_RE).match(text, after, end):
                continue
        return stop.start()
    return end


def _is_url_template(text: str, start: int, end: int, bare: str, replaced: set[str], lead: str) -> bool:
    """Whether a script or the reader completes the value at *start*, which is *bare* without Markdown bold,
    in a URL that follows *lead* on its line."""
    value, word = text[start:end], bare.rstrip(".")
    brace = _FIELD_START_RE.search(value)
    join = _JOINED_PREFIX_RE.fullmatch(value) and _JOIN_RE.match(text, end)
    return bool(value in replaced or _URL_TEMPLATE_RE.search(word) or _PLACEHOLDER_RE.fullmatch(word)
                or (brace and _FIELD_RE.match(text, start + brace.end() - 1))
                or (join and not ("\n" in join[0] and _LIST_ITEM_RE.match(lead))))


def _mask_url_params(text: str) -> str:
    """Mask a literal credential in a URL (``https://mcp.example.com/mcp?api_key=…``). The text redactor
    keeps query parameters, which a live sign-in or pre-signed link needs; an archive meant for sharing
    does not. Under a credential's name every value of 8 characters or more is masked but for a template:
    ``${VAR}``, ``op://…``, ``{token}`` and ``%s`` hold no secret, and a plugin or skill script would stop
    working without them."""
    from agent.redact import _is_sensitive_url_param

    replaced = {match[2] for match in _REPLACED_WORD_RE.finditer(text)}
    parts, done = [], 0
    for url in _URL_RE.finditer(text):
        lead = text[max(text.rfind("\n", max(0, url.start() - 400), url.start()) + 1, url.start() - 400):url.start()]
        path_end, position = url.start() + len(re.split(r"[?#]", url[0], maxsplit=1)[0]), url.start()
        while param := _URL_PARAM_RE.search(text, position, url.end()):
            start, position = param.end(), _url_value_end(text, param.end(), url.end(), lead)
            if start < path_end:  # ``;name=value`` in the path ends with its segment
                position = start + len(text[start:position].partition("/")[0])
            value = text[start:position].rstrip(":")  # a YAML key's colon stays
            bare = re.sub(r"(?<!\*)\*+[.!?]*\Z", "", value)  # the end of Markdown bold stays
            if (len(value) < 8 or not bare or not _is_sensitive_url_param(param[2])
                    or _PAGE_PARAM_RE.fullmatch(param[2]) or _is_url_template(text, start, start + len(value), bare, replaced, lead)):
                continue
            parts += [text[done:start], "***"]
            done = start + len(bare)
    return "".join(parts) + text[done:]


def _masked_envelopes(node):
    """*node* with the value of every ``{"encoding", "value"}`` secret envelope masked."""
    if isinstance(node, list):
        return [_masked_envelopes(item) for item in node]
    if not isinstance(node, dict):
        return node
    if set(node) == {"encoding", "value"} and isinstance(node["value"], str) and node["value"]:
        return {"encoding": node["encoding"], "value": "***"}
    return {key: _masked_envelopes(value) for key, value in node.items()}


def _mask_secret_envelopes(text: str) -> str:
    """Hermes stores secrets as ``{"encoding": "plain", "value": ...}`` envelopes, whose key names
    no secret: the text redactor cannot see them, so JSON documents are masked structurally."""
    try:
        doc = json.loads(text)
        masked = _masked_envelopes(doc)
        return text if masked == doc else json.dumps(masked, indent=2)
    except (ValueError, RecursionError):  # not JSON, or nested too deep to walk
        return text


# What a credential field may hold that is no credential: nothing, a reference config loading resolves
# (``${VAR}``, ``Bearer ${VAR}``, ``op://…``), a template or env lookup, a docs sample, a switch.
# ``$VAR`` and ``${VAR:-default}`` are not on the list: config loading expands neither, so there each is
# the literal value.
_NOT_A_CREDENTIAL_RE = re.compile(
    r"\s*|\*\*\*|(?:[a-z]+\s+)?(?:\$\{(?![^}]*:-[^}])[^}]+\}|\{\{[^}]+\}\})|op://.+|(?:os\.(?:getenv|environ)|process\.env)\b.*"
    r"|<[a-z]+(?:[ _-][a-z]+)*>|true|false|yes|no|on|off|null|none|default", re.IGNORECASE)
# Beside a credential: the name of an env var, a host with or without a port.
_NAME_OR_HOST_RE = re.compile(
    r"[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+|[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*(?:\.[A-Za-z]{2,10}(?::\d+)?|:\d+)")
# A mask the text pass left as a list item or field: unquoted, ``***`` reads as an alias.
_BARE_MASK_RE = re.compile(r"((?:^|[\[{,:-])[ \t]*)\*\*\*(?=[ \t]*(?:[,\]}]|$))", re.MULTILINE)
_NAMED, _GROUPED = "named", "grouped"  # a value under a credential key; one beside it in the same group


def _credential_role(key: object, value: object, parent: str) -> str:
    """How a mapping entry relates to a credential key: ``_NAMED``, ``_GROUPED`` or ``""``. A mapping
    or list under such a key, or its plural, groups credentials with their settings
    (``secret: {value: …, enabled: true}``, ``tokens: {alice: …}``)."""
    from agent.redact import is_secret_field_name
    name = str(key).replace("-", "_")
    group = isinstance(value, (dict, list))
    if is_secret_field_name(name.removesuffix("_hash")) or (parent == _NAMED and name == "value"):
        return _NAMED
    if group and is_secret_field_name(name.removesuffix("s")):
        # A list of ``api_keys`` holds nothing else; ``stop_tokens: ["</s>"]`` are no credentials.
        return _GROUPED if isinstance(value, dict) or name.lower().endswith("tokens") else _NAMED
    return _GROUPED if parent == _NAMED or (parent and not group) else ""


class _ConfigScrub:
    """Masks a loaded config in place. *text* is the file it came from: a URL anywhere in it switches the
    redactor's key-name rules off, and they stay off for the fields that name no credential, so that
    ``password_store: auto`` is kept."""

    def __init__(self, text: str) -> None:
        self.changed = False
        self._context = "\n://" if "://" in text else ""

    def walk(self, node, role: str = "") -> None:
        if isinstance(node, dict):
            self._mask_keys(node)
        for key, value in list(node.items() if isinstance(node, dict) else enumerate(node)):
            name, prefix, own = "", "", role
            if isinstance(node, dict):
                name, prefix, own = str(key), f"{key}: ", _credential_role(key, value, role)
            elif key and str(node[key - 1]).startswith("-"):  # ``["--api-key", "…"]``
                prefix = f"{node[key - 1]} "
            if isinstance(value, (dict, list)):
                self.walk(value, own)
                continue
            masked = "***" if _is_literal_credential(name, value, own) else self._by_text(value, prefix)
            if masked is not value:
                node[key] = masked
                self.changed = True

    def _mask_keys(self, node) -> None:
        """A key that is a secret itself: two keys can have the same mask, so each gets a name of its own."""
        from agent.redact import redact_sensitive_text
        for position, key in enumerate(list(node)):
            masked = redact_sensitive_text(key, force=True) if isinstance(key, str) else key
            if masked == key:
                continue
            name, count = masked, 1
            while name in node:
                count += 1
                name = f"{masked} {count}"
            comments = node.ca.items.pop(key, None)
            node.insert(position, name, node.pop(key))
            if comments:
                node.ca.items[name] = comments
            self.changed = True

    def _by_text(self, value, prefix: str):
        """*value* after the text pass, read behind its key or flag; the same object if untouched."""
        from agent.redact import redact_sensitive_text
        if not isinstance(value, str):
            return value
        line = f"{prefix}{value}{self._context}"
        redacted = redact_sensitive_text(line, force=True)
        if redacted == line or _NOT_A_CREDENTIAL_RE.fullmatch(value):
            return value
        if not (redacted.startswith(prefix) and redacted.endswith(self._context)):  # masked in the prefix as well
            return redact_sensitive_text(value, force=True)
        return redacted[len(prefix):len(redacted) - len(self._context)]


def _is_literal_credential(name: str, value: object, role: str) -> bool:
    """A named scalar is a credential whatever it looks like, but for the _NOT_A_CREDENTIAL_RE forms and
    what the redactor takes for the path of a credential file; a grouped one (``endpoint``, ``source``)
    only when the redactor takes it for an opaque token."""
    from agent.redact import redact_sensitive_text
    if not role or value is None or isinstance(value, bool):
        return False
    text = getattr(value, "value", value)  # ``!!str 123`` loads as a TaggedScalar
    # ``${HOME}/…``, ``C:\Users\…`` and ``\\server\share`` are judged like ``/home/…``.
    path = re.sub(r"^(?:(?:\$\{[^}]+\})+|[A-Za-z]:)(?=[\\/])", "", text).replace("\\", "/") if isinstance(text, str) else ""
    if role == _NAMED and path.startswith(("/", "~/")):
        line = f"{name or 'token'}: {path}"
    elif role == _NAMED:
        return not (isinstance(text, str) and _NOT_A_CREDENTIAL_RE.fullmatch(text))
    else:
        line = f"token: {text}" if isinstance(text, str) and not _NAME_OR_HOST_RE.fullmatch(text) else ""
    return redact_sensitive_text(line, force=True) != line


def _scrub_config(text: str) -> str:
    """config.yaml keeps credentials under plain keys (``api_key``, ``password_hash``, ``secret``) that
    only the redactor's key-name pass sees, and that pass skips any text holding a URL, where
    ``token=`` may be a query param meant to pass through. A config nearly always holds one
    (``base_url``), so each field is judged on its key and parsed value. The round-trip keeps
    comments and layout, and a masked value stays valid YAML."""
    import hermes_yaml
    from agent.redact import _redact_private_key_blocks, redact_sensitive_text

    # First and on their own: these span lines, and the passes below may drop a change line by line.
    # Without the brackets of the marker, which make an unquoted value a YAML list.
    text = _redact_private_key_blocks(text).replace("[REDACTED PRIVATE KEY]", "REDACTED PRIVATE KEY")
    try:
        # Before the round-trip, which writes ``+15550100`` (a number to YAML) without its plus.
        text = _text_pass(text, key_names=False)
        doc = hermes_yaml.roundtrip_yaml().load(text)
        if isinstance(doc, (dict, list)):
            scrub = _ConfigScrub(text)
            scrub.walk(doc)
            if scrub.changed:
                out = StringIO()
                hermes_yaml.roundtrip_yaml().dump(doc, out)
                text = out.getvalue()
        return _text_pass(text, key_names=True)
    except Exception:  # health: allow BLE001 -- ruamel raises built-in errors of many kinds, an alias cycle recurses; no config may stop an export
        # Line by line, so that a URL switches the key-name rules off for its own line only.
        return "\n".join(redact_sensitive_text(line, force=True)
                         for line in redact_sensitive_text(text, force=True).split("\n"))


def _text_pass(text: str, *, key_names: bool) -> str:
    """*text* redacted as text, but for the lines where that breaks the YAML: a value is read up to the next
    space, which cuts ``api_key: ['***']`` or ``['--token=…']`` open. The walk judges those values."""
    from agent.redact import redact_sensitive_text

    def redact(part: str) -> str:
        return redact_sensitive_text(part, force=True, code_file=not key_names)

    redacted = redact(text)
    if redacted == text:
        return text
    shape = _yaml_shape(text)
    lines, masked = text.split("\n"), redacted.split("\n")
    # A mask over several lines stands even if it breaks the YAML: line by line it would be undone.
    if len(lines) != len(masked) or _yaml_shape(redacted) == shape:
        return redacted
    masked = [new if new == old else _BARE_MASK_RE.sub(r"\1'***'", new) for old, new in zip(lines, masked)]

    def settle(changes: dict[int, str]) -> None:
        """Take the changed lines that keep the shape, in halves: one breaking line rejects its half only."""
        if _yaml_shape("\n".join(changes.get(i, line) for i, line in enumerate(lines))) == shape:
            for i, line in changes.items():
                lines[i] = line
        elif len(changes) > 1:
            half = len(changes) // 2
            settle(dict(list(changes.items())[:half]))
            settle(dict(list(changes.items())[half:]))
        else:
            for i, line in changes.items():
                value, mark, comment = lines[i].partition(" #")
                only_comment = value + mark + redact(comment)
                if only_comment != line:
                    settle({i: only_comment})

    settle({i: line for i, line in enumerate(masked) if line != lines[i]})
    return "\n".join(lines)


def _yaml_shape(text: str):
    """The nesting of a YAML text: how many fields and items it holds at every level, not what they say.
    ``False`` when it does not parse."""
    import hermes_yaml

    def shape(node):
        if isinstance(node, (dict, list)):
            return [shape(value) for value in (node.values() if isinstance(node, dict) else node)]
        return None

    try:
        return shape(hermes_yaml.roundtrip_yaml().load(text))
    except hermes_yaml.YAMLError:
        return False


def scrub_export_secrets(staged: Path) -> None:
    """Force-redact secret-shaped strings in a staged export tree (same pass as ``hermes
    sessions export --redact``). Runs on the staged copy only; symlinks to text files are
    materialized when content changes so redaction never follows a link back into the source."""
    from agent.redact import redact_sensitive_text
    for path in staged.rglob("*"):
        try:
            is_link = path.is_symlink()
            if not path.is_file():  # broken links, symlinked dirs, non-files
                continue
        except OSError:
            continue
        if not _should_redact_export_file(path):
            continue
        try:
            source = path.read_bytes()
            text = source.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
        except (UnicodeDecodeError, OSError):
            continue
        # Skill sync compares these hashes to tell a local edit from an upstream update; the text pass
        # takes ``1password:<md5>`` for a password.
        if path == staged / "skills" / ".bundled_manifest" and _BUNDLED_MANIFEST_RE.fullmatch(text):
            continue
        masked = _mask_url_params(_mask_secret_envelopes(text))
        redacted = _scrub_config(masked) if _is_config_yaml(path) else redact_sensitive_text(masked, force=True)
        if redacted == text:
            continue
        # Only the masked values may differ from the source: its BOM and CRLF line endings stay.
        data = redacted.encode("utf-8")
        if b"\r\n" in source:
            data = data.replace(b"\n", b"\r\n")
        if source.startswith(codecs.BOM_UTF8):
            data = codecs.BOM_UTF8 + data
        if is_link:
            path.unlink()
            path.write_bytes(data)
            continue
        mode = path.stat().st_mode  # copytree kept the source's mode: a read-only file stays one
        os.chmod(path, mode | stat.S_IWUSR)
        path.write_bytes(data)
        os.chmod(path, mode)
