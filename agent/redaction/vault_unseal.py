"""HashiCorp Vault unseal and recovery keys, which are bare hex or base64.

Such a key has no prefix, and a run of 64 hex digits is far more often a SHA-256 digest, so only the label in
front decides: ``Unseal Key 1: <key>`` as ``vault operator init`` prints it, ``unseal_key`` fields, the
``unseal_keys_b64`` / ``unseal_keys_hex`` lists of its JSON and YAML output, and the key given to
``vault operator unseal``.

The text can be JSON that was serialized once or more (a stored tool result), where a line break is a run of
backslashes and an ``n``. The gaps below read both spellings.
"""

import re
from collections.abc import Callable

from agent.redaction.gates import FoldedText

_LITERALS = ("unseal", "recovery")  # every match contains one

# Exactly 32 bytes for a single key, 33 for a share: a longer run is an identifier or a path.
# Some JSON writers escape the ``/`` or the ``+``. A name with a call or a file extension behind it is no key.
_BASE64 = r"(?:[a-z0-9+/]|\\++(?:/|u002b))"
_KEY = rf"(?:[0-9a-f]{{66}}|[0-9a-f]{{64}}|{_BASE64}{{44}}|{_BASE64}{{43}}=?)(?![a-z0-9+/=_(-]|\.[a-z0-9])"
_QUOTES = r"(?:\\{0,7}[\"'`*]){0,4}"
_BLANK = r"(?:[ \t]|\\{1,4}t)"
_LINE_END = r"(?:\\?\r?\n|\\{1,7}(?:r\\{1,4})?n)"  # with or without a shell continuation
_SPACE = r"(?:\s|\\++[nrt]|\\(?=\r?\n))"
# After a letter only where a new word starts: an escaped line break, or a capital (``vaultUnsealKey``).
_LABEL = (r"(?:(?<![a-z])|(?<=\\[nrt])|(?-i:(?<=[a-z])(?=[UR])))"
          r"(?:unseal|recovery)[ _.-]?keys?(?:[ _.-]?(?:shares?|hex|b64|base[ _-]?64)){0,2}(?:[ _#-]{0,2}\d{1,3})?"
          + _QUOTES + r"[ \t]{0,8}(?:\((?![^()\n]{0,40}(?:sha|digest|fingerprint|hash|checksum))[^()\n]{0,40}\))?[ \t]{0,8}(?::|=|\bis\b)" + _QUOTES)

# Between the words of a command: blanks and continued lines. A plain line break ends the command, so of the
# escaped ones only a backslash's own escape (two or four of them) before the line break's counts.
_COMMAND_GAP = r"(?:[ \t]|\\{1,4}t|\\\r?\n|(?:\\{6}|\\{3})(?:r\\{1,2})?n)++"
# One word, quoted parts included. An escaped tab before the key or a flag is a gap, any other (``C:\temp``) is not.
_WORD = rf"(?:\"[^\"\n]*+\"|'[^'\n]*+'|(?!\\{{1,4}}t(?:-|{_QUOTES}{_KEY}))[^\s;|&\"'])++"
_FLAG = rf"-{_WORD}{_COMMAND_GAP}(?:(?!-){_WORD}{_COMMAND_GAP})?"
_COMMAND = rf"\boperator{_COMMAND_GAP}unseal{_COMMAND_GAP}(?:{_FLAG}){{0,8}}"

_ONE_KEY_RE = re.compile(
    rf"((?:{_LABEL}{_BLANK}{{0,16}}(?:{_LINE_END}{_BLANK}{{0,16}})?|{_COMMAND}){_QUOTES})({_KEY})", re.IGNORECASE)
# A list goes on over a comment and over a quoted placeholder. It ends at the first other text, not at its bracket,
# which cut output has not; so does an entry on a new line without a comma before it.
_COMMENT = r"(?:[ \t]++#(?:(?!\\++[nr])[^\r\n])*+)?"
_ENTRY_QUOTES = r"(?:[\"'`]|\\(?=[\"'`\\]))*+"
_PLACEHOLDER = r"(?<=[\"'])[^\s\"'`,\[\]\\]{1,42}+(?=\\*+[\"'])"
_BRACKETED = (rf"\[{_SPACE}*+{_ENTRY_QUOTES}(?:{_KEY}|{_PLACEHOLDER}){_ENTRY_QUOTES}"
              rf"(?:(?:[ \t]*+,{_COMMENT}{_SPACE}*+|{_COMMENT}{_SPACE}*+,{_SPACE}*+|[ \t]++)"
              rf"{_ENTRY_QUOTES}(?:{_KEY}|{_PLACEHOLDER}){_ENTRY_QUOTES})*+")
_KEY_LIST_RE = re.compile(
    rf"({_LABEL}{_SPACE}{{0,64}}+)({_BRACKETED}|(?:{_SPACE}*+-[ \t]++{_QUOTES}{_KEY}{_QUOTES}{_COMMENT})++)", re.IGNORECASE)
_LISTED_KEY_RE = re.compile(rf"(\\[nrt]|[^a-z0-9+/])({_KEY})", re.IGNORECASE)


def mask_unseal_keys(text: str, folded: FoldedText, mask: Callable[[str], str]) -> str:
    if not folded.contains(text, _LITERALS):
        return text
    text = _KEY_LIST_RE.sub(lambda m: m[1] + _LISTED_KEY_RE.sub(lambda key: key[1] + mask(key[2]), m[2]), text)
    return _ONE_KEY_RE.sub(lambda m: m[1] + mask(m[2]), text)
