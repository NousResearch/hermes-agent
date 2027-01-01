"""Partial private-key prints for agent.redact: a ``head``/``tail`` of a key file keeps one armor line."""

import re

# A partial print keeps only one armor line: ``head`` of a key file has BEGIN + body, ``tail``
# has body + END. The full-block pattern needs both, so those body lines leaked verbatim.
_PRIVATE_KEY_ARMOR_RE = re.compile(r"-----(BEGIN|END)[A-Z ]*PRIVATE KEY-----")
# A pure-hex line is a digest in docs, not key material: a base64 body line is never all hex.
_PEM_BODY_LINE_RE = re.compile(r"[ \t]*(?![0-9A-Fa-f]+[ \t]*$)[A-Za-z0-9+/=]{16,}[ \t]*")
_PEM_TRAILER_RE = re.compile(r"[ \t]*(?:[A-Za-z0-9+/]{1,15}={0,2}|==?)[ \t]*")  # ecdsa can end on a bare ``==``


def _redact_partial_private_keys(text: str) -> str:
    """Mask the base64 body run next to a lone BEGIN (forward) or END (backward) armor line.

    Walks lines instead of regex-backtracking over the run, so a megabyte base64 blob with a
    stray armor line elsewhere stays linear. A body slice with no armor at all is invisible to
    any shape rule; secret-source values cover that case through exact-line registration.
    """
    lines = text.split("\n")
    drop: set[int] = set()
    for i, line in enumerate(lines):
        m = _PRIVATE_KEY_ARMOR_RE.search(line)
        if not m:
            continue
        step = 1 if m.group(1) == "BEGIN" else -1
        j = i + step
        if step < 0 and j > 0 and _PEM_TRAILER_RE.fullmatch(lines[j].rstrip("\r")) and _PEM_BODY_LINE_RE.fullmatch(lines[j - 1].rstrip("\r")):
            drop.add(j)
            j -= 1  # a key's last body line can be short: ed25519 with a 30-35 char comment ends on ``QFBgc=``
        while 0 <= j < len(lines) and j not in drop and _PEM_BODY_LINE_RE.fullmatch(lines[j].rstrip("\r")):
            drop.add(j)
            j += step
        # Forward, only a padded line: an unpadded short word after the run is output (``echo $?``, ``done``).
        if step > 0 and i + 1 < j < len(lines) and _PEM_TRAILER_RE.fullmatch(lines[j].rstrip("\r")) \
                and lines[j].rstrip().endswith("="):
            drop.add(j)
        if j != i + step:
            lines[i] = "[REDACTED PRIVATE KEY]"
    if not drop:
        return text
    return "\n".join(line for k, line in enumerate(lines) if k not in drop)


# ── one-line previews ───────────────────────────────────────────────────────────
KEY_MARK = "[REDACTED PRIVATE KEY]"
_SP = r"(?: |\+|%20)"
# An armor line in plain or URL-encoded text.
_ARMOR_RE = re.compile(rf"-----(?:BEGIN|END)(?:{_SP}|[A-Z]){{0,40}}?PRIVATE{_SP}KEY(?:{_SP}BLOCK)?-----")
_LINE_BREAK = r"\\[nrt]|%0[AaDd]"
# A base64 run. An escaped line break is matched first so its letter is not read as part of the run.
_BODY_RUN_RE = re.compile(
    rf"{_LINE_BREAK}|(?P<run>(?:[A-Za-z0-9+/]|%2[BFbf]|\\/)++(?:=|%3[Dd]){{0,2}}+)")
_ENCODED_CHAR_RE = re.compile(r"%2[Ff]|\\/|%2[Bb]|%3[Dd]")
_MIN_KEY_RUN = 16
_WORD_PIECE_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+|[0-9]+")
# What may stand between two pieces of one key: line breaks, quotes, ``+``, a string prefix, a ``  4|`` gutter.
_JOIN = rf"""(?:{_LINE_BREAK}|[\s"'+,\\]|[bBrRfFuU]{{1,2}}(?=["'])|[0-9]{{1,6}}[|:])"""
_ADJACENT_MARKS_RE = re.compile(rf"{re.escape(KEY_MARK)}(?:{_JOIN}*+{re.escape(KEY_MARK)})+")


def _is_key_run(run: str) -> bool:
    """True when a base64-alphabet run is key material, usually not a path, identifier or lowercase-hex digest.

    Words and paths change between upper case, lower case and digits rarely, base64 every two characters
    or so: a mean piece of 3.5 characters passed 0 of 200000 random 64-character lines as words, and 0.5%
    of 16-character fragments.
    """
    run = _ENCODED_CHAR_RE.sub("/", run)  # only the letters and digits are measured
    if len(run) < _MIN_KEY_RUN or not re.search(r"[A-Z]", run):
        return False
    if len(run) >= 40 and not re.search(r"[a-z/]", run):
        return True
    pieces = _WORD_PIECE_RE.findall(run)
    return sum(map(len, pieces)) < 3.5 * len(pieces)


def mask_private_key_armor(text: str) -> str:
    """Replace each private-key armor line with the mark, leaving everything around it in place.

    Run before ``redact_sensitive_text``: its passes drop whole lines beside an armor line and can mask
    ``-----BEGIN`` as a value.
    """
    return _ARMOR_RE.sub(KEY_MARK, text) if "PRIVATE" in text else text


def mask_private_key_runs(text: str) -> str:
    """Mask every key-like base64 run, for a preview that had a private-key armor line.

    Line structure may be escaped, encoded or already collapsed there, so runs are judged by shape and
    masked where they stand: no grammar of what may separate an armor line from its body is needed, and
    commands around the key stay visible. Run after ``redact_sensitive_text``, whose rules need other
    credentials whole. A piece under ``_MIN_KEY_RUN`` characters stays visible (a rule for those also hid
    ``PATH=`` after a key), and so does the rare short line that reads as words.
    """
    text = _BODY_RUN_RE.sub(
        lambda m: KEY_MARK if m.group("run") and _is_key_run(m.group("run")) else m.group(0), text)
    return _ADJACENT_MARKS_RE.sub(KEY_MARK, text)


def _mask_closed_blocks(block_re: "re.Pattern[str]", end_re: "re.Pattern[str]", text: str) -> str:
    """Mask whole key blocks up to the last END line. A BEGIN after it has no END to find, and one
    search to the end of the text per such BEGIN is quadratic."""
    cut = max((m.end() for m in end_re.finditer(text)), default=0)
    return block_re.sub("[REDACTED PRIVATE KEY]", text[:cut]) + text[cut:]
