"""One original-file edit plan for the batch writer and its approval previews."""

import difflib
import re
from array import array
from bisect import bisect_left


def has_batch_edits(edits) -> bool:
    """True when *edits* carries a real batch rather than an empty schema placeholder.

    Models that fill every schema field send unused ``edits`` as ``None``, ``[]``,
    ``""``, ``[""]`` (after ``coerce_tool_args`` wraps ``""`` into a list), ``[{}]``,
    or ``[{"old_string": "", "new_string": ""}]``.
    """
    if edits is None or edits == "":
        return False
    # Ignore a list only when every entry is a placeholder. Keep malformed
    # or mixed batches intact so validate_batch can reject them.
    return not isinstance(edits, list) or any(
        item != "" and not (
            isinstance(item, dict)
            and item.keys() <= {"old_string", "new_string"}
            and all(value == "" for value in item.values())
        )
        for item in edits
    )


def validate_batch(
    edits, *, mode=None, old_string=None, new_string=None, replace_all=False, patch=None
):
    if (
        mode not in (None, "", "replace")
        or (old_string is not None and old_string != "")
        or (new_string is not None and new_string != "")
        or replace_all
        or (patch is not None and patch != "")
    ):
        raise ValueError("Use edits alone with a path in replace mode.")
    if (
        not isinstance(edits, list)
        or not 1 <= len(edits) <= 32
        or any(
            not isinstance(edit, dict)
            or set(edit) != {"old_string", "new_string"}
            or not isinstance(edit["old_string"], str)
            or not edit["old_string"]
            or not isinstance(edit["new_string"], str)
            for edit in edits
        )
    ):
        raise ValueError(
            "edits requires 1 to 32 replacements with a nonempty old_string and string new_string."
        )


def approval_edits(arguments: dict) -> list[dict[str, str]]:
    edits = arguments["edits"]
    validate_batch(
        edits,
        mode=arguments.get("mode"),
        old_string=arguments.get("old_string"),
        new_string=arguments.get("new_string"),
        replace_all=arguments.get("replace_all"),
        patch=arguments.get("patch"),
    )
    return edits


def _row_endings(text: str, start: int, end: int, new: str) -> str:
    """Pair changed rows by position and preserve matching context across insertions."""
    if "\n" not in new:
        return new
    region = text[start:end]
    # Include the last row's terminator for pairing only. It stays outside the splice.
    next_lf = text.find("\n", end)
    if not region.endswith("\n") and next_lf >= 0:
        region += "\r\n" if text[next_lf - 1] == "\r" else "\n"
    endings = re.findall(r"\r?\n", region)
    if not endings:
        previous = text.rfind("\n", 0, start)
        if previous < 0:
            return new
        endings = ["\r\n" if previous and text[previous - 1] == "\r" else "\n"]

    old_rows = region.replace("\r\n", "\n").split("\n")
    new_rows = new.replace("\r\n", "\n").split("\n")
    if region.endswith("\n"):
        old_rows.pop()
    # Leave the final fragment unterminated, including the empty fragment after a trailing LF.
    tail = new_rows.pop()
    positions: range | list[int] = range(len(new_rows))
    if len(old_rows) != len(new_rows) and max(len(old_rows), len(new_rows)) <= 20_000:
        # New rows inherit the nearby ending. Repeated unchanged rows must not
        # acquire the ending of a deleted neighbor just because their index moved.
        positions = [
            min(i + offset, max(i, stop - 1))
            for _, i, stop, j, last in difflib.SequenceMatcher(
                None, old_rows, new_rows
            ).get_opcodes()
            for offset in range(last - j)
        ]
    return (
        "".join(
            row + endings[min(i, len(endings) - 1)]
            for row, i in zip(new_rows, positions)
        )
        + tail
    )


def apply_batch(content: str, edits: list[dict[str, str]]) -> str:
    """Match only the original text. Map LF search offsets back to intact CRLF pairs."""
    normalized = content.replace("\r\n", "\n")
    crs = array("Q")
    if len(normalized) != len(content):
        crs.extend(m.start() - i for i, m in enumerate(re.finditer("\r\n", content)))

    spans = []
    for index, edit in enumerate(edits, 1):
        old = edit["old_string"].replace("\r\n", "\n")
        start = normalized.find(old)
        if start < 0:
            raise ValueError(
                f"Edit {index}: Could not find a match for old_string in the file."
            )
        if normalized.find(old, start + 1) >= 0:
            raise ValueError(
                f"Edit {index} needs exactly one match in the original file."
            )
        end = start + len(old)
        spans.append(
            (
                start + bisect_left(crs, start),
                end + bisect_left(crs, end),
                edit["new_string"],
            )
        )

    pieces = []
    cursor = 0
    for start, end, new in sorted(spans):
        if start < cursor:
            raise ValueError(
                "The batch contains overlapping edits. The file was left intact."
            )
        pieces.extend((content[cursor:start], _row_endings(content, start, end, new)))
        cursor = end
    pieces.append(content[cursor:])
    return "".join(pieces)
