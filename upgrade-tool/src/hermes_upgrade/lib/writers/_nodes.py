"""Round-trip node operations for 1.0.x. Kept apart from the pre-1.0 editor."""

from typing import Any

from ruamel.yaml.comments import CommentedMap, CommentedSeq, TaggedScalar
from ruamel.yaml.emitter import RoundTripEmitter
from ruamel.yaml.error import CommentMark
from ruamel.yaml.events import MappingEndEvent
from ruamel.yaml.scalarstring import DoubleQuotedScalarString
from ruamel.yaml.tokens import CommentToken


# Copied from hermes-agent v1.0.2 hermes_yaml.py:132-178; changes: hoist imports, trim comments.
class _RoundTripEmitter(RoundTripEmitter):
    """A comment that opens a block list (an inline note after the key, or a comment above the
    items) leaves ruamel's ``no_newline`` set for the first item. A scalar or nested-list item
    clears it; an empty ``{}`` item writes its line break but keeps it, so the NEXT item's line
    break is skipped and two items fuse: ``- {}`` / ``- false`` / ``- 1`` reloads as
    ``[{}, 'false - 1']`` on a no-op save. The line break is written, so the flag is spent."""

    def expect_first_flow_mapping_key(self) -> None:
        closes_empty = isinstance(self.event, MappingEndEvent)
        super().expect_first_flow_mapping_key()
        if closes_empty and self.flow_level == 0:
            self.no_newline = False


def _move_comments_above_empty_values(node: Any) -> None:
    """Comment and blank lines between a mapping key and its first entry belong to no entry once
    the value is an empty ``{}``/``[]``: ruamel writes them, then the empty value on its own line at
    column 0, and the file no longer parses (#164823, where the shipped example's commented-out
    ``delegation:`` options sat above the one key a migration removed). Every round-trip writer
    reaches the dump, so the lines move here, after the value and its own comment, as written."""

    if isinstance(node, CommentedSeq):
        for value in node:
            _move_comments_above_empty_values(value)
    if not isinstance(node, CommentedMap):
        return
    for key, value in node.items():
        if not isinstance(value, (dict, list)) or value:
            _move_comments_above_empty_values(value)
            continue
        slots = node.ca.items.get(key)
        if not (slots and slots[3]):
            continue
        above = "".join(" " * token.column + token.value for token in slots[3])
        slots[3] = None
        if getattr(value, "ca", None) is not None:
            value.fa.set_flow_style()
            if value.ca.comment:
                value.ca.comment[1] = None
        if slots[2] is None:
            slots[2] = CommentToken("\n" + above, CommentMark(0), None)
        else:
            own, _, after = slots[2].value.partition("\n")
            slots[2].value = own + "\n" + above + after


# Copied from hermes-agent v1.0.2 utils/files.py:582-685; changes: hoist imports, trim comments.
def _entry_tail(container, key):
    """``(node, key, slot)`` of the comment that ends *container[key]*: its deepest last entry.
    ruamel stores the lines that follow an entry (blank lines, the next section's banner, the
    next key's description) in that same token, after the entry's own end-of-line comment."""
    value = container[key]
    while isinstance(value, (dict, list)) and value and hasattr(value, "ca"):
        container, key = value, (next(reversed(value)) if isinstance(value, dict) else len(value) - 1)
        value = container[key]
    return container, key, 2 if isinstance(container, dict) else 0


def _take_following(container, key) -> str:
    """Detach and return the lines after *container[key]*; its own end-of-line comment stays."""
    node, k, slot = _entry_tail(container, key)
    slots = node.ca.items.get(k)
    token = slots[slot] if slots else None
    if token is None:
        return ""
    own, _, rest = token.value.partition("\n")
    if rest:
        if own.strip():
            token.value = own + "\n"
        else:
            slots[slot] = None
            leaf = node[k]
            if hasattr(leaf, "ca") and leaf.ca.comment and leaf.ca.comment[0] is token:
                leaf.ca.comment[0] = None
    return rest


def _give_following(container, key, rest: str) -> None:
    """Re-attach lines taken by :func:`_take_following` after *container[key]*."""
    if not rest:
        return

    node, k, slot = _entry_tail(container, key)
    slots = node.ca.items.setdefault(k, [None, None, None, None])
    token = slots[slot]
    if token is None:
        slots[slot] = CommentToken("\n" + rest, CommentMark(0), None)
    else:
        token.value = token.value + ("" if token.value.endswith("\n") else "\n") + rest


def _rt_remove(container, key) -> str:
    """Remove ``container[key]``; the lines that followed it move to the previous sibling,
    or to the next sibling's pre-key comment slot when removing the first key."""
    rest = _take_following(container, key)
    keys = list(container) if isinstance(container, dict) else list(range(len(container)))
    idx = keys.index(key)
    del container[key]
    if isinstance(container, dict):
        container.ca.items.pop(key, None)
    if not rest:
        return ""
    if idx > 0:
        _give_following(container, keys[idx - 1], rest)
        return ""
    if container and isinstance(container, dict):
        nxt = next(iter(container))
        slots = container.ca.items.setdefault(nxt, [None, None, None, None])
        slots[1] = [CommentToken(rest, CommentMark(0), None)] + (slots[1] or [])
        return ""
    return rest


def _rt_assign(container, key, value) -> None:
    """``container[key] = value`` in a round-trip tree. The lines that *followed* the old value
    (or the old last key when appending a new key) are the next section's banner/description, so
    they move onto the new tail instead of being dropped or stranded inside an expanded
    collection. (Lines above an emptied value's entries are placed by the dump itself:
    ``hermes_yaml._move_comments_above_empty_values``.)"""
    if key in container or isinstance(container, list):
        rest = _take_following(container, key)
    elif container:
        rest = _take_following(container, next(reversed(container)))
    else:
        rest = ""
    if isinstance(value, (dict, list)) and not hasattr(value, "ca"):
        value = _rt_value(value)
    container[key] = value
    _give_following(container, key, rest)


def _same_yaml_data(a: Any, b: Any) -> bool:
    """Deep data equality: strict about ``True`` vs ``1``, ``.nan`` equal to itself, ``!!pairs``
    tuples equal to the lists they reload as, and tagged scalars (``!!str 123``, ``!custom x``)
    compared by tag and value, since ruamel's ``TaggedScalar`` has no ``==`` of its own."""

    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same_yaml_data(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(map(_same_yaml_data, a, b, strict=True))
    if isinstance(a, TaggedScalar) and isinstance(b, TaggedScalar):
        return str(a.tag) == str(b.tag) and a.value == b.value
    if isinstance(a, float) and isinstance(b, float) and a != a and b != b:
        return True
    return a == b and isinstance(a, bool) is isinstance(b, bool)


# Copied from hermes-agent v1.0.2 utils/files.py:788-806; changes: hoist imports, trim comments.
_YAML11_AMBIGUOUS_WORDS = frozenset({"y", "n", "yes", "no", "true", "false", "on", "off", "null", "~"})


def _rt_value(value: Any) -> Any:
    """Plain Python value → ruamel node: YAML 1.1-ambiguous strings force-quoted at every depth
    (a bare ``off`` inside a list reads back as ``False`` just like one at the top level)."""

    if isinstance(value, dict):
        node = CommentedMap()
        for k, v in value.items():
            node[k] = _rt_value(v)
        return node
    if isinstance(value, (list, tuple)):
        return CommentedSeq(_rt_value(v) for v in value)
    if isinstance(value, str) and value.lower() in _YAML11_AMBIGUOUS_WORDS:
        return DoubleQuotedScalarString(value)
    return value
