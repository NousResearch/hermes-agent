"""Edit YAML syntax nodes, not reconstructed Python objects.

Each occurrence (even a shadowed key), tag, scalar lexeme, alias and comment stays in the
syntax tree. The safe constructor reads a separate view because merge construction mutates
nodes. Last-wins edits replace the final value; delete removes all declarations in that map.
PyYAML 6 (through 0.21.5) and ruamel safe 1.1 (0.21.6 onward) differ on y/n, float exponents,
leading-dot floats and timestamp rounding. Select the reader independently of duplicate policy.
"""

import re
from collections import Counter
from copy import copy, deepcopy
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from difflib import SequenceMatcher
from io import StringIO
from typing import Any, Literal

from ruamel.yaml import YAML, YAMLError
from ruamel.yaml.anchor import Anchor
from ruamel.yaml.constructor import SafeConstructor
from ruamel.yaml.nodes import MappingNode, Node, ScalarNode, SequenceNode
from ruamel.yaml.resolver import VersionedResolver

from hermes_upgrade.engine.api import UpgradeError

from . import textio

type Path = tuple[str, ...]
type Reader = Literal['pyyaml-1.1', 'ruamel-1.1']
type Duplicates = Literal['last-wins', 'reject']
type Kind = Literal['empty', 'comments', 'null', 'scalar', 'sequence', 'mapping']
_TAG = 'tag:yaml.org,2002:'
_MISSING = object()


class DuplicateKeyError(UpgradeError, ValueError):
    """A repeated physical mapping key, reported at its second declaration."""


class _Yaml11(VersionedResolver):
    @property
    def processing_version(self):
        return self.loadumper.version or (1, 1)


class _PyYaml11(_Yaml11):
    @property
    def processing_version(self):
        return (1, 1)

    # PyYAML 6 resolver.py: exponent requires a decimal point and an explicit exponent sign.
    def resolve(self, kind, value, implicit):
        tag = super().resolve(kind, value, implicit)
        if kind is ScalarNode and implicit[0]:
            if str(tag) == _TAG + 'bool' and len(value) == 1:
                return self.DEFAULT_SCALAR_TAG
            if ((str(tag) == _TAG + 'int' and value.lstrip('+-').startswith('_'))
                    or (str(tag) == _TAG + 'float' and value.startswith('._'))):
                return self.DEFAULT_SCALAR_TAG
            if str(tag) == _TAG + 'float' and 'e' in value.lower():
                mantissa, exponent = value.lower().split('e')
                if '.' not in mantissa or exponent[0] not in '+-':
                    return self.DEFAULT_SCALAR_TAG
        return tag


class _Safe(SafeConstructor):
    def check_mapping_key(self, node, key_node, mapping, key, value):
        return True  # duplicate policy was checked against the unflattened syntax tree

    def flatten_mapping(self, node):
        # PyYAML flattens every merge in order (last merge overrides overlapping keys).
        merges = [v for k, v in node.value if k.tag == _TAG + 'merge']
        if len(merges) > 1:
            pairs = []
            for k, v in node.value:
                if k.tag == _TAG + 'merge':
                    part = copy(node)
                    part.value = [(k, v)]
                    super().flatten_mapping(part)
                    pairs.extend(part.value)
            node.value = pairs + [(k, v) for k, v in node.value if k.tag != _TAG + 'merge']
        return super().flatten_mapping(node)


class _PySafe(_Safe):
    def timestamp(self, node):
        node = copy(node)
        node.value = re.sub(r'(\.\d{6})\d+', r'\1', node.value)
        value = super().construct_yaml_timestamp(node)
        if isinstance(value, datetime) and value.tzinfo is not None:
            value = value.replace(tzinfo=timezone(value.utcoffset()))
        return value


_PySafe.add_constructor(_TAG + 'timestamp', _PySafe.timestamp)


def _reader(reader: Reader, *, safe: bool = False) -> YAML:
    y = YAML(typ='safe' if safe else 'rt', pure=True)
    y.Resolver = _PyYaml11 if reader == 'pyyaml-1.1' else _Yaml11
    if safe:
        y.Constructor = _PySafe if reader == 'pyyaml-1.1' else _Safe
    y.default_flow_style = False
    y.width = 2**31 - 1
    return y


@dataclass(slots=True)
class Document:
    _root: Node
    _envelope: textio.Text
    _yaml: YAML
    _safe: YAML
    _baseline: str
    had_duplicate_keys: bool
    kind: Kind  # input kind; empty/comment-only documents are editable as empty mappings
    _splices: dict[tuple[int, int], str] = field(default_factory=dict)


def _emit(y: YAML, node: Node) -> str:
    stream = StringIO()
    writer = YAML(typ="rt", pure=True)
    writer.Resolver = y.Resolver
    writer.version = y.version
    writer.width = y.width
    writer.indent(mapping=y.map_indent, sequence=y.sequence_indent, offset=y.sequence_dash_offset)
    writer.serialize(deepcopy(node), stream)  # emitter marks comment tokens as emitted
    return stream.getvalue()


def _key(doc: Document, node: Node) -> Any:
    if node.tag in (_TAG + 'merge', _TAG + 'value'):
        return node.value
    key = doc._safe.constructor.construct_document(deepcopy(node))
    return tuple(key) if isinstance(key, list) else key


def _inspect(doc: Document, duplicates: Duplicates) -> None:
    """Visit physical pairs before any merge/key collapse; infer indentation at the same time."""
    seen = set()
    mapping, offsets, strides = Counter(), Counter(), Counter()
    lines = doc._envelope.text.split('\n')

    def visit(node, path):
        if node in seen:
            return
        seen.add(node)
        if isinstance(node.anchor, str):  # composer stores names, serializer expects Anchor objects
            anchor = Anchor()
            anchor.value, anchor.always_dump = node.anchor, True
            node.anchor = anchor
        if isinstance(node, SequenceNode):
            for i, item in enumerate(node.value):
                visit(item, (*path, str(i)))
        if not isinstance(node, MappingNode):
            return
        keys = set()
        for k, v in node.value:
            key = _key(doc, k)
            child = (*path, str(key))
            identity = (k.tag == _TAG + 'merge', key)
            if identity in keys:
                doc.had_duplicate_keys = True
                if duplicates == 'reject':
                    location = f"{'.'.join(child)} at line {k.start_mark.line + 1}"
                    raise DuplicateKeyError(f"Duplicate key {location}")
            keys.add(identity)
            visit(k, path)
            if isinstance(v, (MappingNode, SequenceNode)) and not v.flow_style:
                delta = v.start_mark.column - k.start_mark.column
                if v.start_mark.line > k.start_mark.line:
                    if isinstance(v, MappingNode) and delta > 0:
                        mapping[delta] += 1
                    elif isinstance(v, SequenceNode) and delta >= 0:
                        offsets[delta] += 1
                        match = re.match(r'\s*-( +)', lines[v.start_mark.line])
                        if match:
                            strides[delta + 1 + len(match[1])] += 1
            visit(v, child)
    visit(doc._root, ())
    offset = offsets.most_common(1)[0][0] if offsets else 2
    doc._yaml.indent(mapping=mapping.most_common(1)[0][0] if mapping else 2,
                     sequence=max(offset + 2, strides.most_common(1)[0][0] if strides else 0), offset=offset)


def load(text: str, *, duplicates: Duplicates = 'last-wins', reader: Reader = 'pyyaml-1.1') -> Document:
    if duplicates not in ('last-wins', 'reject') or reader not in ('pyyaml-1.1', 'ruamel-1.1'):
        raise ValueError('Unknown YAML reader or duplicate policy')
    envelope = textio.decode(text.encode('utf-8'))
    y = _reader(reader)
    root = y.compose(envelope.text)
    if root is None:
        kind = 'comments' if envelope.text.strip() else 'empty'
        root = MappingNode(_TAG + 'map', [])
    elif isinstance(root, MappingNode):
        kind = 'mapping'
    elif isinstance(root, SequenceNode):
        kind = 'sequence'
    else:
        kind = 'null' if root.tag == _TAG + 'null' else 'scalar'
    doc = Document(root, envelope, y, _reader(reader, safe=True), '', False, kind)
    doc._safe.version = y.version
    _inspect(doc, duplicates)
    to_plain(doc)  # fail on unknown/unsafe tags even if that branch is never edited
    doc._baseline = _emit(y, root)
    return doc


def _project(before: str, after: str, source: str) -> str | None:
    """Apply line edits only where the corresponding original boundaries are known."""
    base, updated, original = [s.splitlines(keepends=True) for s in (before, after, source)]
    positions = {0: 0, len(base): len(original)}
    # The emitter normalizes spacing even on untouched flow lists and comments.
    # Ignore it for line alignment only; the candidate is re-parsed before it can escape.
    left, right = ([''.join(line.split()) for line in lines] for lines in (base, original))
    for i, j, n in SequenceMatcher(None, left, right, autojunk=False).get_matching_blocks():
        for k in range(n + 1):
            positions[i + k] = j + k
    changes = SequenceMatcher(None, base, updated, autojunk=False).get_opcodes()
    for op, a, b, x, z in reversed(changes):
        if op == 'equal':
            continue
        if a not in positions or b not in positions:
            return None
        start, stop = positions[a], positions[b]
        replacement = updated[x:z]
        if b == a + 1 and stop == start + 1 and z == x + 1:
            # Keep original horizontal spacing around a scalar substitution.
            changes_on_line = SequenceMatcher(None, base[a], updated[x], autojunk=False).get_opcodes()
            edits = [edit for edit in changes_on_line if edit[0] != 'equal']
            needle = base[a][edits[0][1]:edits[-1][2]]
            if needle and original[start].count(needle) == 1:
                value = updated[x][edits[0][3]:edits[-1][4]]
                replacement = [original[start].replace(needle, value, 1)]
        original[start:stop] = replacement
    return ''.join(original)


def dump(doc: Document) -> str:
    after = _emit(doc._yaml, doc._root)
    t = doc._envelope
    source = t.text
    if after == doc._baseline:
        return textio.encode(t).decode()
    if doc._splices:
        candidate = source
        for (start, end), value in sorted(doc._splices.items(), reverse=True):
            candidate = candidate[:start] + value + candidate[end:]
        if _matches(doc, candidate, after):
            return textio.encode(replace(t, text=candidate)).decode()
    if doc.kind in ('empty', 'comments'):
        result = source + ('\n' if source and not source.endswith('\n') else '') + after
    else:
        candidate = _project(doc._baseline, after, source if source.endswith('\n') else source + '\n')
        result = candidate if candidate is not None and _matches(doc, candidate, after) else after
    if source and not t.final_newline and result.endswith('\n') and _matches(doc, result[:-1], after):
        result = result[:-1]
    return textio.encode(replace(t, text=result, final_newline=result.endswith('\n'))).decode()


def _syntax(text: str) -> list[tuple]:
    # Changing a scalar's length can shift an inline comment's column. Compare YAML events
    # (including comments, but not their marks) before rejecting that lossless splice.
    def comments(token):
        if isinstance(token, list):
            return tuple(comments(v) for v in token)
        return None if token is None else token.value

    fields = ('value', 'ctag', 'anchor', 'implicit', 'style', 'flow_style', 'version', 'tags', 'explicit')
    return [(type(e), *(getattr(e, f, None) for f in fields), comments(e.comment))
            for e in YAML(typ='rt', pure=True).parse(text)]


def _matches(doc: Document, text: str, expected: str) -> bool:
    reader = 'pyyaml-1.1' if doc._yaml.Resolver is _PyYaml11 else 'ruamel-1.1'
    try:
        rebuilt = load(text, reader=reader)._baseline
        return rebuilt == expected or _syntax(rebuilt) == _syntax(expected)
    except (ValueError, YAMLError):
        return False


def to_plain(doc: Document) -> Any:
    return doc._safe.constructor.construct_document(deepcopy(doc._root))


def get(doc: Document, path: Path, default: Any = None) -> Any:
    value = to_plain(doc)
    for key in path:
        if not isinstance(value, dict) or key not in value:
            return default
        value = value[key]
    return value


def has(doc: Document, path: Path) -> bool:
    return get(doc, path, _MISSING) is not _MISSING


def _indices(doc: Document, parent: MappingNode, name: str) -> list[int]:
    return [i for i, (k, _) in enumerate(parent.value) if _key(doc, k) == name and k.tag != _TAG + 'merge']


def _new(doc: Document, value: Any) -> Node:
    # A fresh representer has no retained alias/object ids from a previous edit.
    y = YAML(typ='rt', pure=True)
    y.Resolver = doc._yaml.Resolver
    # Supply a version to the representer only: float 1e-9 needs a dotted mantissa in 1.1.
    y.version = doc._yaml.version or (1, 1)
    y.default_flow_style = False
    return y.representer.represent_data(value)


def _parent(doc: Document, path: Path) -> MappingNode:
    if not path:
        raise ValueError('A mapping key path must not be empty')
    node = doc._root
    for k in path[:-1]:
        if not isinstance(node, MappingNode):
            raise TypeError('Path crosses a non-mapping')
        matches = _indices(doc, node, k)
        if not matches:
            value = doc._safe.constructor.construct_document(deepcopy(node)).get(k, {})
            node.value.append((_new(doc, k), _new(doc, value)))
        node = node.value[matches[-1] if matches else -1][1]
    if not isinstance(node, MappingNode):
        raise TypeError('Parent is not a mapping')
    return node


def _scalar_splice(doc: Document, old: ScalarNode, new: ScalarNode, parent: MappingNode) -> None:
    # Use scalar token coordinates, not a string search: equal values can appear anywhere,
    # including inside comments. Emit in the parent's context (flow has different quoting).
    if old.start_mark is None or old.anchor or old.style in ('|', '>') or new.style in ('|', '>'):
        return
    tmp = copy(new)
    tmp.comment = None
    shell = MappingNode(_TAG + 'map', [(_new(doc, 'v'), tmp)], flow_style=parent.flow_style)
    rendered = _emit(doc._yaml, shell)
    token = doc._yaml.compose(rendered).value[0][1]
    new.start_mark, new.end_mark = old.start_mark, old.end_mark
    span = old.start_mark.index, old.end_mark.index
    doc._splices[span] = rendered[token.start_mark.index:token.end_mark.index]


def set_value(doc: Document, path: Path, value: Any) -> None:
    parent = _parent(doc, path)
    new = _new(doc, value)
    if matches := _indices(doc, parent, path[-1]):
        k, old = parent.value[matches[-1]]
        new.comment = old.comment
        if isinstance(new, ScalarNode) and isinstance(old, ScalarNode) and new.tag == old.tag:
            new.style = old.style
        if isinstance(new, (MappingNode, SequenceNode)) and isinstance(old, (MappingNode, SequenceNode)):
            new.flow_style = old.flow_style
        if isinstance(new, ScalarNode) and isinstance(old, ScalarNode):
            _scalar_splice(doc, old, new, parent)
        parent.value[matches[-1]] = (k, new)
    else:
        parent.value.append((_new(doc, path[-1]), new))


def delete(doc: Document, path: Path) -> bool:
    if not has(doc, path):
        return False
    parent = _parent(doc, path)
    matches = _indices(doc, parent, path[-1])
    for i in reversed(matches):
        del parent.value[i]
    return bool(matches)


def rename(doc: Document, old_path: Path, new_path: Path) -> bool:
    if old_path == new_path or not has(doc, old_path):
        return False
    if has(doc, new_path):
        raise KeyError(new_path)
    if new_path[:len(old_path)] == old_path:
        raise ValueError('Cannot move a key below itself')
    src, dst = _parent(doc, old_path), _parent(doc, new_path)
    matches = _indices(doc, src, old_path[-1])
    if not matches:
        return False
    key, value = src.value[matches[-1]]
    new = _new(doc, new_path[-1])
    new.comment = key.comment
    for i in reversed(matches):
        del src.value[i]
    dst.value.insert(matches[0] if src is dst else len(dst.value), (new, value))
    return True


def insert_after(doc: Document, path: Path, key: str, value: Any) -> None:
    if not has(doc, path):
        raise KeyError(path)
    parent = _parent(doc, path)
    if has(doc, (*path[:-1], key)):
        raise KeyError(key)
    matches = _indices(doc, parent, path[-1])
    if not matches:
        raise KeyError(path)
    parent.value.insert(matches[-1] + 1, (_new(doc, key), _new(doc, value)))
