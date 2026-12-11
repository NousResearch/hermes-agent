"""Round-trip YAML mappings/sequences with source-preserving edits.

Unchanged documents return their original text, including duplicate declarations. On edit,
project the difference between two round-trip emissions onto the source; accept the projection
only if reloading it reproduces the intended emission. Where the edit overlaps syntax ruamel
normalized, the affected region can be re-emitted (e.g. ``a: [1,2]`` -> ``a: [1, 3]``).
If projection can't be verified, fall back to round-trip emission of the document. That may
normalize whitespace or collapse interleaved duplicates. For example, deleting ``a`` from
``b:  [1,2]\na: x\nb:   [3,4]\na: z\n`` can emit ``b: [3, 4]\n``. Comments attached
by ruamel to a deleted key go with it, including standalone comments in its comment token.
Use textio for BOM and line endings. Paths address mapping keys, not sequence indices.
"""

import re
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from io import StringIO
from typing import Any

from ruamel.yaml import YAML, YAMLError
from ruamel.yaml.comments import CommentedMap, CommentedSeq
from ruamel.yaml.constructor import RoundTripConstructor
from ruamel.yaml.scalarbool import ScalarBoolean

type Path = tuple[str, ...]
_MISSING = object()


class _LastWins(RoundTripConstructor):
    duplicates: bool = False

    def flatten_mapping(self, node: Any) -> Any:
        merges = [i for i, (k, _) in enumerate(node.value) if k.tag == 'tag:yaml.org,2002:merge']
        if len(merges) > 1:
            self.duplicates = True
            for i in reversed(merges[:-1]):
                del node.value[i]
        return super().flatten_mapping(node)

    def check_mapping_key(self, node: Any, key_node: Any, mapping: Any, key: Any, value: Any) -> bool:
        if key in mapping:
            self.duplicates = True
        return True


def _reader() -> YAML:
    y = YAML(typ='rt', pure=True)
    y.Constructor = _LastWins
    y.allow_duplicate_keys = True
    y.preserve_quotes = True
    y.width = 2**31 - 1
    return y


def _indent(y: YAML, data: Any, text: str) -> None:
    lines = text.splitlines()
    mappings: Counter[int] = Counter()
    offsets: Counter[int] = Counter()
    strides: Counter[int] = Counter()
    seen: set[int] = set()

    def visit(obj: Any) -> None:
        if id(obj) in seen or not isinstance(obj, (CommentedMap, CommentedSeq)):
            return
        seen.add(id(obj))
        if isinstance(obj, CommentedMap):
            for k, v in obj.non_merged_items():
                kl, kc = obj.lc.key(k)
                if isinstance(v, (CommentedMap, CommentedSeq)) and v.lc.line > kl and not v.fa.flow_style():
                    if isinstance(v, CommentedMap) and v.lc.col > kc:
                        mappings[v.lc.col - kc] += 1
                    if isinstance(v, CommentedSeq) and v.lc.col >= kc:
                        offsets[v.lc.col - kc] += 1
                        match = re.match(r'\s*-( +)', lines[v.lc.line])
                        if match:
                            strides[v.lc.col - kc + 1 + len(match[1])] += 1
                visit(v)
        else:
            for item in obj:
                visit(item)
    visit(data)
    offset = offsets.most_common(1)[0][0] if offsets else 2
    mapping = mappings.most_common(1)[0][0] if mappings else 2
    stride = strides.most_common(1)[0][0] if strides else offset + 2
    y.indent(mapping=mapping, sequence=max(offset + 2, stride), offset=offset)


@dataclass(slots=True)
class Document:
    _data: CommentedMap | CommentedSeq
    _source: str
    _yaml: YAML
    _baseline: str
    had_duplicate_keys: bool


def _emit(y: YAML, data: Any) -> str:
    stream = StringIO()
    y.dump(data, stream)
    return stream.getvalue()


def load(text: str) -> Document:
    y = _reader()
    data = y.load(text)
    if data is None and not any(s.strip() and not s.lstrip().startswith('#') for s in text.splitlines()):
        data = CommentedMap()
    if not isinstance(data, (CommentedMap, CommentedSeq)):
        raise ValueError('Expected a YAML mapping or sequence')
    _indent(y, data, text)
    return Document(data, text, y, _emit(y, data), y.constructor.duplicates)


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


def _restore_lines(before: str, after: str, source: str) -> str:
    """Retain unaffected source lines if splicing an edit would resurrect a duplicate."""
    base, result, raw = [s.splitlines(keepends=True) for s in (before, after, source)]
    left, right = ([''.join(line.split()) for line in lines] for lines in (base, raw))
    origins: dict[int, str] = {}
    prefix: dict[int, str] = {}
    for op, a, b, x, z in SequenceMatcher(None, left, right, autojunk=False).get_opcodes():
        if op == 'insert':
            prefix[a] = ''.join(raw[x:z])
        if b - a == z - x:
            origins.update(zip(range(a, b), raw[x:z], strict=True))
    for a, x, size in SequenceMatcher(None, base, result, autojunk=False).get_matching_blocks():
        for i in range(size):
            if a + i in origins:
                result[x + i] = prefix.get(a + i, '') + origins[a + i]
    return ''.join(result)


def _matches(doc: Document, candidate: str, expected: str) -> bool:
    try:
        rebuilt = _reader().load(candidate)
        return _emit(doc._yaml, rebuilt) == expected
    except YAMLError:
        return False


def dump(doc: Document) -> str:
    after = _emit(doc._yaml, doc._data)
    if after == doc._baseline:
        return doc._source
    source = doc._source
    if not source.strip() or all(not s.strip() or s.lstrip().startswith('#') for s in source.splitlines()):
        result = source + ('\n' if source and not source.endswith('\n') else '') + after
    else:
        working = source if source.endswith('\n') else source + '\n'
        candidate = _project(doc._baseline, after, working)
        if candidate is None or not _matches(doc, candidate, after):
            candidate = _restore_lines(doc._baseline, after, working)
            if not _matches(doc, candidate, after):
                candidate = after
        result = candidate
    if source and not source.endswith('\n') and result.endswith('\n'):
        # Dropping this newline is unsafe for a changed block scalar with clip/keep chomping.
        shorter = result[:-1]
        if _emit(doc._yaml, doc._yaml.load(shorter)) == after:
            return shorter
    return result


def get(doc: Document, path: Path, default: Any = None) -> Any:
    node = doc._data
    for k in path:
        if not isinstance(node, dict) or k not in node:
            return default
        node = node[k]
    return node


def has(doc: Document, path: Path) -> bool:
    return get(doc, path, _MISSING) is not _MISSING


def _parent(doc: Document, path: Path) -> CommentedMap:
    if not path:
        raise ValueError('A mapping key path must not be empty')
    node = doc._data
    for k in path[:-1]:
        if not isinstance(node, CommentedMap):
            raise TypeError('Path crosses a non-mapping')
        if k not in node:
            node[k] = CommentedMap()
        node = node[k]
    if not isinstance(node, CommentedMap):
        raise TypeError('Parent is not a mapping')
    return node


def _collection(value: Any) -> Any:
    if type(value) is dict:
        return CommentedMap((k, _collection(v)) for k, v in value.items())
    if type(value) is list:
        return CommentedSeq(_collection(v) for v in value)
    return value


def set_value(doc: Document, path: Path, value: Any) -> None:
    parent = _parent(doc, path)
    old, new = parent.get(path[-1]), _collection(value)
    if (isinstance(new, (CommentedSeq, CommentedMap)) and isinstance(old, (CommentedSeq, CommentedMap))
            and old.fa.flow_style()):
        new.fa.set_flow_style()
    parent[path[-1]] = new


def delete(doc: Document, path: Path) -> bool:
    if not has(doc, path):
        return False
    parent = _parent(doc, path)
    del parent[path[-1]]
    parent.ca.items.pop(path[-1], None)
    return True


def rename(doc: Document, old_path: Path, new_path: Path) -> bool:
    if old_path == new_path or not has(doc, old_path):
        return False
    if has(doc, new_path):
        raise KeyError(new_path)
    if new_path[:len(old_path)] == old_path:
        raise ValueError('Cannot move a key below itself')
    src, dst = _parent(doc, old_path), _parent(doc, new_path)
    old, new = old_path[-1], new_path[-1]
    idx = list(src).index(old)
    note = src.ca.items.pop(old, None)
    value = src.pop(old)
    dst.insert(idx if src is dst else len(dst), new, value)
    if note:
        dst.ca.items[new] = note
    return True


def insert_after(doc: Document, path: Path, key: str, value: Any) -> None:
    if not has(doc, path):
        raise KeyError(path)
    parent = _parent(doc, path)
    if key in parent:
        raise KeyError(key)
    parent.insert(list(parent).index(path[-1]) + 1, key, _collection(value))


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {_plain(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_plain(item) for item in value]
    if isinstance(value, ScalarBoolean):
        return bool(value)
    for typ in (bool, int, float, str):
        if isinstance(value, typ):
            return typ(value)
    return value


def to_plain(doc: Document) -> dict[Any, Any] | list[Any]:
    return _plain(doc._data)
