"""Shared YAML 1.1 policy for config, manifests, and frontmatter.

Ruamel's native schema includes bare y/n booleans and rejects duplicate keys.
Every operation owns its parser/emitter; instances must not be shared by threads.
"""

from contextlib import suppress
from io import StringIO
from typing import Any, IO, overload

from ruamel.yaml import YAML as _RuamelYAML
from ruamel.yaml.emitter import RoundTripEmitter
from ruamel.yaml.error import YAMLError
from ruamel.yaml.events import MappingEndEvent
from ruamel.yaml.resolver import VersionedResolver


class YAML(_RuamelYAML):
    """Ruamel's ``YAML`` without its per-instance plug-in scan.

    ``YAML.__init__`` globs the installed ``ruamel/yaml`` folder for ``*/__plug_in__.py`` on every
    construction, and every operation here builds its own instance. Hermes ships no ruamel plug-in, so
    the scan finds nothing; but it is ~30 filesystem calls that each release the GIL, and a caller that
    loads YAML while another thread is busy (startup: plugin discovery, the banner prefetch) waits a
    switch interval to get it back each time. Measured on Windows: 0.4 ms per instance when idle, 145 ms
    with one busy thread.
    """

    def official_plug_ins(self) -> list[str]:
        return []


class _Yaml11Resolver(VersionedResolver):
    # Quote strings like "off" without adding a %YAML directive to every config/snippet.
    @property
    def processing_version(self) -> tuple[int, int]:
        return (1, 1)


# Loader attributes that form the self-referencing graph ``YAML.load`` leaves behind (see
# ``_release_loader``): the composer/parser/constructor/resolver aliases are the loader itself, the rest
# are its per-document state. The attributes are deleted, not set to None, so the lazy properties that
# rebuild them still work if a caller keeps the instance. Only names a loader declares are touched.
_LOADER_GRAPH_ATTRS = (
    "_parser", "_composer", "_constructor", "_resolver",  # C parser: aliases of the loader itself
    "loader", "loadumper",                                # pure parser: the same aliases by their public names
    "_reader", "_scanner", "_stream",                     # the stream the loader still shows
    "constructed_objects", "recursive_objects", "state_generators",  # per-document construction state
    "resolver_exact_paths", "resolver_prefix_paths",
)
# The loader is also parked on the ``YAML`` instance itself; delete those too.
_YAML_LOADER_ATTRS = ("_scanner", "_stream", "_reader", "_parser", "_composer", "_constructor", "_resolver")


def _release_loader(yaml: YAML) -> None:
    """Unlink the loader graph ``YAML.load`` leaves behind so refcounting frees it with the call.

    Ruamel parks the loader on ``yaml._scanner`` and gives the loader self-references
    (``loader._parser = loader._composer = loader``, with the constructor and resolver pointing back at it
    too), so no reference count ever reaches zero: the loader, the parsed document text and its libyaml
    buffers all survive until a gen-2 cyclic collection. A process that re-reads configs — the gateway's
    change watcher does ~590 reads/min across served homes — therefore accumulates them (#159451).
    Nothing reads the loader once ``load`` returns (the result is plain dicts/lists), and deleting rather
    than clearing the attributes keeps a reused instance working: the properties rebuild on next access.
    """
    loader = getattr(yaml, "_scanner", None)
    if loader is not None:
        for attr in _LOADER_GRAPH_ATTRS:
            with suppress(AttributeError):  # slots class without that attribute
                delattr(loader, attr)
    for attr in _YAML_LOADER_ATTRS:
        with suppress(AttributeError):
            delattr(yaml, attr)


def _load(document: str | bytes, *, pure: bool) -> Any:
    yaml = YAML(typ="safe", pure=pure)
    yaml.version = (1, 1)
    try:
        return yaml.load(document)
    finally:
        _release_loader(yaml)


def text_load(stream: str | bytes | IO[str] | IO[bytes]) -> Any:
    """Read YAML keeping every scalar as the text it was written as (the base schema): ``1.10`` stays
    ``"1.10"`` where :func:`safe_load` reads the float ``1.1``. For values whose spelling is the meaning,
    such as a manifest's ``version``."""
    document = stream if isinstance(stream, (str, bytes)) else stream.read()
    yaml = YAML(typ="base", pure=True)
    try:
        return yaml.load(document)
    finally:
        _release_loader(yaml)


def safe_load(stream: str | bytes | IO[str] | IO[bytes]) -> Any:
    """Read standard YAML data; existing configs use YAML 1.1 booleans.

    The pure parser defines what parses: Windows ARM64 has no C extension, and libyaml rejects
    documents the pure parser accepts (``[{url: http://h}]``), so a C rejection is re-read pure.
    """
    document = stream if isinstance(stream, (str, bytes)) else stream.read()
    try:
        return _load(document, pure=False)
    except YAMLError:
        return _load(document, pure=True)


@overload
def safe_dump(
    data: Any, stream: None = None, *, default_flow_style: bool = False,
    sort_keys: bool = True, allow_unicode: bool = True, width: int = 80,
) -> str: ...


@overload
def safe_dump(
    data: Any, stream: IO[str], *, default_flow_style: bool = False,
    sort_keys: bool = True, allow_unicode: bool = True, width: int = 80,
) -> None: ...


def safe_dump(
    data: Any,
    stream: IO[str] | None = None,
    *,
    default_flow_style: bool = False,
    sort_keys: bool = True,
    allow_unicode: bool = True,
    width: int = 80,
) -> str | None:
    """Write standard YAML data with readable Unicode and indented block lists."""
    # The C emitter ignores sequence offsets and escapes astral Unicode.
    yaml = YAML(typ="safe", pure=True)
    yaml.Resolver = _Yaml11Resolver
    yaml.default_flow_style = default_flow_style
    yaml.allow_unicode = allow_unicode
    yaml.width = width
    yaml.sort_base_mapping_type_on_output = sort_keys
    yaml.indent(mapping=2, sequence=4, offset=2)
    yaml.representer.add_multi_representer(dict, lambda dumper, d: dumper.represent_dict(dict(d)))
    if stream is not None:
        yaml.dump(data, stream)
        return None
    output = StringIO()
    yaml.dump(data, output)
    return output.getvalue()


# ruamel's emitter can change a double-quoted value when it folds a long line right after an
# escaped backslash (``D:\\Cent…`` → ``D:\\`` + bare newline): the fold reloads as a literal space
# and a no-op save mutates the stored value (#119844). Config writes must be value-preserving, so
# every round-trip emitter in the tree keeps scalars on one line instead of folding (``None``
# does NOT disable folding on 0.18.x; only a large width does).
ROUNDTRIP_YAML_WIDTH = 2**31 - 1


class _RoundTripEmitter(RoundTripEmitter):
    """A comment that opens a block list (``key:  # note``, or a comment or blank line above the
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
    from ruamel.yaml.comments import CommentedMap, CommentedSeq
    from ruamel.yaml.error import CommentMark
    from ruamel.yaml.tokens import CommentToken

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
            value.fa.set_flow_style()  # an emptied block node is otherwise written on a line of its own
            if value.ca.comment:
                value.ca.comment[1] = None  # the same lines, shared with the emptied node
        if slots[2] is None:
            slots[2] = CommentToken("\n" + above, CommentMark(0), None)
        else:
            own, _, after = slots[2].value.partition("\n")
            slots[2].value = own + "\n" + above + after


class _RoundTripYAML(YAML):
    def dump(self, data: Any, stream: Any = None, **kw: Any) -> Any:
        _move_comments_above_empty_values(data)
        return super().dump(data, stream, **kw)


def roundtrip_yaml() -> YAML:
    """Create a fresh comment/quote-preserving editor for user-authored YAML."""
    yaml = _RoundTripYAML(typ="rt")
    yaml.Emitter = _RoundTripEmitter
    yaml.width = ROUNDTRIP_YAML_WIDTH
    yaml.Resolver = _Yaml11Resolver
    yaml.preserve_quotes = True
    yaml.allow_unicode = True
    yaml.default_flow_style = False
    yaml.indent(mapping=2, sequence=4, offset=2)
    return yaml
