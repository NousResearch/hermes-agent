"""One logical YAML save. Pass original bytes even when also passing the parsed mapping."""

import re
from contextlib import suppress
from io import StringIO

import yaml
from ruamel.yaml import YAML, YAMLError
from ruamel.yaml.comments import CommentedMap, CommentedSeq
from ruamel.yaml.resolver import VersionedResolver

from . import Image, Platform, Stream, atomic_mode, since
from . import _nodes as nodes
from ._projection import canonical, help_text, merged, project

__all__ = [
    "backup",
    "load",
    "load_profile",
    "merged",
    "profile",
    "reader_settings",
    "save",
    "stale_backups",
    "sweep_backups",
    "update",
]


def reader_settings(target: str) -> dict:
    """Keywords for yamlio; use load() here for the release's actual semantic parser."""
    if since(target, "0.21.6"):
        return {"reader": "ruamel-1.1", "duplicates": "reject"}
    return {"reader": "pyyaml-1.1", "duplicates": "last-wins"}


# Copied from hermes-agent v1.0.2 hermes_yaml.py:61-80; changes: no loader cache cleanup.
def _safe(text):
    def parse(pure):
        parser = YAML(typ="safe", pure=pure)
        parser.version = (1, 1)
        return parser.load(text)

    try:
        return parse(False)
    except YAMLError:
        return parse(True)


def load(target: str, original: bytes) -> dict:
    if reader_settings(target)["reader"] == "pyyaml-1.1":
        # Only safe constructors, with the C accelerator where available as in v2026.9.24 utils.py:607-615.
        value = yaml.load(original.decode(), Loader=getattr(yaml, "CSafeLoader", None) or yaml.SafeLoader)
    else:
        value = _safe(original.decode("utf-8-sig"))
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("config root is not a mapping")
    return value


# Copied from hermes-agent v2026.8.3 utils.py:287-354; changes: return text, no temp file.
class _IndentDumper(yaml.SafeDumper):
    def increase_indent(self, flow=False, indentless=False):
        return super().increase_indent(flow, False)


def _plain(data):
    return yaml.dump(
        data, Dumper=_IndentDumper, default_flow_style=False, sort_keys=False, allow_unicode=True
    )


# Copied from hermes-agent v2026.9.24 hermes_cli/profiles.py:575-584; changes: parse bytes, no I/O.
def load_profile(target: str, original: bytes) -> dict | None:
    if target != "0.21.5":
        raise ValueError("setup role migration only runs at 0.21.5")
    try:
        data = yaml.safe_load(original.decode()) or {}
    except ValueError, yaml.YAMLError:
        return None
    return data if isinstance(data, dict) else None


def profile(target: str, data: dict, *, platform: Platform, old=None, umask=0o022) -> Image:
    """0.21.5 setup profile metadata, after role assignment."""
    if target != "0.21.5":
        raise ValueError("setup role migration only runs at 0.21.5")
    return Stream.YAML.image(
        platform, _plain(data), atomic_mode(target, old, preserve=True, umask=umask, platform=platform)
    )


class _Resolver(VersionedResolver):
    @property
    def processing_version(self):
        return (1, 1)


# Copied from hermes-agent v2026.9.24 utils.py:442-458; changes: also support later resolvers and emitter.
def _editor(target):
    rt = YAML(typ="rt")
    rt.width = 2**31 - 1
    rt.preserve_quotes = True
    rt.allow_unicode = True
    rt.default_flow_style = False
    rt.indent(mapping=2, sequence=4, offset=2)
    if since(target, "0.21.6"):
        rt.Resolver = _Resolver
    else:
        rt.allow_duplicate_keys = True
    if since(target, "1.0.0"):
        rt.Emitter = nodes._RoundTripEmitter
    return rt


# Copied from hermes-agent v1.0.2 utils/files.py:838-876; changes: also dispatch bridge and pre-1.0.
def _merge(dst, src, modern):
    def put(container, key, value):
        if modern:
            nodes._rt_assign(container, key, nodes._rt_value(value))
        else:
            container[key] = nodes._rt_value(value)

    def item(container, key, value):
        current = container[key]
        recurse = not modern or (value and current)
        if recurse and isinstance(value, dict) and isinstance(current, CommentedMap):
            _merge(current, value, modern)
        elif recurse and isinstance(value, list) and isinstance(current, CommentedSeq):
            tail = (
                nodes._take_following(current, len(current) - 1)
                if modern and len(current) != len(value)
                else ""
            )
            for i, v in enumerate(value):
                if i < len(current):
                    item(current, i, v)
                else:
                    current.append(nodes._rt_value(v))
            del current[len(value) :]
            if tail:
                nodes._give_following(current, len(value) - 1, tail)
        elif current != value or isinstance(current, bool) != isinstance(value, bool):
            put(container, key, value)

    for key, value in src.items():
        if key in dst:
            item(dst, key, value)
        else:
            put(dst, key, value)
    for key in list(dst):
        if key not in src:
            if modern:
                nodes._rt_remove(dst, key)
            else:
                del dst[key]


# Copied from hermes-agent v1.0.2 utils/files.py:688-713; changes: refuse via ValueError, no file access.
def _dump(target, rt, tree, suffix=""):
    modern = since(target, "1.0.0")
    if modern:
        nodes._move_comments_above_empty_values(tree)
    stream = StringIO()
    rt.dump(tree, stream)
    text = stream.getvalue() + suffix
    if modern:
        with suppress(YAMLError):
            if nodes._same_yaml_data(_safe(text) or {}, tree):
                return text
        if not nodes._same_yaml_data(_editor(target).load(text) or {}, tree):
            raise ValueError("rewritten YAML reads back as different values")
    return text


def _mode(target, old, raw, secure, umask, *, platform: Platform):
    mode = atomic_mode(target, old, preserve=True, umask=umask, platform=platform)
    if mode is None or not secure:
        return mode
    if not raw:
        return 0o600
    return mode & ~0o007 if since(target, "0.23.2") else mode


def save(
    target: str,
    data: dict,
    original: bytes = b"",
    *,
    platform: Platform,
    old: int | None = None,
    raw=False,
    secure=True,
    umask=0o022,
    managed=(),
    preserve=(),
    loaded=None,
    env=None,
) -> Image:
    """Full migration save or deliberate raw replacement. `loaded` is the last expanded snapshot.

    Pass managed dotted paths, extra preserved path tuples and scoped environment if applicable.
    Caller owns stamp advancement, omission policy and backup rotation.
    """
    previous = load(target, original)
    siblings = ()
    if not raw:
        data = project(
            target, data, previous, managed=managed, preserve=preserve, loaded=loaded, env=env or {}
        )
        if since(target, "1.0.1") and len(original) >= 1024:
            before = canonical(target, previous)
            lost = before.keys() - data.keys()
            if lost and (lost & {"model", "plugins", "delegation"} or len(lost) * 2 >= len(before)):
                if old is None and platform.posix_modes:
                    raise ValueError("pre-shrink backup requires original mode")
                copy = backup(target, original, old, reason="pre-shrink", secure=secure, platform=platform)
                if copy is not None:
                    siblings = (copy,)
    suffix = "" if raw else help_text(target, data)
    if not since(target, "0.21.5"):
        result = _plain(data) + suffix
    else:
        text = StringIO(original.decode(), newline=None).read()
        rt = _editor(target)
        tree = rt.load(text)
        if not isinstance(tree, CommentedMap):
            tree = CommentedMap(tree or {})
        _merge(tree, data, since(target, "1.0.0"))
        result = _dump(target, rt, tree, "" if text.strip() else suffix)
    return Stream.YAML.image(
        platform, result, _mode(target, old, raw, secure, umask, platform=platform), siblings=siblings
    )


# Copied from hermes-agent v1.0.2 utils/files.py:748-781; changes: inline path parsing and earlier variant.
# Copied from hermes-agent v1.0.2 hermes_cli/config.py:632-675; changes: regex split, inline longest match.
def update(
    target: str, original: bytes, path: str, value, *, platform: Platform, old: int | None, secure=True
) -> Image | None:
    """Single dotted edit, None deletes. Not equivalent to a full mapping merge."""
    if not since(target, "0.22.6"):
        raise ValueError("requires dotted file backend")
    modern = since(target, "1.0.0")
    rt = _editor(target)
    tree = rt.load(StringIO(original.decode(), newline=None).read())
    if not isinstance(tree, CommentedMap):
        tree = CommentedMap(tree or {})
    current = tree
    parent = parent_key = None
    moved = ""
    parts = [s.replace(r"\.", ".") for s in re.split(r"(?<!\\)\.", path)]
    while parts:
        n = next((i for i in range(len(parts), 0, -1) if ".".join(parts[:i]) in current), 1)
        key = ".".join(parts[:n])
        parts = parts[n:]
        if not parts:
            if not modern:
                if value is None:
                    current.pop(key, None)
                else:
                    current[key] = value
            elif value is None:
                rest = nodes._rt_remove(current, key) if key in current else ""
                if not current and parent is not None:
                    nodes._rt_assign(parent, parent_key, CommentedMap())
                    nodes._give_following(parent, parent_key, rest)
            else:
                nodes._rt_assign(current, key, value)
                nodes._give_following(current, key, moved)
            break
        child = current.get(key)
        if not isinstance(child, CommentedMap) or (modern and not child):
            if value is None:
                return None
            if modern and current:
                moved += nodes._take_following(current, key if key in current else next(reversed(current)))
            child = current[key] = CommentedMap()
        parent, parent_key = current, key
        current = child
    return Stream.YAML.image(
        platform, _dump(target, rt, tree), _mode(target, old, True, secure, 0o022, platform=platform)
    )


# Copied from hermes-agent v0.23.2 hermes_cli/config_backups.py:59-66; changes: project regular files only.
# Copied from hermes-agent v0.23.2 hermes_cli/config_backups.py:111-119; changes: return the resulting tree.
def sweep_backups(
    target: str, files: dict[str, Image], *, platform: Platform, secure=True
) -> dict[str, Image]:
    """Before deduplication, move loose copies and harden existing backups (even across reasons).

    Supply home-relative regular files only, never links. Call at a backup attempt, not every save.
    """
    result = {name: Stream.COPY.image(platform, image.data, image.mode) for name, image in files.items()}
    if not since(target, "0.21.2"):
        return result
    harden = platform.posix_modes and secure and since(target, "0.23.2")
    for name in files:
        if re.fullmatch(r"config\.yaml\.(?:bak\.[0-9][^/]*|corrupt\.[^/]*\.bak|bak-pre-migrate-[^/]*)", name):
            image = result.pop(name)
            result["backups/config/" + name] = Image(image.data, 0o600) if harden else image
    if harden:
        for name, image in result.items():
            if image.mode is not None and re.fullmatch(r"backups/config/config\.yaml\.[^/]*", name):
                result[name] = Image(image.data, image.mode & ~0o007)
    return result


def backup(
    target: str,
    original: bytes,
    old: int | None,
    *,
    platform: Platform,
    reason="good",
    stamp="{local_timestamp}",
    secure=True,
    newest: bytes | None = None,
    occupied=False,
    corrupt_sizes=(),
) -> tuple[str, Image] | None:
    """Describe one copy; supply all prior loose corruption sizes before 0.21.2, newest bytes later."""
    if not original or occupied:
        return None
    if not since(target, "0.21.2"):
        if (
            reason != "corrupt"
            or len(original) in corrupt_sizes
            or (newest is not None and len(original) == len(newest))
        ):
            return None
        return f"config.yaml.corrupt.{stamp}.bak", Stream.COPY.image(platform, original, old)
    if newest == original or (reason == "good" and not since(target, "0.21.3")):
        return None
    mode = 0o600 if secure and since(target, "0.23.2") else old
    return f"backups/config/config.yaml.{reason}.{stamp}", Stream.COPY.image(platform, original, mode)


# Copied from hermes-agent v1.0.2 hermes_cli/config_backups.py:97-110; changes: return names, gate rescue.
def stale_backups(
    target: str, created: tuple[str, Image], existing: dict[str, Image], *, reason="good"
) -> list[str]:
    """After a successful copy: pass only prior regular backups for this reason, keyed by path."""
    if not since(target, "0.21.2"):
        return []
    recent = [created, *sorted(existing.items(), reverse=True)]
    stale = dict(recent[5:])
    if reason == "good" and since(target, "1.0.1") and stale:
        threshold = max(1024, 2 * max(len(image.data) for _, image in recent[:5]))
        largest = max(stale, key=lambda name: (len(stale[name].data), name))
        if len(stale[largest].data) >= threshold:
            del stale[largest]
    return list(stale)
