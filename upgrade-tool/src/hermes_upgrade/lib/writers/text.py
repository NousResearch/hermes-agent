"""Text families. A literal seed is distinct from an edit of an existing document."""

import re
from io import StringIO

from ..release_data import literal
from . import Image, Platform, Stream, atomic_mode, direct_mode, since


def _read(target, original):
    codec = "utf-8-sig" if since(target, "0.21.6") else "utf-8"
    return StringIO(original.decode(codec), newline=None).read()


def soul(target: str, *, platform: Platform, secure=True, old=None, umask=0o022) -> Image:
    return Stream.SOUL.image(
        platform,
        literal(target, "DEFAULT_SOUL_MD"),
        0o600 if secure else direct_mode(old, umask, platform=platform),
    )


# Copied from hermes-agent v1.0.2 hermes_cli/default_soul.py:33-72; changes: select legacy literals by era.
def upgrade_soul(
    target: str, original: bytes, *, platform: Platform, old: int | None, secure=True
) -> Image | None:
    try:
        text = _read(target, original).lstrip("\ufeff").strip()
    except UnicodeDecodeError:
        return None
    eligible = literal(target, "_LEGACY_TEMPLATE_SOULS")
    if since(target, "0.21.0"):
        eligible.extend(
            (literal("0.20.0", "DEFAULT_SOUL_MD"), literal(target, "DEFAULT_SOUL_MD").replace("—", "--"))
        )
    return (
        soul(target, old=old, secure=secure, platform=platform)
        if text in {s.strip() for s in eligible}
        else None
    )


# Copied from hermes-agent v1.0.2 bots/roster_probe.py:33-40; changes: return None for no write.
def remove_protocol(target: str, original: bytes, *, platform: Platform, old: int | None) -> Image | None:
    text = _read(target, original)
    if "## Messaging other agents" not in text:
        return None
    clean = re.sub(r"\n*## Messaging other agents[ \t]*\n.*?(?=\n## |\Z)", "\n", text, flags=re.DOTALL)
    return Stream.SOUL.image(platform, clean.strip() + "\n", old)


def achievement(target: str, original: bytes, *, platform: Platform, umask=0o022) -> Image:
    return Stream.TEXT.image(platform, _read(target, original), direct_mode(None, umask, platform=platform))


def install_id(target: str, uuid_hex: str, *, platform: Platform) -> Image:
    """Caller mints the opaque physical installation ID only when absent."""
    return Stream.TEXT.image(platform, uuid_hex + "\n", 0o600)


def multiplex_marker(target: str, *, platform: Platform, old=None, umask=0o022) -> Image:
    return Stream.TEXT.image(
        platform, literal(target, "RETIRED_OPT_OUT_REASON") + "\n", direct_mode(old, umask, platform=platform)
    )


def outcome_marker(target: str, outcome: str, *, platform: Platform, old=None, umask=0o022) -> Image:
    return Stream.TEXT.image(platform, outcome, direct_mode(old, umask, platform=platform))


def checkpoint_exclude(target: str, *, platform: Platform, old=None, umask=0o022) -> Image:
    return Stream.TEXT.image(
        platform,
        "\n".join(literal(target, "DEFAULT_EXCLUDES")) + "\n",
        direct_mode(old, umask, platform=platform),
    )


# Copied from hermes-agent v1.0.2 tools/skills_sync.py:116-131; changes: receive bytes, raise read errors.
def read_manifest(target: str, original: bytes) -> dict[str, str]:
    result = {}
    for line in _read(target, original).splitlines():
        if line.strip():
            name, _, digest = line.strip().partition(":")
            result[name.strip()] = digest.strip()
    return result


def manifest(target: str, entries: dict[str, str], *, platform: Platform, old=None, umask=0o022) -> Image:
    content = "".join(f"{name}:{digest}\n" for name, digest in sorted(entries.items()))
    if not content and not since(target, "0.21.1"):
        content = "\n"
    return Stream.TEXT.image(
        platform,
        content,
        atomic_mode(target, old, preserve=since(target, "0.20.5"), umask=umask, platform=platform),
    )
