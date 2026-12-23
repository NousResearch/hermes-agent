"""Seed or replace a stock SOUL.md as the end of the release's home walk does.

The decision is taken on the overlay after home-ensure: the release seeds SOUL.md only when its
walk reached the end (home_ensure_memory.walk), with the umask of that walk (0o007 when managed).
"""

from dataclasses import dataclass

from hermes_upgrade.engine.api import EntryInfo, HomeView
from hermes_upgrade.lib.writers import Image, text
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.home_ensure_memory import chmod_skipped, profile_live, walk

PATH = "SOUL.md"


@dataclass(frozen=True, slots=True)
class Memory:
    """Nothing is kept between opens; the stored file is the only input."""


type State = PassState[Memory]


@dataclass(frozen=True, slots=True)
class Unwritable:
    """A link at SOUL.md that does not resolve to a file (dangling or cyclic)."""

    reason: str


# Copied from hermes-agent v2026.8.3 hermes_cli/config.py:840-857 (0.20.0-0.21.3), v2026.9.21
# hermes_cli/config.py:577-608 (0.21.4-0.21.5: an unwritable link is replaced) and v0.21.6
# hermes_cli/config.py:531-562 (0.21.6-1.0.2: the read is utf-8-sig), with `_secure_file` from
# v2026.8.3 hermes_cli/config.py:822-837 and v2026.9.21 :565-574; changes: returns the image to
# stage (or None for no write) instead of writing; the text rules and literals live in
# lib.writers.text (soul, upgrade_soul); a link that cannot be written through is reported, not
# replaced (see Unwritable).
def decide(state: State) -> Image | Unwritable | None:
    home, target, machine = state.home, state.target, state.machine
    if not profile_live(state.ctx, home, target):
        return None
    w = walk(state.ctx.root, home, target, machine)
    if not w.reaches_soul:
        return None
    secure = not (w.managed or chmod_skipped(target, machine))
    umask = 0o007 if w.managed else machine.umask
    seen = _resolved(home)
    if seen is not None:
        if seen.kind != "file":
            return None  # read_text raises IsADirectoryError (OSError): return
        try:
            data = home.read_bytes(PATH)
        except OSError:
            return None
        return text.upgrade_soul(target, data, platform=machine.platform, old=seen.mode, secure=secure)
    link = home.info(PATH, follow_symlinks=False)
    if link is not None:
        return Unwritable(f"SOUL.md is a link that does not resolve ({link.link_target!r})")
    return text.soul(target, platform=machine.platform, secure=secure, old=None, umask=umask)


def _resolved(home: HomeView) -> EntryInfo | None:
    """What SOUL.md resolves to; None when nothing (missing, dangling, or a link loop: the
    release's exists() is False on ELOOP and its write through the link fails, v2026.9.21
    hermes_cli/config.py:589-608), never an error that rolls the migration back."""
    try:
        return home.info(PATH)
    except ValueError:
        return None


# Original: stage the decided image through the overlay (a working link is written through).
def write(state: State, image: Image) -> None:
    state.home.write_bytes(PATH, image.data)
    if image.mode is not None:
        state.home.chmod(PATH, image.mode)
