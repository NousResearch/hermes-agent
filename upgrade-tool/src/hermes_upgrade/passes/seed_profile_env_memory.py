"""The update tail's sibling sweep: seed a missing named-profile `.env` (credentials.md dotenv-seed-profile).

Copied rules (data order spans):
- roster: sorted direct entries of `<root>/profiles` that are directories (links followed), match
  `^[a-z0-9][a-z0-9_-]{0,63}$` (re.match) and are not `default` (v2026.8.3 hermes_cli/profiles.py:37,
  1229-1278); from 0.21.0 not tombstoned (`profiles/.deleted/<name>` exists; v2026.8.31 :1419-1470);
  from 0.21.4 carrying an identity marker, a file or any link (v2026.9.21 hermes_cli/profiles.py:333-350,
  hermes_constants.py:279-288); 0.23.4 recasts the same filter as `named_profile_is_live`
  (v0.23.4 hermes_cli/profiles.py:485-508).
- content: through 0.22.5 `shutil.copy2` of the root `.env` when it is a file, else the placeholder
  header; from 0.22.6 always the header (v0.22.6 hermes_cli/profiles.py:1481-1498). Then chmod 0600.
- a profile whose `.env` exists (links followed) is skipped; OSError is printed and skipped.
"""

import re
from dataclasses import dataclass

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.lib.writers import Image, Platform, dotenv, since
from hermes_upgrade.passes.api import PassState

PATH = ".env"
# Copied from hermes-agent v2026.8.3 hermes_cli/profiles.py:37; unchanged at v1.0.2 hermes_constants.py:465.
PROFILE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
# Copied from hermes-agent v2026.9.21 hermes_constants.py:279; unchanged at v1.0.2 :463.
IDENTITY_MARKERS = ("config.yaml", ".env", "SOUL.md", "profile.yaml", "auth.json", "state.db")


@dataclass(frozen=True, slots=True)
class Memory:
    """Nothing is kept between opens."""


type State = PassState[Memory]


# Original: pathlib's exists()/is_file()/is_dir() return False on ELOOP; the engine reports a link
# loop (or another unresolvable path) as ValueError. Same answer (HI-12).
def _quiet(test, view: HomeView, rel: str) -> bool:
    try:
        return test(view, rel)
    except ValueError:
        return False


def _exists(view: HomeView, rel: str) -> bool:
    return _quiet(lambda v, r: v.exists(r) or v.is_dir(r), view, rel)


def resolves(view: HomeView, rel: str) -> bool:
    """Whether the engine can resolve ``rel`` (a link loop cannot be resolved)."""
    try:
        view.info(rel)
    except ValueError:
        return False
    return True


# Copied from hermes-agent v2026.9.21 hermes_constants.py:284-288; changes: read through the root view.
def _identity(root: HomeView, rel: str) -> bool:
    if _quiet(lambda v, r: v.is_file(r), root, rel):
        return True
    info = root.info(rel, follow_symlinks=False)
    return info is not None and info.kind == "symlink"


# Copied from hermes-agent v2026.9.21 hermes_cli/profiles.py:333-350 with hermes_constants.py:284-288,
# v2026.8.31 hermes_cli/profiles.py:1430-1436 and v2026.8.3 :1241-1246; changes: the roster is read
# through the root view; returns names in the release's sorted order.
def roster(root: HomeView, release: str) -> list[str]:
    if not root.is_dir("profiles"):
        return []
    names = []
    for rel in root.iterdir("profiles"):
        name = rel.rsplit("/", 1)[-1]
        if (not _quiet(lambda v, r: v.is_dir(r), root, rel) or name == "default"
                or not PROFILE_ID_RE.match(name)):
            continue
        if since(release, "0.21.0") and _exists(root, f"profiles/.deleted/{name}"):
            continue
        if since(release, "0.21.4") and not any(_identity(root, f"{rel}/{m}") for m in IDENTITY_MARKERS):
            continue
        names.append(name)
    return sorted(names)


def profile_view(ctx: StepContext, name: str) -> HomeView | None:
    return next((h for h in ctx.homes if h.profile == name), None)


def root_source(root: HomeView, release: str) -> bytes | None:
    """The root `.env` bytes the copy would read, None for the header; raises OSError as copy2 does.
    A root `.env` link loop is not a file to `Path.is_file()` (False on ELOOP): the header (HI-12)."""
    if since(release, "0.22.6") or not _quiet(lambda v, r: v.is_file(r), root, PATH):
        return None
    return root.read_bytes(PATH)


@dataclass(frozen=True, slots=True)
class Outcome:
    eligible: bool
    image: Image | None


def outcome(ctx: StepContext, name: str, release: str, platform: Platform) -> Outcome:
    root = ctx.root
    if name not in roster(root, release):
        return Outcome(False, None)
    try:
        source = root_source(root, release)
    except OSError:
        return Outcome(True, None)
    return Outcome(True, dotenv.profile(release, source, platform=platform))


def pending_names(ctx: StepContext, target: str, platform: Platform) -> list[str]:
    """Eligible profiles that lack `.env`: the target's own sweep (owner ruling F5=B)."""
    names = []
    for name in roster(ctx.root, target):
        view = profile_view(ctx, name)
        if view is None or view.id in ctx.held or _exists(view, PATH):
            continue
        # exists() follows links: a dangling link is eligible, but a special file is not. A link
        # loop is eligible too (exists() is False): the release's write then fails with ELOOP,
        # which the sweep prints and skips; the run reports it.
        if resolves(view, PATH) and view.info(PATH) is not None:
            continue
        names.append(name)
    return names
