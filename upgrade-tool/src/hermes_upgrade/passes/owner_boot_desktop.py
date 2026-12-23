"""The store a stock Desktop start stamps before 0.22.1 (ruling Q6, 2026-12-16).

The end state is that of a user who starts the Desktop app after each upgrade. The opening window
refreshes the session list (v2026.8.27:apps/desktop/src/app/contrib/hooks/use-background-sync.ts:601-608)
and every served sidebar page runs the owner backfill (v2026.8.27:apps/desktop/src/api/sessions.ts:45-52,
249-293; v0.22.2:same:72-78,354). The stock preload has ``connections.list``, which is registry topology
(v2026.8.27:apps/desktop/electron/preload.ts:180-181, src/store/connection-registry-state.ts:9-14); the
serving connection starts as null, the local primary (v2026.8.27:apps/desktop/src/api/client.ts:73,150-153,
src/lib/session-owner-stamp.ts:71-98). The request names no profile, so the primary backend stamps its OWN
store and no other (v2026.8.27:hermes_cli/web_routers/sessions.py:706-742).

Which home the primary serves: Electron's preference file lives outside the home, stock absent (PASS-BRIEF,
FACTS OUTSIDE THE HOME); the backend is then spawned without ``--profile`` and follows the root's
``active_profile`` (v2026.8.27:apps/desktop/electron/main.ts:12365-12368, hermes_cli/main.py:634-692;
v0.22.2:hermes_cli/main.py:614-676). From 0.21.1 the first start seeds that preference
(v2026.9.7:apps/desktop/electron/profile-migration.ts:181-310; v0.22.2:same:176-296): a valid
``active_profile`` name first (the same home), else a score of every profile's state.db by size and by age
at the moment of that start. That score is not stored data: with a named profile's store present and no
name in ``active_profile`` the home stays unresolved and nothing is written (S02).
"""

import re
from pathlib import PurePath

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes import launch

_PROFILE = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
# Copied from hermes-agent v2026.8.27 hermes_cli/profiles.py:254-256; changes: none (v0.22.2 :270 is equal).
_RESERVED = frozenset({"hermes", "default", "test", "tmp", "root", "sudo"})
_TARGETS = RELEASES[RELEASES.index("0.20.6"):RELEASES.index("0.22.1")]
# ECMA-262 WhiteSpace and LineTerminator. Python's own ``str.strip()`` set differs: it has U+0085 and
# U+001C..U+001F and lacks U+FEFF.
_ECMASCRIPT_SPACE = (
    "\t\n\v\f\r \u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
    "\u2028\u2029\u202f\u205f\u3000\ufeff"
)


# Original: ``String.prototype.trim``.
def ecmascript_trim(text: str) -> str:
    """``text`` without the leading and trailing characters JavaScript's ``trim()`` removes."""
    return text.strip(_ECMASCRIPT_SPACE)


# Original: the bytes of the root's ``active_profile``; None when absent or a reader cannot open it.
def _sticky(root: HomeView) -> bytes | None:
    info = root.info("active_profile")
    if info is None or info.kind != "file" or (info.mode is not None and not info.mode & 0o444):
        return None
    return root.read_bytes("active_profile")


# An absent, unreadable, undecodable, empty or ``default`` file leaves the root (v2026.8.27
# hermes_cli/main.py:650-657); any other name is folded, then refused with an error when invalid
# (hermes_cli/profiles.py normalize_profile_name, validate_profile_name). A leading byte-order mark is
# part of the name until 0.21.6 (v0.21.6:hermes_cli/main.py:618).
# Original: "" for the root, the profile name, or None when the start ends with an error.
def _cli_name(raw: bytes | None, target: str) -> str | None:
    marked = RELEASES.index(target) >= RELEASES.index("0.21.6")
    try:
        name = (raw or b"").decode("utf-8-sig" if marked else "utf-8").strip().lower()
    except UnicodeDecodeError:
        return ""
    if name in ("", "default"):
        return ""
    return name if _PROFILE.fullmatch(name) and name not in _RESERVED else None


# v2026.9.7:apps/desktop/electron/profile-migration.ts:77-102: decoded with replacement, trimmed as
# JavaScript does (a byte-order mark too), as spelled; ``default`` and an invalid name are no choice.
# Original: the name the first Desktop start pins, "" for none.
def _pinned(raw: bytes | None) -> str:
    name = ecmascript_trim((raw or b"").decode("utf-8", "replace"))
    return name if name != "default" and _PROFILE.fullmatch(name) else ""


# Original: the home of the stock primary backend at a target before 0.22.1; None when not established.
def desktop_home(ctx: StepContext) -> HomeView | None:
    """The one home whose store the Desktop start of ``ctx.target`` stamps, None when unresolved."""
    if ctx.target not in _TARGETS:
        return None
    raw = _sticky(ctx.root)
    named = [home for home in ctx.homes if not home.is_root]
    name: str | None = ""
    if RELEASES.index(ctx.target) >= RELEASES.index("0.21.1"):
        name = _pinned(raw)
        scored = (h for h in named if _PROFILE.fullmatch(h.profile or ""))
        if not name and any(h.store_exists("state.db") for h in scored):
            return None
    name = name or _cli_name(raw, ctx.target)
    if name is None or name in _RESERVED:
        return None
    if not name:
        return ctx.root
    # A missing, deleted (0.21.0) or identity-less (0.21.4) profile ends the start with an error
    # (v2026.8.27:hermes_cli/profiles.py:2531-2535; v2026.8.31 :2517-2521; v2026.9.24 :2370-2372).
    return next((h for h in named if h.profile == name
                 and launch._named_eligible(h, ctx.root, ctx.target) is True), None)


# ``custom`` (a home outside the profile tree) keeps the ``default`` fallback there.
# Copied from hermes-agent v2026.8.27 hermes_cli/web_server.py:12970-12987; changes: derived owner given.
def desktop_stamp(ctx: StepContext, home: HomeView, owner: str | None) -> str | None:
    """The ``profile_name`` this Desktop start writes into ``home``'s own store, None for no write."""
    try:
        serving = desktop_home(ctx)
    except (OSError, ValueError):  # evidence that cannot be read does not say which store it serves
        return None
    if serving is None or serving.id != home.id:
        return None
    if PurePath(home.location("state.db")).parent != PurePath(home.location("")):
        return None  # a store resolving elsewhere is not established as this home's own
    return owner or "default"
