"""The physical root's installation identity (home-layout.md install-create-id, install-publish-identity).

Trigger (a) under the owner's Desktop-start premise (Q6, 2026-12-16): the end state is what a user
gets who starts the Desktop app (local backend) after each upgrade.
- 0.20.4-0.20.6: Desktop spawns `serve` and its status bar polls `/api/status` as soon as it is
  mounted (v2026.8.18 apps/desktop/src/app/shell/hooks/use-status-snapshot.ts:18-52,82-94; the
  bar is visible unless the renderer's stored preference hides it, apps/desktop/src/store/
  statusbar-prefs.ts:4,9: stock renderer state assumed, a fact outside the home); the handler
  reads or mints the id (v2026.8.18 hermes_cli/web_server.py:3337-3378,3809-3816).
- 0.21.0-1.0.2: every local backend start runs the hosted-room supervisor, whose first cycle asks
  for the local authority id before it looks at any room (v2026.8.31
  tui_gateway/hosted_room_service.py:160-170 -> gateway/hosted_rooms.py:278-282 ->
  hermes_cli/install_identity.py:74-126; v1.0.2 gateway/hosted_rooms.py:158-161 through the
  gateway's web lifespan, hermes_cli/web_server_app.py:77-106).
The golden reference mints at 0.20.4 without a lock file and creates both files on a fresh 0.21.0
home, as below.

Inputs: root `install_id` and `.install_id.lock` (installation data); the validator (release
constant); a fresh UUID4, the umask and the platform's newline and modes (machine facts).
Readers of the result: every later release reads the same file (v1.0.2
hermes_cli/install_identity.py:50-86, utf-8-sig, valid ids are returned as they are).
"""

import re
from dataclasses import dataclass

from hermes_upgrade.engine.api import HomeView
from hermes_upgrade.lib.writers import since
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.machine import Machine

PATH = "install_id"
LOCK = ".install_id.lock"
# Copied from hermes-agent v2026.8.18 hermes_cli/web_server.py:3332; unchanged at v1.0.2
# hermes_cli/install_identity.py:17 (fullmatch from 0.21.0; the text is stripped first, so the
# 0.20.x `match` with `$` accepts the same strings).
INSTALL_ID_RE = re.compile(r"^[0-9a-f]{32}$")

VALID, MISSING, MALFORMED, UNAVAILABLE = "valid", "missing", "malformed", "unavailable"


@dataclass(frozen=True, slots=True)
class Memory:
    """Nothing is kept between opens."""


type State = PassState[Memory]


@dataclass(frozen=True, slots=True)
class Rule:
    """What one span of the tagged reader and publisher does."""

    encoding: str  # "utf-8" through 0.21.5, "utf-8-sig" from 0.21.6
    lock: bool  # the publication takes `.install_id.lock` (0.21.0+)
    lock_on_unavailable: bool  # the lock is taken before an unreadable id is rechecked (0.21.6+)
    forced_mode: bool  # atomic_write_text(mode=0o600) (0.21.3+), else mkstemp's 0o600 & ~umask
    writes_through_links: bool  # atomic_replace keeps a link (0.21.3+); os.replace replaces it


# Copied from hermes-agent v2026.8.18 hermes_cli/web_server.py:3337-3375 (0.20.4-0.20.6),
# v2026.8.31 hermes_cli/install_identity.py:74-126 (0.21.0), v2026.9.7 :55-108 (0.21.1-0.21.2),
# v2026.9.14 :55-84 (0.21.3), v2026.9.21 :55-85 (0.21.4-0.21.5), v0.21.6 :50-86 (0.21.6-1.0.2,
# unchanged at v1.0.2); changes: the rules as data, selected by target.
def rule(target: str) -> Rule:
    return Rule(
        encoding="utf-8-sig" if since(target, "0.21.6") else "utf-8",
        lock=since(target, "0.21.0"),
        lock_on_unavailable=since(target, "0.21.6"),
        forced_mode=since(target, "0.21.3"),
        writes_through_links=since(target, "0.21.3"),
    )


# Original: the engine reports a link loop (and any path it cannot resolve) as ValueError where the
# release's open() gets OSError (ELOOP): the same "unavailable" result (HI-06).
def _resolves(root: HomeView, rel: str) -> bool:
    try:
        root.info(rel)
    except ValueError:
        return False
    return True


# Copied from hermes-agent v2026.9.7 hermes_cli/install_identity.py:45-52 (`_read_existing`; the
# 0.20.4 and 0.21.0 readers branch the same way inline) and v0.21.6 :43-50 (utf-8-sig); changes:
# reads the overlay, returns the class and the normalized id, if valid; a link loop is the
# release's OSError (unavailable), the link is left as it is.
def _read(root: HomeView, r: Rule) -> tuple[str, str | None]:
    if not _resolves(root, PATH):
        return UNAVAILABLE, None
    try:
        info = root.info(PATH)
        if info is None:
            return MISSING, None  # also through a dangling link
        if info.kind != "file":
            return UNAVAILABLE, None
        text = root.read_bytes(PATH).decode(r.encoding).strip().lower()
    except FileNotFoundError:
        return MISSING, None
    except OSError, UnicodeDecodeError:
        return UNAVAILABLE, None
    return (VALID, text) if INSTALL_ID_RE.fullmatch(text) else (MALFORMED, None)


def read_existing(root: HomeView, r: Rule) -> str:
    return _read(root, r)[0]


# Original: the authority boundary for downstream consumers, never a mint request.
def current_id(root: HomeView, target: str) -> str | None:
    """Return only a valid id read from the root view. On None stop authority-dependent work."""
    return _read(root, rule(target))[1]


def _link(root: HomeView, rel: str) -> bool:
    info = root.info(rel, follow_symlinks=False)
    return info is not None and info.kind == "symlink"


@dataclass(frozen=True, slots=True)
class Plan:
    mint: bool = False
    lock: bytes | None = None  # bytes to stage for the lock file, None for no lock write
    report: str | None = None


def lock_work(root: HomeView, machine: Machine) -> tuple[bytes | None, str | None]:
    """The lock file's change, or why `os.open(O_RDWR | O_CREAT)` would fail."""
    if not _resolves(root, LOCK):
        return None, f"{LOCK} is a link that cannot be resolved (a loop)"
    info = root.info(LOCK)
    windows = not machine.platform.posix_modes
    if info is None:
        if _link(root, LOCK):
            return None, f"{LOCK} is a link that does not resolve"
        return (b"\0" if windows else b""), None
    if info.kind != "file":
        return None, f"{LOCK} is not a file"
    if windows and info.size == 0:
        return b"\0", None  # msvcrt needs one byte to lock (v2026.8.31 install_identity.py:33-35)
    return None, None


def decide(root: HomeView, target: str, machine: Machine) -> Plan:
    r = rule(target)
    found = read_existing(root, r)
    if found == VALID:
        return Plan()
    if found == UNAVAILABLE and not r.lock_on_unavailable:
        return Plan(report=f"{PATH} cannot be read; Hermes reports the identity as unavailable")
    lock = None
    if r.lock:
        lock, error = lock_work(root, machine)
        if error is not None:
            return Plan(report=f"{error}; Hermes cannot publish the installation identity")
    if found == UNAVAILABLE:
        return Plan(lock=lock, report=f"{PATH} cannot be read; Hermes reports the identity as unavailable")
    if r.writes_through_links and found == MISSING and _link(root, PATH):
        return Plan(lock=lock, report=f"{PATH} is a dangling link; installation identity unavailable")
    return Plan(mint=True, lock=lock)


def pending(root: HomeView, target: str, machine: Machine) -> bool:
    p = decide(root, target, machine)
    return p.mint or p.lock is not None or p.report is not None


def publish(state: State) -> None:
    root, target, machine = state.home, state.target, state.machine
    p = decide(root, target, machine)
    r = rule(target)
    if p.lock is not None:
        new = root.info(LOCK) is None
        root.write_bytes(LOCK, p.lock)
        if new and machine.platform.posix_modes:
            root.chmod(LOCK, machine.created_mode(0o600))  # os.open(..., 0o600) under the umask
    if p.mint:
        # os.replace targets the entry itself, unlike atomic_replace from 0.21.3.
        if not r.writes_through_links and _link(root, PATH):
            root.remove(PATH)
        text = machine.new_uuid_hex() + "\n"
        # Text mode translates the newline on Windows (v2026.8.18 web_server.py:3365; v1.0.2
        # utils/files.py:446 opens the temp file in text mode as well).
        root.write_bytes(PATH, text.replace("\n", machine.platform.newline).encode("utf-8"))
        if machine.platform.posix_modes:
            root.chmod(PATH, 0o600 if r.forced_mode else machine.created_mode(0o600))
        # The release rereads the committed id. Here the staged image is reread, and the flag has
        # the engine hash the published install_id after its rename and compare it with this
        # staged image's fingerprint before the operation is acknowledged (engine.txn.complete,
        # HI-06): a mismatch fails the commit, so no unverified identity is acknowledged.
        root.verify_published(PATH)
        if current_id(root, target) is None:
            state.stop("H22", "the minted installation identity did not read back")
    if p.report is not None:
        state.stop("H22", f"{p.report}.")
