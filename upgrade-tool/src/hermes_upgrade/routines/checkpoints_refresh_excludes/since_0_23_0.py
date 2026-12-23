"""Rewrite the initialized store's ``info/exclude`` when it differs from the release's list.

Span 0.23.0..1.0.2: ``_init_store`` refreshes the excludes of a store that already has ``HEAD``
(v0.23.0:tools/checkpoint_manager.py:608-610,662-673; v1.0.2:agent/checkpoints/manager.py:597-599,
651-662; same list). A store without ``HEAD`` is initialized by Git, never here. The release writes
the file IN PLACE (``write_text``), so its own write authority decides and the tool writes it in place
too (``HomeView.write_in_place``, owner ruling DP9 = A, 2026-12-17): a read-only directory does not
stop it and every hard link sees the new bytes. A new file is created as the release creates it. A file that
is not UTF-8 makes ``read_text`` raise out of the store open (reported, nothing written); a dangling
link is written through only inside the home (as the Achievements destination, ruling C3).
"""

from hermes_upgrade.passes.checkpoint_open_memory import EXCLUDE, EXCLUDES, STORE, State, Work, through

ROUTINE = "checkpoints-refresh-excludes"
SINCE = "0.23.0"

# Copied from hermes-agent v0.23.0 tools/checkpoint_manager.py:98-163; changes: a tuple.
# Identical at v1.0.2:agent/checkpoints/manager.py:95-160.
DEFAULT_EXCLUDES = (
    # Dependency / build output
    "node_modules/",
    "dist/",
    "build/",
    "target/",
    "out/",
    ".next/",
    ".nuxt/",
    # Caches
    "__pycache__/",
    "*.pyc",
    "*.pyo",
    ".cache/",
    ".pytest_cache/",
    ".mypy_cache/",
    ".ruff_cache/",
    "coverage/",
    ".coverage",
    # Virtualenvs
    ".venv/",
    "venv/",
    "env/",
    # VCS
    ".git/",
    ".hg/",
    ".svn/",
    # Worktrees (Hermes convention — don't recursively snapshot siblings)
    ".worktrees/",
    # Native / compiled binaries
    "*.so",
    "*.dylib",
    "*.dll",
    "*.o",
    "*.a",
    "*.jar",
    "*.class",
    "*.exe",
    "*.obj",
    # Media / large binaries
    "*.mp4",
    "*.mov",
    "*.mkv",
    "*.webm",
    "*.zip",
    "*.tar",
    "*.tar.gz",
    "*.tgz",
    "*.7z",
    "*.rar",
    "*.iso",
    # Secrets
    ".env",
    ".env.*",
    ".env.local",
    ".env.*.local",
    # OS junk
    ".DS_Store",
    "Thumbs.db",
    # Logs
    "*.log",
    # Hermes browser profiles (CDP / agent-browser user-data dirs): locked SQLite files and
    # hundreds of MB of cache that are never project state.
    "chrome_cdp_profile/",
    "agent-browser-chrome-*/",
)
TEXT = "\n".join(DEFAULT_EXCLUDES) + "\n"


# The original access (``permits``) decides, not mode bits.
# Copied from hermes-agent v0.23.0 tools/checkpoint_manager.py:662-673; changes: decision only.
def _target(work: Work) -> tuple[str, str] | None:
    """None when the release writes nothing; ("write", rel) to rewrite or create rel; ("report", text)
    where the release would write but the tool cannot reproduce it; ("stop", text) where it raises."""
    home = work.home
    if not work.enabled or not home.exists(f"{STORE}/HEAD"):
        return None
    if home.is_file(EXCLUDE):
        try:
            # read_text: utf-8-sig with universal newlines. A decode error is a ValueError the
            # release does not catch: the store open fails and nothing is written.
            raw = home.read_bytes(EXCLUDE).decode("utf-8-sig")
        except OSError:
            return None
        except UnicodeDecodeError:
            return "stop", f"{EXCLUDE} is not UTF-8 text; the checkpoint store does not open. Left as it is."
        if raw.replace("\r\n", "\n").replace("\r", "\n") == TEXT:
            return None
        if home.permits("write", EXCLUDE) is not True:
            return None  # write_text raises OSError (read-only, denied), caught
        return "write", EXCLUDE  # in place (owner ruling DP9 = A): the directory's access is not needed
    info_dir = home.info(f"{STORE}/info")
    if info_dir is not None and info_dir.kind != "dir":
        return None  # mkdir(exist_ok=True) raises FileExistsError, caught
    if info_dir is None and home.permits("create", f"{STORE}/info") is not True:
        return None  # mkdir raises, caught
    entry = home.info(EXCLUDE, follow_symlinks=False)
    if entry is None:
        return ("write", EXCLUDE) if home.permits("create", EXCLUDE) is True else None
    if entry.kind != "symlink" or home.info(EXCLUDE) is not None:
        return None  # a directory or another entry: the write fails, caught
    target = through(home, EXCLUDE)
    if target is None:
        return "report", f"{EXCLUDE} is a dangling link leading out of the home; left as it is."
    parent = home.info(target.rsplit("/", 1)[0] if "/" in target else "")
    if home.info(target, follow_symlinks=False) is not None or parent is None or parent.kind != "dir":
        return None  # write_text through the link fails: caught
    return ("write", target) if home.permits("create", target) is True else None


# Original: probe of the tagged decision.
def pending(work: Work, state: State) -> bool:
    return _target(work) is not None


# The overlay writes; a new file gets the process's creation mode, a rewritten one keeps its inode and
# mode (write_text truncates it in place).
# Copied from hermes-agent v0.23.0 tools/checkpoint_manager.py:662-673; changes: overlay writes.
def run(work: Work, state: State) -> None:
    target = _target(work)
    if target is None:
        return
    kind, value = target
    if kind == "stop":
        state.stop(EXCLUDES, value)
    if kind == "report":
        state.hold(EXCLUDES, value)
        return
    home, machine = work.home, state.machine
    data = TEXT.replace("\n", machine.platform.newline).encode()
    if home.is_file(value):
        home.write_in_place(value, data)  # write_text truncates the existing inode: hard links follow
        return
    home.mkdir(f"{STORE}/info", mode=machine.created_mode(0o777), exist_ok=True)
    home.write_bytes(value, data)
    home.chmod(value, machine.created_mode())
