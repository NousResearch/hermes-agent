"""Files the user's own git settings ignore, which a whole-folder rollback leaves alone.

The checkpoint store runs with the user's git config hidden, so rules kept in ``.git/info/exclude`` or
the global ``core.excludesFile`` do not reach it: such files are in the snapshots, and a rollback put
their old content back over the user's edits. The user's git is asked at rollback time, so snapshots
taken before a rule existed are covered too. The snapshots keep the files: one can still be restored
by name.
"""

import os
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

from hermes_cli._subprocess_compat import selected_git_env, windows_hide_flags
from hermes_platform.resolver.git import resolve_usable_git

_TIMEOUT_S = 30
_REPO_ENV = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_NAMESPACE", "GIT_ALTERNATE_OBJECT_DIRECTORIES")


def config_ignored(working_dir: str, paths: list[str]) -> set[str]:
    """The ``paths`` (relative to ``working_dir``) that ``info/exclude`` or ``core.excludesFile`` ignores.

    A file the project tracks is not ignored. ``.gitignore`` matches are left out: the store reads those
    files itself, and a rollback may be undoing a change to one. Empty outside a git repository, and when
    the enclosing one ignores ``working_dir`` itself: that says nothing about the files of the project in it.
    """
    from terminal_backends.local import build_subprocess_env

    env = selected_git_env(build_subprocess_env(scrub_secrets=False, inherit_profile_home=False))
    env = {key: value for key, value in env.items() if key not in _REPO_ENV}
    git = resolve_usable_git(env)
    if git is None or not paths:
        return set()
    try:
        # fsmonitor off: git would run the program a repository's own config names.
        out = subprocess.run(
            [git, "-c", "core.fsmonitor=false", "check-ignore", "-v", "-z", "--stdin"],
            input=b"\0".join(map(os.fsencode, [".", *paths])), capture_output=True, env=env, cwd=working_dir,
            timeout=_TIMEOUT_S, creationflags=windows_hide_flags(), check=False).stdout
    except (OSError, subprocess.TimeoutExpired):
        return set()
    fields = [os.fsdecode(field) for field in out.split(b"\0")]
    # Records are (source, line, pattern, path). A project .gitignore has a relative source; a global
    # excludes file may have that name too, but is named by its full path.
    found = {path for source, pattern, path in zip(fields[0::4], fields[2::4], fields[3::4])
             if not pattern.startswith("!")
             and (os.path.isabs(source) or os.path.basename(source) != ".gitignore")}
    return set() if "." in found else found


def checkout_tree(commit_hash: str, file_path: Optional[str], spec: str, tree_out: str, store: Path, abs_dir: str,
                  index_file: Path) -> tuple[bool, str]:
    """Check out *spec*: the files ``file_path`` named, else a whole folder (``.`` or ``:(literal)<folder>``)
    except what the user's git config ignores -> (ok, error)."""
    from agent.checkpoints import manager as cm

    # A checkpoint taken before the store was excluded holds a copy of it: never check
    # that out over the live store (it would rewind refs to the captured ones).
    args = ["--", spec, *cm._exclude_store_args(store.parent, abs_dir)[1:]]
    folder = spec.removeprefix(":(literal)") + "/"
    paths = [] if file_path else [
        rel for record in tree_out.split("\0") if (rel := record.partition("\t")[2]) and (spec == "." or rel.startswith(folder))]
    ignored = config_ignored(abs_dir, paths)
    if paths and ignored.issuperset(paths):
        return True, ""  # git refuses a checkout whose every path is excluded
    with tempfile.TemporaryDirectory(prefix="restore-select-", dir=store) as scratch:
        if ignored:  # in a file: too many for a command line
            kept = [*sorted(ignored), *cm._store_pathspecs(store.parent, abs_dir)]
            spec_file = Path(scratch) / "pathspec"
            spec_file.write_bytes(b"\0".join(map(os.fsencode, [spec, *(f":(exclude,top,literal){rel}" for rel in kept)])))
            args = [f"--pathspec-from-file={spec_file}", "--pathspec-file-nul"]
        ok, _stdout, err = cm._run_git(["checkout", commit_hash, *args], store, abs_dir,
                                       timeout=cm._GIT_TIMEOUT * 2, index_file=index_file)
    return ok, err
