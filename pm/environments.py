"""Dependency-environment layout: where a project's venv generations live, which one
is selected, and the interpreter inside any venv. Shared by PM and pre-import launchers.

Only stdlib and hermes_constants: environment selection must work before
any dependency from that environment has been imported.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import re
import shlex
from pathlib import Path

from hermes_constants import get_default_hermes_root, project_venv_dir


def install_key(project_root: Path) -> str:
    canonical = str(Path(project_root).resolve())
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _metadata_records(data: bytes | None) -> dict:
    if data is None:
        return {}
    try:
        records = json.loads(data)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Plugin install metadata changed while preparing the update; retry.") from exc
    if not isinstance(records, dict):
        raise ValueError("Plugin install metadata changed while preparing the update; retry.")
    return records


def _publication_pending(journal: Path) -> bool:
    """Whether *journal* may cover plugin code. An interrupted settings change leaves one that swapped none; it must
    not keep every plugin from loading until it is recovered. Anything unreadable or unknown counts as pending."""
    try:
        row = json.loads(journal.read_bytes())
    except FileNotFoundError:
        return journal.is_symlink()
    except (OSError, ValueError):
        return True
    return not (isinstance(row, dict) and "kind" not in row and ("config" in row or "configs" in row))


def published_plugin_records(home: Path) -> dict:
    """Read a profile's installation index for a reload, without taking the installer lock.

    A worker publishes the metadata before committing its journal. Defer on an outstanding
    publication or a concurrent replacement, including rollback between the read and the
    journal check. The reader must recheck after staging its candidate.
    """
    # A launcher-provided interpreter neither publishes nor recovers this install.
    # Its sandbox may not inspect the journal, so keep ordinary plugin discovery.
    if named_install_state_dir() is not None:
        return {}

    from pm import paths
    from pm.filesystem import read_bytes_or_none

    metadata = home / "plugins" / ".install-metadata.json"
    state = get_default_hermes_root(home=home) / "installs" / install_key(paths.repo_root())
    try:
        data = read_bytes_or_none(metadata)
    except OSError:
        if not _publication_pending(state / "publication.json"):
            return {}  # another account's, say: as for a damaged index below, plugins load from disk unmanaged
        raise BlockingIOError("Plugin publication in progress; retry the reload.") from None
    if not _publication_pending(state / "publication.json"):
        if data == read_bytes_or_none(metadata):
            try:
                return _metadata_records(data)
            except ValueError:
                # Publications replace the file atomically, so this is damage, not a write in progress. It
                # attests nothing: plugins load from disk unmanaged, while install/update/remove still refuse.
                return {}
    raise BlockingIOError("Plugin publication in progress; retry the reload.")


def dependency_home_root() -> Path:
    """Scope dependency state like a process launched in the active home."""
    from hermes_constants import get_default_hermes_root, get_hermes_home_override

    override = get_hermes_home_override()
    return get_default_hermes_root(home=override) if override else get_default_hermes_root()


def installs_root() -> Path:
    return dependency_home_root() / "installs"


def named_install_state_dir() -> Path | None:
    """The state folder a launcher named for this process (``HERMES_INSTALL_STATE_DIR``), else ``None``.

    A launcher names one when it starts Hermes on an interpreter it prepared, where the install's own
    state cannot be used: a sandbox that may read the selected environment and nothing else of
    ``installs/<key>`` still sees that folder, cannot read or lock it, and would end at start on it.
    Such a process and its children keep their locks and markers in the named folder. Start-up reads
    nothing from it: the process is not restarted (``prepare_launch``), repairs nothing
    (``recover_if_needed``) and selects no recorded environment (``activate_dependencies``), and a
    command that would build one is refused (``refuse_dependency_change``). A value that is not an
    absolute path names nothing; no ``.env`` or secret source can set it (``LAUNCH_ONLY_ENV_KEYS``).
    """
    # health: allow HX002 -- a launcher's fact about one process tree, read at start before any config loads
    value = os.environ.get("HERMES_INSTALL_STATE_DIR", "").strip()
    return Path(value) if value and Path(value).is_absolute() else None


def install_state_dir(project_root: Path) -> Path:
    return named_install_state_dir() or installs_root() / install_key(project_root)


# Present while a dependency generation is being built. A build a kill interrupts (SIGKILL, a
# container stop) keeps it, and the collector reclaims that generation on its next run instead
# of after the one-day grace a finished one gets (hermes_cli.runtime_state.collect_generations).
INCOMPLETE_GENERATION_MARKER = ".build-incomplete"


def mark_generation(generation: Path, *, complete: bool) -> None:
    """Stamp a dependency generation lease-managed, as being built or as finished."""
    (generation / ".lease-managed").touch()
    if complete:
        (generation / INCOMPLETE_GENERATION_MARKER).unlink(missing_ok=True)
    else:
        (generation / INCOMPLETE_GENERATION_MARKER).touch()


def refuse_dependency_change() -> None:
    """Refuse to build a dependency environment from a process whose launcher named its state folder.

    The environment would be recorded in that folder, where no process ever selects one, and the
    command would report it installed.
    """
    if named_install_state_dir() is None:
        return
    from pm.package import InstallError

    raise InstallError(
        "venv",
        "this Hermes runs on the Python environment its launcher chose (HERMES_INSTALL_STATE_DIR is set), "
        "and an environment built from here would never be used",
        "run the command from Hermes started outside that launcher",
    )


def owning_home_root(project_root: Path) -> Path | None:
    """The data root that owns this checkout when the active root only borrows it, else ``None``.

    Dependency state is scoped per data root (``<root>/installs/<install_key>``), but a source
    checkout -- its launchers, product builds and install stamp -- exists once. A launch under
    another root (a test's temporary ``HERMES_HOME``, a per-task home, a CI service home) borrows
    it: the root that installed it already holds committed state for it, under the root the
    checkout sits in (``<root>/hermes-agent``) or else the platform default root. ``None`` when
    the active root's state is that state (the owner itself, or one of its profiles), and when no
    such root has state for this checkout -- a fresh install, or a custom root that owns its own
    tree -- so those keep today's behaviour (#123238).

    A borrowing launch's own sync leaves ``facts.json`` under the borrower too, so state alone
    cannot name the owner. The checkout's ``hermes`` launcher can: only the owner publishes it,
    and it execs the owner's store Python. With no live launcher to ask, the root the checkout
    sits in outranks the platform default.
    """
    from hermes_constants import _get_platform_default_hermes_home

    root = Path(project_root).resolve()
    key = install_key(root)
    candidates = [candidate for candidate in dict.fromkeys((root.parent, _get_platform_default_hermes_home()))
                  if (candidate / "installs" / key / "facts.json").is_file()]
    if not candidates:
        return None
    owner = _launcher_bound_root(root, candidates) or candidates[0]
    try:
        if (owner / "installs" / key).resolve() == install_state_dir(root).resolve():
            return None
    except OSError:
        pass
    return owner


def _launcher_bound_root(project_root: Path, candidates: list[Path]) -> Path | None:
    """The candidate whose ``tools/`` holds the live interpreter the checkout's launcher execs."""
    from hermes_cli._launchers import _launcher_python

    local = project_root / ".hermes" / "bin"
    for name in (("hermes.exe", "hermes.cmd") if os.name == "nt" else ("hermes",)):
        python = _launcher_python(local / name)
        if python is None or not python.is_file():
            continue
        for candidate in candidates:
            try:
                store = (candidate / "tools").resolve()
                if any(parent.resolve() == store for parent in python.parents):
                    return candidate
            except (OSError, RuntimeError, ValueError):
                continue
    return None


def install_state_permission_message(project_root: Path, exc: PermissionError) -> str | None:
    """Describe an access failure inside this install's dependency state."""
    if not exc.filename:
        return None
    denied = Path(exc.filename).resolve()
    if not denied.is_relative_to(install_state_dir(project_root).resolve()):
        return None
    return (f"install state is not writable by this user ({denied}); "
            "run as the install owner or grant write access")


def runtime_facts_path(project_root: Path) -> Path:
    return install_state_dir(project_root) / "facts.json"


# The files that decide the dependency set. `scripts/run-in-hermes-env` re-syncs
# when any of them differs in mtime from its stamp under activation_inputs_dir.
ACTIVATION_INPUTS = ("uv.lock", "pyproject.toml", "setup.py", "pm/lock.json")


def activation_inputs_dir(project_root: Path) -> Path:
    """Beside facts.json, so the runner finds it from ``$__HERMES_ACTIVATED``."""
    return install_state_dir(project_root) / "inputs"


def activation_input_mtimes(project_root: Path) -> dict[str, int]:
    """Snapshot before installing, so an input edited mid-install records its
    pre-install mtime and the next run re-activates."""
    root = Path(project_root)
    return {name: (root / name).stat().st_mtime_ns for name in ACTIVATION_INPUTS if (root / name).is_file()}


def record_activation_inputs(stamps: Path, mtimes: dict[str, int], project_root: Path, *, test_environment: bool) -> None:
    """Give each stamp the exact mtime of the input the install was verified against.

    Recorded on every successful install, including no-op syncs: a checkout that
    rewrites an input without changing it moves the mtime, and only this record
    brings the stamp back to equal. The runner compares for equality, not order,
    because switching branches can move an input's mtime in either direction.
    """
    import shutil

    shutil.rmtree(stamps, ignore_errors=True)
    # The sentinel is inherited by child shells; equal input mtimes in another
    # checkout must never make their test interpreter appear current here.
    stamps.mkdir(parents=True, exist_ok=True)
    (stamps / ".project-root").write_text(str(Path(project_root).resolve()), encoding="utf-8")
    if test_environment:
        (stamps / ".test-environment").touch()
    for name, mtime in mtimes.items():
        stamp = stamps / name
        stamp.parent.mkdir(parents=True, exist_ok=True)
        stamp.touch()
        os.utime(stamp, ns=(mtime, mtime))


def _payload_manifest(root: Path) -> tuple[dict, Path] | None:
    """The manifest of the sealed payload whose tree is the resolved *root*, with the
    payload directory its entries resolve from, or ``None``.

    The manifest sits at the payload root: beside the tree, or on the tree itself when
    the tree IS the payload root (the Docker image's in-place ``repo: "."`` assembly).
    Every install asks, so a ``manifest.json`` that some other tool left beside a
    checkout, or one with a mistyped field, must read as "not a payload", never as an
    error. Readers then take each field with ``.get`` and treat an absent one as unset.
    """
    for path in (root.parent / "manifest.json", root / "manifest.json"):
        try:
            manifest = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if not isinstance(manifest, dict) or not isinstance(manifest.get("repo"), str):
            continue
        runtime = manifest.get("runtime", {})
        commands = runtime.get("commands", {}) if isinstance(runtime, dict) else None
        well_formed = (isinstance(commands, dict)
                       and isinstance(commands.get("hermes", ""), str)
                       and all(isinstance(manifest.get(key, ""), str) for key in ("venv", "store")))
        if well_formed and (path.parent / manifest["repo"]).resolve() == root:
            return manifest, path.parent
    return None


def _payload_path(payload_root: Path, relative: str, what: str) -> Path:
    """*relative* resolved from the payload root its manifest was read from; a manifest
    may not point outside it."""
    path = (payload_root / relative).resolve()
    if not path.is_relative_to(payload_root):
        raise RuntimeError(f"payload {what} escapes its root")
    return path


def payload_root(project_root: Path) -> Path | None:
    """The sealed payload directory whose manifest owns the resolved *project_root*, or ``None``."""
    payload = _payload_manifest(Path(project_root).resolve())
    return payload[1] if payload else None


def payload_venv(project_root: Path) -> Path | None:
    """The environment a sealed payload ships with its tree, or ``None``."""
    root = Path(project_root).resolve()
    payload = _payload_manifest(root)
    if not payload:
        return None
    venv = payload[0].get("venv")
    return _payload_path(payload[1], venv, "environment") if venv else None


def _payload_hermes_command(root: Path) -> Path | None:
    payload = _payload_manifest(root)
    if not payload:
        return None
    command = payload[0].get("runtime", {}).get("commands", {}).get("hermes")
    return _payload_path(payload[1], command, "launcher") if command else None


def payload_command_dir(project_root: Path) -> Path | None:
    """The directory holding a sealed payload's own launchers (``<payload>/bin``), or ``None``."""
    command = _payload_hermes_command(Path(project_root).resolve())
    return command.parent if command else None


def cli_command_name(project_root: Path) -> str:
    """The name a person types to run this install's CLI.

    A desktop channel build publishes its launcher under a qualified name
    (``hermes-canary``) so it never shadows another install's ``hermes``.
    """
    command = _payload_hermes_command(Path(project_root).resolve())
    return command.name.removesuffix(".exe") if command else "hermes"


def own_cli_command_name() -> str:
    """``cli_command_name`` of the install this process runs from, and ``hermes`` when its manifest
    names a launcher that cannot be resolved: status, discovery and ensure read it, and must keep
    matching the stable names whatever the manifest holds."""
    from hermes_cli._startup_fast import project_root_str

    try:
        return cli_command_name(Path(project_root_str()))
    except (RuntimeError, ValueError, OSError):
        return "hermes"


@functools.cache
def cli_launcher_names() -> frozenset[str]:
    """Lowercased file names that start THIS install's CLI: ``hermes``/``hermes.exe``, and a desktop
    channel build's qualified launcher (``hermes-canary.exe``), which a Microsoft Store install's
    sign-in launcher runs through its app execution alias (#154335). Read once per process."""
    name = own_cli_command_name().lower()
    return frozenset({"hermes", "hermes.exe", name, f"{name}.exe"})


def base_venv(project_root: Path) -> Path:
    return payload_venv(project_root) or project_venv_dir(Path(project_root).resolve()) or Path(project_root).resolve() / "venv"


def store_root(project_root: Path, *, honor_runtime_override: bool = True) -> Path:
    """Resolve a payload-relative or stamped store before PM imports.

    ``HERMES_RUNTIME_DIR`` exists so a running process can point PM at a
    non-default runtime location. Publication paths must pass
    ``honor_runtime_override=False``: a persisted artifact (an installed
    launcher) has to bind the store of the tree it serves, never a runtime
    directory inherited through the environment.
    """
    if honor_runtime_override:
        override = os.environ.get("HERMES_RUNTIME_DIR")
        if override:
            return Path(override).resolve()
    root = Path(project_root).resolve()
    payload = _payload_manifest(root)
    if payload:
        store = payload[0].get("store")
        if store:
            return _payload_path(payload[1], store, "store")
    from pm.paths import install_stamp_path

    for directory in (root, *root.parents):
        stamp = install_stamp_path(directory)
        if stamp.is_file():
            try:
                data = json.loads(stamp.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                return _unstamped_store(root)
            value = data.get("runtimeDir") if isinstance(data, dict) else None
            return Path(value).resolve() if value else _unstamped_store(root)
    return get_default_hermes_root() / "tools"


def _unstamped_store(project_root: Path) -> Path:
    """The store of a stamp that names none (source stamps never do): the owning root's.

    The data root's ``tools/`` is the default, but a borrowing root's would be a new store per
    temporary home -- a full tool download on its first launch, and an interpreter that dies
    with the home. The checkout's own launchers exec the owner's interpreter, so a borrowing
    launch resolves the same one (#123238).
    """
    return (owning_home_root(project_root) or get_default_hermes_root()) / "tools"


def flush_before_selecting() -> None:
    """Make a finished generation tree durable before a selection record names it.

    The selection record (the install's facts.json, a side environment's
    active.json) is written last, atomically and fsynced, so it doubles as the
    generation's completion marker -- but only if every file it vouches for
    reached the disk first. Otherwise a power loss can persist the record while
    the tree's data is still in the page cache, selecting a half-written venv.
    One filesystem-wide sync instead of an fsync per file: a venv holds tens of
    thousands of files, and per-file flushes cost minutes on slow disks.

    Windows has no whole-filesystem flush reachable from Python (os.sync does
    not exist there), and FlushFileBuffers per file is the slow path rejected
    above. There the record's atomic write is the only guarantee: it is never
    torn, but NTFS journals metadata, not file contents, so power loss right
    after a publish can still leave the selected tree with incomplete files.
    """
    sync = getattr(os, "sync", None)
    if sync is not None:
        sync()


def selected_venv(project_root: Path) -> Path:
    """Use the committed environment, or the original install before first sync.

    A broken committed selection is an error, not permission to load an older
    dependency set silently. Reading this function never creates user state.
    The record itself is the completion marker: it is only written after
    ``flush_before_selecting``, so the ``pyvenv.cfg`` probe below is a sanity
    check against a vanished tree, not the durability guarantee.
    """
    return _recorded_venv(project_root) or base_venv(project_root)


def committed_venv(project_root: Path) -> Path | None:
    """The environment PM committed for this install (or a sealed payload's own), else ``None``.

    Unlike ``selected_venv`` this never answers with the in-tree ``venv``/``.venv``: that tree
    predates PM and is built for whichever interpreter created it, so loading it from PM's store
    Python mixes ABIs (compiled modules vanish). PM never deletes it: ``legacy_selection`` reads its
    site-packages again whenever this install has no dependency facts.
    """
    return _recorded_venv(project_root) or payload_venv(project_root)


def _recorded_venv(project_root: Path) -> Path | None:
    if named_install_state_dir() is not None:
        # A named state folder selects nothing: its process keeps the interpreter its launcher chose,
        # whatever is written into the folder afterwards.
        return None
    return _read_recorded_venv(install_state_dir(project_root))


def own_state_committed_venv(project_root: Path) -> Path | None:
    """``committed_venv`` as a process WITHOUT a named state folder would see it.

    A definition published for a supervisor (a gateway service) never carries the publisher's
    ``HERMES_INSTALL_STATE_DIR``, so its launcher selects from ``installs/<key>`` whatever folder
    the publishing process was named. Raises ``RuntimeError`` like ``committed_venv``.
    """
    if named_install_state_dir() is None:
        return committed_venv(project_root)  # the same folder either way
    return _read_recorded_venv(own_install_state_dir(project_root)) or payload_venv(project_root)


def own_install_state_dir(project_root: Path) -> Path:
    """``installs/<key>``: the state folder a process WITHOUT a named state folder selects from."""
    return installs_root() / install_key(project_root)


def committed_venv_under(project_root: Path, home: Path) -> Path | None:
    """``own_state_committed_venv`` as a process started with ``HERMES_HOME=home`` would see it.

    A client that starts a daemon for a home asks this before it picks the daemon's interpreter:
    the daemon selects from that home's root, whatever home the client runs under. Raises
    ``RuntimeError`` like ``committed_venv``.
    """
    state = get_default_hermes_root(home=home) / "installs" / install_key(project_root)
    return _read_recorded_venv(state) or payload_venv(project_root)


def _read_recorded_venv(state: Path) -> Path | None:
    path = state / "facts.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"cannot read dependency environment: {path}") from exc
    try:
        fact = data.get("packages", {}).get("venv", {})
        value = fact.get("environment")
    except AttributeError as exc:
        raise RuntimeError(f"invalid dependency environment record: {path}") from exc
    if value is None:
        return None
    if not isinstance(value, str):
        raise RuntimeError("invalid dependency environment path")
    environment = Path(value).resolve()
    generations = state / "environments"
    if not environment.is_relative_to(generations.resolve()) or not (environment / "pyvenv.cfg").is_file():
        raise RuntimeError(f"dependency environment is missing or outside this install: {environment}")
    return environment


def venv_bin_dir(venv: Path, *, windows: bool | None = None) -> Path:
    """``Scripts`` on Windows, ``bin`` elsewhere. Returned unconditionally — callers
    differ on whether a missing venv is an error. *windows* lets a POSIX process
    reason about a Windows layout (update hand-off, launcher repair)."""
    if windows is None:
        windows = os.name == "nt"
    return Path(venv) / ("Scripts" if windows else "bin")


def venv_python(venv: Path, *, windows: bool | None = None) -> Path:
    """The interpreter inside *venv* (may not exist)."""
    bin_dir = venv_bin_dir(venv, windows=windows)
    return bin_dir / ("python.exe" if bin_dir.name == "Scripts" else "python")


def project_python(project_root: Path) -> Path:
    """The interpreter of the committed dependency environment for *project_root*."""
    return venv_python(selected_venv(project_root))


def _payload_store_python(root: Path) -> Path | None:
    """A sealed payload's own interpreter when a venv must not be entered through its own."""
    payload = _payload_manifest(root)
    if payload is None or str(payload[0].get("target", "")).endswith("-bionic"):
        return None  # Termux payloads launch through their venv interpreter by design.
    relative = payload[0].get("runtime", {}).get("storePython")
    if not isinstance(relative, str) or not relative:
        return None
    return _payload_path(payload[1], relative, "interpreter")


def venv_command(project_root: Path, venv: Path, options: tuple[str, ...] | list[str] = ()) -> list[str]:
    """The argv prefix that runs Python inside *venv*; append a script, ``-c`` or ``-m``.

    A sealed payload never enters a venv through ``Scripts\\python.exe``. That redirector sits
    outside the package and starts PM's writable copy of the Python (``pm._uv._toolchain``),
    and a process on that copy has no package identity, so Windows refuses it the package's
    git, rg and PM worker (WinError 5). Instead the payload's own interpreter attaches the
    venv's site-packages (``pm/_venv_entry.py``): the same contract as the payload's
    launchers and its PM worker. Elsewhere the venv's interpreter runs as is. *options* are
    interpreter flags (``-I``, ``-u``, ``-X …``).
    """
    root = Path(project_root).resolve()
    store_python = _payload_store_python(root)
    if store_python is None:
        return [str(venv_python(venv)), *options]
    entry = Path(__file__).resolve().with_name("_venv_entry.py")
    flags = [*options, *([] if "-S" in options else ["-S"])]
    return [str(store_python), *flags, str(entry), str(site_packages(Path(venv)))]


def venv_python_version(venv: Path) -> tuple[int, int] | None:
    """The interpreter version a POSIX venv actually holds, or ``None``.

    ``site_packages`` must not date the tree from the CALLER's ``sys.version_info``:
    an update can rebuild the dependency environment with a different Python than
    the launcher that later imports it. Observed on an app-driven upgrade -- PM
    built the environment with CPython 3.14 while the PATH shim ran 3.11, so the
    shim composed ``lib/python3.11/site-packages`` inside a 3.14 venv, found no
    tree, and failed *after* a successful update.
    """
    try:
        for line in (venv / "pyvenv.cfg").read_text(encoding="utf-8-sig").splitlines():
            key, _, value = line.partition("=")
            if key.strip() not in ("version", "version_info"):  # venv / uv, virtualenv
                continue
            major, _, rest = value.strip().partition(".")
            minor, _, _ = rest.partition(".")
            if major.isdigit() and minor.isdigit():
                return int(major), int(minor)
    except OSError:
        pass
    try:
        candidates = sorted((venv / "lib").glob("python3*"))
    except OSError:
        return None
    for candidate in candidates:
        major, _, rest = candidate.name.removeprefix("python").partition(".")
        minor, _, _ = rest.partition(".")
        if major.isdigit() and minor.isdigit():
            return int(major), int(minor)
    return None


def site_packages(venv: Path) -> Path:
    import sys

    if os.name == "nt":
        return venv / "Lib/site-packages"
    version = venv_python_version(venv) or (sys.version_info.major, sys.version_info.minor)
    return venv / f"lib/python{version[0]}.{version[1]}/site-packages"


def site_import_paths(site_dir: Path) -> list[str]:
    """*site_dir* plus the paths its ``.pth`` files add, read as ``site.addsitedir`` reads them.

    A Windows or macOS payload packs pure-Python SDKs into ``<pkg>.hpkg`` archives that ``_hermes_hpkg.pth``
    puts on ``sys.path``, so their metadata is found only there. ``import`` lines never run here.
    """
    paths = [str(site_dir)]
    for pth in sorted(site_dir.glob("*.pth")):
        if pth.name.startswith("."):  # site skips dot-named .pth files
            continue
        for line in pth.read_text(encoding="utf-8-sig").splitlines():
            if line.strip() and not line.startswith(("#", "import ", "import\t")):
                paths.append(str(site_dir / line.rstrip()))
    return paths


def running_from_selected_environment(project_root: Path) -> bool:
    """Does this process run on the environment PM selected for the install (base venv or committed
    generation)?

    A lazy sync from any other interpreter — a build_environment test venv, a developer's own venv,
    a Nix store Python — must not commit the install's selection: activation is a boot decision, so
    this process keeps running unchanged while every process booted afterwards swaps onto a
    generation that lacks whatever the foreign interpreter carried.

    activate_dependencies puts the selection's site-packages on sys.path (unless it is built for
    another Python) without changing sys.prefix, so sys.path is the signal (the same one
    ensure_import reads after a sync).
    """
    import sys

    try:
        selected = site_packages(selected_venv(project_root)).resolve()
    except (OSError, RuntimeError, ValueError):
        return False
    return any(Path(entry).resolve() == selected for entry in sys.path if entry)


class NoCommittedEnvironment(RuntimeError):
    """PM's store Python found no dependency environment it can load: none is committed, or the
    selected one is built for another Python."""


def _require_own_dependencies(project_root: Path,
                              reason: str = "no dependency environment is committed for this install") -> None:
    """With nothing committed it can load, an interpreter keeps the packages it booted with.

    PM's store Python boots with none, so for it there is nothing to keep: refuse instead of
    running on whatever PYTHONPATH it inherited (historically the pre-PM in-tree venv).
    """
    import sys

    if sys.prefix != sys.base_prefix:
        return  # a venv interpreter (developer .venv, test env) carries its own packages
    if Path(sys.base_prefix).resolve().is_relative_to(store_root(project_root).resolve()):
        raise NoCommittedEnvironment(reason)


def _foreign_python(environment: Path) -> tuple[int, int] | None:
    """The Python *environment* was built for, when that is not this interpreter's."""
    import sys

    try:
        built = venv_python_version(environment)
    except ValueError:  # a pyvenv.cfg that is not UTF-8: unknown, as before (Windows never read it)
        return None
    return None if built in (None, sys.version_info[:2]) else built


def _loads_foreign_tree(entry: str, foreign: Path) -> bool:
    """Does the import-path *entry* load packages built for another Python: *foreign*, or the
    site-packages of any other venv (an older generation a parent exported) whose pyvenv.cfg names
    another Python? An entry that cannot be resolved loads nothing."""
    if not entry:
        return False
    try:
        path = Path(entry).resolve()
    except (OSError, RuntimeError, ValueError):  # RuntimeError: a symlink loop before Python 3.13
        return False
    if path == foreign:
        return True
    if path.name != "site-packages":
        return False
    # <venv>/lib/pythonX.Y/site-packages on POSIX, <venv>/Lib/site-packages on Windows.
    venv = path.parent.parent if os.name == "nt" else path.parent.parent.parent
    return (venv / "pyvenv.cfg").is_file() and _foreign_python(venv) is not None


_skipped_environments: set[tuple[Path, tuple[int, int]]] = set()


def _skip_foreign_environment(project_root: Path, environment: Path, built: tuple[int, int]) -> None:
    """Keep this interpreter's own packages instead of *environment*, built for another Python.

    Its compiled modules may not load here (a cp314 ``pydantic_core`` under 3.11). Its
    site-packages inherited through ``PYTHONPATH`` (a parent on the environment's own
    Python) is dropped too, as is any other venv's built for another Python (the older
    generation such a parent exported before PM committed this one), or this process and its
    children would still import it. PM's store
    Python owns no packages to keep, so it refuses instead. Repeated activations in one process
    (a cron worker activates twice) log the warning once per environment and version.
    """
    import sys

    running = sys.version_info[:2]
    foreign = site_packages(environment).resolve()
    sys.path[:] = [entry for entry in sys.path if not _loads_foreign_tree(entry, foreign)]
    inherited = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    kept = [entry for entry in inherited if not _loads_foreign_tree(entry, foreign)]
    if kept != inherited:
        os.environ["PYTHONPATH"] = os.pathsep.join(kept)
    mismatch = (f"the dependency environment is built for Python {built[0]}.{built[1]}, "
                f"but this process runs Python {running[0]}.{running[1]}")
    _require_own_dependencies(project_root, mismatch)
    if (environment, built) in _skipped_environments:
        return
    _skipped_environments.add((environment, built))
    import logging

    logging.getLogger(__name__).warning(
        "%s; keeping this interpreter's own packages (start Hermes on Python %d.%d to use them)",
        mismatch, *built)


_warned_publication_failures: set[tuple[Path, str]] = set()


def _warn_publication_recovery_failure(project_root: Path, exc: RuntimeError) -> None:
    """Warn once per process when an unrecoverable publication journal is skipped at boot."""
    key = (project_root.resolve(), str(exc))
    if key in _warned_publication_failures:
        return
    _warned_publication_failures.add(key)
    import logging

    logging.getLogger(__name__).warning(
        "%s; continuing on the last committed dependency environment (run `hermes pm repair` to resolve)",
        exc)


def _publication_may_expose_plugin_code(project_root: Path) -> bool:
    """Whether an unrecovered publication.json may have left uncommitted plugin code on disk.

    A plugin update journals before it moves the old tree to ``backup`` and the staged tree into
    ``target``, so a surviving backup (or a target a fresh install created) is code the committed
    generation was never built for. Config-only journals never swap code. Anything unreadable
    stays fail-closed.
    """
    try:
        row = json.loads((install_state_dir(project_root) / "publication.json").read_bytes())
        if not isinstance(row, dict):
            return True
        if row.get("kind") != "plugin":
            return False
        target, backup = Path(row["target"]), Path(row["backup"])
        return backup.exists() if row["target_existed"] else target.exists()
    except (OSError, ValueError, KeyError, TypeError):
        return True


def activate_dependencies(project_root: Path, *, borrowed: bool = False) -> None:
    """Select the committed tree at process boot, before third-party imports.

    A process with no extension selection keeps its original launch contract.
    Already-running processes are never switched after a dependency install.
    ``borrowed``: the install belongs to another account. Read its selection and take a lease, but
    no install lock and no journal replay: files root creates for those lock the owner out.
    """
    from contextlib import nullcontext
    import sys

    state = install_state_dir(project_root)
    # A folder a launcher named holds no selection of this process: nothing in it is read or replayed.
    if named_install_state_dir() is None and state.is_dir():
        from hermes_cli.runtime_state import runtime_lock, recover_publication, lease_generation
        # The lock's holder may be another profile's backend running a full dependency rebuild;
        # this process only reads the committed selection, so it proceeds without waiting rather
        # than leaving the backend unbound (see runtime_lock).
        with nullcontext(False) if borrowed else runtime_lock(project_root) as held:
            if held:
                try:
                    recover_publication(project_root)
                except RuntimeError as exc:
                    if _publication_may_expose_plugin_code(project_root):
                        raise
                    _warn_publication_recovery_failure(project_root, exc)
            environment = committed_venv(project_root)
            if environment is None:
                return _require_own_dependencies(project_root)
            release = lease_generation(environment)
            # Without the lock, an installer may commit a new generation between the
            # read and the lease, leaving the leased one unselected and collectable.
            while not held and (current := committed_venv(project_root)) not in (None, environment):
                release()
                environment, release = current, lease_generation(current)
            if (built := _foreign_python(environment)) is not None:
                release()
                return _skip_foreign_environment(project_root, environment, built)
            selected = site_packages(environment)
            if not selected.is_dir() and not runtime_facts_path(project_root).is_file():
                return
    else:
        # Sealed payloads still select once, before imports: the environment one ships is part of
        # its tree, not of install state.
        # Never consult VIRTUAL_ENV: it can describe the invoking shell's Python.
        environment = payload_venv(project_root)
        if environment is None:
            return _require_own_dependencies(project_root)
        if (built := _foreign_python(environment)) is not None:
            return _skip_foreign_environment(project_root, environment, built)
        selected = site_packages(environment)
        if not selected.is_dir():
            return  # External/Nix interpreter owns its original sys.path.
    if not selected.is_dir():
        raise RuntimeError(f"dependency environment has no site-packages: {selected}")
    import site

    outgoing = [entry for entry in sys.path if Path(entry).name in ("site-packages", "dist-packages")]
    sys.path[:] = [entry for entry in sys.path
                   if entry not in outgoing
                   and not (entry.endswith(".hpkg") and str(Path(entry).parent) in outgoing)  # its .pth added these
                   and Path(entry).resolve() != project_root.resolve()]
    # uv editable members are activated by .pth files, not by sys.path alone.
    site.addsitedir(str(selected))
    sys.path[:] = [str(project_root.resolve()), str(selected),
                   *[entry for entry in sys.path if Path(entry).resolve() != selected.resolve()]]
    os.environ["PYTHONPATH"] = os.pathsep.join([str(project_root.resolve()), str(selected)])
    os.environ.pop("VIRTUAL_ENV", None)
    # The venv's own `hermes`/`hermes-acp` console scripts are editable installs bound to
    # the build-time source snapshot, not this checkout (#124627): a child that resolves
    # `hermes` off PATH must hit the checkout's own launcher first, never the venv's copy.
    # A sealed payload's launchers live in <payload>/bin instead.
    directories = [payload_command_dir(project_root) or project_root.resolve() / ".hermes" / "bin"]
    # A sealed payload's Windows venv redirectors never go on PATH: a shipped venv's still
    # names the build machine, and a generation built since names PM's writable Python copy,
    # which cannot start the package's executables (see venv_command).
    if not (os.name == "nt" and _payload_manifest(project_root.resolve()) is not None):
        directories.append(venv_bin_dir(environment))
    prefix = [str(path) for path in directories if path.is_dir()]
    if prefix:
        remember_inherited_path()
        os.environ["PATH"] = os.pathsep.join([*prefix, os.environ.get("PATH", "")])


# PATH as this process inherited it, kept before the first startup step that writes PATH: this
# module's activate_dependencies() (Hermes's own command dirs), pm.install.activate() (tool dirs) or
# a PATH line in a Hermes .env file (hermes_cli.env_loader).
_inherited_path: str | None = None


def remember_inherited_path() -> None:
    """Keep PATH as it is now, unless an earlier startup step already kept it."""
    global _inherited_path
    if _inherited_path is None:
        _inherited_path = os.environ.get("PATH", "")


def inherited_path() -> str:
    """PATH as this process inherited it, before startup put Hermes's own directories first: the
    PATH a new terminal starts from. PATH itself when startup never changed it."""
    return os.environ.get("PATH", "") if _inherited_path is None else _inherited_path


def activation_environment(project_root: Path) -> dict[str, str]:
    """Read the installed PM environment; do not provision or switch imports."""
    from pm.install import env_for
    from pm.registry import all_packages

    env = env_for(*all_packages())
    environment = committed_venv(project_root)
    env.pop("PYTHONHOME", None)
    env.pop("VIRTUAL_ENV", None)
    # Nothing committed: the child's own hermes_bootstrap decides (a bare store Python refuses),
    # rather than inheriting the pre-PM in-tree venv from here.
    env["PYTHONPATH"] = os.pathsep.join([str(project_root.resolve()),
                                         *([str(site_packages(environment))] if environment else [])])
    # The child-process sentinel. Its VALUE is the installed-state file this
    # environment was composed against, so a consumer learns that it inherited
    # an activated shell and which checkout/profile that shell came from. Its
    # directory also holds activation_inputs_dir, the input-mtime stamps
    # `scripts/_activation.sh` compares against to decide staleness.
    env["__HERMES_ACTIVATED"] = str(runtime_facts_path(project_root))
    # The suite's interpreter (pm.testenv): an isolated side environment, so it
    # never appears on PYTHONPATH/PATH above. scripts/run_tests.sh reads it.
    from pm.testenv import testenv_python

    test_python = testenv_python(project_root)
    if test_python is not None:
        env["__HERMES_TEST_PYTHON"] = str(test_python)
    return env


def _fish_quote(value: str) -> str:
    """Inside fish single quotes only backslash and the quote itself are special."""
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


# fish refuses to assign these, and each is either inherited unchanged from the
# invoking shell (PWD, SHLVL, _) or fish's own state, so skipping loses nothing.
_FISH_READ_ONLY = frozenset({
    "PWD", "SHLVL", "_", "status", "version", "hostname", "fish_pid", "history",
    "pipestatus", "status_generation", "umask", "FISH_VERSION",
})

# dialect -> (export statement, names the shell cannot assign). fish splits
# values of variables named *PATH on colons when they are set from a single
# word, so PATH stays a list.
_SHELL_DIALECTS = {
    "sh": (lambda name, value: f"export {name}={shlex.quote(value)}", frozenset()),
    "fish": (lambda name, value: f"set -gx {name} {_fish_quote(value)}", _FISH_READ_ONLY),
}
_SHELL_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def shell_exports(env: dict[str, str], dialect: str) -> str:
    """The composed environment as a script a shell of ``dialect`` can evaluate.

    Windows carries names like ``ProgramFiles(ARM)`` that no shell can assign;
    they pass through untouched instead of failing the whole script.
    """
    statement, read_only = _SHELL_DIALECTS[dialect]
    return "\n".join(statement(name, str(value)) for name, value in env.items()
                     if _SHELL_IDENTIFIER.fullmatch(name) and name not in read_only)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Print the composed activation environment.")
    parser.add_argument("--format", choices=["json", *_SHELL_DIALECTS], default="json")
    options = parser.parse_args(argv)
    env = activation_environment(Path(__file__).resolve().parents[1])
    print(json.dumps(env) if options.format == "json" else shell_exports(env, options.format))


if __name__ == "__main__":
    main()
