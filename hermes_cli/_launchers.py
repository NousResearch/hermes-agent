"""Source-install launchers shared by setup, installers, and Windows repair.

Launchers execute store Python in isolated mode. They set the install's
default home and load hermes_bootstrap before the entry point. Bootstrap
reads the selected dependency generation at each start.

Windows uses distlib executables or a command-file fallback. POSIX uses
an executable shell wrapper. The standalone writer requires PM's store
interpreter before it publishes either command.
"""

from __future__ import annotations

from contextlib import suppress
from io import BytesIO
import json
import ntpath
import os
import shlex
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hermes_constants import is_termux
from pm.environments import owning_home_root, payload_command_dir, store_root

# ``sys`` attribute a launcher sets before ``import hermes_bootstrap``: pin HERMES_HOME to the
# install's default root once the launch-time repair ran (``hermes_bootstrap._pin_launcher_home``).
PIN_DEFAULT_HOME_FLAG = "_hermes_pin_default_home"


def _inline_string_literal(value: str) -> str:
    """Keep inline Python source intact through Windows PowerShell's native argv quoting."""
    if os.name != "nt":
        return repr(value)
    escaped = value.encode("unicode_escape").decode("ascii")
    return "'" + escaped.replace("'", "\\x27").replace('"', "\\x22") + "'"


def runtime_command(repo_root: Path, args=(), *, module: str = "hermes_cli.main",
                    code: str | None = None, python: str | Path | None = None,
                    home: str | Path | None = None) -> list[str]:
    """An installation-bound command, safe to persist across dependency GC.

    Store Python owns the ABI; bootstrap selects and leases dependencies at
    child start. Nix and developer interpreters retain their external owner.
    No selected generation or ambient PYTHONPATH is captured in the command.
    """
    root = Path(repo_root).resolve()
    python = python or resolve_store_python(root) or Path(sys.executable)
    entry = f"exec({_inline_string_literal(code)})" if code is not None else (
        f"runpy.run_module({_inline_string_literal(module)}, run_name='__main__', alter_sys=True)")
    # A literal home is pinned up front; the default one needs ``hermes_constants`` from the
    # checkout, so it is pinned only after ``hermes_bootstrap``'s launch-time repair (see
    # ``_launcher_script``), here again for a bootstrap that predates that hook.
    if home is not None:
        pin, settle = (f"os.environ['HERMES_HOME'] = os.environ.get('HERMES_HOME') or "
                       f"{_inline_string_literal(str(home))}; "), ""
    else:
        pin = f"sys.{PIN_DEFAULT_HOME_FLAG} = True; "
        settle = ("os.environ.get('HERMES_HOME') or os.environ.__setitem__('HERMES_HOME', "
                  "str(__import__('hermes_constants').get_default_hermes_root())); ")
    bootstrap = (
        "import os, sys, runpy; "
        "os.environ.pop('PYTHONHOME', None); os.environ.pop('PYTHONPATH', None); "
        "os.environ.pop('VIRTUAL_ENV', None); "
        f"sys.path.insert(0, {_inline_string_literal(str(root))}); "
        + pin
        + "import hermes_bootstrap; "
        + settle
        + entry
    )
    return [str(python), "-I", "-c", bootstrap, *args]


def print_runtime_command(repo_root: Path, argv: list[str]) -> None:
    """Machine boundary for consumers holding the exact published launcher."""
    import argparse

    parser = argparse.ArgumentParser(description="Resolve this installation's launch command.")
    parser.add_argument("--module", default="hermes_cli.main")
    parser.add_argument("args", nargs=argparse.REMAINDER)
    options = parser.parse_args(argv)
    args = options.args[1:] if options.args[:1] == ["--"] else options.args
    print(json.dumps(runtime_command(repo_root, args, module=options.module)))


def installation_command(repo_root: Path, args=(), *, module: str = "hermes_cli.main",
                         python: str | Path | None = None, home: str | Path | None = None) -> list[str]:
    """Persist a source launcher, never the versioned tool it currently uses.

    External/Nix installs retain their externally owned interpreter contract.
    Source installation/update publication refreshes the local launcher when
    the managed Python pin changes.
    """
    root = Path(repo_root)
    prefix = [] if module == "hermes_cli.main" else ["--run-module", module]
    if (sealed := sealed_service_launcher(root)) is not None:
        return [str(sealed), *prefix, *args]
    if resolve_store_python(root) is None:
        return runtime_command(root, args, module=module, python=python, home=home)
    return [str(root / ".hermes" / "bin" / "hermes"), *prefix, *args]


def sealed_service_launcher(repo_root: Path) -> Path | None:
    """A macOS bundle's own signed ``bin/hermes``, which its services run; None for other installs.

    Publishing a launcher into the app breaks its code signature, and the next app update deletes
    it. The app's own launcher keeps its path across updates and caches bytecode outside the app.
    The canonical name, never a channel's qualified alias: gateway identity checks match ``hermes``.
    Only macOS: a Linux bundle is an AppImage that mounts at a new path on every launch.
    """
    root = Path(repo_root).resolve()
    if sys.platform != "darwin" or not _is_bundled_payload(root):
        return None
    commands = payload_command_dir(root)
    launcher = commands / "hermes" if commands is not None else None
    return launcher if launcher is not None and launcher.is_file() else None


def service_tool_stores(repo_root: Path, home: Path) -> tuple[Path, ...]:
    """The PM stores a service definition for *home* takes its tools from, in lookup order.

    A macOS bundle ships its tools inside the app. *home*'s own store may still hold the records of
    a git install the app replaced, which no app update rewrites, so the app's store comes first.
    """
    own = Path(home) / "tools"
    if sealed_service_launcher(repo_root) is None:
        return (own,)
    return (store_root(repo_root, honor_runtime_override=False), own)


def publishes_service_launcher(repo_root: Path) -> bool:
    """Whether service definitions run a store launcher this install must publish first."""
    return (sealed_service_launcher(repo_root) is None
            and resolve_store_python(repo_root, publication=True) is not None)


#: Launcher command names — keep in lockstep with scripts/install.ps1
#: Publish-UserCommand and hermes_cli/_install_repair.py.
WINDOWS_BIN_LAUNCHERS = ("hermes", "hermes-acp")
POSIX_CONVENIENCES = (*WINDOWS_BIN_LAUNCHERS, "hermes-agent")
FHS_BIN = Path("/usr/local/bin")

#: command name -> (entry module, callable) — mirrors pyproject.toml
#: [project.scripts].
ENTRY_POINTS = {
    "hermes": ("hermes_cli.main", "main"),
    "hermes-acp": ("acp_adapter.entry", "main"),
}


def _is_windows() -> bool:
    return os.name == "nt"


def resolve_store_python(repo_root: Path, *, publication: bool = False) -> Path | None:
    """Read PM's committed Python tool, without adopting unrecorded bytes.

    Callers that PERSIST the result in a launcher (``stage_launcher`` and the
    publication gates below) pass ``publication=True``: the tree's own store
    wins over an inherited ``HERMES_RUNTIME_DIR``. The override names a store
    for the running process (an e2e fixture, a desktop toolchain) that a later
    scratch cleanup may delete, leaving the launcher to exit 127 forever
    (#131745). It still supplies the store when the tree records none.
    """
    if publication:
        own = _store_python(store_root(repo_root, honor_runtime_override=False))
        if own is not None:
            return own
    return _store_python(store_root(repo_root))


def _store_python(runtime: Path) -> Path | None:
    rel = "python.exe" if _is_windows() else "bin/python3"

    facts = runtime / "facts.json"
    if facts.is_file():
        try:
            packages = json.loads(facts.read_text(encoding="utf-8-sig")).get(
                "packages", {}
            )
            entry = (packages.get("python") or {}).get("entry")
        except (OSError, ValueError):
            entry = None
        if entry:
            candidate = runtime / entry / rel
            if candidate.is_file():
                return candidate

    return None


def _is_checkout(root: Path, *, is_file=os.path.isfile) -> bool:
    return bool(is_file(os.path.join(root, "hermes_cli", "__init__.py"))
                and is_file(os.path.join(root, "hermes_bootstrap.py")))


def live_restart_runtime(
    python: str | Path, project_root: str | Path, *, environ=None,
    is_file=os.path.isfile, listdir=os.listdir,
) -> tuple[Path, Path] | None:
    """An ``(interpreter, checkout)`` pair a restart helper can actually run, or ``None``.

    ``python``/``project_root`` are what this process runs. A Microsoft Store update replaces the
    versioned package folder under ``WindowsApps`` and deletes the running gateway's interpreter;
    a later ``/restart`` would spawn a helper that cannot execute. Fall back to this install's
    live store Python while the checkout is intact, or -- when the package folder itself is gone
    -- to the newest installed sibling of the SAME package family (same name, architecture and
    publisher id under the same ``WindowsApps`` root), mapping the package-relative interpreter
    and checkout into it. Every returned path exists. An unrelated package, another publisher's
    build, or an unverified PATH entry is never used.
    """
    from hermes_constants import get_default_hermes_root

    env = os.environ if environ is None else environ
    root = Path(project_root)
    candidate = Path(python)
    checkout_live = _is_checkout(root, is_file=is_file)
    if checkout_live and is_file(os.fspath(candidate)):
        return candidate, root
    if checkout_live:
        store_python = resolve_store_python(root) or _store_python(get_default_hermes_root() / "tools")
        if store_python is not None:
            return store_python, root
    from hermes_platform.resolver.windows_package import package_member, same_family_packages

    location = package_member(os.fspath(candidate), env)
    checkout_location = package_member(os.fspath(root), env)
    if location is None or checkout_location is None:
        return None
    apps_root, full_name, python_member = location
    checkout_root, checkout_name, checkout_member = checkout_location
    if apps_root.casefold() != checkout_root.casefold() or full_name != checkout_name:
        return None
    try:
        entries = list(listdir(apps_root))
    except OSError:
        return None
    for package in same_family_packages(full_name, entries):
        sibling_python = Path(ntpath.join(apps_root, package, python_member))
        sibling_root = Path(ntpath.join(apps_root, package, checkout_member))
        if not _is_checkout(sibling_root, is_file=is_file):
            continue
        if is_file(os.fspath(sibling_python)):
            return sibling_python, sibling_root
        # The update may have repinned the Python tool (``python-3.14`` -> ``python-3.15``):
        # ask the new payload's own facts.json for the interpreter it ships.
        store_python = resolve_store_python(sibling_root)
        if store_python is not None:
            return store_python, sibling_root
    return None


def _load_script_maker():
    """distlib's ScriptMaker — standalone first, then pip's vendored copy."""
    try:
        from distlib.scripts import ScriptMaker

        return ScriptMaker
    except ImportError:
        pass
    try:
        from pip._vendor.distlib.scripts import ScriptMaker

        return ScriptMaker
    except ImportError:
        return None


def _store_script_maker(python_exe: Path):
    """ScriptMaker from the pip that ships with the interpreter being bound.

    A launch activates only the dependency environment, which carries no
    distlib and drops the store's site-packages, so the update that repins
    Python could only publish a .cmd and retire hermes.exe -- which Desktop's
    backend sweep, shortcuts and terminal profiles name. python-build-standalone
    ships pip (the installer mints the first hermes.exe through it), and its
    vendored distlib is self-contained. It loads under a private name so the
    store's pip never answers an ``import pip`` in this process."""
    package = Path(python_exe).parent / "Lib" / "site-packages" / "pip" / "_vendor" / "distlib"
    if not (package / "scripts.py").is_file():
        return None
    import hashlib
    import importlib
    import importlib.util

    # One private package per store copy: a later repin's pip never reuses the first one's.
    name = f"_hermes_store_distlib_{hashlib.sha256(str(package).encode()).hexdigest()[:12]}"
    try:
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(
                name, package / "__init__.py", submodule_search_locations=[str(package)])
            if spec is None or spec.loader is None:
                return None
            sys.modules[name] = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(sys.modules[name])
        return importlib.import_module(f"{name}.scripts").ScriptMaker
    except (ImportError, OSError, SyntaxError, AttributeError):  # a torn or foreign pip: mint a .cmd
        sys.modules.pop(name, None)
        return None


def exe_is_venv_bound(exe: Path, venv_dir: Path | None) -> bool:
    """True when an existing launcher exe embeds the venv interpreter —
    i.e. it is a copied venv console-script trampoline from the pre-pm
    installer, which boots through ``venv\\Scripts\\python.exe`` and must be
    replaced. distlib launchers append the interpreter shebang after the zip
    payload; both encodings are scanned to be safe."""
    if venv_dir is None:
        return False
    needles = set()
    for interpreter in (
        venv_dir / "Scripts" / "hermes.exe",
        venv_dir / "Scripts" / "hermes-acp.exe",
        venv_dir / "Scripts" / "python.exe",
        venv_dir / "bin" / "python3",
        venv_dir / "bin" / "hermes",
        venv_dir / "bin" / "hermes-acp",
    ):
        for enc in ("utf-8", "utf-16-le"):
            try:
                needles.add(str(interpreter).encode(enc))
            except Exception:
                continue
    try:
        data = Path(exe).read_bytes()
    except OSError:
        return False
    return any(needle in data for needle in needles)


_WINERROR_SHARING_VIOLATION = 32


def _same_resolved_path(left: Path | None, right: Path) -> bool:
    if left is None:
        return False
    try:
        return os.path.normcase(os.path.realpath(left)) == os.path.normcase(os.path.realpath(right))
    except OSError:
        return False


def _is_compatible_locked_exe(
    existing: Path,
    name: str,
    repo_root: Path,
    python_exe: Path,
) -> bool:
    """Whether a sharing-locked ``.exe`` already boots this exact checkout and Python.

    Pre-fix Windows updaters leave their own ``hermes.exe`` zipapp on ``sys.path``;
    ``importlib.metadata.FastPath`` then caches an open ``ZipFile`` handle on it
    without ``FILE_SHARE_DELETE``, so NTFS refuses both delete and rename
    (``WinError 32``) until the parent updater exits. When the locked ``.exe``
    still binds the same interpreter, checkout, entry point, and PM bootstrap
    contract (only embedded bootstrap text changed, never a Python repin),
    keeping it lets the update finish and stamp; ``boot_bootstrap`` retries
    ``expose_cli`` on the next launch once the parent has exited.
    """
    from zipfile import BadZipFile, ZipFile

    if not _same_resolved_path(_launcher_python(existing), python_exe):
        return False
    if not _same_resolved_path(_launcher_checkout(existing), repo_root):
        return False
    module, func = ENTRY_POINTS[name]
    try:
        with ZipFile(existing) as archive:
            if archive.namelist() != ["__main__.py"]:
                return False
            script = archive.read("__main__.py").decode("utf-8", errors="replace")
    except (OSError, BadZipFile, KeyError):
        return False
    required = (
        "import hermes_bootstrap\n",
        f"sys.{PIN_DEFAULT_HOME_FLAG} = True\n",
        "--print-runtime-command",
        "--run-module",
        f"from {module} import {func}\n",
    )
    return all(marker in script for marker in required)


def _install_staged_exe(candidate: Path, target: Path) -> tuple[Path | None, bool]:
    """Atomically publish a staged ``.exe`` at ``target``.

    Tries a direct rename first; when ``target`` is mapped in memory, renames
    ``target`` aside to a PID-unique ``.deleteme`` copy and moves ``candidate``
    into place. Returns ``(target, False)`` on success or ``(None, sharing_violation)``
    on failure.
    """
    try:
        os.replace(candidate, target)
        return target, False
    except OSError:
        pass
    aside, sharing_violation = _retire_exe_aside(target)
    if aside is None:
        return None, sharing_violation
    try:
        os.replace(candidate, target)
    except OSError:
        with suppress(OSError):
            os.replace(aside, target)
        return None, False
    with suppress(OSError):
        aside.unlink()
    return target, False


def _shuts_out_the_user(exe: Path) -> bool:
    """Whether the user's normal processes cannot run ``exe`` although its folder lets them in."""
    from pm.filesystem import denies_standard_user

    return denies_standard_user(exe) and not denies_standard_user(exe.parent)


def _publish_exe(candidate: Path, target: Path) -> tuple[Path | None, bool]:
    """Install ``candidate``, still in its private staging folder, at ``target`` unless a runnable
    copy is already there; returns as ``_install_staged_exe`` does.

    distlib's exe ZIP records the current time, so byte equality cannot detect an unchanged
    launcher. Compare its loader + shebang and script; leave an active executable alone when only
    the ZIP timestamp changed.

    A rename keeps the file's DACL, and the staging folder's is private: from an elevated install
    it would deny the user's normal processes. So the user gets their access before the move.
    """
    from zipfile import BadZipFile, ZipFile

    from pm.filesystem import denies_standard_user, let_user_run

    try:
        with ZipFile(target) as old, ZipFile(candidate) as new:
            unchanged = (old.namelist() == new.namelist() == ["__main__.py"]
                         and target.read_bytes()[:old.infolist()[0].header_offset]
                         == candidate.read_bytes()[:new.infolist()[0].header_offset]
                         and old.read("__main__.py") == new.read("__main__.py"))
    except (OSError, BadZipFile, KeyError):
        unchanged = False
    if unchanged and not _shuts_out_the_user(target):
        return target, False
    if denies_standard_user(candidate):
        let_user_run(candidate, target.parent)
    return _install_staged_exe(candidate, target)


def _has_deferred_windows_launcher(root: Path, directory: Path) -> bool:
    """Whether any published ``.exe`` kept a compatible older script due to a sharing lock."""
    from zipfile import BadZipFile, ZipFile

    store_python = resolve_store_python(root, publication=True)
    if store_python is None:
        return False
    dirs = [directory]
    local = root / ".hermes" / "bin"
    if local != directory:
        dirs.append(local)
    for out_dir in dirs:
        for name in WINDOWS_BIN_LAUNCHERS:
            exe = out_dir / f"{name}.exe"
            if not exe.is_file():
                continue
            expected = _launcher_script(name, root, None).encode("utf-8")
            try:
                with ZipFile(exe) as archive:
                    if archive.namelist() == ["__main__.py"] and archive.read("__main__.py") != expected:
                        if _is_compatible_locked_exe(exe, name, root, store_python):
                            return True
            except (OSError, BadZipFile, KeyError):
                continue
    return False


def _write_atomic(target: Path, write) -> Path | None:
    """Stage under a pid-suffixed name then os.replace, so a concurrent
    process start never sees a torn launcher."""
    staging = target.with_name(f"{target.name}.stage.{os.getpid()}")
    try:
        write(staging)
        os.replace(staging, target)
        return target
    except OSError:
        try:
            staging.unlink()
        except OSError:
            pass
        return None


def mint_launcher(
    name: str,
    repo_root: Path,
    out_dir: Path,
    python_exe: Path,
    site_packages: Path | None,
) -> Path | None:
    """Write a native launcher with the shared bootstrap script, or return None."""
    module, func = ENTRY_POINTS[name]
    out_dir = Path(out_dir)
    script = _launcher_script(name, Path(repo_root), site_packages)

    if not _is_windows():
        return _mint_shell_launcher(name, out_dir, python_exe, script)

    script_maker_cls = _load_script_maker() or _store_script_maker(python_exe)
    if script_maker_cls is not None:
        class _PathedScriptMaker(script_maker_cls):  # type: ignore[misc,valid-type]
            def _get_script_text(self, entry):
                return script

        import tempfile

        def make(directory: Path) -> list[str]:
            maker = _PathedScriptMaker(None, str(directory), add_launchers=True)
            maker.executable = str(python_exe)
            maker.variants = {""}
            maker.clobber = True
            return maker.make(f"{name} = {module}:{func}", {"interpreter_args": ["-I"]})

        with tempfile.TemporaryDirectory(prefix=f".{name}-", dir=out_dir) as staging:
            try:
                candidate = next((Path(p) for p in make(Path(staging))
                                  if Path(p).suffix.lower() == ".exe"), None)
            except Exception:
                candidate = None
            if candidate is not None:
                # Publish atomically from the staged exe: rename directly when
                # idle, or retire a mapped executable to a PID-unique .deleteme
                # aside copy first. When a pre-fix updater holds a sharing lock
                # (WinError 32) on an already-compatible .exe (same Python and
                # checkout), keep it so the update can finish and stamp, and let
                # boot_bootstrap refresh it on the next launch once that parent
                # exits.
                target = out_dir / candidate.name
                installed, sharing_violation = _publish_exe(candidate, target)
                if installed is not None:
                    return installed
                if (sharing_violation and site_packages is None
                        and _is_compatible_locked_exe(target, name, repo_root, python_exe)):
                    return target
        # distlib ran but produced no exe (unexpected) — fall through to cmd.

    # A prepared app environment need not include distlib, even when the
    # installer used it to publish a native exe. Keep that executable if its
    # embedded interpreter and script still match; replacing it with a cmd
    # would require unlinking the currently running exe on Windows.
    existing = out_dir / f"{name}.exe"
    matches = False
    from zipfile import BadZipFile, ZipFile
    try:
        with ZipFile(existing) as archive:
            if archive.namelist() == ["__main__.py"]:
                prefix = existing.read_bytes()[:archive.infolist()[0].header_offset]
                shebangs = (f"#!{python_exe} -I\n".encode(),
                            f'#!"{python_exe}" -I\n'.encode())
                # Vendored distlib trails the shebang with an extra CRLF
                # before the zip; compare the shebang line itself.
                tail = prefix.rstrip(b"\r\n")
                if (any(tail.endswith(shebang.rstrip(b"\r\n")) for shebang in shebangs)
                        and archive.read("__main__.py") == script.encode("utf-8")):
                    matches = True
    except (OSError, BadZipFile, KeyError):
        pass
    if matches:
        if _shuts_out_the_user(existing):
            import shutil
            import tempfile
            with suppress(OSError), tempfile.TemporaryDirectory(prefix=f".{name}-", dir=out_dir) as staging:
                _publish_exe(Path(shutil.copyfile(existing, Path(staging) / existing.name)), existing)
        return existing

    body = _cmd_launcher_body(python_exe, script, out_dir)
    return _write_atomic(out_dir / f"{name}.cmd", lambda p: p.write_bytes(body.encode("utf-8")))


_CMD_HERE = "%HERMES_CMD_DIR%"  # the .cmd's own folder, trailing backslash included


def _cmd_launcher_body(python_exe: Path, script: str, out_dir: Path | None = None) -> str:
    """Canonical Windows fallback shared by publication and read-only migration checks.

    cmd.exe reads the file in the console's OEM code page, so an interpreter path with a non-ASCII user name
    in it would be misread. Such a launcher finds Python from its own folder and stays pure ASCII.
    """
    # The script is data to Python, not interpolated shell source.
    import base64
    encoded = base64.b64encode(script.encode("utf-8")).decode("ascii")
    code = f"import base64; exec(base64.b64decode('{encoded}'))"
    if out_dir is not None and not str(python_exe).isascii():
        try:
            relative = os.path.relpath(python_exe, out_dir)
        except ValueError:  # another drive
            relative = ""
        if relative and relative.isascii():
            # A line holding %variables% must stay under 8191 characters and the payload alone is longer, so
            # Python reads it from this file, where nothing runs it. Delayed expansion would lift the limit but
            # eats every "!" in the arguments. %~dp0 is only right for a quoted `"hermes"` inside a called label.
            # An update may replace this file while it runs, and cmd.exe then reads on at the old offset, so
            # nothing that starts Python may follow the payload. A bare `exit /b` would lose the exit code.
            lines = (
                "@echo off",
                "setlocal DisableDelayedExpansion",
                "call :here",
                f'"{_CMD_HERE}{relative}" -I -c "import sys; exec(open(sys.argv.pop(1), encoding=\'ascii\').readlines()[-1])"'
                f' "{_CMD_HERE}%~n0.cmd" %*',
                "exit /b %ERRORLEVEL%",
                ":here",
                'set "HERMES_CMD_DIR=%~dp0"',
                "exit /b",
                code,
            )
            return "\r\n".join(lines) + "\r\n"
    return (
        "@echo off\r\n"
        f'"{python_exe}" -I -c "{code}" %*\r\n'
    )


# This is the one fragment that differs in the v0.23.6 launcher recognized by Desktop.
_MODULE_EVICTION = """\
    # Same atomic-snapshot eviction as plugins_loader._evict_modules: a comprehension
    # walks the live dict and can race a concurrent import (#132259).
    for name in list(sys.modules):
        if name.split('.')[0] in ('hermes_cli', 'hermes_bootstrap', 'hermes_constants', 'pm'):
            sys.modules.pop(name, None)
"""


# A killed move can tear the repair's own code (``hermes_bootstrap``, ``hermes_cli``). With the
# marker still there, a launcher whose checkout import failed runs the copy of the repair that the
# updater published beside the marker (``update_cmd_commit.publish_recovery_closure``) once every
# file hashes to the blob id its manifest names; a missing, torn or foreign closure (or none, from
# an updater predating it) is rebuilt from git's objects at the marker's ``pre`` with the recorded
# git or an absolute PATH entry (never one from the current directory) and verified the same way.
# Stdlib plus that copy only, under the same claim and checkout lock (a live writer still refuses,
# which exits 1 with the repair's own reason), then a relaunch from the restored tree.
_CLOSURE_REPAIR = """\
def _hermes_closure_repair():
    import contextlib, hashlib, io, shutil, subprocess
    from pathlib import Path
    root = Path(__ROOT__)
    git = root / '.git'
    try:
        if git.is_file():
            text = git.read_text(encoding='utf-8-sig').strip()
            git = root / text[7:].strip() if text.startswith('gitdir:') else git
        fields = dict(line.partition('=')[::2] for line in (git / __MARKER__).read_text(encoding='utf-8-sig').splitlines())
    except OSError:
        return
    pre = fields.get('pre', '').strip()
    if not re.fullmatch('[0-9a-f]{40}|[0-9a-f]{64}', pre):
        return
    closure = git / __CLOSURE_DIR__ / pre
    files = (*__CLOSURE__, __INIT__)

    def blob_id(data):
        return hashlib.new('sha1' if len(pre) == 40 else 'sha256', b'blob %d\\0' % len(data) + data).hexdigest()

    def verified():
        try:
            listed = dict(line.split(' ', 1)[::-1] for line in (closure / __MANIFEST__).read_text(encoding='utf-8-sig').splitlines())
            return (set(listed) == set(files) and listed[__INIT__] == blob_id(b'')
                    and all(blob_id((closure / rel).read_bytes()) == oid for rel, oid in listed.items()))
        except (OSError, ValueError):
            return False

    if not verified():
        exe = fields.get('git', '').strip()
        if not (os.path.isabs(exe) and os.path.isfile(exe)):
            names = ('git.exe',) if os.name == 'nt' else ('git',)
            exe = next((os.path.join(d, n) for d in os.environ.get('PATH', '').split(os.pathsep) if os.path.isabs(d)
                        for n in names if os.path.isfile(os.path.join(d, n))), '')
        if not exe:
            return

        def git_out(*args):
            done = subprocess.run([exe, '--no-replace-objects', '-C', str(root), *args], capture_output=True, timeout=60,
                                  stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            if done.returncode != 0:
                raise OSError(done.stderr)
            return done.stdout

        staging = closure.with_name('.%s.%d.launch' % (pre, os.getpid()))
        try:
            ids = {}
            for entry in git_out('ls-tree', '-z', '--full-tree', pre, '--', *__CLOSURE__).split(b'\\0'):
                meta, _, rel = entry.decode('utf-8', 'replace').partition('\\t')
                if meta.split()[1:2] == ['blob']:
                    ids[rel] = meta.split()[2]
            blobs = {__INIT__: b''}
            for rel in __CLOSURE__:
                blobs[rel] = git_out('cat-file', 'blob', ids[rel])
                if blob_id(blobs[rel]) != ids[rel]:  # an object that inflates to bytes pre never had
                    raise OSError('%s does not hash to %s' % (rel, ids[rel]))
            blobs[__MANIFEST__] = ''.join('%s %s\\n' % (blob_id(data), rel) for rel, data in blobs.items()).encode('utf-8')
            for rel, data in blobs.items():
                (staging / rel).parent.mkdir(parents=True, exist_ok=True)
                (staging / rel).write_bytes(data)
            shutil.rmtree(closure, ignore_errors=True)
            os.replace(staging, closure)
        except (OSError, KeyError, subprocess.SubprocessError):
            pass
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        if not verified():
            return
""" + _MODULE_EVICTION + """\
    tree = os.path.normcase(os.path.realpath(root))
    sys.path[:] = [str(closure)] + [p for p in sys.path if p and os.path.normcase(os.path.realpath(p)) != tree
                                    and not os.path.normcase(os.path.realpath(p)).startswith(tree + os.sep)]
    sys.dont_write_bytecode = True
    said = io.StringIO()
    restored = False
    try:
        with contextlib.redirect_stderr(said):
            from hermes_cli import _early_recovery
            restored = _early_recovery.restore_interrupted_pull(root)
    except Exception as exc:
        said.write('hermes: the checkout cannot start after an interrupted `hermes update`, and it was not '
                   'repaired: %s\\n' % (exc,))
    if restored:
        sys.stderr.write('hermes: the checkout could not start after an interrupted `hermes update`; '
                         'repaired it with the recovery code saved before the update.\\n' + said.getvalue())
        _early_recovery.relaunch_after_restore()
    sys.stderr.write(said.getvalue() or 'hermes: the checkout cannot start after an interrupted `hermes update`; '
                     'launch again once the update that owns it finishes.\\n')
    raise SystemExit(1)
"""


def _launcher_script(name: str, repo_root: Path, dependencies: Path | None) -> str:
    module, func = ENTRY_POINTS[name]
    # Profile boot repairs shared launchers: their default must stay at the
    # install's dependency root, not whichever profile triggered publication.
    #
    # The launch-time repair of a checkout a killed update left torn (``hermes_bootstrap`` ->
    # ``_early_recovery.restore_interrupted_pull``) runs before ANY other checkout module is
    # imported: a merge killed while writing ``hermes_constants.py`` must not stop every launch
    # before the repair. The default-home pin (which needs ``hermes_constants``) happens inside
    # ``hermes_bootstrap`` right after the repair (``_PIN_DEFAULT_HOME``), and here again for a
    # bootstrap that predates that hook.
    root = str(repo_root.resolve())
    from hermes_cli._early_recovery import (
        INTERRUPTED_PULL_MARKER,
        RECOVERY_CLOSURE,
        RECOVERY_CLOSURE_DIR,
        RECOVERY_CLOSURE_INIT,
        RECOVERY_CLOSURE_MANIFEST,
    )

    closure_repair = (_CLOSURE_REPAIR.replace("__MARKER__", repr(INTERRUPTED_PULL_MARKER))
                      .replace("__CLOSURE_DIR__", repr(RECOVERY_CLOSURE_DIR))
                      .replace("__MANIFEST__", repr(RECOVERY_CLOSURE_MANIFEST))
                      .replace("__INIT__", repr(RECOVERY_CLOSURE_INIT))
                      .replace("__CLOSURE__", repr(RECOVERY_CLOSURE))
                      .replace("__ROOT__", repr(root)))  # last: a path is never re-substituted
    return (
        # The repair's own stdlib, bound before the checkout root goes on sys.path: a stdlib-named
        # file in the tree must not run in its place ahead of the closure's verification. The first
        # line stays the shape gateway.status._BOOTSTRAPS recognises as this launcher (#124318).
        "import os, re, sys\n"
        "import contextlib, hashlib, io, pathlib, shutil, subprocess\n"
        "os.environ.pop('PYTHONHOME', None)\n"
        "os.environ.pop('PYTHONPATH', None)\n"
        f"sys.path.insert(0, {root!r})\n"
        + closure_repair +
        "if sys.argv[1:2] == ['--print-runtime-command']:\n"
        "    sys.dont_write_bytecode = True\n"
        "    from pathlib import Path\n"
        "    try:\n"
        "        from hermes_cli import _early_recovery\n"
        "    except Exception as exc:\n"
        "        if _hermes_closure_repair() or not isinstance(exc, ImportError):\n"
        "            raise\n"
        "        _early_recovery = None  # a tree without the repair: the imports below report real damage\n"
        f"    if _early_recovery is not None and _early_recovery.restore_interrupted_pull(Path({root!r})):\n"
        "        _early_recovery.relaunch_after_restore()\n"
        "    from hermes_constants import get_default_hermes_root\n"
        "    os.environ['HERMES_HOME'] = os.environ.get('HERMES_HOME') or str(get_default_hermes_root())\n"
        "    from hermes_cli._launchers import print_runtime_command\n"
        f"    print_runtime_command(Path({root!r}), sys.argv[2:])\n"
        "    sys.exit(0)\n"
        f"sys.{PIN_DEFAULT_HOME_FLAG} = True\n"
        "try:\n"
        "    import hermes_bootstrap\n"
        "except Exception:\n"
        "    _hermes_closure_repair()\n"
        "    raise\n"
        "if not os.environ.get('HERMES_HOME'):\n"
        "    from hermes_constants import get_default_hermes_root\n"
        "    os.environ['HERMES_HOME'] = str(get_default_hermes_root())\n"
        "if sys.argv[1:2] == ['--run-module']:\n"
        "    import runpy\n"
        "    if len(sys.argv) < 3: sys.exit('hermes: --run-module needs a module')\n"
        "    module = sys.argv.pop(2)\n"
        "    del sys.argv[1]\n"
        "    runpy.run_module(module, run_name='__main__', alter_sys=True)\n"
        "    sys.exit(0)\n"
        f"from {module} import {func}\n"
        "sys.argv[0] = re.sub(r'(-script\\.pyw|\\.exe)?$', '', sys.argv[0])\n"
        f"sys.exit({func}())\n"
    )


def _write_shell(target: Path, command: list[str]) -> Path | None:
    body = f'#!/bin/sh\nexec {shlex.join(command)} "$@"\n'
    try:
        if not target.is_symlink() and target.read_bytes() == body.encode("utf-8"):
            if os.access(target, os.X_OK):
                return target
    except OSError:
        pass

    def write(staging: Path) -> None:
        staging.write_text(body, encoding="utf-8", newline="\n")
        staging.chmod(0o755)

    return _write_atomic(target, write)


def _mint_shell_launcher(name: str, out_dir: Path, python_exe: Path, script: str) -> Path | None:
    return _write_shell(out_dir / name, [str(python_exe), "-I", "-c", script])


def _shell_tokens(target: Path, *, strict_io: bool) -> list[str]:
    # _write_shell quotes literal paths. Translating CR or CRLF inside quotes
    # would point the forwarder at a different checkout.
    try:
        with target.open(encoding="utf-8-sig", newline="") as stream:
            return shlex.split(stream.read(), comments=True)
    except OSError:
        if strict_io:
            raise
        return []
    except (UnicodeError, ValueError):
        return []


def _owns_launcher(target: Path, root: Path, *, strict_io: bool = False) -> bool:
    """Recognize our old source/venv launchers, never a mere mention in a comment.

    Destructive GC opts into I/O errors instead of silently treating a live
    launcher as absent; the default preserves legacy publication behavior.
    """
    if target.is_symlink():
        return target.resolve().is_relative_to(root)
    tokens = _shell_tokens(target, strict_io=strict_io)
    paths = {str(root / p) for p in (
        "hermes", "run_agent.py", "venv/bin/python", "venv/bin/python3",
        "venv/bin/hermes",
        ".hermes/bin/hermes", ".hermes/bin/hermes-acp",
    )}
    # Current store launchers pass this Python bootstrap as one shell argument.
    bootstrap = f"sys.path.insert(0, {str(root)!r})"
    if paths.intersection(tokens) or any(bootstrap in token for token in tokens):
        return True
    # The historical updater wrote ACP as a sibling-hermes forwarder. Adopt
    # it only when that sibling demonstrably belongs to this installation.
    # GC probes the sibling independently, including its type and absence.
    if target.name == "hermes-acp" and not strict_io:
        sibling = target.with_name("hermes")
        return (tokens == ["exec", str(sibling), "acp", "$@"]
                and _owns_launcher(sibling, root))
    return False


def _may_replace_launcher(target: Path) -> bool:
    """A system wrapper can dispatch to this install without being this user's to replace.

    In a directory the user owns (~/.local/bin after one `sudo` run) every entry is.
    """
    return not hasattr(os, "geteuid") or os.geteuid() in (
        0, target.lstat().st_uid, target.parent.stat().st_uid)


def _publish_conveniences(root: Path, out_dir: Path, names, *, create: bool = True) -> dict[Path, bool]:
    """User-bin commands forward to durable local launchers, not a Python pin.

    Maps each command that starts this install to whether it was rewritten. One that
    belongs to another account stays as it is and still counts: it is not a failure.
    """
    if create:
        out_dir.mkdir(parents=True, exist_ok=True)
    elif not out_dir.is_dir():
        return {}
    published = {}
    for name in names:
        target = out_dir / name
        if not create or target.exists() or target.is_symlink():
            if not _owns_launcher(target, root):
                continue
            if not _may_replace_launcher(target):
                import logging

                logging.getLogger(__name__).warning("%s belongs to another account; left as it is", target)
                published[target] = False
                continue
        before = target.lstat().st_mtime_ns if target.exists() or target.is_symlink() else None
        command = ([str(root / ".hermes/bin/hermes"), "--run-module", "run_agent"]
                   if name == "hermes-agent" else [str(root / ".hermes/bin" / name)])
        if _write_shell(target, command) is None:
            raise OSError(f"could not publish launcher {target}")
        published[target] = before != target.lstat().st_mtime_ns
    return published


def stage_launcher(name: str, repo_root: Path, out_dir: Path) -> Path | None:
    """Publish one launcher bound to store Python, or refuse missing tools."""
    repo_root = Path(repo_root)
    # A launcher outlives the process that writes it, so the inherited
    # runtime override must not displace the tree's own interpreter.
    store_python = resolve_store_python(repo_root, publication=True)
    if store_python is not None:
        had_cmd = (Path(out_dir) / f"{name}.cmd").exists()
        path = mint_launcher(name, repo_root, out_dir, store_python, None)
        if path is None:
            return None
        # Any publication collects copies retired by an earlier one, whatever
        # launcher form it writes now (distlib may be back since).
        _collect_retired(Path(out_dir) / f"{name}.exe")
        if path.suffix == ".cmd":
            # cmd.exe prefers .exe. An older launcher must not shadow the
            # newly published command when distlib is unavailable.
            if not _retire_exe(Path(out_dir) / f"{name}.exe"):
                if not had_cmd:
                    with suppress(OSError):
                        path.unlink()
                return None
        return path
    return None


def _command_link_dir() -> Path:
    """The shared directory ``hermes doctor --fix`` publishes a store launcher into directly
    (``hermes_cli.doctor_platform._check_command_installation`` resolves it the same way):
    ``$PREFIX/bin`` on Termux, elsewhere the user's ``~/.local/bin``."""
    prefix = os.environ.get("PREFIX", "")
    if prefix and is_termux():
        return Path(prefix) / "bin"
    return Path.home() / ".local" / "bin"


def _collect_retired(exe: Path) -> None:
    """Delete aside copies of ``exe`` whose process has since exited: ours
    (``.<pid>.deleteme``) and distlib's own (``.deleteme``)."""
    for leftover in exe.parent.glob(f"{exe.name}*.deleteme"):
        with suppress(OSError):
            leftover.unlink()


def _retire_exe_aside(exe: Path) -> tuple[Path | None, bool]:
    """Rename a running ``exe`` to a PID-unique ``.deleteme`` aside copy.

    Returns ``(aside_path, sharing_violation)``. Picking an unused suffix avoids
    colliding with a lingering ``<name>.exe.deleteme`` still mapped by another
    process (which breaks distlib's fixed ``.deleteme`` name).
    """
    pid = os.getpid()
    for index in range(16):
        suffix = f".{pid}.deleteme" if index == 0 else f".{pid}.{index}.deleteme"
        aside = exe.with_name(f"{exe.name}{suffix}")
        if aside.exists():
            continue
        try:
            os.replace(exe, aside)
            return aside, False
        except OSError as exc:
            return None, getattr(exc, "winerror", None) == _WINERROR_SHARING_VIOLATION
    return None, False


def _retire_exe(exe: Path) -> bool:
    """Remove ``exe``; a running one is renamed aside instead.

    Windows refuses to delete a mapped image but allows renaming it, and the
    launcher a Python repin has to retire is usually the one running
    ``hermes update`` (or the launch retrying its owed launcher step), so a
    plain unlink left every repinned update owing launchers -- and the install
    stamp -- forever. The aside copy goes on the next publication once its
    process has exited."""
    try:
        exe.unlink(missing_ok=True)
        return True
    except OSError:
        pass
    aside, _ = _retire_exe_aside(exe)
    if aside is None:
        return False
    with suppress(OSError):
        aside.unlink()
    return True


def _first_token(line: str) -> Path | None:
    """First whitespace-delimited token of *line*, honoring one quote pair.

    The published launchers always carry the interpreter as the first token
    (quoted only when the path holds spaces), so full shell lexing — which
    would also eat Windows backslashes as escapes — is the wrong tool."""
    text = line.strip()
    if not text:
        return None
    if text[0] in "\"'":
        end = text.find(text[0], 1)
        if end == -1:
            return None
        return Path(text[1:end])
    return Path(text.split(None, 1)[0])


def _launcher_python(target: Path, *, strict_io: bool = False) -> Path | None:
    """Embedded interpreter of an existing launcher, else None.

    Fail-open by default for republishing; destructive GC requests strict I/O.
    """
    try:
        data = Path(target).read_bytes()
    except OSError:
        if strict_io:
            raise
        return None
    line: str | None = None
    suffix = Path(target).suffix.lower()
    if suffix == ".exe":
        # distlib native launcher: loader stub, "#!<python> -I" shebang, zip.
        # The shebang follows the loader's last NUL byte. distlib leaves
        # ScriptMaker.executable unquoted, and a Windows path may hold a space
        # or "#!", so take the whole line up to " -I".
        from zipfile import BadZipFile, ZipFile
        try:
            # ZipFile can translate a failed end-of-directory seek into
            # BadZipFile. GC must distinguish disk errors from foreign files.
            with ZipFile(BytesIO(data) if strict_io else target) as archive:
                prefix = data[:archive.infolist()[0].header_offset]
        except OSError:
            if strict_io:
                raise
            return None
        except (BadZipFile, IndexError):
            return None
        start = prefix.find(b"#!", prefix.rfind(b"\0") + 1)
        shebang = prefix[start + 2:].rstrip(b"\r\n") if start != -1 else b""
        if not shebang.endswith(b" -I") or b"\n" in shebang:
            return None
        try:
            return Path(shebang[:-3].decode("utf-8").strip('"'))
        except UnicodeDecodeError:
            return None
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            return None
        if suffix == ".cmd":
            lines = text.splitlines()
            # "@echo off", then '"<python>" -I -c "<code>" %*'. The file's
            # own \r\n pair gains a translated extra \r on Windows writes,
            # so the command may sit past a blank line — never assume its index.
            line = next((entry for entry in lines[1:] if entry.strip()), None)
            if line is None:
                return None
            # The non-ASCII form (_cmd_launcher_body) has setup lines before its command.
            own = f'"{_CMD_HERE}'
            relative = next((entry.removeprefix(own).partition('"')[0] for entry in lines if entry.startswith(own)), None)
            if relative is not None:
                return Path(os.path.normpath(os.path.join(os.path.dirname(target), relative)))
        else:
            import re

            # A quoted POSIX filename can contain any line separator. Keep the
            # complete command so splitting lines cannot truncate its first token.
            command = re.search(r"^exec (.*)", text, re.MULTILINE | re.DOTALL)
            if command is None:
                return None
            # The writer quotes with shlex.join, which splices an apostrophe in as
            # '"'"', so read the first token the way sh does. Only the first: the
            # rest of the command opens a multi-line -c argument.
            lexer = shlex.shlex(command[1], posix=True)
            lexer.whitespace_split = True
            try:
                token = lexer.get_token()
            except ValueError:
                return None
            return Path(token) if token else None
    try:
        return _first_token(line)
    except OSError:
        if strict_io:
            raise
        return None
    except ValueError:
        return None


def _launcher_forwards_to(target: Path, *, strict_io: bool = False) -> Path | None:
    """The launcher a POSIX forwarder hands off to, else None.

    Only the form ``_write_shell`` gives the convenience commands of ``_publish_conveniences``
    counts: ``exec <absolute path> ...``. Anything else, a command found on PATH included,
    names no file to follow. The form ``_mint_shell_launcher`` writes through it, ``exec
    <python> -I -c <script>``, names an interpreter, which is no launcher to follow. Fail-open
    by default; destructive GC requests strict I/O.
    """
    tokens = _shell_tokens(Path(target), strict_io=strict_io)
    if target.name not in POSIX_CONVENIENCES or tokens[:1] != ["exec"] or len(tokens) < 3:
        return None
    launcher = Path(tokens[1])
    agent = target.name == "hermes-agent"
    name = "hermes" if agent else target.name
    args = ["--run-module", "run_agent", "$@"] if agent else ["$@"]
    if launcher.is_absolute() and launcher.parts[-3:] == (".hermes", "bin", name) and tokens[2:] == args:
        return launcher
    return None


def _launcher_checkout(target: Path, *, strict_io: bool = False, data: bytes | None = None) -> Path | None:
    """Checkout an existing Windows launcher starts, else None.

    Reads the script ``_launcher_script`` wrote: the ``__main__.py`` of the
    distlib executable, or the base64 payload of the ``.cmd`` fallback. Its
    first ``sys.path.insert`` names the checkout.
    """
    import ast
    import base64
    import re
    from zipfile import BadZipFile, ZipFile

    try:
        if Path(target).suffix.lower() == ".exe":
            source = BytesIO(data if data is not None else target.read_bytes()) if strict_io else target
            with ZipFile(source) as archive:
                script = archive.read("__main__.py").decode("utf-8")
        else:
            encoded = re.search(r"exec\(base64\.b64decode\('([A-Za-z0-9+/=]+)'\)\)",
                                Path(target).read_text(encoding="utf-8-sig"))
            if encoded is None:
                return None
            script = base64.b64decode(encoded[1], validate=True).decode("utf-8")
        inserted = re.search(r"""^sys\.path\.insert\(0, ('(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")\)\r?$""",
                             script, re.MULTILINE)
        return Path(ast.literal_eval(inserted[1])) if inserted else None
    except OSError:
        if strict_io:
            raise
        return None
    except (BadZipFile, KeyError, ValueError, SyntaxError):
        # binascii.Error and UnicodeDecodeError are ValueErrors.
        return None


def _shell_launcher_checkout(target: Path, *, strict_io: bool = False) -> Path | None:
    """Checkout an existing POSIX shell launcher starts, else None.

    The wrapper ``_mint_shell_launcher`` wrote carries the bootstrap script as one ``-c``
    argument of its ``exec`` line; its ``sys.path.insert(0, '<checkout>')`` names the checkout
    the way ``_launcher_checkout`` reads it from the Windows forms.
    """
    import ast

    tokens = _shell_tokens(Path(target), strict_io=strict_io)
    inserted = "sys.path.insert(0, "
    if len(tokens) != 6 or tokens[0] != "exec" or tokens[2:4] != ["-I", "-c"] or tokens[5] != "$@":
        return None
    script = tokens[4]
    line = next((entry for entry in script.splitlines() if entry.startswith(inserted)), None)
    if line is None or not line.endswith(")"):
        return None
    try:
        checkout = ast.literal_eval(line[len(inserted):-1])
    except (ValueError, SyntaxError):
        return None
    return Path(checkout) if isinstance(checkout, str) else None


def _launcher_of_another_checkout(directory: Path, root: Path) -> Path | None:
    """A working command in *directory* that starts a checkout other than *root*, else None.

    Only the file Windows runs counts: PATHEXT resolves ``.exe`` before
    ``.cmd``. A launcher whose checkout or interpreter is gone does not count,
    and neither does one this module cannot read.
    """
    for name in WINDOWS_BIN_LAUNCHERS:
        try:
            runs = next((target for target in (directory / f"{name}.exe", directory / f"{name}.cmd")
                         if target.is_file()), None)
            if runs is None:
                continue
            checkout, python = _launcher_checkout(runs), _launcher_python(runs)
            if (checkout is not None and python is not None and checkout != root
                    and checkout.is_dir() and python.is_file()):
                return runs
        except OSError:
            continue
    return None


def _is_home_checkout(root: Path, store: Path) -> bool:
    """Is *root* the checkout the default data root was installed with?

    That checkout sits at ``<home>/<checkout>`` and runs ``<home>/tools``. The
    layout alone is not proof: a root that only borrows the checkout can match
    it through HERMES_RUNTIME_DIR=<home>/tools, so the home must also own it.
    """
    from hermes_constants import get_default_hermes_root
    home = get_default_hermes_root().resolve()
    return (root.parent == home and store.resolve() == (home / "tools").resolve()
            and owning_home_root(root) is None)


def _kept_shared_launcher(name: str, local: Path, store: Path, own: Path | None) -> Path | None:
    """Existing checkout launcher already bound outside this root's store.

    Checkout launchers are shared by every HERMES_HOME; a launch under one
    data root must never repoint them at another root's interpreter (#123238):
    once that root is deleted, every hermes breaks. Keep the file when it
    execs a live interpreter outside *store*. Missing launchers, dead
    interpreters and same-store repins still publish. A launcher whose
    interpreter is gone is never left in front of a kept one: PATHEXT resolves
    the ``.exe`` first, so the kept ``.cmd`` would not be the file that runs."""
    if own is None:
        # No interpreter recorded for this root: nothing says whether the
        # launcher is ours, and callers read the returned count as success, so
        # a keep here would report a half-finished store as healthy.
        return None
    candidates = [local / name] if not _is_windows() else [local / f"{name}.exe", local / f"{name}.cmd"]
    dead: list[Path] = []
    for target in candidates:
        try:
            present = target.is_file() or target.is_symlink()
        except OSError:
            continue
        if not present:
            continue
        python = _launcher_python(target)
        if python is None or python == own:
            continue
        if not python.is_file():
            dead.append(target)
            continue
        try:
            # Resolve the store's directories, not the interpreter: a store
            # Python may link to one shared outside it.
            store_dir = store.resolve()
            foreign = not any(parent.resolve() == store_dir for parent in python.parents)
        except (OSError, RuntimeError, ValueError):
            continue
        if foreign:
            for stale in dead:
                # cmd.exe picks the .exe first; leaving a dead one would run
                # instead of the command just kept. stage_launcher drops the
                # same shadow when it has to mint a .cmd.
                try:
                    stale.unlink(missing_ok=True)
                except OSError:
                    pass
            return target
    return None


def ensure_install_launchers(repo_root: Path, out_dir: Path) -> list[str]:
    """Publish exact-install commands; conveniences follow them across Python repins."""
    root = Path(repo_root).resolve()
    local = root / ".hermes" / "bin"
    local.mkdir(parents=True, exist_ok=True)
    store = store_root(root)
    own = resolve_store_python(root)
    # The checkout this data root was installed with always republishes, which
    # also heals an install that an earlier foreign launch already rebound.
    owner = _is_home_checkout(root, store)
    written = []
    for name in WINDOWS_BIN_LAUNCHERS:
        # ponytail: one guard here covers every caller (launch, sync, repair,
        # install); per-home outputs below stay unguarded. Upgrade to a stamped
        # owning store if shared checkouts ever need cross-home repins.
        kept = None if owner else _kept_shared_launcher(name, local, store, own)
        if kept is not None:
            written.append(str(kept))
            continue
        if (path := stage_launcher(name, root, local)) is not None:
            written.append(str(path))
    if Path(out_dir).resolve() == local.resolve():  # a linked .hermes or bin: the same directory
        return written
    if len(written) != len(WINDOWS_BIN_LAUNCHERS):
        return []
    if not _is_windows():
        return [str(path) for path in _publish_conveniences(root, Path(out_dir), WINDOWS_BIN_LAUNCHERS)]
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    return [str(path) for name in WINDOWS_BIN_LAUNCHERS
            if (path := stage_launcher(name, root, Path(out_dir))) is not None]


def expose_cli(project_root: Path | None = None, *, create: bool = True) -> dict:
    """Repair PATH conveniences without taking over another installation's files.

    macOS CLI-first launches link the bundle's signed shims directly; Electron
    need not have run. Source installs converge on the store launcher owner.
    POSIX shell rc registration remains installer-owned. On Windows the User
    PATH entry is repaired only for the home new consoles use (owns_user_path).

    Before dependency sync succeeds, create=False maintains only commands we
    already own, without loading application config or enabling new exposure.
    """
    # Resolved before the platform branch: the Windows path needs it too.
    from pm.paths import install_root

    root = Path(project_root or install_root()).resolve()
    if _is_windows():
        # The installer stages the user-facing commands into $HERMES_HOME\bin
        # and registers that directory in the User PATH. An update skipped both
        # (this used to answer "windows-installer-owned"), so a machine updated
        # from a release predating that convention kept the old
        # venv\Scripts entry and never converged on it. Mirror the installer.
        return _expose_windows_user_bin(root, create=create)
    if create:
        try:
            from hermes_cli.config import load_config
        except ImportError:
            # Installers expose after sync; never invent a config reader here.
            return {"ok": True, "skipped": "config-unavailable"}
        cli_cfg = (load_config() or {}).get("cli", {})
        if isinstance(cli_cfg, dict) and not cli_cfg.get("expose_on_path", True):
            return {"ok": True, "skipped": "config-disabled"}
    from hermes_cli.steward import read_install_stamp

    if _is_bundled_payload(root):
        if create and sys.platform == "darwin":
            return _symlink_sealed_launchers(root.parent / "bin")
        return {"ok": True, "skipped": "bundle-owns-launchers"}
    if read_install_stamp(root).get("updateMechanism") == "external":
        return {"ok": True, "skipped": "externally-owned"}
    if resolve_store_python(root, publication=True) is None:
        return {"ok": True, "skipped": "no-store-python"}
    try:
        local = root / ".hermes" / "bin"
        if len(ensure_install_launchers(root, local)) != len(WINDOWS_BIN_LAUNCHERS):
            return {"ok": False, "error": "source launcher publication failed"}
        dirs = {Path.home() / ".local" / "bin": create}
        # Repair existing FHS/custom-home exposure, but never create new global
        # entries or reclaim a convenience that was repointed to another root.
        from hermes_constants import get_default_hermes_root
        for directory in (get_default_hermes_root() / "bin", FHS_BIN):
            hermes = directory / "hermes"
            if directory not in dirs and (not create or _owns_launcher(hermes, root)):
                # Beside another account's hermes, repair the commands that are ours but add none.
                dirs[directory] = create and _may_replace_launcher(hermes)
        written = []
        for directory, add in dirs.items():
            published = _publish_conveniences(root, directory, POSIX_CONVENIENCES, create=add)
            written.extend(path.name for path, changed in published.items() if changed)
        return {"ok": True, "written": written}
    except OSError as exc:
        return {"ok": False, "error": str(exc)}


_TOKEN_DUPLICATE = 0x0002
_TOKEN_QUERY = 0x0008


def _new_console_environment() -> dict[str, str] | None:
    """The environment Windows gives a new process of this user, or None.

    CreateEnvironmentBlock builds it from the user's stored variables
    (HKCU\\Environment, the profile folders, the system variables) and ignores
    this process's environment. A sandbox that overrides HERMES_HOME or
    LOCALAPPDATA for its own processes does not change the result. Names are
    upper-cased because Windows compares them case-insensitively.
    """
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    userenv = ctypes.WinDLL("userenv", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    advapi32.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    userenv.CreateEnvironmentBlock.argtypes = [ctypes.POINTER(ctypes.c_void_p), wintypes.HANDLE, wintypes.BOOL]
    userenv.DestroyEnvironmentBlock.argtypes = [ctypes.c_void_p]

    token = wintypes.HANDLE()
    if not advapi32.OpenProcessToken(kernel32.GetCurrentProcess(), _TOKEN_QUERY | _TOKEN_DUPLICATE,
                                     ctypes.byref(token)):
        return None
    block = ctypes.c_void_p()
    try:
        if not userenv.CreateEnvironmentBlock(ctypes.byref(block), token, False):
            return None
        return _read_environment_block(block.value)
    finally:
        if block.value:
            userenv.DestroyEnvironmentBlock(block)
        kernel32.CloseHandle(token)


def _read_environment_block(address: int) -> dict[str, str]:
    """Parse a Windows environment block: NUL-terminated UTF-16 ``NAME=value`` entries, then an empty one.

    The cursor advances by UTF-16 code units, not Python characters: a value
    holding a character outside the Basic Multilingual Plane (an emoji) takes
    two units and one character.
    """
    import ctypes

    environ: dict[str, str] = {}
    cursor = address
    while entry := ctypes.wstring_at(cursor):
        name, _, value = entry.partition("=")
        if name:  # "=C:=C:\..." entries carry per-drive directories, not variables
            environ[name.upper()] = value
        cursor += len(entry.encode("utf-16-le", "surrogatepass")) + ctypes.sizeof(ctypes.c_wchar)
    return environ


def new_console_hermes_root() -> Path | None:
    """The Hermes root that a newly opened console resolves, or None when Windows cannot say."""
    from hermes_constants import hermes_root_for_environment

    environ = _new_console_environment()
    return None if environ is None else hermes_root_for_environment(environ)


def owns_user_path(root: Path) -> bool:
    """May ``root`` put its commands on the User PATH?

    Every console the user opens reads the User PATH, so only the root that
    new consoles resolve may register there. A custom root qualifies only when
    HERMES_HOME is stored as a user variable. A process whose own HERMES_HOME,
    LOCALAPPDATA or USERPROFILE override selects a different root (a review
    sandbox, a test home, a suffixed data directory) gets False. So does any
    root when Windows cannot report the console environment.
    """
    console_root = new_console_hermes_root()
    if console_root is not None and (
        os.path.normcase(os.path.realpath(root)) == os.path.normcase(os.path.realpath(console_root))
    ):
        return True
    import logging

    logging.getLogger(__name__).info(
        "User PATH left unchanged: new consoles use %s, not %s",
        console_root or "an unknown Hermes home", root)
    return False


def _merge_user_path(existing: str, entry: str) -> str | None:
    """``entry`` first, or None when the PATH already names it.

    Windows paths are case-insensitive and may carry a trailing separator, so
    compare that way rather than by exact string.
    """
    wanted = entry.rstrip("\\/")
    parts = [part for part in (existing or "").split(";") if part]
    if any(part.rstrip("\\/").casefold() == wanted.casefold() for part in parts):
        return None
    return ";".join([entry, *parts])


def _register_windows_user_path(entry: Path) -> str:
    """Put ``entry`` on the User PATH. Returns 'present' or 'added'.

    Preserves the stored value type: install.ps1 writes expandable entries
    (``%LOCALAPPDATA%\\...``), and rewriting the value as a plain string would
    freeze those.
    """
    import winreg  # type: ignore

    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment", 0,
                        winreg.KEY_QUERY_VALUE | winreg.KEY_SET_VALUE) as key:
        try:
            current, kind = winreg.QueryValueEx(key, "Path")
        except FileNotFoundError:
            current, kind = "", winreg.REG_EXPAND_SZ
        merged = _merge_user_path(str(current), str(entry))
        if merged is None:
            return "present"
        if kind not in (winreg.REG_SZ, winreg.REG_EXPAND_SZ):
            kind = winreg.REG_EXPAND_SZ
        winreg.SetValueEx(key, "Path", 0, kind, merged)
    _broadcast_environment_change()
    return "added"


def _broadcast_environment_change() -> None:
    """Tell running processes the environment changed (best effort)."""
    import ctypes

    try:
        ctypes.windll.user32.SendMessageTimeoutW(0xFFFF, 0x1A, 0, "Environment", 0x0002, 5000, None)  # type: ignore[attr-defined]
    except Exception:
        pass


def _expose_windows_user_bin(root: Path, *, create: bool) -> dict:
    """Windows twin of expose_cli's POSIX half.

    Stage the user-facing commands into ``$HERMES_HOME\\bin`` and register that
    directory in the User PATH -- the same two things scripts/install.ps1 does --
    so an update converges a machine installed under the older venv\\Scripts
    convention instead of leaving it there forever. The registration happens
    only when new consoles resolve this home (``owns_user_path``).

    Commands there that start another checkout which still exists stay in
    place unless *root* is the home's own checkout: a review tree or worktree
    started against the home leaves the installed ``hermes`` alone.
    """
    from hermes_constants import get_default_hermes_root

    directory = get_default_hermes_root() / "bin"
    try:
        if not create:
            # Bootstrap: repair only commands we already own, enable nothing new.
            published = _publish_conveniences(root, directory, WINDOWS_BIN_LAUNCHERS, create=False)
            return {"ok": True, "written": [path.name for path, changed in published.items() if changed]}
        if not _is_home_checkout(root, store_root(root)) and (
                other := _launcher_of_another_checkout(directory, root)) is not None:
            return {"ok": True, "skipped": f"{other} starts another checkout"}
        directory.mkdir(parents=True, exist_ok=True)
        written = ensure_install_launchers(root, directory)
        if len(written) != len(WINDOWS_BIN_LAUNCHERS):
            return {"ok": False, "error": "source launcher publication failed"}
        names = [Path(path).name for path in written]
        owed = _has_deferred_windows_launcher(root, directory)
        if not owns_user_path(directory.parent):
            # New consoles resolve another home; its launchers stay in its own bin.
            result = {"ok": True, "skipped": "User PATH belongs to the home new consoles use", "written": names}
        else:
            result = {"ok": True, "path": _register_windows_user_path(directory), "written": names}
        if owed:
            result["owed"] = True
        return result
    except OSError as exc:
        return {"ok": False, "error": str(exc)}


def _is_bundled_payload(root: Path) -> bool:
    """Is ``root`` a desktop bundle's agent payload? The stamp is the
    authority (payload marker / desktop-app distribution), never a
    sibling-directory sniff; a .git tree is a dev checkout regardless."""
    if (root / ".git").exists():
        return False
    from hermes_cli.steward import STEWARD_DESKTOP, read_install_stamp

    stamp = read_install_stamp(root)
    if not stamp:
        return False
    return bool(stamp.get("payload")) or stamp.get("distribution") == STEWARD_DESKTOP


def _symlink_sealed_launchers(payload_bin) -> dict:
    """Link ~/.local/bin/{hermes,hermes-agent,hermes-acp} at a sealed
    bundle's own prebuilt shims (macOS only).

    Symlinks, not copies: the shims are signed as part of the app bundle,
    and a copy would both orphan the signature's context and go stale on
    every app update — a symlink into the .app follows the bundle's
    content wherever Squirrel.Mac swaps it.

    Ownership guard mirrors expose_cli's wrapper logic: an existing
    entry is replaced only when it is ours — a symlink into THIS app
    bundle's payload — or missing/broken. A user's own `hermes` (pipx,
    another checkout's wrapper) is never touched.
    """
    link_dir = Path.home() / ".local" / "bin"
    payload_root = payload_bin.parent
    written: list[str] = []
    try:
        link_dir.mkdir(parents=True, exist_ok=True)
        for name in ("hermes", "hermes-agent", "hermes-acp"):
            source = payload_bin / name
            if not source.is_file():
                continue
            target = link_dir / name
            if target.is_symlink():
                current = os.readlink(target)
                if current == str(source):
                    continue  # already ours and current
                # Ours if it points into this payload (stale app path from
                # a previous version counts — resolve() of a dangling link
                # still yields the old path text) — or dangling entirely.
                points_into_payload = str(Path(current)).startswith(str(payload_root) + os.sep)
                if not points_into_payload and target.exists():
                    continue  # a live foreign link — user's arrangement
            elif target.exists():
                continue  # a real file we did not write — never clobber
            target.unlink(missing_ok=True)
            target.symlink_to(source)
            written.append(name)
    except OSError as exc:
        return {"ok": False, "error": str(exc)}
    return {"ok": True, "written": written, "mode": "sealed-symlinks"}


if __name__ == "__main__":
    import argparse

    if sys.argv[1:2] == ["--print-runtime-command"]:
        print_runtime_command(Path(__file__).resolve().parents[1], sys.argv[2:])
        raise SystemExit(0)

    parser = argparse.ArgumentParser(description="Publish source-install launchers.")
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    if resolve_store_python(repo_root, publication=True) is None:
        parser.exit(1, "hermes: store interpreter is missing; finish pm install before publishing launchers\n")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    written = ensure_install_launchers(repo_root, args.out_dir)
    if len(written) != len(ENTRY_POINTS):
        parser.exit(1, "hermes: launcher publication failed\n")
    print("\n".join(written))
