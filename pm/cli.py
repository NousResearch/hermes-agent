"""hermes pm: lock / install / repair / env / doctor / gc / bundle."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import subprocess
import sys
import time
import urllib.error
from collections.abc import Iterator
from pathlib import Path

from pm import termux_libs
from pm.install import _facts, _lockfile, _reclaim_set_aside, _store, ensure, stage_only
from pm.operations import lock_project
from pm.package import InstallError
from pm.paths import repo_root
from pm.registry import get_package, source_install_packages, tool_roots
from pm.store import ALL_TARGETS, current_target, hash_url
from pm.update import Resolved, resolve_package, reuse_index_responses


def cmd_lock(args) -> int:
    """No arguments: relock uv.lock from pyproject.toml. --bump: pin a tool in pm/lock.json."""
    if args.name is None:
        return _relock_project(repo_root())
    return _pin_tool(args)


def _relock_project(root: Path) -> int:
    """The contributor's one step after editing pyproject.toml.

    The same PM operations as `python -m pm.build_env --source . --check-lock`
    and `--lock-only`, so the exclude-newer quarantine and resolver settings
    cannot drift between the two entry points. No environment changes here:
    activation owns syncing, and a relock that also installed would hide
    which of the two failed.
    """
    import pm

    print("→ Checking uv.lock…", flush=True)
    try:
        # Quiet: stale is the expected case here, so uv's failure tail would
        # read like an error. An unreachable index fails the relock below too,
        # and that error names the index knobs.
        pm.check_project_lock(root, explicit=True, quiet=True)
    except InstallError:
        print("uv.lock is out of date with pyproject.toml; relocking", flush=True)
    else:
        print("✓ uv.lock is already current with pyproject.toml; nothing written")
        return 0
    before = _locked_extras(root)
    try:
        pm.lock_project(root, explicit=True)
    except InstallError as exc:
        print(f"✗ uv.lock refresh failed: {exc}")
        return 1
    print("✓ uv.lock updated from pyproject.toml")
    windows = sys.platform == "win32"
    activate = r". .\activate.ps1" if windows else "source ./activate"
    print(f"Next: re-source activation to sync the environments: {activate}")
    opt_in = _new_opt_in_extras(root, before)
    if opt_in:
        # Activation syncs [all] plus extras already recorded, and --test-extras
        # REPLACES the default rather than adding to it, so [all] stays listed.
        names = ",".join(["all", *opt_in])
        flag = f"-TestExtras '{names}'" if windows else f"--test-extras {names}"
        print(f"New extras outside [all] ({', '.join(opt_in)}) need: {activate} {flag}")
    print("Then commit pyproject.toml and uv.lock together.")
    return 0


def _locked_extras(root: Path) -> set[str]:
    """Extras the current uv.lock already resolves for the root project."""
    import tomllib

    try:
        with (root / "uv.lock").open("rb") as f:
            lock = tomllib.load(f)
        with (root / "pyproject.toml").open("rb") as f:
            name = tomllib.load(f)["project"]["name"]
    except (OSError, ValueError, KeyError):
        return set()
    for package in lock.get("package", ()):
        if package.get("name") == name:
            return set(package.get("metadata", {}).get("provides-extras", ()))
    return set()


def _new_opt_in_extras(root: Path, before: set[str]) -> list[str]:
    """Extras this relock introduced that the default [all] closure does not reach."""
    from pm.extras import droppable_extras

    return sorted(set(droppable_extras(root)) - before)


@reuse_index_responses()
def _pin_tool(args) -> int:
    """--bump <name> <version>: resolve every target's archives, hash them,
    write. A target with one archive pins the object; several pin a list.
    Target-independent urls collapse to one "any" artifact."""
    lockfile = _lockfile()
    package = get_package(args.name)
    artifacts: dict[str, object] = {}

    def pin(url: str) -> dict:
        print(f"    {url}")
        digest = package.known_sha256(args.version, url) or hash_url(url)
        print(f"      sha256 {digest}")
        return {"url": url, "sha256": digest}

    urls = {
        target: package.fetch_urls(args.version, target)
        for target in ALL_TARGETS
        if package.missing_reason(target) is None
    }
    distinct = {tuple(u) for u in urls.values()}
    if len(distinct) == 1:
        print("  any:")
        pinned = [pin(url) for url in next(iter(urls.values()))]
        artifacts["any"] = pinned[0] if len(pinned) == 1 else pinned
    else:
        for target, target_urls in urls.items():
            print(f"  {target}:")
            pinned = [pin(url) for url in target_urls]
            artifacts[target] = pinned[0] if len(pinned) == 1 else pinned
    lockfile.set_pin(args.name, args.version, artifacts)
    lockfile.save()
    print(f"pinned {args.name} {args.version} ({len(artifacts)} targets)")
    return _regenerate_bootstrap_pins(lockfile)


def _fmt_bytes(n: int) -> str:
    return f"{n / (1024 * 1024):.1f} MiB"


def _enable_vt(stream) -> bool:
    """A Windows console prints ESC as a glyph (`←[2K`) until its handle opts
    in to VT processing, and PowerShell hands children a console with VT off.
    NUL also reports isatty() but is no console, so it fails here too."""
    if sys.platform != "win32":
        return True
    import ctypes
    import msvcrt
    from ctypes import wintypes

    try:
        handle = msvcrt.get_osfhandle(stream.fileno())
    except (AttributeError, OSError, ValueError):
        return False
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    mode = wintypes.DWORD()
    if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
        return False
    vt = 0x0004  # ENABLE_VIRTUAL_TERMINAL_PROCESSING
    return bool(mode.value & vt or kernel32.SetConsoleMode(handle, mode.value | vt))


def _progress_stream():
    """Stream for in-place progress, or None off a terminal. Prefer stdout;
    fall back to stderr because activate.ps1 pipes stdout through Out-Host
    while stderr stays on the console."""
    for stream in (sys.stdout, sys.stderr):
        try:
            if stream.isatty() and _enable_vt(stream):
                return stream
        except (AttributeError, ValueError):
            continue
    return None


def _interactive() -> bool:
    return _progress_stream() is not None


def _live_progress(name: str):
    """Per-package progress for ensure(): download as % + MiB, unpack as a
    phase line. On a terminal the line redraws in place (~10 Hz); in a piped
    (CI) log each tick prints its own line, throttled to ~4 MiB steps so a
    slow line proves it's moving without flooding the log (a 1 MiB tick on a
    1.5 GiB model would be ~1,500 lines). ``finish()`` returns the cursor to
    a clean line so the caller's status glyph starts on its own row."""
    last = 0
    last_time = 0.0
    stream = _progress_stream()

    def write(line: str) -> None:
        if stream is not None:
            stream.write("\r\x1b[2K" + line)
            stream.flush()
        else:
            print(line, flush=True)

    def finish() -> None:
        if stream is not None:
            stream.write("\r\x1b[2K")
            stream.flush()

    def report(stage: str, done: int, total: int, label: str) -> None:
        nonlocal last, last_time
        if stage == "unpack":
            last = 0
            last_time = 0.0
            write(f"  {name}: unpacking{(' ' + label) if label else ''}")
            return
        if total <= 0:
            return
        if done < total:
            if stream is not None:
                now = time.monotonic()
                if now - last_time < 0.1:
                    return
                last_time = now
            elif done - last < 4 * 1024 * 1024:
                return
        last = done
        write(f"  {name}: {done / total * 100:5.1f}%  {_fmt_bytes(done)} / {_fmt_bytes(total)}")

    report.finish = finish  # type: ignore[attr-defined]
    return report


def _install_names(names: list[str], target: str | None = None, *, verify: bool = True) -> int:
    from pm.install import _install_operation

    failed = 0
    with _install_operation() as operation:
        for name in names:
            progress = _live_progress(name)
            try:
                if target is not None:
                    # Cross-target staging: publish the entry, touch no facts.
                    entry = stage_only(name, target)
                    print(f"✓ {name} (staged for {target}: {entry.name})")
                else:
                    ensure(name, explicit=True, verify=verify, progress=progress, _operation=operation)
                    if name == "python":
                        from hermes_cli.venv_sync import publish_launchers

                        publish_launchers(repo_root(), create=False)
                    progress.finish()
                    print(f"✓ {name}", flush=True)
            except InstallError as e:
                progress.finish()
                print(f"✗ {e}", flush=True)
                failed += 1
    return failed




def _install_flag_error(args, *, extras: list[str], cross_target, tools_only: bool,
                        trust_recorded: bool, test_environment) -> str | None:
    """The first incompatible flag combination, as its user-facing message."""
    if cross_target:
        if cross_target not in ALL_TARGETS:
            return f"unknown target {cross_target!r}; known: {', '.join(ALL_TARGETS)}"
        if not args.names:
            return "--target requires explicit package names"
    if test_environment is not None and (extras or cross_target or args.names or tools_only):
        return "--test-environment builds beside the default closure; it does not take names, --extra, --target, or --tools-only"
    if tools_only and (extras or cross_target or args.names):
        return "--tools-only installs the tool closure and then stops; it does not take names, --extra, or --target"
    if trust_recorded and (extras or cross_target or args.names):
        return "--trust-recorded installs the default closure and then stops; it does not take names, --extra, or --target"
    if extras and cross_target:
        return "--extra syncs this install's venv and cannot combine with --target"
    without = getattr(args, "without", None) or ()
    if without and (extras or cross_target or args.names):
        return "--without shapes the default closure; it does not take names, --extra, or --target"
    if without:
        from pm.defaults import default_package_names
        from pm.extras import droppable_extras

        unknown = _split_without(without)[2]
        if unknown:
            return (f"--without accepts only optional default packages ({', '.join(default_package_names())}) "
                    f"or extras outside [all] ({', '.join(droppable_extras(repo_root()))}); "
                    f"not {', '.join(unknown)}")
    return None


def _split_without(names) -> tuple[list[str], list[str], list[str]]:
    """Sort ``--without`` names into (default packages, droppable extras, unknown)."""
    from pm.defaults import canonical_default_name, default_package_names
    from pm.extras import current_name, droppable_extras

    packages, extras = set(default_package_names()), set(droppable_extras(repo_root()))
    split: tuple[list[str], list[str], list[str]] = ([], [], [])
    for name in names:
        package, name = canonical_default_name(name), current_name(name)
        bucket = 0 if package in packages else 1 if name in extras else 2
        split[bucket].append(package if bucket == 0 else name)
    return split


def _install_defaults(names: list[str], *, verify: bool) -> None:
    """Install the optional defaults; a failure warns and never fails the install.

    They are the browser and computer-use tools, not what Hermes needs to run:
    a Chromium download that fails behind a proxy must not abort an install
    whose required closure and venv are fine.
    """
    for name in names:
        if _install_names([name], verify=verify):
            print(f"⚠ optional {name} was not installed; its tools stay unavailable until "
                  f"`hermes pm install {name}` succeeds", flush=True)


def _install_python_environments(extras: list[str], *, sync: bool, test_environment) -> int:
    """Sync the venv and build the side test environment; return the failure count."""
    failed = 0
    if sync:
        from pm.install import sync_venv

        try:
            # Default the venv to the [all] feature set — the same thing
            # `hermes update` force-syncs on every run (update_cmd.py) and
            # the installers' old `--extra all` did. sync_venv unions, so
            # any lazy extras already recorded survive this; it only makes
            # a fresh bootstrap match what the first update would do. Before a selection is
            # recorded, sync_venv carries the main-era venv's extras too (pm.carried_extras).
            # A Nix package's variant chose its extras; [all] is a request only when the user names it.
            from pm.nix_admission import nix_package

            sync_venv(extras or ([] if nix_package() is not None else ["all"]), explicit=True)
            print(f"✓ venv{' +' + ' +'.join(extras) if extras else ''}")
        except InstallError as e:
            print(f"✗ {e}")
            failed += 1
    if test_environment is not None and not failed:
        from pm import check_project_lock
        from pm.testenv import ensure_testenv, parse_extras

        # Before the input stamps: they then cover this environment too, so
        # the shebang/run_tests.sh staleness check rebuilds it when it drifts.
        try:
            check_project_lock(repo_root(), explicit=True)
            ensure_testenv(repo_root(), parse_extras(test_environment))
            print("✓ test environment")
        except InstallError as e:
            print(f"✗ {e}")
            failed += 1
    return failed


def cmd_install(args) -> int:
    from pm.defaults import canonical_default_name

    # Old install logs print `hermes pm install agent-browser` as the browser opt-back-in.
    args.names = [canonical_default_name(name) for name in args.names or ()]
    cross_target = getattr(args, "target", None)
    # Source-install launchers require the store interpreter, even though
    # Python remains optional when provisioning individual tools.
    extras = list(dict.fromkeys(getattr(args, "extra", None) or ()))
    tools_only = bool(getattr(args, "tools_only", False))
    trust_recorded = bool(getattr(args, "trust_recorded", False))
    test_environment = getattr(args, "test_environment", None)
    error = _install_flag_error(args, extras=extras, cross_target=cross_target, tools_only=tools_only,
                                trust_recorded=trust_recorded, test_environment=test_environment)
    if error:
        print(f"✗ {error}")
        return 1
    from pm.nix_admission import nix_package

    # A Nix package's wrapper puts its pinned tools on PATH; only what the user names is PM's to fetch.
    owed = [] if nix_package() is not None else source_install_packages(_lockfile().names())
    names = args.names if args.names or extras else owed
    without = list(dict.fromkeys(getattr(args, "without", None) or ()))
    if without:
        from pm.defaults import record_declined
        from pm.install import decline_extras

        # Persisted before anything installs: later bare installs and
        # `hermes update` read the same record, so the opt-out sticks. A
        # dropped extra leaves the recorded selection at this install's sync.
        declined_packages, declined_extras, _ = _split_without(without)
        record_declined(add=declined_packages)
        decline_extras(declined_extras)
    defaults: list[str] = []
    if not (args.names or extras):
        from pm.defaults import default_packages

        defaults = default_packages(_lockfile().names())
    # Only the whole default closure verifies everything an activated shell
    # composes from, so only it advances the prologue's input stamps.
    full_closure = not (args.names or tools_only or cross_target)
    from pm.environments import activation_input_mtimes

    input_mtimes = activation_input_mtimes(repo_root()) if full_closure else {}
    # Tools before the venv. A bare `pm install` used to install tools and
    # sync the venv in one breath, so a native build (Windows ARM64 source
    # wheels) resolved compilers and git from the host PATH. Publish every
    # tool first and put it on PATH; sync only after that.
    from pm.testenv import developer_tools

    tool_names = [*(names if args.names else tool_roots(names)),
                  *(developer_tools(_lockfile().names()) if test_environment is not None else ())]
    if _install_names(tool_names, target=cross_target, verify=not trust_recorded):
        return 1
    if args.names and not cross_target:
        from pm.defaults import record_declined

        # Naming a declined default is the opt-back-in: updates carry it again.
        record_declined(remove=args.names)
    if not cross_target and (not args.names or tools_only):
        from pm.install import activate

        problems = activate(allow_incomplete=True)
        if problems:
            print(f"✗ tools not on PATH before venv sync: {'; '.join(problems)}", flush=True)
            return 1
    if tools_only:
        _install_defaults(defaults, verify=not trust_recorded)
        return 0
    failed = _install_python_environments(extras, sync=bool(extras or not args.names),
                                          test_environment=test_environment)
    # Defaults are optional and large (Chromium, cua-driver): fetch them
    # only once the venv, and on Windows ARM64 its build tools, succeeded.
    if not failed:
        _install_defaults(defaults, verify=not trust_recorded)
    if full_closure and not failed:
        from pm.environments import activation_inputs_dir, record_activation_inputs

        record_activation_inputs(activation_inputs_dir(repo_root()), input_mtimes, repo_root(),
                                 test_environment=test_environment is not None)
    return 1 if failed else 0


def cmd_env(args) -> int:
    from pm.install import env_for

    names = args.names or _lockfile().names()
    # Show only package exports, never the caller's environment (which can
    # contain credentials and is commonly pasted into support reports).
    print(json.dumps(env_for(*names, base_env={}), indent=2, sort_keys=True))
    return 0


def _doctor_staged_tool(package, lockfile, store, target, reason) -> int:
    from pm.build_operations import verified_tools
    from pm.package import Package

    name = package.name
    try:
        tools = verified_tools([name], source_store=store.root, target=target, lock=lockfile)
        if problem := Package.verify(package, tools.entries[name].path, target):
            raise InstallError(name, problem)
    except InstallError as exc:
        print(f"✗ {exc}")
        return 1
    print(f"- {name}: staged bytes verified; not runnable ({reason})")
    return 0


def cmd_doctor(args) -> int:
    from pm.install import _identity, _installed_location, sealed
    from pm.nix_admission import nix_package
    from pm.store import digest_matches

    nix = nix_package() is not None
    lockfile = _lockfile()
    shipped_facts = _facts() if sealed() else None
    target = current_target()
    bad = 0
    for name in lockfile.names():
        package = get_package(name)
        reason = package.missing_reason(target)
        if reason is not None:
            print(f"- {name}: n/a on {target} ({reason})")
            continue
        if shipped_facts is not None and (blocker := package.native_abi_reason(target)):
            store = _store()
            version = lockfile.version(name)
            if shipped_facts.get(name) is not None or (version and store.entry(package.store_entry(version, target)).exists()):
                bad += _doctor_staged_tool(package, lockfile, store, target, blocker)
                continue
        facts, store = _installed_location(package, lockfile, target) or (_facts(), _store())
        fact = facts.get(name)
        soft = package.is_optional(target) or package.internal
        identity = _identity(lockfile, name, target)
        if (
            fact is not None
            and identity is not None
            and ("target" not in fact or "artifacts" not in fact)
        ):
            # Legacy fact: pre-dates digest-bound identity; installed()
            # treats it as not installed and forces one reinstall.
            print(f"{'?' if soft else '✗'} {name}: legacy fact: no recorded identity, run `hermes pm install`")
            bad += 0 if soft else 1
            continue
        if fact is None and nix and not soft:
            print(f"- {name}: provided by the Nix package")
            continue
        if fact is None or not facts.installed(name, lockfile.version(name), store.root, identity):
            state = "not installed" if fact is None else "outdated"
            print(f"{'?' if soft else '✗'} {name}: {state}")
            bad += 0 if soft else 1
            continue
        entry = store.entry(fact["entry"])
        recorded = fact.get("digest")
        try:
            reason = package.verify(entry, target)
            tampered = not reason and recorded is not None and not digest_matches(entry, recorded)
        except OSError as exc:
            # One unreadable entry must not abort the walk: the packages
            # after it would go unreported, which is what doctor is for.
            print(f"✗ {name}: could not be verified: {exc}")
            bad += 1
            continue
        if reason:
            print(f"✗ {name}: installed but failed verification: {reason}")
            bad += 1
            continue
        if tampered:
            # Doctor is the expensive-path tool: re-hash the realized
            # bytes. Boot checks stay O(1) json compares.
            print(f"✗ {name}: realized bytes do not match recorded digest")
            bad += 1
            continue
        print(f"✓ {name} {fact['version']}")
    bad += _doctor_uv_cache(repair=getattr(args, "repair", False))
    return 1 if bad else 0


def _gc_resolve(path: Path) -> Path:
    """Only genuine absence can make a launcher path irrelevant to a sweep."""
    from pm.filesystem import native

    try:
        return Path(native(path.resolve(strict=True)))
    except (FileNotFoundError, NotADirectoryError):
        return Path(native(path.absolute()))


def _gc_store_homes(store_root: Path, inventory_link: Path | None) -> tuple[Path, set[Path]]:
    """Find publisher homes along the path to the selected store."""
    from pm import paths
    from pm.filesystem import native

    # Resolving a linked tools directory loses the home beside the link.
    # PM may already have resolved the override before constructing Store.
    spellings = {Path(native(store_root)).absolute()}
    store_root = _gc_resolve(store_root)
    if inventory_link is not None:
        selected = Path(native(paths.store_root()))
        if not inventory_link.is_absolute() or Path(native(inventory_link.resolve(strict=True))) != selected:
            raise OSError(f"Cannot verify linked store: {inventory_link}")
        if selected == store_root:
            spellings.add(inventory_link)
    override = os.environ.get("HERMES_RUNTIME_DIR")
    if override and _gc_resolve(Path(override)) == store_root:
        spellings.add(Path(native(Path(override).absolute())))
    homes = {store_root.parent}
    for spelling in spellings:
        homes.add(spelling.parent)
        if spelling != store_root:
            # A borrowed store may itself have been moved to another volume.
            homes.update(path.parent for path, _, last in _gc_components(spelling) if last)
    return store_root, homes


def _gc_launcher_entries(store_root: Path, inventory_link: Path | None = None) -> set[str]:
    """Inventory known publishers, then the siblings of launchers they reveal."""
    from hermes_cli._launchers import (
        FHS_BIN, POSIX_CONVENIENCES, WINDOWS_BIN_LAUNCHERS, _command_link_dir, _is_windows,
    )
    from hermes_constants import get_default_hermes_root
    from pm import paths

    root = _gc_resolve(paths.install_root())
    store_root, homes = _gc_store_homes(store_root, inventory_link)
    names = tuple(f"{name}{suffix}" for name in WINDOWS_BIN_LAUNCHERS for suffix in ("", ".cmd", ".exe"))
    managed = (get_default_hermes_root() / "bin", *(home / "bin" for home in sorted(homes)))
    candidates = dict.fromkeys((*managed, _command_link_dir()), names)
    if not _is_windows():
        # expose_cli uses ~/.local/bin even when doctor uses Termux's prefix.
        for directory in (*managed, Path.home() / ".local" / "bin", FHS_BIN):
            candidates[directory] = (*candidates.get(directory, ()), *POSIX_CONVENIENCES)

    known = {root, *_live_checkout_roots(root, homes)}
    discovered = set()
    scanned = set()
    components = set()
    # Only the initial inventory can add roots. In the second pass each
    # sibling can hold its own pin, but cannot extend a forwarder chain.
    for discover, checkouts in ((True, known), (False, discovered)):
        for checkout in sorted(checkouts):
            for directory in (checkout / ".hermes/bin", checkout / "bin"):
                candidates[directory] = (*candidates.get(directory, ()), *names)
        for target in _gc_launcher_targets(candidates):
            if target in scanned:
                continue
            scanned.add(target)
            reference = _gc_launcher_reference(target, root, discover=discover)
            if reference is None:
                continue
            checkout, referenced = reference
            if discover and checkout not in known:
                discovered.add(checkout)
            components.update(referenced)
        candidates.clear()
    # Match the directory entries GC actually removes, not their spelling in
    # a launcher (case, Unicode normalization, or a POSIX // anchor can differ).
    # Don't follow an unrelated store link to a shared external destination.
    if not components:
        return set()
    return {item.name for item in store_root.iterdir() if _file_id(item.lstat()) in components}


def _file_id(info: os.stat_result) -> tuple[int, int]:
    return info.st_dev, info.st_ino


def _gc_launcher_targets(candidates: dict[Path, tuple[str, ...]]) -> Iterator[Path]:
    """Probe only published names. Shared directories can hold unrelated unreadable tools."""
    for directory, commands in candidates.items():
        try:
            if _is_a(directory, stat.S_ISDIR):
                yield from (directory / name for name in commands)
        except OSError as exc:
            raise OSError(f"Cannot scan launcher directory: {directory}") from exc


def _is_a(path: Path, kind) -> bool:
    """Whether *path* exists and is of *kind* (``stat.S_ISDIR``, ``stat.S_ISREG``). A missing
    one is not: an optional directory was never created, and a removed launcher keeps nothing."""
    try:
        return kind(path.stat().st_mode)
    except FileNotFoundError:
        return False


def _checkout_is_dir(checkout: Path) -> bool:
    """Whether a recorded checkout still exists as a directory.

    ``Path.is_dir`` answers False as well when it cannot look, and a checkout this process cannot
    look at is not thereby gone: its launcher may still start on an entry of this store, so that
    raises instead of letting the sweep reclaim the entry. A path that cannot be looked up at all
    (one with an embedded NUL, as a hand-edited record may name) raises the same refusal.
    """
    try:
        return _is_a(checkout, stat.S_ISDIR)
    except (OSError, ValueError) as exc:
        raise OSError(f"Cannot inspect checkout: {checkout}") from exc


def _gc_launcher_reference(
    target: Path, root: Path, *, discover: bool,
) -> tuple[Path, set[tuple[int, int]]] | None:
    """A live checkout and, independently, the path components used by this command."""
    from hermes_cli._launchers import (
        _launcher_checkout, _launcher_forwards_to, _launcher_python, _owns_launcher, _shell_launcher_checkout,
    )
    from pm.filesystem import native

    try:
        if not _is_a(target, stat.S_ISREG):
            return None
        data = target.read_bytes()
        suffix = target.suffix.lower()
        if suffix != ".exe":
            try:
                target.read_text(encoding="utf-8-sig")
            except UnicodeError:
                return None
        python = _launcher_python(target, strict_io=True)
        if python is None:
            return None
        forwarded = _launcher_forwards_to(target, strict_io=True) if not suffix else None
        if forwarded is not None:
            if not discover:
                return None
            # The validated destination is <checkout>/.hermes/bin/<command>.
            checkout = forwarded.parents[2]
            python = None
        else:
            owned = _owns_launcher(target, root, strict_io=True)
            if suffix in (".cmd", ".exe"):
                checkout = _launcher_checkout(target, strict_io=True, data=data)
            else:
                checkout = _shell_launcher_checkout(target, strict_io=True)
            if checkout is None and owned:
                checkout = root  # Historical launchers without a bootstrap script.
    except OSError as exc:
        raise OSError(f"Cannot inspect launcher: {target}") from exc
    if checkout is None or not checkout.is_absolute():
        return None
    checkout = Path(native(checkout))
    if checkout != root and not _checkout_is_dir(checkout):
        return None
    return checkout, {_file_id(info) for _, info, _ in _gc_components(python)} if python is not None else set()


def _gc_components(source: Path) -> Iterator[tuple[Path, os.stat_result, bool]]:
    """Yield each component and whether it ends a spelling of the path.

    A venv can link into the store, and the Python there can itself be a
    link to a different entry or to an external interpreter. Resolving the
    whole path at once would lose the intermediate entries.
    """
    from pm.filesystem import native

    path = Path(native(source))
    if not path.is_absolute():
        return
    # Bound even a changing or self-expanding link. Above the supported
    # hosts' normal link traversal limits, refuse rather than lose a pin.
    links_left = 64
    pending = list(reversed(path.parts[1:]))
    directory = Path(path.anchor)
    while pending:
        part = pending.pop()
        if part == "..":
            directory = directory.parent
            continue
        current = directory / part
        try:
            info = current.lstat()
        except (FileNotFoundError, NotADirectoryError):
            break
        yield current, info, not pending
        if stat.S_ISLNK(info.st_mode) or (
            os.name == "nt" and info.st_reparse_tag == stat.IO_REPARSE_TAG_MOUNT_POINT
        ):
            if not links_left:
                raise OSError(f"Too many links while inspecting path: {source}")
            links_left -= 1
            link = Path(native(current.readlink()))
            if link.is_absolute():
                directory = Path(link.anchor)
                link = link.relative_to(link.anchor)
            pending.extend(reversed(link.parts))
        else:
            directory = _gc_resolve(current) if os.name == "nt" else current


def _live_checkout_roots(root: Path, homes: set[Path]) -> list[Path]:
    """Other checkouts that still exist and record their tool pins on a data root this sweep
    reads.

    Each names itself in ``installs/<key>/inputs/.project-root`` (``pm.lock._record_install_state``)
    under the invoking data root or a home alongside the store, including its linked spelling.
    A records root that does not exist holds none, as does an entry that carries no
    record. One that exists and cannot be listed, a record that exists and cannot be read, and a
    recorded checkout that cannot be looked at leave the inventory incomplete, and an incomplete
    one must not authorize a destructive sweep: OSError is raised, and the sweep ends before it
    removes anything. *root* is left out: the sweep reads its launcher directories regardless.
    """
    from pm.environments import installs_root
    from pm.filesystem import native
    from pm.install_states import read_project_root

    checkouts = set()
    for records in {installs_root(), *(home / "installs" for home in homes)}:
        try:
            states = sorted(records.iterdir())
        except FileNotFoundError:
            continue  # No install state on this data root.
        except OSError as exc:
            raise OSError(f"Cannot list install records: {records}") from exc
        for state in states:
            record = state / "inputs" / ".project-root"
            try:
                if not _is_a(record, stat.S_ISREG):
                    continue
                recorded = native(read_project_root(record))
            except NotADirectoryError:
                continue  # An entry that is no directory holds no record either.
            except (OSError, UnicodeError) as exc:
                raise OSError(f"Cannot read install record: {record}") from exc
            checkout = Path(recorded)
            if not checkout.is_absolute():
                raise OSError(f"Cannot inspect checkout: invalid path in {record}")
            if checkout != root and _checkout_is_dir(checkout):
                checkouts.add(checkout)
    return sorted(checkouts)


def _doctor_uv_cache(*, repair: bool) -> int:
    """Report (and with --repair, remove) uv cache entries an interrupted install corrupted.

    Read-only by default like the rest of doctor. Installs already purge a
    corrupt entry they trip over; this finds them before an install does.
    """
    from pm.environment import managed_environment  # noqa: TID251
    from pm.packages import uv_cache_path
    from pm.uv_cache_health import corrupt_cached_packages

    cache = uv_cache_path()
    corrupt = sorted(corrupt_cached_packages(cache))
    if not corrupt:
        print(f"✓ uv cache: no corrupt entries in {cache}")
        return 0
    if not repair:
        print(f"✗ uv cache: corrupt entries for {', '.join(corrupt)} in {cache}; "
              "run `hermes pm doctor --repair` (installs also remove them when they hit one)")
        return 1
    try:
        managed_environment(cache, cache=cache).purge_cached_packages(corrupt)
    except InstallError as exc:
        print(f"✗ uv cache: {exc}")
        return 1
    left = sorted(corrupt_cached_packages(cache))
    if left:
        print(f"✗ uv cache: still corrupt after cleaning: {', '.join(left)} in {cache}")
        return 1
    print(f"✓ uv cache: removed corrupt entries for {', '.join(corrupt)}; they are fetched again on next use")
    return 0


def _live_pin(store, lockfile):
    """Whether a tool row in ``store``'s facts is still pinned by some checkout.

    A row with no owners (written before per-install history) proves nothing either way and
    stays, as does one matching this checkout's own lock. Otherwise a checkout still pins its
    rows while its dependency state dir exists: the orphan sweep removes that only once it
    proves the checkout deleted, so one this process cannot see (another mount, a container
    sharing the data root) keeps its pins."""
    from pm.environments import installs_root
    from pm.install import _identity

    roots = {installs_root(), store.root.parent / "installs"}

    def live(name: str, row: dict) -> bool:
        owners = row.get("owners")
        if not owners:
            return True
        # This checkout's own pin, judged like ``Facts.installed``: an artifact-less pin by version.
        target = row.get("target")
        identity = _identity(lockfile, name, target) if isinstance(target, str) else None
        if row.get("version") == lockfile.version(name) and (
                identity is None or (target, tuple(row.get("artifacts") or ())) == identity):
            return True
        return any((root / owner).is_dir() for owner in owners for root in roots)
    return live


def _gc_store(store, facts, *, inventory_link: Path | None = None) -> tuple[int, int]:
    """The sweep core shared by `pm gc` and `pm bundle`.

    Removes every store entry nothing references: fetch-<sha> download-cache
    dirs (the raw archives — needed only at install time, dead weight in a
    staged payload or a CI cache), orphaned package versions from an older
    lock, and expired partials. Keeps live package entries (recorded in
    facts) and partials an in-flight download still owns. Returns
    (removed, kept).
    """
    from pm.download_state import collect_partials
    from pm import paths

    partials_dir = paths.partials_root()
    if not store.root.is_dir() and not partials_dir.is_dir():
        return (0, 0)
    removed = 0
    with store.install_lock():
        from pm.defaults import RETIRED_DEFAULTS

        facts.forget(RETIRED_DEFAULTS)
        facts.drop_dead_pins(_live_pin(store, _lockfile()))
        keep = facts.entries_in_use()
        keep.update(_gc_launcher_entries(store.root, inventory_link))
        collect_partials(partials_dir)
        removed += _reclaim_set_aside(store)
        for item in sorted(store.root.iterdir()):
            if not item.is_dir():
                continue
            # Scratch dirs are created and removed under this same lock, so any
            # that remain belong to a killed installer. Other dot-dirs stay:
            # .previous-* is the restore point the next install of that entry
            # consumes, and it is only safe to drop after that verification.
            if item.name.startswith(".") and not item.name.startswith(".staging-"):
                continue
            if item.name in keep:
                continue
            print(f"removing {item.name}")
            shutil.rmtree(item, ignore_errors=True)
            removed += 1
    return (removed, len(keep))


def cmd_gc(args) -> int:
    from pm.paths import writable_store_root
    from pm.lock import Facts
    from pm.store import Store
    store = Store(writable_store_root())
    facts = _facts() if store.root == _store().root else Facts(store.root / "facts.json")
    from pm.environments import installs_root
    from pm.install_states import collect_orphan_install_states
    # Orphans first: a deleted checkout's tool pins are released in this same pass.
    orphans = collect_orphan_install_states(installs_root())
    removed, kept = _gc_store(store, facts, inventory_link=getattr(args, "_inventory_link", None))
    from hermes_cli.runtime_state import collect_generations
    from pm.environments import install_state_dir
    from pm.paths import repo_root
    from pm.runtime import collect_runtime_generations
    leased: list[Path] = []
    generations = collect_generations(repo_root(), leased_generations=leased)
    runtimes = collect_runtime_generations(install_state_dir(repo_root()) / "pm-runtime")
    print(f"gc: removed {removed}, kept {kept}; removed {len(generations)} dependency generations, "
          f"{len(runtimes)} PM runtime generations, {len(orphans)} install state dir(s) of deleted checkouts")
    if leased:
        # A live lease means a process still boots from that generation (a dashboard service
        # started before the last rebuild, a TUI gateway it spawned, ...). Name the culprits:
        # "removed 0" alone reads as "nothing to reclaim" while the volume fills (#137116).
        pinned = ", ".join(sorted(f"{g.name[:8]}..." for g in leased))
        print(f"gc: kept {len(leased)} leased generation(s) a running process still pins: {pinned}")
    return 0


def _run_live(cmd: list[str], *, cwd, env, timeout: int = 3600) -> tuple[int, str]:
    """Stream CI progress with the Python engine's bounded drain and diagnostic tail."""
    from pm.environment import _run_streaming  # noqa: TID251

    try:
        result = _run_streaming(cmd, cwd=cwd, env=env, timeout=timeout, output=sys.stdout)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"{cmd[0]} timed out after {timeout}s") from exc
    return result.returncode, result.stderr


def _resolve_updates(names: list[str], lockfile, only_target: str | None,
                     skip_targets: frozenset[str] = frozenset()) -> tuple[list, list[str]]:
    """Resolve each package's latest; an upstream outage records a failure instead of aborting."""
    resolved = []
    failures = []
    for name in names:
        package = get_package(name)
        targets = [t for t in ALL_TARGETS if package.missing_reason(t) is None and t not in skip_targets]
        if only_target:  # cross-target check: only the requested target matters
            targets = [t for t in targets if t == only_target]
        if not targets:
            continue
        try:
            decision = resolve_package(package, targets, lockfile.version(name),
                                       artifacts=lockfile.pinned_artifacts(name))
        except Exception as e:  # an upstream index outage must not kill the whole check
            decision = Resolved(name, lockfile.version(name), package.version_style, reason=f"resolve failed: {e}")
            failures.append(name)
        resolved.append(decision)
    return resolved, failures


def _report_update(decision, width: int) -> None:
    d = decision
    if d.version is None:
        print(f"{d.name:<{width}}  {d.reason or 'up to date'}")
    elif not d.changed:
        print(f"{d.name:<{width}}  {d.locked} up to date")
    elif d.version == d.locked and d.artifact_updates:
        print(f"{d.name:<{width}}  {d.version}: newer artifacts for {', '.join(sorted(d.artifact_updates))}")
    else:
        per = ""
        if d.per_target and len(set(d.per_target.values())) > 1:
            per = " (" + ", ".join(f"{t}={v}" for t, v in sorted(d.per_target.items())) + ")"
        print(f"{d.name:<{width}}  {d.locked or '—'} → {d.version}{per}")


def _sync_venv_step() -> bool:
    from pm.install import sync_venv

    try:
        sync_venv(explicit=True)
    except InstallError as e:
        print(f"✗ {e}")
        return False
    print("✓ venv")
    return True


def _regenerate_bootstrap_pins(lockfile) -> int:
    """Splice the new uv and Windows git pins into this checkout's installers.

    curl|sh and irm|iex bootstrap those tools before any checkout exists to read
    the lock, so they carry the pins as generated fragments. A lock outside a
    checkout (a test fixture) feeds no installer.
    """
    script = lockfile.path.parent.parent / "scripts" / "gen-bootstrap-pins.py"
    if not script.is_file():
        return 0
    return subprocess.run([sys.executable, str(script)], timeout=60, check=False).returncode


def _apply_pins(changed: list, lockfile) -> int:
    if not changed:
        print("pm update: nothing to update")
        # A run that saved the lock but failed to write the fragments leaves the
        # pins current, so the retry lands here: it must still repair them.
        return _regenerate_bootstrap_pins(lockfile)
    pinned: list[str] = []
    failed: dict[str, str] = {}
    for d in changed:
        package = get_package(d.name)
        try:
            artifacts = _pin_artifacts(package, d, lockfile.pinned_artifacts(d.name))
        except Exception as e:
            # One broken pin — a package's resolution bug or one target's upstream
            # pool skew (rolling Termux pool 404 while nodejs.org is ahead) — must
            # not zero out the whole run. Pin the rest, report the failure (#125386).
            # str(HTTPError) omits the URL, and a bare "404" can't tell you which
            # upstream (nodejs.org, Termux pool, mirror) is missing the file.
            url = e.url if isinstance(e, urllib.error.HTTPError) else None
            detail = f"{e} ({url})" if url else str(e)
            print(f"✗ {d.name} pin failed: {detail}")
            failed[d.name] = f"{type(e).__name__}: {detail}"
            continue
        lockfile.set_pin(d.name, d.version, artifacts)
        pinned.append(d.name)
        print(f"✓ {d.name} pinned {d.locked or '—'} → {d.version}")
    if pinned:
        lockfile.save()
        fragments = _regenerate_bootstrap_pins(lockfile)
        rc = 1 if _install_names(pinned) or not _sync_venv_step() or fragments else 0
    else:
        print("pm update: every pin failed; lockfile untouched")
        rc = 1
    if not failed:
        return rc
    print(f"pm update: pinned {len(pinned)}, failed {len(failed)}: {', '.join(failed)}")
    # The venv sync above leaves an `ok` sync receipt as latest; `hermes pm
    # status` and the desktop read latest, so the partial run must land last.
    from pm import receipt

    token = receipt.begin("update")
    for name, error in failed.items():
        receipt.record_step(f"pin {name}", False, error)
    receipt.finalize("failed", 1, token=token)
    return 1


def _refresh_uv_lock() -> int:
    try:
        lock_project(repo_root(), upgrade=True, explicit=True)
    except InstallError as exc:
        print(f"✗ Python lock refresh failed: {exc}")
        return 1
    print("✓ uv.lock refreshed")
    return 0 if _sync_venv_step() else 1


def _refresh_pnpm_lock() -> int:
    from pm import pnpm_release_age
    from pm.install import env_for, installed_package
    from pm.packages import pnpm_env

    pnpm = installed_package("pnpm")
    if pnpm is None or pnpm.binary is None:
        print("✗ pnpm: not installed; run `hermes pm install`")
        return 1
    # Every workspace and the root, within the declared ranges: --no-save keeps the manifests'
    # specifiers as written, and the release-age policy applies to every new pick.
    command = [str(pnpm.binary), "update", "--recursive", "--lockfile-only", "--no-save"]
    env = pnpm_env(env_for("pnpm"))
    code, tail = _run_live(command, cwd=str(repo_root()), env=env)
    if code != 0:
        print(f"✗ pnpm update failed:\n{tail}")
        # --no-save turns "only too-young versions match" into an error that names no package.
        if pnpm_release_age.is_release_age_failure(tail):
            picks = pnpm_release_age.immature_picks(str(pnpm.binary), repo_root(), env)
            print(pnpm_release_age.exclude_hint(picks))
        return 1
    # pnpm's minimumReleaseAgeExcludePrune would fire on every install, user builds included, and
    # rewrite the tracked pnpm-workspace.yaml there; the excludes the new lock no longer holds leave
    # here instead, in the same commit as the lock change.
    root = repo_root()
    dropped = pnpm_release_age.prune_excludes(root / "pnpm-workspace.yaml", root / "pnpm-lock.yaml")
    if dropped:
        print(f"  dropped from minimumReleaseAgeExclude (no longer locked): {', '.join(dropped)}")
    print("✓ pnpm-lock.yaml refreshed")
    return 0


def cmd_update(args) -> int:
    """`hermes pm update [names...] [--check] [--target T] [--skip-target T] [--uv] [--pnpm] [--termux]`.

    Resolve each package's latest via its own latest_versions() hook,
    intersect across targets, and (real mode) re-pin the lockfile + install
    the changed ones. --check is dry-run: hits upstream indexes, writes
    nothing. --uv / --pnpm also refresh uv.lock (+sync venv) / pnpm-lock.yaml.
    --termux is its own repair pass: it repins only the pool archives the
    rolling termux-main pool has retired under our pins.
    """
    if args.termux:
        ignored = [name for name, given in (("names", args.names), ("--target", args.target),
                                            ("--uv", args.uv), ("--pnpm", args.pnpm)) if given]
        if ignored:
            print(f"::warning::--termux repairs the termux pool pins only; ignoring {', '.join(ignored)}")
        return _termux_pass(check=args.check)
    lockfile = _lockfile()
    names = args.names or [n for n in lockfile.names() if not get_package(n).internal or n == "uv"]
    if args.target and not args.check:
        print("::warning::--target is a CHECK-only cross-resolution flag; ignoring it for apply (the lockfile pins every target)")
        args.target = None

    resolved, failures = _resolve_updates(names, lockfile, args.target, frozenset(args.skip_target))
    changed = [d for d in resolved if d.changed]
    if not resolved:
        print("pm update: nothing to check (no resolvable packages)")
        return 0
    width = max(len(d.name) for d in resolved)
    for d in resolved:
        _report_update(d, width)
    if failures:
        print(f"pm update: resolution failed for {', '.join(failures)}; no changes applied")
        return 1
    if args.check:
        if args.uv:
            print("uv deps: would run `uv lock --upgrade` + venv sync")
        if args.pnpm:
            print("pnpm deps: would run `pnpm update --recursive --lockfile-only --no-save`")
        return 1 if changed else 0

    if _apply_pins(changed, lockfile):
        return 1
    if args.uv and _refresh_uv_lock():
        return 1
    if args.pnpm:
        return _refresh_pnpm_lock()
    return 0


def _termux_pass(*, check: bool) -> int:
    """Repin the pool archives Termux has retired under our pins.

    The bionic lock rows and the runtime-lib table have no shared version axis
    to resolve (each pins what its own supplier ships), so this is a repair,
    not an update: only rows whose archive is gone are touched.
    """
    table = termux_libs.load_table()
    lockfile = _lockfile()
    total = len(termux_libs.pins(table, lockfile))
    stale = termux_libs.retired(table, lockfile, termux_libs.index())
    if not stale:
        print(f"termux pins: {total} rows still served by the pool")
        return 0
    unresolved = [entry for entry in stale if entry.replacement is None]
    width = max(len(entry.pin.name) for entry in stale)
    for entry in stale:
        if entry.replacement is None:
            print(f"{entry.pin.name:<{width}}  {entry.pin.version}: the pool no longer carries it")
        else:
            print(f"{entry.pin.name:<{width}}  {entry.pin.version} → {entry.replacement.version}")
    if check:
        return 1
    applied = termux_libs.repair(table, lockfile, stale)
    if applied:
        termux_libs.save_table(table)
        lockfile.save()
        print(f"✓ {applied} termux pins repinned; restage the bionic payload to pick them up")
    return 1 if unresolved else 0


@reuse_index_responses()
def _pin_artifacts(package, decision, current: dict) -> dict:
    """Retain unresolved targets and reuse hashes for unchanged artifact URLs."""
    per_target = decision.per_target or {t: decision.version for t in ALL_TARGETS}
    artifacts = dict(current)
    hashes: dict[str, str] = {}
    for target, version in per_target.items():
        if package.missing_reason(target) is not None:
            continue
        old = current.get(target, current.get("any", []))
        old = old if isinstance(old, list) else [old]
        known = {row["url"]: row["sha256"] for row in old}
        urls = decision.artifact_updates.get(target)
        if urls is None:
            urls = package.fetch_urls(version, target)
        if urls == [row["url"] for row in old]:
            continue
        pinned = []
        for url in urls:
            digest = known.get(url) or hashes.get(url)
            if not digest:
                digest = package.known_sha256(version, url) or hash_url(url)
                hashes[url] = digest
            pinned.append({"url": url, "sha256": digest})
        artifacts[target] = pinned[0] if len(pinned) == 1 else pinned
    return artifacts


def cmd_status(args) -> int:
    """Print the latest pm sync receipt — the reader surface for the
    CLI/TUI/desktop (same schema as update receipts; a failed venv
    rebuild or a plugin bisect is as reportable as a failed update)."""
    import json as _json

    from pm import receipt

    data = receipt.latest()
    if data is None:
        print("no pm sync receipt yet (no venv operation has run)")
        return 0
    print(_json.dumps(data, indent=2))
    return 0


def cmd_repair(args) -> int:
    from hermes_cli._early_recovery import recover_if_needed
    from pm.nix_admission import nix_package
    from pm.paths import repo_root

    if nix_package() is not None:
        print("✗ this install's dependency environment is part of its Nix package; "
              "rebuild or reinstall the package to repair it")
        return 1
    if not recover_if_needed(repo_root(), explicit=True):
        return 1
    print("Restart Hermes to use the repaired dependency environment.")
    return 0


#: Parsed `hermes pm` commands that sync the install's dependency environment (`pm.install.sync_venv`):
#: an install of the venv (named, or the default closure), a repair, and an applied update (the
#: re-pinned tools are followed by a venv sync).
_CHANGES_DEPENDENCY_ENVIRONMENT = {
    "install": lambda args: not args.target and (
        "venv" in args.names or not args.tools_only and bool(args.extra or not args.names)),
    "repair": lambda args: True,
    "update": lambda args: not (args.check or args.termux),
}


def _extra_requirements(project: Path, extras: list[str]) -> list[str]:
    """The pinned requirements of declared extras, self-references expanded.

    Pins, not the whole lock, define the environment: an identity over uv.lock
    would build a new generation on every Hermes update, and superseded side
    generations are never reclaimed while a caller may still run from them.
    """
    import re
    import tomllib

    from pm.extras import current_name

    declared = tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))
    name = declared["project"]["name"]
    table = declared["project"].get("optional-dependencies", {})
    requirements: list[str] = []
    pending, seen = list(extras), set()
    while pending:
        extra = pending.pop()
        extra = extra if extra in table else current_name(extra)
        if extra in seen:
            continue
        if extra not in table:
            raise ValueError(f"{extra!r} is not an extra declared in {project / 'pyproject.toml'}")
        seen.add(extra)
        for requirement in table[extra]:
            own = re.fullmatch(rf"{re.escape(name)}\[([^\]]+)\]", requirement.replace(" ", ""))
            if own:
                pending.extend(own.group(1).split(","))
            else:
                requirements.append(requirement)
    return requirements


def cmd_environment(args) -> int:
    """Make a named side environment current and print its interpreter.

    Shell callers (skills) cannot import PM: the terminal's `python` is rarely
    Hermes's own. Concurrent callers serialize on PM's per-environment lock and
    a rebuild lands in a new generation, so a running caller keeps its files.
    """
    import contextlib
    import os

    import pm

    if bool(args.extra) == bool(args.requirement):
        print("hermes pm environment: pass --extra or --requirement (not both)", file=sys.stderr)
        return 2
    # stdout carries only the interpreter path, for PY=$(hermes pm environment ...);
    # progress from PM and its uv children goes to stderr at both levels.
    sys.stdout.flush()
    saved = os.dup(1)
    os.dup2(2, 1)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            requirements = _extra_requirements(repo_root(), args.extra) if args.extra else args.requirement
            python = pm.ensure_environment(args.name, requirements, explicit=True)
    except (InstallError, ValueError) as exc:
        print(f"hermes pm environment: {exc}", file=sys.stderr)
        return 1
    finally:
        sys.stdout.flush()
        os.dup2(saved, 1)
        os.close(saved)
    print(python)
    return 0


def cmd_bundle(args) -> int:
    from scripts.bundles.native import stage_native
    return stage_native(args)



def main(argv=None) -> int:
    # Isolated (-I) PM runtime children ignore PYTHONUTF8/PYTHONIOENCODING, so
    # redirected Windows pipes default to cp1252 (and bare C locales to ASCII).
    # pm prints ✓/✗/⚠/→; pinning utf-8 keeps status glyphs intact instead of
    # turning ✓ and ✗ into `?` (pm doctor's soft-warning marker).
    # line_buffering: pm output must stream live in a piped (CI) log, not sit
    # in a block buffer and flush only at exit.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except (OSError, ValueError):
            pass
    parser = argparse.ArgumentParser(prog="hermes pm")
    sub = parser.add_subparsers(dest="cmd", required=True)

    lock_parser = p = sub.add_parser(
        "lock", help="relock uv.lock from pyproject.toml (or --bump a tool pin in pm/lock.json)",
        description="With no arguments: re-resolve uv.lock from pyproject.toml; changes no "
                    "environment and writes nothing when the lock is current. With --bump NAME "
                    "VERSION: pin a pm tool's artifacts in pm/lock.json; uv.lock is untouched.")
    p.add_argument("--bump", dest="name", metavar="NAME",
                   help="pin tool NAME at VERSION in pm/lock.json instead of relocking uv.lock")
    p.add_argument("version", nargs="?", metavar="VERSION", help="the tool version (only with --bump)")
    p.set_defaults(func=cmd_lock)

    p = sub.add_parser("install", help="install packages (default: all required + optional defaults)")
    p.add_argument("names", nargs="*")
    p.add_argument("--extra", action="append", default=[], metavar="NAME",
                   help="enable a declared dependency extra in the venv (repeatable)")
    p.add_argument("--without", action="append", default=[], metavar="NAME",
                   help="leave an optional default package (chromium, cua-driver) or a recorded extra outside "
                        "[all] (matrix, ...) out of this and every later default install and update; "
                        "`hermes pm install NAME` / `--extra NAME` opts back in (repeatable)")
    p.add_argument("--tools-only", action="store_true",
                   help="install the tool closure, put it on PATH, and stop before the venv sync")
    p.add_argument("--trust-recorded", action="store_true",
                   help="trust the recorded tool digest instead of re-hashing every entry. "
                        "shell activation only. a deliberate install re-checks the bytes")
    p.add_argument("--test-environment", nargs="?", const="", default=None, metavar="EXTRAS",
                   help="also make this checkout's isolated test environment current (activation). "
                        "EXTRAS is comma-separated; omitted selects [all]")
    p.add_argument(
        "--target",
        help="stage for a cross target (e.g. linux-arm64-bionic on a glibc "
        "CI host); requires explicit package names",
    )
    p.set_defaults(func=cmd_install)

    p = sub.add_parser("env", help="print composed env of installed packages")
    p.add_argument("names", nargs="*")
    p.set_defaults(func=cmd_env)

    p = sub.add_parser("doctor", help="check installed state against the lockfile")
    p.add_argument("--repair", action="store_true",
                   help="remove corrupt entries from PM's uv cache so they are fetched again")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("repair", help="rebuild the recorded dependency environment without changing its graph")
    p.set_defaults(func=cmd_repair)

    p = sub.add_parser(
        "environment", help="make a named side environment current and print its python",
        description="Build or reuse HERMES_HOME/environments/NAME, an isolated venv that never "
                    "touches Hermes's own: --extra installs the pins of a declared extra, "
                    "--requirement an ad hoc bounded requirement (both repeatable). "
                    "Prints only the interpreter path on stdout.")
    p.add_argument("name")
    p.add_argument("--extra", action="append", default=[], metavar="EXTRA")
    p.add_argument("--requirement", action="append", default=[], metavar="REQ")
    p.set_defaults(func=cmd_environment)

    p = sub.add_parser("gc", help="remove store entries nothing references")
    p.add_argument("--_inventory-link", type=Path, help=argparse.SUPPRESS)
    p.set_defaults(func=cmd_gc)

    p = sub.add_parser("bundle", help="stage a payload (repo+store+facts+relocatable venv) into --out")
    p.add_argument("--out", required=True)
    p.add_argument("--ref", help="git ref for the repo snapshot (default HEAD)")
    p.add_argument("--cache", type=Path, help="persistent build cache (default: UV_CACHE_DIR or PM's shared cache)")
    p.set_defaults(func=cmd_bundle)

    p = sub.add_parser("status", help="print the latest pm sync receipt (machine-readable)")
    p.set_defaults(func=cmd_status)
    p = sub.add_parser("update", help="resolve latest versions and re-pin the lockfile")
    p.add_argument("names", nargs="*", help="packages to check/update (default: all with a latest source)")
    p.add_argument("--check", action="store_true",
                   help="dry-run: print what would change, write nothing (exit 1 if updates exist)")
    p.add_argument("--target", help="resolve for a different target instead of this machine (e.g. win32-arm64)")
    p.add_argument("--skip-target", action="append", default=[], choices=ALL_TARGETS, metavar="TARGET",
                   help="leave TARGET's pins as they are, e.g. linux-arm64-bionic while the termux "
                        "pool lags upstream (repeatable)")
    p.add_argument("--uv", action="store_true", help="also refresh uv.lock + venv (uv update + sync)")
    p.add_argument("--pnpm", action="store_true", help="also refresh pnpm-lock.yaml (pnpm update)")
    p.add_argument("--termux", action="store_true",
                   help="repin the termux pool archives the pool has retired (the runtime-lib "
                        "table + the bionic lock rows); --check reports without writing")
    p.set_defaults(func=cmd_update)

    args = parser.parse_args(argv)
    if args.cmd == "lock" and (args.name is None) != (args.version is None):
        lock_parser.error("--bump NAME and VERSION go together; run with neither to relock uv.lock")
    from pm.environments import refuse_dependency_change
    from pm.runtime import is_runtime, run_cli

    try:
        changes = _CHANGES_DEPENDENCY_ENVIRONMENT.get(args.cmd)
        if changes is not None and changes(args):
            # Before the PM runtime is prepared, a decline is recorded or a tool installed: the
            # sync this command ends in is refused for a process whose launcher named its state.
            refuse_dependency_change()
        if not is_runtime():
            if args.cmd == "gc" and args._inventory_link is not None:
                parser.error("--_inventory-link is reserved for the PM runtime")
            return run_cli(list(sys.argv[1:] if argv is None else argv))
        return args.func(args)
    except InstallError as exc:
        print(f"✗ {exc}", file=sys.stderr)
        return 1
    except PermissionError as exc:
        from pm.environments import install_state_permission_message

        if message := install_state_permission_message(repo_root(), exc):
            print(f"✗ {message}", file=sys.stderr)
            return 1
        raise


if __name__ == "__main__":
    sys.exit(main())
