"""``hermes plugins install``: dependency/env consent, the atomic clone-scan-publish installer core, and
the dashboard/TUI non-interactive install.

Sibling of :mod:`hermes_cli.plugins_cmd` (the facade re-exports the names other modules use and is
imported late here, never at module level).
"""

from __future__ import annotations

import logging
import os
import sys
import tempfile
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional

if TYPE_CHECKING:
    from hermes_cli.plugins_receipts import PluginReceipt

from hermes_cli.cli_output import line_input
from hermes_cli.plugin_install_phase import InstallPhase

logger = logging.getLogger(__name__)

# Answers to the dependency questions, reused while one plugin is installed into several profile
# homes that share one environment (memory-provider migration on ``hermes update``, #125794).
_shared_answers: ContextVar[Optional[dict]] = ContextVar("plugin_dependency_answers", default=None)


@contextmanager
def shared_dependency_answers():
    """Inside this block each dependency question is asked once; repeats reuse the first answer."""
    token = _shared_answers.set({})
    try:
        yield
    finally:
        _shared_answers.reset(token)


# Pinned checkouts already cloned in this block, reused while one catalog entry is installed into
# several profile homes (the default plugins on ``hermes update``): ``(url, commit, subdir)`` ->
# ``(copy, head)``, with the copies under a temporary directory removed when the block ends.
_shared_clones: ContextVar[Optional[tuple[Path, dict]]] = ContextVar("plugin_shared_clones", default=None)


@contextmanager
def shared_clones():
    """Inside this block each pinned ``(url, commit, subdir)`` checkout is cloned from its remote once;
    later installs of it get a copy of that checkout. A failed clone is not reused: the next install
    tries the remote again. Nothing outlives the block. With no room for the copies (a read-only
    temp dir) every install clones as it would outside the block."""
    if _shared_clones.get() is not None:
        yield
        return
    try:
        holder = tempfile.TemporaryDirectory(prefix="hermes-plugin-clones-", ignore_cleanup_errors=True)
    except OSError:
        logger.debug("no temporary directory for shared plugin clones; cloning per home", exc_info=True)
        yield
        return
    with holder as tmp:
        token = _shared_clones.set((Path(tmp), {}))
        try:
            yield
        finally:
            _shared_clones.reset(token)


def _clone_pinned(tmp_clone: Path, git_url: str, revision: Optional[str], subdir: Optional[str]) -> str:
    """``_clone_plugin_repo``, served from :func:`shared_clones` for a commit already cloned in its block.
    Only an exact commit is shared: a branch may move between two installs."""
    import shutil

    shared = _shared_clones.get()
    if shared is None or revision is None:
        return _pc()._clone_plugin_repo(tmp_clone, git_url, revision, subdir)
    root, clones = shared
    key = (git_url, revision, subdir)
    if key in clones:
        copy, head = clones[key]
        try:
            shutil.copytree(copy, tmp_clone, symlinks=True)
            return head
        except OSError:  # a local copy that fails costs a clone, never the install
            logger.debug("shared plugin clone of %s unusable; cloning again", git_url, exc_info=True)
            shutil.rmtree(tmp_clone, ignore_errors=True)
            del clones[key]
    head = _pc()._clone_plugin_repo(tmp_clone, git_url, revision, subdir)
    copy = None
    try:
        copy = Path(tempfile.mkdtemp(dir=root)) / "plugin"
        shutil.copytree(tmp_clone, copy, symlinks=True)
        clones[key] = (copy, head)
    except OSError:
        logger.debug("could not keep the clone of %s for the next home", git_url, exc_info=True)
        if copy is not None:
            shutil.rmtree(copy, ignore_errors=True)
    return head


def _ask_yes_no(key: tuple, prompt: str, console) -> bool:
    answers = _shared_answers.get()
    if answers is not None and key in answers:
        console.print(f"  [dim]Reusing your answer for the first profile: {'yes' if answers[key] else 'no'}[/dim]")
        return answers[key]
    try:
        accepted = input(prompt).strip().lower() in {"y", "yes"}
    except (EOFError, KeyboardInterrupt):
        accepted = False
    if answers is not None:
        answers[key] = accepted
    return accepted


def _one_pm_worker(install: Callable) -> Callable:
    """*install* sends PM two requests (publish the plugin, then enable it): serve both from one worker."""
    @wraps(install)
    def run(*args, **kwargs):
        from pm.client import one_worker
        with one_worker():
            return install(*args, **kwargs)
    return run


def _pc():
    """The facade, read at call time: tests patch ``plugins_cmd.<name>`` and sibling calls must see it."""
    from hermes_cli import plugins_cmd
    return plugins_cmd


class _ConsentRefusal(str):
    """A refusal reason (user-facing text) carrying its closed extension-install ``failure_class``,
    so publication classifies the refusal without matching the copy."""

    failure_class: str

    def __new__(cls, text: str, failure_class: str) -> _ConsentRefusal:
        refusal = super().__new__(cls, text)
        refusal.failure_class = failure_class
        return refusal

    def __getnewargs_ex__(self):  # copy/pickle rebuild via __new__, which needs the class
        return (str(self), self.failure_class), {}


def _install_plugin_python_deps(
    manifest: dict, target: Path, console, *, assume_yes: bool = False
) -> tuple[bool, Optional[str]]:
    """Consent gate for plugin python deps (settled 2026-09-02; C13 rework).

    Node sidecar: y/n prompt → ``npm ci`` into the plugin's OWN
    node_modules (separate question, failure never blocks enable).
    Python deps: NO resolution here — the resolve runs inside the ONE
    admission transaction when the enable commits
    (:func:`_admit_and_save_plugin_sets`), so the environment and the
    config always change together or not at all. Returns (consented,
    reason): consented=True when the user accepted (or no prompt was
    needed); a decline/skip returns False and NOTHING is installed.
    Never raises — the caller keeps the plugin installed-but-disabled.
    *assume_yes* is ``--yes-deps``: the user's own non-interactive answer
    to the Python question, so a headless install is not refused (#122134).
    """
    from pm.plugin_declarations import assess_workspace_membership, read_python_declaration

    try:
        declaration = read_python_declaration(target)
        assessment = assess_workspace_membership(declaration)
        deps = assessment.unsatisfied_requirements
        has_python = assessment.needs_member
    except Exception as exc:
        return False, _ConsentRefusal(f"invalid Python dependency declaration: {exc}", "manifest_invalid")
    has_package_json = (target / "package.json").is_file()
    if not has_python and not has_package_json:
        return True, None  # no declared deps at all

    # Node sidecar (package.json): the npm ci executor — separate consent
    # question, same try-then-enable posture. Failure never blocks the
    # python path below.
    node_reason = None
    if has_package_json:
        console.print(f"\n[bold]{manifest.get('name', 'this plugin')}[/bold] declares Node dependencies (package.json).")
        node_ok = sys.stdin.isatty() and sys.stdout.isatty() and _ask_yes_no(
            ("node", manifest.get("name")), "  Install them into the plugin's own node_modules now? [y/N]: ", console)
        if node_ok:
            from pm.workspace import install_node_sidecar

            node_reason = install_node_sidecar(target, explicit=True)
            if node_reason:
                console.print(f"[yellow]⚠[/yellow] Node deps: {node_reason}")
        else:
            console.print("[dim]Skipped Node deps — run `hermes plugins install` again to retry.[/dim]\n")

    if not has_python:
        return True, None
    return _consent_python_deps(manifest.get("name", "this plugin"), deps, console, assume_yes=assume_yes)


def _consent_python_deps(
    plugin_name: str, deps: tuple[str, ...], console, *, assume_yes: bool = False
) -> tuple[bool, Optional[str]]:
    """The y/N gate for Python deps entering the shared environment — install,
    reinstall AND an update that declares new ones all pass through here.
    Returns (consented, reason); never raises. *assume_yes* (``--yes-deps``)
    answers the question on the user's behalf ONLY because the user passed the
    flag; the non-interactive default below stays a refusal."""
    console.print(
        f"\n[bold]{plugin_name}[/bold] declares Python dependencies:"
    )
    if deps:
        for dep in deps:
            console.print(f"  - {dep}")
    else:
        console.print("  - (declared in its pyproject.toml)")

    # An explicit --yes-deps is the user's own answer, TTY or not.
    if assume_yes:
        console.print(
            "[dim]Consent given up front — preparing them without prompting.[/dim]\n"
        )
        return True, None

    # A decline or non-interactive invocation leaves the new plugin disabled.
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        console.print(
            "[dim]Non-interactive install — skipping dependency install. "
            "Run `hermes plugins enable` when ready to prepare them.[/dim]\n"
        )
        return False, _ConsentRefusal("dependency install skipped (non-interactive)", "non_interactive")
    if not _ask_yes_no(("python", plugin_name, deps), "  Prepare these with Hermes through PM now? [y/N]: ", console):
        console.print(
            "[dim]Skipped — run `hermes plugins enable` when ready "
            "to prepare them.[/dim]\n"
        )
        return False, _ConsentRefusal("dependency install declined", "deps_declined")

    # Consent only — the python-deps resolution itself runs inside the ONE
    # admission transaction at enable-commit time (C13): env + config move
    # together or not at all.
    return True, None


def _python_dependency_summary(target: Path, warnings: list[str]) -> list[str]:
    """Read dashboard dependency details; publication and admission own installation."""
    from pm.plugin_declarations import read_python_declaration

    try:
        return list(read_python_declaration(target).install_requirements)
    except Exception as exc:
        warnings.append(f"Could not read Python dependencies: {exc}")
        return []


def _prompt_plugin_env_vars(manifest: dict, console) -> None:
    """Prompt for unset ``requires_env`` variables and save the answers to the user's ``.env``."""
    missing = _pc()._missing_env_specs(manifest)
    if not missing:
        return
    from hermes_cli.config import save_env_value
    from hermes_constants import display_hermes_home
    plugin_name = manifest.get("name", "this plugin")
    console.print(f"\n[bold]{plugin_name}[/bold] requires the following environment variables:\n")
    for spec in missing:
        name = spec["name"]
        desc = spec.get("description", "")
        url = spec.get("url", "")
        console.print(f"  {name}" + (f" — {desc}" if desc else ""))
        if url:
            console.print(f"  [dim]Get yours at: {url}[/dim]")
        try:
            value = (_pc().masked_secret_prompt if spec.get("secret", False) else line_input)(f"  {name}: ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print(f"\n[dim]  Skipped (you can set these later in {display_hermes_home()}/.env)[/dim]")
            return

        if value:
            save_env_value(name, value)
            os.environ[name] = value
            console.print(f"  [green]✓[/green] Saved to {display_hermes_home()}/.env")
        else:
            console.print(f"  [dim]  Skipped (set {name} in {display_hermes_home()}/.env later)[/dim]")

    console.print()


def _display_after_install(plugin_dir: Path, identifier: str, *, brief: bool = False) -> None:
    """Show after-install.md if it exists, otherwise a default message (skipped when *brief*)."""
    from rich.markdown import Markdown
    from rich.panel import Panel
    console = _pc()._console()
    after_install = plugin_dir / "after-install.md"
    if brief and not after_install.exists():
        return
    if after_install.exists():
        body, title = Markdown(after_install.read_text(encoding="utf-8-sig")), None
    else:
        from agent.redaction.url_display import mask_url_credentials
        body = f"[green bold]Plugin installed:[/] {mask_url_credentials(identifier)}\n[dim]Location:[/] {plugin_dir}"
        title = "✓ Installed"
    console.print()
    console.print(Panel(body, border_style="green", title=title, expand=False))
    console.print()


def _check_manifest_version(manifest: dict, plugin_name: str) -> None:
    """Reject manifests declaring a newer ``manifest_version`` than this installer supports."""
    from pm.plugin_declarations import manifest_version_error

    reason = manifest_version_error(manifest, plugin_name)
    if reason:
        from hermes_cli.config import recommended_update_command
        raise _pc().PluginOperationError(f"{reason} Run {recommended_update_command()} to update Hermes.",
                                         failure_class="incompatible")


# The user plugins folder whose children provider discovery imports by placement alone.
_PROVIDER_PLUGINS_FOLDER = "model-providers"


def _refuse_provider_plugins_folder_name(plugin_name: str, target: Path, prior: Optional[dict], source: str) -> None:
    """Refuse installing a plugin AS the provider-plugins folder (any letter case): every package
    inside it would load as a provider while the plugin reads as not enabled. Re-installing an
    existing install of that name from its recorded source (an update's re-clone) is left as it was."""
    if str(plugin_name).casefold() != _PROVIDER_PLUGINS_FOLDER:
        return
    if target.is_dir() and isinstance(prior, dict) and prior.get("source") == source:
        return
    raise _pc().PluginOperationError(
        f"Invalid plugin name '{plugin_name}': {_PROVIDER_PLUGINS_FOLDER} is the folder Hermes reserves for "
        "provider plugins and cannot be used as a plugin's own name. Change the name in the plugin's manifest "
        "to install it.", failure_class="manifest_invalid")


def _read_manifest_for_install(plugin_dir: Path) -> dict:
    """A candidate's unreadable or malformed manifest must stop publication."""
    native = _pc()._native_manifest_file(plugin_dir)
    if native is not None:
        try:
            manifest = _pc()._load_yaml_manifest(native)
        except Exception as exc:
            raise _pc().PluginOperationError(f"Could not read plugin manifest {native}: {exc}",
                                             failure_class="manifest_invalid") from exc
        if not isinstance(manifest, dict):
            raise _pc().PluginOperationError(f"Plugin manifest must be a mapping: {native}",
                                             failure_class="manifest_invalid")
        return manifest
    if not _pc()._has_portable_manifest(plugin_dir):
        return {}
    try:
        from hermes_cli.agent_plugins import read_agent_plugin_manifest
        manifest, diagnostics = read_agent_plugin_manifest(plugin_dir)
    except Exception as exc:
        raise _pc().PluginOperationError(f"Portable plugin manifest validation failed: {exc}",
                                         failure_class="manifest_invalid") from exc
    for diagnostic in diagnostics:
        logger.warning("Agent Plugin install: %s", diagnostic.message)
    return manifest


def _probe_readable(path: Path) -> None:
    """Raise ``OSError`` unless *path* can actually be listed (dir) or opened for reading (file)."""
    if path.is_dir():
        os.listdir(path)
    else:
        with open(path, "rb"):
            pass


def _ensure_tree_readable(root: Path, plugins_dir: Path) -> None:
    """Refuse to ship a tree Hermes cannot read back. A clone can land unreadable (Windows ACL
    inheritance -> WinError 5, a mode-000 file) and discovery would then skip the plugin forever
    (#111804); repair ``u+rX`` where the OS supports it, otherwise fail before anything moves."""
    paths = [root]
    for dirpath, dirnames, filenames in os.walk(root):
        paths.extend(Path(dirpath) / name for name in (*dirnames, *filenames))
    for path in paths:
        try:
            _probe_readable(path)
            continue
        except OSError:
            if os.name != "nt":  # chmod only toggles the read-only bit on Windows; ACLs need icacls
                try:
                    os.chmod(path, os.stat(path).st_mode | (0o500 if path.is_dir() else 0o400))
                except OSError:
                    pass
        try:
            _probe_readable(path)
        except OSError as exc:
            fix = (f'icacls "{plugins_dir}" /grant:r "%USERNAME%":(OI)(CI)F /T' if os.name == "nt"
                   else f"chmod -R u+rX {plugins_dir}")
            raise _pc().PluginOperationError(
                f"Installed file {path.relative_to(root)} is not readable ({exc.strerror or exc}); "
                f"nothing was installed. Fix permissions on {plugins_dir} (e.g. `{fix}`) and retry.",
                failure_class="permission",
            ) from exc


def _refuse_unavailable_portable_plugin(plugin_name: str, tree: Path, app_title: Optional[str] = None) -> None:
    """Refuse a portable plugin whose app is missing here, in the same sentence the runtime surfaces use.

    *app_title* is the catalog's human name for the app ("Blender"); without it the server name stands in."""
    if not (tree / "plugin.json").is_file():
        return
    from hermes_cli.agent_plugins import load_agent_plugin
    from hermes_platform.resolver.availability import availability
    from tools.mcp.errors import availability_problem, describe

    try:
        package = load_agent_plugin(tree, tree.parent / ".hermes-install-data")
    except ValueError as exc:
        raise _pc().PluginOperationError(f"Plugin '{plugin_name}' is unavailable: {exc}.",
                                         failure_class="manifest_invalid") from exc
    for server_decl in package.server_declarations.values():
        result = availability(server_decl.declaration)
        if result.offerable:
            continue
        problem = availability_problem(result)
        reason = (describe(server_decl.declaration, result, problem, display_name=app_title)
                  if problem else f"its app is unavailable ({result.state}).")
        raise _pc().PluginOperationError(f"Can't install plugin '{plugin_name}': {reason}",
                                         failure_class="incompatible")


def _known_issue_warnings(entry) -> list[str]:
    """Catalog ``known_issues`` are informational (#124058): surface them as warnings, never a gate.

    The guard for the traps they describe belongs at the mode-selection seam (#122341 / #123771).
    """
    return [f"Known issue: {issue}" for issue in entry.known_issues]


def interactive_scan_decision(console, verb: str) -> Callable[[Any], bool]:
    """The terminal ``[y/N]`` that accepts a caution verdict, shared by install and update (*verb*)."""
    def decide(scan_result) -> bool:
        from hermes_cli.plugins_install_scan import format_scan_report
        console.print(emoji=False)
        console.print("[yellow]⚠ Security scan flagged this plugin:[/yellow]", emoji=False)
        console.print(format_scan_report(scan_result), markup=False, emoji=False)  # quotes the scanned tree
        return _pc()._is_tty() and _pc()._ask_yes(f"  {verb} anyway? Only continue if you trust the source. [y/N]: ")
    return decide


def scan_blocked_result(exc) -> dict[str, Any]:
    """The non-interactive surfaces' answer to a scan block: the verdict and findings, so the client can
    show them and, for a caution verdict, retry with ``force``."""
    fields = ("pattern_id", "severity", "category", "file", "line", "description")
    return {
        "ok": False, "error": str(exc), "scan_blocked": True,
        "scan_verdict": getattr(exc.scan_result, "verdict", "dangerous"),
        "scan_findings": [
            {k: getattr(f, k) for k in fields}
            for f in (exc.scan_result.findings if exc.scan_result is not None else ())
        ],
    }


def _clone_at_reviewed_commit(tmp_clone: Path, git_url: str, requested_revision: Optional[str],
                              inspected_sha: Optional[str], subdir: Optional[str], *, catalog_pin: bool = False) -> str:
    """Clone *git_url* and return the checked-out sha. *inspected_sha* is the commit the install dialog's
    ``inspect`` read and the user reviewed: a branch that moved since is refused, never installed. The
    clone stays an ordinary checkout of the branch (a detached one at the old commit could not ``git
    pull`` later), so the install stays unpinned and ``update`` still follows the branch. A retained pin
    that names another commit is refused too. A *catalog_pin* install clones the catalog's CURRENT pin
    (possibly an annotated tag), which a re-pin since the dialog opened moves: the commit actually checked
    out is what must equal the reviewed one."""
    if not inspected_sha:
        return _clone_pinned(tmp_clone, git_url, requested_revision, subdir)
    sha = _pc()._normalize_exact_revision(inspected_sha)
    if not catalog_pin and requested_revision is not None and requested_revision != sha:
        raise _pc().PluginOperationError(
            f"This plugin is pinned to commit {requested_revision[:12]}, not the commit {sha[:12]} you reviewed. "
            "Reinstall it with that pin, or re-open the install dialog.", failure_class="already_installed")
    head = _clone_pinned(tmp_clone, git_url, requested_revision, subdir)
    git_exe = _pc()._resolve_git_executable()
    if git_exe:
        sha = _pc()._git_resolve_commit(tmp_clone, git_exe, sha)
    if head != sha:
        raise _pc().PluginSourceMoved(
            f"The source changed since you reviewed it: it is now at commit {head[:12]}, not {sha[:12]}. "
            "Re-open the install dialog to review the new version.")
    return head


def _reviewed_link_pin(catalog: Optional[dict], record: dict, clone: Path) -> dict:
    """``{"reviewed_pin": <pin>}`` for a pinned repo-link clone of a catalog entry checked out AT that
    entry's reviewed pin (an annotated tag peeled in *clone*), else ``{}``. The link itself is computed on
    every read; this one installer-recorded fact keeps the install following the catalog after its pin
    moves, as ``install <name> --ref <pin>`` does, instead of reading as a deliberate off-pin hold."""
    from hermes_cli.plugins_cmd_catalog import same_source_catalog
    same = None if catalog or not record["pinned"] else same_source_catalog(str(record["source"]))
    pin = str((same or {}).get("pin") or "")
    git_exe = _pc()._resolve_git_executable() if pin else None
    peeled = _pc()._git_resolve_commit(clone, git_exe, pin) if git_exe else pin
    return {"reviewed_pin": pin} if pin and record["revision"] in (pin, peeled) else {}


def _install_plugin_core(
    identifier: str,
    *,
    force: bool,
    accept_caution: Optional[bool] = None,
    ref: Optional[str] = None,
    scan_decision_cb=None,
    reviewed_pin: Optional[str] = None,
    reviewed_scan_findings: tuple = (),
    scan_notes: Optional[list] = None,
    python_deps: bool = True,
    assume_deps_consent: bool = False,
    catalog: Optional[dict] = None,
    allow_removed: bool = False,
    before_swap=None,
    app_title: Optional[str] = None,
    inspected_sha: Optional[str] = None,
    capability_consent: Optional[dict] = None,
    expected_name: Optional[str] = None,
) -> tuple[Path, dict, str]:
    """Clone a Git plugin and atomically record its source and exact revision.

    *reviewed_pin* is the curated-catalog sha for this install; the scan trusts the tree
    only when the checked-out revision is exactly that sha (an annotated-tag pin is peeled to
    its commit first — HEAD can only ever be the commit). *reviewed_scan_findings* (the entry's
    maintainer-reviewed findings) reach the scan only under that same condition, so an off-pin
    ``--ref`` checkout is judged on every finding; each one applied is appended to *scan_notes* when given
    (the caller's result ``warnings``) instead of printed. *python_deps* False refuses active
    replacements; it never bypasses PM dependency admission. *assume_deps_consent* is the
    caller's ``--yes-deps`` answer carried into the publication consent gate, so a headless
    install of an active replacement is not refused non-interactively (#122134). *catalog*
    (``{"name", "repo", "tier", "pin"}``) is recorded on the install-metadata record with the
    checked-out sha — provenance lives OUTSIDE the plugin tree, so a repo cannot forge it;
    its ``pin`` is kept only when the checkout satisfies it (a ``--ref`` install is off-pin).
    *allow_removed* records that the user knowingly bypassed the kill list.
    *before_swap(manifest, tree)* runs on the manifest-checked clone BEFORE the security scan, so
    the single scan and portable-package check admit the merged tree (file-count/size limits
    included). It may return the relative paths it merged in, which a scan block then attributes,
    and may raise :class:`PluginOperationError` to abort (re-pin consent). *accept_caution* decides a
    caution scan verdict on its own when *force* only means "replace the existing tree" (an update's
    re-clone); None lets *force* decide both, as ``install --force`` does. *inspected_sha*: see
    :func:`_clone_at_reviewed_commit`. *expected_name* (a restored receipt's reviewed name) refuses a
    tree whose plugin name differs, before the plugin lock, scan or any publication."""
    requested_revision = _pc()._normalize_exact_revision(ref) if ref is not None else None
    try:
        git_url, subdir = _pc()._resolve_git_url(identifier)
    except ValueError as e:
        raise _pc().PluginOperationError(str(e), failure_class="invalid_source") from e

    plugins_dir = _pc()._plugins_dir()
    source = _pc()._canonical_source(git_url, subdir)
    old_metadata = _pc()._read_install_metadata()

    # Reinstalling the same pinned source retains its pin, even if its plugin
    # directory was manually removed. Moving a pin requires an explicit --ref.
    if requested_revision is None:
        pins = [e for e in old_metadata.values() if e.get("source") == source and e.get("pinned") is True]
        if len(pins) == 1 and isinstance(pins[0].get("revision"), str):
            requested_revision = _pc()._normalize_exact_revision(pins[0]["revision"])

    with tempfile.TemporaryDirectory(prefix=".install-", dir=plugins_dir) as tmp, ExitStack() as owner:
        tmp_clone = Path(tmp) / "plugin"
        installed_revision = _clone_at_reviewed_commit(tmp_clone, git_url, requested_revision, inspected_sha, subdir,
                                                       catalog_pin=bool(catalog))
        git_exe = _pc()._resolve_git_executable()
        at_reviewed_pin = bool(reviewed_pin) and installed_revision == (
            _pc()._git_resolve_commit(tmp_clone, git_exe, reviewed_pin) if git_exe and reviewed_pin else reviewed_pin)
        tmp_target = _pc()._resolve_subdir_within(tmp_clone, subdir) if subdir else tmp_clone
        _ensure_tree_readable(tmp_target, plugins_dir)
        manifest = _read_manifest_for_install(tmp_target)
        if capability_consent is not None:
            from hermes_cli.plugin_capabilities import validate_install_consent
            validate_install_consent(manifest, installed_revision, capability_consent)
        plugin_name = manifest.get("name") or (
            subdir.rstrip("/").rsplit("/", 1)[-1] if subdir else _pc()._repo_name_from_url(git_url))
        _refuse_other_name(str(plugin_name), expected_name)
        if not allow_removed:  # every install surface lands here, before any dependency is resolved
            from hermes_cli.plugins_cmd_catalog import raise_if_removed
            raise_if_removed(identifier, git_url, str(plugin_name), *((catalog["name"],) if catalog else ()))
        link = plugins_dir / str(plugin_name)
        from pm.filesystem import is_junction
        if "/" not in str(plugin_name) and (link.is_symlink() or is_junction(link)):
            # A provider's own installer (e.g. `mnemosyne-hermes install`) links its package here; the
            # name is fine, the slot is taken. Say so instead of blaming the manifest.
            raise _pc().PluginOperationError(
                f"Plugin '{plugin_name}' is already installed outside the catalog: {link} is a link to "
                f"{os.path.realpath(link)}. Delete that link to install the catalog version.",
                failure_class="already_installed")
        try:
            target = _pc()._sanitize_plugin_name(plugin_name, plugins_dir)
        except ValueError as e:
            raise _pc().PluginOperationError(str(e), failure_class="manifest_invalid") from e
        _refuse_provider_plugins_folder_name(plugin_name, target, old_metadata.get(plugin_name), source)
        _check_manifest_version(manifest, plugin_name)
        # One owner per plugin: an `install --ref` publishing between an unattended updater's hold
        # check and its publication would be overwritten (the updater holds this lock across both).
        from hermes_cli.plugins_auto_update import plugin_update_lock
        owner.enter_context(plugin_update_lock(target))
        old_metadata = _pc()._read_install_metadata()
        prior = old_metadata.get(plugin_name)
        # `install --force --ref` is the documented way to move a pin, so a reinstall of the same
        # source is an update: it replaces the plugin's code, never the user's state.
        tracked_edits: list[str] = []
        if (before_swap is None and force and target.is_dir() and not target.is_symlink()
                and isinstance(prior, dict) and prior.get("source") == source):
            from hermes_cli.plugins_cmd_catalog import _carry_user_files, _local_changes
            local, tracked_edits = _local_changes(target)

            def _carry(_manifest, tree):
                return _carry_user_files(target, tree, local)
            before_swap = _carry
        # A callback may merge user-owned state into the candidate tree; run it first so one scan
        # admits the final bytes.
        merged = before_swap(manifest, tmp_target) if before_swap is not None else None
        # Scan BEFORE anything is moved into place; raises PluginScanBlocked when blocked.
        _pc()._scan_merged_tree(tmp_target, identifier, merged, force=force if accept_caution is None else accept_caution,
                                scan_decision_cb=scan_decision_cb, reviewed_pin=at_reviewed_pin,
                                reviewed=reviewed_scan_findings if at_reviewed_pin else (), notes=scan_notes)
        if not python_deps:
            from pm.plugin_declarations import read_python_declaration
            from pm.plugins_state import is_active_model_provider_dir
            from pm.workspace import enabled_plugin_dirs

            if target.resolve() in enabled_plugin_dirs(installing=target) or (
                is_active_model_provider_dir(tmp_target, target)
                and read_python_declaration(tmp_target).installs_packages
            ):
                raise _pc().PluginOperationError(
                    ("--no-deps cannot replace an active plugin." if target.exists()
                     else "--no-deps cannot install an active model-provider plugin with Python dependencies.")
                    + " Retry without --no-deps; PM must prepare its dependencies before publication.",
                    failure_class="already_installed")
        _refuse_unavailable_portable_plugin(plugin_name, tmp_target, app_title)

        if target.exists() and not force:
            from pm.environments import cli_command_name
            from pm.paths import repo_root

            raise _pc().PluginOperationError(
                f"Plugin '{plugin_name}' already exists. Use force reinstall "
                f"or run `{cli_command_name(repo_root())} plugins update {plugin_name}`.",
                failure_class="already_installed")
        if target.exists() and requested_revision is None and isinstance(prior, dict) and prior.get("pinned") is True:
            raise _pc().PluginOperationError(
                f"Plugin '{plugin_name}' is pinned. Reinstall it with an explicit "
                "--ref <40-character commit SHA> to change its source or revision.", failure_class="already_installed")

        record: dict[str, object] = {
            "pinned": requested_revision is not None,
            "revision": installed_revision,
            "source": source,
        }
        record.update(_reviewed_link_pin(catalog, record, tmp_clone))
        # Saved update_url tag (settled: claims vs provenance): the
        # manifest's update_url is COPIED into the row at install. Check
        # time compares manifest vs tag; a mismatch is needs-fixing and
        # only `hermes plugins trust-update-url` moves the tag.
        if manifest.get("update_url"):
            from hermes_cli.plugins_updates import https_update_url
            try:
                record["update_url"] = https_update_url(manifest["update_url"])
            except ValueError as exc:
                raise _pc().PluginOperationError(f"Plugin '{plugin_name}' {exc}", failure_class="manifest_invalid") from exc
        if catalog:
            # ``sha`` = the commit checked out; ``pin`` = the reviewed catalog sha it satisfies (the
            # annotated-tag object for a tag pin), empty when installed off-pin via ``--ref``.
            record["catalog"] = {
                **catalog,
                "sha": installed_revision,
                "pin": reviewed_pin if at_reviewed_pin else "",
            }
            from hermes_cli.plugins_cmd_catalog import write_catalog_sidecar_record
            write_catalog_sidecar_record(tmp_target, catalog, installed_revision)
        if allow_removed:
            record["allow_removed"] = True
        from hermes_cli.plugins_provenance import stamp_subdir_tree
        stamp_subdir_tree(record, tmp_target)  # subdirectory sources only; other rows are unchanged
        new_metadata = {**old_metadata, plugin_name: record}
        _confirm_restore_activation(str(plugin_name), tmp_target, target, expected_name)
        from hermes_cli.plugins_transaction import publish_plugin

        if tracked_edits:
            from hermes_cli.plugins_cmd_catalog import _stash_local_files
            # Outside the plugins dir: the discovery scanners recurse into every subdirectory there.
            backup = plugins_dir.parent / "plugins-backup" / f"{target.name}-{str(prior.get('revision') or 'old')[:8]}"
            _stash_local_files(target, tracked_edits, backup)
            _pc()._console().print(
                f"[yellow]Local edits to {len(tracked_edits)} tracked file(s) were not carried over; "
                f"copies are under {backup} (re-apply by hand).[/yellow]")
        try:
            publish_plugin(tmp_target, target, old_metadata, new_metadata, require_consent=True,
                           assume_consent=assume_deps_consent)
        except Exception as exc:
            raise _pc().PluginOperationError(f"Plugin '{plugin_name}' was not published: {exc}",
                                             failure_class=_publish_failure_class(exc)) from exc

    if not _pc()._looks_like_plugin_dir(target):
        logger.warning("%s has no plugin.yaml / __init__.py; may not be a valid plugin", plugin_name)
    _pc()._copy_example_files(target, _pc()._console())
    installed_manifest = _pc()._read_manifest(target)
    return target, installed_manifest, installed_manifest.get("name") or target.name


# ---- iuf c1 ----
def _publish_failure_class(exc: BaseException) -> str:
    """Why publication failed, from the exception TYPE at this raise site. Publication is the PM
    dependency sync (plugins_transaction.publish_plugin -> pm.client.sync_venv): a consent refusal
    keeps the class plugins_transaction tagged, a filesystem error keeps its kind, and everything
    else PM raised (InstallError, ResolutionConflict, AdmissionRefused, a worker error) is a
    dependency failure."""
    from hermes_cli.observability.shared_metrics_fields import tagged_failure_class

    tagged = tagged_failure_class(exc) if isinstance(exc, _pc().PluginOperationError) else None
    if tagged and tagged != "other":
        return tagged
    if isinstance(exc, PermissionError):
        return "permission"
    if isinstance(exc, OSError) and not isinstance(exc, (ConnectionError, TimeoutError)):
        return "filesystem_error"
    return "deps_failed"
# ---- end iuf c1 ----


def recorded_install(install: Callable[[], tuple], *, catalog_name: Optional[str], identifier: str) -> tuple:
    """Run one plugin install attempt (a core ``(target, manifest, installed_name)`` call) and record
    it as a shared-metrics extension install: failed when it raises, success unless it replaced an
    already-installed plugin (a reinstall is not an install)."""
    from hermes_cli.observability.shared_metrics_events import record_extension_install

    source = "catalog" if catalog_name else ("local" if identifier.startswith("file://") else "url")
    before = set(_pc()._read_install_metadata())
    try:
        result = install()
    except Exception as exc:
        record_extension_install(kind="plugin", source=source, name=catalog_name, outcome="failed", error=exc)
        raise
    if result[2] not in before:
        record_extension_install(kind="plugin", source=source, name=catalog_name, outcome="success")
    return result


def _refuse_other_name(plugin_name: str, expected_name: Optional[str]) -> None:
    """Refuse a cloned tree whose plugin name is not the reviewed *expected_name* (None: no hold)."""
    if expected_name is not None and plugin_name != expected_name:
        raise _pc().PluginOperationError(
            f"This source now provides plugin '{plugin_name}', not '{expected_name}' as reviewed; "
            "nothing was installed.", failure_class="invalid_source")


def _restore_activation_reasons(plugin_name: str, staged: Path, target: Path) -> list[str]:
    """What publishing *staged* at *target* switches on without the installer asking: this home's own
    selection of the name (``plugins.enabled`` / ``memory.provider``), a default-on model provider, and
    capability grants already recorded for the name (legacy ``allow_*`` keys included)."""
    from hermes_cli.plugin_capabilities import CAPABILITY_REGISTRY, plugin_capability_granted
    from pm.plugins_state import is_active_model_provider_dir
    from pm.workspace import staged_plugin_active

    reasons = []
    if is_active_model_provider_dir(staged, target):
        reasons.append("it is a model-provider plugin, which runs as soon as it is installed (no enable step)")
    elif staged_plugin_active(staged, target):
        reasons.append("this profile's config already turns it on (plugins.enabled or memory.provider), "
                       "so it runs as soon as it is installed")
    granted = sorted(cap for cap in CAPABILITY_REGISTRY if plugin_capability_granted(plugin_name, cap))
    if granted:
        reasons.append(f"this profile already grants '{plugin_name}': {', '.join(granted)}; "
                       "the restored code gets those permissions without a new question")
    return reasons


def _confirm_restore_activation(plugin_name: str, staged: Path, target: Path,
                                expected_name: Optional[str]) -> None:
    """Before a restored receipt (*expected_name* set) is published, ask the user to accept everything
    that makes it live at once (:func:`_restore_activation_reasons`); a decline or a session nobody can
    answer refuses the install before anything is written. Nothing to accept asks nothing: the normal
    prompts decide. Any other install (*expected_name* None) is not asked here."""
    if expected_name is None:
        return
    reasons = _restore_activation_reasons(plugin_name, staged, target)
    if not reasons:
        return
    console = _pc()._console()
    console.print(f"[yellow]Restoring '{plugin_name}' turns it on immediately:[/yellow]")
    for reason in reasons:
        console.print(f"  - {reason}")
    undo = (f"Run the restore in a terminal to answer, or first run `hermes plugins disable {plugin_name}` "
            f"and clear plugins.entries.{plugin_name} in config.yaml.")
    if not _pc()._is_tty():
        raise _pc().PluginOperationError(
            f"Plugin '{plugin_name}' would run with existing settings and nobody could approve that "
            f"(non-interactive); nothing was installed. {undo}", failure_class="non_interactive")
    if not _pc()._ask_yes(f"  Install '{plugin_name}' and let it run with these settings? [y/N]: "):
        raise _pc().PluginOperationError(
            f"Plugin '{plugin_name}' was not installed: you declined running it with existing settings. {undo}",
            failure_class="other")


def _announce_source(identifier: str, console, *, brief: bool,
                     reviewed: tuple = ()) -> tuple[Optional[Any], str]:
    """``(catalog entry or None, install identifier)``, printing where the install comes from: the
    catalog pin (plus the entry's description unless *brief*) or the custom-source warning. Any set
    *reviewed* identity value (name, commit) needs a Git source, so a catalog name is refused."""
    from hermes_cli import plugins_cmd_catalog as catalog
    if not catalog.looks_like_catalog_name(identifier):
        console.print("[yellow]Warning:[/yellow] custom (unreviewed) source — not from the Hermes catalog.")
        return None, identifier
    if any(reviewed):
        _pc()._fail(console, "[red]Error:[/red] a reviewed identity needs a Git source, not a catalog name.")
    entry = catalog.resolve_catalog_name(identifier, console)
    console.print(f"[bold]{entry.name}[/bold] [cyan]\\[{entry.tier}][/cyan] [dim]pinned @ {entry.sha[:8]}[/dim]")
    if not brief:
        console.print(catalog.entry_capability_summary(entry))
    return entry, entry.install_identifier


def _not_enabled_notice(target: Path, installed_name: str) -> str:
    """The install outcome line when the operator did not enable *installed_name*. Provider discovery
    loads a provider plugin without a ``plugins.enabled`` entry (``providers._scan_home_layer``), so
    for one it does not skip via ``plugins.disabled`` the line says it is active and how to turn it off."""
    from providers import _plugin_disabled
    if _pc()._default_on(target, "user") and not _plugin_disabled(target):
        return (f"[dim]Plugin installed. Provider plugins are active without an entry in plugins.enabled; "
                f"`hermes plugins disable {installed_name}` turns it off.[/dim]")
    return (f"[dim]Plugin installed but not enabled. "
            f"Run `hermes plugins enable {installed_name}` to activate.[/dim]")


@_one_pm_worker
def cmd_install(
    identifier: str,
    force: bool = False,
    enable: Optional[bool] = None,
    ref: Optional[str] = None,
    allow_removed: bool = False,
    no_deps: bool = False,
    yes_deps: bool = False,
    brief: bool = False,
    expected_name: Optional[str] = None,
    inspected_sha: Optional[str] = None,
) -> None:
    """Install a plugin from the curated catalog (bare name), a Git URL, or owner/repo shorthand.

    A catalog hit installs the reviewed pinned SHA and records catalog membership in the shared install
    metadata. An explicit different ``--ref`` is a custom pin. URLs/shorthand are custom sources. Every
    install is checked against the catalog kill list unless *allow_removed*.
    *enable* None prompts "Enable now? [y/N]"; True/False skip the prompt.
    *yes_deps* is ``--yes-deps``: the explicit answer to the Python-deps consent
    question, so non-interactive installs (SSH automation, CI, Docker entrypoints)
    finish in one run instead of being refused and left for an ``enable`` that
    cannot recover a refused publication (#122134). The default without it stays
    fail-closed in non-interactive sessions.
    *brief* is for a caller that already told the user what is being installed and why (first-time
    setup): the catalog line, questions, warnings, errors and the outcome print, the catalog
    description, clone line and default "Installed" panel do not.
    *expected_name* / *inspected_sha* hold a Git-source install to a reviewed identity (a restored
    receipt): the plugin name and the exact commit, pinned or not, are checked before publication.
    """
    from hermes_cli import plugins_cmd_catalog as catalog
    console = _pc()._console()
    entry, identifier = _announce_source(identifier, console, brief=brief, reviewed=(expected_name, inspected_sha))
    if allow_removed:
        console.print(
            "[bold red]WARNING:[/bold red] [red]--allow-removed set — skipping the catalog kill-list check. "
            "This plugin may have been removed for security reasons.[/red]")

    try:
        git_url, _subdir = _pc()._resolve_git_url(identifier)
        if not allow_removed:
            catalog.raise_if_removed(identifier, git_url, *((entry.name,) if entry else ()))
    except (ValueError, _pc().PluginOperationError) as e:
        _pc()._fail(console, f"[red]Error:[/red] {e}")
    if git_url.startswith(("http://", "file://")):
        console.print(
            "[yellow]Warning:[/yellow] Using insecure/local URL scheme. "
            "Consider using https:// or git@ for production installs.")

    if not brief:
        from agent.redaction.url_display import mask_url_credentials
        console.print(f"[dim]Cloning {mask_url_credentials(git_url)}{f' (subdir: {_subdir})' if _subdir else ''}...[/dim]")
    _interactive_scan_decision = interactive_scan_decision(console, "Install")

    def _install() -> tuple:
        if entry is not None:
            return catalog.install_catalog_entry(
                entry, force=force, ref=ref, allow_removed=allow_removed, scan_decision_cb=_interactive_scan_decision,
                python_deps=not no_deps, assume_deps_consent=yes_deps)
        return _pc()._install_plugin_core(
            identifier, force=force, ref=ref, scan_decision_cb=_interactive_scan_decision,
            python_deps=not no_deps, allow_removed=allow_removed, assume_deps_consent=yes_deps,
            expected_name=expected_name, inspected_sha=inspected_sha)

    from pm.workspace import enabled_plugin_dirs

    was_active = {path.resolve() for path in enabled_plugin_dirs()}
    from hermes_cli.observability.shared_metrics.install_origin import install_origin

    try:
        with install_origin("user"):  # `hermes plugins install` (or setup's import step): a person asked
            target, installed_manifest, installed_name = recorded_install(
                _install, catalog_name=entry.name if entry is not None else None, identifier=identifier)
    except _pc().PluginOperationError as e:
        # The message quotes plugin and catalog text (findings, a reviewed reason): never parsed as markup.
        _pc()._fail(console, f"[red]{'Blocked' if isinstance(e, _pc().PluginScanBlocked) else 'Error'}:[/red] "
                             f"{e.as_markup()}", emoji=False)
    if not _pc()._looks_like_plugin_dir(target):
        console.print(
            f"[yellow]Warning:[/yellow] {installed_name} doesn't contain plugin.yaml, "
            f"plugin.json, or __init__.py. It may not be a valid Hermes plugin.")
    _prompt_plugin_env_vars(installed_manifest, console)

    # Active replacements (and default-on model providers) settled consent against the staged tree
    # before PM prepared or published it. Do not present a second, ineffective veto.
    from providers import _plugin_disabled
    active_after = target.resolve() in enabled_plugin_dirs()
    is_default_on_provider = _pc()._default_on(target, "user") and not _plugin_disabled(target)
    already_active = active_after and (target.resolve() in was_active or not is_default_on_provider)
    should_enable = False if no_deps else enable
    if no_deps:
        console.print("[dim]--no-deps: skipping dependency consent; the plugin stays disabled.[/dim]")
    # A memory provider activates through memory.provider alone; the loader never reads plugins.enabled.
    # Decide from the installed tree's code (not a text match): catalog category "memory" also holds hooks,
    # context engines and skills, and a hook's docstring may name MemoryProvider.
    from plugins.memory import _defines_memory_provider
    is_memory_provider = _defines_memory_provider(target)
    if should_enable is None and not already_active and not is_default_on_provider:
        should_enable = _pc()._is_tty() and _pc()._ask_yes(
            f"  Use '{installed_name}' as the memory provider now? [y/N]: " if is_memory_provider
            else f"  Enable '{installed_name}' now? [y/N]: ")
    deps_ok, deps_reason = (True, None)
    if should_enable and not active_after:
        deps_ok, deps_reason = _install_plugin_python_deps(installed_manifest, target, console,
                                                           assume_yes=yes_deps)

    _pc()._display_after_install(target, identifier, brief=brief)

    # ONE admission transaction for the enable (C13): resolve the candidate
    # union (enabled members + this target) and commit the config in the
    # same step — env and config change together or not at all. No
    # duplicate sync here: nothing was resolved before this point.
    if should_enable and not deps_ok:
        # Consent declined/skipped: nothing was installed or changed, so
        # enabling is refused without touching config or environment.
        console.print(
            f"[red]✗[/red] Cannot enable [bold]{installed_name}[/bold]: "
            f"{deps_reason}"
        )
        console.print(
            "[dim]The plugin stays installed but disabled; re-enable "
            "after resolving the conflict.[/dim]"
        )
        should_enable = False

    # already_active is PM's selection (plugins.enabled): it settles dependency consent, not memory.provider.
    # An explicit --enable still selects the provider, repairing installs that listed it in plugins.enabled.
    activate = False
    if already_active and not (is_memory_provider and enable):
        activate = bool(should_enable)
        console.print("[dim]Replacement installed; plugin selection was not changed.[/dim]")
    elif is_memory_provider:
        _select_memory_provider(target.name, console, select=should_enable)
    elif should_enable:
        from hermes_cli.plugins_admission import AdmissionRefused

        try:
            _pc()._set_plugin_enabled(installed_name, enable=True, console=console)
        except AdmissionRefused:
            console.print(
                "[dim]The plugin stays installed but disabled; re-enable "
                "after resolving the conflict.[/dim]"
            )
        else:
            activate = True
            console.print(
                f"[green]✓[/green] Plugin [bold]{installed_name}[/bold] enabled.",
            )
    else:
        console.print(_not_enabled_notice(target, installed_name))

    from hermes_cli.plugin_provider_requests import requires_auth_notice
    if notice := requires_auth_notice(installed_manifest):
        console.print(f"[yellow]{notice}[/yellow]")
    # Non-interactive installs and declines leave declared capabilities ungranted (fail closed).
    declared_caps = _pc()._declared_capabilities_from_manifest(installed_manifest, installed_name)
    if declared_caps:
        _pc()._run_capability_consent(console, installed_name, declared_caps, context="install")
    if activate and not is_memory_provider:
        # Loads it into the running gateway now (handlers live) or says what needs a restart (#87770).
        # A "y" at the Enable-now prompt counts: without the nudge the gateway never loads the plugin
        # (its MCP servers stay absent from every session) and nothing tells the user to restart.
        from hermes_cli.plugins_activation import report_activation
        report_activation(console, installed_name)
    _pc()._settings_cli().offer_settings_after_install(console, installed_name, target, brief=brief)
    console.print()


def install_receipt(receipt: PluginReceipt) -> bool:
    """Install one receipt through the normal install path, held to its reviewed identity: its
    origin (never a catalog name, so a receipt cannot redirect the source), its name and its exact
    revision even when unpinned. Never ``--force`` (no overwrite) and never ``--enable``: the
    installer's own prompts decide enabling and grants. True only when the install completed."""
    name, revision = receipt.name, receipt.revision
    if not revision:
        print(f"  {name}: not installed: the receipt names no revision, so there is no reviewed commit "
              "to hold it to. Install it by hand with `hermes plugins install` after reviewing it.")
        return False
    print(f"Installing {name} from {receipt.origin} at {revision[:12]} (source scope: {receipt.scope})")
    try:
        cmd_install(receipt.origin, ref=revision if receipt.pinned else None,
                    expected_name=name, inspected_sha=revision)
    except _pc().PluginOperationError as exc:
        print(f"  {name}: not installed: {exc}")
        return False
    except SystemExit:  # cmd_install already printed why
        print(f"  {name}: not installed.")
        return False
    return True


def _select_memory_provider(name: str, console, *, select: bool) -> None:
    """Make *name* the live memory provider (deps prepared through PM first, as ``hermes memory setup``
    does), or say how to; ``plugins enable`` cannot activate one (#119909)."""
    if not select:
        console.print(
            f"[dim]Memory provider installed but not active. Run `hermes memory setup` "
            f"(or set memory.provider: {name}) to use it.[/dim]")
        return
    from hermes_cli.memory_setup import prepare_memory_provider_dependencies
    from plugins.memory import find_provider_dir
    if find_provider_dir(name) is None:  # never save a provider name the loader cannot resolve
        console.print(f"[red]✗[/red] {name} does not resolve as a memory provider; memory.provider is unchanged.")
        return
    try:
        prepare_memory_provider_dependencies(name)
    except Exception as exc:  # resolver conflict, network, PM refusal: report, leave the selection alone
        logger.debug("memory provider %s dependency preparation failed", name, exc_info=True)
        console.print(f"[red]✗[/red] Could not prepare {name}'s dependencies: {exc}")
        console.print("[dim]memory.provider is unchanged; run `hermes memory setup` after resolving it.[/dim]")
        return
    # The loader refuses a provider parked in plugins.disabled; lift that through the same admission transaction.
    from hermes_cli.plugins_admission import AdmissionRefused
    expected_config = _pc()._plugin_selection_version()
    disabled, aliases = _pc()._get_disabled_set(), _pc()._plugin_aliases(name)
    if disabled & aliases:
        try:
            _pc()._admit_and_save_plugin_sets(_pc()._get_enabled_set(), disabled - aliases,
                                              console=console, action=f"Re-enable '{name}'",
                                              expected_config=expected_config)
        except AdmissionRefused:
            console.print("[dim]memory.provider is unchanged.[/dim]")
            return
    previous = _pc()._get_current_memory_provider()
    _pc()._save_memory_provider(name)
    console.print(
        f"[green]✓[/green] [bold]{name}[/bold] set as memory.provider"
        f"{f' (replacing {previous})' if previous and previous != name else ''}. "
        f"Run `hermes memory setup {name}` to configure it; new sessions use it.")


def _catalog_install_on_disk(catalog_name: str, ref: Optional[str],
                             inspected_sha: Optional[str] = None) -> Optional[tuple]:
    """``(target, manifest, installed_name)`` of the installed, not enabled tree whose install record
    names catalog entry *catalog_name*, else None. A refused enable leaves the published clone in
    place (there is no rollback), so the card's Try again, or the model asking again, stopped at
    "already exists" on a second clone and the plugin could never be turned on from the card.
    Like ``hermes plugins enable``, the tree is used at the commit it has; an explicit *ref*, or the
    commit an install dialog reviewed (*inspected_sha*), only matches a tree checked out at that commit.
    Any other tree is not reused: the fresh install then answers "already exists" instead of enabling
    code nobody reviewed."""
    from hermes_cli.plugins_cmd_catalog import catalog_install_record
    target = _pc()._catalog_installed_dir(catalog_name)
    if target is None:
        return None
    record = catalog_install_record(target) or {}
    installed_sha = str(record.get("sha") or "").lower()
    if ref and installed_sha != ref.lower():
        return None
    # The dialog may name the commit or, from the catalog entry, the annotated tag the tree was installed at.
    if inspected_sha and inspected_sha.lower() not in {installed_sha, str(record.get("pin") or "").lower()} - {""}:
        return None
    manifest = _pc()._read_manifest(target)
    installed_name = manifest.get("name") or target.name
    return None if {installed_name, target.name} & _pc()._get_enabled_set() else (target, manifest, installed_name)


def _resolve_source(identifier: str, catalog_name: Optional[str]) -> tuple:
    """``(entry, identifier, warnings, error)``: the catalog entry (None for a custom source), the
    identifier to clone, the warnings so far, and the refusal result when there is one."""
    from hermes_cli import plugins_cmd_catalog as catalog
    warnings: list[str] = []
    entry = None
    if catalog_name:
        entry = catalog.get_live_catalog_entry(catalog_name)
        if entry is None:
            return None, identifier, warnings, {"ok": False, "error": f"'{catalog_name}' is not in the Hermes plugin catalog."}
        warnings.extend(_known_issue_warnings(entry))
        if note := catalog.shipped_name_note(entry):
            warnings.append(note)
        identifier = entry.install_identifier
    else:
        warnings.append("Custom (unreviewed) source — not from the Hermes catalog.")
    try:
        git_url = _pc()._resolve_git_url(identifier)[0]
        if git_url.startswith(("http://", "file://")):
            warnings.append("Insecure URL scheme; prefer https:// or git@ for production installs.")
        catalog.raise_if_removed(identifier, git_url, *((entry.name,) if entry else ()))
    except ValueError:
        pass
    except _pc().PluginOperationError as exc:
        return entry, identifier, warnings, {"ok": False, "error": str(exc)}
    return entry, identifier, warnings, None


def _place_tree(entry, identifier: str, *, force: bool, ref: Optional[str], assume_deps_consent: bool,
                step: Callable[[InstallPhase], None], inspected_sha: Optional[str] = None,
                scan_notes: Optional[list] = None, capability_consent: Optional[dict] = None) -> tuple | dict:
    """``(target, manifest, installed_name)`` of the tree to enable, or the error result. A catalog
    entry already on disk and not enabled (an earlier enable was refused) is used as it is, unless
    an approved *ref* names another commit; a fresh install clones at *ref* when set, else the pin.
    With no *ref*, either source is held to *inspected_sha* when given: a catalog entry re-pinned since
    the dialog read it is refused like a moved branch, and only a tree on disk at that commit is reused.
    *scan_notes* collects the maintainer-reviewed findings a catalog install's scan let through."""
    from hermes_cli import plugins_cmd_catalog as catalog
    ref = (ref or "").strip() or None
    inspected_sha = None if ref else inspected_sha
    on_disk = _catalog_install_on_disk(entry.name, ref, inspected_sha) if entry is not None and not force else None
    if on_disk is not None:
        if capability_consent is not None:
            from hermes_cli.plugin_capabilities import validate_install_consent
            try:
                validate_install_consent(on_disk[1], _installed_revision_for_consent(on_disk[0], on_disk[2]),
                                         capability_consent)
            except _pc().PluginSourceMoved as exc:
                return {"ok": False, "error": str(exc), "source_moved": True}
        return on_disk

    def _install() -> tuple:
        if entry is not None:
            return catalog.install_catalog_entry(entry, force=force, ref=ref, allow_removed=False,
                                                 assume_deps_consent=assume_deps_consent, inspected_sha=inspected_sha,
                                                 scan_notes=scan_notes, capability_consent=capability_consent)
        return _pc()._install_plugin_core(identifier, force=force, ref=ref, assume_deps_consent=assume_deps_consent,
                                          inspected_sha=inspected_sha, capability_consent=capability_consent)

    step(InstallPhase.downloading)
    try:
        return recorded_install(_install, catalog_name=entry.name if entry is not None else None,
                                identifier=identifier)
    except _pc().PluginScanBlocked as exc:
        return scan_blocked_result(exc)
    except _pc().PluginOperationError as exc:
        return {"ok": False, "error": str(exc), **({"source_moved": True} if isinstance(exc, _pc().PluginSourceMoved) else {})}


_ENABLE_RACE_ATTEMPTS = 3


def _enable_placed(installed_name: str, deps, step: Callable[[InstallPhase], None], *,
                   unless_disabled: bool, arrived: Callable[[], None] = lambda: None) -> dict:
    """``{"enabled": bool}`` (False: *unless_disabled* and ``plugins.disabled`` names it when the enable
    writes), else the refusal result (``"ok": False``). Enabling admits the plugin, and admission resolves
    its Python dependencies."""
    from hermes_cli.plugins_admission import AdmissionRefused, SelectionRaced

    if deps:
        step(InstallPhase.python_packages)
    try:
        # _set_plugin_enabled serializes per home itself (parallel install-card rows). It re-reads the
        # selection each attempt, so an enable another writer's selection change beat (a second
        # installer, a profile's gateway, an operator's disable) re-applies to theirs; past a few such
        # races it is reported.
        for attempt in range(_ENABLE_RACE_ATTEMPTS):
            try:
                enabled = _pc()._set_plugin_enabled(installed_name, enable=True, unless_disabled=unless_disabled,
                                                    together=arrived if deps else None)
                break
            except SelectionRaced:
                if attempt == _ENABLE_RACE_ATTEMPTS - 1:
                    raise
    except (AdmissionRefused, _pc().PluginOperationError) as exc:
        # raced: other writers kept changing the selection; a later attempt has nothing to wait out.
        return {"ok": False, "error": f"enable refused: {exc}", "plugin_name": installed_name, "enabled": False,
                **({"raced": True} if isinstance(exc, SelectionRaced) else {})}
    arrived()
    return {"enabled": enabled}


@_one_pm_worker
def dashboard_install_plugin(
    identifier: str, *, force: bool, enable: bool, catalog_name: Optional[str] = None,
    ref: Optional[str] = None, assume_deps_consent: Optional[bool] = None,
    on_step: Optional[Callable[[InstallPhase], None]] = None, inspected_sha: Optional[str] = None,
    unattended: bool = False, capability_consent: Optional[dict] = None,
) -> dict[str, Any]:
    """Non-interactive install for the dashboard/TUI. *catalog_name* installs a curated entry at its
    pinned SHA (identifier may be empty); *ref* pins either source to one full commit SHA (same
    contract as ``--ref``); every path enforces the kill list (no GUI bypass). *assume_deps_consent*
    is consent the caller holds for the Python deps, so no terminal is needed to answer the gate.
    None (a user's Install click) is the consent the fresh-install enable already acts on: a plugin
    the config already selects (``memory.provider``) would otherwise be refused every time, while
    the same plugin unselected installs and enables. A forced replacement still needs explicit consent.
    *on_step* hears each slow phase as it starts (the catalog card draws it under its bar). *inspected_sha*
    is the commit an install dialog reviewed: a custom source whose branch moved since, or a catalog entry
    re-pinned since, is refused. *unattended* (an automatic install nobody asked for) never lifts a
    ``plugins.disabled`` entry, one written while the download ran included: the plugin is placed but
    left off (``"enabled": False, "kept_disabled": True``)."""
    if assume_deps_consent is None:
        assume_deps_consent = enable and not force
    step = on_step or (lambda _phase: None)
    if inspected_sha:
        # The dialog's inspection is spent either way; re-opening it must read the source again.
        from hermes_cli.plugins_cmd_inspect import forget_inspection
        forget_inspection(identifier, catalog_name=catalog_name)
    entry, identifier, warnings, error = _resolve_source(identifier, catalog_name)
    if error is not None:
        return error
    from hermes_cli.observability.shared_metrics.install_origin import install_origin
    from hermes_cli.plugins_admission import enable_queue

    # A click (dashboard, Desktop, TUI) is a user's install; an unattended one is named by its caller.
    with enable_queue().arriving() if enable and not unattended else nullcontext(lambda: None) as arrived:
        with nullcontext() if unattended else install_origin("user"):
            placed = _place_tree(entry, identifier, force=force, ref=ref, assume_deps_consent=assume_deps_consent,
                                 step=step, inspected_sha=inspected_sha, scan_notes=warnings,
                                 capability_consent=capability_consent)
        if isinstance(placed, dict):
            return placed
        target, _, _ = placed
        from hermes_cli.plugins_auto_update import plugin_update_lock
        with plugin_update_lock(target) if capability_consent is not None else nullcontext():
            return _finish_dashboard_install(placed, entry=entry, warnings=warnings, step=step, enable=enable,
                                             unattended=unattended, capability_consent=capability_consent,
                                             arrived=arrived)


def _installed_revision_for_consent(target: Path, installed_name: str) -> str:
    """Installed commit SHA for consent re-validation under ``plugin_update_lock``.

    Full-repo checkouts hold their own ``.git``; subdirectory installs publish only the subdirectory
    and record their commit in ``.install-metadata.json``. Requiring ``(target / ".git").exists()``
    stops ``git rev-parse HEAD`` from walking up to an unrelated ancestor repo.
    """
    if (target / ".git").exists():
        git_exe = _pc()._resolve_git_executable()
        if not git_exe:
            return ""
        try:
            return _pc()._git_head_revision(target, git_exe)
        except _pc().PluginOperationError:
            return ""
    meta = _pc()._read_install_metadata()
    record = meta.get(installed_name) or meta.get(target.name)
    revision = record.get("revision") if isinstance(record, dict) else None
    return revision.strip().lower() if isinstance(revision, str) else ""


def _finish_dashboard_install(placed: tuple, *, entry, warnings: list, step, enable: bool,
                              unattended: bool, capability_consent: Optional[dict],
                              arrived: Callable[[], None] = lambda: None) -> dict[str, Any]:
    """Re-read the published tree under the existing update lock through consent and activation."""
    target, installed_manifest, installed_name = placed
    if capability_consent is not None:
        from hermes_cli.plugin_capabilities import pending_capabilities, record_consent, validate_install_consent
        installed_manifest = _pc()._read_manifest(target)
        installed_sha = _installed_revision_for_consent(target, installed_name)
        try:
            validate_install_consent(installed_manifest, installed_sha, capability_consent)
        except _pc().PluginSourceMoved as exc:
            return {"ok": False, "error": str(exc), "source_moved": True}
        declared = _pc()._declared_capabilities_from_manifest(installed_manifest, installed_name)
        record_consent(installed_name, pending_capabilities(installed_name, declared), declared)
    deps = _pc()._python_dependency_summary(target, warnings)
    needs_python_sync = False
    if deps:
        from pm.plugin_declarations import needs_workspace_member, read_python_declaration
        from pm.workspace import enabled_member_dirs

        try:
            decl = read_python_declaration(target)
            needs_python_sync = needs_workspace_member(decl) or (
                decl.installs_packages and bool(enabled_member_dirs())
            )
        except (OSError, ValueError):
            needs_python_sync = True
    kept_disabled = False
    if enable:
        outcome = _enable_placed(installed_name, needs_python_sync, step, unless_disabled=unattended,
                                 arrived=arrived)
        if outcome.get("ok") is False:
            return outcome
        kept_disabled, enable = not outcome["enabled"], outcome["enabled"]
    ap = target / "after-install.md"
    # Deps first, then load: the plugin activates in this process (TUI/Desktop server subscribers see it)
    # and in the running gateway; ``activation`` says what is live now vs next session (#87770).
    from hermes_cli.plugins_activation import activate_plugin_now
    if enable:
        step(InstallPhase.loading_tools)
    activated = activate_plugin_now(installed_name) if enable else {
        "gateway_reloaded": False, "activation": None, "restart_required": False}
    return {
        "ok": True, "plugin_name": installed_name, "warnings": warnings,
        "python_dependencies": deps,
        "missing_env": [s["name"] for s in _pc()._missing_env_specs(installed_manifest)],
        "after_install_path": str(ap) if ap.exists() else None, "enabled": enable, **activated,
        "known_issues": list(entry.known_issues) if entry else [],
        **({"kept_disabled": True} if kept_disabled else {}),
    }
