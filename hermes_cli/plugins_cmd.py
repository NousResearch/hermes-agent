"""``hermes plugins`` CLI subcommand — install, update, remove, and list plugins.

Facade: shared primitives (errors, console/config helpers, manifest reading, discovery, enable/disable
selection) and the dispatch table live here; each verb family lives in a ``plugins_cmd_<topic>.py``
sibling (install, update, remove, git, capabilities, toggle, listing, catalog)."""

from __future__ import annotations

import functools
import logging
import os
import shutil
import sys
import threading
from pathlib import Path
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NoReturn, Optional

if TYPE_CHECKING:
    from rich.text import Text

from hermes_constants import get_hermes_home, hermes_home_key, mkdir_under_hermes_home
from plugins.context_engine import normalize_engine_name
from hermes_cli.config import cfg_get
from hermes_cli.config_store import managed_key_refusal
from hermes_cli.plugin_capabilities import _child_dict
from hermes_cli.plugins_manifest import package_manifest_version
# Tests patch these two on the facade; the install/remove siblings read them through it.
from hermes_cli.secret_prompt import masked_secret_prompt
from utils import rmtree_readonly

# Topical siblings. The facade re-exports what other modules, tests and the old updater import from
# ``hermes_cli.plugins_cmd``; sibling bodies read those names back through the facade at call time.
from hermes_cli.plugins_cmd_capabilities import (
    _declared_capabilities_for_key, _declared_capabilities_from_manifest, _resolve_tool_override_grant,
    _run_capability_consent, cmd_capabilities,
)
from hermes_cli.plugins_cmd_git import (
    _EXACT_COMMIT_RE, _canonical_source, _checkout_exact_revision, _clone_plugin_repo, _git_head_revision,
    _git_or_raise, _git_pull_plugin_dir, _git_resolve_commit, _normalize_exact_revision, _pin_annotation,
    _read_install_metadata, _run_plugin_git, _safe_git_error, _scrub_cloned_origin, _update_install_record,
    _write_install_metadata, pinned_revision,
)
from hermes_cli.plugins_cmd_install import (
    _check_manifest_version, _consent_python_deps, _display_after_install, _install_plugin_core,
    _install_plugin_python_deps, _prompt_plugin_env_vars, _python_dependency_summary,
    _read_manifest_for_install, cmd_install, dashboard_install_plugin,
)
from hermes_cli.plugins_cmd_listing import (
    _entry_status, _filter_plugin_entries, _literal, cmd_list, cmd_show,
)
from hermes_cli.plugins_cmd_remove import (
    _marker_names, _remove_plugin_core, cmd_remove, dashboard_remove_user_plugin,
)
from hermes_cli.plugins_cmd_toggle import (
    _discover_context_engines, _persist_plugin_selection, _provider_categories, _run_composite_fallback,
    cmd_toggle,
)
from hermes_cli.plugins_cmd_update import (
    _clear_plugin_bytecode, cmd_adopt, cmd_check_updates, cmd_trust_update_url, cmd_update,
    dashboard_update_user_plugin,
)

logger = logging.getLogger(__name__)
_DEFAULT_CLONE_TIMEOUT_SECONDS = 300
_MAX_CLONE_TIMEOUT_SECONDS = 3600
_CLONE_TIMEOUT_HINT = "On a slow connection, raise plugins.clone_timeout_seconds in config.yaml."


def _resolve_git_executable() -> Optional[str]:
    """The git plugin operations run: PM's pinned git, then PATH, then the usual install dirs
    (``PATH`` may be minimal)."""
    from hermes_cli.boot_bootstrap import _git_binary

    found = _git_binary()
    if found:
        return found
    if os.name == "nt":
        roots = [
            os.environ.get("ProgramFiles", r"C:\Program Files"),
            os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
        ]
        local = os.environ.get("LOCALAPPDATA", "")
        if local:
            roots.append(os.path.join(local, "Programs"))
        candidates = [os.path.join(r, "Git", sub, "git.exe") for r in roots for sub in ("cmd", "bin")]
    else:
        candidates = ["/usr/bin/git", "/usr/local/bin/git", "/bin/git"]
    # _git_binary refused macOS's uninstalled CLT stub (it opens Apple's install dialog when
    # launched); /usr/bin/git is that stub, so the fallback asks the same question.
    from hermes_platform.resolver.git import is_usable_git_executable

    return next((c for c in candidates if c and os.path.isfile(c) and is_usable_git_executable(c)), None)


class PluginOperationError(Exception):
    """Recoverable plugin install/update failure (CLI exits; HTTP maps to 4xx).

    ``failure_class`` names the raise site for the extension-install metric (a closed name from
    ``shared_metrics_contract.EXTENSION_PLUGIN_FAILURE_CLASSES``); untagged sites read ``other``.
    """

    failure_class = "other"

    def __init__(self, *args, failure_class: Optional[str] = None):
        super().__init__(*args)
        if failure_class is not None:
            self.failure_class = failure_class

    def as_markup(self) -> str:
        # The report already escaped its raw fields. Rich consumes a backslash
        # even before non-tags like [1], so quote every opening bracket only.
        return str(self).replace("[", r"\[[none][/]")


class PluginSourceMoved(PluginOperationError):
    """The source is no longer at the commit the install dialog reviewed. Clients answer it by reading
    the source again (``plugins.manage`` error ``data.reason == "source_moved"``), never by resending."""

    failure_class = "clone_failed"


class PluginScanBlocked(PluginOperationError):
    """Plugin failed the security scan and was not installed."""

    failure_class = "scan_blocked"

    def __init__(self, message: str, scan_result=None):
        super().__init__(message)
        self.scan_result = scan_result


class PluginRunsProfile(PluginOperationError):
    """The plugin runs a profile elsewhere, so it is not disabled or removed; the message is complete."""


def _refuse_while_running_profiles(name: str, aliases: set, *, action: str) -> None:
    """:class:`PluginRunsProfile` when a ``profiles_run_elsewhere`` marker names this plugin: only the
    plugin's own turn-off clears the marker, and until then no host process runs that profile.

    The enable list and the ``plugins/`` tree are per profile. A disable in a named profile is refused
    for that profile's marker; in the default profile, whose plugins the host runs, for any profile's.
    A marker does not say which profile's copy of the plugin wrote it, so a remove, which deletes the
    copy, is refused for any profile's marker wherever it is asked.
    """
    from hermes_cli.profiles_run_elsewhere import profiles_run_by_plugin
    marked = profiles_run_by_plugin(aliases, get_hermes_home(), whole_root=action == "remove")
    if marked:
        which = f"profile{'s' if len(marked) > 1 else ''} {', '.join(map(repr, marked))}"
        raise PluginRunsProfile(f"Cannot {action} plugin '{name}' while it is running {which} elsewhere. "
                                f"Turn it off for {which} first, or pass --force.")


def _console():
    """A fresh Rich console (rich is imported lazily)."""
    from rich.console import Console
    return Console()


def _table(columns, **kwargs):
    """A Rich ``Table(**kwargs)`` with ``(header, style)`` *columns* added in order."""
    from rich.table import Table
    table = Table(**kwargs)
    for header, style in columns:
        table.add_column(header, style=style)
    return table


def _is_tty() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def _fail(console, message: str | Text, *, emoji: Optional[bool] = None) -> NoReturn:
    """Print *message* and exit 1."""
    console.print(message, emoji=emoji)
    sys.exit(1)


def _ask_yes(prompt: str, reader=input) -> bool:
    """One y/N question; EOF / Ctrl-C count as "no"."""
    try:
        answer = reader(prompt).strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return answer in {"y", "yes"}


def _config_value(*keys: str, default: Any) -> Any:
    """Read ``keys`` from config.yaml; *default* on a missing key or any load failure."""
    try:
        from hermes_cli.config import load_config
        return cfg_get(load_config(), *keys, default=default)
    except Exception:
        return default


def _clone_timeout_seconds() -> int:
    """Deadline for plugin clone and pinned fetch, scoped to the active profile."""
    value = _config_value("plugins", "clone_timeout_seconds", default=_DEFAULT_CLONE_TIMEOUT_SECONDS)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        logger.warning("plugins.clone_timeout_seconds must be a positive integer; using %ss",
                       _DEFAULT_CLONE_TIMEOUT_SECONDS)
        return _DEFAULT_CLONE_TIMEOUT_SECONDS
    if value > _MAX_CLONE_TIMEOUT_SECONDS:
        logger.warning("plugins.clone_timeout_seconds exceeds %ss; clamping", _MAX_CLONE_TIMEOUT_SECONDS)
        return _MAX_CLONE_TIMEOUT_SECONDS
    return value


def _config_name_set(*keys: str) -> set:
    """A list-valued config key as a set (empty on any failure or non-list)."""
    value = _config_value(*keys, default=[])
    return set(value) if isinstance(value, list) else set()


def _config_str(*keys: str, default: str) -> str:
    """A string config key; empty/missing/failed reads coerce to *default*."""
    return _config_value(*keys, default=default) or default


def _write_config_value(section: str, key: str, value: Any) -> None:
    """Persist ``config[section][key] = value`` to config.yaml via key-level write."""
    from hermes_cli.config import is_managed, managed_error
    from hermes_cli.config_store import ConfigStore

    if is_managed():
        managed_error("save configuration")
        return
    ConfigStore.active().set_key(f"{section}.{key}", value)


def _scan_on_install_enabled() -> bool:
    """Install/update-time security scanning; on by default, off via ``plugins.scan_on_install: false``."""
    return bool(_config_value("plugins", "scan_on_install", default=True))


def _scan_plugin_tree(plugin_dir: Path, identifier: str, *, force: bool, scan_decision_cb=None,
                      reviewed_pin: bool = False, reviewed: tuple = (), notes: Optional[list] = None):
    """Scan *plugin_dir* and enforce the install policy.

    Verdicts: safe → proceed; caution → needs confirmation (``force=True`` or a truthy
    ``scan_decision_cb(result)``); dangerous → always blocked (:class:`PluginScanBlocked`).
    *reviewed_pin* marks a tree checked out at a curated-catalog sha: that exact tree passed
    the same scanner at admission with a human reading the caution findings, so caution is
    accepted without a prompt (the Desktop has none). Dangerous still blocks — a signature
    added after review is exactly the case the backstop exists for. *reviewed* is the catalog entry's
    ``reviewed_scan_findings``, which the caller passes only for a tree at that entry's pin: those exact
    findings were read by a maintainer and leave the verdict; each is reported with its reason, appended
    to *notes* (the caller's result ``warnings``, which Desktop and the dashboard show) or else printed.
    Returns the ScanResult, or None when scanning is disabled.
    """
    if not _scan_on_install_enabled():
        return None
    from hermes_cli.plugins_install_scan import (
        format_scan_report, reviewed_finding_lines, scan_plugin, should_allow_plugin_install)
    result = scan_plugin(plugin_dir, source=identifier, reviewed=reviewed)
    reviewed_note = "".join(f"\n  REVIEWED {line}" for line in reviewed_finding_lines(result))
    allowed, reason = should_allow_plugin_install(result, force=force)
    if allowed is None and reviewed_pin:
        allowed, reason = True, "Caution verdict accepted: reviewed catalog pin"

    if allowed is None and scan_decision_cb is not None:
        try:
            if scan_decision_cb(result):
                allowed = True
                reason = "Caution verdict accepted by user"
        except Exception:
            logger.exception("plugin scan decision callback failed")

    if allowed is not True:
        raise PluginScanBlocked(
            f"Security scan blocked plugin install: {reason}\n\n"
            f"{format_scan_report(result)}{reviewed_note}\n"
            "Review the findings above. Install only plugins from sources "
            "you trust. (Scanning can be configured via "
            "plugins.scan_on_install in config.yaml.)",
            scan_result=result)
    logger.info("plugin scan passed for %s: %s", plugin_dir.name, reason)
    if notes is not None:
        notes.extend(f"Security scan: {line}" for line in reviewed_finding_lines(result))
    elif reviewed_note:
        # The reason is catalog text: printed literally, never as Rich markup.
        _console().print(f"Security scan:{reviewed_note}", highlight=False, markup=False, emoji=False)
    return result


def _preserved_files_note(exc: PluginScanBlocked, merged: list[str]) -> str:
    """Scan-block text for a tree that also holds user files preserved from the installed copy."""
    preserved = set(merged)
    findings = exc.scan_result.findings if exc.scan_result is not None else ()
    hits = sorted({f.file for f in findings if f.file in preserved})
    if hits:
        from tools.skills_guard import _one_line

        note = ("These findings come from user files preserved from the installed copy: "
                f"{', '.join(map(_one_line, hits))}. Move or remove them and retry the update.")
    else:
        note = "The scanned tree included user files preserved from the installed copy."
    return f"{exc}\n\n{note}"


def _scan_merged_tree(plugin_dir: Path, identifier: str, merged: Optional[list[str]], **kwargs):
    """:func:`_scan_plugin_tree` for a candidate that may hold carried user files (*merged*).

    A block then names the findings that sit in those files, so user data does not read as a
    malicious upstream revision; the original block stays chained as the cause.
    """
    try:
        return _scan_plugin_tree(plugin_dir, identifier, **kwargs)
    except PluginScanBlocked as exc:
        if not merged:
            raise
        raise PluginScanBlocked(_preserved_files_note(exc, merged), scan_result=exc.scan_result) from exc


def _plugins_dir() -> Path:
    """Return the user plugins directory, creating it if needed."""
    return mkdir_under_hermes_home(get_hermes_home() / "plugins")


def _sanitize_plugin_name(name: str, plugins_dir: Path, *, allow_subdir: bool = False) -> Path:
    """Validate a plugin name and return the safe target path inside *plugins_dir*.

    Raises ``ValueError`` on traversal or a target outside the plugins directory. ``allow_subdir``
    permits forward slashes so category keys like ``web/firecrawl`` can be looked up
    (``..`` and backslashes stay rejected); install paths keep ``False`` — a clone lands top-level.
    """
    if allow_subdir and name:
        name = name.strip("/")
    if not name:
        raise ValueError("Plugin name must not be empty.")
    if name in {".", ".."}:
        raise ValueError(f"Invalid plugin name '{name}': must not reference the plugins directory itself.")
    for bad in ("\\", "..") if allow_subdir else ("/", "\\", ".."):
        if bad in name:
            raise ValueError(f"Invalid plugin name '{name}': must not contain '{bad}'.")

    target = (plugins_dir / name).resolve()
    plugins_resolved = plugins_dir.resolve()
    if target == plugins_resolved:
        raise ValueError(f"Invalid plugin name '{name}': resolves to the plugins directory itself.")
    if plugins_resolved not in target.parents:
        raise ValueError(f"Invalid plugin name '{name}': resolves outside the plugins directory.")
    return target


_GITHUB_BROWSER_SEGMENTS = {
    "actions", "blob", "commit", "commits", "issues", "pull", "pulls", "releases", "tree", "wiki",
}
_URL_SCHEMES = ("https://", "http://", "git@", "ssh://", "file://")


def _resolve_git_url(identifier: str) -> tuple[str, Optional[str]]:
    """Turn an identifier into a cloneable Git URL and optional subdirectory.

    ``http://`` and ``file://`` are accepted but trigger a security warning at install time.
    """
    if identifier.startswith(_URL_SCHEMES):
        if identifier.startswith("https://github.com/"):
            path = identifier[len("https://github.com/") :]
            path = path.split("?", 1)[0].split("#", 1)[0].strip("/")
            parts = path.split("/")
            if len(parts) >= 3 and all(parts[:2]) and parts[2] in _GITHUB_BROWSER_SEGMENTS:
                repo = parts[1].removesuffix(".git")
                subdir = None
                if parts[2] == "tree" and len(parts) >= 5:
                    subdir = "/".join(p for p in parts[4:] if p).strip("/") or None
                return f"https://github.com/{parts[0]}/{repo}.git", subdir

        # Explicit ``#subdir`` fragment — unambiguous for any scheme.
        if "#" in identifier:
            git_url, _, frag = identifier.partition("#")
            return git_url, (frag.strip("/") or None)
        # Natural ``.git/`` boundary (GitHub-style URLs).
        git_url, marker, subdir = identifier.partition(".git/")
        if marker:
            return git_url + ".git", (subdir.strip("/") or None)
        return identifier, None

    # owner/repo[/subdir...] or owner/repo#subdir shorthand (the catalog spells subdirs with ``#``).
    identifier, _, fragment = identifier.partition("#")
    parts = [p for p in identifier.strip("/").split("/") if p]
    if len(parts) >= 2:
        subdir = "/".join([*parts[2:], *fragment.split("/")]).strip("/")
        return f"https://github.com/{parts[0]}/{parts[1]}.git", (subdir or None)
    raise ValueError(
        f"Invalid plugin identifier: '{identifier}'. "
        "Use a Git URL or 'owner/repo' shorthand (optionally with a subdirectory: "
        "'owner/repo/path/to/plugin').")


def _resolve_subdir_within(clone_root: Path, subdir: str) -> Path:
    """Resolve ``subdir`` inside ``clone_root``; ``..``, absolute paths and symlinks may not
    escape the clone. Raises ``PluginOperationError`` if it escapes, is missing, or is a file."""
    clone_root = clone_root.resolve()
    candidate = (clone_root / subdir).resolve()
    if candidate != clone_root and clone_root not in candidate.parents:
        raise PluginOperationError(f"Plugin subdirectory '{subdir}' escapes the repository.",
                                   failure_class="invalid_source")
    if not candidate.exists():
        raise PluginOperationError(f"Plugin subdirectory '{subdir}' does not exist in the repository.",
                                   failure_class="invalid_source")
    if not candidate.is_dir():
        raise PluginOperationError(f"Plugin subdirectory '{subdir}' is not a directory.",
                                   failure_class="invalid_source")
    return candidate


def _repo_name_from_url(url: str) -> str:
    """Repo name from a Git URL (last path component; ssh-style ``git@host:repo`` splits on ':')."""
    name = url.rstrip("/").removesuffix(".git").rsplit("/", 1)[-1]
    if ":" in name:
        name = name.rsplit(":", 1)[-1].rsplit("/", 1)[-1]
    return name


def _native_manifest_file(plugin_dir: Path) -> Optional[Path]:
    """``plugin.yaml`` (or ``plugin.yml``) under *plugin_dir*, or None when neither exists."""
    from pm.plugin_declarations import native_manifest_file

    try:
        return native_manifest_file(plugin_dir)
    except ValueError as exc:
        raise PluginOperationError(str(exc), failure_class="manifest_invalid") from exc


def _has_portable_manifest(plugin_dir: Path) -> bool:
    """True when ``plugin.json`` exists (or is a symlink, even dangling) under *plugin_dir*."""
    portable_file = plugin_dir / "plugin.json"
    return portable_file.exists() or portable_file.is_symlink()


def _load_yaml_manifest(manifest_file: Path):
    """``yaml.safe_load`` of *manifest_file* (``{}`` when empty); raises on any read/parse error."""
    from pm.plugin_declarations import read_native_manifest

    return read_native_manifest(manifest_file)


def _read_manifest(plugin_dir: Path) -> dict:
    """Read a native or portable manifest, preferring native YAML."""
    manifest_file = _native_manifest_file(plugin_dir)
    if manifest_file is None:
        if not _has_portable_manifest(plugin_dir):
            return {}
        try:
            from hermes_cli.agent_plugins import read_agent_plugin_manifest
            return read_agent_plugin_manifest(plugin_dir)[0]
        except Exception as e:
            logger.warning("Failed to read plugin.json in %s: %s", plugin_dir, e)
            return {}
    try:
        return _load_yaml_manifest(manifest_file)
    except Exception as e:
        logger.warning("Failed to read plugin.yaml in %s: %s", plugin_dir, e)
        return {}


def _looks_like_plugin_dir(target: Path) -> bool:
    """True when *target* has a native/portable manifest or a package ``__init__.py``."""
    return (
        _native_manifest_file(target) is not None
        or (target / "plugin.json").exists()
        or (target / "__init__.py").exists())


_MANIFEST_NAMES = frozenset({"plugin.yaml", "plugin.yml", "plugin.json"})


def _copy_example_files(plugin_dir: Path, console) -> None:
    """Copy ``*.example`` files to their real names (``config.yaml.example`` -> ``config.yaml``),
    never overwriting an existing file so reinstall keeps user config. A symlinked example or
    destination is skipped: copying through it would read or write outside the plugin directory.
    A manifest example is skipped too: install and update judge the manifest the plugin ships, before
    this runs, so one appearing here would take effect without those checks."""
    for example_file in plugin_dir.glob("*.example"):
        real_name = example_file.stem
        real_path = plugin_dir / real_name
        if example_file.is_symlink() or real_path.is_symlink():
            from rich.markup import escape
            console.print(f"[yellow]Warning:[/yellow] Skipped {escape(example_file.name)}: "
                          f"{escape(real_name)} or its example is a symlink", emoji=False)
            continue
        if real_path.exists():
            continue
        if real_name.lower() in _MANIFEST_NAMES:
            console.print(f"[yellow]Warning:[/yellow] Skipped {example_file.name}: a plugin must ship its "
                          f"manifest as {real_name}")
            continue
        try:
            shutil.copy2(example_file, real_path)
            console.print(f"[dim]  Created {real_name} from {example_file.name}[/dim]")
        except OSError as e:
            console.print(f"[yellow]Warning:[/yellow] Failed to copy {example_file.name}: {e}")


def _missing_env_specs(manifest: dict) -> list[dict]:
    """``requires_env`` entries (plain names or ``{name, description, url, secret}`` dicts,
    normalised to dicts; nameless entries dropped) whose variable is unset in ``~/.hermes/.env``."""
    env_specs = [
        {"name": entry} if isinstance(entry, str) else entry
        for entry in manifest.get("requires_env") or []
        if isinstance(entry, str) or (isinstance(entry, dict) and entry.get("name"))
    ]
    if not env_specs:
        return []
    from hermes_cli.config import get_env_value
    return [s for s in env_specs if not get_env_value(s["name"])]


def _clone_failure_message(git_url: str, git_error: str) -> str:
    """Plain-words clone failure: what to check (address, network, private repo), raw git text last.

    The text reaches ``_fail`` -> Rich ``console.print``: escape the git output so ``[...]`` in it is
    not parsed as markup."""
    from rich.markup import escape
    from agent.redaction.url_display import mask_url_credentials
    return (f"Could not download the plugin from {mask_url_credentials(git_url)}. Check the address (browse the catalog "
            "with `hermes plugins search`), check your internet connection, or, if the repository "
            "is private, sign in first with `gh auth login` (or set GITHUB_TOKEN in your .env).\n"
            f"Details: {escape(git_error.strip())}")


def _require_installed_plugin(name: str, plugins_dir: Path, console) -> Path:
    """The plugin path if it exists; else exit 1 (invalid name, or a listing of installed plugins)."""
    try:
        target = _sanitize_plugin_name(name, plugins_dir, allow_subdir=True)
    except ValueError as e:
        from pm.filesystem import is_junction
        link = plugins_dir / name.strip("/")
        if link.parent == plugins_dir and (link.is_symlink() or is_junction(link)):
            from rich.markup import escape
            _fail(console, f"[red]Error:[/red] Plugin '{escape(name)}' is a link to {escape(os.path.realpath(link))}, outside the "
                           "plugins directory, and Hermes does not change files there. Pull updates in that "
                           "checkout, or delete the link to remove the plugin.")
        _fail(console, f"[red]Error:[/red] {e}")
    if not target.exists():
        target = _resolved_user_plugin_dir(name)
        if target is None:
            _fail(console, _unknown_plugin_message(name, downloaded_only=True))
    return target


def _unknown_plugin_message(name: str, *, downloaded_only: bool = False, entries=None) -> Text:
    """``No plugin named ...`` (or an ambiguity error naming every match) with the exact-name rule."""
    if entries is None:
        entries = _discover_all_plugins(for_maintenance=True) if downloaded_only else _discover_all_plugins()
    from hermes_cli.left_core_migration import legacy_plugin_alias, moved_plugin_hint
    target = legacy_plugin_alias(name) or name
    ambiguous = [entry for entry in entries if target == entry[0]]
    if len(ambiguous) <= 1:
        ambiguous = _leaf_matches(entries, name, for_maintenance=downloaded_only)
    if len(ambiguous) > 1:
        listing = ", ".join(f"{e[5]} ({e[4]})" for e in ambiguous)
        message = _literal(f"Ambiguous plugin name '{name}'.", "red")
        return message.append(f" Matches multiple plugins: {listing}. Use the full key (e.g. `{ambiguous[0][5]}`).")
    scope = (" This command only works on downloaded plugins; bundled ones can only be enabled or disabled."
             if downloaded_only else " Bundled plugins can only be enabled or disabled.")
    message = _literal(f"No plugin named '{name}'.", "red")
    if project := [row for row in _project_plugins() if _answers_to(row, name)]:
        for row in project:
            if owner := next((other for other in entries if _names_plugin(other, row[5])), None):
                return message.append(f" In this folder it names the project plugin {row[5]} ({row[4]}), but its key also "
                                      f"names the installed plugin {owner[5]} ({owner[4]}), so switching it would switch "
                                      "that one. Rename the project plugin to switch it on its own.")
        listing = ", ".join(f"{row[5]} ({row[4]})" for row in project)
        return message.append(f" In this folder it names a project plugin: {listing}. Only `hermes plugins list`, "
                              "`show`, `enable` and `disable` work on project plugins, by their full key.")
    if moved := moved_plugin_hint(name):
        return message.append(f" {moved}")
    return message.append(" Run `hermes plugins list` to see the exact names "
            f"(nested plugins use their full key, e.g. web/firecrawl).{scope} "
            "To add one: `hermes plugins install <owner/repo>`.")


# ``plugins.disabled`` is an explicit deny-list that wins over the ``plugins.enabled`` allow-list.
_get_disabled_set = functools.partial(_config_name_set, "plugins", "disabled")
_get_enabled_set = functools.partial(_config_name_set, "plugins", "enabled")


def _save_enabled_set(enabled: set) -> None:
    """Frozen old-updater import: never resurrect a raw plugin-selection write."""
    from hermes_cli._old_updater import stop_historical_updater

    stop_historical_updater("hermes_cli.plugins_cmd._save_enabled_set")


def _plugin_selection_version() -> str:
    from hermes_cli.runtime_state import _digest
    return _digest(get_hermes_home() / "config.yaml") or "missing"


def _admit_and_save_plugin_sets(
    enabled: set, disabled: set, *, extra_dirs=(), console=None, action: str = "enable", expected_config=None,
    plugin: Optional[str] = None, settled=(),
) -> None:
    """ONE admission authority for proposed enabled/disabled sets (C13):
    the candidate union is resolved against the ACTIVE environment and
    the config commits inside the same worker-owned PM transaction — a refusal or a config-write failure
    publishes nothing: previous config bytes AND previous environment
    stay exactly in place. Raises :class:`AdmissionRefused` (UI callers
    catch and surface it — admission never auto-disables to fit); a resolver
    conflict raises its :class:`DependencyConflict` subclass naming *plugin*."""
    from hermes_cli.plugins_admission import AdmissionRefused, DependencyConflict, admit_plugin_set_change

    try:
        admit_plugin_set_change(
            enabled, disabled, active_plugins_dir=_plugins_dir(), extra_dirs=extra_dirs, expected_config=expected_config,
            plugin=plugin, settled=settled,
        )
    except DependencyConflict as exc:
        # `hermes pm install` cannot fix a conflict, so the retry hint below would mislead here.
        if console is not None:
            console.print("[red]✗[/red]", _literal(exc))
            console.print("[dim]config.yaml and the active environment are unchanged.[/dim]")
        raise
    except AdmissionRefused as exc:
        if console is not None:
            from pm.nix_admission import nix_package

            console.print("[red]✗[/red]", _literal(f"{action} refused: {exc}"))
            # A Nix refusal names its own remedy; `hermes pm install` cannot add to the package.
            retry = "" if nix_package() is not None else " Run `hermes pm install` to resolve dependencies, then retry."
            console.print(f"[dim]config.yaml and the active environment are unchanged.{retry}[/dim]")
        raise



_BASIC_AUTH_PLUGIN_KEYS = frozenset({"basic", "dashboard_auth/basic"})


def ensure_basic_auth_plugin_enabled_in_config(cfg: dict) -> bool:
    """Drop the bundled basic dashboard-auth plugin from ``plugins.disabled`` in *cfg*.

    ``hermes setup`` / ``hermes plugins disable basic`` can park it there while
    ``dashboard.basic_auth`` is configured, and password auth then silently fails.
    Returns True when modified.
    """
    plugins_cfg = cfg.get("plugins")
    if not isinstance(plugins_cfg, dict):
        return False
    disabled = plugins_cfg.get("disabled")
    if not isinstance(disabled, list) or not (set(disabled) & _BASIC_AUTH_PLUGIN_KEYS):
        return False
    plugins_cfg["disabled"] = sorted(set(disabled) - _BASIC_AUTH_PLUGIN_KEYS)
    return True


def _discard_key_and_leaf(names: set, key: str) -> None:
    """Drop *key* and its bare leaf (``web/exa`` -> ``exa``) from *names*, so a
    stale legacy bare-name entry can't keep vetoing the canonical key."""
    names.discard(key)
    names.discard(key.split("/")[-1])


def _plugin_aliases(key: str, entries: Optional[list] = None) -> set:
    """Every spelling a config list may hold for *key*: the key, its bare leaf and the manifest name.
    The loader matches BOTH the canonical key (``web/firecrawl``) and the manifest name
    (``web-firecrawl``), so a stale entry under any form vetoes an enable ("explicit disable wins").
    Pass *entries* to reuse one :func:`_discover_all_plugins` scan across several keys."""
    from hermes_cli.plugin_identity import plugin_identity
    names = {key.split("/")[-1], *plugin_identity(key)}
    names.update(e[0] for e in (_discover_all_plugins() if entries is None else entries) if e[5] == key)
    return names


def _project_aliases(project: tuple, entries: _PluginInventory, disabled: set) -> tuple[set, str]:
    """``(aliases, blocked)`` for switching the *project* row: the config entries by which the loader knows it and
    no other plugin, and why it stays off when an entry of *disabled* it shares with another plugin must stay."""
    from hermes_cli.plugin_identity import keyed_identity, plugin_identity
    key = project[5]
    siblings = _project_plugins()
    others = [row for row in (*entries, *siblings) if row[5] != key]
    broken = {**entries.errors, **siblings.errors}  # the loader reads no key from these
    own = keyed_identity(key, project[0], {row[5] for row in others if row[4] not in broken})
    aliases = {key, *own.difference(*(plugin_identity(row[5], row[0]) for row in others))}
    shared = min((own - aliases) & disabled, default=None)
    if shared is None:
        return aliases, ""
    owners = [row[5] for row in others if _names_plugin(row, shared)]
    listing = ", ".join(f"'{owner}'" for owner in owners)
    remedy = (f"Rename one of them to enable only '{key}'." if shared in owners else
              f"To enable only '{key}', replace '{shared}' with {listing} in plugins.disabled in config.yaml, then retry.")
    return aliases, f"'{shared}' in plugins.disabled turns off both '{key}' and {listing}. {remedy}"


def _activate_key(key: str, *, enable: bool, console=None, force: bool = False,
                  project: Optional[tuple] = None) -> bool:
    """Transactionally persist canonical *key*, purging aliases from the opposing list.

    False when the lists already say so (nothing written). PM owns the selection and dependency
    publication together, so every CLI/dashboard activation surface goes through the same admission
    transaction instead of writing ``config.yaml`` directly. A disable also drops the plugin's toolset from
    the saved lists, and raises :class:`PluginRunsProfile` while the plugin runs a profile elsewhere, unless
    *force*. *project* is the row of a project plugin: the folder chose its names, so an entry that names
    another plugin is never purged as one of them (:class:`PluginOperationError` when such an entry keeps it
    disabled), and no saved toolset list changes (sessions never load it)."""
    enabled, disabled = _get_enabled_set(), _get_disabled_set()
    entries = _discover_all_plugins()
    aliases, blocked = _project_aliases(project, entries, disabled) if project else (_plugin_aliases(key, entries), "")
    if enable and blocked:
        raise PluginOperationError(blocked)
    target, other = (enabled, disabled) if enable else (disabled, enabled)
    # A plugin an update disabled is retried by later updates; disabling it yourself stops that.
    if key in target and not (aliases & other) and not (not enable and _disabled_by_update(key, aliases)):
        return False
    after_enabled, after_disabled = set(enabled), set(disabled)
    _apply_activation(after_enabled, after_disabled, key, aliases, enable=enable, exact=project is not None)
    _refuse_pinned_selection([(project or _find_plugin_entry(key, entries=entries), enable)], after_enabled, after_disabled,
                             {row[5] for row in (*entries, *(_project_plugins() if project else ()))})
    if not enable and not force:
        _refuse_while_running_profiles(key, _marker_names(key, entries), action="disable")
    # Loads the plugin, whose registration may write config: after the refusal, while it still loads.
    toolset_key = None if enable or project else _saved_list_toolset_key(key)
    _set_plugin_enabled(key, enable=enable, aliases=aliases, console=console, exact=project is not None)
    if not enable and not project:
        _toggle_plugin_toolset(key, enable=False, toolset_key=toolset_key)
    return True


def _refuse_pinned_selection(changes, enabled: set, disabled: set, keys: set) -> None:
    """:class:`PluginOperationError` when a list the administrator's managed config pins outranks one of
    *changes* (``(entry, enable)`` pairs): saving would report success and change nothing. *enabled* and
    *disabled* are the lists about to be saved, *keys* every discovered plugin key (:func:`_plugin_status`).
    A plugin that needs no list entry can still be switched through the list that is not pinned."""
    pinned_enabled, pinned_disabled = (managed_key_refusal(f"plugins.{name}", "change") for name in ("enabled", "disabled"))
    if not (pinned_enabled or pinned_disabled):
        return
    enabled = _get_enabled_set() if pinned_enabled else enabled
    disabled = _get_disabled_set() if pinned_disabled else disabled
    active = _category_active_names()
    for entry, enable in changes:
        if entry is None or ((status := _entry_status(entry, enabled, disabled, active, keys)) == "enabled") == enable:
            continue
        # The disabled list wins at load, so only a plugin no list turns off is held by the enabled list.
        refusal = pinned_enabled if status == "not enabled" else pinned_disabled
        raise PluginOperationError(f"Plugin '{entry[5]}' stays {'off' if enable else 'on'}. "
                                   f"{refusal or pinned_enabled or pinned_disabled}")


def _disabled_by_update(key: str, aliases) -> bool:
    """Whether an update disabled this plugin and will retry it (``pm.plugin_eviction`` records it)."""
    from pm.plugins_state import RECORD
    from pm.plugins_state import read_home_selection

    record = ((read_home_selection(get_hermes_home()) or {}).get("plugins") or {}).get(RECORD)
    return isinstance(record, dict) and bool({key, *aliases} & set(record))


def _forget_plugin_config(aliases: set, mcp_servers: set[str] | tuple[str, ...] = ()) -> dict[str, Any]:
    """Drop every trace of a removed plugin (its :func:`_plugin_aliases`, taken BEFORE the tree went)
    from config.yaml: allow/deny-list entries, ``plugins.entries.<id>`` grants, ``plugins.mcp_tools``
    entries owned by the plugin, and a ``memory.provider`` selection naming it. A later reinstall under
    the same name must start from the "Enable now?" decision, not inherit a stale enable or grant
    (#54336); a dangling ``memory.provider`` would make the next agent init re-clone the plugin from
    the catalog, silently undoing the uninstall.
    Returns ``{"cleared_memory_provider": True}`` when the selection was reset."""
    from hermes_cli.config import load_config, save_config
    config = load_config()
    changed = False
    result: dict[str, Any] = {}
    plugins_cfg = config.get("plugins")
    if isinstance(plugins_cfg, dict):
        for list_key in ("enabled", "disabled"):
            names = plugins_cfg.get(list_key)
            if isinstance(names, list) and aliases & set(names):
                plugins_cfg[list_key] = sorted(set(names) - aliases)
                changed = True
        entries = plugins_cfg.get("entries")
        if isinstance(entries, dict) and aliases & set(entries):
            for alias in aliases & set(entries):
                del entries[alias]
            changed = True
        mcp_tools = plugins_cfg.get("mcp_tools")
        owned_servers = set(mcp_servers)
        if isinstance(mcp_tools, dict) and owned_servers & set(mcp_tools):
            for server_name in owned_servers & set(mcp_tools):
                del mcp_tools[server_name]
            changed = True
    memory_cfg = config.get("memory")
    if isinstance(memory_cfg, dict) and str(memory_cfg.get("provider") or "").strip() in aliases:
        memory_cfg["provider"] = ""
        changed, result = True, {"cleared_memory_provider": True}
    if changed:
        save_config(config)
    return result


# One lock per Hermes home. The Desktop install card enables several plugins at once, each on its own
# thread; without it every thread read the same config version and all but the first commit were
# refused as stale. The version check in PM stays: it still catches an edit from another process.
_SELECTION_LOCKS: dict[str, threading.Lock] = {}
_SELECTION_LOCKS_GUARD = threading.Lock()


def _selection_lock() -> threading.Lock:
    with _SELECTION_LOCKS_GUARD:
        return _SELECTION_LOCKS.setdefault(hermes_home_key(), threading.Lock())


_INSTALLER_PASS_WAIT = 120.0  # seconds a selection write waits for another process's default-plugins pass


def _enable_together(name: str, aliases, arrived: Callable[[], None]) -> None:
    """Enable *name* with every other plugin this process has waiting on a rebuild for the same home, in one
    selection, so N installs rebuild the environment once. A refused group is retried one plugin at a time: each gets
    its own answer, and one that conflicts does not take the others down."""
    from hermes_cli.plugins_admission import AdmissionRefused, enable_queue

    queue = enable_queue()
    with queue.waiting(name, aliases, arrived) as own, _selection_lock():
        if own.published:
            return
        group = queue.take(own)
        if len(group) > 1:
            try:
                _publish_enabled(group)
                for entry in group:
                    entry.published = True
                return
            except AdmissionRefused:
                logger.info("enabling %s together was refused; enabling them one at a time",
                            ", ".join(entry.name for entry in group), exc_info=True)
        _publish_enabled([own])


def _publish_enabled(group: list) -> None:
    """Submit one selection that enables every plugin in *group*. The caller holds the selection lock."""
    from pm.plugins_state import read_home_selection

    expected_config = _plugin_selection_version()
    plugins = (read_home_selection(get_hermes_home()) or {}).get("plugins") or {}
    enabled, disabled = set(plugins.get("enabled") or ()), set(plugins.get("disabled") or ())
    for entry in group:
        _apply_activation(enabled, disabled, entry.name, entry.aliases, enable=True)
    _admit_and_save_plugin_sets(enabled, disabled, expected_config=expected_config,
                               plugin=group[0].name if len(group) == 1 else None,
                               settled=[key for entry in group for key in (entry.name, *entry.aliases)])


def _set_plugin_enabled(name: str, *, enable: bool, aliases=(), console=None, unless_disabled: bool = False,
                        together: Optional[Callable[[], None]] = None, exact: bool = False) -> bool:
    """Submit the command's delta with the version of the selection it read. Enabling a non-bundled plugin
    on the kill list raises :class:`PluginOperationError`; the `hermes plugins` picker checks it itself.
    *unless_disabled* (an unattended install) writes nothing and returns False when ``plugins.disabled``
    names *name* in the selection this write is versioned against: a disable another writer lands after
    that read races the write, so the retry reads it. True once written.

    An unattended installer pass another process runs (the default-plugins child a fresh home starts) is
    waited out first, bounded: its enables would otherwise land between this read and the write. Another
    user command is never waited on, so the stale one of two concurrent commands is still refused.

    *together* (an Install click whose plugin brings Python packages) shares one selection, and so one
    environment rebuild, with the other such installs of this process (:func:`_enable_together`). It is the
    callable that ends this install's ``EnableQueue.arriving``."""
    from hermes_cli.default_plugins import wait_out_other_pass
    from pm.plugins_state import read_home_selection

    if enable:
        _refuse_recalled_entry(_find_plugin_entry(name))
    wait_out_other_pass(_INSTALLER_PASS_WAIT, on_wait=lambda: console is None or console.print(
        "[dim]Waiting for the default plugin install to finish…[/dim]"))
    if enable and together is not None and not unless_disabled:
        _enable_together(name, aliases, together)
        return True
    with _selection_lock():
        expected_config = _plugin_selection_version()
        config = read_home_selection(get_hermes_home()) or {}
        plugins = config.get("plugins") or {}
        enabled = set(plugins.get("enabled") or ())
        disabled = set(plugins.get("disabled") or ())
        if unless_disabled and disabled & {*_plugin_aliases(name), *aliases}:
            return False
        _apply_activation(enabled, disabled, name, aliases, enable=enable, exact=exact)
        _admit_and_save_plugin_sets(enabled, disabled, console=console,
                                   action=f"{'Enable' if enable else 'Disable'} '{name}'",
                                   expected_config=expected_config, plugin=name if enable else None,
                                   settled=(name, *aliases))
    return True


def _refuse_recalled_entry(entry: Optional[tuple]) -> None:
    """``PluginOperationError`` when the kill list recalls the non-bundled plugin *entry* (a
    :func:`_find_plugin_entry` tuple). Judged on the load-time gate's inputs, its manifest name and its own
    directory: re-resolving the bare leaf could read another plugin's install record (a nested
    ``obs/x`` beside a top-level ``x``)."""
    if entry is not None and entry[3] != "bundled":
        from hermes_cli.plugins_cmd_catalog import refuse_if_installed_removed
        remedy = f"It is a project plugin: delete {entry[4]} to remove it." if entry[3] == "project" else ""
        refuse_if_installed_removed(entry[0], entry[4], remedy=remedy)


def _apply_activation(enabled: set, disabled: set, key: str, aliases, *, enable: bool, exact: bool = False) -> None:
    """Add canonical *key* to the target list and purge it, its bare leaf and *aliases* from the other.
    *exact* purges *aliases* only: the loader never reads the bare leaf as this plugin."""
    removed = disabled if enable else enabled
    if not exact:
        _discard_key_and_leaf(removed, key)
    removed.difference_update(aliases)
    (enabled if enable else disabled).add(key)


def _resolve_plugin_key(name: str) -> Optional[str]:
    """Canonical registry key for a manifest name / directory name / path key, or ``None``.
    The single normalization point so enable/disable write the key ``PluginManager`` gates on."""
    resolved = _resolve_plugin_key_and_source(name)
    return resolved[0] if resolved else None


def _catalog_installed_dir(name: str) -> Optional[Path]:
    """Install dir whose installer-owned record names catalog entry *name* (``hermes-memory-wiki`` is
    installed as ``plugins/memory-wiki``), else None (also when two dirs claim it). Read through
    :func:`catalog_install_record` (``.install-metadata.json``), never the tree, so a URL-installed
    repo cannot claim a catalog entry's name. A name the record already holds is read without migrating it."""
    from hermes_cli.plugins_cmd_catalog import catalog_install_record, installed_catalog_name
    try:
        keys = list(_read_install_metadata())
    except PluginOperationError:
        return None
    hits = [target for key in keys if (target := _plugins_dir() / key).is_dir()
            and (installed_catalog_name(target) or (catalog_install_record(target) or {}).get("catalog_name")) == name]
    return hits[0] if len(hits) == 1 else None


class _PluginInventory(list):
    """Six-field plugin rows plus the diagnostics from the same directory scan."""

    def __init__(self, rows=()):
        super().__init__(rows)
        self.errors: dict[Path, str] = {}


def _leaf_matches(entries: _PluginInventory, name: str, *, for_maintenance: bool = False) -> list:
    matches = [row for row in entries if isinstance(row[5], str) and row[5].rsplit("/", 1)[-1] == name]
    if for_maintenance or len(matches) < 2:
        return matches
    return [row for row in matches if row[3] == "entrypoint" or row[4] not in entries.errors] or matches


def _find_plugin_entry(name: str, *, for_maintenance: bool = False, entries=None) -> Optional[tuple]:
    """THE plugin name resolver for every verb (enable/disable/show/capabilities/remove/update, the
    dashboard and the Desktop hub): the discovered ``(name, version, description, source, dir_path, key)``
    entry for an exact canonical key first; else a unique manifest name; else a bare leaf (``exa`` ->
    ``web/exa``) only when unique; else the catalog name the plugin was installed under.
    Never guesses between two candidates."""
    if entries is None:
        entries = _discover_all_plugins(for_maintenance=True) if for_maintenance else _discover_all_plugins()
    from hermes_cli.left_core_migration import legacy_plugin_alias
    target = legacy_plugin_alias(name) or name  # ``observability/langfuse`` -> its catalog plugin
    name_matches = [entry for entry in entries if target == entry[0]]
    key_match = next((entry for entry in entries if target == entry[5]), None)
    if key_match is not None:
        if len(name_matches) > 1:
            logger.warning(
                "Multiple plugins declare manifest name '%s' (%s); using exact key '%s'",
                target, ", ".join(f"{e[5]} ({e[4]})" for e in name_matches), key_match[5],
            )
        return key_match
    if name_matches:
        if len(name_matches) > 1:
            logger.warning(
                "Ambiguous plugin name '%s' matches multiple directories: %s",
                target, ", ".join(f"{e[5]} ({e[4]})" for e in name_matches),
            )
            return None
        return name_matches[0]
    leaf_matches = _leaf_matches(entries, name, for_maintenance=for_maintenance)
    if leaf_matches:
        return leaf_matches[0] if len(leaf_matches) == 1 else None
    target = _catalog_installed_dir(name)
    if for_maintenance and target is not None and not any(row[4] == target for row in entries):
        # An activation winner can hide a repairable install. Match only scanned user trees.
        hidden = {}
        _scan_level(_plugins_dir(), "user", set(), "", 0, {}, hidden, {})
        entries = list(hidden.values())
    return next((entry for entry in entries if target is not None and entry[4] and Path(str(entry[4])) == target),
                None)


def _resolve_plugin_key_and_source(name: str) -> Optional[tuple]:
    """Resolve *name* to ``(canonical_key, source)`` or ``None`` through :func:`_find_plugin_entry`."""
    entry = _find_plugin_entry(name)
    return (entry[5], entry[3]) if entry else None


def cmd_enable(name: str, allow_tool_override: Optional[bool] = None) -> None:
    """Add a plugin to the enabled allow-list (and remove it from disabled).

    Non-bundled plugins request consent for declared capabilities. The legacy
    ``allow_tool_override`` grant changes only with an explicit True/False flag;
    None leaves it unchanged. Bundled plugins are trusted.
    """
    from hermes_cli.relay_plugin_cutover import LEGACY_RELAY_PLUGIN_KEYS, RELAY_PLUGINS_CONFIG_ENV
    console = _console()

    def _refuse_legacy_relay(plugin: str) -> None:
        if plugin in LEGACY_RELAY_PLUGIN_KEYS:
            _fail(console, (
                f"[red]Plugin '{plugin}' was removed.[/red] Relay lifecycle is owned "
                "by Hermes core; configure a standard user or system Relay plugins.toml, or use "
                f"{RELAY_PLUGINS_CONFIG_ENV} for an explicit user-file override."))

    _refuse_legacy_relay(name)
    resolved = _resolve_plugin_key_and_source(name)
    project = _switchable_project_entry(name) if resolved is None else None
    if project is not None:
        resolved = project[5], project[3]
    if resolved is None:
        _fail(console, _unknown_plugin_message(name))
    key, source = resolved
    _refuse_legacy_relay(key)
    if source != "bundled":
        # Activating recalled code is the same act as installing it (`plugins/AGENTS.md`: kill list).
        try:
            _refuse_recalled_entry(project or _find_plugin_entry(key))
        except PluginOperationError as exc:
            _fail(console, _literal("Error:", "red").append(f" {exc}"))

    try:
        changed = _activate_key(key, enable=True, console=console, project=project)
    except PluginOperationError as exc:
        _fail(console, _literal("Error:", "red").append(f" {exc}"))
    if changed:
        from hermes_cli.plugins_activation import report_activation
        console.print("[green]✓[/green] Plugin", _literal(key, "bold"), "enabled.")
        if project:
            console.print("[dim]This is a project plugin: `hermes` commands load it in any folder whose "
                          ".hermes/plugins has one of this name. Sessions never load it.[/dim]")
        else:
            report_activation(console, key)
    else:
        console.print(_literal(f"Plugin '{key}' is already enabled.", "dim"))
    if source != "bundled":
        _enable_consent(console, key, allow_tool_override, project=project)
    if changed and not project:  # after consent: register() sees the grants; same saved-list edit as the Desktop toggle
        _toggle_plugin_toolset(key, enable=True)


def _enable_consent(console, key: str, allow_tool_override: Optional[bool], *, project: Optional[tuple] = None) -> None:
    """Capability consent and the legacy tool-override grant for a non-bundled plugin's enable."""
    # When the manifest declares capabilities the consent screen is the canonical grant path
    # (it covers tools.override too); the legacy prompt then only runs on an explicit flag.
    # See #64228.
    declared_caps = (_declared_capabilities_from_manifest(_read_manifest(Path(project[4])), project[0]) if project
                     else _declared_capabilities_for_key(key))
    if declared_caps:
        _run_capability_consent(console, key, declared_caps, context="enable", project=project is not None)
    # Enabling a plugin is not a request for undeclared privileges. Keep existing
    # grants unchanged unless the operator explicitly grants or revokes one.
    if allow_tool_override is not None:
        _resolve_tool_override_grant(console, key, allow_tool_override)


def cmd_disable(name: str, *, force: bool = False) -> None:
    """Remove a plugin from the enabled allow-list (and add to disabled). *force* disables it even while
    it runs a profile elsewhere."""
    console = _console()
    key = _resolve_plugin_key(name)
    project = _switchable_project_entry(name) if key is None else None
    if project is not None:
        key = project[5]
    if key is None:
        _fail(console, _unknown_plugin_message(name))
    try:
        changed = _activate_key(key, enable=False, console=console, force=force, project=project)
    except PluginOperationError as exc:
        _fail(console, _literal("Error:", "red").append(f" {exc}"))
    if not changed:
        console.print(_literal(f"Plugin '{key}' is already disabled.", "dim"))
        return
    from hermes_cli.plugins_activation import gateway_reload_hint, reload_running_gateway
    console.print("[yellow]⊘[/yellow] Plugin", _literal(key, "bold"), "disabled.")
    if project:
        return  # no gateway loaded it
    console.print(_literal(gateway_reload_hint(reload_running_gateway(), key), "dim"))


def _read_manifest_info(d: Path, prefix: str):
    """Read a native or portable manifest and return display metadata."""
    manifest_file = _native_manifest_file(d)
    if manifest_file is None:
        if not _has_portable_manifest(d):
            return None
        try:
            from hermes_cli.agent_plugins import read_agent_plugin_manifest
            manifest = read_agent_plugin_manifest(d)[0]
            name = manifest["name"]
        except Exception:
            return None
    else:
        # Unreadable YAML (or no yaml module) degrades to the directory name, silently.
        try:
            manifest = _load_yaml_manifest(manifest_file)
        except Exception:
            manifest = {}
        if not isinstance(manifest, dict):
            manifest = {}
        name = manifest.get("name", d.name)
    key = f"{prefix}/{d.name}" if prefix else name
    # The declared text (``1.10``, not the float ``1.1``), read as the app's desktop-half marker reads it.
    return name, package_manifest_version(d), manifest.get("description", ""), key


def _manifest_parse_error(dir_path) -> str:
    """Why *dir_path*'s ``plugin.yaml`` does not parse to a mapping, else "". The loader skips such a
    plugin (``parse_manifest_file``), while :func:`_read_manifest_info` still lists it under its directory
    name, so the listing says why it does not load."""
    from hermes_cli.plugins_manifest import parse_manifest_file
    if dir_path is None:
        return ""
    plugin_dir = Path(dir_path)
    try:
        manifest_file = _native_manifest_file(plugin_dir)
        if manifest_file is None or parse_manifest_file(manifest_file, plugin_dir, "user", "") is not None:
            return ""
        _load_yaml_manifest(manifest_file)  # the loader's parse failed: this one names the reason
    except (ValueError, PluginOperationError) as exc:
        return str(exc)
    return f"Could not parse plugin manifest {manifest_file}"


def _is_portable_plugin_dir(dir_path) -> bool:
    """True for an Agent Plugins v1 package (``plugin.json`` only; native ``plugin.yaml`` wins)."""
    try:
        d = Path(dir_path)
        return d.is_dir() and _native_manifest_file(d) is None and _has_portable_manifest(d)
    except OSError:
        return False


# Manifest kinds active-by-default when bundled (backends auto-load, platforms register lazily,
# model providers go through providers/ discovery). Standalone/exclusive kinds stay opt-in.
_BUNDLED_DEFAULT_ON_KINDS = frozenset({"backend", "platform", "model-provider"})


def _default_on(dir_path, source: str) -> bool:
    """True when a plugin is active without a ``plugins.enabled`` entry (portable ``plugin.json``
    packages have no kind, so never). Bundled default-on kinds always; a user model provider only
    where providers/ discovery loads it (``providers._scan_home_layer``): a
    ``plugins/model-providers/<name>/`` child whose kind is model-provider, or a flat
    ``plugins/<name>/`` child declaring exactly ``kind: model-provider``. Discovery imports any other
    ``model-providers/`` child too, but nothing calls its ``register(ctx)``, so it is not on.

    Entry-point rows store ``module:attr`` in the path slot. That string is not a directory;
    opening it as one is WinError 123 on Windows and aborts the whole plugin list.
    """
    path = Path(dir_path)
    if not path.is_dir():
        return False
    if source != "bundled":
        from providers import _declares_model_provider_kind
        root = _plugins_dir()
        if path.name.startswith(("_", ".")) or path.parent not in (root, root / "model-providers"):
            return False
        if path.parent == root:
            return _declares_model_provider_kind(path)
    manifest_file = _native_manifest_file(path)
    if manifest_file is None:
        return False
    try:
        kind = str(_load_yaml_manifest(manifest_file).get("kind", "standalone")).strip().lower()
    except Exception:
        return False
    return kind == "model-provider" or (source == "bundled" and kind in _BUNDLED_DEFAULT_ON_KINDS)


def _scan_level(base: Path, source: str, skip_names: set, prefix: str, depth: int, seen: dict, broken: dict,
                errors: dict) -> None:
    """Recursive directory scan matching PluginManager._scan_directory_level."""
    from hermes_cli.plugin_identity import is_skipped_plugin_dir
    if not base.is_dir():
        return
    try:
        children = sorted(base.iterdir())
    except OSError as exc:
        logger.warning("Skipping unreadable plugin directory %s: %s", base, exc)
        return
    for d in children:
        if source == "project" and is_skipped_plugin_dir(d.name):
            continue
        try:
            if not d.is_dir() or (depth == 0 and skip_names and d.name in skip_names):
                continue
            info = _read_manifest_info(d, prefix)
        except (OSError, PluginOperationError) as exc:
            # The PM declaration reader wraps unreadable manifests for install callers;
            # listing still skips them rather than hiding every other plugin.
            logger.warning("Skipping unreadable plugin directory %s: %s", d, exc)
            continue
        if info is None:
            if depth == 0:
                _scan_level(d, source, set(), f"{prefix}/{d.name}" if prefix else d.name, 1, seen, broken, errors)
            continue
        name, version, description, key = info
        src_label = "git" if source == "user" and (d / ".git").exists() else source
        row = (name, version, description, src_label, d, key)
        if error := _manifest_parse_error(d):
            errors[d] = error
            if key not in broken or source != "bundled":
                broken[key] = row
        elif key not in seen or source != "bundled":
            seen[key] = row


def _with_diagnostics(seen: dict, broken: dict, *, for_maintenance: bool) -> list:
    """Keep a broken nested row addressable by key without borrowing a working plugin's name."""
    if broken:
        from hermes_cli.plugin_identity import plugin_identity

        aliases = {alias for name, *_, key in seen.values() for alias in plugin_identity(key, name)}
        # A leaf is a lookup shortcut, not an activation identity. It cannot claim a flat key.
        leaves = {key.rsplit("/", 1)[-1] for key in seen if isinstance(key, str)}
        masked = {
            key for key, row in broken.items()
            if row[3] in ("user", "git") and isinstance(key, str) and "/" in key
        } if for_maintenance else set()
        for key in masked:
            if key in seen and seen[key][3] not in ("user", "git"):
                del seen[key]
        declared = {row[0] for row in seen.values() if isinstance(row[0], str)} if masked else set()
        installed = []
        for key, row in broken.items():
            if key in masked:
                # Keep both installed paths when a flat manifest also declares the nested key.
                installed.append(row if row[0] in declared else (key, *row[1:]))
            elif key not in aliases:
                seen.setdefault(key, (key, *row[1:]) if row[0] in aliases or row[0] in leaves else row)
        return [*seen.values(), *installed]
    return list(seen.values())


def _discover_all_plugins(*, for_maintenance: bool = False) -> _PluginInventory:
    """``(name, version, description, source, dir_path, key)`` for every plugin the loader sees,
    in ``PluginManager.discover_and_load`` order: bundled, user, then entry points — which never
    displace a directory plugin of the same key (see ``PluginManager._discover_and_load_inner``)."""
    seen: dict = {}
    broken: dict = {}
    inventory = _PluginInventory()
    # memory/, context_engine/, computer_use/, model-providers/ and config_backends/ load through dedicated
    # paths, not the PluginManager opt-in surface, so listing them as toggleable plugins would mislead.
    from hermes_cli.plugins import discover_entrypoint_manifests, get_bundled_plugins_dir
    for base, source, skip in (
        (get_bundled_plugins_dir(), "bundled", {"memory", "context_engine", "computer_use", "model-providers", "config_backends"}),
        (_plugins_dir(), "user", set()),
    ):
        _scan_level(base, source, skip, "", 0, seen, broken, inventory.errors)
    # Entry-point plugins are installed as Python packages, so they have no plugin directory.
    for m in discover_entrypoint_manifests():
        seen.setdefault(m.name, (m.name, m.version, m.description, "entrypoint", m.path, m.name))
    inventory.extend(_with_diagnostics(seen, broken, for_maintenance=for_maintenance))
    return inventory


def _project_plugins() -> _PluginInventory:
    """Rows of the project plugins the loader reads in this folder. Kept out of :func:`_discover_all_plugins`:
    nothing installed them and sessions never load them, so only list, show, enable and disable may see them;
    every other verb and the dashboard / TUI act on installs."""
    from hermes_cli.plugins_discovery import collect_directory_manifests, project_plugins_dir, resolve_manifest_winners
    from hermes_cli.plugins_manifest import manifest_key
    inventory = _PluginInventory()
    try:
        root = project_plugins_dir()
        if root is None or not root.is_dir() or root.samefile(_plugins_dir()):  # the folder that holds the Hermes home
            return inventory
        broken: dict = {}
        _scan_level(root, "project", set(), "", 0, {}, broken, inventory.errors)
        seen: dict = {}
        for m in resolve_manifest_winners(collect_directory_manifests()).values():
            if m.source == "project" and m.path:
                key = manifest_key(m)
                # A name that is not text names nothing (``plugin_identity``): the key stands in for it.
                name = m.name if isinstance(m.name, str) else key
                seen[key] = (name, m.version, m.description, "project", Path(m.path), key)
        inventory.extend(_with_diagnostics(seen, broken, for_maintenance=False))
    except (OSError, TypeError) as exc:  # a deleted current folder, an unreadable .hermes, ``name: [x]`` as a key
        logger.warning("Skipping this folder's project plugins: %s", exc)
        return _PluginInventory()
    return inventory


def _answers_to(row: tuple, name: str) -> bool:
    return name in (row[0], row[5], str(row[5]).rsplit("/", 1)[-1])


def _find_project_entry(name: str, entries=None, project=None) -> Optional[tuple]:
    """The project plugin *name* names, unless an installed plugin answers to it: a folder's plugin never takes
    a name from an installed one."""
    if any(_answers_to(row, name) for row in (_discover_all_plugins() if entries is None else entries)):
        return None
    project = _project_plugins() if project is None else project
    # The exact key first: the resolver reads a key core once used as its catalog plugin's name.
    return next((row for row in project if row[5] == name), None) or _find_plugin_entry(name, entries=project)


def _names_plugin(row: tuple, entry: str) -> bool:
    """Whether the config list entry *entry* names the plugin of *row*, by the loader's rule."""
    from hermes_cli.plugin_identity import plugin_identity
    return entry in plugin_identity(row[5], row[0])


def _switchable_project_entry(name: str) -> Optional[tuple]:
    """:func:`_find_project_entry`, unless the key a switch would write also names an installed plugin."""
    entries = _discover_all_plugins()
    row = _find_project_entry(name, entries)
    return None if row is None or any(_names_plugin(other, row[5]) for other in entries) else row


def _category_active_names() -> set:
    """Provider names switched on through ``<category>.provider`` config rather than
    ``plugins.enabled`` (the live memory provider), so status never calls them "not enabled"."""
    return {n for n in (_get_current_memory_provider(),) if n}


def _plugin_status(name: str, enabled: set, disabled: set, key: str = "", *, source: str = "",
                   dir_path=None, active: frozenset | set = frozenset(), keys=None) -> str:
    """User-facing activation state for a plugin name or key. Mirrors ``gate_manifest``: an explicit
    disable wins, then the allow-list, then the activations that need no list entry — bundled
    backends/platforms and model providers from any source (*source* + *dir_path*) and category-selected providers
    (*active*, see :func:`_category_active_names`)."""
    from hermes_cli.plugin_identity import keyed_identity, plugin_listed
    # The loader's rule (``gate_manifest``): a nested copy's name that is another plugin's exact key (*keys*,
    # every discovered key; a listing passes its own) is not its name.
    if keys is None:
        keys = {entry[5] for entry in _discover_all_plugins()} if key and key != name else frozenset()
    names = keyed_identity(key or name, name, keys)
    if plugin_listed(names, disabled):
        return "disabled"
    if plugin_listed(names, enabled) or names & active:
        return "enabled"
    if dir_path is not None and _default_on(dir_path, source):
        return "enabled"
    return "not enabled"


# ── Provider category config accessors ──────────────────────────────────────────────────────


# memory.provider ("" = built-in) and context.engine config accessors.
_get_current_memory_provider = functools.partial(_config_str, "memory", "provider", default="")
def _get_current_context_engine() -> str:
    """``context.engine`` as the loader takes it: the legacy ``default`` placeholder reads as the built-in."""
    return normalize_engine_name(_config_str("context", "engine", default="compressor"))


_save_memory_provider = functools.partial(_write_config_value, "memory", "provider")
_save_context_engine = functools.partial(_write_config_value, "context", "engine")


def _get_plugin_toolset_key(name: str) -> Optional[str]:
    """Toolset key a plugin registers its tools under, or None: from the live registry (plugin
    already loaded), else from ``provides_tools`` in plugin.yaml looked up in the registry."""
    try:
        from tools.registry import registry
    except Exception:
        return None

    def _first_toolset(tool_names) -> Optional[str]:
        return next((e.toolset for t in tool_names if (e := registry.get_entry(t)) and e.toolset), None)

    def _from_loaded_plugin() -> Optional[str]:
        from hermes_cli.plugins import discover_plugins, get_plugin_manager
        discover_plugins()  # idempotent — ensures plugins are loaded
        for _key, loaded in list(get_plugin_manager()._plugins.items()):
            if loaded.manifest.name == name or _key == name:
                return _first_toolset(loaded.tools_registered)
        return None

    def _from_manifest_on_disk() -> Optional[str]:
        from hermes_cli.plugins import get_bundled_plugins_dir
        return next((
            toolset for base in (get_bundled_plugins_dir(), _plugins_dir())
            if base.is_dir() and (base / name).is_dir()
            and (toolset := _first_toolset(_read_manifest(base / name).get("provides_tools") or []))
        ), None)

    for lookup in (_from_loaded_plugin, _from_manifest_on_disk):
        try:
            if toolset := lookup():
                return toolset
        except Exception:
            continue
    return None


def _saved_list_toolset_key(name: str) -> Optional[str]:
    """The plugin's toolset key, or None without loading any plugin when no platform has a SAVED
    ``platform_toolsets`` list (the only lists :func:`_toggle_plugin_toolset` edits)."""
    from hermes_cli.config import load_config
    from hermes_cli.toolset_validation import parse_platform_toolsets_value
    saved = load_config().get("platform_toolsets")
    if not isinstance(saved, dict) or all(parse_platform_toolsets_value(v) is None for v in saved.values()):
        return None
    return _get_plugin_toolset_key(name)


def _toggle_plugin_toolset(name: str, *, enable: bool, toolset_key: Optional[str] = None) -> None:
    """Add/remove a plugin's toolset in every SAVED ``platform_toolsets`` list (no-op when the plugin
    provides no tools). Platforms with no saved list are left alone: a plugin toolset is already on
    there by default, and seeding ``[<plugin_ts>]`` would replace the core composite and strip every
    built-in tool. The key resolves only while the plugin is loaded, so enable calls this after the
    plugin loads and disable resolves *toolset_key* before the disable is written."""
    toolset_key = toolset_key or _saved_list_toolset_key(name)
    if not toolset_key:
        return
    from hermes_cli.config import load_config, save_config
    from hermes_cli.toolset_validation import parse_platform_toolsets_value
    config = load_config()
    platform_toolsets = _child_dict(config, "platform_toolsets")
    changed = False
    for platform, raw in list(platform_toolsets.items()):
        # A list-literal string (older `hermes config set`) is the user's real selection; toggling
        # it re-saves the entry as a proper list so the string never persists.
        ts_list = parse_platform_toolsets_value(raw)
        if ts_list is not None and enable != (toolset_key in ts_list):
            (ts_list.append if enable else ts_list.remove)(toolset_key)
            platform_toolsets[platform] = ts_list
            changed = True
    if changed:
        save_config(config)


def dashboard_set_agent_plugin_enabled(name: str, *, enabled: bool, force: bool = False) -> dict[str, Any]:
    """Enable or disable a plugin in ``config.yaml`` (runtime allow/deny lists). *name* may be the
    canonical key, the manifest name or a unique bare leaf; the canonical key is what gets written
    (the loader never matches a bare leaf, and a stale key in ``disabled`` outranks a manifest-name
    entry in ``enabled`` — so writing the raw identifier reported success while the plugin stayed off).
    *force* disables it even while it runs a profile elsewhere."""
    key = _resolve_plugin_key(name)
    if key is None:
        return {"ok": False, "error": f"Plugin '{name}' is not installed or bundled."}
    from hermes_cli.plugins_admission import AdmissionRefused

    try:
        changed = _activate_key(key, enable=enabled, force=force)
    except (AdmissionRefused, PluginOperationError) as exc:
        return {
            "ok": False,
            "error": str(exc),
            "name": key,
            "unchanged": True,
            "restart_required": False,
        }
    if changed and enabled:
        # Load it now, here and in the running gateway; ``activation`` tells the UI what is live vs
        # deferred, and ``restart_required`` only survives when no gateway answered (#87770).
        from hermes_cli.plugins_activation import activate_plugin_now
        result = {"ok": True, "name": key, "unchanged": False, **activate_plugin_now(key)}
        # Only now is the plugin loaded here, so its toolset key resolves: a backend that scanned
        # while the plugin was off held a placeholder and the toolset was never re-added.
        _toggle_plugin_toolset(key, enable=True)
        return result
    # Disable is config-only: there is no un-wire primitive, so a running gateway keeps the plugin's
    # handlers until restart and every UI says so — #71595/#54941.
    return {"ok": True, "name": key, "unchanged": not changed, "restart_required": changed}


def _user_installed_plugin_dir(name: str) -> Optional[Path]:
    """Resolved path under ``~/.hermes/plugins/<name>`` if it exists, else the user install
    :func:`_find_plugin_entry` resolves *name* to (its manifest or catalog name)."""
    try:
        target = _sanitize_plugin_name(name, _plugins_dir(), allow_subdir=True)
    except ValueError:
        return None
    return target if target.is_dir() else _resolved_user_plugin_dir(name)


def _resolved_user_plugin_dir(name: str) -> Optional[Path]:
    """Dir of the user install :func:`_find_plugin_entry` resolves *name* to (manifest or catalog name)."""
    entry = _find_plugin_entry(name, for_maintenance=True)
    found = Path(str(entry[4])) if entry and entry[3] in ("user", "git") and entry[4] else None
    return found if found is not None and found.is_dir() else None


def cmd_plugin_doctor(target: str = ".", *, ci: bool = False) -> None:
    """Validate one plugin through runtime discovery and registration."""
    from hermes_cli.plugin_dev import doctor_plugin
    report = doctor_plugin(target)
    _console().print(report.format_text(), markup=False)  # a requirement's ``[extra]`` is not a Rich tag
    if ci and not report.ok:
        raise SystemExit(1)


def _tri_state_flag(args, yes_attr: str, no_attr: str) -> Optional[bool]:
    """Map an argparse ``--x`` / ``--no-x`` pair to True / False / None (neither given)."""
    return True if getattr(args, yes_attr, False) else (False if getattr(args, no_attr, False) else None)


def _catalog():
    from hermes_cli import plugins_cmd_catalog
    return plugins_cmd_catalog


def _settings_cli():
    from hermes_cli.plugins_settings import cli
    return cli


def _action_update(args):
    if args.name:
        if getattr(args, "yes", False):
            _fail(_console(), "[red]Error:[/red] --yes only applies to `hermes plugins update` with no name.")
        cmd_update(args.name, force=getattr(args, "force", False))
        return
    if getattr(args, "force", False):
        _fail(_console(), "[red]Error:[/red] --force applies to one named plugin: `hermes plugins update <name> --force`.")
    from hermes_cli.plugins_cmd_update_all import cmd_update_all
    cmd_update_all(yes=getattr(args, "yes", False))


def _action_auto_update(args):
    from hermes_cli.plugins_auto_update import auto_update_state, set_auto_update
    console = _console()
    state = getattr(args, "state", None)
    try:
        current = auto_update_state() if state is None else set_auto_update(state == "on")
    except PluginOperationError as exc:
        _fail(console, f"[red]Error:[/red] {exc}")
    word = "[green]on[/green]" if current["auto_apply"] else "[dim]off[/dim]"
    cadence = (f"checked every {current['check_hours']:g}h by the gateway" if current["check_hours"] > 0
               else "the gateway's check is off: plugins.auto_update_check_hours is 0")
    console.print(f"Plugin auto-update: {word} ({cadence}; updates load in new sessions)")


def _action_manifest(args):
    from hermes_cli.plugin_sdk.manifest import manifest_command
    manifest_command(Path(args.path), check=args.check)


def _action_pack(args):
    from hermes_cli.plugin_packs import pack_command
    pack_command(args)


def _action_idle_tasks(args):
    from hermes_cli.plugins_idle_tasks import cmd_idle_tasks
    cmd_idle_tasks(args.name, pause=args.pause, resume=args.resume)


def cmd_reload(*, as_json: bool = False) -> None:
    """Force plugin re-discovery in the running gateway so code changes on disk go live now.

    Same control-socket verb ``plugins enable/disable/update`` use. Live at once: tool handlers,
    hooks and commands. Next session: tool schemas and prompt sections. MCP servers reconnect on
    ``mcp reload``. Without a running gateway nothing answers and a later CLI/gateway start imports
    the code anyway — that case is a hint, not an error; a gateway that answered and refused is.
    """
    import json
    from hermes_cli.plugins_activation import reload_running_gateway

    console = _console()
    answer = reload_running_gateway()
    if as_json:
        print(json.dumps(answer, indent=2))
        if answer is not None and not answer.get("reloaded"):
            sys.exit(1)
        return
    if answer is None:
        console.print("[yellow]No running gateway answered.[/yellow] Plugin code loads at the next "
                      "CLI or gateway start; `hermes gateway status` shows whether one is running.")
        return
    if not answer.get("reloaded"):
        _fail(console, f"[red]The gateway refused to reload plugins:[/red] "
                       f"{answer.get('error') or 'no reason given'}")
    names = answer.get("plugins") or []
    rewired = answer.get("adapters_rewired")
    tail = f", {rewired} adapter(s) re-wired" if rewired is not None else ""
    console.print(f"[green]⟳[/green] Plugin registry reloaded ({len(names)} plugin(s){tail}).")
    console.print("[dim]Live now: tool handlers, hooks, commands. Next session: tool schemas and "
                  "prompt sections. MCP servers: `mcp reload`.[/dim]")


# Tri-state flags: neither --x nor --no-x given == None == interactive prompt.
_PLUGIN_ACTIONS = {
    "install": lambda args: cmd_install(
        args.identifier,
        force=getattr(args, "force", False),
        enable=_tri_state_flag(args, "enable", "no_enable"),
        ref=getattr(args, "ref", None),
        allow_removed=getattr(args, "allow_removed", False),
        no_deps=getattr(args, "no_deps", False),
        yes_deps=getattr(args, "yes_deps", False)),
    "search": lambda args: _catalog().cmd_search(
        getattr(args, "term", "") or "", json_output=getattr(args, "json", False)),
    "browse": lambda args: _catalog().cmd_search(""),
    "manifest": _action_manifest,
    "validate": lambda args: _catalog().cmd_validate(
        args.path, as_json=getattr(args, "json", False), install_deps=getattr(args, "install_deps", False),
        catalog_entry=getattr(args, "catalog_entry", None), require_sdk=getattr(args, "require_sdk", False)),
    "update": _action_update,
    "auto-update": _action_auto_update,
    "autoupdate": _action_auto_update,
    "adopt": lambda args: cmd_adopt(args.name),
    "trust-update-url": lambda args: cmd_trust_update_url(args.name),
    "check-updates": lambda args: cmd_check_updates(args),
    "check": lambda args: cmd_check_updates(args),
    "remove": lambda args: cmd_remove(args.name, force=getattr(args, "force", False)),
    "rm": lambda args: cmd_remove(args.name, force=getattr(args, "force", False)),
    "uninstall": lambda args: cmd_remove(args.name, force=getattr(args, "force", False)),
    "enable": lambda args: cmd_enable(
        args.name,
        allow_tool_override=_tri_state_flag(args, "allow_tool_override", "no_allow_tool_override")),
    "disable": lambda args: cmd_disable(args.name, force=getattr(args, "force", False)),
    "reload": lambda args: cmd_reload(as_json=getattr(args, "json", False)),
    "capabilities": lambda args: cmd_capabilities(getattr(args, "name", None)),
    "idle-tasks": _action_idle_tasks,
    "list": lambda args: cmd_list(args),
    "ls": lambda args: cmd_list(args),
    "doctor": lambda args: cmd_plugin_doctor(args.target, ci=getattr(args, "ci", False)),
    "pack": _action_pack,
    "show": lambda args: cmd_show(args.name),
    "info": lambda args: _catalog().cmd_info(args.name),
    **dict.fromkeys(("config", "configure", "settings"), lambda args: _settings_cli().cmd_config(args.name)),
    None: lambda args: cmd_toggle(),
}


def plugins_command(args) -> None:
    """Dispatch hermes plugins subcommands."""
    action = getattr(args, "plugins_action", None)
    handler = _PLUGIN_ACTIONS.get(action)
    if handler is None:
        _fail(_console(), f"[red]Unknown plugins action: {action}[/red]")
    handler(args)
