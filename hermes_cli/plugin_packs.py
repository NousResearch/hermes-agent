"""Plugin packs — declarative, shareable plugin sets.

Every plugin entry MUST pin an exact 40-character commit SHA in ``ref``; tags and branch names are
rejected with an error naming the entry.
"""

from __future__ import annotations

import logging
import re
import sys
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, List, Optional
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

_EXACT_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
# Secret-shaped keys are refused in config seeds and stripped from exports; packs declare secrets
# via each plugin's ``requires_env``, which prompts at install time.
_SECRET_KEY_RE = re.compile(r"(?i)(token|secret|passw(or)?d|api[_-]?key|private[_-]?key|credential|auth)")
# plugins.entries.<id> keys a pack may never set (consent state; allow_* gates are also refused).
_RESERVED_ENTRY_KEYS = frozenset({"granted_capabilities", "capabilities_consent"})
_MAX_PACK_BYTES = 1 * 1024 * 1024  # a pack is a small manifest, not a payload
_FETCH_TIMEOUT = 15.0


class PackError(Exception):
    """Pack parse/validation/fetch failure (CLI exits non-zero)."""


@dataclass
class PackPluginEntry:
    """One pinned plugin in a pack."""

    ref: str                          # exact 40-char commit SHA (lowercased)
    name: Optional[str] = None        # bare community-index name…
    repo: Optional[str] = None        # …or owner/repo shorthand / git URL
    subdir: Optional[str] = None      # path within the repo

    @property
    def display(self) -> str:
        base = self.name or self.repo or "?"
        return f"{base}/{self.subdir}" if (self.repo and self.subdir) else base

    @property
    def install_identifier(self) -> Optional[str]:
        """Identifier for the install path; None for bare names (resolved via the plugin catalog)."""
        if self.repo:
            return f"{self.repo}/{self.subdir}" if self.subdir else self.repo
        return None


@dataclass
class PluginPack:
    """A parsed, validated pack manifest."""

    name: str
    description: str = ""
    author: str = ""
    version: str = ""
    plugins: list[PackPluginEntry] = field(default_factory=list)
    # plugin id → {entry-key: seed-value}; validated non-secret, non-reserved.
    config: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Skill-hub ids. Parsed + displayed, NOT installed (documented seam).
    skills: list[str] = field(default_factory=list)


# ── Parse + validate ────────────────────────────────────────────────────────────────────────

def _entry_label(item: Any, index: int) -> str:
    if isinstance(item, dict):
        label = item.get("name") or item.get("repo")
        if isinstance(label, str) and label.strip():
            return f"'{label.strip()}'"
    return f"#{index + 1}"


def _forbidden_key_reason(key: str) -> Optional[str]:
    """``"reserved"`` / ``"secret"`` when a config key may never travel in a pack, else None."""
    if key in _RESERVED_ENTRY_KEYS or key.startswith("allow_"):
        return "reserved"
    if _SECRET_KEY_RE.search(key):
        return "secret"
    return None


def _first_forbidden_key(value: Any, path: str = "") -> Optional[tuple[str, str]]:
    """``(dotted key, reason)`` of the first forbidden key at ANY depth of *value*, else None.
    A nested mapping (or a mapping inside a list) is the same contract as the top level (#85050)."""
    if isinstance(value, dict):
        for key, child in value.items():
            if isinstance(key, str) and (reason := _forbidden_key_reason(key)):
                return f"{path}{key}", reason
            if found := _first_forbidden_key(child, f"{path}{key}."):
                return found
    elif isinstance(value, list):
        for child in value:
            if found := _first_forbidden_key(child, path):
                return found
    return None


def _strip_forbidden_keys(value: Any) -> Any:
    """Copy of *value* with forbidden keys and non-YAML-scalar leaves removed at every depth."""
    if isinstance(value, dict):
        return {
            key: _strip_forbidden_keys(child) for key, child in value.items()
            if isinstance(key, str) and _forbidden_key_reason(key) is None
            and (child is None or isinstance(child, (str, int, float, bool, list, dict)))
        }
    if isinstance(value, list):
        return [_strip_forbidden_keys(child) for child in value]
    return value


def validate_config_seed(plugin_id: str, seed: Any) -> dict[str, Any]:
    """Validate one plugin's config seed mapping and return a copy. Rejects non-dict seeds,
    reserved consent keys, ``allow_*`` trust gates, and secret-shaped keys — at any depth."""
    if not isinstance(seed, dict):
        raise PackError(
            f"Pack config for plugin '{plugin_id}' must be a mapping of plugins.entries.{plugin_id} keys.")
    for key in seed:
        if not isinstance(key, str) or not key.strip():
            raise PackError(f"Pack config for plugin '{plugin_id}' has an invalid key: {key!r}.")
    found = _first_forbidden_key(seed)
    if found is not None:
        key, reason = found
        if reason == "reserved":
            raise PackError(
                f"Pack config for plugin '{plugin_id}' sets reserved key "
                f"'{key}': packs cannot pre-grant capabilities or trust gates. "
                "Capability consent happens interactively at install time.")
        raise PackError(
            f"Pack config for plugin '{plugin_id}' sets secret-shaped key "
            f"'{key}': secrets never travel in packs. Declare the secret in "
            "the plugin's requires_env instead — it is prompted at install.")
    return dict(seed)


def parse_pack(text: str, *, source: str = "<pack>") -> PluginPack:
    """Parse and validate a pack YAML document."""
    import hermes_yaml as yaml
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise PackError(f"Pack {source} is not valid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise PackError(f"Pack {source} must be a YAML mapping.")

    # Accept the nested form (pack: {name: ...}) as sugar.
    meta = raw.get("pack") if isinstance(raw.get("pack"), dict) else raw
    name = meta.get("name")
    if not isinstance(name, str) or not name.strip():
        raise PackError(f"Pack {source} is missing a 'name'.")
    plugins_raw = raw.get("plugins")
    if not isinstance(plugins_raw, list) or not plugins_raw:
        raise PackError(f"Pack {source} must declare a non-empty 'plugins' list.")
    entries = [_parse_pack_entry(item, _entry_label(item, i)) for i, item in enumerate(plugins_raw)]

    config_raw = raw.get("config") or {}
    if not isinstance(config_raw, dict):
        raise PackError(f"Pack {source} 'config' must be a mapping of plugin id → settings.")
    config = {str(pid): validate_config_seed(str(pid), seed) for pid, seed in config_raw.items()}

    skills_raw = raw.get("skills") or []
    if not isinstance(skills_raw, list):
        raise PackError(f"Pack {source} 'skills' must be a list of skill ids.")

    return PluginPack(
        name=name.strip(), description=str(meta.get("description") or ""),
        author=str(meta.get("author") or ""), version=str(meta.get("version") or ""), plugins=entries,
        config=config, skills=[str(s).strip() for s in skills_raw if str(s).strip()])


def _parse_pack_entry(item: Any, label: str) -> PackPluginEntry:
    """Validate one ``plugins:`` item (``name`` and/or ``repo``, exact-SHA ``ref``, ``subdir``)."""
    if not isinstance(item, dict):
        raise PackError(f"Pack plugin entry {label} must be a mapping.")
    entry_name = item.get("name")
    entry_repo = item.get("repo") or item.get("source")
    if isinstance(entry_repo, str):
        entry_repo = entry_repo.removeprefix("github:").strip() or None
    if entry_name is not None and (not isinstance(entry_name, str) or not entry_name.strip()):
        raise PackError(f"Pack plugin entry {label} has an invalid 'name'.")
    entry_name = entry_name.strip() if isinstance(entry_name, str) else None
    if not entry_name and not entry_repo:
        raise PackError(
            f"Pack plugin entry {label} needs either 'name' (community "
            "index) or 'repo' (owner/repo or git URL).")
    ref = item.get("ref") or item.get("version")
    if not isinstance(ref, str) or not _EXACT_SHA_RE.fullmatch(ref.strip()):
        raise PackError(
            f"Pack plugin entry {label} has ref {ref!r}: refs must be "
            "exact 40-character commit SHAs (tags and branch names are "
            "rejected — pin the commit for reproducible installs).")
    subdir = item.get("subdir")
    if subdir is not None and (not isinstance(subdir, str) or not subdir.strip("/")):
        raise PackError(f"Pack plugin entry {label} has an invalid 'subdir'.")
    return PackPluginEntry(
        ref=ref.strip().lower(), name=entry_name, repo=entry_repo,
        subdir=subdir.strip("/") if isinstance(subdir, str) else None)


def load_pack(path_or_url: str) -> PluginPack:
    """Load a pack from a local file path or an ``https://`` URL."""
    if path_or_url.startswith("https://"):
        try:
            import httpx

            resp = httpx.get(path_or_url, timeout=_FETCH_TIMEOUT, follow_redirects=True)
            resp.raise_for_status()
            text = resp.text
        except Exception as exc:
            raise PackError(f"Could not fetch pack from {path_or_url}: {exc}") from exc
        if len(text.encode("utf-8", errors="ignore")) > _MAX_PACK_BYTES:
            raise PackError("Pack payload exceeds the 1 MiB size limit.")
        return parse_pack(text, source=path_or_url)
    if path_or_url.startswith(("http://", "file://", "ftp://")):
        raise PackError("Pack URLs must use https:// (or pass a local file path).")
    path = Path(path_or_url).expanduser()
    if not path.is_file():
        raise PackError(f"Pack file not found: {path}")
    if path.stat().st_size > _MAX_PACK_BYTES:
        raise PackError("Pack file exceeds the 1 MiB size limit.")
    return parse_pack(path.read_text(encoding="utf-8-sig"), source=str(path))


# ── Resolution (bare index names → owner/repo) + review screen ──────────────────────────────

@dataclass
class ResolvedPackPlugin:
    """A pack entry resolved to an installable identifier."""

    entry: PackPluginEntry
    identifier: Optional[str]        # None when index resolution failed
    index_capabilities: list[str] = field(default_factory=list)
    resolve_error: Optional[str] = None


def resolve_pack_plugins(pack: PluginPack) -> list[ResolvedPackPlugin]:
    """Resolve every entry; bare names go through the curated plugin catalog. Failures do not raise —
    they are carried per-entry so the review screen shows them and install reports partial failure."""
    resolved: list[ResolvedPackPlugin] = []
    catalog_entries = None
    for entry in pack.plugins:
        if entry.install_identifier is not None:
            resolved.append(ResolvedPackPlugin(entry=entry, identifier=entry.install_identifier))
            continue
        try:
            if catalog_entries is None:
                from hermes_cli.plugin_catalog import load_catalog_live
                catalog_entries = load_catalog_live()
        except Exception as exc:  # catalog load must not crash pack handling
            resolved.append(ResolvedPackPlugin(
                entry=entry, identifier=None, resolve_error=f"plugin catalog unavailable: {exc}"))
            continue
        match = next((e for e in catalog_entries if e.name == (entry.name or "")), None)
        if match is None:
            resolved.append(ResolvedPackPlugin(
                entry=entry, identifier=None, resolve_error="not found in the plugin catalog"))
            continue
        caps = match.capabilities
        resolved.append(ResolvedPackPlugin(
            entry=entry, identifier=match.install_identifier,
            index_capabilities=[*caps.provides_tools, *caps.provides_hooks, *caps.provides_middleware]))
    return resolved


def render_pack_review(console, pack: PluginPack, resolved: list[ResolvedPackPlugin]) -> None:
    """Print the full pack review screen (mandatory before install)."""
    from rich.table import Table
    header = f"[bold]{pack.name}[/bold]" + (f" v{pack.version}" if pack.version else "")
    if pack.author:
        header += f" — by {pack.author}"
    console.print(f"\n{header}")
    if pack.description:
        console.print(f"[dim]{pack.description}[/dim]")

    table = Table(show_header=True, header_style="bold")
    table.add_column("Plugin")
    table.add_column("Source")
    table.add_column("Pinned ref")
    table.add_column("Capabilities (declared)")
    for rp in resolved:
        caps = ", ".join(rp.index_capabilities) if rp.index_capabilities else "(shown at install)"
        source = rp.identifier or f"[red]unresolved: {rp.resolve_error}[/red]"
        table.add_row(rp.entry.display, source, rp.entry.ref[:12], caps)
    console.print(table)

    if pack.config:
        console.print("[bold]Config seeds[/bold] (plugins.entries.<id>, non-secret):")
        for plugin_id, seed in pack.config.items():
            for key, value in seed.items():
                console.print(f"  {plugin_id}.{key} = {value!r}")
    if pack.skills:
        console.print(
            "[yellow]Pack lists skills (NOT auto-installed yet):[/yellow] " + ", ".join(pack.skills))
        console.print("[dim]Install them manually, e.g. `hermes skills install <id>`.[/dim]")
    console.print(
        "\n[dim]Installing a pack runs third-party code × "
        f"{len(resolved)} plugins. Each plugin's declared capabilities still "
        "require individual consent after install — a pack never bulk-grants.[/dim]")


# ── Install fan-out ─────────────────────────────────────────────────────────────────────────

@dataclass
class PackInstallResult:
    """Outcome of one plugin install within a pack."""

    display: str
    ok: bool
    installed_name: Optional[str] = None
    error: Optional[str] = None


def _seed_plugin_config(plugin_id: str, seed: dict[str, Any], console) -> None:
    """Seed plugins.entries.<plugin_id> keys that are not already set (user values always win)."""
    from hermes_cli.config import load_config, save_config
    seed = validate_config_seed(plugin_id, seed)
    config = load_config()
    entry = config.setdefault("plugins", {}).setdefault("entries", {}).setdefault(plugin_id, {})
    if not isinstance(entry, dict):
        console.print(
            f"[yellow]Warning:[/yellow] plugins.entries.{plugin_id} is not a "
            "mapping; skipping pack config seed.")
        return
    wrote = False
    for key, value in seed.items():
        if key in entry:
            console.print(f"[dim]  plugins.entries.{plugin_id}.{key} already set — keeping your value.[/dim]")
            continue
        entry[key] = value
        wrote = True
    if wrote:
        save_config(config)
        console.print(f"[dim]  Seeded plugins.entries.{plugin_id} from pack.[/dim]")


def install_pack_plugins(
    pack: PluginPack,
    resolved: list[ResolvedPackPlugin],
    console,
    *,
    force: bool = False,
) -> list[PackInstallResult]:
    """Fan a pack out to N ordinary pinned installs; never raises per-plugin.

    Each plugin goes through the exact-ref install path, then the SAME per-plugin capability
    consent flow as a single install (a pack never bulk-grants). Successful installs are enabled
    (the user consented via the review screen) and their config seed applied.
    """
    from hermes_cli.plugins_cmd import (
        PluginOperationError,
        _declared_capabilities_from_manifest,
        _install_plugin_core,
        _prompt_plugin_env_vars,
        _run_capability_consent,
        _set_plugin_enabled,
    )
    from hermes_cli.plugins_admission import AdmissionRefused
    from hermes_cli.plugins_cmd_catalog import raise_if_removed
    from hermes_cli.observability.shared_metrics.install_origin import install_origin
    from hermes_cli.plugins_cmd_install import recorded_install
    results: list[PackInstallResult] = []

    def _fail(display: str, error: str) -> None:
        results.append(PackInstallResult(display=display, ok=False, error=error))
        console.print(f"[red]✗[/red] {display}: {error}")

    for rp in resolved:
        display = rp.entry.display
        if rp.identifier is None:
            _fail(display, rp.resolve_error)
            continue
        console.print(f"[dim]Installing {display} @ {rp.entry.ref[:12]}...[/dim]")
        try:
            if not rp.entry.repo:  # a name-only recall names the catalog entry; the core sees only its repo
                raise_if_removed(rp.entry.name or "")
            # A bare pack name resolved through the plugin catalog; repo entries are custom sources.
            with install_origin("user"):
                _target, manifest, installed_name = recorded_install(
                    lambda: _install_plugin_core(rp.identifier, force=force, ref=rp.entry.ref),
                    catalog_name=None if rp.entry.repo else rp.entry.name, identifier=rp.identifier)
        except PluginOperationError as exc:
            _fail(display, str(exc))
            continue
        except Exception as exc:  # keep the fan-out alive on unexpected errors
            logger.exception("pack install failed for %s", display)
            _fail(display, str(exc))
            continue

        # Secrets are prompted (requires_env), never carried by the pack.
        try:
            _prompt_plugin_env_vars(manifest, console)
        except Exception:
            logger.debug("requires_env prompt failed for %s", installed_name, exc_info=True)

        try:
            _set_plugin_enabled(installed_name, enable=True)
        except (AdmissionRefused, PluginOperationError) as exc:
            _fail(display, str(exc))
            continue

        # Per-plugin capability consent — the SAME flow as a single install (#64228). A pack never
        # bulk-grants capabilities.
        declared = _declared_capabilities_from_manifest(manifest, installed_name)
        if declared:
            _run_capability_consent(console, installed_name, declared, context="install")

        seed = pack.config.get(installed_name)
        if seed is None and rp.entry.name and rp.entry.name != installed_name:
            seed = pack.config.get(rp.entry.name)
        if seed:
            try:
                _seed_plugin_config(installed_name, seed, console)
            except PackError as exc:
                console.print(f"[yellow]Warning:[/yellow] {exc}")

        console.print(f"[green]✓[/green] {display} installed as [bold]{installed_name}[/bold].")
        results.append(PackInstallResult(display=display, ok=True, installed_name=installed_name))
    return results


# ── Export ──────────────────────────────────────────────────────────────────────────────────

_GITHUB_HTTPS_RE = re.compile(r"^https://github\.com/(?P<owner>[^/\s]+)/(?P<repo>[^/\s#]+?)(?:\.git)?$")


def _source_to_repo_subdir(source: str) -> tuple[Optional[str], Optional[str]]:
    """Turn recorded install-metadata source into (repo-or-url, subdir). Strip clone-URL
    credentials (http(s)/git+http(s) userinfo and query, or ``user:pass`` on other schemes such as
    ``ssh://``) while keeping username-only ``ssh://git@host/...`` URLs intact."""
    if not source:
        return None, None
    base, _, subdir = source.partition("#")
    base, subdir = base.strip(), subdir.strip("/") or None
    if "://" in base:
        parts = urlsplit(base)
        scheme = parts.scheme.lower()
        userinfo, sep, hostport = parts.netloc.rpartition("@")
        if scheme in {"http", "https", "git+http", "git+https"}:
            base = parts._replace(netloc=hostport, query="").geturl()
        elif sep and ":" in userinfo:
            user = userinfo.split(":", 1)[0]
            netloc = f"{user}@{hostport}" if user else hostport
            base = parts._replace(netloc=netloc).geturl()
    m = _GITHUB_HTTPS_RE.match(base)
    if m:
        return f"{m.group('owner')}/{m.group('repo')}", subdir
    return base or None, subdir


# A whole ``${VAR}`` / ``${env:VAR}`` names where a value lives and holds no secret bytes; a
# ``${VAR:-default}`` or a reference with text around it can, so neither counts.
_REF = r"\$\{(?:env:)?[A-Za-z_][A-Za-z0-9_]*\}"
# The reference as the value of a ``key=`` assignment (connection string, query string).
_ASSIGNED_REF_RE = re.compile(rf"(?<==){_REF}")
_ASSIGNMENT_BREAK_RE = re.compile(r"[;&?\s]")
_COOKIE_REF_PIECE_RE = re.compile(rf"\s*(?:[\w.-]+=)?{_REF}\s*")
# Header names whose value is the credential whatever its shape; the redactor sees only the value
# and cannot tell. Matched whole: ``cookie_policy`` is an ordinary setting.
_COOKIE_KEYS = frozenset({"cookie", "set-cookie"})


def _redact_seed_text(text: str, *, cookie: bool = False) -> str:
    """One exported string, force-redacted. URL logins and credential query params are masked too:
    a pack is shared, so no URL in it has to keep working with the exporter's login. Phone numbers
    are settings here (a destination), not credentials, and stay."""
    from agent.redact import redact_sensitive_text

    if cookie:
        pieces = [piece for piece in text.split(";") if piece.strip()]
        return text if all(_COOKIE_REF_PIECE_RE.fullmatch(piece) for piece in pieces) else "***"
    redact = partial(redact_sensitive_text, force=True, redact_url_credentials=True, keep_phone_numbers=True)
    masked = redact(text)
    refs = _ASSIGNED_REF_RE.findall(text)
    # ``Password=${VAR}`` must reach the recipient as a reference, or their own VAR cannot fill it
    # in. The text before each reference's own ``key=`` and the text after the last one are masked
    # on their own, and the references go back only when that is the full mask everywhere but at
    # the references. Any other difference means the mask hid more than the reference, or a literal
    # needed it as context: full mask.
    *parts, last = _ASSIGNED_REF_RE.split(text)
    keys = [_ASSIGNMENT_BREAK_RE.split(part)[-1] for part in parts]
    heads = [redact(part.removesuffix(key)) + key for part, key in zip(parts, keys)]
    shape = "".join(re.escape(head) + rf"(?:\*\*\*|{re.escape(ref)})" for head, ref in zip(heads, refs))
    if not re.fullmatch(shape + re.escape(redact(last)), masked):
        return masked
    return "".join(head + ref for head, ref in zip(heads, refs)) + redact(last)


def _redact_string_leaves(value: Any, *, cookie: bool = False) -> Any:
    """Force-redact strings at every depth, mapping keys included: belt-and-braces for a secret
    hardcoded directly in config.yaml rather than referenced via ``${VAR}``."""
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, child in value.items():
            masked = _redact_seed_text(key)
            while masked in out:  # two keys that mask to the same text stay two entries
                masked += "~"
            out[masked] = _redact_string_leaves(
                child, cookie=cookie or key.lower().replace("_", "-") in _COOKIE_KEYS)
        return out
    if isinstance(value, list):
        return [_redact_string_leaves(child, cookie=cookie) for child in value]
    if isinstance(value, str):
        return _redact_seed_text(value, cookie=cookie)
    # An all-digit cookie typed without quotes is read as a number.
    return "***" if cookie and isinstance(value, (int, float)) and not isinstance(value, bool) else value


def _sanitized_entry_config(plugin_id: str) -> dict[str, Any]:
    """Exportable plugins.entries.<id> keys: read from the RAW, unexpanded config so a ``${VAR}``
    reference exports as the literal reference (never the .env value it resolves to), then strip
    reserved/secret-shaped keys and force-redact remaining string values at every depth."""
    try:
        from hermes_cli.config import read_raw_config_readonly
        from hermes_cli.managed_scope import apply_managed_overlay

        config = apply_managed_overlay(read_raw_config_readonly() or {}, expand=False)
    except Exception:
        return {}
    entry = ((config.get("plugins") or {}).get("entries") or {}).get(plugin_id)
    if not isinstance(entry, dict):
        return {}
    return _redact_string_leaves(_strip_forbidden_keys(entry))


def export_pack(*, enabled_only: bool = False, pack_name: str = "my-hermes-pack") -> tuple[str, list[str]]:
    """Build pack YAML from the current install; returns ``(yaml_text, warnings)``. Plugins with
    unknown Git provenance (no install metadata) become warnings + YAML comments, never entries."""
    import hermes_yaml as yaml
    from hermes_cli.plugins_cmd import _get_enabled_set, _plugins_dir, _read_install_metadata
    metadata = _read_install_metadata()
    enabled = _get_enabled_set()
    installed = sorted(d.name for d in _plugins_dir().iterdir() if d.is_dir() and not d.name.startswith("."))
    if enabled_only:
        installed = [n for n in installed if n in enabled]

    entries: list[dict[str, Any]] = []
    config: dict[str, dict[str, Any]] = {}
    warnings: list[str] = []
    for plugin_id in installed:
        record = metadata.get(plugin_id) or {}
        source = record.get("source")
        revision = record.get("revision")
        repo, subdir = _source_to_repo_subdir(str(source or ""))
        if not repo or not isinstance(revision, str) or not _EXACT_SHA_RE.fullmatch(revision):
            warnings.append(
                f"{plugin_id}: no Git provenance (local-only or pre-metadata "
                "install) — listed as a comment, not installable from this pack.")
            continue
        entry: dict[str, Any] = {"repo": repo, "ref": revision.lower()}
        if subdir:
            entry["subdir"] = subdir
        entries.append(entry)
        seed = _sanitized_entry_config(plugin_id)
        if seed:
            config[plugin_id] = seed

    doc: dict[str, Any] = {
        "name": pack_name,
        "description": "Exported by `hermes plugins pack export`.",
        "version": "1.0.0",
        "plugins": entries,
    }
    if config:
        doc["config"] = config

    text = yaml.safe_dump(doc, sort_keys=False, default_flow_style=False)
    if warnings:
        text = "\n".join(f"# WARNING (not exported): {w}" for w in warnings) + f"\n{text}"
    return text, warnings


# ── CLI commands ────────────────────────────────────────────────────────────────────────────

def _load_and_review(console, source: str):
    """Load *source* (exit 1 on PackError), resolve it, print the review screen."""
    from hermes_cli.plugins_cmd import _fail
    try:
        pack = load_pack(source)
    except PackError as exc:
        _fail(console, f"[red]Error:[/red] {exc}")
    resolved = resolve_pack_plugins(pack)
    render_pack_review(console, pack, resolved)
    return pack, resolved


def cmd_pack_show(source: str) -> None:
    """``hermes plugins pack show <path-or-url>`` — dry-run review."""
    from hermes_cli.plugins_cmd import _console
    console = _console()
    _pack, resolved = _load_and_review(console, source)
    unresolved = [rp for rp in resolved if rp.identifier is None]
    if unresolved:
        console.print(
            f"\n[yellow]{len(unresolved)} entr{'y' if len(unresolved) == 1 else 'ies'} "
            "could not be resolved — install would skip them and exit non-zero.[/yellow]")
    console.print("\n[dim]Dry run only. Install with `hermes plugins pack install ...`.[/dim]")


def cmd_pack_install(source: str, *, force: bool = False) -> None:
    """``hermes plugins pack install <path-or-url>``: mandatory review screen -> one pack-level
    consent -> pinned fan-out installs -> per-plugin capability consent. Exit 1 if any failed."""
    from hermes_cli.plugins_cmd import _ask_yes, _console, _fail, _is_tty
    console = _console()
    pack, resolved = _load_and_review(console, source)

    # Mandatory review confirmation — no --yes in v1 (arbitrary third-party code × N).
    if not _is_tty():
        _fail(console, (
            "[red]Error:[/red] Pack install requires an interactive terminal "
            "to review and confirm the pack contents (no --yes in v1)."))
    if not _ask_yes(f"\nInstall {len(resolved)} plugin(s) from pack '{pack.name}'? [y/N] ", console.input):
        _fail(console, "[dim]Aborted — nothing installed.[/dim]")

    results = install_pack_plugins(pack, resolved, console, force=force)
    ok = [r for r in results if r.ok]
    failed = [r for r in results if not r.ok]
    console.print(f"\n[bold]Pack '{pack.name}':[/bold] {len(ok)} installed, {len(failed)} failed.")
    for r in failed:
        console.print(f"  [red]✗[/red] {r.display}: {r.error}")
    if ok:
        console.print("[dim]Restart the gateway for the plugins to take effect:[/dim]")
        console.print("[dim]  hermes gateway restart[/dim]")
    if failed:
        sys.exit(1)


def cmd_pack_export(*, enabled_only: bool = False, name: str = "my-hermes-pack") -> None:
    """``hermes plugins pack export [--enabled-only]`` — pack YAML on stdout."""
    from rich.console import Console
    console = Console(stderr=True)
    try:
        text, warnings = export_pack(enabled_only=enabled_only, pack_name=name)
    except Exception as exc:
        console.print(f"[red]Error:[/red] Could not export pack: {exc}")
        sys.exit(1)
    for w in warnings:
        console.print(f"[yellow]Warning:[/yellow] {w}")
    sys.stdout.write(text)


def pack_command(args) -> None:
    """Dispatch ``hermes plugins pack <action>``."""
    handler = _PACK_ACTIONS.get(getattr(args, "pack_action", None))
    if handler is None:
        from hermes_cli.plugins_cmd import _console, _fail
        _fail(_console(), "[red]Error:[/red] Usage: hermes plugins pack {install|export|show}")
    handler(args)


_PACK_ACTIONS = {
    "install": lambda args: cmd_pack_install(args.source, force=getattr(args, "force", False)),
    "export": lambda args: cmd_pack_export(
        enabled_only=getattr(args, "enabled_only", False),
        name=getattr(args, "name", None) or "my-hermes-pack"),
    "show": lambda args: cmd_pack_show(args.source),
}
