"""Install a catalog agent as a new profile. A custom display name is presentation only."""

from __future__ import annotations

import logging
import os
import re
import shutil
import stat
import tempfile
from collections.abc import Generator, Iterable
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlsplit

import hermes_yaml
from ruamel.yaml.events import AliasEvent

from agent.runtime_scope import bind_profile_scope
from agent.secret_scope import get_secret
from hermes_cli import (
    agent_catalog,
    config,
    profile_distribution,
    profiles,
)
from hermes_cli.agent_catalog import (
    AgentCatalogEntry,
    AgentPackage,
    McpServerDecl,
    RemovedAgentError,
    _inside,
)
from hermes_cli.config import DEFAULT_CONFIG, atomic_config_write, read_user_config_raw
from hermes_cli.config_backend import ConfigBackendUnavailable, require_file_tooling
from hermes_cli.config_model_section import _normalize_root_model_keys
from hermes_cli.distribution_manifest import reviewed_plugin
from hermes_cli.isolated_scope import scope_to_launch_profile
from hermes_cli.marketplace import lifecycle, ownership, recall
from hermes_cli.profile_distribution import DistributionManifest, InstallPlan
from hermes_cli.profile_model_seed import (
    _selected_model_seed,
    copy_model_key,
    credential_refs,
    launch_model_keys,
    model_key_to_copy,
    model_key_warnings,
)
from hermes_cli.profile_provision import (
    ProfileCreateRequest,
    ProvisionResult,
    provision_profile,
)
from hermes_cli.profiles_run_elsewhere import home_runs_elsewhere
from hermes_cli.version_info import get_version_info
from hermes_cli.web_models import MCPServerCreate
from hermes_constants import get_hermes_home
from home_retirement import release_soon, retire
from pm.filesystem import is_junction
from utils import atomic_yaml_write


_log = logging.getLogger(__name__)
_MAX_STARTERS = 8
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_LABEL_WS_RE = re.compile(r"[\r\n\t\u2028\u2029]+")


class UnknownRecipe(ValueError):
    pass


class ProviderUnavailable(ValueError):
    """The selected model's provider cannot follow it into a new agent. Safe to show."""


def _display_name(meta: dict) -> str | None:
    # Desktop renames update the bot title, not the profile's original display name.
    ui = meta.get("ui_meta")
    bots = ui.get("hermes-bots") if isinstance(ui, dict) else None
    title = bots.get("title") if isinstance(bots, dict) else None
    for label in (title, meta.get("display_name")):
        if isinstance(label, str) and label.strip():
            return label.strip()
    return None


def _recalled(home: Path, *, live: bool = True) -> dict[str, str | bool]:
    """Why the catalog removed this copy's agent, and whether that paused a routine. The pause comes first."""
    known = recall.known_recalls(home, live=live)
    removed = agent_catalog.latest_removal(known)
    if removed is None:
        return {}
    paused = False
    try:
        if not home_runs_elsewhere(home):  # else the machine that runs it pauses it
            with bind_profile_scope(home, hydrate_secrets=False):
                recall.pause_routines(home, *known)
        paused = recall.holds_a_routine(home)
    except (OSError, RuntimeError, ValueError) as exc:
        _log.warning(
            "Could not pause a removed agent's routines (%s)", type(exc).__name__
        )
    return {
        "recalled": recall.recall_reason(removed),
        "recalled_paused": paused,
    }


def _read_manifest_text(home: Path) -> str | None:
    if home.is_symlink() or is_junction(home):
        return None
    path = ownership.checked_path(home, profile_distribution.MANIFEST_FILENAME)
    limit = profile_distribution._MAX_MANIFEST_SIZE
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        return None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            return None
        with os.fdopen(fd, "rb") as handle:
            fd = -1
            raw = handle.read(limit + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    return None if len(raw) > limit else raw.decode("utf-8-sig")


def _has_yaml_alias(text: str) -> bool:
    loader = hermes_yaml._BuiltinYAML(typ="safe", pure=True)
    loader.version = (1, 1)
    try:
        return any(isinstance(event, AliasEvent) for event in loader.parse(text))
    finally:
        hermes_yaml._release_loader(loader)


def _installed_starters(home: Path) -> list[dict[str, str]]:
    """Read an installed copy's own starter prompts offline; never follow links or fail listing."""
    try:
        text = _read_manifest_text(home)
        if not text or _has_yaml_alias(text):
            return []
        manifest = DistributionManifest.from_dict(
            hermes_yaml.safe_load(text) or {}, catalog=True, installed=True
        )
    except (
        *profile_distribution.YAML_READ_ERRORS,
        ownership.LifecycleError,
        profile_distribution.DistributionError,
    ):
        return []
    if manifest.marketplace is None:
        return []
    starters: list[dict[str, str]] = []
    for item in manifest.marketplace.starters:
        label = _CONTROL_RE.sub("", _LABEL_WS_RE.sub(" ", item.label)).strip()
        prompt = _CONTROL_RE.sub(
            "", item.prompt.replace("\r\n", "\n").replace("\r", "\n")
        ).strip()
        if label and prompt:
            starters.append({"label": label, "prompt": prompt})
            if len(starters) >= _MAX_STARTERS:
                break
    return starters


def installed_agents(*, live: bool = True) -> list[dict[str, Any]]:
    """The on-disk profile name follows renames, even if a recipe has since left the catalog."""
    installed: list[dict[str, Any]] = []
    for name in scope_to_launch_profile(profiles.list_profile_names()):
        home = profiles.get_profile_dir(name)
        meta = profiles._load_yaml_dict(home / "profile.yaml") or {}
        key = meta.get("catalog_id")
        if isinstance(key, str) and re.fullmatch(r"[a-z0-9_-]{1,64}", key):
            receipt: dict[str, Any] = {"id": key, "name": name}
            if title := _display_name(meta):
                receipt["display_name"] = title
            # Updates advance the ownership receipt, not the editable display metadata.
            # A legacy copy (or a damaged receipt) still belongs in the user's list.
            try:
                baseline = ownership.read_baseline(home)
            except (OSError, ownership.LifecycleError):
                baseline = None
            if baseline:
                receipt["version"] = baseline.version
            if notice := _recalled(home, live=live):
                # The listing is gone, so the sheet has only this copy to describe the agent.
                receipt.update(notice)
                receipt["description"] = str(meta.get("description") or "")
                receipt["tier"] = str(meta.get("catalog_tier") or "community")
            elif starters := _installed_starters(home):
                receipt["starters"] = starters
            installed.append(receipt)
    return installed


@contextmanager
def _package_dir(entry: AgentCatalogEntry) -> Generator[Path, None, None]:
    if not agent_catalog._valid_source(entry):
        raise ValueError("Invalid agent source.")
    if entry.bundled:
        yield _inside(agent_catalog.get_catalog_dir(), Path("bundled") / entry.name)
        return

    from hermes_cli.plugins_cmd_git import _clone_plugin_repo

    with tempfile.TemporaryDirectory(prefix="hermes-agent-") as tmp:
        clone = Path(tmp) / "repo"
        head = _clone_plugin_repo(
            clone, entry.repo, entry.sha, subdir=entry.subdir or None
        )
        if head != entry.sha:
            raise ValueError("The agent checkout does not match the reviewed revision.")
        yield _inside(clone, entry.subdir)


def resolve_market_entry(
    key: str,
    *,
    expected_version: str | None = None,
    expected_sha: str | None = None,
) -> AgentCatalogEntry:
    """Bind the review to one server-selected source. Never resolve again during Add."""
    if removed := agent_catalog.is_removed(key):
        raise RemovedAgentError(removed)
    entry = agent_catalog.lookup_entry(key)
    if entry is None:
        raise UnknownRecipe("This agent is not in the catalog.")
    if removed := agent_catalog.is_removed(entry.name, entry.repo):
        raise RemovedAgentError(removed)
    if (
        entry.name != key
        or (expected_version is not None and expected_version != entry.version)
        or (expected_sha is not None and expected_sha != entry.sha)
    ):
        raise lifecycle.StalePreview(
            "This agent changed. Review it again before adding it."
        )
    if (
        not entry.bundled
        and _inside(agent_catalog.get_catalog_dir(), Path("bundled") / key).is_dir()
    ):
        raise lifecycle.StalePreview(
            "A remote agent cannot replace a bundled agent."
        )
    return entry


def _check_revoked_repo(entry: AgentCatalogEntry) -> None:
    """Refresh the revoked-skills list (fail-soft offline) and refuse a revoked agent repository."""
    from tools import skill_revocation

    skill_revocation.refresh()
    if entry.repo:
        skill_revocation.refuse_install(entry.repo, "github")


def _check_revoked_shipped_skills(root: Path) -> None:
    """Refuse any staged shipped skill whose content hash is on the revoked-skills list."""
    from tools import skill_revocation
    from tools.skills_guard import content_hash

    skills_dir = _inside(root, "skills")
    if not skills_dir.is_dir():
        return
    for skill_md in sorted(skills_dir.rglob("SKILL.md")):
        skill_dir = _inside(root, skill_md.parent.relative_to(root))
        skill_revocation.refuse_install(skill_dir.name, content_hash=content_hash(skill_dir))


@contextmanager
def _reviewed_package(
    entry: AgentCatalogEntry,
) -> Generator[tuple[Path, AgentPackage, DistributionManifest | None], None, None]:
    """Keep the exact checkout alive from review through materialization."""
    entry.require_supported()
    if config.is_managed():
        raise ValueError(
            "Agent installation is unavailable with managed configuration."
        )
    require_file_tooling("Agent installation")
    _check_revoked_repo(entry)
    with _package_dir(entry) as root:
        pkg = agent_catalog.read_market_package(root, entry)
        manifest = profile_distribution.read_manifest(root, catalog=True)
        if manifest is not None:
            # The review schema does not cover arbitrary provider, permission or MCP settings.
            if any(
                _inside(root, name).exists() for name in ("config.yaml", "mcp.json")
            ):
                raise ValueError("Unreviewed configuration in the agent distribution.")
            reviewed = [reviewed_plugin(p) for p in pkg.plugins]
            if [reviewed_plugin(p) for p in manifest.plugins] != reviewed:
                raise ValueError(
                    "The agent's plugin requirements changed after review."
                )
        else:
            # The canonical stager checks its own floor. Legacy listings could also
            # specify one independently of the package's requirements.
            if entry.version and pkg.version != entry.version:
                raise lifecycle.StalePreview(
                    "The agent version no longer matches the catalog."
                )
            try:
                for spec in {entry.requires_hermes, pkg.requires_hermes} - {""}:
                    profile_distribution.check_hermes_requires(
                        spec, get_version_info().base_version
                    )
            except profile_distribution.DistributionError as exc:
                raise ValueError(str(exc)) from exc
        _check_revoked_shipped_skills(root)
        yield root, pkg, manifest


def _materialize(
    root: Path,
    entry: AgentCatalogEntry,
    manifest: DistributionManifest,
    name: str,
    target_dir: Path,
) -> InstallPlan:
    plan = profile_distribution.stage_distribution(
        root,
        target_dir=target_dir,
        override_name=name,
        catalog_id=entry.name,
        source=f"bundled:{entry.name}" if entry.bundled else entry.repo,
        revision=entry.version if entry.bundled else entry.sha,
        subdir="" if entry.bundled else entry.subdir,
        reviewed_plugins=manifest.plugins,
    )
    avatar = plan.target_dir / "avatar.webp"
    if avatar.is_file():
        assets = plan.target_dir / "assets"
        assets.mkdir(exist_ok=True)
        avatar.rename(assets / avatar.name)
    return plan


def stage_market_entry(
    entry: AgentCatalogEntry, *, name: str, target_dir: Path
) -> InstallPlan:
    """Prepare a private update candidate, with no profile receipt or user state.

    Use plan.target_dir; the source checkout for a community agent is temporary.
    """
    with _reviewed_package(entry) as (root, _, manifest):
        if manifest is None:
            raise ValueError(
                "This agent does not have a profile distribution to update from."
            )
        return _materialize(root, entry, manifest, name, target_dir)


def _endpoint_address(value: object) -> bool:
    """Copy a raw address or reference, never an inline key or an authenticated URL."""
    if not isinstance(value, str):
        return False
    try:
        parts = urlsplit(value.strip())
    except ValueError:
        return False
    return (
        bool((parts.scheme and parts.hostname) or value.strip().startswith("${"))
        and parts.username is None
        and not parts.fragment
        and not any(
            config._is_secret_config_key(key) for key, _ in parse_qsl(parts.query)
        )
    )


def _launch_settings() -> dict:
    """Use the selected route, where its key is kept and the shared root login, never a key itself."""
    source = read_user_config_raw()
    seed, selected = _selected_model_seed(_normalize_root_model_keys(source))
    # Both package formats describe tools; only the owner selects them. An empty platform list is explicit.
    platforms = source.get("platform_toolsets")
    if (
        isinstance(platforms, dict)
        and platforms
        and platforms != {"cli": ["hermes-cli"]}
    ):
        seed["platform_toolsets"] = platforms
    agent = source.get("agent")
    if isinstance(agent, dict) and "disabled_toolsets" in agent:
        seed["agent"] = {"disabled_toolsets": agent["disabled_toolsets"]}

    def route(entry: dict, *, endpoint: bool = False) -> dict:
        fields = (
            "provider",
            "default",
            "name",
            "provider_key",
            "base_url",
            "baseUrl",
            "url",
            "api_mode",
        )
        # Only a resolved endpoint uses api as an address. model.api is a credential.
        result = {k: entry[k] for k in fields if k in entry}
        result.update(credential_refs(entry, model=not endpoint))
        if endpoint and _endpoint_address(entry.get("api")):
            result["api"] = entry["api"]
        if (
            endpoint
            and not entry.get("api_mode")
            and isinstance(entry.get("transport"), str)
        ):
            result["transport"] = entry["transport"]
        # A certificate bundle's path, not a secret: a private endpoint is unreachable without it.
        certificate = entry.get("ssl_ca_cert")
        if isinstance(certificate, str) and certificate.strip():
            result["ssl_ca_cert"] = certificate
        return result

    if isinstance(seed.get("model"), dict):
        seed["model"] = route(seed["model"])
    if "providers" in seed:
        seed["providers"] = {
            name: route(entry, endpoint=selected)
            for name, entry in seed["providers"].items()
        }
    if "custom_providers" in seed:
        seed["custom_providers"] = [
            route(entry, endpoint=selected) for entry in seed["custom_providers"]
        ]
    return seed


def _provider_install(config: dict) -> tuple[Path, dict | None] | None:
    """Select the package that registered this model, including aliases and host proxies."""
    import providers
    from hermes_cli.config import load_config_readonly
    from hermes_cli.plugin_isolation import isolation_mode
    from hermes_cli.plugins_cmd_catalog import _install_record
    from hermes_cli.profile_model_seed import _requested_provider
    from pm.plugins_state import _enabled_from_config, _model_providers_from_home
    from providers.plugin_reload import tree_fingerprint

    provider = _requested_provider(config.get("model"))
    if not provider:
        return None
    profile = providers.get_provider_profile(provider.strip().lower())
    layer, home, _ = providers._bound_home_layer()
    owner = layer.owner.get(profile.name) if profile else None
    if home is None or owner is None:
        return None  # Bundled provider or custom endpoint, no local install to carry.

    # Class modules point at a cache or host proxy. Match the registry's live owner and tree
    # instead: a package can register a provider whose name differs from its manifest and dir.
    source = load_config_readonly()
    root = home / "plugins"
    loaded = layer.packages.get(owner)
    for _, tree in _model_providers_from_home(home, source):
        if not providers._same_package(loaded, tree) or providers._plugin_recalled(
            tree
        ):
            continue
        if tree_fingerprint(tree) == layer.trees[owner][0]:
            enabled = [
                name
                for name, path in _enabled_from_config(source, root)
                if path == tree
            ]
            config["plugins"] = {
                "enabled": enabled,
                "isolation": isolation_mode(source),
            }
            return tree, _install_record(tree)
    # ``plugins/<plugin>/<package>``: a provider another plugin ships. Copying it alone would
    # break it, and copying its plugin would hand the new agent tools nobody reviewed.
    if (
        loaded
        and loaded.parent.parent.name == "plugins"
        and loaded.parent.name != "model-providers"
    ):
        raise ProviderUnavailable(
            f"The selected model comes with the {loaded.parent.name} plugin, which new agents don't get. "
            "Choose another model before adding the agent."
        )
    raise ProviderUnavailable(
        "The selected provider installation changed. Reload it before adding the agent."
    )


def _stage_provider(home: Path, tree: Path, record: dict | None) -> None:
    """Copy just this plugin and its installer-owned provenance, never the source's settings."""
    from hermes_cli.plugins_cmd_git import _write_install_metadata

    def ignore(directory, names):
        return (
            profiles._non_exportable_entries(directory, names)
            | profiles._export_credential_entries(directory, names)
            | {".git", ".venv", "node_modules"}
        )

    dest = home / "plugins"
    if tree.parent.name == "model-providers":
        dest /= "model-providers"
    profiles._copytree_keep_junctions(tree, dest / tree.name, ignore)
    if record:
        _write_install_metadata({tree.name: record})


def _stage_routines(home: Path, pkg: AgentPackage, skills: list[str]) -> None:
    from cron.job_definition import import_job_definitions
    from cron.jobs import use_cron_store

    jobs = {
        job.id: {
            "name": job.name,
            "prompt": job.prompt,
            "schedule": job.schedule,
            "skills": skills,
            "deliver": job.deliver or "local",
        }
        for job in pkg.routines
    }
    with use_cron_store(home):
        import_job_definitions(
            jobs, paused_reason="Review this agent routine before enabling it."
        )


def _copy_asset(root: Path, relative: Path, home: Path) -> None:
    source = _inside(root, relative)
    if not source.is_file():
        raise ValueError("Agent assets must be regular files")
    dest = home / relative
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, dest)


def _stage_assets(home: Path, root: Path) -> list[str]:
    skills = []
    folder = _inside(root, "skills")
    if folder.is_dir():
        for path in sorted(folder.iterdir()):
            skill = _inside(root, path.relative_to(root))
            if not skill.is_dir():
                continue
            _copy_asset(root, (skill / "SKILL.md").relative_to(root), home)
            skills.append(skill.name)
            for name in ("references", "templates", "scripts"):
                subtree = _inside(skill, name)
                for item in subtree.rglob("*"):
                    relative = item.relative_to(root)
                    if not _inside(root, relative).is_dir():
                        _copy_asset(root, relative, home)
    for name in ("avatar.webp", "avatar.png", "avatar.jpg"):
        source = _inside(root, name)
        if source.is_file():
            (home / "assets").mkdir(exist_ok=True)
            shutil.copyfile(source, home / "assets" / name)
            break
    return skills


def _catalog_requires(pkg: AgentPackage) -> dict:
    # Receipts describe setup, not connection parameters or credentials.
    groups = {
        "connectors": [
            {"slug": app.slug, "required": app.required} for app in pkg.connectors
        ],
        "plugins": [
            app.model_dump(include={"name", "ref", "required"}) for app in pkg.plugins
        ],
        "mcp_servers": [
            {"name": server.name, "required": server.required}
            for server in pkg.mcp_servers
        ],
        "env_requires": [
            {"name": var.name, "required": var.required} for var in pkg.env_requires
        ],
    }
    return {key: values for key, values in groups.items() if values}


def granted_toolsets(settings: dict) -> list[str]:
    """What a chat in an agent with these *settings* can use. The listing never limits it."""
    from tools.toolsets import _get_platform_tools

    return sorted(
        _get_platform_tools(settings, "cli") & agent_catalog.ALLOWED_AGENT_TOOLSETS
    )


def missing_env(home: Path, declared: Iterable[Any]) -> list[str]:
    """Required variables the profile at *home* does not have itself. Another profile's never count."""
    with bind_profile_scope(home, hydrate_secrets=False):
        return [
            var.name
            for var in declared
            if var.required and not (get_secret(var.name) or "").strip()
        ]


def env_warning(name: str) -> str:
    return f"Set required environment variable {name} before using this agent."


def _mcp_requests(
    pkg: AgentPackage, entry: AgentCatalogEntry
) -> tuple[MCPServerCreate, ...]:
    return tuple(
        MCPServerCreate(
            name=server.name,
            url=server.url or None,
            command=server.command or None,
            args=server.args,
            env=server.env,
            # The profile builder's header mode takes a one-time bearer token,
            # not a map of literal header templates. Keep those unexpanded below.
            auth=None
            if server.headers and server.auth == "header"
            else server.auth or None,
            # Only an official package that ships with Hermes starts its servers. Any other one
            # waits until the user has read what it runs or contacts and turned it on.
            enabled=entry.first_party,
            sampling=entry.first_party,
        )
        for server in pkg.mcp_servers
        if server.url or server.command
    )


def _apply_mcp_headers(result: ProvisionResult, pkg: AgentPackage) -> None:
    """Attach header templates only to HTTP transports accepted by profile provisioning."""
    from hermes_cli.config_backend import CONFIG_MUTATION_LOCK
    from tui_gateway.launch_profile_policy import profile_config_scope

    headers = [server for server in pkg.mcp_servers if server.url and server.headers]
    if not headers or not result.mcp_written:
        return
    with profile_config_scope(result.path), CONFIG_MUTATION_LOCK:
        config = read_user_config_raw()
        servers = config.get("mcp_servers", {})
        changed = False
        for server in headers:
            if servers.get(server.name, {}).get("url") == server.url:
                servers[server.name]["headers"] = server.headers
                changed = True
        if changed:
            atomic_config_write(result.path / "config.yaml", config)


_KEY_NOT_COPIED = "Your model key was not copied. Set it for this agent before starting a chat."


def _copy_key(source: dict, home: Path) -> bool:
    """Best effort, after Add. The check that follows also says what is still missing."""
    try:
        return copy_model_key(source, home)
    # health: allow BLE001 -- the agent exists already; only the type is logged, messages can quote the key
    except (Exception, ConfigBackendUnavailable) as exc:
        _log.warning("Could not copy the model key (%s)", type(exc).__name__)
        return False


def offered_model_key() -> dict[str, str | None] | None:
    """The key an Add could copy for the launch profile's model: its variable, or None when it is written
    in the config. None when a new agent needs no key or it cannot be copied. Never the key itself."""
    from tui_gateway.launch_profile_policy import profile_config_scope

    try:
        with bind_profile_scope(get_hermes_home(), hydrate_secrets=False):
            source = _normalize_root_model_keys(read_user_config_raw())
            keys = launch_model_keys(source)
            if not keys:
                return None
            settings = _launch_settings()
            provider = _provider_install(settings)
            # Ask an empty profile with the settings a new agent gets, so this and Add cannot disagree.
            with tempfile.TemporaryDirectory(
                prefix="hermes-new-agent-", ignore_cleanup_errors=True
            ) as tmp:
                home = Path(tmp)
                try:
                    with profile_config_scope(home):
                        atomic_config_write(home / "config.yaml", settings)
                        if provider:
                            _stage_provider(home, *provider)
                    found = model_key_to_copy(source, home, keys)
                finally:
                    retire(home)
                    release_soon(home)
    # health: allow BLE001 -- an optional hint never breaks the listing; messages can quote the key
    except (Exception, ConfigBackendUnavailable) as exc:
        _log.info("Model key lookup unavailable (%s)", type(exc).__name__)
        return None
    return {"name": found.name} if found else None


def install_agent(
    key: str,
    name: str,
    *,
    display_name: str | None = None,
    expected_version: str | None = None,
    expected_sha: str | None = None,
    use_model_key: bool = False,
) -> ProvisionResult:
    entry = resolve_market_entry(
        key, expected_version=expected_version, expected_sha=expected_sha
    )
    with _reviewed_package(entry) as (root, pkg, manifest):
        request = ProfileCreateRequest(
            name=name,
            soul=pkg.soul if manifest is None else None,
            no_skills=True,
            alias=False,
            mirror_credentials=False,
            mcp_servers=_mcp_requests(pkg, entry),
        )
        return _provision(
            request,
            root,
            entry,
            pkg,
            manifest,
            display_name or pkg.title,
            use_model_key=use_model_key,
        )


def _provision(
    request: ProfileCreateRequest,
    root: Path,
    entry: AgentCatalogEntry,
    pkg: AgentPackage,
    manifest: DistributionManifest | None,
    title: str,
    *,
    use_model_key: bool = False,
) -> ProvisionResult:
    from tui_gateway.launch_profile_policy import profile_config_scope

    config = _launch_settings()
    provider = _provider_install(config)

    def prepare(home: Path) -> None:
        if manifest is not None:
            _materialize(root, entry, manifest, request.name, home)
        else:
            skills = _stage_assets(home, root)
            if pkg.routines:
                with profile_config_scope(home):
                    _stage_routines(home, pkg, skills)
        provenance = {
            "catalog_repo": entry.repo,
            "catalog_sha": entry.sha,
            "catalog_version": entry.version,
            "catalog_subdir": entry.subdir,
        }
        requires = _catalog_requires(pkg)
        atomic_yaml_write(
            home / "profile.yaml",
            {
                **({"catalog_requires": requires} if requires else {}),
                "catalog_id": entry.name,
                "catalog_tier": entry.tier,
                "description": pkg.description,
                "display_name": title,
                "ui_meta": {"hermes-bots": {"title": title}},
                **{key: value for key, value in provenance.items() if value},
            },
        )
        if manifest is not None:
            lifecycle.record_install(home, home)
        with profile_config_scope(home):
            current = read_user_config_raw()
            current.update(config, _config_version=DEFAULT_CONFIG["_config_version"])
            atomic_config_write(home / "config.yaml", current)
            if provider:
                _stage_provider(home, *provider)

    result = provision_profile(request, prepare=prepare)
    if request.mcp_servers:
        if result.mcp_written != len(request.mcp_servers):
            result.warnings.append(
                "Some MCP servers could not be configured. Review this agent's MCP settings."
            )
        try:
            _apply_mcp_headers(result, pkg)
        except (OSError, ValueError):
            # Like other post-create steps, report a failed write without losing the receipt.
            result.warnings.append(
                "Could not save MCP headers. Review this agent's MCP settings."
            )
    if pkg.env_requires:
        result.warnings.extend(
            map(env_warning, missing_env(result.path, pkg.env_requires))
        )
    if config.get("model"):
        try:
            with bind_profile_scope(get_hermes_home(), hydrate_secrets=False):
                source = _normalize_root_model_keys(read_user_config_raw())
                copied = not use_model_key or _copy_key(source, result.path)
                needed = model_key_warnings(source, result.path)
                if not copied or (use_model_key and needed):
                    result.warnings.append(_KEY_NOT_COPIED)
                result.warnings.extend(needed)
        except (OSError, ValueError):
            # The agent already exists. Say what was not checked instead of failing its Add.
            result.warnings.append(
                "Could not check the model's key. Review this agent's model settings."
            )
    else:
        result.warnings.append("Choose a model for this agent before starting a chat.")
    return result
