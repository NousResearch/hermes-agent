"""Authenticated Agents Marketplace reads and reviewed updates. No plugin installation here.

These are sync FastAPI endpoints: catalog, filesystem and release work runs in
workers with the request context, never on the gateway event loop.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import APIRouter, HTTPException, Request

from hermes_cli.web_models import ProfileCatalogSetup, ProfileCatalogUpdate

router = APIRouter(prefix="/api/profiles/catalog")
_log = logging.getLogger(__name__)


@contextmanager
def market_errors():
    from hermes_cli.agent_catalog import RemovedAgentError
    from hermes_cli.config_backend import ConfigBackendUnavailable
    from hermes_cli.marketplace.dependencies import ReviewChanged
    from hermes_cli.marketplace.ownership import LifecycleError
    from hermes_cli.marketplace.install import ProviderUnavailable, UnknownRecipe
    from hermes_cli.profile_distribution import DistributionError, NewerHermesRequired
    from tools.skill_revocation import SkillRevoked

    try:
        yield
    except HTTPException:
        raise
    except (RemovedAgentError, SkillRevoked) as exc:
        raise HTTPException(403, detail=str(exc)) from exc
    except (UnknownRecipe, FileNotFoundError) as exc:
        raise HTTPException(404, detail="Agent not found.") from exc
    except FileExistsError as exc:
        raise HTTPException(
            409, detail="A profile with that name already exists."
        ) from exc
    except ProviderUnavailable as exc:
        raise HTTPException(409, detail=str(exc)) from exc
    except (ReviewChanged, LifecycleError) as exc:
        raise HTTPException(
            409, detail="Agent setup or release changed. Review this agent again."
        ) from exc
    except NewerHermesRequired as exc:
        raise HTTPException(400, detail=str(exc)) from exc
    except (ValueError, DistributionError) as exc:
        raise HTTPException(
            400, detail="Invalid agent request or distribution."
        ) from exc
    except ConfigBackendUnavailable as exc:
        raise HTTPException(
            503, detail="This agent operation requires local configuration."
        ) from exc
    except Exception as exc:
        _log.error("Agent operation failed (%s)", type(exc).__name__)
        raise HTTPException(
            500, detail="Could not complete the agent operation."
        ) from exc


def _check_scope(name: str) -> None:
    from hermes_cli.isolated_scope import isolated_launch_profile
    from hermes_cli.profiles import get_profile_dir, validate_profile_name
    from hermes_cli.profiles_run_elsewhere import home_runs_elsewhere

    validate_profile_name(name)
    if isolated_launch_profile() not in (None, name):
        raise HTTPException(
            403, detail="This agent is outside the current profile scope."
        )
    if home_runs_elsewhere(get_profile_dir(name)):
        raise HTTPException(409, detail="This agent runs on another backend.")


def _managed(name: str) -> bool:
    from hermes_cli.profiles import get_profile_dir
    from hermes_constants import (
        get_hermes_home,
        get_managed_system,
        get_process_hermes_home,
    )

    homes = {get_process_hermes_home(), get_hermes_home(), get_profile_dir(name)}
    return any(get_managed_system(home) for home in homes)


def require_writable(name: str) -> None:
    from hermes_cli.config_backend import require_file_tooling

    _check_scope(name)
    if _managed(name):
        raise HTTPException(
            409, detail="Agent changes are managed by this installation."
        )
    require_file_tooling("Agent changes")


@contextmanager
def _copy(key: str, name: str):
    from agent.runtime_scope import bind_profile_scope
    from hermes_cli import profiles
    from hermes_cli.marketplace import ownership, setup as cli_setup

    _check_scope(name)
    if name == "default" or not profiles.profile_exists(name):
        raise HTTPException(404, detail="Agent not found.")
    home = profiles.get_profile_dir(name)
    try:
        cli_setup._check_home(
            name, home
        )  # Same local, unlinked setup scope as the CLI.
        installed, version = ownership.identity(home)
    except cli_setup.SetupError as exc:
        raise HTTPException(409, detail="Cannot verify this local agent.") from exc
    except ownership.LifecycleError:
        raise HTTPException(404, detail="Agent not found.") from None
    if installed != key:
        raise HTTPException(404, detail="Agent not found.")
    with bind_profile_scope(home, hydrate_secrets=False):
        yield home, version


def _has_access(name: str) -> bool:
    """Whether the bound profile has the declared key, or a sign-in to the service it is for."""
    from agent.secret_scope import get_secret

    if (get_secret(name) or "").strip():
        return True
    if name != "XAI_API_KEY":  # the only key whose service also takes a sign-in
        return False
    from hermes_cli.auth_xai import resolve_xai_http_credentials

    return bool(str(resolve_xai_http_credentials().get("api_key") or "").strip())


def _requirements(data: dict, *, installed: bool) -> list[dict]:
    result = []
    for kind, group in (
        ("env", "env_requires"),
        ("connector", "connectors"),
        ("mcp", "mcp_servers"),
    ):
        for item in data.get(group, []):
            name = item["slug" if kind == "connector" else "name"]
            status, missing = "unknown", []
            # A declaration or configured transport isn't evidence of a working account.
            if installed and kind == "env":
                if _has_access(name):
                    status = "ready"
                else:
                    status, missing = "needs_setup", [name]
            result.append(
                {
                    "kind": kind,
                    "name": name,
                    "title": item.get("name") or name,
                    "description": item.get("description", ""),
                    "required": item.get("required", kind == "env"),
                    "status": status,
                    "missing_env": missing,
                }
            )
    return result


def _show_servers(
    rows: list[dict], declared: list[dict], configured: object, *, starts: bool | None = None
) -> None:
    """Say what each MCP server runs, connects to and is sent, and whether it is on. For a copy that is
    what its own settings hold, since the switch starts that; the declaration covers a server not saved
    there, which has no state. *starts* is the state a new copy will have."""
    from hermes_cli.mcp_config import mcp_server_display
    from tools.mcp.models import mcp_server_enabled

    saved = configured if isinstance(configured, dict) else {}
    listed = {item["name"]: item for item in declared}
    for row in rows:
        if row["kind"] == "mcp":
            entry = saved.get(row["name"])
            held = isinstance(entry, dict)
            row.update(mcp_server_display(entry if held else listed[row["name"]]))
            row["enabled"] = mcp_server_enabled(entry) if held else starts


def _plugins(
    items: list[dict],
    profile: str,
    *,
    catalog_only: bool = False,
    verified: bool = True,
    unsupported: frozenset[str] | set[str] = frozenset(),
):
    from hermes_cli.marketplace.dependencies import Dependency, inspect_dependencies

    if verified:
        declared = [{k: p[k] for k in ("name", "required")} for p in items]
        return inspect_dependencies(
            declared, profile=profile, catalog_only=catalog_only, unsupported=unsupported
        )
    # Without a receipt the names are disclosed, but carry no authority to install.
    return [
        Dependency(
            profile,
            p["name"],
            "",
            p["required"],
            title=p["name"],
            description=p.get("description", ""),
        )
        for p in items
    ]


def _browse(key: str) -> dict:
    from agent.runtime_scope import bind_profile_scope
    from hermes_cli.agent_catalog import catalog_entries_payload
    from hermes_cli.marketplace.install import _launch_settings, granted_toolsets
    from hermes_cli.profile_distribution import NewerHermesRequired
    from hermes_constants import get_hermes_home, profile_name_for_home

    unsupported: dict[str, set[str] | None] = {}
    cards = catalog_entries_payload(unsupported=unsupported)
    entry = next((e for e in cards if e["name"] == key), None)
    if entry is None:
        raise HTTPException(404, detail="Agent not found.")
    unreadable = unsupported.get(key, set())
    if unreadable is None:
        raise NewerHermesRequired()
    profile = profile_name_for_home(get_hermes_home())
    if not profile:
        raise HTTPException(409, detail="Could not determine the browsing profile.")
    plugins = _plugins(
        entry["plugins"],
        profile,
        catalog_only=True,
        unsupported=unreadable,
    )
    data = {
        "env_requires": entry["envRequires"],
        "connectors": entry["connectors"],
        "mcp_servers": entry["mcpServers"],
    }
    requirements = _requirements(data, installed=False)
    # The same rule the installer applies (AgentCatalogEntry.first_party).
    starts = entry["bundled"] and entry["tier"] == "official"
    _show_servers(requirements, data["mcp_servers"], None, starts=starts)
    # Some tools count only with a key set, and a shared gateway reads no key without a profile.
    with bind_profile_scope(get_hermes_home(), hydrate_secrets=False):
        settings = _launch_settings()
    # The new copy gets the shared root login but none of this profile's keys. Reading a home fills
    # in its default folders, so look from an empty one that is then dropped.
    with (
        TemporaryDirectory(prefix="hermes-new-agent-", ignore_cleanup_errors=True) as home,
        bind_profile_scope(home, hydrate_secrets=False),
    ):
        toolsets = granted_toolsets(settings)
    return {
        "id": key,
        "name": None,
        "version": entry["version"],
        "plugins": [p.to_dict() for p in plugins],
        "requirements": requirements,
        "toolsets": toolsets,
        "update": None,
    }


def _legacy(home: Path) -> dict:
    import hermes_yaml
    from hermes_cli import agent_catalog as catalog
    from hermes_cli.marketplace import ownership

    meta = hermes_yaml.safe_load(
        (ownership.read_bytes(home, "profile.yaml") or b"").decode("utf-8-sig")
    )
    declared = meta.get("catalog_requires", {})
    # Legacy receipts only stored identifiers and required flags. Never infer a
    # pin or check environment values on the strength of this older format.
    groups = {
        "env_requires": catalog.EnvDecl,
        "connectors": catalog.ConnectorDecl,
        "mcp_servers": catalog.McpServerDecl,
        "plugins": catalog.PluginDecl,
    }
    return {
        group: [
            model.model_validate(row).model_dump(include={"name", "slug", "required"})
            for row in declared.get(group, [])
        ]
        for group, model in groups.items()
    }


def _installed(home: Path, key: str, version: str):
    import hermes_yaml
    from hermes_cli.marketplace import ownership
    from hermes_cli.profile_distribution import DistributionManifest, MANIFEST_FILENAME

    baseline = ownership.read_baseline(home)
    if baseline is None:
        return version, _legacy(home), False
    # Parse the very bytes compared to the receipt. They include the manifest's name, which a renamed,
    # cloned or imported copy keeps; identity is the stable catalog id.
    raw = ownership.read_bytes(home, MANIFEST_FILENAME)
    if not raw or ownership.file_print(MANIFEST_FILENAME, raw) != baseline.files.get(
        MANIFEST_FILENAME
    ):
        raise HTTPException(
            409,
            detail="The agent distribution changed locally. Setup could not be verified.",
        )
    manifest = DistributionManifest.from_dict(
        hermes_yaml.safe_load(raw.decode("utf-8-sig")), catalog=True
    )
    if (
        not manifest.installed_at
        or manifest.catalog_id != key
        or baseline.catalog_id != key
        or manifest.version != baseline.version
        or tuple(sorted(p.name for p in manifest.plugins)) != baseline.plugins
    ):
        raise ownership.LifecycleError("Receipt mismatch")
    data = manifest.to_dict()
    data["unsupported"] = {p.name for p in manifest.plugins if p.unsupported}
    return baseline.version, data, True


def _candidate(key: str, name: str) -> dict | None:
    from hermes_cli.config_backend import ConfigBackendUnavailable
    from hermes_cli.profile_distribution import NewerHermesRequired

    try:
        from hermes_cli.marketplace.updates import preview_market_update

        preview = preview_market_update(key, name)
    except NewerHermesRequired:
        raise
    # health: allow BLE001 -- an optional preview; only the type is logged, messages can quote private files
    except (Exception, ConfigBackendUnavailable) as exc:
        # A missing or offline release must not erase the installed copy's setup.
        _log.info("Agent update preview unavailable (%s)", type(exc).__name__)
        return None
    if preview and _managed(name):
        return {**preview, "can_apply": False}
    return preview


def _held_or_candidate(key: str, name: str) -> dict:
    """The update on offer, or why only a newer Hermes can apply it. The copy's setup stays."""
    from hermes_cli.profile_distribution import NewerHermesRequired

    try:
        return {"update": _candidate(key, name)}
    except NewerHermesRequired as exc:
        return {"update": None, "update_error": str(exc)}


def validate_query(request: Request, *fields: str) -> None:
    # The transport can add its normal profile selector, not installer options.
    params = request.query_params
    if any(
        k not in (*fields, "profile") or len(params.getlist(k)) != 1 for k in params
    ):
        raise HTTPException(400, detail="Unexpected agent parameters.")


def _with_capability_descriptions(row: dict) -> dict:
    pending = row.get("pending_capabilities")
    if not pending:
        return row
    from hermes_cli.plugin_capabilities import CAPABILITY_REGISTRY

    descriptions = {
        cap: CAPABILITY_REGISTRY[cap].description
        for cap in pending
        if cap in CAPABILITY_REGISTRY
    }
    if not descriptions:
        return row
    return {**row, "pending_capability_descriptions": descriptions}


@router.get("/setup")
def agent_setup(request: Request, id: str, name: str | None = None):
    from hermes_cli.config import load_config_readonly, read_user_config_raw
    from hermes_cli.marketplace.install import granted_toolsets

    validate_query(request, "id", "name")
    with market_errors():
        if name is None:
            return _browse(id)
        with _copy(id, name) as (home, legacy_version):
            version, data, verified = _installed(home, id, legacy_version)
            plugins = _plugins(
                data.get("plugins", []),
                name,
                verified=verified,
                unsupported=data.get("unsupported", frozenset()),
            )
            requirements = _requirements(data, installed=verified)
            # As written: a filled-in ${NAME} would hide which variable is sent.
            written = read_user_config_raw(home / "config.yaml")
            _show_servers(
                requirements, data.get("mcp_servers", []), written.get("mcp_servers")
            )
            offer = _held_or_candidate(id, name)
            update = offer["update"]
            if update and isinstance(update.get("plugins"), list):
                update = {
                    **update,
                    "plugins": [
                        _with_capability_descriptions(p) for p in update["plugins"]
                    ],
                }
            return {
                "id": id,
                "name": name,
                "version": version,
                "plugins": [_with_capability_descriptions(p.to_dict()) for p in plugins],
                "requirements": requirements,
                "toolsets": granted_toolsets(load_config_readonly()),
                **offer,
                "update": update,
            }


def _review(body: ProfileCatalogSetup, home: Path, version: str):
    from hermes_cli.marketplace.dependencies import ReviewChanged, is_unsupported

    if body.expected_token is not None:
        update = _candidate(body.id, body.name)
        if (
            not update
            or update["token"] != body.expected_token
            or update["catalog_id"] != body.id
        ):
            raise ReviewChanged()
        items = update["plugins"]
        if any(p["profile"] != body.name for p in items):
            raise ReviewChanged()
        unsupported = {p["name"] for p in items if is_unsupported(p)}
    else:
        _, data, verified = _installed(home, body.id, version)
        if not verified:
            raise ReviewChanged()
        # Do not require the current release to still be the newest listing. A
        # removal is different: it revokes setup even for a previously reviewed pin.
        if body.phase in ("prepare", "approve"):
            from hermes_cli.agent_catalog import is_removed

            if is_removed(body.id, data["source"]):
                raise HTTPException(
                    403, detail="This agent was removed from the catalog."
                )
        items = data.get("plugins", [])
        unsupported = data["unsupported"]
    for plugin in _plugins(items, body.name, unsupported=unsupported):
        if plugin.name == body.plugin:
            # Only an install is bound to the catalog's commit. Afterwards the catalog can move, and
            # approval is bound to the commit that is installed.
            if body.phase == "prepare" and plugin.ref != body.ref:
                raise ReviewChanged()
            return plugin
    raise HTTPException(404, detail="Plugin not declared by this agent.")


def _validated_approval(body: ProfileCatalogSetup, reviewed) -> tuple[str, list[str]]:
    from hermes_cli.marketplace.dependencies import ReviewChanged

    requested = body.capabilities
    key = reviewed.plugin_key
    valid_state = (
        reviewed.installed
        and reviewed.action in ("review_capabilities", "review_enable")
        and bool(reviewed.pending_capabilities)
        and bool(key)
    )
    if (
        not valid_state
        or not requested
        or not body.installed_ref
        or body.installed_ref != reviewed.installed_ref
        or len(requested) != len(set(requested))
        or set(requested) != set(reviewed.pending_capabilities)
    ):
        raise ReviewChanged()
    return key, list(requested)


def _approve_plugin(body: ProfileCatalogSetup, home: Path, reviewed):
    from hermes_cli import plugins_activation, plugins_cmd, plugins_cmd_install
    from hermes_cli.config_effective import load_user_config_effective
    from hermes_cli.marketplace.dependencies import ReviewChanged, verify_dependency
    from hermes_cli.plugin_capabilities import (
        parse_declared_capabilities,
        plugin_capability_granted,
        record_consent,
    )
    from hermes_cli.plugins_admission import AdmissionRefused
    from hermes_cli.relay_plugin_cutover import LEGACY_RELAY_PLUGIN_KEYS

    require_writable(body.name)
    key, requested = _validated_approval(body, reviewed)
    if key in LEGACY_RELAY_PLUGIN_KEYS:
        raise HTTPException(409, detail="This plugin was removed.")
    tree = home / "plugins" / key
    resolved = plugins_cmd._resolved_user_plugin_dir(key)
    if resolved is None or resolved.resolve() != tree.resolve():
        raise ReviewChanged()
    if plugins_cmd_install._installed_revision_for_consent(tree, key) != body.installed_ref:
        raise ReviewChanged()
    try:
        manifest = plugins_cmd_install._read_manifest_for_install(tree)
        declared = parse_declared_capabilities(manifest.get("capabilities"), key)
        cfg = load_user_config_effective(fail_closed=True, backup=False)
        pending = [cap for cap in declared if not plugin_capability_granted(key, cap, cfg)]
        if set(pending) != set(requested):
            raise ReviewChanged()
        entry = plugins_cmd._find_plugin_entry(key)
        if entry is None:
            raise ReviewChanged()
        plugins_cmd._refuse_recalled_entry(entry)
        changed = False
        if reviewed.action == "review_enable":
            changed = plugins_cmd._activate_key(key, enable=True)
        record_consent(key, pending, declared)
    except (AdmissionRefused, plugins_cmd.PluginOperationError) as exc:
        raise HTTPException(409, detail="Could not approve this plugin.") from exc
    activation = plugins_activation.activate_plugin_now(key)
    if reviewed.action == "review_enable" and changed:
        plugins_cmd._toggle_plugin_toolset(key, enable=True)
    outcome = "restart_required" if activation.get("restart_required") else "done"
    return verify_dependency(reviewed, profile=body.name, outcome=outcome)


@router.post("/setup")
def check_agent_plugin(request: Request, body: ProfileCatalogSetup):
    from hermes_cli.marketplace.dependencies import prepare_dependency, verify_dependency

    validate_query(request)
    if body.phase != "approve" and (
        body.capabilities is not None or body.installed_ref is not None
    ):
        raise HTTPException(400, detail="Unexpected approval fields.")
    with market_errors(), _copy(body.id, body.name) as (home, version):
        reviewed = _review(body, home, version)
        if body.phase == "prepare":
            row = prepare_dependency(reviewed, profile=body.name)
        elif body.phase == "approve":
            row = _approve_plugin(body, home, reviewed)
        else:
            row = verify_dependency(reviewed, profile=body.name, outcome=body.outcome)
        return {"plugin": _with_capability_descriptions(row.to_dict())}


@router.post("/update")
def update_agent(request: Request, body: ProfileCatalogUpdate):
    validate_query(request)
    with market_errors(), _copy(body.id, body.name):
        require_writable(body.name)
        from hermes_cli.marketplace.updates import apply_market_update

        result = apply_market_update(
            body.id,
            body.name,
            expected_token=body.expected_token,
            keep_running=body.keep_running,
            accept_source=body.accept_source,
        )
        return {key: result[key] for key in ("name", "version", "warnings")}
