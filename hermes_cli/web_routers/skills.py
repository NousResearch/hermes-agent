"""Skills dashboard routes.

Two routers because global route order matters: ``hub_router`` (skills-hub
install/search/scan) was registered before the profiles router include in
web_server, the plain skills CRUD ``router`` after it — each is mounted at its
original registration point.  Shared helpers are reached via the late-binding
seam so ``monkeypatch.setattr(<owning module>, ...)`` keeps working.
"""

import asyncio
import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool

from hermes_cli.web_read_coalescing import coalesced_read

from hermes_cli.web_deps import late
from hermes_cli.web_server_profiles import _hub_action_name, _installed_hub_identifiers
from hermes_cli.web_models import (
    SkillContentUpdate, SkillCreate, SkillInstallRequest, SkillLock, SkillToggle,
    SkillUninstallRequest, SkillUpdateOneRequest, SkillsUpdateRequest)
from hermes_cli.web_routers._common import (
    config_scoped_to_thread, config_write_scope, http_failure, log as _log,
    require, scoped_to_thread, spawn_profile_action)

from hermes_cli.web_routers.save_gate import SAVE_GATE
from hermes_cli.skill_catalog.http import CatalogRoute, missing_extension
from utils.files import read_regular_text

hub_router = APIRouter(route_class=CatalogRoute)
hub_router.add_api_route('/api/skills/hub/review', missing_extension, methods=['POST'])
hub_router.add_api_route('/api/skills/hub/confirm', missing_extension, methods=['POST'])
router = APIRouter(route_class=CatalogRoute)

_config_profile_scope = late("_config_profile_scope", "hermes_cli.web_server_profiles")
load_config = late("load_config", "hermes_cli.config")
# Labels per searched hub source id (matches `hermes skills search` provenance); keep in
# sync with create_source_router()'s source list.
_SKILL_HUB_SOURCE_LABELS = {
    "official": "Official catalog",
    "hermes-index": "Hermes Index",
    "well-known": "Well-Known",
    "url": "Direct URL",
    "github": "GitHub",
    "lobehub": "LobeHub",
    "browse-sh": "browse.sh",
}


def _hub_sources(profile: Optional[str]):
    """Source router built under ``profile``'s config scope."""
    from tools.skills_hub_search import create_source_router

    with _config_profile_scope(profile):
        return create_source_router()


def _resolve_hub_skill(ident: str, profile: Optional[str]):
    """``(meta, bundle, source)`` for a hub identifier, resolved under ``profile``'s scope."""
    from hermes_cli.skills_hub import _resolve_source_meta_and_bundle
    from tools.skills_hub_search import create_source_router, lookup_sources

    with _config_profile_scope(profile):
        sources = lookup_sources(create_source_router(), ident)
        return _resolve_source_meta_and_bundle(ident, sources)


def _flag(obj, attr: str) -> bool:
    """``bool(getattr(obj, attr, False))``; a raising property reads as False."""
    try:
        return bool(getattr(obj, attr, False))
    except Exception:
        return False


def _skill_meta_to_payload(m) -> dict:
    return {
        "name": m.name, "description": m.description, "source": m.source,
        "identifier": m.identifier, "trust_level": m.trust_level, "repo": m.repo,
        "tags": list(m.tags or [])}


def _clear_skills_prompt_cache() -> None:
    """Best-effort: invalidate the skills system-prompt snapshot after a write.

    Mirrors what ``skill_manage`` does so a dashboard-authored skill is picked
    up by the next session without a manual cache reset.
    """
    try:
        from agent.prompt_builder import clear_skills_system_prompt_cache
        clear_skills_system_prompt_cache(clear_snapshot=True)
    except Exception:
        pass


@hub_router.post("/api/skills/hub/install")
async def install_skill_hub(body: SkillInstallRequest, profile: Optional[str] = None):
    identifier = require(body.identifier, "identifier is required")
    target_profile = body.profile or profile
    _invalidate_skills_hub_caches()
    return spawn_profile_action(
        target_profile, ["skills", "install", identifier, "--yes"],
        _hub_action_name("install", identifier, target_profile), log_msg="Failed to spawn skills install",
        prefix="Failed to install skill")


@hub_router.post("/api/skills/hub/uninstall")
async def uninstall_skill_hub(body: SkillUninstallRequest, profile: Optional[str] = None):
    name = require(body.name, "name is required")
    target_profile = body.profile or profile
    _invalidate_skills_hub_caches()
    return spawn_profile_action(
        target_profile, ["skills", "uninstall", name, "--yes"],
        _hub_action_name("uninstall", name, target_profile), log_msg="Failed to spawn skills uninstall",
        prefix="Failed to uninstall skill")


@hub_router.post("/api/skills/hub/update")
async def update_skills_hub(
    body: Optional[SkillsUpdateRequest] = None, profile: Optional[str] = None):
    _invalidate_skills_hub_caches()
    return spawn_profile_action(
        (body.profile if body else None) or profile, ["skills", "update"], "skills-update",
        log_msg="Failed to spawn skills update", prefix="Failed to update skills")


@hub_router.post("/api/skills/hub/update-one")
async def update_one_skill_hub(body: SkillUpdateOneRequest, profile: Optional[str] = None):
    """Update exactly the hub skill recorded under ``body.name``. A route of its own: a Hermes without
    it refuses the call, where the bulk route would ignore the name and update every skill."""
    from tools.skills_hub_models import _validate_skill_name

    target_profile = body.profile or profile
    try:
        name = _validate_skill_name(body.name)
    except ValueError:
        raise HTTPException(status_code=400, detail="invalid skill name") from None
    if name.startswith("-") or len(name) > 128 or any(ord(ch) < 32 for ch in name):
        raise HTTPException(status_code=400, detail="invalid skill name")
    return spawn_profile_action(
        target_profile, ["skills", "update", "--", name], _hub_action_name("update", name, target_profile),
        log_msg="Failed to spawn skills update", prefix="Failed to update skill")


def _check_hub_updates(profile: Optional[str]):
    from tools.skills_hub_install import check_for_skill_updates

    with _config_profile_scope(profile):
        rows = check_for_skill_updates()
        return {"updates": [
            {k: row.get(k, "") for k in ("name", "identifier", "source")}
            for row in rows if row.get("status") == "update_available"]}


_check_hub_updates = coalesced_read(
    _check_hub_updates, thread_runner=lambda func: run_in_threadpool(func))


@hub_router.get("/api/skills/hub/updates")
async def list_skill_hub_updates(profile: Optional[str] = None, request: Request = None):
    if request is not None:
        from hermes_constants import get_hermes_home
        from hermes_cli.web_routers.sessions import _conditional_response_from_encoded, _encode_conditional_list
        cache_key = f"{get_hermes_home()}::{(profile or '').strip()}"
        now = time.monotonic()
        with _SKILLS_HUB_CACHE_LOCK:
            hit = _SKILLS_UPDATES_CACHE.get(cache_key)
        if hit is not None and (now - hit[0]) < _SKILLS_HUB_CACHE_TTL_SECONDS:
            return _conditional_response_from_encoded(request, hit[1], hit[2])
    with http_failure("skills hub update check failed", 502, "Update check failed"):
        payload = await _check_hub_updates(profile)
    if request is None:
        return payload
    body, etag = _encode_conditional_list(payload)
    with _SKILLS_HUB_CACHE_LOCK:
        _SKILLS_UPDATES_CACHE[cache_key] = (time.monotonic(), body, etag)
    return _conditional_response_from_encoded(request, body, etag)


_SKILLS_HUB_CACHE_LOCK = threading.Lock()
_SKILLS_OFFICIAL_CACHE: dict[str, tuple[float, bytes, str]] = {}
_SKILLS_SOURCES_CACHE: dict[str, tuple[float, bytes, str]] = {}
_SKILLS_UPDATES_CACHE: dict[str, tuple[float, bytes, str]] = {}
_SKILLS_LIST_CACHE: dict[tuple[str, str], tuple[Any, float, bytes, str]] = {}
_SKILLS_LIST_CACHE_TTL_S = 5.0
_SKILLS_LIST_CACHE_MAX = 16
_SKILLS_HUB_CACHE_TTL_SECONDS = 15.0
_DEFAULT_INSTALLED_HUB_IDENTIFIERS = _installed_hub_identifiers


def _invalidate_skills_hub_caches() -> None:
    with _SKILLS_HUB_CACHE_LOCK:
        _SKILLS_OFFICIAL_CACHE.clear()
        _SKILLS_SOURCES_CACHE.clear()
        _SKILLS_UPDATES_CACHE.clear()
        _SKILLS_LIST_CACHE.clear()


def _skills_path_sig(path: str) -> Optional[tuple[int, int]]:
    try:
        st = os.stat(path)
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _skills_list_fingerprint(home_str: str) -> tuple[Any, ...]:
    skills_dir = os.path.join(home_str, "skills")
    return (
        home_str,
        _skills_path_sig(os.path.join(home_str, "config.yaml")),
        _skills_path_sig(skills_dir),
        _skills_path_sig(os.path.join(skills_dir, ".usage.json")),
        _skills_path_sig(os.path.join(skills_dir, ".bundled_manifest")),
        _skills_path_sig(os.path.join(skills_dir, ".hub", "lock.json")),
        id(load_config._resolve() if hasattr(load_config, "_resolve") else load_config),
    )


@hub_router.get("/api/skills/hub/official")
async def list_official_skills(request: Request, profile: Optional[str] = None):
    """The ENTIRE optional-skills catalog (local scan), marked installed for ``profile``."""
    use_cache = _installed_hub_identifiers is _DEFAULT_INSTALLED_HUB_IDENTIFIERS
    cache_key = profile or ""
    inm = request.headers.get("if-none-match", "")
    if use_cache:
        now = time.monotonic()
        with _SKILLS_HUB_CACHE_LOCK:
            hit = _SKILLS_OFFICIAL_CACHE.get(cache_key)
            if hit is not None and (now - hit[0]) < _SKILLS_HUB_CACHE_TTL_SECONDS:
                if inm and inm.strip() == hit[2]:
                    return Response(status_code=304, headers={"ETag": hit[2]})
                return Response(content=hit[1], media_type="application/json", headers={"ETag": hit[2]})

    def _run():
        from tools.skills_hub_official import OptionalSkillSource

        installed = _installed_hub_identifiers(profile)
        out = []
        for m in OptionalSkillSource().list_local():
            payload = _skill_meta_to_payload(m)
            ident = payload.get("identifier") or ""
            # identifier format: official/<category>/<skill> — surface the
            # category for row subtitles.
            rel = ident.split("/", 1)[-1] if "/" in ident else ident
            payload["category"] = rel.split("/", 1)[0] if "/" in rel else "general"
            payload["installed"] = ident in installed
            out.append(payload)
        raw = json.dumps({"skills": out}, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        etag = f'W/"{hashlib.sha1(raw, usedforsecurity=False).hexdigest()[:16]}"'
        return raw, etag

    with http_failure("official skills catalog listing failed", 502, "Official catalog failed"):
        raw, etag = await asyncio.to_thread(_run)
        if use_cache:
            with _SKILLS_HUB_CACHE_LOCK:
                _SKILLS_OFFICIAL_CACHE[cache_key] = (time.monotonic(), raw, etag)
        if inm and inm.strip() == etag:
            return Response(status_code=304, headers={"ETag": etag})
        return Response(content=raw, media_type="application/json", headers={"ETag": etag})


@hub_router.get("/api/skills/hub/sources")
async def list_skills_hub_sources(request: Request, profile: Optional[str] = None):
    """Configured skill-hub sources + installed-skill provenance (scoped to
    ``profile``), so the Browse-hub tab has something before a search runs."""
    use_cache = _installed_hub_identifiers is _DEFAULT_INSTALLED_HUB_IDENTIFIERS
    cache_key = profile or ""
    inm = request.headers.get("if-none-match", "")
    if use_cache:
        now = time.monotonic()
        with _SKILLS_HUB_CACHE_LOCK:
            hit = _SKILLS_SOURCES_CACHE.get(cache_key)
            if hit is not None and (now - hit[0]) < _SKILLS_HUB_CACHE_TTL_SECONDS:
                if inm and inm.strip() == hit[2]:
                    return Response(status_code=304, headers={"ETag": hit[2]})
                return Response(content=hit[1], media_type="application/json", headers={"ETag": hit[2]})

    def _run():
        from tools.skills_hub_search import API_SOURCE_IDS, searched_sources

        sources = searched_sources(_hub_sources(profile))
        out = []
        index_available = False
        featured = []
        for src in sources:
            sid = src.source_id()
            entry = {"id": sid, "label": _SKILL_HUB_SOURCE_LABELS.get(sid, sid)}
            # GitHub exposes a rate-limit flag; the index an availability flag.
            if sid == "github":
                entry["rate_limited"] = _flag(src, "is_rate_limited")
            if sid == "hermes-index":
                index_available = _flag(src, "is_available")
                entry["available"] = index_available
                # Empty-query search on the index returns featured/popular skills.
                if index_available:
                    try:
                        featured = [
                            _skill_meta_to_payload(m) for m in src.search("", limit=12)]
                    except Exception:
                        featured = []
            out.append(entry)
        # Which sources are worth searching individually: an available index already
        # covers API_SOURCE_IDS (~70 GitHub calls per keystroke saved).
        for entry in out:
            entry["searchable"] = not (index_available and entry["id"] in API_SOURCE_IDS)
        payload = {
            "sources": out, "index_available": index_available, "featured": featured,
            "installed": _installed_hub_identifiers(profile)}
        raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        etag = f'W/"{hashlib.sha1(raw, usedforsecurity=False).hexdigest()[:16]}"'
        return raw, etag

    with http_failure("skills hub sources listing failed", 502, "Hub sources failed"):
        raw, etag = await asyncio.to_thread(_run)
        if use_cache:
            with _SKILLS_HUB_CACHE_LOCK:
                _SKILLS_SOURCES_CACHE[cache_key] = (time.monotonic(), raw, etag)
        if inm and inm.strip() == etag:
            return Response(status_code=304, headers={"ETag": etag})
        return Response(content=raw, media_type="application/json", headers={"ETag": etag})


@hub_router.get("/api/skills/hub/search")
async def search_skills_hub(
    q: str = "", source: str = "all", limit: int = 20, profile: Optional[str] = None):
    """Search the skill hub across all configured sources (network-bound); 400 for a registry
    Hermes does not search."""
    from tools.skills_hub_search import unsearched_source_notice

    if notice := unsearched_source_notice(source or "all"):
        raise HTTPException(status_code=400, detail=notice)
    query = (q or "").strip()
    if not query:
        return {"results": [], "source_counts": {}, "timed_out": [], "installed": {}}

    def _run():
        from tools.skills_hub_search import parallel_search_sources

        sources = _hub_sources(profile)
        capped = min(max(limit, 1), 50)
        all_results, source_counts, timed_out = parallel_search_sources(
            sources, query=query, source_filter=source or "all", overall_timeout=30)

        # Dedupe by identifier, preferring higher trust (mirrors unified_search).
        _rank = {"builtin": 2, "trusted": 1, "community": 0}
        seen = {}
        for r in all_results:
            prev = seen.get(r.identifier)
            if prev is None or _rank.get(r.trust_level, 0) > _rank.get(prev.trust_level, 0):
                seen[r.identifier] = r
        deduped = list(seen.values())[:capped]

        return {
            "results": [_skill_meta_to_payload(m) for m in deduped], "source_counts": source_counts,
            "timed_out": timed_out, "installed": _installed_hub_identifiers(profile)}

    with http_failure("skills hub search failed", 502, "Hub search failed"):
        return await asyncio.to_thread(_run)


def _resolve_unrevoked_skill(ident: str, profile: Optional[str]):
    """:func:`_resolve_hub_skill`, raising ``SkillRevoked`` for a skill an install would refuse as revoked."""
    from tools.skill_revocation import refuse_resolved

    with _config_profile_scope(profile):
        refuse_resolved(ident)
        resolved = _resolve_hub_skill(ident, profile)
        refuse_resolved(ident, resolved[0], resolved[1])
    return resolved


async def _hub_lookup(fn, ident: str, log_msg: str, prefix: str):
    """Run ``fn`` off-loop; a revoked skill -> 409 with the reason, any other failure -> 502
    ``"<prefix>: <exc>"``, None -> 404."""
    from tools.skill_revocation import SkillRevoked

    with http_failure(log_msg, 502, prefix):
        try:
            result = await asyncio.to_thread(fn)
        except SkillRevoked as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
    if result is None:
        raise HTTPException(status_code=404, detail=f"Skill not found: {ident}")
    return result


@hub_router.get("/api/skills/hub/preview")
async def preview_skill_hub(identifier: str = "", profile: Optional[str] = None):
    """A hub skill's SKILL.md + file manifest WITHOUT installing it; scoped to
    ``profile`` so different hub taps resolve against THAT source router."""
    ident = require(identifier, "identifier is required")

    def _run():
        meta, bundle, _src = _resolve_unrevoked_skill(ident, profile)
        if not bundle and not meta:
            return None

        files = {}
        skill_md = ""
        if bundle:
            for rel, content in (bundle.files or {}).items():
                if isinstance(content, bytes):
                    # Some sources store every file as bytes; decode text so
                    # SKILL.md renders, placeholder only for genuinely-binary data.
                    try:
                        files[rel] = content.decode("utf-8")
                    except UnicodeDecodeError:
                        files[rel] = "(binary file)"
                else:
                    files[rel] = content
            skill_md = files.get("SKILL.md", "") or ""

        m = meta or bundle
        return {
            "name": getattr(m, "name", ident), "description": getattr(m, "description", "") or "",
            "source": getattr(m, "source", "") or "",
            "identifier": getattr(m, "identifier", ident) or ident,
            "trust_level": getattr(m, "trust_level", "community") or "community",
            "repo": getattr(m, "repo", None), "tags": list(getattr(m, "tags", None) or []),
            "skill_md": skill_md, "files": sorted(files.keys())}

    return await _hub_lookup(_run, ident, "skills hub preview failed", "Hub preview failed")


@hub_router.get("/api/skills/hub/scan")
async def scan_skill_hub(identifier: str = "", profile: Optional[str] = None):
    """Install-time security scan of a hub skill WITHOUT installing it (the CLI's
    ``scan_skill`` / ``should_allow_install`` pipeline on a quarantined bundle);
    scoped to ``profile`` so the bundle resolves where an install would."""
    ident = require(identifier, "identifier is required")

    def _run():
        from tools.skills_hub_install import discard_quarantine, quarantine_bundle
        from tools.skills_guard import scan_skill, should_allow_install

        from hermes_cli.skills_hub import _scan_source_for_install

        # Config scope, not _profile_scope: quarantine + scan resolve through get_hermes_home(),
        # and holding _SKILLS_PROFILE_LOCK across the fetch would stall every dashboard request.
        with _config_profile_scope(profile):
            meta, bundle, matched_source = _resolve_unrevoked_skill(ident, profile)
            if not bundle:
                return None

            scan_source, scan_trust = _scan_source_for_install(bundle, meta, ident, matched_source)

            tier1 = None
            q_path = quarantine_bundle(bundle)
            try:
                result = scan_skill(q_path, source=scan_source, trust_level=scan_trust)
                # Advisory SkillEvaluator Tier 1 second opinion: optional binary,
                # never blocks, errors degrade to no data (same as the CLI installer).
                try:
                    from tools.skillevaluator_scan import run_tier1_scan, tier1_advisory_enabled
                    if tier1_advisory_enabled():
                        t1 = run_tier1_scan(q_path)
                        if t1.available:
                            tier1 = {
                                "passed": t1.passed,
                                "incomplete_checks": t1.incomplete_checks,
                                "findings": [
                                    {
                                        "check": f.check, "validator": f.validator,
                                        "severity": f.severity, "message": f.message,
                                        "file": f.file, "line": f.line,
                                        "secrets_class": f.is_secrets_class}
                                    for f in t1.findings]}
                except Exception:
                    _log.debug("Tier 1 advisory scan skipped", exc_info=True)
            finally:
                discard_quarantine(q_path)

        # `allowed` may be None ("ask") for agent-created/dangerous gates.
        allowed, reason = should_allow_install(result, force=False)
        findings = [
            {
                "severity": f.severity, "category": f.category, "file": f.file,
                "line": f.line, "description": f.description}
            for f in result.findings]
        counts = {sev: 0 for sev in ("critical", "high", "medium", "low")}
        for f in result.findings:
            if f.severity in counts:
                counts[f.severity] += 1

        return {
            "name": result.skill_name,
            "identifier": ident,
            "source": result.source,
            "trust_level": result.trust_level,
            "verdict": result.verdict,
            "summary": result.summary,
            "policy": "allow" if allowed is True else "ask" if allowed is None else "block",
            "policy_reason": reason,
            "findings": findings,
            "severity_counts": counts,
            "tier1": tier1,  # None when the optional scanner isn't installed/enabled
        }

    return await _hub_lookup(_run, ident, "skills hub scan failed", "Hub scan failed")


@router.get("/api/skills")
async def get_skills(profile: Optional[str] = None, request: Request = None):
    from hermes_cli.skills_config import get_disabled_skills
    from tools.skill_usage import (
        _external_skill_names, _read_bundled_names, _read_hub_installed_names, activity_count, load_usage,
        locked_skill_names)

    if request is not None:
        from hermes_constants import get_hermes_home
        from hermes_cli.web_routers.sessions import _conditional_response_from_encoded, _encode_conditional_list
        cache_key = (str(get_hermes_home()), (profile or "").strip())
        now = time.monotonic()
        with _SKILLS_HUB_CACHE_LOCK:
            cached = _SKILLS_LIST_CACHE.get(cache_key)
        if cached is not None and (now - cached[1]) < _SKILLS_LIST_CACHE_TTL_S:
            cached_fp, _ts, body, etag = cached
            if _skills_list_fingerprint(cached_fp[0]) == cached_fp:
                return _conditional_response_from_encoded(request, body, etag)

    def _run():
        from hermes_constants import get_hermes_home
        with _config_profile_scope(profile), SAVE_GATE.read():
            scoped_home = str(get_hermes_home())
            fp = _skills_list_fingerprint(scoped_home) if request is not None else None
            config = load_config()
            disabled = get_disabled_skills(config)
            catalog = _catalog_entries()
            usage = load_usage()
            bundled_names = _read_bundled_names()
            hub_names = _read_hub_installed_names()
            external_names = _external_skill_names() - bundled_names - hub_names
            locked_dirs = set(locked_skill_names())
            hub_keys = _hub_lock_keys()
        skills = []
        for entry in catalog:
            name = entry["load_name"]
            skill_dir = entry["path"].parent
            revoked = entry.get("revoked") or ""
            hub_name = hub_keys.get(_folder_key(skill_dir))
            row = {
                "name": name,
                "description": revoked or entry["description"],
                "category": entry["category"],
                "path": str(skill_dir),
                "hub_name": hub_name,
                "locked": skill_dir.name in locked_dirs,
                "enabled": name not in disabled and not revoked,
                "usage": activity_count(usage.get(name, {})),
                "provenance": (
                    "hub" if hub_name or name in hub_names
                    else "bundled" if name in bundled_names
                    else "external" if name in external_names
                    else "agent"),
            }
            if revoked:
                row["revoked"] = revoked
            skills.append(row)
        from hermes_cli.skill_catalog.http import _lookup
        from hermes_cli.skill_catalog.installed import extend_installed_rows
        # A managed row first runs the hub routes' scoped plugin lookup, so a cold process loads its
        # consented providers.
        with _config_profile_scope(profile):
            return extend_installed_rows(skills, discover=lambda: _lookup(profile)), fp

    skills, fp = await run_in_threadpool(_run)
    if request is None:
        return skills
    body, etag = _encode_conditional_list(skills)
    with _SKILLS_HUB_CACHE_LOCK:
        if len(_SKILLS_LIST_CACHE) >= _SKILLS_LIST_CACHE_MAX:
            _SKILLS_LIST_CACHE.clear()
        _SKILLS_LIST_CACHE[cache_key] = (fp, time.monotonic(), body, etag)
    return _conditional_response_from_encoded(request, body, etag)


def _folder_key(skill_dir: Path) -> object:
    """Identity of *skill_dir* on disk: ``(st_dev, st_ino)`` when available, else its realpath."""
    try:
        st = os.stat(skill_dir)
        if st.st_ino:
            return (st.st_dev, st.st_ino)
    except OSError:
        pass
    return os.path.normcase(os.path.realpath(skill_dir))


def _hub_lock_keys() -> dict[object, str]:
    """Folder identity -> the name ``.hub/lock.json`` records that install under. The declared name may
    differ from it, and update and uninstall only know the recorded one."""
    from tools.skills_hub import HubLockFile
    from tools.skills_hub_install import _resolve_lock_install_path

    keys: dict[object, str] = {}
    for name, entry in HubLockFile().load()["installed"].items():
        try:
            folder = _resolve_lock_install_path(entry["install_path"], name)
        except (AttributeError, KeyError, TypeError, ValueError, OSError, RuntimeError):
            continue  # a damaged entry: nothing may act on it
        if folder.is_dir():
            keys[_folder_key(folder)] = name
    return keys


def _catalog_entries() -> list[dict]:
    from tools.skills_tool import _skill_catalog

    seen: set[object] = set()
    entries: list[dict] = []
    for entry in _skill_catalog(skip_disabled=True, include_hidden_revoked=True):
        if not entry.get("load_name"):
            continue
        key = (entry["load_name"], _folder_key(entry["path"].parent))
        if key in seen:
            continue
        seen.add(key)
        entries.append(entry)
    return entries


def _find_catalog_entry(path: str, *, allow_project: bool = False) -> Optional[dict]:
    from agent.skill_utils import TIER_PROJECT

    for entry in _catalog_entries():
        if (allow_project or entry.get("tier") != TIER_PROJECT) and str(entry["path"].parent) == path:
            return entry
    return None


def _managed_skill_dir(skill_dir: Path) -> Optional[Path]:
    """Return the managed skill folder matching a project-tier *skill_dir* by real identity, or None."""
    from agent.skill_utils import get_all_skills_dirs
    from tools.skill_manager_tool import _iter_skill_dirs

    target_key = _folder_key(skill_dir)
    for root in get_all_skills_dirs():
        if not root.exists():
            continue
        for candidate in _iter_skill_dirs(root):
            if _folder_key(candidate) == target_key:
                return candidate
    return None


def _skill_match_names(entry: dict, local_root: Optional[Path]) -> set[str]:
    skill_dir = entry["path"].parent
    names = {entry["load_name"], skill_dir.name}
    if rel := entry.get("relative_path"):
        names.add(rel)
    if declared := entry.get("name"):
        names.add(str(declared))
    if local_root is not None:
        try:
            resolved = skill_dir.resolve()
            if resolved.is_relative_to(local_root):
                names.add(resolved.relative_to(local_root).as_posix())
        except OSError:
            pass
    return names


def _reject_ambiguous_skill(name: str) -> None:
    local_root: Optional[Path] = None
    if "/" in name or "\\" in name:
        from tools.skill_manager_tool import _skills_dir

        try:
            local_root = _skills_dir().resolve()
        except OSError:
            local_root = _skills_dir()
    folders = {
        _folder_key(entry["path"].parent)
        for entry in _catalog_entries()
        if name in _skill_match_names(entry, local_root)
    }
    if len(folders) > 1:
        raise HTTPException(
            status_code=409,
            detail=f"Multiple skills share the name '{name}'; specify 'path' to select one.")


def _resolve_managed_skill(name: str, path: Optional[str]):
    """Resolve the skill folder for read, edit, or lock requests.

    When *path* is given (the ``path`` returned by ``GET /api/skills``), match that exact
    catalog entry outside trusted project dirs — or resolve a project-tier symlink back to its
    matching managed folder — so a revoked skill sharing a declared name cannot intercept edits
    meant for another folder and project-only or out-of-root paths stay non-editable. Without
    *path*, refuse ties across any name form ``_find_skill`` accepts with 409 before delegating.
    """
    from agent.skill_utils import TIER_PROJECT
    from tools.skill_manager_tool import _find_skill

    if path is not None:
        entry = _find_catalog_entry(path, allow_project=True)
        if entry is None:
            return None
        skill_dir = entry["path"].parent
        return _managed_skill_dir(skill_dir) if entry.get("tier") == TIER_PROJECT else skill_dir
    _reject_ambiguous_skill(name)
    found = _find_skill(name)
    return found["path"] if found else None


@router.put("/api/skills/lock")
async def lock_skill(body: SkillLock, profile: Optional[str] = None):
    """Lock/unlock a skill against AGENT edits (same record as ``hermes curator lock``).
    The user's own edits (this dashboard's editor, their editor) stay allowed."""
    from tools import skill_usage

    def _run():
        with config_write_scope(body.profile or profile):
            skill_dir = _resolve_managed_skill(body.name, body.path)
            if skill_dir is None:
                raise HTTPException(status_code=404, detail=f"Skill '{body.name}' not found.")
            key = skill_dir.name
            if not skill_usage.set_locked(key, body.locked):
                verb = "lock" if body.locked else "unlock"
                raise HTTPException(
                    status_code=500,
                    detail=f"Could not {verb} '{key}': skills/.usage.json is damaged or not writable.")
        return {"ok": True, "name": body.name, "locked": body.locked}

    result = await asyncio.to_thread(_run)
    _invalidate_skills_hub_caches()
    return result


@router.put("/api/skills/toggle")
async def toggle_skill(body: SkillToggle, profile: Optional[str] = None):
    from hermes_cli.skills_config import get_disabled_skills, save_disabled_skills

    def _run():
        with config_write_scope(body.profile or profile):
            target_name = body.name
            if body.path is not None:
                entry = _find_catalog_entry(body.path, allow_project=True)
                if entry is None:
                    raise HTTPException(status_code=404, detail=f"Skill '{body.name}' not found.")
                if entry.get("revoked"):
                    if body.enabled:
                        raise HTTPException(status_code=409, detail=entry["revoked"])
                    return {"ok": True, "name": body.name, "enabled": False}
                target_name = entry["load_name"]
            else:
                named = [e.get("revoked", "") for e in _catalog_entries() if e["load_name"] == body.name]
                if body.enabled and named and all(named):  # not when a skill that is not revoked shares the name
                    raise HTTPException(status_code=409, detail=named[0])
            config = load_config()
            disabled = get_disabled_skills(config)
            if body.enabled:
                disabled.discard(target_name)
            else:
                disabled.add(target_name)
            save_disabled_skills(config, disabled)
        return {"ok": True, "name": body.name, "enabled": body.enabled}

    result = await asyncio.to_thread(_run)
    _invalidate_skills_hub_caches()
    return result


@router.get("/api/skills/content")
async def get_skill_content(name: str, profile: Optional[str] = None, path: Optional[str] = None):
    """Raw SKILL.md text for the dashboard editor."""
    def _read():
        with SAVE_GATE.read():  # not an edit (a rename included) its security scan is about to undo
            skill_dir = _resolve_managed_skill(name, path)
            if skill_dir is None:
                raise HTTPException(status_code=404, detail=f"Skill '{name}' not found.")
            skill_md = skill_dir / "SKILL.md"
            if not skill_md.exists():
                raise HTTPException(status_code=404, detail=f"Skill '{name}' has no SKILL.md.")
            try:
                content = read_regular_text(skill_md)
            except OSError as exc:
                raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {"name": name, "content": content, "path": str(skill_md)}

    return await config_scoped_to_thread(profile, _read)


@router.post("/api/skills")
async def create_skill(body: SkillCreate, profile: Optional[str] = None):
    """Create a skill via the agent's ``skill_manage`` write path, minus the
    write-approval gate — an authenticated dashboard write IS the user.
    Profile from the body or ``?profile=``, like the rest of ``/api/skills``."""
    from tools.skill_manager_tool import _create_skill

    def _create():
        with SAVE_GATE.save():  # the write, its security scan and the undo of a blocked one
            return _create_skill(body.name, body.content, body.category or None)

    result = await scoped_to_thread(body.profile or profile, _create)
    if not result.get("success"):
        raise HTTPException(status_code=400, detail=result.get("error", "Failed to create skill."))
    _clear_skills_prompt_cache()
    _invalidate_skills_hub_caches()
    return result


@router.put("/api/skills/content")
async def update_skill_content(body: SkillContentUpdate, profile: Optional[str] = None):
    """Replace the SKILL.md of an existing skill (full rewrite) from the editor."""
    from tools.skill_manager_tool import _edit_skill

    def _write():
        if body.path is not None:
            target = _resolve_managed_skill(body.name, body.path)
            if target is None:
                raise HTTPException(status_code=404, detail=f"Skill '{body.name}' not found.")
        else:
            _reject_ambiguous_skill(body.name)
            target = None
        with SAVE_GATE.save():  # the write, its security scan and the undo of a blocked one
            return _edit_skill(body.name, body.content, skill_dir=target)

    result = await scoped_to_thread(body.profile or profile, _write)
    if not result.get("success"):
        err = result.get("error", "Failed to update skill.")
        status = 404 if "not found" in str(err).lower() else 400
        raise HTTPException(status_code=status, detail=err)
    _clear_skills_prompt_cache()
    _invalidate_skills_hub_caches()
    return result
