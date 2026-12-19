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
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool

from hermes_cli.web_read_coalescing import coalesced_read

from hermes_cli.web_deps import late
from hermes_cli.web_server_profiles import _hub_action_name, _installed_hub_identifiers
from hermes_cli.web_models import (
    SkillContentUpdate, SkillCreate, SkillInstallRequest, SkillLock, SkillToggle,
    SkillUninstallRequest, SkillsUpdateRequest)
from hermes_cli.web_routers._common import (
    _profile_scope, config_write_scope, http_failure, log as _log,
    require, scoped_to_thread, spawn_profile_action)

hub_router = APIRouter()
router = APIRouter()

_config_profile_scope = late("_config_profile_scope", "hermes_cli.web_server_profiles")
load_config = late("load_config", "hermes_cli.config")
# Labels per hub source id (matches `hermes skills search` provenance); keep in
# sync with create_source_router()'s source list.
_SKILL_HUB_SOURCE_LABELS = {
    "official": "Official catalog",
    "hermes-index": "Hermes Index",
    "skills-sh": "skills.sh",
    "well-known": "Well-Known",
    "url": "Direct URL",
    "github": "GitHub",
    "clawhub": "ClawHub",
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
    from tools.skills_hub_search import create_source_router

    with _config_profile_scope(profile):
        sources = create_source_router()
        return _resolve_source_meta_and_bundle(ident, sources)


# Sources subsumed by an available hermes-index (progressive per-source fan-out
# skips them: ~70 GitHub calls per keystroke saved). Keep in sync with
# parallel_search_sources' _api_source_ids.
_API_SOURCE_IDS = frozenset({"github", "skills-sh", "clawhub", "lobehub", "well-known"})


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
        id(load_config._resolve()),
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
        sources = _hub_sources(profile)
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
        # Which sources are worth searching individually (see _API_SOURCE_IDS).
        for entry in out:
            entry["searchable"] = not (index_available and entry["id"] in _API_SOURCE_IDS)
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
    """Search the skill hub across all configured sources (network-bound)."""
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


async def _hub_lookup(fn, ident: str, log_msg: str, prefix: str):
    """Run ``fn`` off-loop; any failure -> 502 ``"<prefix>: <exc>"``, None -> 404."""
    with http_failure(log_msg, 502, prefix):
        result = await asyncio.to_thread(fn)
    if result is None:
        raise HTTPException(status_code=404, detail=f"Skill not found: {ident}")
    return result


@hub_router.get("/api/skills/hub/preview")
async def preview_skill_hub(identifier: str = "", profile: Optional[str] = None):
    """A hub skill's SKILL.md + file manifest WITHOUT installing it; scoped to
    ``profile`` so different hub taps resolve against THAT source router."""
    ident = require(identifier, "identifier is required")

    def _run():
        meta, bundle, _src = _resolve_hub_skill(ident, profile)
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
            meta, bundle, matched_source = _resolve_hub_skill(ident, profile)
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
    from tools.skills_tool import find_all_skills
    from hermes_cli.skills_config import get_disabled_skills
    from tools.skill_usage import (
        _external_skill_names, _read_bundled_names, _read_hub_installed_names, activity_count, load_usage)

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
        with _profile_scope(profile):
            scoped_home = str(get_hermes_home())
            fp = _skills_list_fingerprint(scoped_home) if request is not None else None
            config = load_config()
            disabled = get_disabled_skills(config)
            skills = find_all_skills(skip_disabled=True)
            usage = load_usage()
            # Set-based provenance (same classification as skill_usage.provenance,
            # without a per-skill manifest read): hub > bundled > external > agent.
            # "external" is mounted from skills.external_dirs and absent locally —
            # externally authored, NOT learned. "agent" covers agent-authored AND
            # local hand-made skills — the ones the user may edit/delete from the
            # UI; external skills keep their in-place foreground edit rights
            # regardless of label (commit 8c8fc6c1ec).
            bundled_names = _read_bundled_names()
            hub_names = _read_hub_installed_names()
            external_names = _external_skill_names() - bundled_names - hub_names
            locked_dirs, dir_by_name = _locked_index()
        for s in skills:
            s["locked"] = dir_by_name.get(s["name"], s["name"]) in locked_dirs
            s["enabled"] = s["name"] not in disabled
            s["usage"] = activity_count(usage.get(s["name"], {}))
            s["provenance"] = (
                "hub" if s["name"] in hub_names
                else "bundled" if s["name"] in bundled_names
                else "external" if s["name"] in external_names
                else "agent")
        return skills, fp

    skills, fp = await asyncio.to_thread(_run)
    if request is None:
        return skills
    body, etag = _encode_conditional_list(skills)
    with _SKILLS_HUB_CACHE_LOCK:
        if len(_SKILLS_LIST_CACHE) >= _SKILLS_LIST_CACHE_MAX:
            _SKILLS_LIST_CACHE.clear()
        _SKILLS_LIST_CACHE[cache_key] = (fp, time.monotonic(), body, etag)
    return _conditional_response_from_encoded(request, body, etag)


def _locked_index() -> tuple[set, dict]:
    """(locked directory names, load name -> directory name) for the ``locked`` row flag.
    Locks are keyed by the skill's DIRECTORY (what the write guards resolve to) while rows
    carry the load name. A corrupt sidecar reads as unlocked here (``locked_skill_names`` is
    best-effort); the write guards decide enforcement."""
    from tools.skill_usage import locked_skill_names
    locked = set(locked_skill_names())
    if not locked:
        return set(), {}
    from tools.skills_tool import _skill_catalog
    return locked, {e["load_name"]: e["path"].parent.name
                    for e in _skill_catalog(skip_disabled=True) if e.get("load_name")}


@router.put("/api/skills/lock")
async def lock_skill(body: SkillLock, profile: Optional[str] = None):
    """Lock/unlock a skill against AGENT edits (same record as ``hermes curator lock``).
    The user's own edits (this dashboard's editor, their editor) stay allowed."""
    from tools import skill_usage
    from tools.skill_manager_tool import _find_skill

    def _run():
        with config_write_scope(body.profile or profile):
            existing = _find_skill(body.name)
            if existing is None:
                raise HTTPException(status_code=404, detail=f"Skill '{body.name}' not found.")
            key = existing["path"].name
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
            config = load_config()
            disabled = get_disabled_skills(config)
            if body.enabled:
                disabled.discard(body.name)
            else:
                disabled.add(body.name)
            save_disabled_skills(config, disabled)
        return {"ok": True, "name": body.name, "enabled": body.enabled}

    result = await asyncio.to_thread(_run)
    _invalidate_skills_hub_caches()
    return result


@router.get("/api/skills/content")
async def get_skill_content(name: str, profile: Optional[str] = None):
    """Raw SKILL.md text for the dashboard editor."""
    from tools.skill_manager_tool import _find_skill

    def _read():
        found = _find_skill(name)
        if not found:
            raise HTTPException(status_code=404, detail=f"Skill '{name}' not found.")
        skill_md = found["path"] / "SKILL.md"
        if not skill_md.exists():
            raise HTTPException(status_code=404, detail=f"Skill '{name}' has no SKILL.md.")
        try:
            content = skill_md.read_text(encoding="utf-8-sig")
        except OSError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {"name": name, "content": content, "path": str(skill_md)}

    return await scoped_to_thread(profile, _read)


@router.post("/api/skills")
async def create_skill(body: SkillCreate, profile: Optional[str] = None):
    """Create a skill via the agent's ``skill_manage`` write path, minus the
    write-approval gate — an authenticated dashboard write IS the user.
    Profile from the body or ``?profile=``, like the rest of ``/api/skills``."""
    from tools.skill_manager_tool import _create_skill

    result = await scoped_to_thread(
        body.profile or profile, lambda: _create_skill(body.name, body.content, body.category or None))
    if not result.get("success"):
        raise HTTPException(status_code=400, detail=result.get("error", "Failed to create skill."))
    _clear_skills_prompt_cache()
    _invalidate_skills_hub_caches()
    return result


@router.put("/api/skills/content")
async def update_skill_content(body: SkillContentUpdate, profile: Optional[str] = None):
    """Replace the SKILL.md of an existing skill (full rewrite) from the editor."""
    from tools.skill_manager_tool import _edit_skill

    result = await scoped_to_thread(body.profile or profile, lambda: _edit_skill(body.name, body.content))
    if not result.get("success"):
        err = result.get("error", "Failed to update skill.")
        status = 404 if "not found" in str(err).lower() else 400
        raise HTTPException(status_code=status, detail=err)
    _clear_skills_prompt_cache()
    _invalidate_skills_hub_caches()
    return result
