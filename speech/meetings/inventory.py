"""Read-only inventory of the meeting-notes routes a profile can use.

Answers "which installed routes capture locally, which send audio or transcripts to a hosted
service and which join the call as a bot" so a client can offer a bot-free path without guessing.

Read-only by contract: it reads config, plugin manifests and the installer-owned install records.
It never imports or loads a plugin, probes an audio device, opens a network connection, installs a
dependency, migrates a record or writes config, and it starts nothing: there is no recording here.

Privacy rule: only the built-in Local Whisper (faster-whisper importable, resolved provider
``local``) on the same device as the client counts as private. A ``local_command`` template, a
custom or plugin STT provider, an unknown name and every catalog plugin are never presumed private,
whatever their own descriptions say.
"""

from __future__ import annotations

import ipaddress
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

SCHEMA_VERSION = 1
BUILTIN_ROUTE_ID = "builtin:local-dictation"


@dataclass(frozen=True)
class ReviewedRoute:
    """One reviewed catalog meeting plugin, transcribed from its catalog disclosure."""

    title: str
    modes: tuple[str, ...]
    capture: str  # local_device | joining_bot | hosted_service | none
    processing: str  # local | hosted | mixed | unknown
    joins_call: bool
    captures_system_audio: bool
    destinations: tuple[tuple[str, str, str], ...]  # (id, label, kind: local | hosted)
    permissions: tuple[str, ...]
    disclosure: str
    platforms: tuple[str, ...] = ()
    installs_daemon: bool = False
    spawns_workers: bool = False
    daemon_disclosure: Optional[str] = None


# Keyed by catalog name, matched only through the installer-owned install record. Reviewed against
# plugin-catalog/<name>.yaml; extend only after reading the entry's disclosure.
REVIEWED_ROUTES: dict[str, ReviewedRoute] = {
    "meeting-overlay": ReviewedRoute(
        title="Meeting Overlay", modes=("local_capture", "hosted_processing"), capture="local_device",
        processing="hosted", joins_call=False, captures_system_audio=True,
        destinations=(("nous_inference", "Nous inference (fallback OpenRouter)", "hosted"),
                      ("obsidian_vault", "Your Obsidian vault", "local")),
        permissions=("microphone", "system_audio", "network"), platforms=("macos",), installs_daemon=True,
        daemon_disclosure="Installs a launchd agent that records microphone and system audio.",
        disclosure="Records on this Mac and sends meeting transcripts to Nous inference with your Hermes "
                   "login (fallback OpenRouter); writes notes into your Obsidian vault."),
    "meeting-copilot-live": ReviewedRoute(
        title="Meeting Copilot", modes=("local_capture", "hosted_processing"), capture="local_device",
        processing="mixed", joins_call=False, captures_system_audio=True,
        destinations=(("hermes_model", "Your Hermes default model and its routing", "hosted"),
                      ("vendor_asr", "Optional Meta or Google speech recognition", "hosted"),
                      ("local_whisper", "Optional local Whisper (plugin-managed)", "local")),
        permissions=("microphone", "system_audio", "screen_recording", "network"), platforms=("macos",),
        spawns_workers=True,
        daemon_disclosure="Readiness checks, capture and tests launch native helper and worker processes.",
        disclosure="Captures on this Mac; answers send transcript and project snippets to your configured "
                   "model; optional Meta or Google speech recognition uploads audio. Plugin-managed local "
                   "Whisper is not verified by Hermes."),
    "google-meet": ReviewedRoute(
        title="Google Meet", modes=("joining_bot",), capture="joining_bot", processing="mixed",
        joins_call=True, captures_system_audio=False,
        destinations=(("profile_meetings", "Transcript file in this profile's meetings folder", "local"),
                      ("model_provider", "Your model provider (as tool output)", "hosted"),
                      ("openai_realtime", "OpenAI Realtime (realtime mode only)", "hosted")),
        permissions=("browser_automation", "network", "third_party_account"), platforms=("linux", "macos"),
        spawns_workers=True, daemon_disclosure="Runs a headless Chromium bot that stays in the call.",
        disclosure="A visible guest bot joins the Meet URL you give it and scrapes captions."),
    "meetstream": ReviewedRoute(
        title="Hermes in Meetings (MeetStream)", modes=("joining_bot", "hosted_processing"),
        capture="joining_bot", processing="hosted", joins_call=True, captures_system_audio=False,
        destinations=(("meetstream", "MeetStream API (api.meetstream.ai)", "hosted"),),
        permissions=("network", "third_party_account", "api_key:MEETSTREAM_API_KEY"),
        disclosure="A visible MeetStream bot records and transcribes Zoom, Meet and Teams calls on your "
                   "MeetStream account."),
    "meeting-ai": ReviewedRoute(
        title="Meeting.ai", modes=("joining_bot", "hosted_processing", "hosted_import"),
        capture="hosted_service", processing="hosted", joins_call=True, captures_system_audio=False,
        destinations=(("meeting_ai", "Meeting.ai hosted server (mcp.meeting.ai)", "hosted"),),
        permissions=("network", "third_party_account"),
        disclosure="Meeting.ai records through its own apps or a visible notetaker bot; Hermes reads the "
                   "notes from Meeting.ai's hosted server."),
    "teams-pipeline": ReviewedRoute(
        title="Microsoft Teams pipeline", modes=("hosted_import", "hosted_processing"), capture="none",
        processing="hosted", joins_call=False, captures_system_audio=False,
        destinations=(("microsoft_graph", "Microsoft Graph", "hosted"),
                      ("aux_model", "Your auxiliary model", "hosted"),
                      ("teams_notion_linear", "Teams, plus Notion and Linear when enabled", "hosted")),
        permissions=("network", "third_party_account", "api_key:MSGRAPH_CLIENT_SECRET"),
        disclosure="Fetches Teams' own transcripts or recordings from Microsoft Graph and summarizes them."),
    "parrotnotes": ReviewedRoute(
        title="ParrotNotes", modes=("hosted_import",), capture="hosted_service", processing="hosted",
        joins_call=False, captures_system_audio=False,
        destinations=(("parrotnotes", "ParrotNotes hosted server (mcp.parrotnotes.app)", "hosted"),),
        permissions=("network", "third_party_account"),
        disclosure="Reads notes recorded in the ParrotNotes app from its hosted server."),
    "audionotes": ReviewedRoute(
        title="Audionotes", modes=("hosted_import",), capture="hosted_service", processing="hosted",
        joins_call=False, captures_system_audio=False,
        destinations=(("audionotes", "Audionotes hosted server (api.audionotes.app)", "hosted"),),
        permissions=("network", "third_party_account"),
        disclosure="Reads notes and transcripts recorded in Audionotes from its hosted server."),
}

LIMITATIONS = (
    "Read-only inventory: nothing here starts capture, a daemon or a provider.",
    "Only the built-in Local Whisper on the same device counts as private; plugin, command and custom "
    "speech-to-text are never presumed private.",
    "The built-in route is microphone dictation only: it cannot hear remote participants and is not a "
    "meeting recorder.",
    "Catalog routes are recognised only for reviewed catalog names installed through the Hermes catalog; "
    "other installed plugins are not inferred.",
    "Plugin readiness (permissions granted, daemon running, signed in) is not probed.",
    "Same-device detection trusts a direct loopback connection; proxied or Webapp clients are treated as "
    "another device.",
)

_PLATFORM_NAMES = {"darwin": "macos", "linux": "linux", "win32": "windows", "cygwin": "windows"}
_FORWARDING_HEADERS = ("forwarded", "x-forwarded-for", "x-real-ip", "tailscale-user-login")


def current_platform() -> str:
    """The host OS in catalog ``platforms`` names; the fact itself comes from ``hermes_platform``."""
    from hermes_platform.host import facts
    family = facts.os_family()
    return _PLATFORM_NAMES.get(family, family)


def request_is_same_device(client_host: Optional[str], headers: Any, surface_name: str) -> bool:
    """A direct loopback client on a non-Webapp surface. A Webapp or any proxied request (forwarding
    headers, Tailscale Serve) may be a phone or another machine, so it is never \"same device\"."""
    if surface_name == "webapp" or not client_host:
        return False
    if headers is not None and any(headers.get(h) for h in _FORWARDING_HEADERS):
        return False
    try:
        return ipaddress.ip_address(client_host).is_loopback
    except ValueError:
        return client_host == "localhost"


# ---- Built-in speech-to-text -------------------------------------------------------------------

def _stt_selection(stt_config: dict) -> tuple[str, Optional[str]]:
    """(``auto`` | ``explicit``, the explicit pick or None). Shares the transcriber's own reading."""
    from speech.transcription.transcriber import _explicit_stt_selection
    explicit = _explicit_stt_selection(stt_config)
    return ("auto", None) if explicit is None else ("explicit", str(explicit).strip().lower())


def _resolve_local_provider(stt_config: dict) -> str:
    """Passive resolution for the auto / local picks only (no install, no request: see
    ``speech.transcription.transcriber._get_provider``). Cloud picks are classified by name."""
    from speech.transcription.transcriber import _get_provider
    return _get_provider(stt_config)


def _classify_stt(provider: str, *, has_faster_whisper: bool) -> tuple[str, str]:
    from speech.transcription.settings import CLOUD_STT_PROVIDERS
    if provider == "disabled":
        return "unavailable", "Speech-to-text is turned off for this profile."
    if provider == "none":
        return "unavailable", "No speech-to-text provider can run for this profile."
    if provider == "local" and has_faster_whisper:
        return "local_verified", "Built-in Local Whisper (faster-whisper) runs inside this Hermes process."
    if provider == "local_command":
        return "local_unverified", ("A local command runs speech-to-text; Hermes cannot verify where it "
                                     "sends audio.")
    if provider in CLOUD_STT_PROVIDERS or provider == "nous":
        return "hosted", "Speech-to-text uploads audio to a hosted provider."
    return "unknown", "A custom or plugin speech-to-text provider; where it sends audio is not verified."


def local_stt_status(same_device: bool) -> dict[str, Any]:
    from speech.transcription import transcriber
    stt_config = transcriber._load_stt_config()
    selection, explicit = _stt_selection(stt_config)
    if not transcriber.is_stt_enabled(stt_config):
        provider = "disabled"
    elif explicit is None or explicit in ("local", "local_command"):
        provider = _resolve_local_provider(stt_config)
    else:
        provider = explicit
    if selection == "auto" and provider == "openai":
        provider = "nous"  # unset only resolves to openai through the managed Nous route
    classification, reason = _classify_stt(provider, has_faster_whisper=bool(transcriber._HAS_FASTER_WHISPER))
    if classification == "local_verified" and not same_device:
        reason += " This client is not on the same device as Hermes."
    return {"provider": provider, "selection": selection, "classification": classification,
            "same_device": same_device, "private": classification == "local_verified" and same_device,
            "reason": reason}


def builtin_route(stt: dict[str, Any]) -> dict[str, Any]:
    available = stt["classification"] != "unavailable"
    if stt["private"]:
        destination = ("local_stt", "Local Whisper on this device", "local")
    elif stt["classification"] == "local_verified":
        destination = ("gateway_stt", "Whisper on the Hermes gateway", "hosted")
    else:
        kind = "hosted" if stt["classification"] == "hosted" else "unknown"
        destination = ("stt_provider", f"Speech-to-text provider: {stt['provider']}", kind)
    return {
        "id": BUILTIN_ROUTE_ID, "source": "builtin", "title": "Hermes microphone dictation",
        "installed": True, "enabled": None, "provenance": "builtin", "tier": None, "installed_sha": None,
        "modes": ["local_capture", "hosted_processing"] if stt["classification"] == "hosted" else ["local_capture"],
        "capture": "local_device",
        "processing": destination[2],
        "joins_call": False, "captures_system_audio": False,
        "destinations": [_destination(destination)], "permissions": ["microphone"],
        "installs_daemon": False, "spawns_workers": False, "daemon_disclosure": None,
        "platforms": [], "platform_supported": True, "private_local": bool(stt["private"]),
        "available": available, "unavailable_reason": None if available else stt["reason"],
        "consent_required": True,
        "disclosure": "Microphone only, through the existing composer mic: it does not hear remote "
                      "participants. " + stt["reason"],
    }


# ---- Catalog plugins ----------------------------------------------------------------------------

def _destination(row: tuple[str, str, str]) -> dict[str, str]:
    return {"id": row[0], "label": row[1], "kind": row[2]}


def _plugins_root() -> Path:
    """The profile's plugins directory, spelled without creating or repairing it."""
    from hermes_constants import get_hermes_home
    return get_hermes_home() / "plugins"


def _catalog_record(plugin_dir: Path, root: Path) -> Optional[dict[str, Any]]:
    """The catalog block of the installer-owned record for a top-level dir under *root*, read without
    migrating it (the catalog module's own reader may rewrite a legacy record; this inventory writes
    nothing). Parents compare canonically: discovery records a linked profile under its resolved path."""
    from hermes_cli.plugins_cmd import PluginOperationError, _read_install_metadata
    plugin_dir = Path(plugin_dir)
    if plugin_dir.parent != root and (os.path.normcase(os.path.realpath(plugin_dir.parent))
                                      != os.path.normcase(os.path.realpath(root))):
        return None
    try:
        record = _read_install_metadata().get(plugin_dir.name)
    except PluginOperationError:
        return None
    if not isinstance(record, dict):
        return None
    block = record.get("catalog")
    if isinstance(block, dict) and block.get("name"):
        return {"name": str(block["name"]), "sha": str(block.get("sha") or ""),
                "tier": str(block.get("tier") or "community")}
    if record.get("catalog_name"):  # PM-era top-level fields, same installer-owned record
        return {"name": str(record["catalog_name"]), "sha": str(record.get("revision") or "").lower(),
                "tier": str(record.get("catalog_tier") or "community")}
    return None


def _discovered_plugins(root: Path) -> list[tuple]:
    """``(name, version, description, source, dir_path, key)`` rows in ``_discover_all_plugins`` order
    (bundled, user, entry points), through its own ``_scan_level``. Not that function itself: its
    ``_plugins_dir()`` creates or repairs the profile's plugins directory, and this read writes nothing
    (a missing *root* contributes no rows). Bundled category dirs are not skipped: only reviewed
    catalog names below are matched, so the extra rows never reach a route."""
    from hermes_cli.plugins import discover_entrypoint_manifests, get_bundled_plugins_dir
    from hermes_cli.plugins_cmd import _scan_level
    seen: dict = {}
    for base, source in ((get_bundled_plugins_dir(), "bundled"), (root, "user")):
        _scan_level(base, source, set(), "", 0, seen)
    for m in discover_entrypoint_manifests():
        seen.setdefault(m.name, (m.name, m.version, m.description, "entrypoint", m.path, m.name))
    return list(seen.values())


def _installed_meeting_plugins() -> list[tuple[str, str, Optional[dict[str, Any]], set[str]]]:
    """(catalog name, provenance, record, aliases) for each installed reviewed meeting plugin.
    Manifests and install records only; no plugin is imported."""
    root = _plugins_root()
    found: dict[str, tuple[str, str, Optional[dict[str, Any]], set[str]]] = {}
    for name, _version, _desc, source, dir_path, key in _discovered_plugins(root):
        aliases = {name, key} - {""}
        record = _catalog_record(dir_path, root) if source in ("user", "git") else None
        if record and record["name"] in REVIEWED_ROUTES:
            found[record["name"]] = (record["name"], "installer_record", record, aliases)
            continue
        for alias in aliases & REVIEWED_ROUTES.keys():
            found.setdefault(alias, (alias, "name_match_unverified", None, aliases))
    return list(found.values())


def _enabled_state(aliases: set[str]) -> str:
    from hermes_cli.plugins_cmd import _get_disabled_set, _get_enabled_set
    from hermes_cli.web_server_dashboard import _plugin_runtime_status
    return _plugin_runtime_status(aliases, _get_enabled_set(), _get_disabled_set())


def _unavailable_reason(provenance: str, enabled: str, platform_ok: bool, title: str) -> Optional[str]:
    if provenance != "installer_record":
        return (f"A plugin named like {title} is installed, but not from the Hermes catalog; its behaviour "
                "is unreviewed.")
    if enabled != "enabled":
        return f"{title} is installed but not enabled for this profile."
    if not platform_ok:
        return f"{title} does not support {current_platform()}."
    return None


def catalog_route(catalog_name: str, provenance: str, record: Optional[dict[str, Any]],
                  enabled: str) -> dict[str, Any]:
    spec = REVIEWED_ROUTES[catalog_name]
    platform_ok = not spec.platforms or current_platform() in spec.platforms
    reason = _unavailable_reason(provenance, enabled, platform_ok, spec.title)
    verified = provenance == "installer_record"
    return {
        "id": catalog_name, "source": "catalog", "title": spec.title, "installed": True,
        "enabled": enabled, "provenance": provenance,
        "tier": record["tier"] if record else None, "installed_sha": (record["sha"] or None) if record else None,
        "modes": list(spec.modes), "capture": spec.capture,
        "processing": spec.processing if verified else "unknown",
        "joins_call": spec.joins_call, "captures_system_audio": spec.captures_system_audio,
        "destinations": [_destination(d) for d in spec.destinations], "permissions": list(spec.permissions),
        "installs_daemon": spec.installs_daemon, "spawns_workers": spec.spawns_workers,
        "daemon_disclosure": spec.daemon_disclosure, "platforms": list(spec.platforms),
        "platform_supported": platform_ok, "private_local": False,
        "available": reason is None, "unavailable_reason": reason, "consent_required": True,
        "disclosure": spec.disclosure,
    }


def build_inventory(*, profile: Optional[str], same_device: bool) -> dict[str, Any]:
    """The meeting-route inventory for the profile whose scope is active (caller enters it)."""
    stt = local_stt_status(same_device)
    routes = [builtin_route(stt)]
    for catalog_name, provenance, record, aliases in sorted(_installed_meeting_plugins()):
        routes.append(catalog_route(catalog_name, provenance, record, _enabled_state(aliases)))
    return {
        "ok": True, "schema": SCHEMA_VERSION, "profile": profile, "read_only": True,
        "local_stt": stt, "routes": routes,
        "bot_free_private_available": any(
            r["private_local"] and r["available"] and not r["joins_call"] for r in routes),
        "limitations": list(LIMITATIONS),
    }


__all__ = [
    "BUILTIN_ROUTE_ID",
    "REVIEWED_ROUTES",
    "SCHEMA_VERSION",
    "build_inventory",
    "current_platform",
    "local_stt_status",
    "request_is_same_device",
]
