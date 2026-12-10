"""Value checks for single config sections (voice, timezone, quoted containers), run by
``hermes_cli.config.validate_config_structure`` for doctor and the startup warnings."""

import re
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse

from hermes_cli.config_issues import ConfigIssue, _issue

# Mirrors speech.voice.live.voice_chat_mode (canonical modes + the read-side aliases it accepts)
# and speech.voice.gemini_live (thinking levels, base_url origin rule). Not imported: this module
# runs on every config load, and that package pulls in the redactor and the credential helpers
# for a membership test.
_VOICE_CHAT_MODES = frozenset({"chained", "gpt-live", "gemini-live", "gptlive", "live", "geminilive", "gemini"})
_GEMINI_LIVE_THINKING_LEVELS = frozenset({"auto", "minimal", "low", "medium", "high"})
_GEMINI_LIVE_MODEL_RE = re.compile(r"(models/)?[a-z0-9][a-z0-9.-]{0,127}")
_GEMINI_LIVE_VOICE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _-]{0,63}")
_GEMINI_LIVE_INSTRUCTIONS_MAX = 4000
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def is_trusted_api_root(value: Any) -> bool:
    """Empty, a plain https URL, or http on loopback: the permanent Gemini key rides every token
    mint, so no userinfo (even an empty ``@``), query or fragment delimiter, invalid port,
    whitespace or control character either. Shared by the config writers and the mint itself."""
    if value is None:
        return True
    if not isinstance(value, str):
        return False
    if not value:
        return True
    if (not (value.isascii() and value.isprintable()) or any(ch.isspace() for ch in value)
            or "?" in value or "#" in value or "\\" in value):
        return False
    try:
        parsed = urlparse(value)
        host, _port = parsed.hostname, parsed.port  # .port raises ValueError on a bad port
    except ValueError:  # malformed authority, e.g. an unclosed "[::1"
        return False
    if not host or "@" in parsed.netloc:
        return False
    return parsed.scheme == "https" or (parsed.scheme == "http" and host in _LOOPBACK_HOSTS)


def _matches(pattern: re.Pattern[str]) -> Callable[[Any], bool]:
    return lambda value: isinstance(value, str) and pattern.fullmatch(value) is not None


# key -> (is_valid, requirement). Values are never echoed: this text reaches the PUT
# /api/config 400 detail, and instructions can be long.
_GEMINI_LIVE_FIELD_CHECKS: dict[str, tuple[Callable[[Any], bool], str]] = {
    "thinking_level": (
        lambda v: isinstance(v, str) and v.strip().lower() in _GEMINI_LIVE_THINKING_LEVELS,
        "one of " + ", ".join(sorted(_GEMINI_LIVE_THINKING_LEVELS)),
    ),
    "model": (_matches(_GEMINI_LIVE_MODEL_RE), "a Gemini model id such as gemini-4-live"),
    "voice": (_matches(_GEMINI_LIVE_VOICE_RE), "a Gemini voice name such as Kore"),
    "instructions": (
        lambda v: v is None or (isinstance(v, str) and len(v) <= _GEMINI_LIVE_INSTRUCTIONS_MAX),
        f"text of at most {_GEMINI_LIVE_INSTRUCTIONS_MAX} characters",
    ),
    "base_url": (is_trusted_api_root, "empty, a plain https URL, or http on loopback"),
}


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _changed(new: dict[str, Any], old: dict[str, Any], key: str) -> bool:
    return key in new and (key not in old or new[key] != old[key])


def _valid_mode(mode: Any) -> bool:
    return mode is None or (isinstance(mode, str)
                            and mode.strip().lower().replace("_", "-") in _VOICE_CHAT_MODES)


def voice_live_config_errors(voice: Any, previous: Any = None) -> list[str]:
    """Problems in a ``voice`` mapping's live-chat settings; empty when valid or not a mapping.

    Only present keys are checked, so a sparse config passes. ``previous`` (the ``voice``
    mapping already saved) exempts values that did not change: the Settings page PUTs its whole
    defaulted record, so a bad value already on disk must not block every other save — doctor
    keeps reporting it. ``gemini_live.api_key`` is never exempt: a key in config.yaml is served
    back by ``GET /api/config``, so any write that still carries one is refused.
    """
    if not isinstance(voice, dict):
        return []
    old = _mapping(previous)
    errors: list[str] = []
    if _changed(voice, old, "voice_chat_mode") and not _valid_mode(voice["voice_chat_mode"]):
        errors.append("voice.voice_chat_mode must be one of chained, gpt-live, gemini-live")
    if "gemini_live" not in voice:
        return errors
    section = voice["gemini_live"]
    if not isinstance(section, dict):
        return errors if section == old.get("gemini_live") else [*errors, "voice.gemini_live must be a mapping"]
    old_section = _mapping(old.get("gemini_live"))
    if "api_key" in section:
        errors.append("voice.gemini_live.api_key: store the Gemini key in .env (GEMINI_LIVE_API_KEY), not config.yaml")
    errors.extend(
        f"voice.gemini_live.{key} must be {requirement}"
        for key, (is_valid, requirement) in _GEMINI_LIVE_FIELD_CHECKS.items()
        if _changed(section, old_section, key) and not is_valid(section[key])
    )
    return errors


def _validate_voice(config: dict[str, Any], issues: list[ConfigIssue]) -> None:
    voice_cfg = config.get("voice")
    if isinstance(voice_cfg, dict) and "auto_tts_mode" in voice_cfg:
        auto_tts_mode = voice_cfg.get("auto_tts_mode")
        normalized_mode = auto_tts_mode.strip().lower() if isinstance(auto_tts_mode, str) else None
        if normalized_mode not in {"all", "voice_only"}:
            _issue(issues, "error",
                   f"voice.auto_tts_mode must be 'all' or 'voice_only', got {auto_tts_mode!r}",
                   "Set voice.auto_tts_mode to all (audio with every reply) or "
                   "voice_only (audio only after voice input)")
    for message in voice_live_config_errors(voice_cfg):
        _issue(issues, "error", message,
               "Set voice.voice_chat_mode to chained, gpt-live or gemini-live; keep the Gemini key "
               "in .env as GEMINI_LIVE_API_KEY and the voice.gemini_live fields within their limits")
    if not (isinstance(voice_cfg, dict) and "submit_mode" in voice_cfg):
        return
    submit_mode = voice_cfg.get("submit_mode")
    normalized = submit_mode.strip().lower() if isinstance(submit_mode, str) else None
    if normalized not in {"direct", "draft"}:
        _issue(issues, "error", f"voice.submit_mode must be 'direct' or 'draft', got {submit_mode!r}",
               "Set voice.submit_mode to direct (submit immediately) or draft (edit before sending)")


def _validate_timezone(config: dict[str, Any], issues: list[ConfigIssue]) -> None:
    """``timezone`` must be an IANA name the runtime can load.

    ``hermes_time._get_zoneinfo()`` swallows an invalid name behind a single WARNING in the
    gateway log, then runs the agent clock AND every cron schedule on server-local time.
    Surface it here, where doctor and the startup check both look. Silent when the
    interpreter has no tz database at all (bare Windows without ``tzdata``) — nothing can be
    judged there.
    """
    if "timezone" not in config:
        return
    tz = config.get("timezone")
    hint = ("Use an IANA zone name such as America/New_York or Asia/Tokyo (see "
            "`timedatectl list-timezones`). With an invalid value the agent clock and cron "
            "schedules silently fall back to server-local time. HERMES_TIMEZONE overrides "
            "this key when set.")
    if tz is not None and not isinstance(tz, str):
        _issue(issues, "error", f"timezone must be an IANA zone name string, got {tz!r}", hint)
        return
    if not (isinstance(tz, str) and tz.strip()):
        return
    name = tz.strip()
    try:
        import zoneinfo
        zoneinfo.ZoneInfo("UTC")  # is a tz database available at all?
    except Exception:
        return
    try:
        zoneinfo.ZoneInfo(name)
    except Exception:
        _issue(issues, "error", f"timezone {name!r} is not a valid IANA zone name", hint)


def _container_slots() -> dict[str, str]:
    """Dotted key -> ``"list"``/``"mapping"`` for every slot the schema fixes to a container:
    ``DEFAULT_CONFIG`` (sections included) plus the known-container table for roots it omits."""
    from hermes_cli.config import _KNOWN_CONTAINER_TYPES, DEFAULT_CONFIG  # late: the facade imports this module
    slots: dict[str, str] = {}

    def walk(node: dict[str, Any], prefix: str) -> None:
        for key, value in node.items():
            path = f"{prefix}.{key}" if prefix else key
            if isinstance(value, dict):
                slots[path] = "mapping"
                walk(value, path)
            elif isinstance(value, list):
                slots[path] = "list"

    walk(DEFAULT_CONFIG, "")
    slots.update(_KNOWN_CONTAINER_TYPES)
    return slots


def _validate_quoted_containers(config: dict[str, Any], issues: list[ConfigIssue]) -> None:
    """A container slot holding ONE quoted string (``enabled: '["a","b"]'``) is skipped by every
    isinstance-gated reader while ``config get`` echoes it back, so plugins silently unmount and
    exclusions silently lapse (#83308, #105706). Finding only — the file is never rewritten."""
    import shlex

    import hermes_yaml as yaml
    from hermes_cli.config import _SCALAR_AS_ONE_ITEM_LIST_KEYS, _looks_structured_value, cfg_get
    for key, kind in _container_slots().items():
        # ``parse_config_string_list`` readers accept the quoted form; nothing is ignored there.
        if key in _SCALAR_AS_ONE_ITEM_LIST_KEYS:
            continue
        value = cfg_get(config, *key.split("."))
        if not isinstance(value, str) or not _looks_structured_value(value):
            continue
        try:
            parsed = yaml.safe_load(value)
        except yaml.YAMLError:
            continue
        if isinstance(parsed, (list, dict)):
            _issue(issues, "warning",
                   f"{key} is the quoted string {value!r} — Hermes expects a YAML {kind} here "
                   "and every reader ignores the string",
                   f"Run: hermes config set {key} {shlex.quote(value)}  (stores a real {kind}), "
                   "or remove the quotes in config.yaml")
