"""Config keys the runtime reads that the DEFAULT_CONFIG walk in ``_validate_config_key`` cannot see.

``_validate_config_key`` asks here only AFTER the schema walk refused a key, so nothing here can
override a schema verdict; it only vouches for an exact path (and what is below it) a reader uses.
Four owners supply them:

* Core selection keys (``browser.cloud_provider``, ``<category>.use_gateway``, ``stt.provider``):
  :func:`tools.tool_backend_helpers.selection_config_keys`, built from ``read_selection``'s tables.
* Core-owned unseeded keys outside that table, each listed with its reader: exact leaves in
  :data:`CORE_RUNTIME_KEYS`, open mappings in :data:`CORE_RUNTIME_SUBTREES`.
* MoA preset fields under any preset name (:func:`hermes_cli.moa_config.is_preset_field_path`). Only a
  preset's own fields and its aggregator slot fields qualify, not arbitrary descendants of ``moa.presets``.
* ACTIVE plugins: a ``config_keys`` list in ``plugin.yaml`` (or ``extensions.com.nousresearch.hermes``
  in a portable ``plugin.json``) names core-section paths the plugin's code reads, e.g.
  ``memory.mem0``. Plugins are found and gated by the loader's own discovery
  (``plugins_discovery``), plus the memory provider ``memory.provider`` selects. A declared path is
  at least two segments deep, is ignored when DEFAULT_CONFIG already defines it, and covers itself
  and everything below it.

Nothing is cached: the lookup runs only for a key the schema refused, and a plugin installed or
enabled in a long-running process must count on the next ``config get/set``.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator

logger = logging.getLogger(__name__)

# Core-owned keys read at runtime but deliberately absent from DEFAULT_CONFIG -> their reader. An entry
# vouches for that exact path only, because its value is a scalar or list: a mapping typed below it
# (``display.tool_progress.typo``) is never read. ``*`` is one user-chosen segment (a task, a provider).
CORE_RUNTIME_KEYS: dict[str, str] = {
    "computer_use.backend": "plugins/computer_use/__init__.py configured_backend_name() (unset = cua)",
    "auxiliary.*.fallback_chain": "agent/auxiliary_client.py (per-task fallback chain)",
    "auxiliary.*.max_concurrency": "agent/auxiliary_client.py (per-task concurrency cap)",
    "code_execution.timeout": "tools/code_execution_tool.py",
    "code_execution.max_tool_calls": "tools/code_execution_tool.py",
    "dashboard.ssh_isolated_idle_grace_s": "hermes_cli/web_server.py",
    "delegation.worktree_isolation": "tools/delegate_tool_config.py",
    "display.tool_progress": "gateway/display_config.py (per-platform tier default)",
    "display.cleanup_progress": "gateway/run_turn.py",
    "skills.creation_nudge_interval": "agent/agent_init.py",
    "stt.prompt": "tools/transcription_cloud.py / transcription_command.py",
    "compression.in_place": "agent/compaction/_in_place.py (deprecated)",
    "dashboard.font": "hermes_cli/web_routers/dashboard_ui.py",
    "dashboard.sessions": "hermes_cli/web_server_session_relay.py sessions_mode() (legacy|gateway; unset = gateway, legacy on Hermes Cloud)",
    "display.busy_ack_enabled": "gateway/run.py _DISPLAY_ENV_BRIDGE",
    "display.busy_text_mode": "gateway/run.py _DISPLAY_ENV_BRIDGE",
    "display.details_mode": "gateway/session_tui_config.py",
    "display.mouse_tracking": "gateway/session_tui_config.py",
    "gateway.detached_workers": "gateway/session_detached_workers.py",
    "stt.mistral.context_bias": "speech/transcription/cloud.py",
    "tool_budget.mcp_result_size_chars": "tools/results.py",
    "display.in_app_tips": "tools/tip_tool.py",
    "display.in_app_tours": "tools/tour_tool.py",
    "display.tool_progress_overrides": "gateway/display_config.py (deprecated)",
    "display.tool_progress_overrides.*": "gateway/display_config.py (deprecated, per platform)",
    "desktop.ssh_connect_timeout": "apps/desktop/electron/desktop-ssh-budgets.ts",
    "desktop.ssh_forward_timeout": "apps/desktop/electron/desktop-ssh-budgets.ts",
    "gateway.standalone": "gateway/host_attach.py",
    "display.busy_text_debounce_seconds": "gateway/run_config_loaders.py",
    "display.busy_text_hard_cap_seconds": "gateway/run_config_loaders.py",
    **{f"auxiliary.background_review.{key}": "agent/background_review.py / agent/review_idle_queue.py" for key in (
        "defer", "defer_max_age_s", "extra_tools", "max_input_tokens")},
    **{f"cron.{key}": "cron/ (scheduler, scheduler_delivery, scheduler_provider, unreachable_retry)" for key in (
        "cleanup_timeout_seconds", "failure_nudge_threshold", "misfire_grace_minutes", "retry_unreachable",
        "standalone_send_timeout_seconds")},
    "kanban.auto_promote_children": "hermes_cli/kanban_decompose.py",
    "terminal.credential_files": "terminal_backends/credential_files.py",
    "tts.*.max_text_length": "speech/synthesis/delivery.py",
    "tts.kittentts.clean_text": "speech/synthesis/local.py",
    "tts.streaming.provider": "speech/synthesis/streaming.py",
    **{f"moa.{key}": "hermes_cli/moa_config.py (one unnamed preset, written flat)" for key in (
        "enabled", "reference_models", "reference_temperature", "reference_timeout", "aggregator_temperature",
        "fanout", "degraded_reference_policy")},
    "skills.disabled": "agent/skill_utils.py / hermes_cli/skills_config.py",
    "telemetry.shared_metrics.offer_version": "hermes_cli/observability/shared_metrics_consent.py (written by the consent prompt)",
    "terminal.env_type": "hermes_cli/terminal_env.py (deprecated spelling of terminal.backend)",
    **{f"terminal.{key}": "hermes_cli/terminal_env.py TERMINAL_CONFIG_ENV_MAP" for key in (
        "docker_orphan_reaper", "docker_persist_across_processes", "lifetime_seconds", "sandbox_dir",
        "ssh_host", "ssh_key", "ssh_port", "ssh_user")},
    "tts.speed": "tools/tts_tool_openai.py and siblings (global fallback speed)",
    "tts.*.speed": "tools/tts_tool_*.py (per-provider speed)",
    **{f"tts.{key}": "speech/synthesis/ (providers, local, streaming, openai_compatible)" for key in (
        "elevenlabs.base_url", "elevenlabs.wss_url", "elevenlabs.streaming_model_id", "gemini.base_url",
        "minimax.base_url", "minimax.bitrate", "minimax.emotion", "minimax.group_id", "minimax.pitch", "minimax.region",
        "minimax.sample_rate", "minimax.vol", "mistral.base_url", "openai.base_url", "openai.pcm_sample_rate",
        "piper.length_scale", "piper.noise_scale", "piper.noise_w_scale", "piper.normalize_audio", "piper.speaker_id",
        "piper.use_cuda", "piper.voices_dir", "piper.volume", "xai.base_url", "xai.speech_tags", "xai.text_normalization")},
    **{f"stt.{key}": "speech/transcription/ (transcriber, cloud, streaming)" for key in (
        "elevenlabs.base_url", "gemini.base_url", "local.compute_type", "local.device", "openai.api_key",
        "openai.base_url", "xai.base_url")},
    "worktree": "cli.py (hermes -w default)",
    "worktree_sync": "hermes_cli/cli_commands_mixin.py",
    "unauthorized_dm_decline_message": "gateway/config.py (top-level form)",
}

# Core-owned keys whose value is an open mapping: the path and everything below it is read.
CORE_RUNTIME_SUBTREES: dict[str, str] = {
    "dashboard.kanban": "plugins/kanban/dashboard/plugin_api.py (bundled dashboard tab preferences)",
    "agent.reasoning_effort": "hermes_constants.py resolve_reasoning_config() (a level, or an effort/enabled mapping)",
    "agent.personalities": "hermes_cli/personality.py (user-named personalities)",
    "moa.aggregator": "hermes_cli/moa_config.py (one unnamed preset, written flat)",
    "display.sections": "gateway/session_tui_config.py (per-section TUI visibility)",
    "provider_routing": "agent/chat_completion_helpers.py (aggregator routing preferences)",
    "skills.platform_disabled": "agent/skill_utils.py (per-platform lists)",
    "skills.config": "agent/skill_utils.py (settings SKILL.md frontmatter declares)",
    "agent.system_prompt": "hermes_cli/personality.py",
    "dashboard.oauth": "plugins/dashboard_auth/ (sign-in provider settings)",
    "gateway.telemetry": "agent/relay_runtime.py (session span segmentation)",
    "hosted_rooms.profiles": "tui_gateway/hosted_room_service.py (user-named profiles)",
    "web.xai": "plugins/web/xai/provider.py",
    "model_aliases": "hermes_cli/model_switch_providers.py (user-named aliases)",
    "stt.providers": "speech/transcription/command.py (user-named command providers)",
    "tts.providers": "speech/synthesis/delivery.py (user-named command providers)",
    "tools.connectors": "tools/connectors/gateway/config.py",
    "update": "hermes_cli/bundle_migration/ (written and read by the install move)",
}


def _matches(key: str, path: str, *, subtree: bool) -> bool:
    parts, pattern = key.split("."), path.split(".")
    if len(parts) < len(pattern) or (not subtree and len(parts) != len(pattern)):
        return False
    return all(p == "*" or p == k for p, k in zip(pattern, parts))


def _covered(key: str, paths: Iterable[str], *, subtree: bool = True) -> bool:
    return any(_matches(key, path, subtree=subtree) for path in paths)


def _in_default_config(path: str) -> bool:
    from hermes_cli.config import DEFAULT_CONFIG

    node = DEFAULT_CONFIG
    for segment in path.split("."):
        if not isinstance(node, dict) or segment not in node:
            return False
        node = node[segment]
    return True


def _selected_memory_provider_manifest():
    """Manifest of the memory provider ``memory.provider`` selects. Memory providers are ``exclusive``
    plugins: the general gate never enables them, the selection does."""
    from hermes_cli.config import cfg_get, load_config
    from hermes_cli.plugins_manifest import parse_manifest_file

    name = cfg_get(load_config(), "memory", "provider")
    if not isinstance(name, str) or not name.strip():
        return None
    from plugins.memory import _explicitly_disabled, find_provider_dir

    provider_dir = find_provider_dir(name.strip())
    # The memory loader refuses a provider parked in ``plugins.disabled``; its keys are not live either.
    if provider_dir is None or _explicitly_disabled(name.strip(), provider_dir):
        return None
    manifest_file = next((f for f in (provider_dir / "plugin.yaml", provider_dir / "plugin.yml") if f.exists()), None)
    return parse_manifest_file(manifest_file, provider_dir, "memory", "memory") if manifest_file else None


def _active_manifests() -> Iterator:
    """Manifests of the plugins the loader would activate, by its own discovery, precedence and gate."""
    from hermes_cli.plugins_discovery import (
        _get_disabled_plugins, _get_enabled_plugins, collect_directory_manifests, discover_entrypoint_manifests,
        gate_manifest, resolve_manifest_winners,
    )
    from hermes_cli.plugins_manifest import manifest_key, requires_hermes_error

    manifests = collect_directory_manifests()
    # Same merge as PluginManager._discover_and_load_inner: a directory install keeps its identity.
    directory_keys = {manifest_key(m) for m in manifests}
    manifests += [m for m in discover_entrypoint_manifests() if manifest_key(m) not in directory_keys]
    disabled, enabled = _get_disabled_plugins(), _get_enabled_plugins()
    winners = resolve_manifest_winners(manifests)
    for manifest in winners.values():
        verdict = gate_manifest(manifest, disabled, enabled, frozenset(winners))
        if (verdict.action != "placeholder" or verdict.enabled) and requires_hermes_error(manifest) is None:
            yield manifest
    memory = _selected_memory_provider_manifest()
    if memory is not None:
        yield memory


def plugin_declared_config_keys() -> frozenset[str]:
    """``config_keys`` declared by active plugins, minus paths DEFAULT_CONFIG already defines."""
    keys = set()
    for manifest in _active_manifests():
        for path in manifest.config_keys:
            if _in_default_config(path):
                logger.debug("config_keys: ignoring %s from plugin %s (a DEFAULT_CONFIG key)", path, manifest.name)
            else:
                keys.add(path)
    return frozenset(keys)


def is_runtime_read_section(parts: list[str], children: Iterable[str]) -> bool:
    """True when a MAPPING at ``parts`` holds keys the runtime reads, though ``parts`` itself is no setting: a named
    MoA preset, or the parent of a registered key. For a walk over a file; ``config set`` writes values, not these.
    Below a ``*`` (``auxiliary.<name>``) any name fits, so there one of ``children`` must be a key that is read."""
    from tools.tool_backend_helpers import selection_config_keys

    if parts[:2] == ["moa", "presets"] and len(parts) == 3:
        return bool(parts[2]) and parts[2] == parts[2].strip()
    paths = [path.split(".") for path in (
        *CORE_RUNTIME_KEYS, *CORE_RUNTIME_SUBTREES, *selection_config_keys(), *plugin_declared_config_keys())]
    if any(path[:len(parts)] == parts for path in paths):
        return True
    return any(len(path) > len(parts) and all(p in ("*", k) for p, k in zip(path, parts)) for path in paths) and any(
        is_runtime_read_key([*parts, child]) for child in children)


def is_runtime_read_key(parts: list[str]) -> bool:
    """True when the split key ``parts`` is a MoA preset field, a core selection key, a core runtime key,
    or sits at/under a path an active plugin declares. Call only for a key the schema walk refused.

    The MoA rule needs the segments (a preset name may contain a dot); the other owners match the
    dotted join."""
    from hermes_cli.moa_config import is_preset_field_path
    from tools.tool_backend_helpers import selection_config_keys

    if is_preset_field_path(parts):
        return True
    dotted = ".".join(parts)
    if dotted in selection_config_keys() or _covered(dotted, CORE_RUNTIME_KEYS, subtree=False):
        return True
    if _covered(dotted, CORE_RUNTIME_SUBTREES):
        return True
    return _covered(dotted, plugin_declared_config_keys())
