"""Gateway slash commands that switch or tune the model route:
/model, /codex-runtime, /reasoning, /fast, /personality.

Split out of ``gateway/slash_commands.py``; bound onto ``GatewayRunner`` through
``GatewaySlashCommandsMixin``. Origin internals are imported lazily inside the bodies to avoid
the import cycle.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from agent.i18n import t
from agent.i18n_styles import styled
from gateway.model_switch_mark import mark_switch
from gateway.platforms.event import MessageEvent
from hermes_cli.config import atomic_config_write
from hermes_cli.runtime_provider_missing_key import switch_probe_key
from hermes_constants import get_hermes_home_override
from utils import base_url_host_matches

logger = logging.getLogger("gateway.run")  # log-record parity with gateway/run.py

# /fast argument -> (service tier, persisted value, i18n label key; None = value.upper()).
_FAST_SELECTIONS = {
    "fast": ("priority", "fast", "gateway.fast.label_fast"),
    "on": ("priority", "fast", "gateway.fast.label_fast"),
    "normal": (None, "normal", "gateway.fast.label_normal"),
    "off": (None, "normal", "gateway.fast.label_normal"),
    "auto": ("auto", "auto", None),
    "cold": ("cold", "cold", None),
    "ultrafast": ("ultrafast", "ultrafast", None),
}


def _fast_route_supports(model: str, runtime: dict, tier: Optional[str] = None) -> bool:
    """The turn's own gate (``run_turn.py::_resolve_turn_agent_config``): a tier /fast accepts must be
    one the session's next request actually carries, so proxies and other providers are refused."""
    from hermes_cli.models import resolve_fast_mode_overrides

    return resolve_fast_mode_overrides(
        model, provider=runtime.get("provider"), base_url=runtime.get("base_url"), tier=tier) is not None


# /reasoning display-toggle arguments -> show_reasoning value.
_REASONING_DISPLAY_TOGGLES = {"show": True, "on": True, "hide": False, "off": False}


def _model_switch_skew_guard() -> Optional[str]:
    """Refuse a model switch when the gateway is running stale code: a first-time lazy import on
    a new code path can crash on a stale cached dependency. Scoped to the highest-risk trigger."""
    from gateway.code_skew import detect_code_skew

    skew = detect_code_skew()
    if not skew:
        return None
    boot_rev, disk_rev = skew
    return t(
        "gateway.model.error_prefix",
        error=t("gateway.model.err_skew", boot_rev=boot_rev, disk_rev=disk_rev),
    )


async def _persist_model_switch_to_config(result, config_path) -> None:
    """Write-through a resolved /model switch to the profile config at ``config_path``, off the
    event loop (the route comparison can do cold-start disk I/O)."""
    from hermes_cli.model_switch import persist_model_selection
    await asyncio.to_thread(persist_model_selection, result, config_path)


@dataclasses.dataclass
class _ModelSwitchContext:
    """Everything a /model switch needs beyond the target: current route + persistence policy."""

    session_key: str
    source: Any
    config_path: Any
    persist_global: bool
    one_turn: bool = False
    reasoning_effort: str = ""  # `--reasoning <level>` riding with the pick (typed path only)
    restore_snapshot: Optional[dict] = None
    current_model: str = ""
    current_provider: str = "openrouter"
    # The provider actually configured/overridden (None = unset): ``current_provider`` defaults to
    # openrouter for switch_model, which must not label the configured model in metrics.
    route_provider: Optional[str] = None
    current_base_url: str = ""
    current_api_key: str = ""
    under_pick: tuple[str, str, str] = ("", "", "")  # (provider, model, base_url) without the chat's own pick
    user_provs: Any = None
    custom_provs: Any = None
    excluded_provs: list = dataclasses.field(default_factory=list)

    def read_config(self) -> None:
        """Fill the current route from ``config_path``; fail-open to the defaults."""
        from gateway.run import _load_gateway_config
        try:
            cfg = _load_gateway_config(config_path=self.config_path)
            if not cfg:
                return
            model_cfg = cfg.get("model", {})
            if isinstance(model_cfg, dict):
                self.current_model = model_cfg.get("default", "")
                self.current_provider = model_cfg.get("provider", self.current_provider)
                self.route_provider = model_cfg.get("provider")
                self.current_base_url = model_cfg.get("base_url", "")
            self.user_provs = cfg.get("providers")
            try:
                from hermes_cli.config import get_compatible_custom_providers
                self.custom_provs = get_compatible_custom_providers(cfg)
            except Exception:
                self.custom_provs = cfg.get("custom_providers")
            excl = cfg.get("model_catalog", {}).get("excluded_providers")
            if isinstance(excl, list):
                self.excluded_provs = excl
        except Exception:
            pass

    def apply_override(self, override: dict) -> None:
        """A session /model override supersedes the configured route."""
        if override:
            self.current_model = override.get("model", self.current_model)
            from hermes_cli.runtime_provider_custom import configured_custom
            self.current_provider = configured_custom(override.get("provider", self.current_provider), override.get("route_origin"))
            self.route_provider = override.get("provider", self.route_provider)
            self.current_base_url = override.get("base_url", self.current_base_url)
            # A key belongs to the address it came with: never the previous route's key on this one's.
            self.current_api_key = override.get("api_key") or ""

    def with_endpoint_key(self) -> _ModelSwitchContext:
        """A copy carrying the current custom endpoint's own key, resolved as the next turn resolves it: the
        route is read key-free, and only a switch that starts needs the key. The route under a saved pick may
        lend its key to the same origin. Run it in the owning profile's scope. A built-in's key is left to
        ``switch_model``, so no login is renewed here."""
        from gateway.run_turn_prepare import resolve_override_runtime_kwargs
        from hermes_cli.models_detect import is_custom_endpoint
        from hermes_cli.runtime_provider_missing_key import NO_KEY_PLACEHOLDER
        from utils import same_base_url_origin
        if self.current_api_key or not is_custom_endpoint(self.current_provider):
            return self
        key = ""
        for provider, model, base_url in ((self.current_provider, self.current_model, self.current_base_url), self.under_pick):
            if not same_base_url_origin(self.current_base_url, base_url) or not is_custom_endpoint(provider):
                continue
            try:
                runtime = resolve_override_runtime_kwargs(provider, model, base_url)
            except Exception:  # health: allow BLE001 -- no key to be had; the switch checks the endpoint without one
                logger.debug("/model found no key for the current endpoint", exc_info=True)
                continue
            if same_base_url_origin(self.current_base_url, runtime.get("base_url") or ""):
                key = runtime.get("api_key") or key
            if key not in ("", NO_KEY_PLACEHOLDER):
                break
        return dataclasses.replace(self, current_api_key=key)


_TEXT_LISTING_MODELS = 5


def _model_provider_listing_lines(providers) -> list[str]:
    """Text-list body for ``/model`` with no args on platforms without a picker."""
    lines: list[str] = []
    for p in providers:
        tag = t("gateway.model.current_tag") if p["is_current"] else ""
        lines.append(f"**{p['name']}** `--provider {p['slug']}`{tag}:")
        if p["models"]:
            shown = p["models"][:_TEXT_LISTING_MODELS]  # uncapped rows arrive full; this is a preview
            model_strs = ", ".join(f"`{m}`" for m in shown)
            hidden = p["total_models"] - len(shown)
            extra = t("gateway.model.more_models_suffix", count=hidden) if hidden > 0 else ""
            lines.append(f"  {model_strs}{extra}")
        elif p.get("api_url"):
            lines.append(f"  `{p['api_url']}`")
        lines.append("")
    return lines


class GatewayModelCommandsMixin:
    """Model-route slash commands (/model, /codex-runtime, /reasoning, /fast, /personality)."""

    if TYPE_CHECKING:  # the runner's other mixins
        def _profile_scope_for_source(self, source: Any) -> contextlib.AbstractContextManager: ...
        def _serving_channel_config(self, source: Any, *, unbound_reads_home: bool = False) -> Any: ...
        def _session_model_override(self, session_key: str) -> Optional[dict]: ...
        def _snapshot_session_model_override(self, session_key: str) -> Any: ...
        def _resolve_profile_home_for_source(self, source: Any) -> Any: ...
        def _normalize_source_for_session_key(self, source: Any) -> Any: ...
        def _session_key_for_source(self, source: Any) -> str: ...

    # ----------------------------------------------------------------- /model

    async def _perform_model_switch(
        self, ctx: _ModelSwitchContext, raw_input: str, explicit_provider, source
    ):
        """Resolve a /model switch off-loop. Returns ``(result, None)`` or ``(None, error_text)``."""
        from gateway.run import _load_gateway_config
        from hermes_cli.model_switch import switch_model

        skew_error = _model_switch_skew_guard()
        if skew_error:
            return None, skew_error
        # Off-loop: switch_model() can hit a synchronous models.dev fetch (15s) on a cold cache.
        result = await asyncio.to_thread(
            switch_model, raw_input=raw_input, current_provider=ctx.current_provider,
            current_model=ctx.current_model, current_base_url=ctx.current_base_url,
            current_api_key=ctx.current_api_key, is_global=ctx.persist_global,
            explicit_provider=explicit_provider, user_providers=ctx.user_provs,
            custom_providers=ctx.custom_provs,
        )
        if not result.success:
            return None, t("gateway.model.error_prefix", error=result.error_message)
        try:
            from hermes_cli.context_switch_guard import enrich_model_switch_warnings_for_gateway
            # Off-loop: merge_preflight_compression_warning() runs the sync provider probe ladder.
            await asyncio.to_thread(
                enrich_model_switch_warnings_for_gateway, result, self, session_key=ctx.session_key,
                source=source, custom_providers=ctx.custom_provs,
                load_gateway_config=_load_gateway_config,
            )
        except Exception as exc:
            logger.debug("preflight-compression switch warning failed: %s", exc)
        return result, None

    def _switch_cached_agent_model(self, result, ctx: _ModelSwitchContext, picker: bool) -> Optional[str]:
        """In-place swap on the cached agent; returns the error reply when it failed.

        The agent rolls back to the OLD model/client and re-raises; the commit (DB, override,
        eviction, config) is aborted so the next message doesn't rebuild a broken agent.
        """
        cached_agent = self._cached_agent_for(ctx.session_key)
        if cached_agent is None:
            return None
        try:
            cached_agent.switch_model(
                new_model=result.new_model, new_provider=result.target_provider,
                api_key=result.api_key, base_url=result.base_url, api_mode=result.api_mode,
                capabilities=getattr(result, "runtime_capabilities", None),
            )
        except Exception as exc:
            logger.warning(
                "%s model switch failed for cached agent: %s", "Picker" if picker else "In-place", exc
            )
            return t(
                "gateway.model.error_prefix",
                error=t("gateway.model.err_switch_failed", model=result.new_model, error=exc, current=ctx.current_model),
            )
        return None

    async def _record_model_switch(
        self, result, ctx: _ModelSwitchContext, *, source, one_turn: bool, picker: bool
    ) -> Optional[str]:
        """Persist a committed switch: session DB, next-turn note, config write-through, override map.

        Returns the warning for a ``--global`` switch whose ``config.yaml`` write or stale-override
        cleanup failed (the switch then stays a session override), else ``None``.
        """
        from hermes_cli.model_switch import format_model_for_display
        from hermes_cli.runtime_provider_custom import route_origin

        # Persist the new model to the session DB so the dashboard shows the updated model (#34850).
        _store = getattr(self, "persistence", None)
        if _store is not None:  # so the dashboard shows the updated model
            try:
                _sess_entry = await self.async_session_store.get_or_create_session(source)
                # Typed path: consume the auto-reset flag so the next message's cleanup does not
                # wipe the override stored below.
                if not picker and getattr(_sess_entry, "was_auto_reset", False):
                    # See #48031.
                    _sess_entry.was_auto_reset = False
                await _store.aio.sessions.update_model(
                    _sess_entry.session_id, result.new_model, provider=result.target_provider,
                    base_url=result.base_url, api_mode=result.api_mode,
                )
            except Exception as exc:
                logger.debug("Failed to persist model switch to DB: %s", exc)
        # Prepended to the next user message (no system messages mid-history). Display form strips
        # opaque Palantir RID prefixes; the override map keeps the full ID for the wire.
        if not hasattr(self, "_pending_model_notes"):
            self._pending_model_notes = {}
        self._pending_model_notes[ctx.session_key] = (
            f"[Note: model was just switched from {format_model_for_display(ctx.current_model)} to "
            f"{format_model_for_display(result.new_model)} "
            f"via {result.provider_label or result.target_provider}. "
            f"{'This override applies to the next turn only. ' if one_turn else ''}"
            f"Adjust your self-identification accordingly.]"
        )
        self._session_model_overrides[ctx.session_key] = {
            "model": result.new_model, "provider": result.target_provider, "api_key": result.api_key,
            "base_url": result.base_url, "api_mode": result.api_mode,
            "route_origin": route_origin(result.target_provider, result.target_provider, result.base_url),
            # Catalog alias names carry no credential authority; only a direct alias endpoint does.
            "owns_credentials": result.alias_endpoint_applied,
            "request_overrides": dict(result.request_overrides or {}),
            "capabilities": dict(result.runtime_capabilities or {}),
        }
        if one_turn:
            # A repeated --once before the turn runs must keep the EARLIEST snapshot: the later
            # command's snapshot is the first temporary model, not the user's standing override.
            self._claim_one_turn_restore(ctx.session_key, ctx.restore_snapshot)
        elif not picker and (_otr_state := self._peek_session_state(ctx.session_key)) is not None:
            _otr_state.conversation.one_turn_restore = None
        # A --global switch has ONE durable authority: config.yaml. Write it first; on success drop
        # the session override (memory + store) — a redundant copy would shadow every later global
        # change after a restart (#100314: a stale override resumed `gpt-5.6-sol-900k` as the base
        # 272K model). On failure keep the override so the switch truthfully survives as session-only.
        global_error: Optional[str] = None
        if ctx.persist_global:
            try:
                await _persist_model_switch_to_config(result, ctx.config_path)
            except Exception as e:
                logger.warning("Failed to persist model switch: %s", e)
                global_error = t("gateway.model.err_config_not_updated", error=str(e) or type(e).__name__)
        # Precedence is session > channel_overrides > config.yaml: in a chat with a channel_overrides
        # model/provider the session override must stay, or the next turn runs the channel model.
        if ctx.persist_global and global_error is None and self._channel_override_for(source) is None:
            try:
                await self.async_session_store.set_model_override(ctx.session_key, None)
            except Exception as e:
                # Store still holds the stale copy: keep memory in agreement and report it (#100314).
                logger.warning("Failed to clear persisted session model override: %s", e)
                global_error = t("gateway.model.err_stale_override", error=e)
            else:
                self._session_model_overrides.pop(ctx.session_key, None)
        # Non-secret write-through so the override survives a restart (api_key/api_mode are
        # re-resolved on rehydration); a --once override must NOT outlive a restart.
        # Write-through the non-secret parts (model/provider/base_url) to the session store so the override
        # survives a gateway restart. api_key/api_mode are never persisted — they are re-resolved via
        # runtime provider resolution on rehydration. /model --once is intentionally EXCLUDED from the
        # write-through: a one-turn override must never survive a restart. The persisted value stays at the
        # pre-once state (the prior session override, or nothing), which is exactly what the finally-restore
        # reverts the in-memory dict to. (#29923 review defect: the original implementation wrote through,
        # so a crash before the restore rehydrated the once-model permanently.)
        elif not one_turn:
            try:
                await self.async_session_store.set_model_override(
                    ctx.session_key, self._session_model_overrides[ctx.session_key]
                )
            except Exception:
                logger.debug("Failed to persist session model override", exc_info=True)
        self._evict_cached_agent(ctx.session_key)  # next turn builds fresh from the override
        return global_error

    async def _model_switch_confirmation(
        self, result, ctx: _ModelSwitchContext, *, one_turn: bool, picker: bool,
        global_error: Optional[str] = None,
    ) -> str:
        """Confirmation text with full metadata (display form shortens opaque Palantir IDs)."""
        from gateway.run import _load_gateway_config
        from hermes_cli.model_switch import (
            effective_context_pin, format_model_for_display, resolve_display_context_length_async)

        lines = [
            t("gateway.model.switched", model=format_model_for_display(result.new_model)),
            t("gateway.model.provider_label", provider=result.provider_label or result.target_provider),
        ]
        # Provider-aware chain: Codex OAuth, Nous and profile live-catalog caps win over the raw models.dev entry.
        mi = result.model_info
        model_cfg: dict = {}
        config_ctx = None
        with contextlib.suppress(Exception):  # fail-open on config read errors
            model_cfg = _load_gateway_config().get("model", {})
            if isinstance(model_cfg, dict) and model_cfg.get("context_length") is not None:
                config_ctx = int(model_cfg["context_length"])
        if not isinstance(model_cfg, dict):
            model_cfg = {}
        base_url = result.base_url or ctx.current_base_url or ""
        # The pin applies only while the route matches the config; the number and its label use the same answer.
        config_ctx = effective_context_pin(
            config_ctx, result.new_model, result.target_provider, base_url,
            model_cfg.get("default") or model_cfg.get("model"), model_cfg.get("provider"), model_cfg.get("base_url"))
        ctx_len = await resolve_display_context_length_async(
            result.new_model, result.target_provider, base_url=base_url,
            api_key=switch_probe_key(result, ctx.current_api_key, ctx.current_base_url), model_info=mi,
            custom_providers=ctx.custom_provs, config_context_length=config_ctx,
        )
        if ctx_len:
            from agent.compaction.context_accounting import context_window_suffix
            lines.append(t("gateway.model.context_label", tokens=f"{ctx_len:,}") + context_window_suffix(
                ctx_len, config_ctx, model=result.new_model, provider=result.target_provider, base_url=base_url))
        if mi and mi.max_output:
            lines.append(t("gateway.model.max_output_label", tokens=f"{mi.max_output:,}"))
        if mi:
            lines.append(t("gateway.model.capabilities_label", capabilities=mi.format_capabilities()))
        openrouter_claude = (
            base_url_host_matches(result.base_url or "", "openrouter.ai") and "claude" in result.new_model.lower()
        )
        if not picker and (openrouter_claude or result.api_mode == "anthropic_messages"):
            lines.append(t("gateway.model.prompt_caching_enabled"))
        if result.warning_message:
            lines.append(t("gateway.model.warning_prefix", warning=result.warning_message))
        if ctx.persist_global and global_error is not None:
            # Never claim a clean global commit the disk did not take (#100314).
            lines.append(t("gateway.model.warning_prefix", warning=global_error))
            lines.append(t("gateway.model.session_only_hint"))
        elif ctx.persist_global:
            lines.append(t("gateway.model.saved_global"))
        elif one_turn:
            lines.append(t("gateway.model.next_turn_only"))
        else:
            lines.append(t("gateway.model.session_only_hint"))
        return "\n".join(lines)

    async def _commit_model_switch(
        self, result, ctx: _ModelSwitchContext, *, source, picker: bool = False
    ) -> str:
        """Apply a resolved switch (cached agent, session, config) and build the confirmation; shared
        by the typed path and the picker callback (``picker=True`` never carries --once).

        Entry for the picker / cost-confirm callbacks, which fire outside ``_handle_model_command``
        and take the switch lock themselves; the typed path already holds it."""
        async with self._model_switch_lock():
            return await self._commit_model_switch_locked(result, ctx, source=source, picker=picker)

    def _channel_override_for(self, source):
        """This chat's ``channel_overrides`` entry (model/provider), or None."""
        from gateway.run import _get_channel_override
        cfg = self._serving_channel_config(source) if source is not None else None
        if not cfg:
            return None
        return _get_channel_override(
            cfg, source.platform, str(source.chat_id) if source.chat_id else "",
            thread_id=str(source.thread_id) if getattr(source, "thread_id", None) else None,
            parent_id=str(source.parent_chat_id) if getattr(source, "parent_chat_id", None) else None,
        )

    def _model_switch_lock(self) -> asyncio.Lock:
        """Runner-wide lock over a /model command's read-resolve-commit. Slash commands bypass the busy
        guard while no agent runs, so a second /model on the same (or another) session otherwise
        interleaves with the first's store/config awaits: two ``--global`` picks left config.yaml on
        whichever thread wrote last and a ``--global`` cleanup wiped a session pick issued after it
        (#100314). Lazy: the runner is built without __init__ in tests."""
        lock = self.__dict__.get("_model_switch_lock_obj")
        if lock is None:
            lock = self.__dict__["_model_switch_lock_obj"] = asyncio.Lock()
        return lock

    def _record_switch_metrics(self, result, ctx: _ModelSwitchContext, source) -> None:
        """Slash dispatch does not install the routed profile's scope, so a multiplexed runner binds
        the owning home for the switch row and its switch_away friction."""
        from hermes_cli.observability.shared_metrics_events import record_model_switch
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override

        home = None
        if getattr(getattr(self, "config", None), "multiplex_profiles", False):
            with contextlib.suppress(Exception):
                home = self._resolve_profile_home_for_source(source)
        session_id = None
        with contextlib.suppress(Exception):
            session_id = getattr(self._cached_agent_for(ctx.session_key), "session_id", None)
        token = set_hermes_home_override(str(home)) if home else None
        try:
            record_model_switch(
                from_provider=ctx.route_provider, to_provider=result.target_provider, surface="gateway",
                from_model=ctx.current_model, session_id=session_id)
        finally:
            if token is not None:
                reset_hermes_home_override(token)

    async def _commit_model_switch_locked(self, result, ctx: _ModelSwitchContext, *, source, picker: bool) -> str:
        one_turn = False if picker else ctx.one_turn
        from gateway.session_setting_commands import defer_local_model_pick, local_authority_live
        authority, live = local_authority_live(self, source)
        level = ""
        if live is not None:
            # A local session runs its frozen policy: the owner's canonical model mutation is the
            # only commit, landing at the next turn boundary (this command is the running turn).
            if one_turn:
                return t("gateway.model.error_prefix", error=t("gateway.model.err_once_local"))
            from hermes_constants import parse_reasoning_effort
            effort = (ctx.reasoning_effort or "").strip().lower()
            level = effort if parse_reasoning_effort(effort) is not None else ""
            from hermes_cli.reasoning_persistent import persistent_rejection
            if level and persistent_rejection(level, result.target_provider, result.new_model,
                                              result.base_url, result.api_mode) is not None:
                level = ""  # GPT-6.3 Astra's Persistent does not ride onto another route
            await asyncio.to_thread(defer_local_model_pick, authority, live, result, level)
            self._record_switch_metrics(result, ctx, source)
            global_error = None
            if ctx.persist_global:
                try:
                    await _persist_model_switch_to_config(result, ctx.config_path)
                except Exception as e:
                    logger.warning("Failed to persist model switch", exc_info=True)
                    global_error = t("gateway.model.err_config_not_updated", error=str(e) or type(e).__name__)
        else:
            error = self._switch_cached_agent_model(result, ctx, picker)
            if error is not None:
                return error
            self._record_switch_metrics(result, ctx, source)
            global_error = await self._record_model_switch(
                result, ctx, source=source, one_turn=one_turn, picker=picker)
            await asyncio.to_thread(mark_switch, self, ctx.session_key, source)
        reply = await self._model_switch_confirmation(
            result, ctx, one_turn=one_turn, picker=picker, global_error=global_error,
        )
        if level:
            # Committed with the local pick: only the config write-through and the reply remain.
            saved = (ctx.persist_global and global_error is None
                     and self._save_gateway_config_key("agent.reasoning_effort", level))
            reply += "\n" + t("gateway.reasoning.set_global" if saved else "gateway.reasoning.set_session",
                              effort=level)
        elif ctx.reasoning_effort and not one_turn:
            # `/model X --reasoning <level>`: same applier as /reasoning, same scope as the pick.
            # The record step already evicted the cached agent, so the pin lands on the rebuild.
            from gateway.run import _platform_config_key
            reply += "\n" + self._apply_reasoning_selection(
                ctx.session_key, _platform_config_key(source.platform), ctx.reasoning_effort,
                persist_global=ctx.persist_global and global_error is None)
        return reply + ("\n" + t("gateway.model.local_next_turn") if live is not None else "")

    async def _send_model_picker(
        self, event: MessageEvent, source, adapter, session_key: str, listing_kwargs: dict, on_model_selected,
        profile_home=None,
    ) -> bool:
        """Send the interactive /model picker; False when nothing was sent (text fallback). *source*
        is session-key-normalized so the picker's thread metadata lands where the next turn reads."""
        from hermes_cli.model_switch_providers import list_picker_providers
        # Uncapped: each adapter bounds its own rendering (Telegram pages, Discord 75, Slack 100) and
        # shows "N more" past it; a shared cap below those hid every model past #50 (#129260).
        try:  # off-loop: listing still reads config/disk cache synchronously (#41289)
            providers = await asyncio.to_thread(list_picker_providers, include_moa=True, **listing_kwargs)
        except Exception:
            providers = []
        if not providers:
            return False
        from gateway.approval_actor import opener_authority
        on_model_selected.prompt_authority = opener_authority(event)  # only its opener (or an admin) taps it
        picker_options = {}
        if getattr(type(adapter), "supports_model_picker_catalog_reload", False):
            # Native admission can scope even a standalone command. Its refresh is keyed by that home.
            catalog_home = profile_home or get_hermes_home_override()

            def _reload_provider(slug: str) -> Optional[dict]:
                from gateway.run import _profile_runtime_scope
                from hermes_cli.models_cache_lock import wait_for_provider_models_refresh

                # The tap runs later, possibly on a shared bot serving another profile.
                scope = _profile_runtime_scope(Path(catalog_home)) if catalog_home is not None else contextlib.nullcontext()
                with scope:
                    if not wait_for_provider_models_refresh(slug, timeout=3):
                        return None
                    reload_kwargs = listing_kwargs.copy()
                    reload_kwargs["probe_current_custom_provider"] = False
                    rows = list_picker_providers(**reload_kwargs)
                    return next((row for row in rows if row["slug"] == slug), None)

            picker_options["reload_provider"] = _reload_provider
        result = await adapter.send_model_picker(
            chat_id=source.chat_id, providers=providers,
            current_model=listing_kwargs["current_model"],
            current_provider=listing_kwargs["current_provider"], session_key=session_key,
            on_model_selected=on_model_selected,
            metadata=self._thread_metadata_for_source(source, self._reply_anchor_for_event(event)),
            **picker_options,
        )
        return bool(result.success)

    async def _resolve_display_provider(self, profile_home) -> str:
        """Provider the ``/model`` listing should mark current when config.yaml has no ``model.provider``.

        The runtime resolver's auto-detect answer (env keys can out-rank a logged-in OAuth provider,
        #29285), never a placeholder: a funded OAuth login next to a dry API key must not display
        as the current route while the gateway bills the dry key (#136801). Off-loop — the detect
        reads config/env/auth store; under multiplex it runs inside the profile's scope so the
        env-key tier sees that profile's credentials."""
        from hermes_cli.auth import resolve_provider
        from hermes_cli.models_detect import stored_login_status
        from hermes_cli.runtime_provider import resolve_requested_provider

        def _detect() -> str:
            # The turn's own request order (config, then HERMES_INFERENCE_PROVIDER, else auto),
            # resolved read-only: an env-pinned provider must be named, not auto-detect's pick.
            if profile_home is None:
                return resolve_provider(resolve_requested_provider(), login_status=stored_login_status)
            from gateway.run import _profile_runtime_scope
            with _profile_runtime_scope(profile_home):
                return resolve_provider(resolve_requested_provider(), login_status=stored_login_status)

        with contextlib.suppress(Exception):
            return await asyncio.to_thread(_detect)
        return ""

    def _chosen_model_pick(self, source, session_key: str) -> dict:
        """The chat's own /model pick, live or (after a restart) as saved, without activating it: no
        credential is resolved, so reading it never renews a login. ``{}`` without one, and for a pick
        whose provider is gone, where the next turn runs on the default route."""
        from hermes_cli.models_detect import configured_route, saved_provider_is_gone
        from hermes_cli.runtime_provider import is_foreign_provider_endpoint
        pick = self._session_model_override(session_key)
        try:
            if not pick:
                store = getattr(self, "session_store", None)
                saved = store.get_model_override(session_key) if store is not None else None
                if not isinstance(saved, dict):
                    return {}
                pick = {key: saved.get(key) or "" for key in ("model", "provider", "base_url", "route_origin")}
                if is_foreign_provider_endpoint(pick["provider"], pick["base_url"]):
                    pick["base_url"] = ""  # as ``_rehydrate_session_model_override`` drops it
            if pick.get("api_key"):
                return pick  # live on this key, whatever the config says now
            if not pick.get("provider"):
                return {"model": pick["model"]} if pick.get("model") else {}  # served by the default provider
            with self._profile_scope_for_source(source):
                if saved_provider_is_gone(pick["provider"], pick.get("base_url")):
                    return {}
                return pick if pick.get("base_url") else {**pick, "base_url": configured_route(pick["provider"])["base_url"]}
        except Exception:  # health: allow BLE001 -- /model is fail-open; it shows the pick as chosen
            logger.debug("/model could not check the chat's own pick", exc_info=True)
            return pick or {}

    def _channel_route(self, source, model: str) -> dict:
        """The channel override's route laid over the configured ``model``, by the turn's own rules, key-free."""
        from gateway.run_turn_prepare import _resolve_channel_runtime
        from hermes_cli.models_detect import configured_route
        with self._profile_scope_for_source(source):
            model, route = _resolve_channel_runtime(self, source, model, {}, resolve=configured_route)
        return {**route, "model": model}

    def _switch_context(self, source, ctx: _ModelSwitchContext) -> _ModelSwitchContext:
        with self._profile_scope_for_source(source):
            return ctx.with_endpoint_key()

    async def _model_listing_reply(
        self, event: MessageEvent, ctx: _ModelSwitchContext, profile_home
    ) -> Optional[str]:
        """``/model`` with no args: interactive picker where supported, else the text list."""
        from hermes_cli.model_switch import list_authenticated_providers
        from hermes_cli.providers import get_label

        # Unset, empty or ``auto`` ``model.provider``: ``ctx.current_provider`` holds a placeholder
        # (``openrouter``, ``auto``, ``""``) — display the provider the resolver routes through instead.
        display_provider = ctx.current_provider
        if str(ctx.route_provider or "").strip().lower() in ("", "auto"):
            display_provider = await self._resolve_display_provider(profile_home) or display_provider
        listing_kwargs: dict[str, Any] = dict(
            current_provider=display_provider, current_base_url=ctx.current_base_url,
            current_model=ctx.current_model, user_providers=ctx.user_provs,
            custom_providers=ctx.custom_provs, excluded_providers=ctx.excluded_provs,
            # Chat `/model` is a read path: catalogs come from the disk cache and stale ones warm
            # in the background, and only the selected custom endpoint is probed live, so one
            # degraded provider can't stall the reply (#74003). Mirrors the GUI read path.
            non_blocking_catalogs=True, probe_custom_providers=False, probe_current_custom_provider=True,
            renew_logins=False,
        )
        adapter = self._delivery_adapter_for(ctx.source)
        if adapter is not None and getattr(type(adapter), "send_model_picker", None) is not None:
            async def _picker_switch(model_id: str, provider_slug: str) -> str:
                # The picker callback binds the raw event source (pre-normalization).
                switch_ctx = await asyncio.to_thread(self._switch_context, ctx.source, ctx)
                result, error = await self._perform_model_switch(switch_ctx, model_id, provider_slug, event.source)
                if error is not None:
                    return error
                return await self._commit_model_switch(result, switch_ctx, source=event.source, picker=True)

            async def _on_model_selected(_chat_id: str, model_id: str, provider_slug: str) -> str:
                if profile_home is None:
                    return await _picker_switch(model_id, provider_slug)
                from gateway.run import _profile_runtime_scope
                with _profile_runtime_scope(profile_home):
                    return await _picker_switch(model_id, provider_slug)

            if await self._send_model_picker(
                event, ctx.source, adapter, ctx.session_key, listing_kwargs, _on_model_selected, profile_home,
            ):
                return None  # Picker sent — adapter handles the response

        lines = [t("gateway.model.current_label", model=ctx.current_model or t("gateway.shared.unknown_value"),
                   provider=get_label(display_provider)), ""]
        try:  # off-loop: listing still reads config/disk cache synchronously (#41289)
            providers = await asyncio.to_thread(list_authenticated_providers, max_models=_TEXT_LISTING_MODELS, **listing_kwargs)
            lines.extend(_model_provider_listing_lines(providers))
        except Exception:
            pass
        lines.append(t("gateway.model.usage_switch_model"))
        lines.append(t("gateway.model.usage_switch_provider"))
        lines.append(t("gateway.model.usage_persist"))
        lines.append(t("gateway.model.usage_reset"))
        return "\n".join(lines)

    async def _model_selection_guard_reply(
        self, event: MessageEvent, ctx: _ModelSwitchContext, result
    ) -> tuple[bool, Optional[str]]:
        """Selection-guard confirmation for the typed path (pickers confirm via their own UI).

        The unified registry (cost + data-policy guards) runs off-loop — pricing lookups may hit
        models.dev on a cache miss. Returns ``(fired, reply)``; the reply is None when the platform
        rendered confirm buttons itself.
        """
        try:
            from hermes_cli.model_selection_guards import (
                combined_selection_warning, selection_context_for_agent)
            warning = await asyncio.to_thread(
                combined_selection_warning, result.new_model, provider=result.target_provider,
                base_url=result.base_url or ctx.current_base_url or "",
                api_key=switch_probe_key(result, ctx.current_api_key, ctx.current_base_url), model_info=result.model_info,
                selection_context=selection_context_for_agent(self._cached_agent_for(ctx.session_key)),
            )
        except Exception:
            warning = None
        if warning is None:
            return False, None

        async def _on_cost_confirm(choice: str) -> str:
            if choice == "cancel":
                return t("gateway.model.switch_cancelled", model=ctx.current_model or t("gateway.shared.unknown_value"))
            # "once" and "always" both proceed — selection guards have no persistent opt-out.
            return await self._commit_model_switch(result, ctx, source=ctx.source)

        _p = self._typed_command_prefix_for(event.source.platform)
        message = t("gateway.model.guard_confirm", title=warning.title, message=warning.message, prefix=_p)
        return True, await self._request_slash_confirm(
            event=event, command="model", title=warning.title, message=message, handler=_on_cost_confirm,
        )

    async def _handle_model_command(self, event: MessageEvent) -> Optional[str]:
        """Handle /model command — switch model. Taken under the switch lock BEFORE the first await so
        concurrent commands commit in issue order (see ``_model_switch_lock``)."""
        from hermes_cli.codex_runtime_switch import runtime_flag_args
        if (runtime_args := runtime_flag_args(event.get_command_args())) is not None:
            # The access gate admitted /model; the runtime write is its own ``model-runtime`` permission.
            if event.source is not None and (denied := self._check_slash_access(event.source, "model-runtime")):
                return denied
            return await self._handle_codex_runtime_command(event, args=runtime_args)
        from hermes_cli.model_switch import parse_model_switch_args
        request = parse_model_switch_args(event.get_command_args().strip())  # single-owner parser
        if request.errors:
            return f"❌ {request.error_messages()[0]}"  # gateway decoration over canonical copy
        profile_home = None
        if getattr(getattr(self, "config", None), "multiplex_profiles", False):
            profile_home = self._resolve_profile_home_for_source(event.source)
        listing = not (request.target or request.explicit_provider or request.is_reset)
        async with self._model_switch_lock():
            ctx = await self._model_switch_context(event, request, profile_home)
            if not listing:
                return await self._switch_model_locked(event, request, ctx)
        # The listing commits nothing: its catalog and endpoint reads must not hold up another chat's switch.
        return await self._model_listing_reply(event, ctx, profile_home)

    async def _model_switch_context(self, event: MessageEvent, request, profile_home) -> _ModelSwitchContext:
        """The route the chat is on now, key-free: a bare ``/model`` shows it, a switch adds the key."""
        from gateway.run import _hermes_home
        from hermes_cli.model_switch import resolve_persist_behavior

        if request.force_refresh:  # bust the disk caches and revalidate the manifest so the picker shows live data
            with contextlib.suppress(Exception):
                from hermes_cli.model_catalog import refresh_catalogs
                await asyncio.to_thread(refresh_catalogs)
        # Normalize like a message turn (Telegram DM topic recovery) before deriving the override
        # key, so the override lands under the key the next turn reads.
        # Check for session override. See #30479.
        source = await asyncio.to_thread(self._normalize_source_for_session_key, event.source)
        session_key = self._session_key_for_source(source)
        ctx = _ModelSwitchContext(
            # Gateway routing columns — forward ALL of them at CREATE time, same fix as the
            # compression-rotation bug in agent/compaction/conversation_compression.py. Without these, the branched
            # child row has NULL routing columns until switch_session() below calls
            # _record_gateway_session_peer() — a crash/kill anywhere between here and there (most plausibly
            # mid-history-copy, since each append_message call a few lines down is independently
            # best-effort) leaves the branch permanently unroutable: unreachable by chat/thread lookup, and
            # unreachable via /resume's IDOR guard too (which requires the row's chat_id/thread_id to match
            # the caller's). user_id is critical for the fallback lookup path (hermes_state.py:1994-2009)
            # that searches by the complete peer tuple when session_key doesn't match. origin_json and
            # display_name complete the identity (same shape as the reset path's db_create_kwargs in
            # gateway/session.py, #82633) so consumers that read routing/presentation data from state.db
            # (the mcp-serve plugin, mirror, channel directory) see the branch row fully formed with zero backfill gap.
            session_key=session_key,
            source=source,
            config_path=(profile_home or _hermes_home) / "config.yaml",
            persist_global=resolve_persist_behavior(
                request.is_global, request.is_session, is_once=request.is_once,
                explicit_provider=request.explicit_provider,
            ),
            one_turn=request.is_once,
            reasoning_effort=request.reasoning_effort,
            restore_snapshot=self._snapshot_session_model_override(session_key) if request.is_once else None,
        )
        ctx.read_config()
        if request.is_reset:
            return ctx
        # Turn precedence: session /model > channel_overrides > config.yaml.
        # The channel's full route as the turn resolves it, so a config-backed endpoint (custom) survives.
        # Only read here: no login is renewed, on the channel's route or the chat's own.
        ctx.apply_override(await asyncio.to_thread(self._channel_route, source, ctx.current_model))
        ctx.under_pick = (ctx.current_provider, ctx.current_model, ctx.current_base_url)
        ctx.apply_override(await asyncio.to_thread(self._chosen_model_pick, source, session_key))
        return ctx

    async def _switch_model_locked(self, event: MessageEvent, request, ctx: _ModelSwitchContext) -> Optional[str]:
        """``/model <name>`` and ``/model reset``, under the switch lock."""
        if request.is_reset:
            return await self._handle_model_reset(event, ctx)
        source = ctx.source
        ctx = await asyncio.to_thread(self._switch_context, source, ctx)
        result, error = await self._perform_model_switch(ctx, request.target, request.explicit_provider, source)
        if error is not None:
            return error
        guard_fired, guard_reply = await self._model_selection_guard_reply(event, ctx, result)
        if guard_fired:
            return guard_reply
        return await self._commit_model_switch_locked(result, ctx, source=source, picker=False)

    def _channel_default_route(self, source, config_path) -> tuple[str, str]:
        """``(model, provider)`` this chat runs with no session override: channel_overrides, else the
        owning profile's config.yaml (read from *config_path*: slash dispatch runs outside the routed
        profile's scope on a multiplexed runner)."""
        from gateway.run import _load_gateway_config, _resolve_gateway_model
        cfg = _load_gateway_config(config_path=config_path) or {}
        model_cfg = cfg.get("model")
        provider = str(model_cfg.get("provider") or "") if isinstance(model_cfg, dict) else ""
        channel = self._channel_override_for(source)
        if channel is not None and channel.model:
            return channel.model, channel.provider or ""
        return _resolve_gateway_model(cfg), "" if provider.lower() == "auto" else provider

    async def _handle_model_reset(self, event: MessageEvent, ctx: _ModelSwitchContext) -> Optional[str]:
        """``/model reset``: drop this session's /model override (memory, store and any armed
        ``--once`` restore) so the next turn resolves channel_overrides > config.yaml again. The
        transcript is kept; before this the only way off a persisted override was ``/new``."""
        source, session_key = ctx.source, ctx.session_key
        default_model, default_provider = await asyncio.to_thread(
            self._channel_default_route, source, ctx.config_path)
        from gateway.session_setting_commands import local_authority_live
        if local_authority_live(self, source)[1] is not None:
            # A local session runs a frozen policy with no override tier: reset is a session-scoped
            # pick of the configured default, committed by the owner like any typed /model.
            ctx.persist_global = False
            result, error = await self._perform_model_switch(ctx, default_model, default_provider, source)
            if error is not None:
                return error
            return await self._commit_model_switch_locked(result, ctx, source=source, picker=False)
        # A restart leaves the persisted override unloaded until first use: load it, or the reply
        # says "none active" while the store resurrects it on the next message.
        await asyncio.to_thread(self._rehydrate_session_model_override, session_key)
        previous = self._session_model_overrides.pop(session_key, None)
        if (_otr_state := self._peek_session_state(session_key)) is not None:
            _otr_state.conversation.one_turn_restore = None
        try:
            await self.async_session_store.set_model_override(session_key, None)
        except Exception:
            logger.warning("Failed to clear persisted session model override", exc_info=True)
        shown = default_model or t("gateway.shared.unknown_value")
        if previous is None:
            return t("gateway.model.reset_none", model=shown)
        from hermes_cli.model_switch import format_model_for_display
        _store = getattr(self, "persistence", None)
        if _store is not None:  # the dashboard's session-model column (#34850)
            try:
                entry = await self.async_session_store.get_or_create_session(source)
                await _store.aio.sessions.update_model(entry.session_id, default_model, provider=default_provider or None)
            except Exception:
                logger.debug("Failed to persist model reset to DB", exc_info=True)
        if not hasattr(self, "_pending_model_notes"):
            self._pending_model_notes = {}
        self._pending_model_notes[session_key] = (
            f"[Note: the session model override was cleared; model changed from "
            f"{format_model_for_display(previous.get('model') or '')} back to the default "
            f"{format_model_for_display(default_model)}. Adjust your self-identification accordingly.]")
        self._evict_cached_agent(session_key)  # next turn builds from the default route
        await asyncio.to_thread(mark_switch, self, session_key, source)
        return t("gateway.model.reset_done", model=format_model_for_display(shown))

    # -------------------------------------------------- usage-window limit: one-tap switch

    def _schedule_usage_limit_offer(self, event: MessageEvent, limit: dict, *, session_key: str = "",
                                    generation: Optional[int] = None) -> None:
        """After a usage-window refusal's reply: offer the plan's recommended model as a button where the
        platform already has quick-choice buttons, else one line of text.

        Runs as the adapter's post-delivery callback, so the offer always lands under the reply (the reply
        is sent after this turn returns). The tap switches this session only (never the default) and
        re-sends the refused message, like /retry. No credits button in a chat: anyone in the room could
        spend the owner's credits, so the Portal is named instead. Hermes never switches on its own."""
        try:
            adapter = self._delivery_adapter_for(event.source) if event.source is not None else None
            register = getattr(adapter, "register_post_delivery_callback", None)
            if session_key and callable(register):
                register(session_key, lambda: self._offer_usage_limit_switch(event, limit, generation),
                         generation=generation)
                return
            self._track_background_task(self._offer_usage_limit_switch(event, limit, generation))
        except Exception:
            logger.debug("usage-limit offer scheduling failed", exc_info=True)

    async def _offer_usage_limit_switch(self, event: MessageEvent, limit: dict,
                                        generation: Optional[int] = None) -> None:
        from agent.plan_limits import limit_next_steps_from_payload
        try:
            suggestions = [s for s in (limit.get("suggestions") or []) if isinstance(s, dict) and s.get("model")]
            source = event.source
            if source is None:
                return
            prefix = self._typed_command_prefix_for(source.platform)
            adapter = self._delivery_adapter_for(source)
            session_key = self._session_key_for_source(source)
            if suggestions and adapter is not None and getattr(type(adapter), "send_choice_picker", None) is not None:
                async def _on_choice(_chat_id: str, value: str) -> str:
                    if generation is not None and self._usage_limit_offer_is_stale(session_key, generation):
                        # A newer turn ran since the refusal: /retry would re-run that one, not the refused one.
                        return t("platform.discord.picker.choice_expired")
                    return await self._accept_usage_limit_switch(
                        event, value, offer=None if generation is None else (session_key, generation))

                choices = [{"value": str(s["model"]),
                            "label": t("gateway.usage_limit.switch_choice", model=str(s.get("label") or s["model"]),
                                       note=str(s.get("note") or "")),
                            "is_current": False} for s in suggestions]
                if await self._try_send_choice_picker(
                        event, session_key, title=t("gateway.usage_limit.picker_title"), choices=choices,
                        on_choice_selected=_on_choice):
                    return
            text = limit_next_steps_from_payload(limit, model_command=f"{prefix}model", topup_command=None, portal=True)
            if adapter is not None and text:
                await adapter.send(source.chat_id, text, metadata=self._reply_metadata(event))
        except Exception:
            logger.debug("usage-limit offer failed", exc_info=True)

    def _usage_limit_offer_is_stale(self, session_key: str, generation: int) -> bool:
        """True once the session has started a newer run than the refused one. Fails open (not stale)."""
        try:
            return int(self._session_state(session_key).persistent.run_generation) != int(generation)
        except (AttributeError, KeyError, TypeError, ValueError):
            return False

    async def _accept_usage_limit_switch(self, event: MessageEvent, model_id: str, *,
                                         offer: Optional[tuple[str, int]] = None) -> str:
        """The tap: switch this session to *model_id* on Nous, then re-send the refused message.
        ``offer`` is the refused turn's ``(session_key, run_generation)``."""
        from gateway.run import _hermes_home
        source = await asyncio.to_thread(self._normalize_source_for_session_key, event.source)
        session_key = self._session_key_for_source(source)
        profile_home = None
        if getattr(getattr(self, "config", None), "multiplex_profiles", False):
            profile_home = self._resolve_profile_home_for_source(event.source)
        ctx = _ModelSwitchContext(session_key=session_key, source=source,
                                  config_path=(profile_home or _hermes_home) / "config.yaml", persist_global=False)

        async def _switch() -> str:
            ctx.read_config()
            ctx.apply_override(self._session_model_overrides.get(session_key, {}))
            result, error = await self._perform_model_switch(ctx, model_id, "nous", event.source)
            if error is not None:
                return error
            return await self._commit_model_switch(result, ctx, source=event.source, picker=True)

        before = self._session_model_overrides.get(session_key)
        if profile_home is None:
            reply = await _switch()
        else:
            from gateway.run import _profile_runtime_scope
            with _profile_runtime_scope(profile_home):
                reply = await _switch()
        after = self._session_model_overrides.get(session_key)
        switched = after is not None and after is not before and after.get("provider") == "nous"
        if switched:
            # Only after the switch landed (an error reply leaves the override unchanged). Exactly a typed /retry from the same sender (rewinds the refused turn, runs the message
            # again, and the adapter delivers the reply). Called directly, the re-run's reply would be
            # returned to nobody.
            self._track_background_task(self._dispatch_usage_limit_retry(event, offer))
        return reply

    async def _dispatch_usage_limit_retry(self, event: MessageEvent, offer: Optional[tuple[str, int]] = None) -> None:
        from gateway.platforms.event import MessageType
        adapter = self._delivery_adapter_for(event.source)
        # Re-checked here, with no await before the /retry: the switch awaited model resolution, and a
        # turn that ran meanwhile is what /retry would rewind. The switch itself stands.
        if adapter is None or (offer is not None and self._usage_limit_offer_is_stale(*offer)):
            return
        try:
            await adapter.handle_message(MessageEvent(
                text="/retry", message_type=MessageType.TEXT, source=event.source,
                raw_message=event.raw_message, channel_prompt=event.channel_prompt))
        except Exception:
            logger.debug("usage-limit retry dispatch failed", exc_info=True)

    # -------------------------------------------------- /codex-runtime, /personality

    async def _handle_codex_runtime_command(self, event: MessageEvent, args: Optional[str] = None) -> str:
        """Handle /codex-runtime and ``/model --runtime`` (``args`` = what follows the flag); a real change
        evicts the cached agent so the new api_mode applies on the next message (avoids prompt-cache
        invalidation mid-session)."""
        from hermes_cli import codex_runtime_switch as crs

        if args is None:
            args = event.get_command_args() if event else ""
        new_value, errors = crs.parse_args(args.strip())
        if errors:
            return "❌ " + "\n❌ ".join(errors)
        try:
            from hermes_cli.config import load_config, save_config
        except Exception as exc:
            return t("gateway.codex_runtime.config_load_failed", error=exc)
        result = crs.apply(
            load_config(), new_value, persist_callback=(save_config if new_value is not None else None),
        )
        if result.success and new_value is not None and result.requires_new_session:
            try:
                self._evict_cached_agent(self._session_key_for_source(event.source))
            except Exception:
                logger.debug("could not evict cached agent after codex-runtime change", exc_info=True)
        return f"{'✓' if result.success else '✗'} {result.message}"

    async def _handle_personality_command(self, event: MessageEvent) -> str:
        """Handle /personality — list or set a personality (hermes_cli.personality owns the state)."""
        from gateway.run import _load_gateway_config
        from hermes_cli.personality import (
            active_personality_name,
            available_personalities,
            describe_personality,
            persist_personality,
            resolve_personality,
        )

        args = event.get_command_args().strip()
        try:
            config = _load_gateway_config()
        except Exception:
            config = {}
        personalities = available_personalities(config)
        if not args:
            current = active_personality_name(config)
            lines = [t("gateway.personality.header"), t("gateway.personality.none_option")]
            for name, prompt in personalities.items():
                marker = " ✓" if name == current else ""
                lines.append(
                    t("gateway.personality.item", name=f"{name}{marker}", preview=describe_personality(prompt))
                )
            lines.append(t("gateway.personality.usage"))
            return "\n".join(lines)
        try:
            name, _new_prompt = resolve_personality(args, config)
        except ValueError:
            available = ", ".join(styled(n, "code") for n in ("none", *personalities))
            return t("gateway.personality.unknown", name=args.lower(), available=available)
        # Persists the selection only (never agent.system_prompt, a user-owned overlay) into the
        # routed profile's config.yaml; the next turn re-resolves the prompt — no process-global state.
        if not persist_personality(name):
            return t("gateway.personality.save_failed", error=t("gateway.personality.err_config_write"))
        if not name:
            return t("gateway.personality.cleared")
        return t("gateway.personality.set_to", name=name)

    # ----------------------------------------------------------- /reasoning, /fast

    def _save_gateway_config_key(self, key_path: str, value) -> bool:
        """Save a dot-separated key to config.yaml (shared by /reasoning, /fast and their pickers)."""
        from gateway.slash_commands import _nested_dict
        from gateway.run import _gateway_config_home
        from hermes_cli.config import read_user_config_raw
        config_path = _gateway_config_home() / "config.yaml"
        try:
            user_config = read_user_config_raw(config_path)  # raw: never persist merged defaults
            *parents, leaf = key_path.split(".")
            _nested_dict(user_config, *parents)[leaf] = value
            atomic_config_write(config_path, user_config)
            return True
        except Exception as e:
            logger.error("Failed to save config key %s: %s", key_path, e)
            return False

    def _set_reasoning_override(self, session_key: str, value) -> None:
        """Store (or clear with None) the session reasoning override and drop the cached agent."""
        self._set_session_reasoning_override(session_key, value)
        self._evict_cached_agent(session_key)

    def _reasoning_route(self, session_key: str) -> tuple:
        """``(provider, model, api_mode, base_url)`` this session's /reasoning applies to: the session
        /model override over config.yaml's model block (fail-open on config read errors)."""
        from gateway.run import _load_gateway_config
        from hermes_cli.codex_runtime_switch import get_current_runtime
        _session_route = ((getattr(self, "_session_model_overrides", {}) or {}).get(session_key) or {})
        _model_cfg = {}
        with contextlib.suppress(Exception):
            _model_cfg = _load_gateway_config(config_path=getattr(self, "config_path", None)).get("model", {}) or {}
        if not isinstance(_model_cfg, dict):
            _model_cfg = {}
        return (
            _session_route.get("provider") or _model_cfg.get("provider"),
            _session_route.get("model") or _model_cfg.get("default") or _model_cfg.get("model"),
            _session_route.get("api_mode") or get_current_runtime({"model": _model_cfg}),
            _session_route.get("base_url") if _session_route else _model_cfg.get("base_url"),
        )

    def _apply_reasoning_selection(
        self, session_key: str, platform_key: str, value: str, persist_global: bool = False, *, resolved_route=None,
    ) -> str:
        """Apply a /reasoning argument (typed or picked) and return the reply."""
        from hermes_constants import parse_reasoning_effort

        value = (value or "").strip().lower()
        from gateway.session_setting_commands import local_live_for_route
        live = local_live_for_route(self, session_key)
        show = _REASONING_DISPLAY_TOGGLES.get(value)
        if show is not None:  # per-platform display toggle
            self._show_reasoning = show
            if live is not None:
                live.show_reasoning = show  # what this local session's viewers stream (config.get show_reasoning)
            self._save_gateway_config_key(f"display.platforms.{platform_key}.show_reasoning", show)
            key = "gateway.reasoning.display_set_on" if show else "gateway.reasoning.display_set_off"
            return t(key, platform=platform_key)
        if value == "reset":
            if persist_global:
                return t("gateway.reasoning.reset_global_unsupported")
            self._set_session_reasoning_override(session_key, None)
            self._reasoning_config = self._load_reasoning_config()
            self._evict_cached_agent(session_key)
            return t("gateway.reasoning.reset_done")

        parsed = parse_reasoning_effort(value)
        if parsed is None:
            return t("gateway.reasoning.unknown_arg", arg=value)
        from hermes_cli.reasoning_persistent import is_persistent, persistent_rejection
        if is_persistent(value):  # GPT-6.3 Astra only: refuse it on every other route
            if resolved_route is None:
                provider, model, api_mode, base_url = self._reasoning_route(session_key)
            else:
                provider, model, base_url, api_mode = resolved_route
            if (refusal := persistent_rejection(value, provider, model, base_url, api_mode)) is not None:
                return f"⚠️ {refusal}"
        self._reasoning_config = parsed
        if persist_global:
            if self._save_gateway_config_key("agent.reasoning_effort", value):
                # A local session runs its frozen level, not config.yaml's: it takes the level too.
                self._set_reasoning_override(session_key, parsed if live is not None else None)
                return t("gateway.reasoning.set_global", effort=value)
            self._set_reasoning_override(session_key, parsed)
            return t("gateway.reasoning.set_global_save_failed", effort=value)
        self._set_reasoning_override(session_key, parsed)
        return t("gateway.reasoning.set_session", effort=value)

    async def _try_send_choice_picker(
        self, event: MessageEvent, session_key: str, title: str, choices: list, on_choice_selected,
    ) -> bool:
        """Send an interactive choice picker when the adapter *type* supports it (the /model gate);
        a failed send returns False (text fallback) instead of erroring."""
        adapter = self._delivery_adapter_for(event.source)
        if adapter is None or getattr(type(adapter), "send_choice_picker", None) is None:
            return False
        from gateway.approval_actor import opener_authority
        on_choice_selected.prompt_authority = opener_authority(event)  # only its opener (or an admin) taps it
        try:
            result = await adapter.send_choice_picker(
                chat_id=event.source.chat_id, title=title, choices=choices, session_key=session_key,
                on_choice_selected=on_choice_selected, metadata=self._reply_metadata(event),
            )
            return bool(getattr(result, "success", False))
        except Exception as e:
            logger.warning("send_choice_picker failed, falling back to text: %s", e)
            return False

    async def _handle_reasoning_command(self, event: MessageEvent) -> Optional[str]:
        """Handle /reasoning command — manage reasoning effort and display toggle."""
        from gateway.run import _platform_config_key

        raw_args = event.get_command_args().strip()
        args, persist_global = self._parse_reasoning_command_args(raw_args)
        profile_home = None
        if getattr(getattr(self, "config", None), "multiplex_profiles", False):
            profile_home = self._resolve_profile_home_for_source(event.source)
        # Normalize (Telegram DM topic recovery) so the override key matches the next turn's.
        # See #30479.
        _reasoning_source = await asyncio.to_thread(self._normalize_source_for_session_key, event.source)
        session_key = self._session_key_for_source(_reasoning_source)
        self._show_reasoning = self._load_show_reasoning()
        from gateway.session_setting_commands import local_live
        if (_live := local_live(self, event.source)) is not None:
            self._show_reasoning = getattr(_live, "show_reasoning", None) is True
        # Effective model (session /model override wins) so per-model reasoning_overrides display.
        _session_model = str(
            ((getattr(self, "_session_model_overrides", {}) or {}).get(session_key) or {}).get("model") or ""
        )
        self._reasoning_config = self._resolve_session_reasoning_config(
            source=event.source, session_key=session_key, model=_session_model,
        )
        platform_key = _platform_config_key(event.source.platform)
        if args:  # typed path — same applier the picker uses
            return self._apply_reasoning_selection(session_key, platform_key, args, persist_global=persist_global)
        rc = self._reasoning_config
        # Labels tell the truth about the route: a Hermes-internal step (``ultra``) that the wire
        # clamps is shown as "ultra (sends max on this route)" instead of a distinct level (#61634).
        from agent.reasoning_effort import effort_display_label, offered_effort_levels
        from agent.codex_service_tiers import prime_catalog_efforts
        _route = self._reasoning_route(session_key)
        await asyncio.to_thread(prime_catalog_efforts, _route[0], _route[1], _route[3])
        if rc is None:
            level, current_effort = t("gateway.reasoning.level_default"), "medium"
        elif rc.get("enabled") is False:
            level, current_effort = t("gateway.reasoning.level_disabled"), "none"
        else:
            current_effort = rc.get("effort", "medium")
            level = effort_display_label(current_effort, *_route)
        _levels = offered_effort_levels(_route[0], _route[1], _route[3], _route[2])
        display_state = t("gateway.reasoning.display_on") if self._show_reasoning else t("gateway.reasoning.display_off")
        _rs_state = self._peek_session_state(session_key)
        has_session_override = _rs_state is not None and _rs_state.conversation.reasoning_override is not None
        scope = t("gateway.reasoning.scope_session") if has_session_override else t("gateway.reasoning.scope_global")

        async def _on_reasoning_choice(_chat_id: str, value: str) -> str:
            def _apply() -> str:
                return self._apply_reasoning_selection(
                    session_key, platform_key, value, persist_global=persist_global,
                )

            if profile_home is None:
                return _apply()
            # Picker taps arrive after the command's profile scope has exited.
            from gateway.run import _profile_runtime_scope
            with _profile_runtime_scope(profile_home):
                return _apply()

        picker_sent = await self._try_send_choice_picker(
            event,
            session_key,
            title=t("gateway.reasoning.picker_title", level=level, scope=scope, display=display_state),
            choices=[
                {"value": "none", "label": t("gateway.reasoning.choice_none"), "is_current": current_effort == "none"},
                *({"value": lv, "label": effort_display_label(lv, *_route), "is_current": lv == current_effort}
                  for lv in _levels[1:]),
                *({"value": v, "label": t(f"gateway.reasoning.choice_{v}"), "is_current": False}
                  # `reset` clears the session override, which --global refuses as unsupported.
                  for v in (("show", "hide") if persist_global else ("reset", "show", "hide"))),
            ],
            on_choice_selected=_on_reasoning_choice,
        )
        if picker_sent:
            return None  # Picker sent — adapter handles the response
        return t("gateway.reasoning.status", level=level, scope=scope, display=display_state,
                 levels="|".join(_levels))

    def _apply_fast_selection(self, session_key: str, value: str, persist: bool = False) -> str:
        """Apply a /fast argument (typed or picked) and return the reply."""
        selection = _FAST_SELECTIONS.get(value)
        if selection is None:
            return t("gateway.fast.unknown_arg", arg=value)
        tier, saved_value, label_key = selection
        label = t(label_key) if label_key else value.upper()
        self._service_tier = tier
        from gateway.session_setting_commands import local_live_for_route
        if persist and self._save_gateway_config_key("agent.service_tier", saved_value):
            if local_live_for_route(self, session_key) is not None:
                # A local session runs its frozen tier, not config.yaml's: it takes the tier too.
                self._set_session_service_tier_override(session_key, tier)
            else:
                self._set_session_service_tier_override(session_key, None, clear=True)  # global wins
            self._evict_cached_agent(session_key)
            return t("gateway.fast.saved", label=label)
        # Session override — also the fallback after a failed config write (as /reasoning --global).
        self._set_session_service_tier_override(session_key, tier)
        self._evict_cached_agent(session_key)
        return t("gateway.fast.session_only", label=label)

    async def _handle_fast_command(self, event: MessageEvent) -> Optional[str]:
        """Handle /fast — the CLI Priority Processing toggle; session-scoped unless ``--global``
        (persists agent.service_tier, parity with /model)."""
        from agent.fast_mode import FAST_ARG_ALIASES, service_tier_word
        from gateway.run import _load_gateway_config, _resolve_gateway_model

        # The /reasoning parser strips --global (any position) and normalizes unicode dashes.
        args, persist_global = self._parse_reasoning_command_args(event.get_command_args().strip().lower())
        # Normalized like /model and /reasoning (#30479): the tier override must land under the key
        # the next turn reads, and the eligibility check must see that turn's route.
        source = await asyncio.to_thread(self._normalize_source_for_session_key, event.source)
        session_key = self._session_key_for_source(source)
        self._service_tier = self._resolve_session_service_tier(session_key=session_key)
        user_config = _load_gateway_config()
        try:
            # Off the loop: credential resolution can refresh an OAuth token, as the turn does.
            model, runtime = await asyncio.to_thread(
                self._resolve_session_agent_runtime, source=source, session_key=session_key, user_config=user_config)
        except Exception:
            # No usable route at all (the turn fails too): judge the configured model alone.
            model, runtime = _resolve_gateway_model(user_config), {}
        if not _fast_route_supports(model, runtime):
            return t("gateway.fast.not_supported")
        args = FAST_ARG_ALIASES.get(args, args)
        from agent.codex_service_tiers import ultrafast_offered
        ultrafast = ultrafast_offered(model, provider=runtime.get("provider"), base_url=runtime.get("base_url"),
                                      access_token=runtime.get("api_key"))
        if args == "ultrafast" and not ultrafast:
            return t("gateway.fast.ultrafast_not_supported", model=model)
        if args and args != "status":
            return self._apply_fast_selection(session_key, args, persist=persist_global)
        mode = service_tier_word(self._service_tier)
        status = {"fast": t("gateway.fast.status_fast"), "normal": t("gateway.fast.status_normal")}.get(mode, mode)

        async def _on_fast_choice(_chat_id: str, value: str) -> str:
            return self._apply_fast_selection(session_key, value, persist=persist_global)

        picker_sent = await self._try_send_choice_picker(
            event,
            session_key,
            title=t("gateway.fast.picker_title", mode=status),
            choices=[
                {"value": v, "label": t(f"gateway.fast.choice_{v}"), "is_current": mode == v}
                for v in ("fast", "normal", "auto", "cold", *(("ultrafast",) if ultrafast else ()))
            ],
            on_choice_selected=_on_fast_choice,
        )
        if picker_sent:
            return None  # Picker sent — adapter handles the response
        return t("gateway.fast.status", mode=status)
