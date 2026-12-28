"""Native extensions carrying ready background data on fresh tool results.

Providers receive live, same-thread agent/message objects. They cannot run in an
isolated plugin host. Core owns persistence and error classification; providers
own preparation, admission fields, receipt settlement and rollback. A captured
provider survives unload/reload until its turn's cleanup has run.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
import logging
from typing import Any

from agent.provider_base import ProviderBase
from agent.provider_registry import ProviderRegistry

logger = logging.getLogger(__name__)


class ToolResultCarrierProvider(ProviderBase):
    """Optional native carrier methods; register through ``ctx``.

    ``prepare`` may mutate only the fresh complete tool-result tail and returns
    provider-owned state. ``settle`` is always called after the real flush, with
    its exact result (False on a raised flush). A true result alone is not a
    receipt: inspect the persisted row marker and carrier identity too.
    ``release`` must retain uncertain claims for retry, never drop ownership.
    ``row_fields`` returns admission-only write fields, not transcript metadata.
    ``prepare_reservation`` may perform I/O; its returned synchronous predicate
    receives earlier queue events under the routing lock and must be memory-only.
    None means unrecognized/unavailable; False from a recognized predicate means
    this event is not reserved (including recognized older-turn timing hints).
    """

    delivery_modes: Mapping[str, str] = {}

    def prepare(self, agent, messages, *, storage_env=None, budget_config=None) -> Any:
        return None

    def settle(self, agent, messages, state, *, flush_result) -> None:
        return None

    def release(self, agent, messages, *, turn_id) -> None:
        return None

    def row_fields(self, agent, message) -> dict:
        return {}

    def prepare_reservation(self, agent, event) -> Callable[[list[dict]], bool] | None:
        return None


_registry = ProviderRegistry(label="Tool result carrier", provider_cls=ToolResultCarrierProvider,
                             logger=logger)
snapshot_registration = _registry.snapshot_registration
restore_registration = _registry.restore_registration


def register_tool_result_carrier(name, provider, *, scope=None) -> None:
    if name != provider.name.strip():
        raise ValueError("Carrier registration name must match provider.name")
    modes = provider.delivery_modes
    if not isinstance(modes, Mapping) or any(
        not isinstance(mode, str) or not mode or mode != mode.strip().lower()
        or mode == "after_turn" or not isinstance(description, str)
        for mode, description in modes.items()
    ):
        raise ValueError("Carrier delivery_modes must map non-stock normalized modes to descriptions")
    _registry.register(provider, scope=scope)


def delivery_modes() -> dict[str, str]:
    """Modes advertised for newly built schemas in the current profile only."""
    modes = {"after_turn": "Deliver between turns after the parent's current work finishes."}
    for provider in _registry.list_providers():
        modes.update(provider.delivery_modes)
    return modes


def _turn_providers(agent) -> tuple[ToolResultCarrierProvider, ...]:
    turn_id = str(getattr(agent, "_active_turn_id", "") or "")
    previous = getattr(agent, "_tool_result_carrier_snapshot", None)
    if previous is not None and previous[0] == turn_id:
        return previous[1]
    providers = tuple(_registry.list_providers())
    agent._tool_result_carrier_snapshot = (turn_id, providers)
    # Retain generations, not a turn-sized history: uncertain provider claims can
    # outlive a turn, and unload must not remove the owner needed to settle them.
    owners = list(getattr(agent, "_tool_result_carrier_owners", ()))
    for provider in providers:
        if not any(owner is provider for owner in owners):
            owners.append(provider)
    agent._tool_result_carrier_owners = owners
    return providers


def row_fields(agent, message) -> dict:
    fields = {}
    for provider in _turn_providers(agent):
        additions = provider.row_fields(agent, message)
        if not isinstance(additions, dict):
            raise TypeError("Carrier row_fields must return a dict")
        if fields.keys() & additions.keys():
            raise ValueError("Conflicting carrier admission fields")
        fields.update(additions)
    return fields


def _release_provider(provider, agent, messages, *, turn_id) -> None:
    try:
        provider.release(agent, messages, turn_id=turn_id)
    except Exception:
        logger.exception("Carrier %s cleanup failed; its owner is retained", provider.name)


def release(agent, messages, *, turn_id) -> None:
    """Run retained provider cleanup even after disable/reload; fail open to fallback."""
    providers: list[ToolResultCarrierProvider] = list(getattr(agent, "_tool_result_carrier_owners", ()))
    for provider in _turn_providers(agent):
        if not any(owner is provider for owner in providers):
            providers.append(provider)
    for provider in reversed(providers):
        _release_provider(provider, agent, messages, turn_id=turn_id)


def prepare_reservation(agent, event):
    """Capture all interested predicates outside the queue's routing reservation."""
    callbacks = []
    for provider in _turn_providers(agent):
        try:
            callback = provider.prepare_reservation(agent, event)
            if callback is not None:
                if not callable(callback):
                    raise TypeError("Carrier reservation must be synchronous callable or None")
                callbacks.append(callback)
        except Exception:
            logger.exception("Carrier %s reservation preparation failed", provider.name)
    if not callbacks:
        return None
    return lambda earlier: any(callback(earlier) for callback in callbacks)


def completed_tool_batch_size(messages: list) -> int:
    """Return the size of a complete, not-yet-checked tool-result tail."""

    if not messages or not isinstance(messages[-1], dict):
        return 0
    tail = messages[-1]
    if (tail.get("role") != "tool" or tail.get("_external_input_boundary_checked")
            or tail.get("_db_persisted") is True):
        return 0

    start = len(messages) - 1
    while start >= 0 and isinstance(messages[start], dict) and messages[start].get("role") == "tool":
        start -= 1
    if start < 0 or not isinstance(messages[start], dict):
        return 0
    assistant = messages[start]
    if assistant.get("role") != "assistant" or not assistant.get("tool_calls"):
        return 0

    expected_ids: list[str] = []
    for call in assistant.get("tool_calls") or []:
        call_id = call.get("id") if isinstance(call, dict) else getattr(call, "id", None)
        if not call_id:
            return 0
        expected_ids.append(str(call_id))
    actual_ids = [
        str(message.get("tool_call_id") or "")
        for message in messages[start + 1 :]
        if isinstance(message, dict) and message.get("role") == "tool"
    ]
    if not expected_ids or len(actual_ids) != len(expected_ids):
        return 0
    if len(set(expected_ids)) != len(expected_ids) or set(actual_ids) != set(expected_ids):
        return 0
    return len(actual_ids)


def persist_tool_progress(agent, messages, *, stage, storage_env=None, budget_config=None, allow_carrier=True) -> bool:
    """Enclose the real core flush with a stable provider snapshot and receipt settlement."""
    prepared = []
    flush_result = False
    try:
        if (allow_carrier and not getattr(agent, "_persist_disabled", False)
                and getattr(agent, "_session_db", True) is not None
                and (providers := _turn_providers(agent))
                and completed_tool_batch_size(messages)):
            for provider in providers:
                try:
                    state = provider.prepare(agent, messages, storage_env=storage_env, budget_config=budget_config)
                    prepared.append((provider, state))
                except Exception:
                    logger.exception("Carrier %s preparation failed", provider.name)
                    _release_provider(provider, agent, messages,
                                      turn_id=str(getattr(agent, "_active_turn_id", "") or ""))
            messages[-1]["_external_input_boundary_checked"] = True
        flush_result = agent._flush_messages_to_session_db(messages)
        if flush_result is False:
            agent._incremental_persistence_failed = True
            if getattr(agent, "_last_persistence_error_cause", None) is None:
                agent._last_persistence_error_cause = "unknown"
        return flush_result is not False
    except Exception as exc:
        from storage_errors import classify_persistence_error
        agent._incremental_persistence_failed = True
        agent._last_persistence_error_cause = classify_persistence_error(exc)
        logger.warning("Incremental tool-call persistence failed after %s: %s", stage, exc, exc_info=True)
        return False
    finally:
        for provider, state in reversed(prepared):
            try:
                provider.settle(agent, messages, state, flush_result=flush_result)
            except Exception:
                logger.exception("Carrier %s settlement failed; retaining cleanup owner", provider.name)
                release(agent, messages, turn_id=str(getattr(agent, "_active_turn_id", "") or ""))


class BackgroundEventServices:
    """Host-owned queue, receipts and formatting for native carrier providers.

    Resolve properties under the caller's bound profile. No SQLite or worker RPC
    implementation crosses into plugins. Process receipts are the host's existing
    in-memory delivery service; delegation receipts use the durable authority.
    """

    @property
    def process_registry(self):
        from terminal_backends.process_registry import process_registry
        return process_registry

    @property
    def process_delivery(self):
        from tools import process_completion_delivery
        return process_completion_delivery

    @property
    def profile_home(self):
        from hermes_constants import get_hermes_home
        return get_hermes_home()

    def load_config(self):
        from hermes_cli.config_effective import load_user_config_effective
        return load_user_config_effective()

    def delegation_claim(self, event, consumer):
        from agent.subagents.background import claim_event_delivery
        return claim_event_delivery(event, consumer)

    def delegation_complete(self, event, token):
        from agent.subagents.background import complete_event_delivery
        return complete_event_delivery(event, token)

    def delegation_release(self, event, token):
        from agent.subagents.background import release_event_delivery
        return release_event_delivery(event, token)

    def delegation_renew(self, event, token):
        from agent.subagents.background import renew_event_delivery
        return renew_event_delivery(event, token)

    def delegation_state(self, event):
        from agent.subagents.background import get_event_delivery_state
        return get_event_delivery_state(event)

    def delegation_claim_status(self, event, token):
        from agent.subagents.background import get_event_delivery_claim_status
        return get_event_delivery_claim_status(event, token)

    def take_ready(self, queue, timeout):
        from agent.completion_notices.awaiting import take_ready
        return take_ready(queue, timeout)

    def release_ready(self, events):
        from agent.completion_notices.awaiting import release
        return release(events)

    def format_delegation(self, event):
        from agent.completion_notices.rendering import _format_async_delegation
        return _format_async_delegation(event)

    def format_process_batch(self, events, registry):
        from agent.completion_notices.rendering import ProcessNotificationBatch, format_process_notification
        notifications = tuple((event, text) for event in events if (text := format_process_notification(event)) is not None)
        return ProcessNotificationBatch(notifications).render(registry)

    @property
    def persisted_output_tag(self):
        from tools.results import PERSISTED_OUTPUT_TAG
        return PERSISTED_OUTPUT_TAG

    def persist_output(self, **kwargs):
        from tools.results import maybe_persist_tool_result
        return maybe_persist_tool_result(**kwargs)

    def propagate_context_to_thread(self, callback):
        from tools.context import propagate_context_to_thread
        return propagate_context_to_thread(callback)


background_events = BackgroundEventServices()
