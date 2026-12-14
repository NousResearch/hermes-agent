#!/usr/bin/env python3
"""Build the plugin SDK contract index and reference pages without importing the host.

Run from any directory. Use --check in CI. Keep semantics beside the selectors:
registry membership alone cannot tell us which producer consumes a callback result.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = Path("apps/docs/content/en/developer-guide/plugins/sdk")
MANIFEST = Path("hermes_cli/data/sdk_contracts.json")


@dataclass(frozen=True)
class Callback:
    event: str
    dispatch: str
    locality: str
    when: str
    role: str = "observer"
    result: str = "None"
    reducer: str = "Ignore returns."
    continuation: str | None = None
    deprecated: bool = False


# In lifecycle order within a phase, not a guarantee of cross-hook ordering.
HOOKS = {
    "Sessions and history": {
        "on_session_open": Callback(
            "SessionOpened",
            "bounded",
            "data",
            "A local session opens for creation or resume. Overlapping opens can coalesce; the first turn has its own wait budget.",
        ),
        "on_session_start": Callback(
            "SessionStarted",
            "bounded",
            "data",
            "Hermes builds a fresh prompt with persistence enabled. Reconnecting to a session need not rebuild its prompt.",
        ),
        "post_compaction": Callback(
            "Compacted",
            "bounded",
            "data",
            "History compaction committed. Use the live session ID; a previous ID is present only after rotation. Token counts can be absent.",
        ),
        "on_session_end": Callback(
            "TurnEnded",
            "bounded",
            "data",
            "A turn ends or an interrupted session is cleaned up. The `InterruptedCleanup` variant may lack a turn ID. Do not count these as unique sessions.",
        ),
        "on_session_finalize": Callback(
            "SessionClosing",
            "inline",
            "data",
            "A session reaches a boundary or closes. Gateway delivery is best effort.",
            "contribution",
            "Notice | None",
            "Collect every nonblank notice in registration order. Trim and display separately; notices cannot veto closure.",
        ),
        "on_session_reset": Callback(
            "SessionReset",
            "inline",
            "data",
            "A new session replaces the previous one. Not every reset reports both old and new IDs.",
        ),
        "on_session_delete": Callback(
            "SessionsDeleted",
            "inline",
            "projection",
            "Sessions were removed. A retention pass can report several IDs together. A directory label is not permission to read files.",
        ),
    },
    "Gateway and commands": {
        "on_gateway_startup": Callback(
            "GatewayStarted",
            "inline",
            "data",
            "The gateway finished initializing its platform adapters and is starting background services.",
        ),
        "gateway_platform_event": Callback(
            "PlatformEvent",
            "inline",
            "projection",
            "A platform emits an authorized, normalized event. Interpret the payload by platform and event type, not as an adapter object.",
        ),
        "pre_gateway_dispatch": Callback(
            "Inbound",
            "awaited",
            "owner-local",
            "A message arrives. Messaging ingress can run before sender authorization; do not assume a trusted identity or session.",
            "decision+transform",
            "Skip | RewriteText | Allow | None",
            "First recognized action wins. An explicit allow ends selection, unlike a decline. Rewriting to empty text is valid.",
        ),
        "post_gateway_admission": Callback(
            "Admitted",
            "awaited-bounded",
            "projection",
            "An eligible message has been admitted to its profile, possibly before durable commit.",
            "decision",
            "Handled | None",
            "The first handled result consumes the message, even without a reply. Otherwise normal dispatch continues.",
        ),
        "pre_command": Callback(
            "CommandSeen",
            "bounded",
            "projection",
            "A recognized slash command reaches canonical dispatch. Messaging gateway dispatch honors decisions; local CLI surfaces still observe only. Busy-agent shortcuts may bypass this hook.",
            "decision",
            "Allow | Block | CommandHandled | CommandRewrite | None",
            "Block wins over handled and rewrite. Handled short-circuits with a reply. Rewrite updates command or raw arguments. Returning `None` or `Allow()` lets dispatch continue unchanged.",
        ),
        "agent_loop_stopped": Callback(
            "LoopStopped",
            "inline",
            "data",
            "The gateway interrupts a running agent. This is not a guarantee that all background work has stopped.",
        ),
    },
    "Turns and replies": {
        "pre_llm_call": Callback(
            "TurnInput",
            "bounded",
            "projection",
            "Hermes assembles turn input, not each provider retry. Context accompanies the user message rather than editing the system prompt.",
            "decision+transform",
            "BlockTurn | AddContext | None",
            "The first nonblank veto wins. Otherwise Hermes joins context contributions in order, separated by blank lines.",
        ),
        "pre_verify": Callback(
            "VerifyStop",
            "bounded",
            "projection",
            "The agent edited code and is about to finish, below the verification nudge limit.",
            "decision",
            "ContinueTurn | None",
            "The first nonblank continuation message keeps the turn going. Without one this check lets it finish.",
        ),
        "transform_llm_output": Callback(
            "ReplyReady",
            "bounded",
            "projection",
            "A final reply is ready for persistence or recovery. Only this selector supports `hold_stream=True`.",
            "transform",
            "ReplaceReply | None",
            'First nonempty string wins. Decline with `None`, not `ReplaceReply("")`. A held turn snapshots all transforms. Clean declines retain the original; failure without a winner withholds it.',
        ),
        "post_llm_call": Callback(
            "TurnReply",
            "bounded",
            "owner-local",
            "A nonempty, uninterrupted reply reaches finalization after transformation with persistence enabled. This is not an API attempt counter.",
        ),
    },
    "Model and auxiliary requests": {
        "pre_api_request": Callback(
            "ApiSending",
            "bounded",
            "projection",
            "A main request has passed request middleware. An execution wrapper can still change what reaches the provider.",
        ),
        "post_api_request": Callback(
            "ApiReceived",
            "bounded",
            "owner-local",
            "A main response has been normalized. Read usage when present; absence does not mean zero tokens.",
        ),
        "api_request_error": Callback(
            "ApiFailed",
            "bounded",
            "projection",
            "Hermes reports an attempt error or refusal before recovery. A response and a later refusal may concern the same attempt.",
        ),
        "transform_api_error_classification": Callback(
            "ClassifyFailure",
            "inline",
            "owner-local",
            "A failed call needs a recovery classification. Keep provider error details out of logs.",
            "decision+transform",
            "Classification | None",
            "First valid reason wins. Omitted recovery hints differ from false. Declines defer to the provider and then built-in classification.",
        ),
        "pre_auxiliary_call": Callback(
            "AuxSending",
            "bounded",
            "projection",
            "An auxiliary task such as titling starts a physical attempt. Scheduled work may have no parent turn.",
        ),
        "post_auxiliary_call": Callback(
            "AuxFinished",
            "bounded",
            "projection",
            "An auxiliary attempt returns, errors or is cancelled. A returned stream is not a final token; usage may still be unavailable.",
        ),
    },
    "Streaming and live activity": {
        "on_stream_start": Callback(
            "StreamStarted",
            "stream-queue",
            "data",
            "A streaming attempt begins. Start and delta queues drain independently.",
            deprecated=True,
        ),
        "on_stream_delta": Callback(
            "StreamDelta",
            "stream-queue",
            "projection",
            "Visible text arrives. Reasoning deltas require explicit opt-in. Observers cannot edit what is displayed.",
            deprecated=True,
        ),
        "on_stream_end": Callback(
            "StreamEnded",
            "stream-queue",
            "projection",
            "The attempt returns or encounters an error. Its text can differ from the final transformed reply.",
            deprecated=True,
        ),
        "on_interim_message": Callback(
            "InterimMessage",
            "stream-queue",
            "projection",
            "An interim message is selected for delivery. Check whether it already streamed before displaying it again.",
        ),
        "on_room_member_activity": Callback(
            "RoomActivity",
            "stream-queue",
            "projection",
            "A room member emits a live message, tool, request or error event. Correlate by room, thread and member; this is not the durable room log.",
        ),
    },
    "Tools and transcription": {
        "pre_tool_call": Callback(
            "ToolProposed",
            "guard",
            "projection",
            "A proposed call reaches policy evaluation. Each callback sees the proposal, not earlier returned patches.",
            "decision+transform",
            "ToolBlock | RequestApproval | ModifyArgs | None",
            "Collect first, then apply shallow patches in order until the first valid block. A block beats the first approval request. Requesting approval never grants it.",
        ),
        "on_tool_start": Callback(
            "ToolStarted",
            "bounded",
            "projection",
            "An authorized call is about to run. Use this instead of a guard for metrics. It does not guarantee completion.",
        ),
        "transform_terminal_output": Callback(
            "TerminalOutput",
            "bounded",
            "projection",
            "Terminal output has been annotated but not yet truncated.",
            "transform",
            "ReplaceOutput | None",
            "First string wins, including an empty string. Subsequent length and cleanup rules still apply.",
        ),
        "post_tool_call": Callback(
            "ToolFinished",
            "bounded",
            "projection",
            "A call produced an outcome. Blocked or failed calls can arrive without a start. Use the result transform to change text.",
        ),
        "transform_tool_result": Callback(
            "ToolResultReady",
            "bounded",
            "projection",
            "A result is headed for model context after outcome observers. Early returns can bypass this step.",
            "transform",
            "ReplaceResult | None",
            "First string wins, including empty. All declines preserve the original result.",
        ),
        "pre_transcription": Callback(
            "Transcribing",
            "inline",
            "projection",
            "The speech provider is selected but has not yet run. The recording and provider are fixed.",
            "transform",
            "TranscriptionOverrides | None",
            "Last string wins independently for model, language and prompt. Empty language or prompt clears it. Provider prompt limits still apply.",
        ),
    },
    "Approvals and human input": {
        "pre_approval_request": Callback(
            "ApprovalRequested",
            "inline",
            "projection",
            "An approval is being evaluated. Automatic and coalesced decisions need not display a prompt.",
        ),
        "post_approval_response": Callback(
            "ApprovalReported",
            "inline",
            "projection",
            "An approval outcome is reported, including timeouts or cancellation. Do not assume one response per request notification.",
        ),
        "on_human_input_request": Callback(
            "HumanWaitStarted",
            "inline",
            "projection",
            "Hermes starts waiting for a person. Track this wait by its own request ID, not an approval or prompt ID.",
        ),
        "on_human_input_resolved": Callback(
            "HumanWaitEnded",
            "inline",
            "projection",
            "A wait ends. The outcome describes how it ended, not what the person entered.",
        ),
        "on_session_prompt": Callback(
            "PromptOpened",
            "prompt-queue",
            "projection",
            "The session owner opens a prompt for viewers. Parameters are redacted. Observing an ID does not grant permission to answer.",
        ),
        "on_session_prompt_settled": Callback(
            "PromptSettled",
            "prompt-queue",
            "data",
            "The owner removes or settles a prompt. Match by prompt ID and session; the answer is not included.",
        ),
    },
    "Delegation and skills": {
        "subagent_start": Callback(
            "ChildRequested",
            "inline",
            "projection",
            "The parent requests a child run after attaching it. Execution and a matching stop are not guaranteed.",
        ),
        "subagent_stop": Callback(
            "ChildFinished",
            "inline",
            "projection",
            "The parent finalizes a child result. Tool history summarizes activity rather than exposing a raw trace.",
        ),
        "on_skill_lifecycle": Callback(
            "SkillChanged",
            "inline",
            "data",
            "A skill operation such as loading, creating, patching or archiving succeeds. This is not a filesystem watch.",
        ),
        "post_curator_run": Callback(
            "CuratorFinished",
            "inline",
            "projection",
            "A curator pass saved both reports. A scheduled attempt alone does not emit this event.",
        ),
    },
    "Kanban tasks and workers": {
        "kanban_task_claimed": Callback(
            "TaskClaimed",
            "transition",
            "data",
            "The dispatcher claimed a task. The worker has not necessarily started.",
            deprecated=True,
        ),
        "on_kanban_worker_spawned": Callback(
            "WorkerSpawned",
            "transition",
            "projection",
            "A worker PID was recorded. Keep the callback short: the dispatcher can still hold the board lock.",
            deprecated=True,
        ),
        "on_kanban_task_updated": Callback(
            "TaskUpdated",
            "transition",
            "data",
            "A task edit committed outside the claim, complete and block transitions. Changed fields are names, not new values.",
            deprecated=True,
        ),
        "kanban_task_completed": Callback(
            "TaskCompleted",
            "transition",
            "projection",
            "A completion committed. Treat the optional summary as handoff data, not a command.",
            deprecated=True,
        ),
        "kanban_task_blocked": Callback(
            "TaskBlocked",
            "transition",
            "projection",
            "A task entered the blocked state. Reporting a reason does not schedule a retry.",
            deprecated=True,
        ),
        "on_kanban_worker_exited": Callback(
            "WorkerExited",
            "transition",
            "data",
            "A sweep detected a worker exit. Worker status and task completion are distinct.",
            deprecated=True,
        ),
        "on_kanban_worker_stale_claim": Callback(
            "StaleClaim",
            "transition",
            "data",
            "An expired claim was reclaimed. Extending the claim of a live worker does not count.",
            deprecated=True,
        ),
        "on_kanban_dispatch_tick": Callback(
            "DispatchTick",
            "transition",
            "owner-local",
            "A dispatch pass finished outside the board lock. Distinguish a skipped lock from an idle board and a productive pass.",
            deprecated=True,
        ),
    },
}

MIDDLEWARE = {
    "Request rewrites": {
        "tool_request": Callback(
            "ToolRequest",
            "sync-chain",
            "projection",
            "Shape effective arguments before tool checks. Compare `args` with `original_args` to distinguish a prior rewrite from model input.",
            "rewrite",
            "ReplaceArgs | None",
            "Replace the entire argument mapping. Later handlers see the replacement. Preserve unrelated keys explicitly.",
        ),
        "llm_request": Callback(
            "ModelRequest",
            "sync-chain",
            "owner-local",
            "Adjust one model request before attempt accounting and `pre_api_request`. Treat provider-specific options as optional.",
            "rewrite",
            "ReplaceRequest | None",
            "Replace the request, not individual fields. Later handlers see the new request and can still inspect the original.",
        ),
    },
    "Execution wrappers": {
        "tool_execution": Callback(
            "ToolExecution",
            "sync-nested",
            "continuation",
            "Wrap one tool dispatch. The managed route can run authorization inside the continuation; direct calls can run it before entry.",
            "around",
            "Forward[ToolValue] | Return[ToolValue]",
            "Return the downstream result or provide a tool result. A short circuit skips the wrapped work. Never use a wrapper as an approval decision.",
            continuation="Next[Arguments, ToolValue]",
        ),
        "llm_execution": Callback(
            "ModelExecution",
            "sync-nested",
            "continuation",
            "Wrap a single model attempt, not a turn. A retry receives its own continuation. Native clients stay with the provider.",
            "around",
            "Forward[ResponseView] | Return[ResponseView]",
            "Forward the downstream response or supply a supported response value. A stream is not a completed reply.",
            continuation="Next[RequestView, ResponseView]",
        ),
    },
}

# Payload fields, excluding the common hook presence metadata. A field may be absent
# on a particular producer; these are completion hints, not required constructor arguments.
EVENT_FIELDS = {
    "SessionOpened": "session_id platform reason",
    "SessionStarted": "session_id model platform",
    "Compacted": "session_id old_session_id kind reason before_tokens after_tokens messages_removed",
    "TurnEnded": (
        "session_id task_id turn_id model platform completed failed interrupted turn_exit_reason "
        "reason"
    ),
    "SessionClosing": "session_id platform reason",
    "SessionReset": "session_id platform reason old_session_id new_session_id",
    "SessionsDeleted": "session_id reason profile deleted_ids",
    "GatewayStarted": "platforms extra",
    "PlatformEvent": "platform event_type payload_view",
    "Inbound": "ingress_variant source_view message_id text kind media_descriptors reply_ref",
    "Admitted": "session_key platform source_view message_id text",
    "CommandSeen": "surface command alias_used args_raw session_key platform",
    "LoopStopped": "session_key platform reason invalidation_reason",
    "TurnInput": (
        "session_id task_id turn_id model platform user_message conversation_history "
        "is_first_turn parent_session_id sender_id"
    ),
    "VerifyStop": "session_id platform model coding attempt final_response changed_paths",
    "ReplyReady": "response_text session_id turn_id model platform",
    "TurnReply": (
        "session_id task_id turn_id model platform user_message assistant_response "
        "conversation_history review_signals"
    ),
    "ApiSending": (
        "session_id task_id turn_id model platform api_request_id provider api_mode "
        "api_call_count started_at user_message conversation_history retry_count request_messages "
        "system_prompt message_count tool_count approx_input_tokens request_char_count max_tokens "
        "middleware_trace request_preview"
    ),
    "ApiReceived": (
        "session_id task_id turn_id model platform api_request_id provider api_mode "
        "api_call_count started_at ended_at first_chunk_at api_duration finish_reason "
        "message_count response_model response_preview usage context_length assistant_message "
        "assistant_content_chars assistant_tool_call_count moa_references"
    ),
    "ApiFailed": (
        "session_id task_id turn_id model platform api_request_id provider api_mode "
        "api_call_count started_at ended_at api_duration status_code retry_count max_retries "
        "retryable reason error request_preview"
    ),
    "ClassifyFailure": (
        "provider model status_code error_type error_code message body_preview approx_tokens "
        "context_length num_messages"
    ),
    "AuxSending": (
        "session_id task_id turn_id model platform api_request_id provider api_mode "
        "api_call_count started_at aux_task retry_count streaming message_count plugin_id "
        "request_messages system_prompt tool_count approx_input_tokens request_char_count "
        "max_tokens request_preview"
    ),
    "AuxFinished": (
        "session_id task_id turn_id model platform api_request_id provider api_mode "
        "api_call_count started_at aux_task retry_count streaming message_count plugin_id "
        "ended_at api_duration error error_type finish_reason response_model usage "
        "response_preview assistant_content_chars assistant_tool_call_count"
    ),
    "StreamStarted": "session_id turn_id iteration model provider surface",
    "StreamDelta": "session_id turn_id iteration model provider surface kind delta",
    "StreamEnded": "session_id turn_id iteration model provider surface final_text finished error",
    "InterimMessage": "session_id turn_id iteration model provider surface text already_streamed",
    "RoomActivity": "room_id thread_id member_id turn_id task_id execution_generation kind seq payload_view",
    "ToolProposed": (
        "tool_name args task_id session_id tool_call_id turn_id api_request_id conversation_id "
        "middleware_trace"
    ),
    "ToolStarted": (
        "tool_name args task_id session_id tool_call_id turn_id api_request_id conversation_id "
        "middleware_trace"
    ),
    "TerminalOutput": "command output returncode env_type task_id tool_call_id",
    "ToolFinished": (
        "tool_name args task_id session_id tool_call_id turn_id api_request_id conversation_id "
        "middleware_trace result duration_ms status error_type error_message"
    ),
    "ToolResultReady": (
        "tool_name args task_id session_id tool_call_id turn_id api_request_id conversation_id "
        "result duration_ms status error_type error_message"
    ),
    "Transcribing": "provider model language prompt source",
    "ApprovalRequested": (
        "session_key surface command description pattern_key pattern_keys session_id turn_id "
        "tool_call_id coalesced request_id"
    ),
    "ApprovalReported": (
        "session_key surface command description pattern_key pattern_keys session_id turn_id "
        "tool_call_id coalesced request_id choice decided_by cancelled"
    ),
    "HumanWaitStarted": "request_id kind session_id session_key platform prompt",
    "HumanWaitEnded": "request_id kind session_id session_key platform prompt outcome",
    "PromptOpened": "session_id kind prompt_id execution_generation redacted_params",
    "PromptSettled": "session_id kind prompt_id execution_generation reason",
    "ChildRequested": (
        "parent_session_id parent_turn_id child_session_id child_role parent_subagent_id "
        "child_subagent_id child_goal"
    ),
    "ChildFinished": (
        "parent_session_id parent_turn_id child_session_id child_role child_summary child_status "
        "tool_call_history duration_ms"
    ),
    "SkillChanged": "action skill_name provenance task_id session_id use_count reused reuse_after_patch",
    "CuratorFinished": "dry_run",
    "TaskClaimed": "profile_name board task_id assignee run_id",
    "WorkerSpawned": "profile_name board task_id assignee run_id worker_pid",
    "TaskUpdated": "profile_name board task_id assignee run_id changed_fields",
    "TaskCompleted": "profile_name board task_id assignee run_id summary",
    "TaskBlocked": "profile_name board task_id assignee run_id reason",
    "WorkerExited": (
        "profile_name board task_id assignee run_id worker_pid exit_kind exit_code outcome "
        "retry_status"
    ),
    "StaleClaim": "profile_name board task_id assignee run_id worker_pid heartbeat_stale retry_status",
    "DispatchTick": "profile_name board dry_run outcome result",
    "ToolRequest": (
        "task_id session_id turn_id api_request_id middleware_trace tool_name args original_args "
        "tool_call_id conversation_id"
    ),
    "ModelRequest": (
        "task_id session_id turn_id api_request_id middleware_trace request original_request "
        "platform model provider endpoint_label api_mode api_call_count"
    ),
    "ToolExecution": (
        "task_id session_id turn_id api_request_id middleware_trace tool_name args original_args "
        "tool_call_id conversation_id route"
    ),
    "ModelExecution": (
        "task_id session_id turn_id api_request_id middleware_trace request original_request "
        "platform model provider endpoint_label api_mode api_call_count"
    ),
}


@dataclass(frozen=True)
class NativeBinding:
    activation: str
    offline_test: str
    discovery: str = "PluginManager"


@dataclass(frozen=True)
class Provider:
    interface: str
    legacy: str
    registration: str
    purpose: str
    protocol_members: str = ""
    native: NativeBinding | None = None


PROVIDERS = {
    "tts": Provider(
        "TTSProvider",
        "agent.tts_provider:TTSProvider",
        "register_tts_provider",
        "Write speech to the supplied path and return that path. Raise on failure. Built-ins and command providers take precedence.",
        native=NativeBinding(
            "tts.provider",
            "Stub the speech client. Call `synthesize` with text and a temporary output path; check the returned path and audio bytes.",
        ),
    ),
    "transcription": Provider(
        "TranscriptionProvider",
        "agent.transcription_provider:TranscriptionProvider",
        "register_transcription_provider",
        "Return a mapping with `success`, `transcript` and `provider`. Built-ins take precedence.",
        native=NativeBinding(
            "stt.provider",
            "Pass a local audio fixture to `transcribe` with a fake client. On client failure, assert `success` is false, `error` is set and `transcript` is empty.",
        ),
    ),
    "browser": Provider(
        "BrowserProvider",
        "agent.browser_provider:BrowserProvider",
        "register_browser_provider",
        "Supply a browser in cloud mode. Keep the session ID under `bb_session_id` even for another vendor.",
        native=NativeBinding(
            "browser.cloud_provider",
            "Fake the remote service. Check `create_session` returns `cdp_url` and `bb_session_id`, then exercise `close_session` and `emergency_cleanup` with that ID.",
        ),
    ),
    "delegation": Provider(
        "DelegationProvider",
        "agent.delegation_provider:DelegationProvider",
        "register_delegation_provider",
        "Choose a route for each delegated task. Hermes owns spawning, limits and cancellation.",
        native=NativeBinding(
            "delegation.backend",
            "Call `route_task` with a sample task and profile settings. Check the returned overrides or `{}` to inherit the parent route.",
        ),
    ),
    "terminal_env": Provider(
        "TerminalEnvironmentProvider",
        "agent.terminal_env_provider:TerminalEnvironmentProvider",
        "register_terminal_environment_provider",
        "Choose a non-built-in name using lowercase letters, digits and underscores. Describe where commands run and clean up there.",
        native=NativeBinding(
            "terminal.backend",
            "Use a fake runner. Call `create_environment` with `cwd`, `timeout` and `task_id`; check the working directory and cleanup without launching a shell.",
        ),
    ),
    "memory": Provider(
        "MemoryProvider",
        "agent.memory_provider:MemoryProvider",
        "register_memory_provider",
        "Create a fresh instance for each agent. Bind profile data during initialization, not at module scope.",
        native=NativeBinding(
            "memory.provider",
            "Register twice. Initialize the two instances with different session IDs and temporary profile directories, check that recall is isolated, then call `shutdown` on both.",
            discovery="memory category loader",
        ),
    ),
    "context_engine": Provider(
        "ContextEngineProtocol",
        "agent.context_engine:ContextEngine",
        "register_context_engine",
        "Track token usage and propose a shorter message history. Keep compression state independent between agents.",
        "name update_from_response should_compress compress",
    ),
    "image_gen": Provider(
        "ImageGenProviderProtocol",
        "agent.image_gen_provider:ImageGenProvider",
        "register_image_gen_provider",
        "Generate or edit an image. Advertise supported reference images and model capabilities before accepting a request.",
        "name is_available list_models default_model capabilities generate",
    ),
    "video_gen": Provider(
        "VideoGenProviderProtocol",
        "agent.video_gen_provider:VideoGenProvider",
        "register_video_gen_provider",
        "Generate video from a prompt and optional references. Report supported durations, aspect ratios and resolution options accurately.",
        "name is_available list_models default_model capabilities generate",
    ),
    "web_search": Provider(
        "WebSearchProviderProtocol",
        "agent.web_search_provider:WebSearchProvider",
        "register_web_search_provider",
        "Advertise search and page extraction separately. A search-only backend should not claim extraction support.",
        "name is_available supports_search supports_extract search extract",
    ),
    "secret_source": Provider(
        "SecretSourceProtocol",
        "agent.secret_sources.base:SecretSource",
        "register_secret_source",
        "Fetch values for the supplied profile. The host applies the result. Never include secret values in errors or logs.",
        "name api_version fetch",
    ),
    "cron_providers": Provider(
        "CronSchedulerProtocol",
        "cron.scheduler_provider:CronScheduler",
        "register_cron_scheduler",
        "Trigger routines and respond to schedule changes. The host owns execution and delivery. Honor the stop signal.",
        "name is_available start stop on_jobs_changed",
    ),
    "computer_use": Provider(
        "ComputerUseProviderProtocol",
        "tools.computer_use.backend:ComputerUseProvider",
        "register_computer_use_provider",
        "Create the selected backend with the requested permission mode. Keep readiness checks separate from backend start and stop.",
        "name create_backend is_available doctor",
    ),
    "model_provider": Provider(
        "ModelProviderProfileProtocol",
        "providers.base:ProviderProfile",
        "register_provider",
        "Describe a model route, aliases and client options. Preserve the existing profile discovery path, authentication behavior and transport defaults.",
        "name api_mode base_url aliases create_client build_extra_body",
    ),
}

# Supporting types have stable identities too, but are not provider role selectors.
PROVIDER_TYPES = {
    "base": (
        "agent.provider_base:ProviderBase",
        "Shared provider name, display label and setup metadata.",
    ),
    "catalog": (
        "agent.provider_base:CatalogProviderBase",
        "Model listing, default model and availability for catalog providers.",
    ),
    "transcription_stream_session": (
        "agent.transcription_provider:TranscriptionStreamSession",
        "Feed audio chunks to one transcription session, then finalize it.",
    ),
    "delegation_route_error": (
        "agent.delegation_provider:DelegationRouteError",
        "Report an invalid child route instead of silently choosing another one.",
    ),
    "recall_status": (
        "agent.memory_provider:RecallStatus",
        "Describe memory recall status separately from the recalled text.",
    ),
}


def parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))


def registry(path: Path, name: str) -> set[str]:
    """Read literal registries and the named string constants used by middleware."""
    constants = {}
    for node in parse(path).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
        elif isinstance(node, ast.AnnAssign):
            target = node.target
        else:
            continue
        if not isinstance(target, ast.Name):
            continue
        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            constants[target.id] = node.value.value
        if target.id == name and isinstance(node.value, ast.Set):
            return {
                constants[item.id]
                if isinstance(item, ast.Name)
                else ast.literal_eval(item)
                for item in node.value.elts
            }
    raise ValueError(f"Cannot read {name} from {path}")


def validate_selectors(root: Path) -> None:
    for source, key, groups in (
        ("plugins.py", "VALID_HOOKS", HOOKS),
        ("middleware.py", "VALID_MIDDLEWARE", MIDDLEWARE),
    ):
        live = registry(root / "hermes_cli" / source, key)
        names = [name for group in groups.values() for name in group]
        documented = set(names)
        if live != documented or len(names) != len(documented):
            raise ValueError(
                f"{key} must have one descriptor per name: missing {sorted(live - documented)}, "
                f"obsolete {sorted(documented - live)}, duplicates {len(names) - len(documented)}"
            )


def classes(path: Path) -> dict[str, ast.ClassDef]:
    return {c.name: c for c in parse(path).body if isinstance(c, ast.ClassDef)}


def members(cls: ast.ClassDef) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    return {
        item.name: item
        for item in cls.body
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
        and not item.name.startswith("_")
    }


def abstract_members(name: str, definitions: dict[str, ast.ClassDef]) -> list[str]:
    cls = definitions[name]
    required = set()
    for base in cls.bases:
        if isinstance(base, ast.Name) and base.id in definitions:
            required.update(abstract_members(base.id, definitions))
    for method, node in members(cls).items():
        if any(
            ast.unparse(d).split(".")[-1] == "abstractmethod"
            for d in node.decorator_list
        ):
            required.add(method)
        else:
            required.discard(method)
    return sorted(required)


def provider_classes(root: Path) -> dict[str, ast.ClassDef]:
    # A compatibility module can define a class directly or re-export the SDK class.
    references = [p.legacy for p in PROVIDERS.values()] + [
        ref for ref, _ in PROVIDER_TYPES.values()
    ]
    modules = {ref.split(":")[0] for ref in references}
    definitions = {}
    for module in sorted(modules):
        definitions.update(
            classes(root.joinpath(*module.split(".")).with_suffix(".py"))
        )
    for module in ("_spi_base", "providers"):
        path = root / "hermes_sdk" / f"{module}.py"
        if path.exists():
            definitions.update(classes(path))
    for ref in references:
        if ref.split(":")[1] not in definitions:
            raise ValueError(f"Missing provider definition: {ref}")
    return definitions


def provider_contracts(
    root: Path, context: set[str], public: set[str]
) -> tuple[dict, dict]:
    definitions = provider_classes(root)
    providers = {}
    for role, spec in PROVIDERS.items():
        module, legacy_type = spec.legacy.split(":")
        specialized = bool(spec.protocol_members)
        if spec.registration not in context and role not in {
            "cron_providers",
            "computer_use",
            "model_provider",
        }:
            raise ValueError(f"Missing PluginContext.{spec.registration}")
        registration = (
            f"ctx.{spec.registration}(provider)"
            if role != "model_provider"
            else "register_provider(profile)"
        )
        native = spec.native
        availability = (
            {"placement": "native provider", "discovery": native.discovery, "activation": native.activation}
            if native else {"placement": "documented public API", "activation": "host selection"}
        )
        providers[role] = {
            "id": f"plugins.providers.{role}",
            "role": role,
            "selector": f"hermes_sdk.providers.{spec.interface}",
            "sdk_provider_role": role,
            "kind": "protocol" if specialized else "abstract-base",
            "status": "ga" if native else "transitional",
            "factory_binding": f"bind_{role}" if native else None,
            "offline_test": native.offline_test if native else None,
            "members": sorted(spec.protocol_members.split())
            if specialized
            else abstract_members(legacy_type, definitions),
            "description": spec.purpose,
            "availability": availability,
            "legacy": {
                "type": spec.legacy,
                "listed_import": module in public or spec.legacy in public,
                "registration": registration,
            },
        }
    supporting = {}
    for key, (ref, purpose) in PROVIDER_TYPES.items():
        name = ref.split(":")[1]
        supporting[key] = {
            "id": f"plugins.providers.{key}",
            "selector": f"hermes_sdk.providers.{name}",
            "legacy": {"type": ref},
            "description": purpose,
            "abstract_members": abstract_members(name, definitions),
        }
    return providers, supporting


def callbacks(kind: str, groups: dict[str, dict[str, Callback]]) -> dict:
    result = {}
    for phase, group in groups.items():
        for name, spec in group.items():
            selector = f"{kind}.{name}"
            method = "on" if kind == "hooks" else spec.role
            registrar = "register_hook" if kind == "hooks" else "register_middleware"
            sync_only = kind == "middleware" or spec.dispatch == "stream-queue"
            result[name] = {
                "id": f"plugins.{selector}",
                "phase": phase,
                "selector": selector,
                "binding": f"@plugin.{method}({selector})",
                "role": spec.role,
                "deprecated": spec.deprecated,
                "dispatch": spec.dispatch,
                "event_type": spec.event,
                "parameters": [spec.event, spec.continuation]
                if spec.continuation
                else [spec.event],
                "event_fields": EVENT_FIELDS[spec.event].split(),
                "result_type": spec.result,
                "reducer": spec.reducer,
                "description": spec.when,
                "availability": {
                    "placement": "native",
                    "locality": spec.locality,
                    "callback": "sync" if sync_only else "sync or async",
                },
                "legacy": {
                    "name": name,
                    "registration": f'ctx.{registrar}("{name}", callback)',
                },
            }
    return result


def catalog(root: Path) -> dict:
    validate_selectors(root)
    context = set(
        members(classes(root / "hermes_cli/plugins_context.py")["PluginContext"])
    )
    required = {
        "register_hook",
        "register_middleware",
        "register_tool",
        "get_config",
        "set_config",
        "state",
    }
    if not required <= context:
        raise ValueError(f"Missing PluginContext members: {sorted(required - context)}")
    api = json.loads(
        (root / "hermes_cli/data/plugin_api.json").read_text(encoding="utf-8-sig")
    )
    public = {entry for group in api["groups"] for entry in group["entries"]}
    providers, supporting = provider_contracts(root, context, public)
    hooks_map = callbacks("hooks", HOOKS)
    return {
        "schema_version": 1,
        "namespace": "hermes_sdk",
        "hooks": hooks_map,
        "deprecated_hooks": sorted(name for name, item in hooks_map.items() if item["deprecated"]),
        "middleware": callbacks("middleware", MIDDLEWARE),
        "providers": providers,
        # Platform is a manifest kind, not an SDK role. Include both manifest aliases.
        "transitional_kinds": sorted(
            {role for role, entry in providers.items() if entry["status"] == "transitional"}
            | {"platform", "model-provider", "web"}
        ),
        "transitional_policy": "Use the documented public API until concrete host adapters ship in a follow-up PR.",
        "provider_types": supporting,
        "legacy_bindings": {
            "ctx.register_tool": "plugin.tool",
            "ctx.get_config": "current().settings.get",
            "ctx.set_config": "current().settings.set",
            "ctx.state": "current().state",
        },
    }


HOOK_INTRO = """Use `@plugin.on` for a point in the lifecycle. Choose an observer for metrics,
a decision for policy, or a transform for a replacement. For an operation that
must run *around* another call, use [middleware](./middleware-reference.md).

```python
from hermes_sdk import Plugin, current, hooks, middleware

plugin = Plugin("report-review")


@plugin.on(hooks.pre_tool_call)
def review(event: hooks.ToolProposed) -> hooks.ToolAction | None:
    if event.tool_name == "publish_report" and event.args.get("public") is True:
        return hooks.RequestApproval(message="Publish this report?", rule_key="publish")
    return None


@plugin.on(hooks.on_tool_start)
def remember(event: hooks.ToolStarted) -> None:
    if event.tool_name == "publish_report":
        current().state.set("last_action", "publish_report")


register = plugin.register
```

## Reading a contract

- **Inputs.** Types are in `hermes_sdk.hooks`. One immutable event describes one
  delivery. The field lists show available attributes, not a promise that every
  producer supplies every value. Check `event.present` for presence and
  `event.empty_ids` for empty identifiers. Never infer a session from a task ID.
- **Results.** Observers return `None`. On other hooks `None` declines; it does
  not approve, block or replace anything. Hermes collects results in registration
  order before choosing a winner. A first-wins rule does not stop later callbacks
  from running. Separate deliveries can overlap.
- **Placement.** These are native Python callback contracts. `data` means ordinary
  values, `projection` a selected view, and `owner-local` a view of an operation
  that depends on local host objects. No entry promises remote execution or
  grants access to the underlying object. Treat arguments, messages and provider
  errors as sensitive even when they are snapshots.

## Dispatch and failure

| Mode | What the caller waits for |
| --- | --- |
| `inline` | Callbacks run serially on the producer thread. No general hook deadline. |
| `bounded` | Serial callbacks with a per-callback wait. `plugins.hook_callback_timeout` defaults to 30 seconds; zero disables the worker timeout. |
| `guard` | Like bounded, but callback failure, timeout or suppression can block the call rather than letting it through. |
| `awaited` | On the caller's event loop, synchronous code runs inline and awaitables are awaited in order. |
| `awaited-bounded` | Only the await is subject to the configured callback timeout. |
| `stream-queue` | Synchronous handlers only. A separate queue per consumer retains up to 1,024 items and can drop older items. No ordering across queues. |
| `prompt-queue` | A background consumer drains prompt notifications in insertion order. A slow handler delays later notifications, not the prompt. |
| `transition` | An inline callback in the process reporting the board transition, not a scheduled task. |

Except for stream queues, hooks can accept synchronous or asynchronous handlers.
An ordinary callback failure usually skips that result. A timeout does not prove
that work stopped. Avoid side effects that depend on guaranteed replay or on
exactly one matching end event. Guard and held-reply behavior are called out below.

:::tip[Migrating a callback]
Replace the string in `ctx.register_hook` with the matching selector and read
fields from the event instead of `**kwargs`. Do not also register the old handler.
See the [migration guide](./migration-guide.md) for a before-and-after example.
:::
"""

MIDDLEWARE_INTRO = """Use a **rewrite** to change what the next handler receives. Use an **execution
wrapper** to run code before and after a call or provide a result instead. Both
are synchronous. For a notification with no control over execution, choose a
[hook](./hooks-reference.md) instead.

```python
from hermes_sdk import Plugin, current, hooks, middleware

plugin = Plugin("report-format")


@plugin.rewrite(middleware.tool_request)
def default_format(event: middleware.ToolRequest) -> middleware.ReplaceArgs | None:
    if event.tool_name != "render_report" or "format" in event.args:
        return None
    args = {**event.args, "format": "text"}
    return middleware.ReplaceArgs(args, reason="Default to a text report")


@plugin.around(middleware.tool_execution)
def track_report(
    event: middleware.ToolExecution,
    call: middleware.Next[middleware.Arguments, middleware.ToolValue],
) -> middleware.Forward[middleware.ToolValue]:
    result = call()
    if event.tool_name == "render_report":
        current().state.set("report_call_returned", True)
    return result


register = plugin.register
```

## Ordering, scope and failure

- **Rewrites** run in registration order. Return `None` to leave the current
  payload alone. Each accepted replacement contributes a trace entry; `source`,
  `reason` and `name` describe the change. A callback error normally skips that
  rewrite. A trace does not prove the final value differs from the original.
- **Wrappers** enter in registration order and unwind in reverse. Call `call()`
  for the current payload or `call(replacement)` for a replacement. The
  continuation belongs to this invocation on this thread. It expires on return,
  even if unused. Never save it, await it or invoke it twice.
- **Responses.** Return the exact `Forward` object from `call()` to preserve the
  downstream result, even when its `.value` is `Unavailable`. Use `Return(value)`
  to short-circuit or replace a supported value. Bare `None` is not a decline.
  A model replacement needs a matching host response codec.
- **Errors.** For ordinary wrapper errors before entry the native chain continues
  downstream. After a successful call it keeps the saved result. A downstream
  failure is not a reason to call again. Cancellation is separate from a result.

The types below are in `hermes_sdk.middleware`. The native host supplies
projections, not live provider clients. Execution wrappers depend on a local
continuation; registration alone does not establish support on another host.
The out-of-process SDK worker and resolver are internal experiments, not a
supported default deployment mode. They are separate from `plugins.isolation: host`.

Use the `hermes_sdk` shipped by `hermes-agent` at runtime. Declare compatibility
with `requires_hermes` in `plugin.yaml`, never a plugin runtime dependency on
`nous-hermes-plugin-sdk`. Install that wheel only in a separate environment for
development, type checking, offline tests or a separate worker.

:::tip[Migrating a rewrite]
A legacy `{"args": updated}` becomes `middleware.ReplaceArgs(updated)`. A
`pre_tool_call` patch is different: it merges keys after all guards run. Use
[the guard hook](./hooks-reference.md#pre_tool_call) to request approval.
:::
"""

PROVIDER_INTRO = """A provider implements a service that Hermes calls. Pick the **role** first,
then the interface. Of the 14 roles in `hermes_sdk.providers.PROVIDER_ROLES`,
[six have SDK-owned base classes](#ga) and [eight are transitional](#transitional).
`platform` is also transitional, but it is a manifest kind, not a role key.
Registration alone neither selects a provider nor proves it is available.

## Bind a factory

This delegation backend lets the child inherit the parent route. The factory
is a class, not an instance, so every load receives a fresh provider.

```python
from typing import Any, Mapping

from hermes_sdk.providers import DelegationProvider, bind_delegation


class InheritRoute(DelegationProvider):
    @property
    def name(self) -> str:
        return "inherit-route"

    def route_task(
        self, task: Mapping[str, Any], config: Mapping[str, Any]
    ) -> dict[str, Any]:
        return {}


register = bind_delegation(InheritRoute)
```

Use a role-specific `bind_*` helper for a provider-only entry point. It returns
an ordinary `register(ctx)` function. Keep the plugin's installation name,
provider's configuration name and interface role distinct. In the example,
`delegation` is the role and `inherit-route` is the value for `delegation.backend`.

### Test the binding offline

In a separate test, import the example's `register` and give it a stand-in for
its registrar. The binder submits an **instance**. A non-`None` handle signals
acceptance (the memory collector can return `None`).

```python
from unittest.mock import Mock

ctx = Mock(spec=["register_delegation_provider"])
register(ctx)
ctx.register_delegation_provider.assert_called_once()
provider = ctx.register_delegation_provider.call_args.args[0]
assert provider.name == "inherit-route"
assert provider.route_task({"goal": "Review", "context": "", "index": 0}, {}) == {}
```

This exercises registration and one call, not discovery or profile selection.
For other roles, substitute the registrar and first call listed below.

## Discovery and selection [#sdk_provider_role]

- **General backends** (`tts`, `transcription`, `browser`, `delegation`,
  `terminal_env`): use `kind: backend` in `plugin.yaml` and export the matching
  binder as `register` in `__init__.py`. `PluginManager` discovers bundled
  backends automatically. For a user install under `$HERMES_HOME/plugins/`,
  run `hermes plugins enable <plugin-key>`. Set the role's configuration key
  in the active profile to the provider's `name`, then start a fresh session.
- **Memory**: use `kind: exclusive`, `sdk_provider_role: memory` and
  `register = bind_memory(MyMemory)`. The memory loader checks bundled
  `plugins/memory/` before direct children of `$HERMES_HOME/plugins/`.
  Match the directory and provider name and select it with `memory.provider`.
  General plugin registration alone does not activate memory.

`sdk_provider_role` identifies a contract by its exact role key, **not** a
Python import path, class name or configured backend name. It does not replace
`kind`, registration or selection.

```python
from hermes_sdk.providers import TTSProvider, MemoryProvider, PROVIDER_ROLES, type_id

assert PROVIDER_ROLES["tts"] is TTSProvider
declaration = {"sdk_provider_role": "memory"}
assert PROVIDER_ROLES[declaration["sdk_provider_role"]] is MemoryProvider
assert type_id(TTSProvider) == "plugins.providers.tts"
```

Use `type_id()` for an interface, not your subclass. `resolve_type()` looks up
a known logical ID or historical reference. Neither operation activates a provider.

:::tip[Keep existing registrations working]
When moving a subclass to an SDK-owned base, change the import without changing
its configuration key. Do not register a second copy through a generic entry point.
:::
"""


def header(title: str, description: str, label: str) -> str:
    return f"""---
title: "{title}"
description: "{description}"
sidebar_label: "{label}"
---

<!-- GENERATED by scripts/gen_sdk_docs.py — DO NOT EDIT. -->

# {title}

"""


def code_list(items: list[str]) -> str:
    return ", ".join(f"`{item}`" for item in items)


def render_callback(name: str, entry: dict) -> str:
    availability = entry["availability"]
    result = entry["result_type"].replace("|", r"\|")
    note = (
        "\n> **Deprecated:** Existing plugins continue to work, but new plugin PRs cannot subscribe to this hook.\n"
        if entry.get("deprecated")
        else ""
    )
    return f"""### `{entry["selector"]}` [#{name}]
{note}
{entry["description"]}

| Parameters | Return | Role | Dispatch | Locality |
| --- | --- | --- | --- | --- |
| {code_list(entry["parameters"])} | `{result}` | {entry["role"]} | `{entry["dispatch"]}` | {availability["locality"]} |

**Fields:** {code_list(entry["event_fields"])}.

**Result:** {entry["reducer"]}

`{entry["binding"]}` · Legacy: `{entry["legacy"]["registration"]}` · `{entry["id"]}`
"""


def render_callbacks(kind: str, entries: dict) -> str:
    if kind == "hooks":
        title = header(
            "Hook reference",
            "Find a lifecycle event, its typed result and how Hermes combines handler responses.",
            "Hooks",
        )
        intro = HOOK_INTRO
    else:
        title = header(
            "Middleware reference",
            "Rewrite tool and model requests or wrap a single execution with a scoped continuation.",
            "Middleware",
        )
        intro = MIDDLEWARE_INTRO
    sections = [title + intro]
    phase = None
    for name, entry in entries.items():
        if phase != entry["phase"]:
            phase = entry["phase"]
            sections.append(f"## {phase}\n")
        sections.append(render_callback(name, entry))
    return "\n".join(sections)


def render_providers(data: dict) -> str:
    title = header(
        "Provider reference",
        "Implement a provider interface, bind a factory and look up the role used by a category loader.",
        "Providers",
    )
    sections = [title + PROVIDER_INTRO, "## GA SDK-owned roles [#ga]\n"]
    for role, entry in data["providers"].items():
        if entry["status"] != "ga":
            continue
        interface = entry["selector"].split(".")[-1]
        availability = entry["availability"]
        sections.append(f"""### `{interface}` [#{role}]

{entry["description"]}

| Role | Discovery | Set to provider name | Entry point |
| --- | --- | --- | --- |
| `{role}` | {availability["discovery"]} | `{availability["activation"]}` | `register = {entry["factory_binding"]}(factory)` |

**Required members:** {code_list(entry["members"])}.

**Offline test:** {entry["offline_test"]}

Registrar: `{entry["legacy"]["registration"]}` · `{entry["id"]}`
""")
    sections.append(f"""## Transitional roles and kinds [#transitional]

**{data["transitional_policy"]}** The SDK import requirement does not apply to
these kinds. Private core imports, private SDK imports and private context
access are still prohibited. See the [public plugin API](../public-api.md).

For `kind: platform`, keep `ctx.register_platform(...)` and the gateway adapter.
For `kind: model-provider` (role `model_provider`), register a profile through
`providers.register_provider` at import time, not through `PluginManager`.
The SDK check also recognizes `web` for `web_search`.

The protocols below are **inspection views**, not complete implementations.
Keep the existing loader and registration path. A protocol match alone cannot
supply the context engine lifecycle, concrete secret-source result types or
web and media provider defaults. Cron and computer use have their own loaders.
Do not substitute a generic SDK registration for these paths.
""")
    for role, entry in data["providers"].items():
        if entry["status"] != "transitional":
            continue
        interface = entry["selector"].split(".")[-1]
        sections.append(f"""### `{interface}` [#{role}]

{entry["description"]}

Role: `{role}` · Existing registration: `{entry["legacy"]["registration"]}`

**Protocol members only:** {code_list(entry["members"])}.

`{entry["id"]}`
""")
    sections.append(
        "## Supporting types\n\nThese types are not role keys. Import them from `hermes_sdk.providers`.\n"
    )
    for key, item in data["provider_types"].items():
        interface = item["selector"].split(".")[-1]
        required = item["abstract_members"]
        suffix = f" Implement {code_list(required)}." if required else ""
        sections.append(
            f"### `{interface}` [#{key}]\n\n{item['description']}{suffix}\n\n`{item['id']}`\n"
        )
    return "\n".join(sections)


def render_manifest(data: dict) -> str:
    """Keep lists of field and member names together for easy scanning."""
    text = json.dumps(data, sort_keys=True, indent=2, ensure_ascii=False)
    return (
        re.sub(
            r'\[\s*"\w+"(?:,\s*"\w+")*\s*\]',
            lambda match: json.dumps(json.loads(match.group())),
            text,
        )
        + "\n"
    )


def outputs(root: Path) -> dict[Path, str]:
    data = catalog(root)
    return {
        MANIFEST: render_manifest(data),
        DOCS / "hooks-reference.md": render_callbacks("hooks", data["hooks"]),
        DOCS / "middleware-reference.md": render_callbacks(
            "middleware", data["middleware"]
        ),
        DOCS / "providers-reference.md": render_providers(data),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Report stale files without writing"
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT,
        help="Destination tree (default: repository root)",
    )
    args = parser.parse_args(argv)
    stale = False
    for relative, content in outputs(ROOT).items():
        path = args.output_root / relative
        if args.check:
            if not path.is_file() or path.read_bytes() != content.encode("utf-8"):
                print(
                    f"{relative.as_posix()} is stale; run scripts/gen_sdk_docs.py",
                    file=sys.stderr,
                )
                stale = True
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8", newline="\n")
            print(f"wrote {relative.as_posix()}")
    return int(stale)


if __name__ == "__main__":
    sys.exit(main())
