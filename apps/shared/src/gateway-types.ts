/** Typed results and events of the gateway's JSON-RPC methods, as a client reads them. */
import type { UsageModelData } from './billing-types.js'
import type {
  ApprovalJob,
  ConnectionRequestPayload,
  GatewayEvent,
  GatewayEventMap,
  InflightTurn,
  SessionLiveInfo,
  TranscriptMessage,
  Usage
} from './gateway-events.js'
import type { HermesSkin } from './skin.js'

/** The gateway's `session.info` / resume `info` block — generated from `tui_gateway/contracts`,
 *  plus the canonical-authority fields the legacy contract does not carry yet
 *  (`gateway/session_events.py` owner stamps and the durable admission FIFO). */
export interface SessionInfo extends SessionLiveInfo {
  execution_epoch?: string
  execution_generation?: number
  execution_state?: string
  queue_held?: boolean | null
  install_warning?: string
  // Token-optimization indicators `tui_gateway/server.py::_session_info` adds; the TUI
  // footer renders them (ui-tui/src/components/branding.tsx).
  cost_awareness?: boolean
  index_format?: string
  max_tokens?: number | null
  skill_filter_active?: boolean
  pending_submissions?: Array<{
    admission_id: string
    input_id?: string
    target_session_id: string
    target_profile_home: string
    status: string
    user: string
    outcome?: string | null
  }>
}

export interface SlashCategory {
  name: string
  pairs: [string, string][]
}

/** The cross-surface skin contract (canonical shape in `@hermes/shared`).
 *  Includes the paired light_colors/dark_colors overlays from #20379. */
export type GatewaySkin = HermesSkin & {
  banner_hero_small?: string
}

/** Generation-bound shared control published by a canonical gateway
 *  (`gateway/session_pending_controls.py::register` / `register_clarify`). Answered through
 *  `approval.respond` / `clarify.respond` with the prompt id, never through a server→client
 *  request frame; `execution_epoch` is folded in by `GatewayClient.publishWire`. */
export interface CanonicalSharedPrompt {
  execution_epoch?: string
  execution_generation: number
  kind?: 'approval' | 'clarify'
  prompt_id: string
}

export interface CanonicalApprovalPrompt extends CanonicalSharedPrompt {
  allow_permanent?: boolean
  /** The card to draw (`gateway/session_pending_controls.py` copies the approval `kind`); absent = command. */
  approval_kind?: string
  choices?: string[]
  command?: string
  description?: string
  /** A batched schedule card's jobs; the answer's `include` names the ones kept (absent = all). */
  jobs?: ApprovalJob[]
  /** A job Hermes suggested: a message typed over the card is sent instead of answering it; absent = required. */
  optional?: boolean
  smart_denied?: boolean
  /** Which policy asked and what the chat's and profile's saved choices already cover. */
  why?: string
}

export interface CanonicalClarifyPrompt extends CanonicalSharedPrompt {
  answers?: Record<string, string>
  choices?: null | string[]
  multi_select?: boolean
  question?: string
  questions?: Array<{ choices?: null | string[]; multi_select?: boolean; qid: string; question: string }>
}

/** Events the canonical gateway publishes that the generated `tui_gateway` contract does not
 *  declare (it has no server→client prompt frames; controls ride the event stream). */
export interface CanonicalGatewayEventMap {
  'approval.request': CanonicalApprovalPrompt
  /** `reason` names how the wait ended (`timeout`, `resolved`, ...); older gateways send none. */
  'approval.settled': Pick<CanonicalSharedPrompt, 'execution_generation' | 'prompt_id'> & { reason?: string }
  'clarify.request': CanonicalClarifyPrompt
  'clarify.settled': Pick<CanonicalSharedPrompt, 'execution_generation' | 'prompt_id'>
}

export type AnyGatewayEventMap = CanonicalGatewayEventMap & GatewayEventMap
export type AnyGatewayEventName = keyof AnyGatewayEventMap & string

/** Distributive form of the shared `GatewayEvent<K>` (plus the canonical events above) so
 *  `switch (ev.type)` narrows `ev.payload` per case (the generic-defaulted interface does not). */
export type AnyGatewayEvent = {
  [K in AnyGatewayEventName]: Omit<GatewayEvent, 'payload' | 'type'> & { payload?: AnyGatewayEventMap[K]; type: K }
}[AnyGatewayEventName]

export interface GatewayCompletionItem {
  display: string
  /** Completion class, set by the gateway. `skill` covers skill commands and
   *  skill bundles — the only kind offered for an inline `/skill` reference. */
  kind?: string
  meta?: string
  text: string
}

// ── Commands / completion ────────────────────────────────────────────

export interface CommandsCatalogResponse {
  canon?: Record<string, string>
  categories?: SlashCategory[]
  /** Registry commands (every name and alias): `slash_exec` false = the shared gateway's slash.exec refuses it. */
  commands?: Record<string, { slash_exec?: boolean | null }>
  pairs?: [string, string][]
  /** `/old` (lowercase, hyphen spelling) -> the localized notice naming its replacement. Retired
   *  names are absent from `pairs`/`canon`; a client answers them with the notice and runs nothing. */
  retired?: Record<string, string>
  skill_count?: number
  sub?: Record<string, string[]>
  warning?: string
}

export interface CompletionResponse {
  items?: GatewayCompletionItem[]
  replace_from?: number
}

export interface SlashExecResponse {
  attachments_used?: boolean | null
  output?: string
  warning?: string
}

// ── Remote Spending (Phase 2b) ───────────────────────────────────────

// Wire shapes now live in @hermes/shared for reuse by TypeScript clients.
export type {
  BillingAutoReload,
  BillingBlock,
  BillingCardInfo,
  BillingChargeResponse,
  BillingChargeStatusResponse,
  BillingErrorPayload,
  BillingMonthlyCap,
  BillingMutationResponse,
  BillingStateResponse,
  SubscriptionPreviewResponse,
  SubscriptionStateResponse,
  SubscriptionTierOption,
  SubscriptionUpgradeResponse,
  UsageBarData,
  UsageModelData
} from './billing-types.js'

// ── Config ───────────────────────────────────────────────────────────

export interface ConfigDisplayConfig {
  battery?: boolean
  bell_on_complete?: boolean
  bell_on_prompt?: boolean
  /** OSC 7577 Program Resume reports (default on). */
  program_resume?: boolean
  /** OSC 7501 Program Status reports (default on). */
  program_status?: boolean
  busy_input_mode?: string
  details_mode?: string
  /** Focus view (/focus) — display-only reduced-output mode. */
  focus_view?: boolean
  inline_diffs?: boolean
  /** auto | kitty | iterm | unicode | off (YAML may hand `off` over as false). */
  inline_images?: boolean | string
  /** UI language id (`en`, `pl`, `pt-br`); the TUI fetches its pack via `i18n.catalog`. */
  language?: string
  mouse_tracking?: boolean | null | number | string
  sections?: Record<string, string>
  show_reasoning?: boolean
  /** CLI/TUI status-bar field visibility filter (shared with the classic
   *  CLI bar — see display.status_bar.fields in configuration docs).
   *  Raw YAML: callers must runtime-validate entries. */
  status_bar?: { fields?: unknown }
  streaming?: boolean
  thinking_mode?: string
  /** Show [HH:MM] timestamps on transcript rows — same key the classic CLI
   *  honors on its user/assistant labels (#41531). */
  timestamps?: boolean
  /**
   * Nudge the user toward the /agents spawn-tree dashboard the first time a
   * turn starts delegating, via a one-time transient activity hint.  Opens
   * nothing — just advertises the command.  Default true.
   */
  tui_agents_nudge?: boolean
  tui_auto_resume_recent?: boolean
  tui_compact?: boolean
  /** Legacy alias for display.mouse_tracking. */
  tui_mouse?: boolean | null | number | string
  // Forward-compat: backend may send styles this client doesn't know yet —
  // `normalizeIndicatorStyle` falls back to 'kaomoji' for those — but the
  // wire type is documented as `string` so consumers don't get a false
  // narrowing-and-autocomplete contract on a value that requires runtime
  // validation anyway.
  tui_status_indicator?: string
  tui_statusbar?: 'bottom' | 'off' | 'on' | 'top' | boolean
  /** Theme mode pin: 'light' / 'dark' beat background auto-detection; 'auto'
   *  (default) trusts the OSC-11 probe + env signals. */
  tui_theme?: string
}

export interface ConfigVoiceConfig {
  // Raw `yaml.safe_load()` values from config may be non-string if hand-edited.
  // Callers must normalize/validate at runtime.
  record_key?: unknown
  submit_mode?: unknown
  auto_tts?: unknown
}

export interface ConfigApprovalsConfig {
  // Raw config value: only the explicit boolean false disables the safety gate.
  destructive_slash_confirm?: unknown
}

export interface ConfigFullResponse {
  config?: {
    approvals?: ConfigApprovalsConfig
    display?: ConfigDisplayConfig
    voice?: ConfigVoiceConfig
    paste_collapse_threshold?: number
    paste_collapse_char_threshold?: number
  }
}

export interface ConfigMtimeResponse {
  /** Revision hash of MCP-relevant config sections; reload MCP only when it
   *  changes (cosmetic writes like /skin must not trigger reconnects). */
  mcp_rev?: string
  mtime?: number
}

export interface ConfigGetValueResponse {
  display?: string
  home?: string
  value?: string
}

export interface ConfigSetResponse {
  confirm_message?: string
  confirm_required?: boolean
  credential_warning?: string
  // A model pick made mid-turn is queued and applied at the next turn start,
  // not live yet — the handler says "next turn" instead of "model → X".
  deferred?: boolean
  history_reset?: boolean
  info?: SessionInfo
  value?: string
  warning?: string
}

export interface SetupStatusResponse {
  provider_configured?: boolean
}

export interface SystemBatteryResponse {
  available?: boolean
  category?: string
  percent?: null | number
  plugged?: null | boolean
}

// ── Session lifecycle ────────────────────────────────────────────────

export interface SessionCreateResponse {
  // Durable id (state.db row) — what session.resume takes; `session_id` is the
  // process-local runtime handle.
  stored_session_id?: string
  info?: SessionInfo & { config_warning?: string; credential_warning?: string }
  session_id: string
  /** Canonical gateways: the actor's subscription token for `session.detach`. */
  subscription_id?: string
}

export type LiveSessionStatus = 'idle' | 'starting' | 'waiting' | 'working'

export interface SessionActiveItem {
  current?: boolean
  id: string
  last_active?: number
  message_count?: number
  model?: string
  preview?: string
  session_key?: string
  started_at?: number
  status: LiveSessionStatus
  title?: string
}

export interface SessionActiveListResponse {
  sessions?: SessionActiveItem[]
}

export interface SessionActivateResponse {
  stored_session_id?: string
  inflight?: null | InflightTurn
  info?: SessionInfo
  message_count?: number
  messages: TranscriptMessage[]
  pending_connection?: ConnectionRequestPayload | null
  running?: boolean
  session_id: string
  session_key?: string
  started_at?: number
  status?: LiveSessionStatus
  subscription_id?: string
}

export interface SessionDetachResponse {
  detached: boolean
  session_id: string
  subscription_id: string
}

export interface SessionDeleteResponse {
  deleted: string
}

export interface SessionMostRecentResponse {
  session_id?: null | string
  source?: string
  started_at?: number
  title?: string
}

export interface SessionTitleResponse {
  pending?: boolean
  session_key?: string
  title?: string
}

export interface SessionSaveResponse {
  file?: string
}

/** `/undo`'s line naming the files the undone turns changed, rendered by the backend. */
export interface UndoRollbackHint {
  text?: string
}

export interface SessionUndoResponse {
  removed?: number
  undo_hint?: UndoRollbackHint | null
}

export interface SessionUsageResponse {
  active_subagents?: number
  avg_latency_s?: number
  avg_tps?: number
  cache_hit_pct?: number
  cache_read?: number
  cache_write?: number
  calls?: number
  compressions?: number
  context_max?: number
  context_percent?: number
  context_estimated?: boolean
  context_source?: string
  context_used?: number
  cost_status?: 'estimated' | 'exact'
  cost_usd?: number
  credits_lines?: string[]
  credits_usage_window?: boolean
  input?: number
  model?: string
  // The route is Nous inference: the /topup CTA applies (the balance shows whenever Nous is signed in).
  nous_route?: boolean
  output?: number
  total?: number
  // Shared dollar usage model (two-bar view) so /usage renders the same bars
  // as /subscription. Dollars only — never "credits".
  usage?: UsageModelData
}

export interface SessionStatusResponse {
  output?: string
}

export interface SessionCompressResponse {
  after_messages?: number
  after_tokens?: number
  before_messages?: number
  before_tokens?: number
  info?: SessionInfo
  messages?: TranscriptMessage[]
  removed?: number
  summary?: {
    headline?: string
    noop?: boolean
    note?: null | string
    token_line?: string
  }
  usage?: Usage
}

export interface SessionBranchResponse {
  session_id?: string
  title?: string
}

export interface SessionCloseResponse {
  closed?: boolean
  /** Plugin `on_session_finalize` text for the user (shown as system lines, never a model turn). */
  messages?: string[]
  ok?: boolean
}

export interface SessionInterruptResponse {
  execution_generation?: number
  execution_state?: string
  ok?: boolean
}

export interface SessionSteerResponse {
  status?: 'queued' | 'rejected'
  text?: string
}

// ── Prompt / submission ──────────────────────────────────────────────

export interface PromptSubmitResponse {
  input_id?: string
  status?: string
  admission_id?: string
  target_session_id?: string
  target_profile_home?: string
  outcome?: string | null
  ok?: boolean
  /** Set when an isolated compute host runs the turn (it writes the session row itself, later). */
  turn_isolation?: boolean
  /** Set when the submitted text was a bare voice stop phrase consumed
   *  server-side to end the voice chat instead of starting a turn. */
  voice_stopped?: boolean
}

export interface BackgroundStartResponse {
  task_id?: string
}

/** `clarify.lock` — one batch-clarify answer locked; `expired` when the request already ended. */
export interface ClarifyLockResponse {
  remaining?: string[]
  status: 'expired' | 'ok'
}

/** Canonical `approval.respond` / `clarify.respond` (`gateway/session_pending_controls.py::respond`):
 *  generation-bound shared controls answered by prompt id, not by a server→client request frame. */
export interface SharedControlRespondResponse {
  prompt_id?: string
  status?: 'already_resolved' | 'resolved'
}

// ── Shell / clipboard / input ────────────────────────────────────────

export interface ShellExecResponse {
  code: number
  stderr?: string
  stdout?: string
}

export interface ClipboardPasteResponse {
  attached?: boolean
  count?: number
  height?: number
  message?: string
  token_estimate?: number
  width?: number
}

export interface InputDetectDropResponse {
  height?: number
  is_image?: boolean
  matched?: boolean
  name?: string
  text?: string
  token_estimate?: number
  width?: number
}

export interface TerminalResizeResponse {
  ok?: boolean
}

// ── Image attach ─────────────────────────────────────────────────────

export interface ImageAttachResponse {
  height?: number
  name?: string
  remainder?: string
  token_estimate?: number
  width?: number
}

// ── Voice ────────────────────────────────────────────────────────────

export interface VoiceToggleResponse {
  audio_available?: boolean
  available?: boolean
  details?: string
  enabled?: boolean
  record_key?: string
  stop_hint?: string
  stt_available?: boolean
  tts?: boolean
}

export interface VoiceRecordResponse {
  status?: 'busy' | 'recording' | 'stopped'
  text?: string
}

// ── Wake word ────────────────────────────────────────────────────────

export interface WakeStartResponse {
  enabled_persisted?: boolean
  hint?: string
  /** Started, but `wake_word.enabled: true` could not be written: why. */
  persist_error?: null | string
  owner_surface?: null | string
  phrase?: string
  provider?: string
  reason?: string
  started?: boolean
}

export interface WakeStopResponse {
  disabled_persisted?: boolean
  reason?: null | string
  stopped?: boolean
}

export interface WakeStatusResponse {
  /** Armed but the mic delivers only silence (macOS backend-permission gap). */
  audio_silent?: boolean
  available?: boolean
  /** Config truth (wake_word.enabled). */
  enabled?: boolean
  /** Armed, but the engine fails on every frame (see `hint`). */
  engine_error?: string
  hint?: string
  listening?: boolean
  owned_by_caller?: boolean
  owner_surface?: null | string
  phrase?: string
  provider?: string
}

// ── Tools (TS keeps configure since it resets local history) ─────────

export interface ToolsConfigureResponse {
  changed?: string[]
  enabled_toolsets?: string[]
  info?: SessionInfo
  missing_servers?: string[]
  reset?: boolean
  unknown?: string[]
}

// ── MCP ──────────────────────────────────────────────────────────────

export interface SessionExportResponse {
  content: string
  filename?: string
  format: string
}

export interface ReloadEnvResponse {
  updated?: number
}

export interface ProcessStopResponse {
  killed?: number
}

export interface BrowserManageResponse {
  connected?: boolean
  messages?: string[]
  url?: string
}

export interface RollbackCheckpoint {
  hash: string
  message?: string
  timestamp?: string
}

export interface RollbackListResponse {
  checkpoints?: RollbackCheckpoint[]
  enabled?: boolean
  undo_hint?: UndoRollbackHint | null
}

export interface RollbackDiffResponse {
  diff?: string
  rendered?: string
  stat?: string
}

export interface RollbackRestoreResponse {
  error?: string
  failed_deletes?: string[]
  history_removed?: number
  message?: string
  reason?: string
  restored_to?: string
  skipped_oversize?: string[]
  skipped_user_edits?: string[]
  success?: boolean
}

// ── Delegation control RPCs ──────────────────────────────────────────

export interface DelegationStatusResponse {
  active?: {
    depth?: number
    goal?: string
    model?: null | string
    parent_id?: null | string
    started_at?: number
    status?: string
    subagent_id?: string
    tool_count?: number
  }[]
  max_concurrent_children?: number
  max_spawn_depth?: number
  paused?: boolean
}

export interface DelegationPauseResponse {
  paused?: boolean
}

export interface AsyncDelegationRecord {
  delegation_id: string
  goal?: string | null
  role?: string | null
  model?: string | null
  status?: string | null
  dispatched_at?: number | null
  completed_at?: number | null
  subagent_ids?: string[]
}

export interface SubagentListResponse {
  subagents: {
    subagent_id: string
    parent_id?: string | null
    delegation_id?: string | null
    depth?: number | null
    goal?: string | null
    model?: string | null
    started_at?: number | null
    status?: string | null
    tool_count?: number | null
    last_tool?: string | null
  }[]
  delegations: AsyncDelegationRecord[]
}

export interface SubagentInterruptResponse {
  found?: boolean
  subagent_id?: string
}

// ── Spawn-tree snapshots ─────────────────────────────────────────────

export interface SpawnTreeListEntry {
  count: number
  finished_at?: number
  label?: string
  path: string
  session_id?: string
  started_at?: number | null
}

export interface SpawnTreeListResponse {
  entries?: SpawnTreeListEntry[]
}

export interface SpawnTreeLoadResponse {
  finished_at?: number
  label?: string
  session_id?: string
  started_at?: null | number
  subagents?: unknown[]
}
