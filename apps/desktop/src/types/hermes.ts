import type {
  ConnectionRequestPayload,
  FreeTierChallengePayload,
  FreeTierNotice,
  PromptCacheMiss,
  ToolLabel
} from '@hermes/shared'

import type { ToolResultMetadata } from '@/lib/tool-result-metadata'
import type { ApprovalKindFields } from '@/types/hermes-approval'

import type { CatalogManagedInstallation, CatalogProvider } from './skill-catalog'

export type StoredToolCallLabels = Record<string, ToolLabel[]>

export interface ConfigFieldSchema {
  category?: string
  description?: string
  options?: unknown[]
  /** When true, renders a SearchableSelect (Popover + cmdk) instead of the
   *  closed `<Select>` dropdown. For large option lists like IANA timezones. */
  searchable?: boolean
  /** When true, a searchable select prepends a "clear" item that resets the
   *  value to ''. Matches the existing <Select> EMPTY_SELECT_VALUE pattern. */
  clearable?: boolean
  type?: 'boolean' | 'list' | 'number' | 'select' | 'string' | 'text'
}

export interface ConfigSchemaResponse {
  category_order?: string[]
  fields: Record<string, ConfigFieldSchema>
  /** Keys a save cannot change on that machine (pinned by an administrator); absent on older backends. */
  locked_keys?: string[]
}

export interface AudioTranscriptionResponse {
  ok: boolean
  provider?: string
  transcript: string
}

export interface AudioSpeakResponse {
  ok: boolean
  data_url: string
  mime_type: string
  provider?: string
}

/** `POST /api/audio/tts-lease` — TTS engine warm-up / release driven by speech toggles. */
export interface AudioTtsLeaseResponse {
  ok: boolean
  lease: string
  active: boolean
  /** Live lease holders after this call (null when the backend call itself failed). */
  leases: null | number
  /** Warm-up outcome: `loaded` | `cached` | `installed` | `noop` | `error`. */
  action?: string
  provider?: string
  /** Resident local models dropped (release path). */
  released?: number
  error?: string
}

/** `POST /api/audio/stt-lease` — local STT pre-load driven by voice-input sessions. */
export interface AudioSttLeaseResponse {
  ok: boolean
  lease: string
  active: boolean
  /** Warm-up outcome: `loaded` | `cached` | `noop` | `error`. Release carries no action. */
  action?: string
  /** Whether the configured engine was actually warmed (`noop` for cloud providers carries false). */
  warmed?: boolean
  provider?: string
  error?: string
}

export interface ElevenLabsVoice {
  label: string
  name: string
  voice_id: string
}

export interface ElevenLabsVoicesResponse {
  available: boolean
  voices: ElevenLabsVoice[]
}

export interface OAuthProviderStatus {
  account_email?: null | string
  /** External CLI providers: whether a login is actually there (`logged_in` only says the CLI is installed). */
  auth_verified?: boolean
  /** The gateway could not read this login's state: neither signed in nor signed out. Absent on older gateways. */
  check_failed?: boolean
  /** Nous only: the tier name the token resolves to, when the backend knows
   *  one. Null for a free-tier identity and for older backends. */
  account_tier?: null | string
  email?: null | string
  error?: string
  expired?: boolean
  expires_at?: null | string
  /** Nous only: true when the stored token belongs to a free-tier identity
   *  rather than a signed-in account. `logged_in` stays true either way — a
   *  token exists — so this is the only way to tell the two apart. */
  free_tier?: boolean
  has_refresh_token?: boolean
  /** A named profile reads this login from the default profile through its
   *  root fallback. The default profile owns it: disconnecting here would sign
   *  every profile out, so the account card offers a per-profile sign-in
   *  instead of a remove action. */
  inherited?: boolean
  last_refresh?: null | string
  logged_in: boolean
  source?: null | string
  source_label?: null | string
  token_preview?: null | string
}

/** External link a provider plugin declares for its account card. */
export interface OAuthProviderLink {
  label: string
  url: string
}

export interface OAuthProvider {
  cli_command: string
  /** The app can run this external CLI's own sign-in (`login_args`); `accounts` when it can also add more
   *  accounts to the profile's pool (`login_dir_env_var`). */
  cli_login?: { accounts: boolean }
  // The install sentence when this external provider's CLI resolves nowhere on the gateway host: setup stops here.
  cli_missing?: string
  /** "I've signed in": `provider` sets this card's provider; `saved_model` keeps what `cli_command` saved. */
  completion?: 'provider' | 'saved_model'
  connections_label?: string
  connections_url?: string
  disconnect_confirm?: string
  disconnect_label?: string
  /** Shell command that clears an external provider's credentials, run in the
   *  embedded terminal. Null when Hermes doesn't know how to remove it. */
  disconnect_command?: null | string
  disconnect_hint?: null | string
  disconnectable?: boolean
  docs_url: string
  flow: 'device_code' | 'external' | 'pkce'
  id: string
  links?: OAuthProviderLink[]
  name: string
  plan_notice?: string
  sign_in_label?: string
  sign_out_confirm?: string
  sign_out_label?: string
  /** True when the provider separates a local sign-out from a remote disconnect. */
  split_sign_out?: boolean
  status: OAuthProviderStatus
  subtitle?: string
}

/** One pooled account of an external CLI provider (`GET /api/providers/oauth/{id}/accounts`). */
export interface CliLoginAccount {
  /** The app can sign this account in again (Hermes knows its sign-in folder). */
  can_sign_in: boolean
  id: string
  label: string
  /** Rate-limited only: when it rejoins (epoch seconds). */
  reset_at: null | number
  state: 'active' | 'rate_limited' | 'ready' | 'signed_out'
}

export interface OAuthProvidersResponse {
  providers: OAuthProvider[]
}

export type OAuthStartResponse =
  | {
      auth_url: string
      expires_in: number
      flow: 'pkce'
      poll_interval?: number
      session_id: string
    }
  | {
      expires_in: number
      flow: 'device_code'
      poll_interval: number
      session_id: string
      user_code: string
      verification_url: string
    }
  | {
      /** `primary` (the profile's own login), `new` (another account) or a pool row id. */
      account: string
      expires_in: number
      flow: 'cli_login'
      poll_interval: number
      session_id: string
    }

export interface OAuthSubmitResponse {
  account_email?: null | string
  message?: string
  ok: boolean
  status: 'approved' | 'cancelled' | 'error'
}

export interface OAuthPollResponse {
  /** Approved sign-ins only: the account the tokens now belong to. Null when
   *  the backend has no address for it. */
  account_email?: null | string
  /** CLI sign-ins: the page the CLI printed (works from any machine; may ask for a code back). */
  auth_url?: null | string
  /** CLI sign-ins: the page the CLI meant to open (finishes on its own, only from the CLI's machine). */
  callback_url?: null | string
  /** CLI sign-ins: what the CLI answered to the last pasted code (it keeps waiting after a bad one). */
  cli_message?: null | string
  error_message?: null | string
  expires_at?: null | number
  /** Approved Nous sign-ins only: the free tier's handoff the sign-in ran
   *  (what moved, what to reconnect). Null when it replaced no free tier. */
  handoff_status?: AppHandoffStatus | null
  /** Approved sign-ins only: the default model the backend settled on. Null
   *  when the config already pointed at the user's own model and was left
   *  alone. */
  model?: null | string
  /** Why a non-approved terminal status ended that way: `timeout`, or one of
   *  the account service's `anon_*` verdicts (status `error`). `error_message`
   *  carries the matching user-facing text. */
  reason?: null | string
  /** Failed Nous sign-ins: the seconds the account service asked the client
   *  to wait before trying again (0 or absent when none). */
  retry_after?: null | number
  /** Failed Nous sign-ins: whether a later attempt can succeed. */
  retryable?: boolean | null
  session_id: string
  status: 'approved' | 'denied' | 'error' | 'expired' | 'pending'
}

/** The free tier's apps moving to the account that replaced it
 *  (`hermes_cli/guest_handoff.py`, `wire_status`). `lines` is the backend's
 *  own copy for this state, the same lines the terminal prints. */
export interface AppHandoffStatus {
  account_email?: null | string
  connectors_kind?: null | string
  dropped_toolkits?: string[]
  lines: string[]
  moved_toolkits?: string[]
  probably_moved?: boolean
  state: 'claimed' | 'failed' | 'gone' | 'idle' | 'pending' | 'retrying'
  updated_at?: null | string
}

/** Result of the `free_tier.status` RPC. Pull-only: it reads local auth state
 *  and makes no network call, so it is safe to refresh on the ambient status
 *  cadence. */
export interface FreeTierStatus {
  /** An identity exists AND the free tier is on: connectors ride on it, and so
   *  does inference when nothing else carries it. Whether inference actually
   *  runs on it is the ROUTE's answer (`setup.runtime_check.free_tier_route`). */
  available: boolean
  enabled: boolean
  has_guest: boolean
  /** Display name for the route, e.g. "Nous · free tier". */
  label: string
  model: string
  /** True until the one-time introduction has been acknowledged. */
  notice_pending: boolean
  /** Present only while `enabled` and no identity exists: why the last attempt
   *  to create one failed. `error_code` is one of the backend's `anon_*` codes
   *  (`hermes_cli/anon_auth.py`), `error` its sentence, `retryable` whether a
   *  later attempt can succeed, `retry_after` the seconds still to wait. */
  error?: string
  error_code?: string
  retryable?: boolean
  retry_after?: number
  /** Present while the backend is waiting on a browser challenge. */
  challenge?: FreeTierChallengePayload | null
  /** Seconds until the one-time first-task sign-in offer is due (0 = now); null when none is owed. */
  nudge_due_in?: number | null
  /** The same for the connector offer: no trial, and apps connected on the free tier. */
  connector_nudge_due_in?: number | null
  /** Optional backend-authored notices (`store/free-tier-notices.ts` renders and validates them). */
  notices?: FreeTierNotice[] | null
}

export interface MemoryProviderOAuthStatus {
  auth: 'apikey' | 'oauth' | null
  connected: boolean
  detail: string
  state: 'connected' | 'error' | 'idle' | 'pending'
}

export interface EnvVarInfo {
  advanced: boolean
  category: string
  // True when this var is a messaging-platform credential owned by a card on
  // the dedicated Messaging page. The Keys page hides these to avoid
  // duplicating the richer channel-configuration UI.
  channel_managed?: boolean
  // Presence beyond .env: true when is_set, or when the provider holds an
  // API-key credential in auth.json's credential pool (`hermes auth add`).
  // Optional so an older backend without the field falls back to is_set.
  configured?: boolean
  description: string
  is_password: boolean
  is_set: boolean
  // Backend-derived provider grouping hints (from the unified provider catalog
  // in hermes_cli/provider_catalog.py). When present, the Keys tab groups by
  // this provider identity — the SAME one `hermes model` uses — instead of
  // desktop-only env-var prefix guesses. Empty for non-provider env vars.
  provider?: string
  provider_label?: string
  // A credential env var can be shared by multiple built-in routes. The
  // singular fields above remain for compatibility; this list lets the Keys
  // tab render every provider card without duplicating credential storage.
  provider_profiles?: EnvProviderProfile[]
  // Frontend-only hint copied from a provider profile while grouping a shared
  // credential. It keeps the provider's first credential ahead of aliases.
  provider_primary?: boolean
  redacted_value: null | string
  // Where `configured` comes from; null when unconfigured.
  source?: 'credential_pool' | 'env_file' | null
  tools: string[]
  url: null | string
}

export interface EnvProviderProfile {
  // Per-provider presence for a shared credential var (see EnvVarInfo).
  configured?: boolean
  description: string
  primary: boolean
  provider: string
  provider_label: string
  source?: 'credential_pool' | 'env_file' | null
  url: null | string
}

export type MemoryProviderFieldKind = 'bool' | 'json' | 'number' | 'secret' | 'select' | 'text'

export interface MemoryProviderFieldOption {
  description: string
  label: string
  value: string
}

export interface MemoryProviderField {
  description: string
  group: string
  info?: string
  inline: boolean
  is_set: boolean
  key: string
  kind: MemoryProviderFieldKind
  label: string
  options: MemoryProviderFieldOption[]
  placeholder: string
  value: string
}

export interface MemoryProviderConfig {
  docs_url: string
  fields: MemoryProviderField[]
  label: string
  name: string
}

/** Transport pinned on a custom endpoint; `''` = let the runtime auto-detect. Same
 * choices as `hermes model`'s custom-provider setup (#93622). */
export type CustomEndpointApiMode = '' | 'anthropic_messages' | 'chat_completions' | 'codex_responses'

/** One `/v1/models` row; a gateway may advertise a reasoning alias
 * (`gpt-5.6-sol-high` → `gpt-5.6-sol` @ `high`) that the bare id list flattens. */
export interface CustomEndpointModelDetail {
  canonical_model?: null | string
  id: string
  reasoning_effort?: null | string
}

export interface CustomEndpoint {
  api_key_preview?: null | string
  api_mode?: CustomEndpointApiMode
  base_url: string
  context_length?: null | number
  discover_models: boolean
  has_api_key: boolean
  id: string
  is_current?: boolean
  model: string
  models: string[]
  name: string
  source?: string
}

export interface CustomEndpointsResponse {
  current: {
    base_url: string
    model: string
    provider: string
  }
  endpoints: CustomEndpoint[]
  id?: string
  ok?: boolean
}

export interface CustomEndpointUpdate {
  api_key?: string
  api_mode?: CustomEndpointApiMode
  base_url: string
  context_length?: number
  discover_models?: boolean
  id?: string
  make_default?: boolean
  model: string
  model_details?: CustomEndpointModelDetail[]
  models?: string[]
  name: string
}

export interface CustomEndpointValidationResponse {
  message: string
  /** Older backends send only `models`. */
  model_details?: CustomEndpointModelDetail[]
  models: string[]
  ok: boolean
  reachable: boolean
  // Base URL that actually served /models (the entered URL or its /v1 variant); persist this one.
  resolved_base_url?: string
  /** The transport whose route the backend probed (pinned api_mode, or the runtime's URL auto-detect). */
  transport_checked?: CustomEndpointApiMode
}

export interface MessagingEnvVarInfo {
  advanced: boolean
  description: string
  /** Comma-separated allowlist rendered one entry per ID (absent on older backends). */
  is_list?: boolean
  is_password: boolean
  is_set: boolean
  key: string
  prompt: string
  redacted_value: null | string
  required: boolean
  url: null | string
  /** Plain saved value, sent only for allowlists (they are IDs, not secrets). */
  value?: null | string
}

export interface MessagingHomeChannel {
  chat_id: string
  name: string
  platform: string
  thread_id?: string
}

export interface MessagingPlatformInfo {
  configured: boolean
  description: string
  docs_url: string
  enabled: boolean
  env_vars: MessagingEnvVarInfo[]
  error_code?: null | string
  error_message?: null | string
  gateway_running: boolean
  home_channel?: MessagingHomeChannel | null
  id: string
  /** Served secondary under a multiplexed gateway: the /p/<profile>/ URL on the shared listener
   *  the client (or vendor console) must call. Null for standalone and default-profile platforms. */
  ingress_url?: null | string
  /** With `error_code: 'plugin_load_failed'`: the Python package the plugin did not find, when that is the cause. */
  missing_module?: null | string
  name: string
  /** Team Gateway's shared bot carries this platform: setup links a chat account to it. */
  relay_fronted?: boolean
  /** The relay owns this platform outright, so a direct bot is switched off at every start. */
  relay_exclusive?: boolean
  /** Team Gateway switches this platform's direct connection off at every gateway start. */
  disabled_by_relay?: boolean
  state?: null | string
  updated_at?: null | string
}

export interface RelayLinkedAccount {
  displayName?: string
  handle?: string
  platformUserId: string
}

export interface RelayLinksResponse {
  /** "portal" when the Nous Portal access setting governs this agent: links are made there. */
  managed_by?: 'connector' | 'portal'
  portal_url?: string
  platforms: { accounts: RelayLinkedAccount[]; bot_url: null | string; platform: string }[]
}

export interface RelayLinkCode {
  bot_url: null | string
  code: string
  /** The exact message to send the shared bot. */
  command: string
  expires_at: null | string
  platform: string
}

export interface RelayLinkCodeState {
  reason?: null | string
  /** pending = not redeemed yet; inactive = used or expired; refused = see reason. */
  state: 'inactive' | 'pending' | 'refused'
}

/** A catalog messaging platform the profile has not installed (`available` on the platforms list):
 *  picking it installs and enables the plugin, then its own card takes over. */
export interface MessagingCatalogPlatform {
  badge: 'official' | 'verified'
  /** '' when a pick can install it; else a reason code (`lazy_installs_off`). */
  blocked: string
  blocked_reason: string
  disclosure: string
  disclosure_more?: string
  /** The one command that installs it into this profile from a terminal. */
  install_command: string
  name: string
  summary: string
  title: string
}

export interface MessagingCatalogInstallResponse {
  error?: string
  install_command?: string
  ok: boolean
  /** Platform ids the installed plugin registered (its card to open). */
  platforms?: string[]
  plugin_name?: string
  warnings?: string[]
}

export interface MessagingPlatformsResponse {
  /** Absent on backends that predate catalog installs from this page. */
  available?: MessagingCatalogPlatform[]
  platforms: MessagingPlatformInfo[]
}

/** A pending pairing request, or an already-approved user, for one platform. */
export interface PairingUser {
  age_minutes?: number
  platform: string
  /** Present on pending rows only — the id `approvePairing` grants on. */
  request_id?: string
  user_id: string
  user_name?: string
}

export interface PairingResponse {
  approved: PairingUser[]
  pending: PairingUser[]
}

export interface MessagingPlatformUpdate {
  clear_env?: string[]
  enabled?: boolean
  env?: Record<string, string>
}

export interface MessagingPlatformTestResponse {
  message: string
  ok: boolean
  state?: null | string
}

// -- Telegram QR onboarding ---------------------------------------------------
// The Nous pairing service mints a bot on the user's behalf: the desktop shows
// a QR/deep link, Telegram confirms, the backend receives the token and writes
// it (plus the allowlist) into the target profile's .env, then restarts the
// gateway best-effort.

export interface TelegramOnboardingStartResponse {
  deep_link: string
  expires_at: string
  pairing_id: string
  qr_payload: string
  suggested_username: string
}

export type TelegramOnboardingStatusResponse =
  | { bot_username: null | string; expires_at: string; owner_user_id?: null | string; status: 'ready' }
  | { expires_at: string; status: 'waiting' }

export interface TelegramOnboardingApplyResponse {
  bot_username?: null | string
  needs_restart: boolean
  ok: boolean
  platform: 'telegram'
  restart_action?: string
  restart_error?: string
  restart_pid?: null | number
  restart_started?: boolean
}

export interface HermesConfig {
  agent?: {
    reasoning_effort?: string
    personalities?: Record<string, unknown>
    service_tier?: string
  }
  display?: {
    show_reasoning?: boolean | string
    /** Per-platform overrides; a local session's `/reasoning show|hide` saves `platforms.cli`. */
    platforms?: Record<string, { show_reasoning?: boolean | string } | undefined>
    personality?: string
    skin?: string
    interim_assistant_messages?: boolean
    busy_input_mode?: string
    timestamps?: boolean
    tool_progress?: boolean | string
  }
  desktop?: {
    font_family?: string
    repo_scan_enabled?: boolean
    repo_scan_roots?: string[]
    repo_scan_exclude_paths?: string[]
  }
  terminal?: {
    cwd?: string
    font_family?: string
  }
  stt?: {
    enabled?: boolean
  }
  voice?: {
    max_recording_seconds?: number
    auto_tts?: boolean
    stop_phrases?: unknown
    thinking_sound?: unknown
    barge_in?: unknown
    barge_in_threshold_multiplier?: unknown
    silence_duration?: unknown
  }
}

export type HermesConfigRecord = Record<string, unknown>

export interface ModelInfoResponse {
  auto_context_length?: number
  capabilities?: Record<string, unknown>
  config_context_length?: number
  effective_context_length?: number
  model: string
  provider: string
}

export interface PaginatedSessions {
  limit: number
  offset: number
  sessions: SessionInfo[]
  total: number
  /** Listable conversation count per profile (children excluded), keyed by
   *  profile name. Lets the sidebar scope its "Load more" footer to the active
   *  profile instead of the global total. Present only on
   *  `/api/profiles/sessions`. */
  profile_totals?: Record<string, number>
  /** Per-profile read failures from the cross-profile aggregator (e.g. a locked
   *  or corrupt state.db). Present only on `/api/profiles/sessions`. */
  errors?: Array<{ profile: string; error: string }>
  /** `{profile: 'corrupt'}` for each listed profile whose state.db is structurally damaged. */
  storage?: Record<string, 'corrupt'>
  /** The lower-cased search `/api/profiles/sessions` matched these rows against; absent when the
   *  request had none or the server predates server-side search. */
  search?: string
  /** Saved gateways this all-profiles answer holds no rows from (not connected, or their read
   *  failed): their known rows are kept, not dropped. Set by the native app's main process. */
  uncovered_connections?: string[]
  /** By covered connection: the agents it was asked for and could not read. Read it through `agentReads`. */
  unread_agents?: Record<string, string[]>
  /** Each machine's own `profile_totals`, by connection id, when the answer spans machines. */
  agent_totals?: Record<string, Record<string, number>>
}

export interface SessionCreateResponse {
  info?: SessionRuntimeInfo
  message_count?: number
  messages?: SessionMessage[]
  messages_omitted?: boolean
  session_id: string
  stored_session_id?: string
}

export type ProjectMembershipEdit =
  | { state: 'assigned'; project_id: string }
  | { state: 'detached' }
  | { state: 'auto' }

export interface SessionInfo {
  archived?: boolean
  cwd?: null | string
  /** Git branch checked out in {@link cwd} when the session started/resumed.
   *  The sidebar groups main-checkout sessions by this so feature-branch work
   *  doesn't collapse under a single directory-named "main" row. Null for
   *  non-git workspaces and sessions created before branch capture landed. */
  git_branch?: null | string
  /** Git repo root that owns {@link cwd} — the authoritative project key,
   *  resolved server-side at cwd-set (and backfilled for history). The sidebar
   *  groups by this instead of probing git in the GUI. Null for non-git
   *  workspaces and not-yet-backfilled rows. */
  git_repo_root?: null | string
  /** Explicit tri-state project membership (`sessions.project_id`):
   *  `null` = folder-infer, `""` = explicitly detached (loose / Home),
   *  non-empty string = explicit project id, `undefined` = older backend predating the column. */
  project_id?: null | string
  ended_at: null | number
  /** Why the row ended (`compression`, `session_reset`, …); absent on older backends. */
  end_reason?: null | string
  id: string
  /** Original root id of a compression chain, when this entry is a projected
   *  continuation tip. Stable across compressions — used as the durable id for
   *  pins so a pinned conversation survives auto-compression. */
  _lineage_root_id?: null | string
  /** Every id on the compression chain (root, intermediates, tip) when this
   *  entry is a projected continuation tip. Intermediates matter: a persisted
   *  tile or route can hold a middle segment's id from when IT was the tip. */
  _lineage_ids?: null | string[]
  /** Provenance of this row when it is a continuation (a projected tip, or a segment read by id):
   *  `'compression'` means the conversation was rotated by automatic context
   *  compression and this row continues a sealed earlier segment — it is NOT a
   *  fresh conversation and NOT a user branch (#121148). Surfaced so the
   *  sidebar can label the lineage; undefined against older backends and for
   *  plain rows and branches. */
  continuation_kind?: 'compression'
  input_tokens: number
  /** Spend for the session, straight off the `sessions` row. `actual` is set
   *  when the provider reported a price; `estimated` is our own pricing-table
   *  math. Both are 0 on subscription auth that never quotes a price, which is
   *  why the sidebar only offers a cost sort when some session has spend. */
  actual_cost_usd?: null | number
  estimated_cost_usd?: null | number
  is_active: boolean
  /** True only when the backend reported a live running turn on this row
   *  (stamped on `projects.tree` / `projects.project_sessions` rows from
   *  in-process running sessions and active turn leases). Unlike
   *  {@link is_active} (a 300s activity window), this is never true for a
   *  finished chat (#175950). */
  is_running?: boolean
  /** Cron run rows only (`source === 'cron'`): the scheduler still OWNS this
   *  never-closed run — its in-flight execution is held by a live process.
   *  Unlike {@link is_active} (a 300s activity window) it stays true through a
   *  long tool call and is false for a zombie whose process died (#88443).
   *  Undefined against older backends and for non-cron rows. */
  scheduler_owned?: boolean
  /** Cron run rows only: the scheduler execution this run session belongs to. */
  cron_execution_id?: null | string
  last_active: number
  message_count: number
  model: null | string
  output_tokens: number
  /** Parent conversation id. Written for genuine /branch forks *and* for
   *  /new / idle / daily resets (durable lineage). Nesting uses
   *  {@link _branched_from} vs {@link _reset_from}, not this field alone. */
  parent_session_id?: null | string
  /** Predecessor of a /new or idle/daily reset. Not a fork — the sidebar
   *  renders these as siblings of the previous topic. */
  _reset_from?: null | string
  /** Parent of a genuine /branch fork. The sidebar nests only these. */
  _branched_from?: null | string
  /** A voice-only chat (a call the live voice answered itself): listed with no message. */
  _voice_chat?: boolean
  /** Durable SQLite message row id of the last inherited message copied when this branch
   *  was created (0 when forked from an empty parent). Authoritative fork boundary across reloads. */
  fork_after_row_id?: null | number
  /** Number of inherited parent messages copied when this branch was created
   *  (stamped for desktop-created branches; optional on older backends). */
  fork_message_count?: null | number
  /** First new user message sent on a branch after forking. */
  first_branch_message?: null | string
  /** True for an internal delegate_task child. Exact-id endpoints return these
   *  rows for direct watch/resume, but ordinary session lists must not surface
   *  them. Undefined against backends predating the projection. */
  is_internal_child?: boolean
  /** Durable server-side pin flag (`sessions.pinned`). The list endpoints
   *  back-fill pinned conversations past their LIMIT, so a pinned row is
   *  always present in a page — which makes this authoritative for the
   *  sidebar's Pinned section and lets a second app adopt pins made
   *  elsewhere. Undefined against a backend predating the flag; treat that as
   *  "no opinion" and leave the local pin set alone. */
  pinned?: boolean
  /** Server-side hide flag (`sessions.hidden`). Hidden rows (canonical Bot
   *  Chats, group-chat plumbing) never reach a sidebar page, so a row
   *  carrying `hidden: true` only exists in the local list through an
   *  optimistic insert or a keep-list carry — the merge must not let it
   *  survive a refresh (#113273). Undefined against older backends; treat
   *  as visible. */
  hidden?: boolean
  /** Derived read state (backend watermark: `last_read_at` vs the newest message,
   *  see `session_unread` in persistence/sqlite/conversation/_store/sessions.py). True when the conversation was
   *  explicitly marked unread or a response arrived after it was last read.
   *  Undefined against a backend predating the flag; treat as read. */
  unread?: boolean
  /** The watermark itself, shared by every device: null = never tracked (reads as read), 0 = marked
   *  unread by hand. Undefined against a backend that does not send it. */
  last_read_at?: null | number
  preview: null | string
  source: null | string
  /** Where the chat was started (`desktop`, `cli`, `telegram`, …); {@link source} names the app it is routed to now. */
  created_source?: null | string
  started_at: number
  title: null | string
  /** Title provenance from the backend (`'derived' | 'llm' | 'user'`). */
  title_source?: 'derived' | 'llm' | 'user' | null
  tool_call_count: number
  /** Origin platform when this session was handed off from a messaging
   *  platform (e.g. a Telegram thread continued in the desktop app). The live
   *  {@link source} becomes local (tui/desktop) after a handoff, so the origin
   *  is preserved here to surface the platform badge on the row. */
  handoff_platform?: null | string
  /** Handoff lifecycle: 'pending' | 'in_progress' | 'completed' | 'failed'. */
  handoff_state?: null | string
  handoff_error?: null | string
  /** Owning profile name, set by the cross-profile aggregator
   *  (`/api/profiles/sessions`). Absent on legacy single-profile responses,
   *  which the UI treats as the default profile. */
  profile?: string
  /** True when {@link profile} is the default profile. */
  is_default_profile?: boolean
  /** Registry connection that owns this row when it came from a CONNECTED
   *  non-primary gateway (Electron's unified-list splice, #88880). Absent for
   *  rows served by the primary/local backend. Opens must route through the
   *  connection-scoped gateway (`ensureGatewayAgent`) when present. */
  connection_id?: string
  /** Client-only marker for a new chat that has not had its first prompt sent.
   *  The sidebar paints it as the muted provisional row under its agent; it is
   *  never part of session history and disappears with its unsent tab. */
  provisional?: boolean
  /** Client-only marker for a search hit in an agent's own Bot Chat. No list shows that chat; a search may,
   *  and its row only opens it, as the agent's card does. */
  bot_chat?: boolean
}

export type TimelineDisplayMetadata =
  | { model: string; provider?: string }
  | {
      delegation_id: string
      task_count: number
      completed_count?: number
      failed_count?: number
      duration_seconds?: number
      display_text?: string
    }
  | { display_text: string }
  // Who the row's producer says it is from (session_rules/display_kinds.py::PRESENTATION_KEY): a delivered
  // result (`notice`) or a person's words (`user`). Rows stored before the declaration existed carry none.
  | { presentation: 'notice' | 'user'; display_text?: string }
  // The prompt this user turn replies to (HADESK-838); optional, older
  // backends/clients simply carry no quote.
  | { reply_to: { author: 'assistant' | 'user'; excerpt: string; message_id?: string; row_id?: number } }
  | { reactions: MessageReaction[] }
  | { tool_result_metadata: ToolResultMetadata }
  | { error?: string; error_surface?: unknown }

/** One emoji reaction on a message. One per author, iOS-Tapback style. */
export interface MessageReaction {
  emoji: string
  author: 'agent' | 'user'
  /** Epoch seconds. */
  at: number
}

export interface SessionMessage {
  /**
   * Full tool arguments for a gateway-projected tool row (`role: 'tool'`).
   * `context` is an 80-char display preview. The expanded tool row rebuilds
   * the full call from this field. Absent on a backend older than this app.
   */
  args?: unknown
  codex_reasoning_items?: unknown
  labels?: ToolLabel[]
  tool_call_labels?: StoredToolCallLabels
  /** Responses-API assistant message items; text parts here are the
   *  user-visible reply when `content` persisted empty (#68321). */
  codex_message_items?: unknown
  content: unknown
  /** True when the backend sent a bounded preview of this tool result (`tool_preview_chars`);
   *  fetch `GET /api/sessions/{id}/messages/{rowId}` on demand for the full body. */
  content_truncated?: boolean
  /** Full UTF-8 byte length of the stored content before preview truncation. */
  content_bytes?: number
  /** Full character length of the stored content before preview truncation. */
  content_chars?: number
  /** Backend-projected user-visible content when a physical row also carries internal model scaffolding. */
  display_content?: unknown
  /** The stored row is a compaction summary (or a reply one was merged into); sent only when true. */
  _compressed_summary?: boolean
  /** Sanitized, profile-authorized public commentary supplied by the history backend. Never recover this from raw replay. */
  display_commentary?: string[]
  /** Display-only reasoning after removing exact public commentary; stored reasoning remains unmodified. */
  display_reasoning?: string
  context?: unknown
  name?: string
  reasoning?: null | string
  reasoning_content?: null | string
  reasoning_details?: unknown
  display_kind?:
    | 'async_delegation_complete'
    | 'auto_continue'
    // A safety-refused turn the backend dropped from the model's context but
    // retained for display (agent/turn_failure_copy.py CONTENT_REFUSED_DISPLAY_KIND).
    | 'content_refused'
    | 'failed_turn'
    | 'hidden'
    | 'model_switch'
    | 'personality_switch'
    | 'process_complete'
    | 'internal_notification'
    | 'steer'
    | string
  /**
   * A backend older than this app can still serve this as unparsed JSON text,
   * so readers must narrow before indexing into it.
   */
  display_metadata?: string | TimelineDisplayMetadata
  role: 'assistant' | 'system' | 'tool' | 'user'
  /**
   * Durable `messages.id` from the backend. Reactions address this row, not
   * the renderer id (one bubble can represent several stored rows).
   *
   * The gateway resume path names it `row_id`; the REST transcript path
   * (`SELECT *`) ships the same value as a numeric `id`. Read both.
   */
  row_id?: number
  id?: number
  /** On a resume snapshot's first row: older compacted rows were left out (its byte budget). */
  archived_truncated?: boolean
  /** Row visibility (0/1; `include_compacted` also serves archived rows) and its rotated-lineage segment. */
  active?: boolean | number
  /** Client-derived (`asSnapshotRow`): a compacted row or one of a rotated ancestor segment: never a rewind target. */
  archived?: boolean
  compacted?: boolean | number
  session_id?: string
  message_uid?: string | null
  text?: unknown
  timestamp?: number
  tool_call_id?: null | string
  tool_calls?: unknown
  tool_name?: string
}

export interface SessionMessageResponse {
  message: SessionMessage
  profile?: string
  session_id: string
}

export interface SessionMessagesResponse {
  /** Profile the page was read from (the serving process's own when the
   *  request named none). Absent on backends that predate the field. */
  profile?: string
  messages: SessionMessage[]
  /** Read contracts the serving backend honours (`session-history-reads-v1`); absent on an older one. */
  capabilities?: string[]
  pagination?: {
    has_more?: boolean
    limit: number
    next_cursor?: null | string
    offset: number
    /** Order the backend actually applied, echoed back from the request.
     *  Absent on backends that predate the `order` param: they answered from
     *  the OLDEST row while still returning this object, so a page may only be
     *  read as a tail when this is `'latest'` (see `pageHonorsLatestOrder`). */
    order?: 'latest' | 'oldest'
    returned: number
  }
  session_id: string
}

export interface SessionResumeResult {
  /** Present when the backend found a fresh crash-interrupted turn and
   *  scheduled its automatic continuation; the turn arrives as a normal
   *  message.start stream right after this resume. */
  auto_continue?: {
    attempt: number
    interrupted_at: number
  }
  hydrating?: boolean
  inflight?: null | {
    assistant?: string
    /** Mid-turn redirect corrections, oldest first. The turn's original prompt
     *  stays in `user`; these are the follow-ups typed while it ran. */
    corrections?: string[]
    /** Parallel to `corrections`: the length of `assistant` already streamed
     *  when each correction was accepted. Lets a resume rebuild arrival order —
     *  the correction bubble lands after the output the user had already seen
     *  and before the output it redirected (#73793). Omitted by older
     *  gateways. */
    correction_offsets?: number[]
    /** Display classification of a synthetic starting prompt (`process_complete`,
     *  `async_delegation_complete`, `hidden`, …) — the same typing the persisted
     *  row gets, so a reconnect renders the live prompt like history will
     *  (#112144). Omitted for genuine user input and by older gateways. */
    display_kind?: SessionMessage['display_kind']
    display_metadata?: SessionMessage['display_metadata']
    /** Retained failed turn: the error the terminal frame carried (the frame
     *  itself may have been lost to a disconnect). */
    error?: string
    /** Structured {layer, code, retryable} descriptor for the retained failed
     *  turn (see agent/error_surface.py). Omitted by older gateways. */
    error_surface?: unknown
    recoverable?: boolean
    status?: string
    streaming?: boolean
    user?: string
  }
  queued?: null | {
    user?: string
  }
  // The oldest gateway approval still waiting for a response. This is returned
  // on resume so a reconnect can restore a prompt whose original event was
  // emitted while the client transport was detached.
  pending_approval?: ApprovalKindFields & {
    allow_permanent?: boolean
    choices?: string[]
    command?: string
    description?: string
    request_id?: string
    smart_denied?: boolean
    why?: string
  }
  // Server→client requests still unanswered for this session (clarify, sudo,
  // vault prompts, …). The shared channel re-delivers them to the request
  // handlers before this response resolves; listed here so resume can tell an
  // authoritative "nothing pending" from a request the handler declined.
  open_requests?: Array<{ id: string; method: string; params: Record<string, unknown> & { session_id?: string } }>
  // The connection operation still blocking this session; resume restores the backend-owned card projection.
  pending_connection?: ConnectionRequestPayload
  info?: SessionRuntimeInfo
  message_count: number
  messages: SessionMessage[]
  messages_omitted?: boolean
  /** Canonical snapshot only: every admission the owner has not finished (queued, started, or `unknown` after a
   *  crash). `info.pending_submissions` is derived from it, and a forwarding owner's `session.info` sends a partial
   *  list under that name. */
  pending?: unknown
  resumed: string
  running?: boolean
  session_id: string
  session_key?: string
  started_at?: number
  status?: string
  /** Latest full task snapshot. Revisions let the renderer reject a response
   * that raced with a newer live update. */
  todo_state?: {
    revision?: number
    todos?: unknown
  }
  /** Epoch seconds the current turn started, or null when idle. */
  turn_started_at?: number | null
}

export interface SessionRuntimeInfo {
  stored_session_id?: string
  /** No agent is bound yet: the backend answered from the stored row (see `usage`). */
  lazy?: boolean
  pending_submissions?: unknown
  /** Canonical snapshot only: a Stop held the queued rows (`session.interrupt` `hold_queue`). */
  queue_held?: boolean
  /** Canonical snapshot only: the session replay epoch and event sequence its pending set reflects. */
  replay_epoch?: string
  last_sequence?: number
  approval_mode?: 'manual' | 'off' | 'smart'
  branch?: string
  config_warning?: string
  credential_warning?: string
  cwd?: string
  desktop_contract?: number
  desktop_protocol?: string
  fast?: boolean
  install_warning?: string
  model?: string
  personality?: string
  provider?: string
  revision?: number
  reasoning_effort?: string
  /** What the route actually sends for `reasoning_effort` (empty when unset; equal when verbatim). */
  reasoning_effort_wire?: string
  running?: boolean
  service_tier?: string
  skills?: Record<string, string[]> | string[]
  tools?: Record<string, string[]>
  usage?: Partial<UsageStats>
  version?: string
  yolo?: boolean
}

export interface UsageStats {
  /** Rolling tokens-per-second over the last ~10 API calls (tui_gateway `_get_usage`). */
  avg_tps?: number
  /** Session prompt-cache hit rate, 0–100. Omitted (not 0) when the provider reports no cache reads. */
  cache_hit_pct?: number
  /** Why the latest prompt-cache miss happened (`agent/prompt_cache_lifecycle/miss.py`); absent until a reply. */
  cache_miss?: PromptCacheMiss
  /** When the prompt cache goes cold, epoch seconds (a past value: cold now); absent while unknown. */
  cache_warm_until?: number
  calls: number
  /** Successful context compressions in the current live agent runtime. */
  compressions?: number
  context_max?: number
  context_percent?: number
  context_estimated?: boolean
  context_source?: string
  context_used?: number
  cost_usd?: number
  input: number
  output: number
  /** Window plans only (tui_gateway `_get_usage`): today's allowance (else the binding one), for the status bar. */
  plan_gauge?: { id: string; label: string; resets_at_ms?: null | number; used_bp: number }
  total: number
}

export interface ContextUsageCategory {
  color: string
  id: string
  label: string
  tokens: number
}

export interface ContextFileSource {
  label: string
  path: string
  chars: number
  est_tokens: number
  loaded: boolean
  status: string
}

export interface ContextBreakdown {
  categories: ContextUsageCategory[]
  context_max: number
  context_percent: number
  context_estimated?: boolean
  context_source?: string
  context_used: number
  estimated_total: number
  model?: string
  context_files?: ContextFileSource[]
}

export interface AnalyticsDailyEntry {
  actual_cost: number
  api_calls: number
  cache_read_tokens: number
  day: string
  estimated_cost: number
  input_tokens: number
  output_tokens: number
  reasoning_tokens: number
  sessions: number
}

export interface AnalyticsModelEntry {
  api_calls: number
  estimated_cost: number
  input_tokens: number
  model: string
  output_tokens: number
  sessions: number
}

export interface AnalyticsResponse {
  by_model: AnalyticsModelEntry[]
  daily: AnalyticsDailyEntry[]
  period_days: number
  skills: {
    summary: AnalyticsSkillsSummary
    top_skills: AnalyticsSkillEntry[]
  }
  /** Per-tool-name call counts. Absent on older backends. */
  tools?: AnalyticsToolEntry[]
  totals: AnalyticsTotals
}

export interface AnalyticsToolEntry {
  count: number
  percentage: number
  tool: string
}

export interface AnalyticsSkillEntry {
  last_used_at: null | number
  manage_count: number
  percentage: number
  skill: string
  total_count: number
  view_count: number
}

export interface AnalyticsSkillsSummary {
  distinct_skills_used: number
  total_skill_actions: number
  total_skill_edits: number
  total_skill_loads: number
}

export interface AnalyticsTotals {
  total_actual_cost: number
  total_api_calls: null | number
  total_cache_read: null | number
  total_estimated_cost: number
  total_input: null | number
  total_output: null | number
  total_reasoning: null | number
  total_sessions: number
}

export interface ProfileCreatePayload {
  soul?: string
  clone_all?: boolean
  clone_from?: null | string
  clone_from_default?: boolean
  name: string
  no_skills?: boolean
}

export interface ProfileInfo {
  /** Presentation-only label override (profile.yaml display_name). */
  display_name?: string
  /** True when `display_name` was synthesized from the host's machine name rather than written in profile.yaml. */
  display_name_from_machine?: boolean
  /** Bot Mode title (profile.yaml ui_meta['hermes-bots'].title) — the name the
   *  Bots roster shows for this profile. Presentation-only. */
  bot_title?: string
  distribution_name?: null | string
  distribution_source?: null | string
  /** Short profile description from profile.yaml when present. */
  description?: string
  /** True when the profile stores a server-side avatar asset. */
  has_avatar?: boolean
  has_env: boolean
  is_default: boolean
  model: null | string
  name: string
  path: string
  provider: null | string
  skill_count: number
  /** Compact plugin UI metadata (such as Bot Mode sections, pins, and appearance). */
  ui_meta?: Record<string, unknown>
}

export interface ProfileSetupCommand {
  command: string
}

// The desktop appearance/interface overlay bundled into a profile export as
// `desktop.json`. Everything optional — an archive exported by an older (or
// non-desktop) Hermes simply carries none of it. See store/profile-share.ts.
export interface ProfileDesktopOverlay {
  /** Overlay schema version (1). */
  version?: number
  /** Skin name (built-in or bundled user theme). */
  skin?: string
  /** Light/dark/system preference. */
  mode?: string
  /** Full user-theme definitions the skin may reference (DesktopTheme JSON). */
  themes?: Record<string, unknown>
  /** Rail color override for this profile. */
  profileColor?: null | string
  /** Layout tree (hermes.desktop.layoutTree.v2 shape). */
  layoutTree?: unknown
  /** Active layout preset id. */
  layoutPreset?: string
}

// ── Projects ───────────────────────────────────────────────────────────────
// A first-class, per-profile, human-named workspace spanning one or more
// folders. Mirrors hermes_cli/projects_db.Project.to_dict().
export interface ProjectFolder {
  path: string
  label: null | string
  is_primary: boolean
  added_at: number
}

export interface ProjectInfo {
  id: string
  slug: string
  name: string
  description: null | string
  icon: null | string
  color: null | string
  board_slug: null | string
  primary_path: null | string
  archived: boolean
  created_at: number
  folders: ProjectFolder[]
  agents?: null | string[]
}

export interface ProjectsPayload {
  projects: ProjectInfo[]
  active_id: null | string
}

export interface ProfileSoul {
  content: string
  exists: boolean
}

/** A profile whose delete did not finish: its files remain, so `hermes profile list` shows it as delete incomplete. */
export interface UnfinishedProfileDelete {
  /** How to finish the delete or keep the profile (CLI commands). */
  message: string
  name: string
  path: string
}

export interface ProfilesResponse {
  profiles: ProfileInfo[]
  /** Absent on older backends. */
  unfinished_deletes?: UnfinishedProfileDelete[]
  /** This gateway answers `POST /api/profiles/sessions/locate`. Absent on older backends. */
  locate_sessions?: boolean
}

export interface SkillInfo extends Partial<CatalogManagedInstallation> {
  provider?: CatalogProvider
  category: string
  description: string
  enabled: boolean
  name: string
  /** Total observed activity (use + view + patch). Absent on older backends. */
  usage?: number
  /** 'agent' = learned/local (editable), 'bundled' = ships with Hermes, 'hub' = installed,
   * 'external' = mounted from skills.external_dirs (externally authored, still editable). */
  provenance?: 'agent' | 'bundled' | 'external' | 'hub' | 'provider'
  /** The skill's folder on its machine. Absent on older backends. */
  path?: string
  /** The name a hub install is recorded under (its folder), which update and removal act on; null for any
   *  other skill. Absent on older backends. */
  hub_name?: string | null
  /** User lock: the AGENT may not change this skill (the user still can). Absent on older backends. */
  locked?: boolean
  /** Set when the installed skill is on the revocation list and cannot load. */
  revoked?: string
}

/** One entry of the built-in optional-skills catalog (optional-skills/ in the
 *  repo) — official skills that ship with Hermes but install on demand. */
export interface OfficialSkillInfo {
  category: string
  description: string
  identifier: string
  installed: boolean
  name: string
  tags: string[]
}

export interface ToolsetInfo {
  configured: boolean
  description: string
  enabled: boolean
  label: string
  name: string
  tools: string[]
}

export interface ToolEnvVar {
  key: string
  prompt: string
  url: string | null
  default: string | null
  is_set: boolean
}

/** Server-computed readiness for a provider picker row. Absent on older
 *  backends that predate the truthful-readiness endpoint. */
export type ToolProviderStatus = 'ready' | 'needs_setup' | 'needs_auth' | 'needs_keys'

export interface ToolProvider {
  name: string
  badge: string
  tag: string
  env_vars: ToolEnvVar[]
  post_setup: string | null
  requires_nous_auth: boolean
  /** True when this is the provider currently written to config (mirrors the
   *  CLI `hermes tools` active-provider detection). */
  is_active: boolean
  /** Honest readiness computed server-side (keys ∧ Nous entitlement ∧
   *  post-setup install state). Optional for older backends. */
  status?: ToolProviderStatus
  /** Web toolset only: the backend key written to web.*backend config
   *  (e.g. 'searxng'). Absent on other toolsets and older backends. */
  web_backend?: string
  /** TTS toolset only: the provider key written to tts.provider when this row
   *  is selected (e.g. 'openai'). Doubles as the config section that holds the
   *  provider's voice/model settings (tts.<key>.*). Absent on other toolsets
   *  and older backends. */
  tts_provider?: string
  /** STT toolset only: the provider key written to stt.provider when this row is selected ('nous'
   *  for the managed row instead), doubling as its stt.<key>.* section. Plugin rows carry their
   *  registered name. Absent on other toolsets and older backends. */
  stt_provider?: string
  /** A credential the runtime also accepts instead of this row's sign-in (xAI's XAI_API_KEY). */
  alt_env_vars?: ToolEnvVar[]
  /** Managed (Nous) rows that need auth: signed out, or signed in on a plan without this feature. */
  auth_detail?: 'signed_out' | 'not_entitled'
  /** Web toolset only: capabilities this backend can serve. Search-only
   *  providers (ddgs, brave-free) report ['search']. */
  capabilities?: WebCapability[]
  /** Set on the "Nous Subscription" rows (e.g. 'web'): served through the
   *  Nous Tool Gateway rather than the user's own key. */
  managed_nous_feature?: null | string
}

/** A web toolset capability — the runtime dispatches web_search and
 *  web_extract to independently configurable backends. */
export type WebCapability = 'search' | 'extract'

export interface ToolsetConfig {
  name: string
  has_category: boolean
  providers: ToolProvider[]
  /** Name of the currently active provider, or null if none is configured. */
  active_provider: string | null
  /** Web toolset only: backend the web_search tool resolves to right now
   *  (web.search_backend → web.backend → credential auto-detect). */
  active_search_backend?: string | null
  /** Web toolset only: backend the web_extract tool resolves to right now. */
  active_extract_backend?: string | null
  /** Web toolset only: web_search / web_extract currently go through the Nous
   *  Tool Gateway (billed to the subscription) instead of the user's own key. */
  search_via_nous?: boolean
  extract_via_nous?: boolean
  /** STT toolset only: what an unset stt.provider runs right now, as a row's selection value
   *  ('nous' when OpenAI rides the managed gateway; 'none' when nothing can; 'disabled' when
   *  speech-to-text is off), null for an explicit pick. Absent on older backends. */
  stt_auto_provider?: string | null
  /** The config keys a pick writes through `PUT .../provider` (e.g. `stt.provider`): the page
   *  saves them only through that route. Absent on older backends. */
  selection_keys?: string[]
}

/** Health status of a terminal execution backend row.
 *
 *  `ready` — usable now; `needs_setup` — selectable but missing a dependency
 *  or credential (detail says which); `unavailable` — the probe itself failed. */
export type TerminalBackendStatus = 'ready' | 'needs_setup' | 'unavailable'

/** One row from `GET /api/tools/terminal/backends`. */
export interface TerminalBackendInfo {
  name: string
  label: string
  description: string
  /** True when this backend is the current `terminal.backend` config value. */
  active: boolean
  status: TerminalBackendStatus
  /** Setup guidance / probe detail for non-ready rows (empty when ready). */
  detail: string
}

/** Shape of `GET /api/tools/terminal/backends`. */
export interface TerminalBackendsResponse {
  active: string
  backends: TerminalBackendInfo[]
}

/** One model row from a toolset backend's catalog (image/video gen). */
export interface ToolsetModel {
  id: string
  display: string
  speed: string
  strengths: string
  price: string
}

/** Shape of `GET /api/tools/toolsets/{name}/models`. */
export interface ToolsetModelsResponse {
  name: string
  has_models: boolean
  provider?: string | null
  plugin?: string | null
  models: ToolsetModel[]
  current: string | null
  default: string | null
}

/** Shape of `GET /api/tools/computer-use/status`.
 *
 *  cua-driver runs on macOS, Windows, and Linux. `ready` is the single OS-aware
 *  readiness signal: on macOS both TCC grants (Accessibility + Screen
 *  Recording, which attach to cua-driver's own `com.trycua.driver` identity,
 *  not Hermes); elsewhere, driver health from `cua-driver doctor`. `null`
 *  means unknown (binary missing / probe failed). */
export interface ComputerUsePermissionSource {
  attribution?: string
  executable?: string
  note?: string
  pid?: number
  responsible_ppid?: number
}

export interface ComputerUseCheck {
  label: string
  status: string
  message: string
}

export interface ComputerUseStatus {
  /** `sys.platform`: "darwin" | "win32" | "linux" | ... */
  platform: string
  /** cua-driver has a runtime backend for this platform. */
  platform_supported: boolean
  /** cua-driver binary resolved on PATH. */
  installed: boolean
  /** e.g. "cua-driver 0.5.1", or null when unknown. */
  version: string | null
  /** Unified readiness — both TCC grants (macOS) or driver health (else). */
  ready: boolean | null
  /** Whether a permission grant flow exists (macOS-only TCC). */
  can_grant: boolean
  /** Cross-platform `cua-driver doctor` probes. */
  checks: ComputerUseCheck[]
  /** macOS TCC detail — `null` off macOS or when unknown. */
  accessibility: boolean | null
  screen_recording: boolean | null
  screen_recording_capturable: boolean | null
  source: ComputerUsePermissionSource | null
  /** Populated when the status probe itself failed. */
  error: string | null
}

export interface SessionSearchResult {
  /** Whether the matched session is archived. Older gateways may omit it. */
  archived?: boolean
  /** Recency of the matched conversation, straight from the sessions row —
   *  present on hits backed by a rich row (the search endpoint fills it).
   *  Used to order unloaded hits honestly; falls back to session_started. */
  last_active?: number | null
  /** Lineage root of the matched conversation. Stable across compression and
   *  used as the durable pin id; falls back to session_id when absent. */
  lineage_root?: string | null
  model: string | null
  role: string | null
  /** Live compression tip of the matched conversation — resume by this id. */
  session_id: string
  session_started: number | null
  snippet: string
  source: string | null
  created_source?: string | null
  /** Real session title from the sessions table; the backend enriches every
   *  search hit with it (web_routers/sessions.py add_lineage_result), absent
   *  for untitled sessions. The sidebar maps it onto the synthesized row so
   *  search hits show the actual name, not the matched-message snippet. */
  title?: string | null
  /** Profile that served the hit. Search is profile-scoped, so this is the
   *  owning profile — the one a synthesized row's actions must route to.
   *  Older gateways omit it; callers fall back to the requested scope. */
  profile?: string | null
}

export interface SessionSearchResponse {
  results: SessionSearchResult[]
}

export interface LogsResponse {
  file: string
  lines: string[]
}

export interface PlatformStatus {
  error_code?: string
  error_message?: string
  state: string
  updated_at: string
}

export interface StatusResponse {
  active_sessions: number
  /** False on a config backend with no config.yaml (Remote Config): backup and restore copy that
   *  file and the backend refuses them. Signed-in callers only; absent on an older backend. */
  config_file_tooling?: boolean
  /** Config blocks whose entries PUT /api/config can remove (its `unset` field), e.g.
   *  `personalities`. Absent on an older backend, which keeps a removed entry. */
  config_unset?: string[]
  /** Whether server-backed File Browser rename (`POST /api/fs/rename`) is supported for the
   *  requested profile. Signed-in callers only; absent on an older backend. */
  fs_rename?: boolean
  /** True while an SSH profile's asynchronous `fs_rename` capability probe is still in flight. */
  fs_rename_pending?: boolean
  config_path: string
  config_version: number
  env_path: string
  gateway_exit_reason: string | null
  gateway_health_url: string | null
  /** Seconds since housekeeping last stamped gateway_state.json; set only when the process is alive
   *  but the stamp is past the freshness TTL (loop/housekeeping wedged). null when healthy. */
  gateway_heartbeat_stale_s?: number | null
  gateway_pid: number | null
  gateway_platforms: Record<string, PlatformStatus>
  gateway_running: boolean
  /** Every profile the gateway process serves when the polled profile is carried by the shared
   *  multiplexer (e.g. ['default', 'alpha', 'beta']); null/absent for a standalone gateway. */
  gateway_shared_with?: string[] | null
  gateway_state: string | null
  gateway_updated_at: string | null
  hermes_home: string
  latest_config_version: number
  /** Whether `browser.use_real_profile` can work on the machine running Hermes (a supported default
   *  Chromium is installed there). Signed-in callers only; absent on an older backend. */
  real_browser_profile?: boolean
  /** Why `real_browser_profile` is false: no supported default Chromium, or one that has never been
   *  launched and so has no profile to copy yet, or a browser engine that can't load one. Absent when it is true. */
  real_browser_profile_blocker?: 'engine' | 'no_default_browser' | 'no_profile'
  release_date: string
  version: string
}

// ── Managed local runtime (llama.cpp) ──────────────────────────

export interface LocalModelPlacement {
  window?: number
  window_label?: string
  spilled?: boolean
  granted_window?: number
  granted_window_label?: string
}

export interface LocalModelLoadProgress {
  stage: string
  value: number
  percent: number
}

export interface LocalModelsStatus {
  enabled: boolean
  tag: string
  configured_tag: string
  update_available: boolean
  runtime_installed: boolean
  runtime_backend: string | null
  server_running: boolean
  server_base_url: string | null
  active_model_id: string | null
  loaded_models: Record<string, string>
  /** Models loading into memory right now: real per-tensor load percent. */
  loading?: Record<string, LocalModelLoadProgress>
  placement?: Record<string, LocalModelPlacement>
  models: { id: string; size_bytes: number; size_label: string }[]
  models_dir: string
}

export type { LocalGpu, LocalHardware } from './local-hardware'

export interface LocalCatalogModel {
  id: string
  display_name: string
  description: string
  size_bytes: number
  size_label: string
  native_context: number
  native_context_label: string
  recommended: boolean
  /** Why the resolver picked this entry (recommended rows only):
   *  product-default | best-quality-resident | speed-gated-quality.
   *  Renders as the Recommended badge's tooltip. */
  recommended_reason?: string | null
  downloaded: boolean
  downloaded_model_id?: string | null
  downloaded_quant?: string | null
  mtp: boolean
  vision?: boolean
  fits: boolean
  fit_summary: string
  fit_detail?: string
  model_id?: string
  quant?: string
  quant_reason?: string
  quant_validated?: boolean
  variant_count?: number
  start_window?: number
  start_window_label?: string
  spilled?: boolean
}

export interface LocalRuntimeJob {
  job_id: string
  kind: 'model-activate' | 'model-download' | 'quickstart' | 'runtime-install'
  target: string
  model_id: string | null
  status: 'done' | 'error' | 'paused' | 'running'
  phase: string
  detail: string
  total_bytes: number | null
  done_bytes: number
  percent?: number
  /** Smoothed transfer rate (bytes/sec) and remaining seconds. Present only
   * while a download is actually moving — absent when parked or settled, so a
   * stale speed never reads as the live one. */
  bytes_per_sec?: number | null
  eta_seconds?: number | null
  error: string | null
  /** Which file ranges of the source plan are fetched vs banked — present
   * while a plan (multi-file or cached+fresh mix) is in flight. */
  ranges?: Record<string, [number, number][]>
  /** Control flags: false while the job is in a phase that cannot park
   * (server start, default assignment, non-download quickstart legs). */
  can_pause?: boolean
  can_resume?: boolean
  /** The backend has accepted a pause request; the status flips when the
   * downloader actually parks. */
  pause_requested?: boolean
}

export interface ActionResponse {
  name: string
  ok: boolean
  pid: number
  action_id?: string
  already_running?: boolean
  forced?: boolean
}

export interface UpdateActiveWorkUnit {
  kind: 'chat' | 'managed' | 'session' | 'cron' | 'delegation' | 'process' | string
  session_key?: string | null
  session_id?: string | null
  profile?: string | null
  title?: string | null
  model?: string | null
  current_tool?: string | null
  elapsed_s?: number | null
  waiting_for_user?: boolean
  pid?: number | null
  job_id?: string | null
  work_id?: string | null
}

export interface UpdateActiveWorkResponse {
  active_work: UpdateActiveWorkUnit[]
  count: number
}

export interface CancelUpdateResponse {
  ok: boolean
  cancelled: boolean
  pending_exit?: boolean
}

export interface UpdateReceiptSummary {
  outcome: 'running' | 'success' | 'partial' | 'failed' | 'refused' | string
  started_at: string | null
  finished_at: string | null
  pre_sha: string | null
  post_sha: string | null
  post_version: string | null
  fleet_states: string[]
  /** Post-commit steps a committed (successful) update still owes. */
  followups?: Array<{ step: string; reason: string }>
  user_action?: { step: string; reason: string } | null
  /** Dashboard action that wrote the receipt; null for a CLI-run update. */
  action_id?: string | null
}

export interface ActionStatusResponse {
  exit_code: number | null
  lines: string[]
  name: string
  pid: number | null
  running: boolean
  /** hermes-update only: durable completion identity recovered from update.log. */
  action_id?: string
  /** hermes-update only: summary of the durable update receipt (#91277 bullet 3) —
   *  the authoritative outcome record, present even when the dashboard
   *  restarted itself mid-action and lost its in-memory registries. */
  receipt?: UpdateReceiptSummary
  /** hermes-update only: true while waiting on in-flight work before pausing. */
  waiting_for_idle?: boolean
  /** hermes-update only, from Desktop's SSH update gate: a live updater that has not stalled holds the machine's marker. */
  update_marker_held?: boolean
  /** hermes-update only: true before checkout/package mutation begins. */
  can_cancel?: boolean
  /** hermes-update only: true after Cancel won the pre-commit gate while rollback finishes. */
  cancelling?: boolean
  /** hermes-update only: true when the finished run ended via cancellation (durable across polls/gate cleanup). */
  cancelled?: boolean
  /** hermes-update only: remaining seconds reported in the current wait window. */
  wait_remaining_s?: number | null
  /** hermes-update only: structured active work holding the pause. */
  active_work?: UpdateActiveWorkUnit[]
}

export interface BackendUpdateCommit {
  sha: string
  summary: string
  author: string
  at: number
}

/** Shape of `GET /api/hermes/update/check` — the backend's own update state.
 *  Used by the desktop's remote update overlay so the backend version (not the
 *  Electron client clone) drives "what's changed + Install" in remote mode. */
export interface BackendUpdateCheckResponse {
  install_method: string
  current_version: string
  behind: number | null
  update_available: boolean
  /** A stable release this build already contains: applying it moves back. */
  rollback_to?: null | string
  /** A stable release `hermes update` refuses: the backend stays on its build. */
  held?: 'downgrade' | null
  /** Resolved update channel (absent/null on main/branch tracks or older backends). */
  channel?: null | string
  branch?: null | string
  /** Resolved release version for pinned release channels, e.g. `0.22.0`. */
  source_version?: null | string
  /** True when the checkout is proven ahead of the channel's latest published release; null when
   *  that relation is unknown (the backend still keeps its build) or the track pins no release. */
  ahead_of_release?: boolean | null
  can_apply: boolean
  /** True when the connected backend is a git source install that can persist a channel via
   *  `POST /api/hermes/update/channel`. Absent on older backends that predate channel switching. */
  channel_selectable?: boolean
  update_command: string | null
  message: string | null
  commits?: BackendUpdateCommit[]
}

export interface AuxiliaryTaskAssignment {
  base_url: string
  /** Plugin tasks with `inherit_from` only: the route the task resolves to right now
   *  (the base slot's while this slot is unpinned). Absent on older backends. */
  effective?: { base_url: string; model: string; provider: string }
  /** Set only on plugin-registered tasks (PluginContext.register_auxiliary_task):
   *  the plugin's display name / description / owning plugin id. Built-in tasks
   *  are labelled client-side via i18n. Absent on older backends. */
  hint?: string
  /** Plugin tasks only: the slot this one follows until it is pinned itself. */
  inherit_from?: null | string
  label?: string
  /** Backend verdict (`agent/model_metadata.py::is_local_endpoint`) that `base_url`
   *  is a loopback/LAN/mDNS endpoint. Absent on older backends. */
  local_endpoint?: boolean
  model: string
  plugin?: string
  provider: string
  /** Task-level effort override (`auxiliary.<task>.reasoning_effort`); null/absent
   *  means the task inherits the main agent's effort. */
  reasoning_effort?: null | string
  task: string
}

export interface AuxiliaryModelsResponse {
  main: { model: string; provider: string }
  tasks: AuxiliaryTaskAssignment[]
}

export interface MoaModelSlot {
  provider: string
  model: string
  /** Optional per-slot reasoning effort — round-tripped, not edited here. */
  reasoning_effort?: string
  enabled?: boolean
}

export interface MoaConfigResponse {
  default_preset: string
  active_preset: string
  presets: Record<
    string,
    {
      aggregator: MoaModelSlot
      aggregator_temperature: number
      degraded_reference_policy: 'loud' | 'silent'
      enabled: boolean

      reference_models: MoaModelSlot[]
      reference_temperature: number

      /** Fan-out cadence (user_turn default | per_iteration | every_n:N) — round-tripped. */
      fanout?: string
      reference_timeout: number | null
    }
  >
  aggregator: MoaModelSlot
  aggregator_temperature: number
  degraded_reference_policy: 'loud' | 'silent'
  enabled: boolean

  reference_models: MoaModelSlot[]
  reference_temperature: number
  reference_timeout: number | null
}

export interface ModelAssignmentRequest {
  /** Optional API key for a custom/local endpoint. Persisted to model.api_key
   *  (where the runtime reads it) for self-hosted endpoints that require auth.
   *  Only honored for custom/local providers on the main slot. */
  api_key?: string
  /** OpenAI-compatible endpoint URL. Only honored for custom/local providers
   *  on the main slot — wires a self-hosted endpoint into runtime resolution. */
  base_url?: string
  /** Ack for selection-guard warnings (expensive / data-training tiers). */
  confirm_expensive_model?: boolean
  model: string
  provider: string
  /** Auxiliary only. Omitted → leave the task's override alone; null → clear it
   *  (inherit); a level → set it. */
  reasoning_effort?: null | string
  scope: 'main' | 'auxiliary'
  task?: string
}

/** An auxiliary task still pinned to a provider that differs from the
 *  newly-selected main provider after a main-model switch. */
export interface StaleAuxAssignment {
  /** Endpoint the pin bills, when the source knows it (the auxiliary config
   *  read carries it; the switch echo doesn't). Part of the desktop's
   *  stale-aux dismissal fingerprint so a repointed endpoint re-arms the
   *  warning. Optional: backend `stale_aux` responses predate the field. */
  base_url?: string
  task: string
  provider: string
  model: string
}

/** One configured MCP server row from `GET /api/mcp/servers`. */
export interface McpServerSummary {
  name: string
  transport: string
  command: string | null
  args: string[]
  url: string | null
  enabled: boolean
  tools: string[] | null
}

export interface McpServerTestResponse {
  ok: boolean
  error?: string
  tools: { name: string; description: string }[]
}

export type MemoryProviderStatus = 'missing' | 'needs_config' | 'ready' | 'unavailable'

/** `GET /api/memory` — active provider + built-in memory file sizes. */
export interface MemoryStatusResponse {
  /** Configured external provider; `''` = built-in memory only. */
  active: string
  providers: {
    name: string
    description: string
    available: boolean
    configured: boolean
    status: MemoryProviderStatus
    /** Listed without loading it, so its readiness is not known yet; absent on older backends. */
    not_loaded?: boolean
  }[]
  builtin_files: { memory: number; user: number }
  /** Write-approval records waiting for review; absent on older backends. */
  pending_count?: number
}

// Pending memory writes and the star map graph live in their own modules;
// re-exported here so the REST type surface stays one import path.
export type {
  PendingMemoryApproveResponse,
  PendingMemoryDiscardResponse,
  PendingMemoryItem,
  PendingMemoryOperation,
  PendingMemoryResponse
} from './pending-memory'
export type { StarmapCluster, StarmapEdge, StarmapGraph, StarmapMemoryCard, StarmapNode } from './starmap'

/** `GET /api/curator` — background skill-curator status. */
export interface CuratorStatusResponse {
  enabled: boolean
  paused: boolean
  interval_hours: number | null
  last_run_at: string | null
  min_idle_hours: number | null
  stale_after_days: number | null
  archive_after_days: number | null
}

/** `POST /api/ops/debug-share` — `hermes debug share --nous`: the bundle went privately to Nous
 *  storage; support finds it by the staff-only view URL or, failing that, the reference id. */
export interface DebugShareResponse {
  ok: boolean
  destination: 'nous'
  view_url: null | string
  upload_id: null | string
  expires_at: null | string
  redacted: boolean
}

export interface ModelAssignmentResponse {
  /** Persisted endpoint URL for custom/local providers (echoed back). */
  base_url?: string
  /** Toolset keys auto-routed through the Nous Tool Gateway as a result of
   *  switching the main provider to Nous. Empty unless provider === 'nous'
   *  and the user is a paid subscriber with unconfigured tools. */
  gateway_tools?: string[]
  confirm_message?: string
  confirm_required?: boolean
  model?: string
  ok: boolean
  provider?: string
  reset?: boolean
  scope?: string
  /** Auxiliary slots still pinned to a different provider than the new main.
   *  Switching main never clears aux pins; this lets the UI warn the user
   *  their helper tasks aren't following the switch. Only set on scope:'main'. */
  stale_aux?: StaleAuxAssignment[]
  tasks?: string[]
}
