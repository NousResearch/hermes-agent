/**
 * Desktop love/hate telemetry: which areas get used, which buttons get
 * pressed, what gets in the way, what gets turned off, and where first run
 * stops. No UI of its own — every fact is a counter wired into an existing
 * interaction, reported over the shared-metrics RPCs (`shared_metrics.desktop_*`).
 *
 * Opt-in only. Everything here is gated on `$desktopMetricsGate`, the focused
 * profile's `telemetry.shared_metrics.enabled` as last read from the backend
 * (the same switch the consent strip and Settings › Privacy write). While it is
 * not `on` no measurements are persisted or sent; turning it off purges payloads,
 * revokes sleeping peer collectors, and drops main's pending renderer-crash record. Binding
 * another (connection, profile) forgets the gate until that profile's switch is
 * read, so nothing of one profile is ever kept or sent under another's.
 *
 * Before the first-run consent answer, onboarding transitions are held in memory
 * only (never persisted or sent) and replayed if the user opts in during that
 * app session; a known "no" drops them.
 *
 * Every value is a code-defined id from the closed sets below (mirrored by
 * hermes_cli/observability/shared_metrics_contract.py, which collapses any
 * stranger to `other`). Never a session id, path, message, bot name or setting
 * value.
 *
 * Local state (localStorage, under the `hermes.desktop.metrics.v1:<hash of connection|profile>`
 * scope, written only while on): each unsent UTC day in its own `:frames:day:<day>` record
 * (aggregated action counts, per-mode activity, bot count) and a small `:frames:meta` record
 * (areas already reported today, per-day caps, the onboarding latch). Today's counters are
 * incremented in memory and coalesced into one write per window; a write merges this window's
 * delta over the last durable view, so peer windows add instead of overwriting each other and
 * older days are never parsed or rewritten. Metadata-gated events (once-per-day areas, capped
 * friction/dislikes, onboarding) instead merge that record under the coordination lock before
 * deciding, so peer windows report each event once. A pre-split single-blob record is migrated
 * once on read. Frame histograms and visible time use single-writer journals under the same
 * scope's `:frames` family. A finished day waits for peer visible tails to checkpoint or exceed
 * the suspend limit. Off retains only a payload-free revocation token; no local owner id crosses
 * the RPC boundary.
 */

import { randomUuid } from '@hermes/shared'
import { atom } from 'nanostores'

import { $apiRequestScope } from '@/api/client'
import { $workspaceMode } from '@/components/pane-shell/workspace-scope'
import { KEYBIND_ACTION_IDS, KEYBIND_READONLY } from '@/lib/keybinds/actions'
import { readJson, writeJson } from '@/lib/storage'

import {
  activateConnectionScope,
  flushConnectionDays,
  noteConnectionInUse,
  purgeConnectionMetrics,
  releaseConnectionScope,
  renameConnectionMetricsScope,
  setConnectionMetricsPermit
} from './desktop-connection-metrics'
import { sendDesktopDaily } from './desktop-metrics-daily'
import { type DesktopFrameConsent, DesktopFrameMetrics } from './desktop-metrics-frames'
import {
  type DesktopOnboardingEvent,
  type DesktopOnboardingStep,
  FIRST_USE_STEPS,
  type OnboardingOrder,
  updateOnboarding
} from './desktop-metrics-onboarding'
import { IA_ACTION_IDS } from './ia-metrics-contract'
import type { SharedMetricsRequester } from './shared-metrics'

// ── closed vocabularies ───────────────────────────────────────────────────────

/** Settings views (SETTINGS_VIEWS in app/settings/index.tsx) → area. */
const SETTINGS_AREAS: Record<string, DesktopFeatureArea> = {
  about: 'settings_about',
  billing: 'settings_billing',
  'config:advanced': 'settings_config_advanced',
  'config:appearance': 'settings_config_appearance',
  'config:browser': 'settings_config_browser',
  'config:chat': 'settings_config_chat',
  'config:memory': 'settings_config_memory',
  'config:model': 'settings_config_model',
  'config:safety': 'settings_config_safety',
  'config:voice': 'settings_config_voice',
  'config:workspace': 'settings_config_workspace',
  // Legacy alias: the Connections tab redirects to Gateways.
  connections: 'settings_gateway',
  gateway: 'settings_gateway',
  keybinds: 'settings_keybinds',
  keys: 'settings_keys',
  notifications: 'settings_notifications',
  providers: 'settings_providers',
  sessions: 'settings_sessions',
  vault: 'settings_vault'
}

export type DesktopFeatureArea =
  | 'agents'
  | 'appearance_art_custom'
  | 'appearance_art_default'
  | 'appearance_art_none'
  | 'appearance_mode_auto'
  | 'appearance_mode_dark'
  | 'appearance_mode_light'
  | 'artifacts'
  | 'bot_mode'
  | 'browser_pane'
  | 'capabilities'
  | 'classic_sidebar'
  | 'command_center'
  | 'command_palette'
  | 'cron'
  | 'extension_page'
  | 'file_pane'
  | 'find_in_page'
  | 'interface_mode_advanced'
  | 'interface_mode_simple'
  | 'kanban'
  | 'messaging'
  | 'model_picker'
  | 'other'
  | 'profiles'
  | 'projects'
  | 'review_pane'
  | 'session_import'
  | 'session_picker'
  | 'session_search'
  | 'session_switcher'
  | 'settings_about'
  | 'settings_billing'
  | 'settings_config_advanced'
  | 'settings_config_appearance'
  | 'settings_config_browser'
  | 'settings_config_chat'
  | 'settings_config_memory'
  | 'settings_config_model'
  | 'settings_config_safety'
  | 'settings_config_voice'
  | 'settings_config_workspace'
  | 'settings_gateway'
  | 'settings_keybinds'
  | 'settings_keys'
  | 'settings_notifications'
  | 'settings_other'
  | 'settings_providers'
  | 'settings_sessions'
  | 'settings_vault'
  | 'sidebar_messaging_eligible'
  | 'sidebar_messaging_hidden'
  | 'sidebar_messaging_tooltip_shown'
  | 'simplified_sidebar'
  | 'skins'
  | 'starmap'
  | 'terminal_pane'
  | 'voice_conversation'
  | 'voice_dictation'
  | 'voice_read_aloud_on'
  | 'voice_read_aloud_played'
  | 'voice_wake_word_fired'
  | 'voice_wake_word_on'
  | 'webhooks'

/** First path segment of a full-page route (APP_ROUTES) → area. Chat paths carry session ids and map to nothing. */
const ROUTE_AREAS: Record<string, DesktopFeatureArea> = {
  agents: 'agents',
  artifacts: 'artifacts',
  capabilities: 'capabilities',
  'command-center': 'command_center',
  // The rail split the old page in two; both keep the one closed area id.
  connections: 'capabilities',
  cron: 'cron',
  kanban: 'kanban',
  messaging: 'messaging',
  profiles: 'profiles',
  'session-import': 'session_import',
  settings: 'settings_other',
  starmap: 'starmap',
  webhooks: 'webhooks'
}

export function settingsArea(view: string): DesktopFeatureArea {
  return SETTINGS_AREAS[view] ?? 'settings_other'
}

/** The area a full-page route opens, or null for chat/session routes. Contributed
 *  plugin pages (one-segment paths the core does not own) are `extension_page`. */
export function routeArea(pathname: string, contributedPaths: readonly string[] = []): DesktopFeatureArea | null {
  const segment = pathname.replace(/^\/+/, '').split(/[/?#]/)[0] ?? ''

  if (!segment || segment === 'settings') {
    return null
  }

  if (ROUTE_AREAS[segment]) {
    return ROUTE_AREAS[segment]
  }

  return contributedPaths.includes(`/${segment}`) ? 'extension_page' : null
}

export type DesktopFrictionKind =
  'backend_disconnect' | 'error_toast' | 'limit_card_shown' | 'notice_dismissed' | 'renderer_crash' | 'slow_frame'

/** notifyError's summary rules (store/notifications.ts) → category. */
export type ErrorToastCategory =
  | 'api_key_missing'
  | 'api_key_rejected'
  | 'disk_full'
  | 'gateway_auth_failed'
  | 'method_not_allowed'
  | 'microphone_permission'
  | 'other'
  | 'pool_slot_timeout'
  | 'restart_required'
  | 'rpc_out_of_sync'
  | 'storage_failure'
  | 'timeout'
  | 'unclassified'

export type DesktopNoticeId =
  | 'artifacts_partial_load'
  | 'background_queue_stuck'
  | 'backend_skew'
  | 'billing_banner'
  | 'billing_block'
  | 'build_discontinued'
  | 'client_behind'
  | 'composer_queue_stuck'
  | 'credits'
  | 'free_tier_notice'
  | 'gateway_error'
  | 'gui_skew'
  | 'install_method'
  | 'mcp_health'
  | 'model_warning'
  | 'other'
  | 'restored_draft'
  | 'runtime_not_ready'
  | 'session_compress'
  | 'terminal_backend'
  | 'tip'
  | 'update_available'
  | 'voice_live_unavailable'
  | 'voice_stop_hint'

/** Stable toast ids the Desktop code passes to notify() → notice id. */
const NOTICE_IDS: Record<string, DesktopNoticeId> = {
  'artifacts-partial-load': 'artifacts_partial_load',
  'backend-contract-skew': 'backend_skew',
  'client-update-after-backend': 'client_behind',
  'composer-queue-stuck': 'composer_queue_stuck',
  'desktop-build-discontinued': 'build_discontinued',
  'desktop-update-available': 'update_available',
  'gui-contract-skew': 'gui_skew',
  'install-method-not-supported': 'install_method',
  'runtime-not-ready': 'runtime_not_ready',
  'terminal-backend-unavailable': 'terminal_backend',
  'voice-live-unavailable': 'voice_live_unavailable',
  'voice-stop-hint': 'voice_stop_hint'
}

/** Toast ids with a data suffix (session id, provider, server key): only the prefix counts. */
const NOTICE_PREFIXES: readonly (readonly [string, DesktopNoticeId])[] = [
  ['billing-block:', 'billing_block'],
  ['composer-background-queue-stuck-', 'background_queue_stuck'],
  ['credits.', 'credits'],
  ['gateway-error:', 'gateway_error'],
  ['mcp-health-', 'mcp_health'],
  ['model-warning-confirm-', 'model_warning'],
  ['session-compress:', 'session_compress']
]

export function noticeIdForToast(id: string): DesktopNoticeId {
  return NOTICE_IDS[id] ?? NOTICE_PREFIXES.find(([prefix]) => id.startsWith(prefix))?.[1] ?? 'other'
}

export type RendererCrashDetail = 'crash' | 'killed' | 'oom' | 'other'
export type BackendDisconnectDetail = 'backend_exit' | 'network' | 'other' | 'timeout'
export type SlowFrameBucket = '100ms_to_250ms' | '1s_to_5s' | '250ms_to_1s' | 'gte_5s'

export function slowFrameBucket(durationMs: number): SlowFrameBucket | null {
  if (!(durationMs >= 100)) {
    return null
  }

  return durationMs < 250
    ? '100ms_to_250ms'
    : durationMs < 1000
      ? '250ms_to_1s'
      : durationMs < 5000
        ? '1s_to_5s'
        : 'gte_5s'
}

/** The color mode in effect (themes/context.tsx `ThemeMode`) → its daily-unique state area. */
export type AppearanceModeState = 'appearance_mode_auto' | 'appearance_mode_dark' | 'appearance_mode_light'

export function appearanceModeState(mode: string): AppearanceModeState {
  return mode === 'light' ? 'appearance_mode_light' : mode === 'dark' ? 'appearance_mode_dark' : 'appearance_mode_auto'
}

/** The interface mode this window shows (store/interface-mode.ts) → its daily-unique state area. */
export type InterfaceModeState = 'interface_mode_advanced' | 'interface_mode_simple'

export function interfaceModeState(mode: string): InterfaceModeState {
  return mode === 'simple' ? 'interface_mode_simple' : 'interface_mode_advanced'
}

/** Long-animation-frame histogram buckets: the browser reports frames of 50 ms and up, so the first
 *  band sits below the 100 ms slow_frame threshold; the rest match slowFrameBucket. */
export type LongFrameBucket = '50ms_to_100ms' | SlowFrameBucket

export function longFrameBucket(durationMs: number): LongFrameBucket | null {
  return durationMs >= 50 && durationMs < 100 ? '50ms_to_100ms' : slowFrameBucket(durationMs)
}

export type DesktopFrictionDetail =
  BackendDisconnectDetail | DesktopNoticeId | ErrorToastCategory | 'free_plan_limit' | RendererCrashDetail | SlowFrameBucket

/** Button presses that dispatch no keybinding action get a stable id here (and
 *  in DESKTOP_BUTTON_ACTION_IDS on the backend). Everything else uses its
 *  KEYBIND_ACTIONS id (lib/keybinds/actions.ts). */
export const DESKTOP_BUTTON_ACTIONS = {
  composerAttach: 'composer.attach',
  composerVoiceOptions: 'composer.voice_options',
  messageCopy: 'message.copy',
  messageRetry: 'message.retry',
  sidebarEnableSettings: 'sidebar.simplified.enable_settings',
  sidebarDisable: 'sidebar.simplified.disable',
  viewPlans: 'view_plans',
  voiceReadAloudOff: 'voice.read_aloud.off',
  voiceReadAloudOn: 'voice.read_aloud.on',
  voiceWakeWordOff: 'voice.wake_word.off',
  voiceWakeWordOn: 'voice.wake_word.on'
} as const

export type DesktopActionVia = 'click' | 'menu' | 'palette' | 'shortcut' | 'state'

/** Built-in action ids (DESKTOP_ACTION_IDS on the backend); anything else — a plugin's palette
 *  command or keybinding, a numbered slot (`profile.switch.3`) — is `other`. */
const ACTION_IDS: ReadonlySet<string> = new Set(
  [
    ...KEYBIND_ACTION_IDS,
    ...IA_ACTION_IDS,
    ...KEYBIND_READONLY.map(action => action.id),
    ...Object.values(DESKTOP_BUTTON_ACTIONS)
  ].filter(id => !/\.\d+$/.test(id))
)

export type DesktopDislikeSignal =
  | 'cancelled'
  | 'feature_disabled'
  | 'quick_close'
  | 'rage_click'
  | 'setting_off_default'
  | 'sidebar_disabled_reason'
  | 'undo'

export type DesktopFlowId =
  | 'command_palette'
  | 'free_tier_sign_in'
  | 'keybind_capture'
  | 'model_picker'
  | 'project_create'
  | 'provider_oauth'
  | 'session_picker'
  | 'session_switcher'

export type DesktopFeatureToggle =
  | 'backdrop'
  | 'bot_activity_toasts'
  | 'composer_popout_gestures'
  | 'intro_splash'
  | 'native_notifications'
  | 'notification_kind'
  | 'reactions'
  | 'simplified_sidebar'
  | 'thread_timeline'
  | 'tips'
  | 'tours'
  | 'vibe_hearts'
  | 'read_aloud'
  | 'wake_word'

export type DesktopUndoTarget = 'closed_tab' | 'restored_draft'

export type DesktopMode = 'bots' | 'sessions'

// ── limits ────────────────────────────────────────────────────────────────────

const STATE_KEY = 'hermes.desktop.metrics.v1'
/** Friction per (kind, detail) per day; slow frames per bucket per day. */
const FRICTION_DAILY_CAP = 20
const SLOW_FRAME_DAILY_CAP = 5
const DISLIKE_DAILY_CAP = 20
const QUICK_CLOSE_MS = 5000
const RAGE_CLICK_WINDOW_MS = 1000
const RAGE_CLICK_COUNT = 3
/** A gap between interactions longer than this is idle, not active time. */
export const ACTIVE_IDLE_GAP_MS = 5 * 60_000
const PENDING_DAYS_MAX = 7
/** Activity coalesces into one small write per window instead of one blob rewrite per event. */
const PERSIST_DEBOUNCE_MS = 1500

const LONG_FRAME_BUCKETS: readonly LongFrameBucket[] = [
  '50ms_to_100ms',
  '100ms_to_250ms',
  '250ms_to_1s',
  '1s_to_5s',
  'gte_5s'
]

const QUEUE_MAX = 50
const PRE_CONSENT_MAX = 100
const DROP_SETTLE_MS = 3000

// ── state ─────────────────────────────────────────────────────────────────────

interface ModeDay {
  activeMs: number
  messages: number
}

interface DayAggregate {
  actions: Record<string, number>
  botCount: number
  day: string
  /** Pre-journal payload, retained only until its deterministic copy is durably observed. */
  frames?: Partial<Record<LongFrameBucket, number>>
  visibleMs?: number
  modes: Partial<Record<DesktopMode, ModeDay>>
}

interface MetricsMeta {
  areas: string[]
  caps: Record<string, number>
  day: string
  onboarding: { open: Record<string, string>; sent: string[] }
  v: 1
}

interface MetricsState {
  areas: string[]
  caps: Record<string, number>
  onboarding: { open: Record<string, string>; sent: string[] }
  today: DayAggregate
  v: 1
}

/** Today's counters stay here until a coalesced write. `base` is the last durable view, so a
 *  write adds only this window's delta to whatever peer windows stored meanwhile. */
interface MetricsBuffer {
  base: MetricsState
  collector: DesktopFrameMetrics
  dirty: boolean
  scope: string
  state: MetricsState
}

/** `on`/`off` = the focused profile's collection switch as last read; `null` = not known yet. */
export type DesktopMetricsGate = 'off' | 'on' | null

export const $desktopMetricsGate = atom<DesktopMetricsGate>(null)

/** One id per renderer load: an onboarding step still open from another load was abandoned. */
const LAUNCH_ID = randomUuid()

/** Hash of the bound `connection|profile`: names the local record and main's crash consent. */
let boundOwner: string | null = requestScopeOwner()
let scope = scopeKey(boundOwner)
let request: SharedMetricsRequester | null = null
let queue: (() => void)[] = []
let flushingDays = false
/** Onboarding transitions before the consent answer (memory only); null once the answer is known. */
let preConsent: (() => void)[] | null = []
let botCount = 0
let lastInteractionAt = 0
const areaOpenedAt = new Map<string, number>()
const openFlows = new Map<DesktopFlowId, boolean>()
let pendingDrop: { detail: BackendDisconnectDetail; timer: ReturnType<typeof setTimeout> } | null = null
let lastBackendExitAt = 0
const recentClicks = new Map<string, number[]>()
let visibleMaxSpanMs = 0
let frameMetrics: DesktopFrameMetrics | null = null
let gateOwner = 0
let buffer: MetricsBuffer | null = null
let persistTimer: ReturnType<typeof setTimeout> | null = null

function requestScopeOwner(): string {
  const { connectionId, profile } = $apiRequestScope.get()

  return `${connectionId ?? ''}|${profile?.trim() || 'default'}`
}

/** `connection|profile` is the published request scope. An unset half has not been published
 *  (the launch profile / the local pool): the binder names it from its own fallback
 *  (use-desktop-metrics), so any value matches it. A published half must match exactly. */
function ownsRequestScope(candidate: string | null): boolean {
  if (candidate === null) {
    return false
  }

  const { connectionId, profile } = $apiRequestScope.get()
  const at = candidate.lastIndexOf('|')

  return (
    (connectionId === null || candidate.slice(0, at) === connectionId) &&
    (profile === null || candidate.slice(at + 1) === (profile.trim() || 'default'))
  )
}

export function desktopMetricsEnabled(): boolean {
  return ownsRequestScope(boundOwner) && $desktopMetricsGate.get() === 'on'
}

/** FNV-1a: the local key never carries a profile name. */
function scopeKey(value: string): string {
  let hash = 0x811c9dc5

  for (let i = 0; i < value.length; i++) {
    hash = Math.imul(hash ^ value.charCodeAt(i), 0x01000193)
  }

  return (hash >>> 0).toString(16).padStart(8, '0')
}

function stateKey(): string {
  return `${STATE_KEY}:${scope}`
}

/** One unsent UTC day per key. The records ride the frame family so a withdrawal or a profile
 *  rename, which already cover that whole prefix, never leave an unsent day behind. */
function dayKey(day: string): string {
  return `${stateKey()}:frames:day:${day}`
}

function dayKeys(): string[] {
  const prefix = `${stateKey()}:frames:day:`
  const days: string[] = []

  try {
    for (let index = 0; index < window.localStorage.length; index += 1) {
      const key = window.localStorage.key(index)

      if (key?.startsWith(prefix)) {
        days.push(key.slice(prefix.length))
      }
    }
  } catch {
    // Unavailable storage cannot contribute a stored day.
  }

  return days.sort()
}

/** Per-profile metadata: today's dedupe sets and the install-wide onboarding latch. */
function metaKey(): string {
  return `${stateKey()}:frames:meta`
}

function utcDay(now = Date.now()): string {
  return new Date(now).toISOString().slice(0, 10)
}

function emptyDay(day: string, botCount: number): DayAggregate {
  return { actions: {}, botCount, day, modes: {} }
}

/** Anything for `shared_metrics.desktop_daily` (button presses, mode use). */
function dayHasDailyUse(day: DayAggregate): boolean {
  return (
    Object.values(day.actions).some(n => n > 0) ||
    Object.values(day.modes).some(mode => (mode?.activeMs ?? 0) > 0 || (mode?.messages ?? 0) > 0)
  )
}

function finite(value: unknown): number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : 0
}

function readDay(raw: unknown, collector: DesktopFrameMetrics): DayAggregate | null {
  if (!raw || typeof raw !== 'object' || typeof (raw as DayAggregate).day !== 'string') {
    return null
  }

  const source = raw as Partial<DayAggregate>
  const actions: Record<string, number> = {}

  for (const [key, count] of Object.entries(source.actions ?? {})) {
    actions[key] = finite(count)
  }

  const modes: DayAggregate['modes'] = {}

  for (const mode of ['bots', 'sessions'] as const) {
    const entry = source.modes?.[mode]

    if (entry) {
      modes[mode] = { activeMs: finite(entry.activeMs), messages: finite(entry.messages) }
    }
  }

  const frames: Partial<Record<LongFrameBucket, number>> = {}

  for (const bucket of LONG_FRAME_BUCKETS) {
    const count = finite(source.frames?.[bucket])

    if (count > 0) {
      frames[bucket] = count
    }
  }

  const visibleMs = finite(source.visibleMs)

  const legacy = visibleMs > 0 || Object.keys(frames).length > 0
    ? { frames, visibleMs }
    : null

  const adopted = legacy ? collector.adopt(source.day as string, legacy) : true

  return {
    actions,
    botCount: finite(source.botCount),
    day: source.day as string,
    ...(!adopted && legacy ? legacy : {}),
    modes
  }
}

interface MetaSource {
  areas?: unknown
  caps?: unknown
  day?: unknown
  onboarding?: { open?: unknown; sent?: unknown }
}

function sanitizeMeta(raw: MetaSource | null): MetricsMeta {
  const day = utcDay()
  const current = raw?.day === day
  const onboarding = raw?.onboarding

  return {
    areas: current && Array.isArray(raw?.areas) ? raw.areas.filter(area => typeof area === 'string') : [],
    caps: current && raw?.caps && typeof raw.caps === 'object' ? { ...(raw.caps as Record<string, number>) } : {},
    day,
    onboarding: {
      open: onboarding?.open && typeof onboarding.open === 'object'
        ? { ...(onboarding.open as Record<string, string>) }
        : {},
      sent: Array.isArray(onboarding?.sent) ? onboarding.sent.filter(key => typeof key === 'string') : []
    },
    v: 1
  }
}

function emptyState(day: string, observedBotCount: number): MetricsState {
  return {
    areas: [],
    caps: {},
    onboarding: { open: {}, sent: [] },
    today: emptyDay(day, observedBotCount),
    v: 1
  }
}

function cloneDay(day: DayAggregate): DayAggregate {
  const modes: DayAggregate['modes'] = {}

  for (const mode of ['bots', 'sessions'] as const) {
    const entry = day.modes[mode]

    if (entry) {
      modes[mode] = { ...entry }
    }
  }

  return {
    actions: { ...day.actions },
    botCount: day.botCount,
    day: day.day,
    ...(day.frames ? { frames: { ...day.frames } } : {}),
    ...(day.visibleMs ? { visibleMs: day.visibleMs } : {}),
    modes
  }
}

function cloneState(state: MetricsState): MetricsState {
  return {
    areas: [...state.areas],
    caps: { ...state.caps },
    onboarding: { open: { ...state.onboarding.open }, sent: [...state.onboarding.sent] },
    today: cloneDay(state.today),
    v: 1
  }
}

/** Add this window's delta over `base` to whatever a peer stored meanwhile; legacy frame fields
 *  stay with the stored record so their adoption is settled once, not replayed. */
function mergeDay(stored: DayAggregate, view: DayAggregate, base: DayAggregate): DayAggregate {
  const actions = { ...stored.actions }

  for (const [key, count] of Object.entries(view.actions)) {
    const delta = count - (base.actions[key] ?? 0)

    if (delta > 0) {
      actions[key] = (actions[key] ?? 0) + delta
    }
  }

  const modes: DayAggregate['modes'] = {}

  for (const mode of ['bots', 'sessions'] as const) {
    const now = view.modes[mode]
    const was = base.modes[mode]
    const reported = stored.modes[mode]

    if (now || reported) {
      modes[mode] = {
        activeMs: (reported?.activeMs ?? 0) + Math.max(0, (now?.activeMs ?? 0) - (was?.activeMs ?? 0)),
        messages: (reported?.messages ?? 0) + Math.max(0, (now?.messages ?? 0) - (was?.messages ?? 0))
      }
    }
  }

  return {
    actions,
    botCount: Math.max(stored.botCount, view.botCount),
    day: view.day,
    ...(stored.frames || stored.visibleMs ? { frames: stored.frames, visibleMs: stored.visibleMs ?? 0 } : {}),
    modes
  }
}

/** Dedupe sets union, caps take the larger peer count, and an onboarding step this window closed
 *  stays closed even when a peer still has it open. */
function mergeMeta(stored: MetricsMeta, view: MetricsMeta, base: MetricsMeta): MetricsMeta {
  const caps = { ...stored.caps }

  for (const [key, used] of Object.entries(view.caps)) {
    caps[key] = Math.max(caps[key] ?? 0, used)
  }

  const open = { ...stored.onboarding.open }

  for (const step of Object.keys(base.onboarding.open)) {
    if (!(step in view.onboarding.open)) {
      delete open[step]
    }
  }

  for (const [step, launch] of Object.entries(view.onboarding.open)) {
    if (base.onboarding.open[step] !== launch) {
      open[step] = launch
    }
  }

  return {
    areas: [...new Set([...stored.areas, ...view.areas])],
    caps,
    day: view.day,
    onboarding: {
      open,
      // Three-way like `open`: a key this window un-latched (an undelivered first-use step) stays out.
      sent: [
        ...new Set([
          ...stored.onboarding.sent.filter(key => view.onboarding.sent.includes(key) || !base.onboarding.sent.includes(key)),
          ...view.onboarding.sent
        ])
      ]
    },
    v: 1
  }
}

function writeDay(target: MetricsBuffer): void {
  const day = target.state.today.day
  const stored = readDay(readJson<DayAggregate>(dayKey(day)), target.collector) ?? emptyDay(day, 0)
  const merged = mergeDay(stored, target.state.today, target.base.today)

  writeJson(dayKey(day), merged)
  target.state.today = merged
  target.base.today = cloneDay(merged)
}

function writeMeta(target: MetricsBuffer): void {
  const merged = mergeMeta(
    sanitizeMeta(readJson<MetaSource>(metaKey())),
    {
      areas: target.state.areas,
      caps: target.state.caps,
      day: target.state.today.day,
      onboarding: target.state.onboarding,
      v: 1
    },
    {
      areas: target.base.areas,
      caps: target.base.caps,
      day: target.base.today.day,
      onboarding: target.base.onboarding,
      v: 1
    }
  )

  writeJson(metaKey(), merged)
  target.state.areas = merged.areas
  target.state.caps = merged.caps
  target.state.onboarding = merged.onboarding
  // Only the metadata settled: a pending day delta still belongs to `base.today`.
  target.base.areas = [...merged.areas]
  target.base.caps = { ...merged.caps }
  target.base.onboarding = { open: { ...merged.onboarding.open }, sent: [...merged.onboarding.sent] }
}

/** Peer windows of one profile share `metaKey`: adopt its latest dedupe sets and caps under the
 *  coordination lock before deciding what this window may still report. */
function adoptStoredMeta(target: MetricsBuffer): void {
  const stored = sanitizeMeta(readJson<MetaSource>(metaKey()))

  target.state.areas = stored.areas
  target.state.caps = stored.caps
  target.state.onboarding = stored.onboarding
  target.base.areas = [...stored.areas]
  target.base.caps = { ...stored.caps }
  target.base.onboarding = { open: { ...stored.onboarding.open }, sent: [...stored.onboarding.sent] }
}

interface LegacyState {
  areas?: unknown
  caps?: unknown
  onboarding?: MetaSource['onboarding']
  pending?: unknown
  today?: unknown
}

/** Move a pre-split blob (one key holding every day) to per-day keys once. The old key is
 *  dropped only after every day and the metadata are durably readable again. */
function migrateLegacy(collector: DesktopFrameMetrics): void {
  const legacy = readJson<LegacyState>(stateKey())

  if (!legacy || typeof legacy !== 'object' || (!('today' in legacy) && !('pending' in legacy))) {
    return
  }

  const days = [legacy.today, ...(Array.isArray(legacy.pending) ? legacy.pending : [])]
    .map(entry => readDay(entry, collector))
    .filter((day): day is DayAggregate => day !== null)

  for (const day of days) {
    // Another window may have migrated this day first, with newer counts: keep that copy.
    if (!readJson(dayKey(day.day))) {
      writeJson(dayKey(day.day), day)
    }
  }

  const stored = readJson<MetaSource>(metaKey())
  const migrated = sanitizeMeta({
    areas: legacy.areas,
    caps: legacy.caps,
    day: days.some(day => day.day === utcDay()) ? utcDay() : '',
    onboarding: legacy.onboarding
  })

  writeJson(metaKey(), stored ? mergeMeta(sanitizeMeta(stored), migrated, sanitizeMeta(null)) : migrated)

  if (days.every(day => readJson(dayKey(day.day)) !== null) && readJson(metaKey()) !== null) {
    writeJson(stateKey(), null)
  }
}

function ensureBuffer(collector: DesktopFrameMetrics): MetricsBuffer {
  if (buffer?.collector === collector) {
    return buffer
  }

  migrateLegacy(collector)

  const day = utcDay()
  const rawToday = readJson<DayAggregate>(dayKey(day))
  const rawMeta = readJson<MetaSource>(metaKey())
  const today = readDay(rawToday, collector) ?? emptyDay(day, botCount)
  const meta = sanitizeMeta(rawMeta)

  const state: MetricsState = {
    areas: [...meta.areas],
    caps: { ...meta.caps },
    onboarding: { open: { ...meta.onboarding.open }, sent: [...meta.onboarding.sent] },
    today,
    v: 1
  }

  buffer = { base: cloneState(state), collector, dirty: !rawToday || !rawMeta, scope, state }

  return buffer
}

/** Close a finished UTC day under its own key and start the next one; older days are untouched. */
function rollBuffer(target: MetricsBuffer): void {
  const day = utcDay()

  if (target.state.today.day === day) {
    return
  }

  writeDay(target)

  const onboarding = target.state.onboarding
  const reported = target.base.onboarding

  target.state = emptyState(day, botCount)
  target.state.onboarding = onboarding
  target.base = emptyState(day, botCount)
  target.base.onboarding = { open: { ...reported.open }, sent: [...reported.sent] }
  target.dirty = true
}

/** Keep at most a week of unsent days, dropping the oldest keys first. */
function pruneDays(): void {
  const old = dayKeys().filter(day => day < utcDay())

  for (const day of old.slice(0, Math.max(0, old.length - PENDING_DAYS_MAX))) {
    writeJson(dayKey(day), null)
  }
}

/** Persist today's buffered counters (under the lock, unless the page is going away). A sync
 *  write may outlive a just-published scope change: those counters still belong to the old scope. */
function persistBuffer(target: MetricsBuffer): void {
  if (target.scope !== scope || frameMetrics !== target.collector || !target.collector.isCurrent() ||
    $desktopMetricsGate.get() !== 'on') {
    return
  }

  migrateLegacy(target.collector)

  if (target.state.today.day !== utcDay()) {
    rollBuffer(target)
  }

  if (!target.dirty) {
    return
  }

  writeDay(target)
  writeMeta(target)
  pruneDays()
  target.dirty = false
}

function persistBufferedMetrics(sync = false): Promise<void> | undefined {
  if (persistTimer !== null) {
    clearTimeout(persistTimer)
    persistTimer = null
  }

  const target = buffer

  if (sync) {
    if (target) {
      persistBuffer(target)
    }

    return undefined
  }

  if (!desktopMetricsEnabled() || !frameMetrics?.isCurrent()) {
    return undefined
  }

  const collector = frameMetrics

  return collector
    .checkpoint(Date.now(), () => {
      if (target && target.scope === scope && frameMetrics === target.collector && target.collector === collector) {
        persistBuffer(target)
      }
    })
    ?.then(() => undefined)
}

function persistDirtyBufferedMetrics(): Promise<void> | undefined {
  return buffer?.dirty ? persistBufferedMetrics() : undefined
}
function schedulePersist(): void {
  if (persistTimer !== null) {
    return
  }

  persistTimer = setTimeout(() => {
    persistTimer = null
    void persistBufferedMetrics()
  }, PERSIST_DEBOUNCE_MS)
}

/** Apply one observation to today's counters in memory; storage writes are coalesced. */
function withState<T = void>(
  fn?: (current: MetricsState) => T,
  after?: (result: T) => void,
  collector = frameMetrics
): T | undefined {
  if (!desktopMetricsEnabled() || !collector?.isCurrent() || frameMetrics !== collector) {
    return undefined
  }

  const current = ensureBuffer(collector)

  if (current.state.today.day !== utcDay()) {
    rollBuffer(current)
  }

  const result = fn?.(current.state)

  current.dirty = true
  schedulePersist()

  if (result !== undefined) {
    after?.(result)
  }

  return result
}

/** Metadata-gated observations (dedupe sets, daily caps, onboarding latch) are rare but must
 *  agree across windows: read the peer-written `metaKey` under the coordination lock, decide,
 *  and write it back before the caller may report. */
function withMetaState<T = void>(
  fn: (current: MetricsState) => T,
  after?: (result: T) => void,
  collector = frameMetrics
): Promise<T | undefined> | undefined {
  if (!desktopMetricsEnabled() || !collector?.isCurrent() || frameMetrics !== collector) {
    return undefined
  }

  const owner = scope
  const current = collector
  const currentOwner = () =>
    scope === owner && frameMetrics === current && current.isCurrent() && desktopMetricsEnabled()

  return current.checkpoint(Date.now(), () => {
    if (!currentOwner()) {
      return undefined
    }

    const target = ensureBuffer(current)

    if (target.state.today.day !== utcDay()) {
      rollBuffer(target)
    }

    adoptStoredMeta(target)

    const result = fn(target.state)

    writeMeta(target)

    return result
  })?.then(result => {
    if (!currentOwner() || result === undefined) {
      return result
    }

    after?.(result)

    return result
  })
}

function send(method: string, params: Record<string, unknown>): void {
  if (!desktopMetricsEnabled()) {
    return
  }

  if (!request) {
    queue = [...queue, () => send(method, params)].slice(-QUEUE_MAX)

    return
  }

  void request(method, params).catch(() => undefined)
}

/** Take one slot of a per-day cap; false once it is spent. */
function takeCap(current: MetricsState, key: string, cap: number): boolean {
  const used = current.caps[key] ?? 0

  if (used >= cap) {
    return false
  }

  current.caps[key] = used + 1

  return true
}

// ── recording API (every entry point is a silent no-op unless on) ───────────

/** An area opened. Reported once per UTC day; the open time also arms quick_close. */
export function recordFeatureUse(area: DesktopFeatureArea, now = Date.now()): void {
  if (!desktopMetricsEnabled() || !frameMetrics?.isCurrent()) {
    return
  }

  areaOpenedAt.set(area, now)
  void withMetaState(current => {
    if (current.areas.includes(area)) {
      return false
    }

    current.areas = [...current.areas, area]

    return true
  }, fresh => {
    if (fresh) {
      send('shared_metrics.desktop_feature_use', { area })
    }
  })
}

/** An area closed: within QUICK_CLOSE_MS of opening it is a quick_close dislike. */
export function noteAreaClosed(area: DesktopFeatureArea, now = Date.now()): void {
  const openedAt = areaOpenedAt.get(area)

  areaOpenedAt.delete(area)

  if (openedAt !== undefined && now - openedAt < QUICK_CLOSE_MS) {
    recordDislike('quick_close', area)
  }
}

/** Track a boolean open-state for an area: false→true counts use, true→false may be a quick close. */
export function trackArea(area: DesktopFeatureArea, open: boolean, now = Date.now()): void {
  if (open) {
    recordFeatureUse(area, now)
  } else {
    noteAreaClosed(area, now)
  }
}

/** A flow/dialog opened (true) or closed (false). Closing one that never
 *  reached `completeFlow` is a `cancelled` dislike. */
export function trackFlow(flow: DesktopFlowId, open: boolean): void {
  if (!desktopMetricsEnabled()) {
    return
  }

  if (open) {
    openFlows.set(flow, false)

    return
  }

  const completed = openFlows.get(flow)

  openFlows.delete(flow)

  if (completed === false) {
    recordDislike('cancelled', flow)
  }
}

/** The open flow did what it was opened for (a palette command ran, a model was picked). */
export function completeFlow(flow: DesktopFlowId): void {
  if (openFlows.has(flow)) {
    openFlows.set(flow, true)
  }
}

/** The primary gateway socket dropped after a healthy boot. Classified a few
 *  seconds later: a backend process exit around it makes it `backend_exit`, a
 *  gateway switch starting in the window (Restart Hermes recycles the backend
 *  before the switch flag rises) cancels it. */
export function noteBackendDrop(reason: 'timeout' | null, now = Date.now()): void {
  if (pendingDrop || !desktopMetricsEnabled()) {
    return
  }

  const detail: BackendDisconnectDetail =
    now - lastBackendExitAt < DROP_SETTLE_MS ? 'backend_exit' : (reason ?? 'network')

  pendingDrop = {
    detail,
    timer: setTimeout(() => {
      const settled = pendingDrop

      pendingDrop = null

      if (settled) {
        recordFriction('backend_disconnect', settled.detail)
      }
    }, DROP_SETTLE_MS)
  }
}

/** Main reported the local backend process exited (not during a switch). */
export function noteBackendExited(now = Date.now()): void {
  lastBackendExitAt = now

  if (pendingDrop) {
    pendingDrop.detail = 'backend_exit'
  }
}

/** A deliberate gateway switch began: a drop still settling was part of it. */
export function cancelPendingBackendDrop(): void {
  if (pendingDrop) {
    clearTimeout(pendingDrop.timer)
    pendingDrop = null
  }
}

export function recordFriction(
  kind: DesktopFrictionKind,
  detail: DesktopFrictionDetail
): Promise<void> | undefined {
  return withMetaState(
    current => takeCap(current, `friction:${kind}:${detail}`, kind === 'slow_frame' ? SLOW_FRAME_DAILY_CAP : FRICTION_DAILY_CAP),
    fresh => {
      if (fresh) {
        send('shared_metrics.desktop_friction', { detail, kind })
      }
    }
  )?.then(() => undefined)
}

export function recordDislike(
  signal: DesktopDislikeSignal,
  target: DesktopFeatureArea | DesktopFeatureToggle | DesktopFlowId | DesktopUndoTarget | string,
  setting?: string,
  profile?: null | string
): void {
  void withMetaState(current => takeCap(current, `dislike:${signal}`, DISLIKE_DAILY_CAP), fresh => {
    if (fresh) {
      send('shared_metrics.desktop_dislike', {
        ...(setting ? { setting, signal, target: 'setting' } : { signal, target }),
        ...(profile ? { profile } : {})
      })
    }
  })
}

const MAX_SETTING_KEYS_PER_SAVE = 10

/** Dotted leaf keys of a config patch (`display.show_reasoning`). Arrays are leaves. */
export function configPatchKeys(patch: unknown, prefix = ''): string[] {
  if (!patch || typeof patch !== 'object' || Array.isArray(patch)) {
    return prefix ? [prefix] : []
  }

  return Object.entries(patch as Record<string, unknown>).flatMap(([key, value]) =>
    configPatchKeys(value, prefix ? `${prefix}.${key}` : key)
  )
}

/** A Settings autosave landed. Only keys the config schema publishes go out (never a key below a
 *  user-named container such as `providers.<name>`); the backend reads the saved values itself and
 *  records whether each moved to or away from its default. */
export function recordSettingsSaved(
  patch: unknown,
  published: Readonly<Record<string, unknown>>,
  profile?: null | string
): void {
  const keys = configPatchKeys(patch).filter(key => Object.hasOwn(published, key))

  for (const key of keys.slice(0, MAX_SETTING_KEYS_PER_SAVE)) {
    recordDislike('setting_off_default', 'setting', key, profile)
  }
}

/** A shipped feature toggled. Only the on→off edge is a signal. */
export function recordFeatureToggle(toggle: DesktopFeatureToggle, wasOn: boolean, isOn: boolean): void {
  if (wasOn && !isOn) {
    recordDislike('feature_disabled', toggle)
  }
}

/** A button/shortcut/palette/menu press, aggregated per day and reported once in the daily report. */
export function recordAction(rawAction: string, via: DesktopActionVia, now = Date.now()): void {
  const action = ACTION_IDS.has(rawAction) ? rawAction : 'other'

  void withState(current => {
    const key = `${action}|${via}`

    current.today.actions[key] = (current.today.actions[key] ?? 0) + 1
  })

  if (via !== 'click' || !desktopMetricsEnabled()) {
    return
  }

  const clicks = [...(recentClicks.get(action) ?? []).filter(at => now - at < RAGE_CLICK_WINDOW_MS), now]

  if (clicks.length >= RAGE_CLICK_COUNT) {
    recentClicks.delete(action)
    recordDislike('rage_click', action)
  } else {
    recentClicks.set(action, clicks)
  }
}

/** A user interaction (pointer/key/wheel): active time accrues to the current
 *  Desktop mode for every gap up to ACTIVE_IDLE_GAP_MS; a longer gap was idle. */
export function noteInteraction(now = Date.now(), mode: DesktopMode = $workspaceMode.get()): void {
  if (!desktopMetricsEnabled()) {
    return
  }

  const gap = lastInteractionAt ? now - lastInteractionAt : 0

  lastInteractionAt = now
  noteBoundConnection(now)

  void withState(current => {
    const entry = (current.today.modes[mode] ??= { activeMs: 0, messages: 0 })

    if (gap > 0 && gap <= ACTIVE_IDLE_GAP_MS) {
      entry.activeMs += gap
    }
  })
}

/** The user sent a message from a session in `mode` (a bot-owned tile is `bots`). */
export function noteMessageSent(mode: DesktopMode = $workspaceMode.get()): void {
  void withState(current => {
    const entry = (current.today.modes[mode] ??= { activeMs: 0, messages: 0 })

    entry.messages += 1

    const storedSent = sanitizeMeta(readJson<MetaSource>(metaKey())).onboarding.sent
    const sent = storedSent.length > 0 ? [...new Set([...storedSent, ...current.onboarding.sent])] : current.onboarding.sent

    return !sent.includes('first_message:completed') && sent.some(key => !key.startsWith('first_message:'))
  }, onboarded => {
    if (onboarded) {
      recordOnboarding('first_message', 'completed')
    }
  })
}

/** A batch of long animation frames seen while the window was visible (durations in ms). */
export function recordLongFrames(durations: readonly number[]): void {
  if ($desktopMetricsGate.get() === 'on') {
    frameMetrics?.record(durations.map(longFrameBucket).filter((bucket): bucket is LongFrameBucket => bucket !== null))
  }
}

/** Main-window lifetime; spans longer than the tick period plus slack are uncredited suspend gaps. */
export function trackDesktopVisibleTime(maxSpanMs: number): () => void {
  visibleMaxSpanMs = maxSpanMs
  frameMetrics?.track(maxSpanMs)

  return () => {
    frameMetrics?.track(0)
    visibleMaxSpanMs = 0
  }
}

/** Configured bots (Bot Mode roster = Hermes profiles) — a count, never names. */
export function setDesktopBotCount(count: number): void {
  const observed = Math.max(0, Math.floor(finite(count)))

  botCount = observed
  void withState(current => {
    current.today.botCount = Math.max(current.today.botCount, observed)
  })
}

/** Hold a first-run transition until the consent answer: true when held (or dropped: no is known). */
function heldForConsent(replay: () => void): boolean {
  if (!ownsRequestScope(boundOwner)) {
    return true
  }

  if ($desktopMetricsGate.get() === 'on') {
    return false
  }

  if (preConsent && preConsent.length < PRE_CONSENT_MAX) {
    preConsent.push(replay)
  }

  return true
}

/** One first-run step transition, once per (step, event) per profile. A step
 *  reached but not completed is remembered; if it is still open on a later
 *  load, it was abandoned. */
export function recordOnboarding(step: DesktopOnboardingStep, event: DesktopOnboardingEvent, order?: OnboardingOrder): void {
  const owner = scope

  if (FIRST_USE_STEPS.has(step)) {
    // First-use steps are never held for a later answer: before opt-in they are not collected at
    // all (no retrospective replay), and a step for another agent than the bound one is dropped.
    if (!ownsRequestScope(boundOwner) || $desktopMetricsGate.get() !== 'on' || !ownsFirstUseOwner(order?.owner)) {
      return
    }
  }

  // A held transition replays only for the profile it happened on, never under another one.
  if (heldForConsent(() => scope === owner && recordOnboarding(step, event, order))) {
    return
  }

  const update = (current: MetricsState) => updateOnboarding(LAUNCH_ID, current, step, event, order)

  void withMetaState(update, fresh => {
    if (!fresh) {
      return
    }

    if (FIRST_USE_STEPS.has(step)) {
      sendFirstUse(step, event)
    } else {
      send('shared_metrics.desktop_onboarding', { event, step })
    }
  })
}

/** An explicit transition owner must name exactly the bound `connection|profile` (two connections
 *  that both have a `default` profile are different agents). Absent = the bound agent itself. */
function ownsFirstUseOwner(target: OnboardingOrder['owner']): boolean {
  if (target === undefined) {
    return true
  }

  if (target === null || boundOwner === null) {
    return false
  }

  const at = boundOwner.lastIndexOf('|')

  return (target.connectionId ?? '') === boundOwner.slice(0, at) &&
    (target.profile?.trim() || 'default') === boundOwner.slice(at + 1)
}

let firstUseChain: Promise<void> = Promise.resolve()
let firstUseSeq = 0
/** A failed first-use delivery drops the steps already queued behind it (same consent permit): their
 *  parent is not recorded, so the backend would reject them. Steps recorded afterwards go out. */
let brokenFirstUse: { permit: number; through: number } | null = null

/** First-use steps depend on each other in the backend latch, so they go out one at a time, each
 *  after the previous one settled, to the requester and profile that recorded it. One that is not
 *  delivered (consent withdrawn, the profile or gateway switched, the call failed) is un-latched for
 *  that profile so a later attempt can record it again instead of every child step being dropped. */
function sendFirstUse(step: DesktopOnboardingStep, event: DesktopOnboardingEvent): void {
  const owner = scope
  const requester = request
  const key = `${step}:${event}`
  // The consent cohort that recorded the step: delivery and rollback both need it still live.
  const permit = gateOwner
  const collector = frameMetrics
  const live = () =>
    scope === owner && gateOwner === permit && frameMetrics === collector && collector?.isCurrent() === true &&
    desktopMetricsEnabled()

  if (!requester) {
    // Reconnect must use the same ordered delivery as a connected gateway (same cohort only).
    queue = [...queue, () => live() && sendFirstUse(step, event)].slice(-QUEUE_MAX)

    return
  }

  const seq = ++firstUseSeq

  firstUseChain = firstUseChain.then(async () => {
    const behindFailure = brokenFirstUse?.permit === permit && seq <= brokenFirstUse.through

    if (!live() || request !== requester || behindFailure) {
      // Undelivered: un-latch only within the live cohort that latched it.
      forgetFirstUse(live, collector, key)

      return
    }

    try {
      await requester('shared_metrics.desktop_onboarding', { event, step })
    } catch {
      if (live()) {
        // A failed parent must not let its queued children through (the backend would drop them).
        brokenFirstUse = { permit, through: firstUseSeq }
      }

      forgetFirstUse(live, collector, key)
    }
  })
}

function forgetFirstUse(live: () => boolean, collector: DesktopFrameMetrics | null, key: string): void {
  // A stale (withdrawn / re-opted / peer-revoked / switched) failure never touches a newer cohort's latch.
  if (!live()) {
    return
  }

  void withMetaState(({ onboarding }) => {
    onboarding.sent = onboarding.sent.filter(sent => sent !== key)
  }, undefined, collector)
}

/** A step ended without an event of its own (skipped past, cancelled): no
 *  longer open, so the next launch does not call it abandoned. */
export function closeOnboardingStep(step: DesktopOnboardingStep): void {
  if (heldForConsent(() => closeOnboardingStep(step))) {
    return
  }

  void withMetaState(current => {
    const open = { ...current.onboarding.open }

    delete open[step]
    current.onboarding.open = open
  })
}

// ── lifecycle ─────────────────────────────────────────────────────────────────

function reportAbandonedSteps(): void {
  void withMetaState(current => {
    const abandoned: DesktopOnboardingStep[] = []

    for (const [step, launch] of Object.entries(current.onboarding.open)) {
      if (launch !== LAUNCH_ID && updateOnboarding(LAUNCH_ID, current, step as DesktopOnboardingStep, 'abandoned')) {
        abandoned.push(step as DesktopOnboardingStep)
      }
    }

    return abandoned
  }, abandoned => {
    for (const step of abandoned) {
      send('shared_metrics.desktop_onboarding', { event: 'abandoned', step })
    }
  })
}

function flushFrameDays(owner: string, requester: SharedMetricsRequester, collector: DesktopFrameMetrics | null): void {
  if (!collector || scope !== owner || request !== requester || $desktopMetricsGate.get() !== 'on') {
    return
  }

  const frames = collector
  const current = () =>
    frameMetrics === frames && scope === owner && request === requester && $desktopMetricsGate.get() === 'on'

  // Checked per day under the freeze lock: a receipt that lands after midnight makes a new day eligible.
  void frames.flush(requester, current, day => {
    const record = readDay(readJson<DayAggregate>(dayKey(day)), frames)

    return !record?.frames && !record?.visibleMs
  })
}

/** Unsent finished days, oldest first, each read from its own key. */
function pendingDays(collector: DesktopFrameMetrics): DayAggregate[] {
  const today = utcDay()
  const days: DayAggregate[] = []

  for (const day of dayKeys()) {
    if (day >= today) {
      continue
    }

    const record = readDay(readJson<DayAggregate>(dayKey(day)), collector)

    if (record) {
      days.push(record)
    }
  }

  return days
}

/** Rewrite one stored day under the lock, or report that a withdrawal already purged it. */
function mutateStoredDay(
  collector: DesktopFrameMetrics,
  day: string,
  change: (record: DayAggregate) => void
): Promise<boolean | undefined> | undefined {
  return collector.checkpoint(Date.now(), () => {
    const record = readDay(readJson<DayAggregate>(dayKey(day)), collector)

    if (!record) {
      return false
    }

    change(record)
    writeJson(dayKey(day), record)

    return true
  })
}

async function flushPendingDays(): Promise<void> {
  const collector = frameMetrics

  if (flushingDays || !request || !desktopMetricsEnabled() || !collector?.isCurrent()) {
    return
  }

  flushingDays = true

  try {
    // Pinned to the profile and gateway that started the flush: a switch mid-await stops it.
    const owner = scope
    const requester = request

    await collector.ready

    await persistDirtyBufferedMetrics()
    if (scope !== owner || request !== requester || frameMetrics !== collector) {
      return
    }

    const settled = () => scope === owner && request === requester && frameMetrics === collector &&
      desktopMetricsEnabled() && collector.isCurrent()

    const seen = new Set<string>()

    for (
      let day = pendingDays(collector).find(entry => !seen.has(entry.day));
      day;
      day = pendingDays(collector).find(entry => !seen.has(entry.day))
    ) {
      const reported = day.day

      seen.add(reported)

      if (!settled()) {
        return
      }

      if (dayHasDailyUse(day)) {
        const recorded = await sendDaily(requester, day, settled).catch(() => false)

        if (!settled()) {
          return
        }

        if (!recorded) {
          flushFrameDays(owner, requester, collector)

          return
        }

        // A consent withdrawal purges the day, including an off→on flip during the await.
        const kept = await mutateStoredDay(collector, reported, record => {
          record.actions = {}
          record.modes = {}
        })

        if (!kept) {
          return
        }
      }

      if (day.frames || day.visibleMs) {
        const adopted = collector.adopt(reported, { frames: day.frames ?? {}, visibleMs: day.visibleMs ?? 0 })

        if (!adopted) {
          break
        }
      }

      await collector.checkpoint(Date.now(), () => writeJson(dayKey(reported), null))
    }

    flushFrameDays(owner, requester, collector)
  } catch {
    // A flap: the day stays pending for the next attach.
  } finally {
    flushingDays = false
  }
}

async function sendDaily(
  requester: SharedMetricsRequester,
  day: DayAggregate,
  canRetry: () => boolean
): Promise<boolean> {
  const result = await sendDesktopDaily(
    requester,
    {
      actions: Object.entries(day.actions)
        .filter(([, count]) => count > 0)
        .map(([key, count]) => {
          const at = key.lastIndexOf('|')

          return { action: key.slice(0, at), count, via: key.slice(at + 1) as DesktopActionVia }
        }),
      bot_count: day.botCount,
      day: day.day,
      modes: (['bots', 'sessions'] as const)
        .filter(mode => day.modes[mode])
        .map(mode => ({ active_ms: day.modes[mode]!.activeMs, messages_sent: day.modes[mode]!.messages, mode }))
    },
    canRetry
  )

  return result?.recorded === true
}

/** Renderer crashes main persisted while this renderer (or its predecessor) was gone. */
async function drainRendererCrashes(): Promise<void> {
  const bridge = window.hermesDesktop?.desktopMetrics
  const generation = gateOwner

  try {
    const pending = await bridge?.takeRendererCrashes?.()

    if (!pending) {
      return
    }

    if (generation !== gateOwner || !desktopMetricsEnabled()) {
      await bridge?.ackRendererCrashes?.(false)

      return
    }

    let sent = false

    try {
      await Promise.all(pending.reasons.map(reason => recordFriction('renderer_crash', reason)))

      sent = desktopMetricsEnabled()
    } finally {
      await bridge?.ackRendererCrashes?.(sent)
    }
  } catch {
    // Telemetry never surfaces.
  }
}

/** Persist buffered counters, then send everything waiting: queued events, finished days,
 *  abandoned steps, crashes. */
export function flushDesktopMetrics(): void {
  // Abandoned steps touch the buffered metadata, so they come before the write it feeds.
  reportAbandonedSteps()
  void persistBufferedMetrics()

  if (!desktopMetricsEnabled() || !request || !frameMetrics?.isCurrent()) {
    return
  }

  const waiting = queue

  queue = []

  for (const deliver of waiting) {
    deliver()
  }

  void flushPendingDays()
  void flushConnectionDays(request, scope)
  void drainRendererCrashes()
}

/** Main records this window's renderer crashes only while its profile is on; off drops that profile's. */
function tellMain(on: boolean): void {
  try {
    Promise.resolve(window.hermesDesktop?.desktopMetrics?.setEnabled?.(on, scope)).catch(() => undefined)
  } catch {
    // An older shell without the bridge.
  }
}

function forgetInMemory(): void {
  gateOwner += 1
  queue = []
  areaOpenedAt.clear()
  openFlows.clear()
  recentClicks.clear()
  lastInteractionAt = 0
  cancelPendingBackendDrop()

  if (persistTimer !== null) {
    clearTimeout(persistTimer)
    persistTimer = null
  }

  buffer = null
  frameMetrics?.stop()
  frameMetrics = null
}

// Connection counts ride the same consent permit as the frame collector.
setConnectionMetricsPermit(() => desktopMetricsEnabled() && frameMetrics?.isCurrent() === true)

/** The user worked in the bound scope today (only while its collection is on). */
function noteBoundConnection(now?: number): void {
  if (boundOwner !== null) {
    void noteConnectionInUse(scope, boundOwner.slice(0, boundOwner.lastIndexOf('|')) || null, now)
  }
}

function closeDesktopMetricsGate(decided: boolean): void {
  if (decided) {
    preConsent = null
  }

  releaseConnectionScope('drop')
  $desktopMetricsGate.set('off')
  forgetInMemory()
  tellMain(false)
}

/** Capture before an asynchronous consent read/write. A withdrawal owns its original permit
 * even after a rename or focus change; a positive result never authorizes a newer bound owner. */
export async function captureDesktopMetricsGate(profileScope?: string): Promise<(
  next: DesktopMetricsGate,
  decided?: boolean
) => Promise<boolean>> {
  const ownerScope = profileScope === undefined ? scope : scopeKey(profileScope)
  const key = `${STATE_KEY}:${ownerScope}`
  const collector = ownerScope === scope ? frameMetrics : null
  const owner = gateOwner
  const captured = await DesktopFrameMetrics.captureCoordinated(key)
  const ownsView = () => ownerScope === scope && owner === gateOwner && collector === frameMetrics
  const sameCohort = (value: DesktopFrameConsent) => value.epoch === captured.epoch && value.consent === captured.consent

  async function withdrawCapturedConsent(decided: boolean): Promise<boolean> {
    const currentOwner = ownsView() && sameCohort(DesktopFrameMetrics.capture(key))

    void purgeConnectionMetrics(ownerScope)

    if (currentOwner) {
      closeDesktopMetricsGate(decided)
    }

    const closedOwner = gateOwner

    const revoked = await DesktopFrameMetrics.purge(key, captured)
    const current = DesktopFrameMetrics.capture(key)
    const after = revoked.after ?? captured

    // The receipt distinguishes our own epoch retirement from another renderer replacing
    // this same scope while we awaited ownership. A stale Off still revokes its old permit.
    return currentOwner && ownerScope === scope && gateOwner === closedOwner && frameMetrics === null &&
      (!revoked.before || sameCohort(revoked.before)) &&
      current.epoch === after.epoch && current.consent === after.consent &&
      (!revoked.after || current.active === revoked.after.active)
  }

  return async (next, decided = true) => {
    if (next === 'off') {
      return withdrawCapturedConsent(decided)
    }

    // Validation must not mint a replacement cohort for an old asynchronous result.
    const current = await DesktopFrameMetrics.captureCoordinated(key, false)

    if (!ownsView() || !ownsRequestScope(boundOwner) || current.epoch !== captured.epoch ||
      current.consent !== captured.consent ||
      (captured.active && !current.active)) {
      return false
    }

    setDesktopMetricsGate(next, captured)
    const acceptedOwner = gateOwner
    const acceptedCollector = frameMetrics

    await acceptedCollector?.ready

    if (ownerScope !== scope || gateOwner !== acceptedOwner || frameMetrics !== acceptedCollector) {
      return false
    }

    // A failed telemetry initializer is not a failed consent save. Only a newer persisted
    // owner/withdrawal invalidates the accepted view, not storage or coordinator availability.
    if (next === 'on' && !acceptedCollector?.isCurrent()) {
      const settled = DesktopFrameMetrics.capture(key)

      return settled.epoch === captured.epoch && settled.consent === captured.consent &&
        (!captured.active || settled.active)
    }

    return true
  }
}

/** Only an accepted, captured consent result may create a collector. */
function setDesktopMetricsGate(next: Exclude<DesktopMetricsGate, 'off'>, captured: DesktopFrameConsent): void {
  if (next === $desktopMetricsGate.get()) {
    if (next !== 'on' || frameMetrics?.isCurrent()) {
      return
    }

    forgetInMemory()
  }

  $desktopMetricsGate.set(next)

  if (next !== 'on') {
    releaseConnectionScope('drop')
    frameMetrics?.stop()
    frameMetrics = null
  }

  if (next === 'on') {
    const held = preConsent ?? []

    preConsent = null
    gateOwner += 1
    frameMetrics = new DesktopFrameMetrics(stateKey(), captured)
    frameMetrics.track(visibleMaxSpanMs)
    tellMain(true)
    void activateConnectionScope(scope)
    flushDesktopMetrics()
    held.forEach(replay => replay())
  }
}

/** The requester for the focused profile's gateway (null while it is down: events queue in memory).
 *  `profileScope` (`connection|profile`) other than the bound one forgets the gate until that
 *  profile's switch is read. */
export function bindDesktopMetrics(next: SharedMetricsRequester | null, profileScope?: string): void {
  const nextOwner = profileScope ?? requestScopeOwner()

  if (!ownsRequestScope(nextOwner)) {
    return
  }

  const nextScope = scopeKey(nextOwner)

  if (nextOwner !== boundOwner) {
    // The outgoing profile's last counters are still in memory: keep them under its own key.
    void persistBufferedMetrics(true)
    forgetInMemory()
    boundOwner = nextOwner
    scope = nextScope
    preConsent = []
    $desktopMetricsGate.set(null)
  }

  request = next
  flushDesktopMetrics()
}

// React effects rebind later. Revoke the previous owner's authority at publication,
// before any newly rendered recorder can borrow its consent or transport.
$apiRequestScope.listen((next, previous) => {
  if (next.connectionId === previous.connectionId && next.profile === previous.profile) {
    return
  }

  // Publication revokes this owner's authority immediately; keep its counters under its own key.
  void persistBufferedMetrics(true)
  releaseConnectionScope('hold')
  boundOwner = null
  request = null
  preConsent = null
  forgetInMemory()
  $desktopMetricsGate.set(null)
  tellMain(false)
})

// The page may never run another task: merge the last counters into today's small record now.
if (typeof window !== 'undefined') {
  window.addEventListener('pagehide', () => void persistBufferedMetrics(true))
}
/** Profile deletion also revokes sleeping windows before their next frame checkpoint. */
export function dropDesktopMetricsForProfile(profile: string, connectionId = 'local'): void {
  for (const connection of connectionId === 'local' ? ['', 'local'] : [connectionId]) {
    const key = `${STATE_KEY}:${scopeKey(`${connection}|${profile}`)}`

    if (key === stateKey()) {
      forgetInMemory()
      $desktopMetricsGate.set(null)
    }

    void purgeConnectionMetrics(scopeKey(`${connection}|${profile}`))
    void DesktopFrameMetrics.purge(key)
  }
}

/** Renames are local, like migrateTilesForProfile. Move the whole family without retaining names. */
export async function migrateDesktopMetricsForProfile(from: string, to: string): Promise<void> {
  if (from === to) {
    return
  }

  for (const connection of ['', 'local']) {
    const oldKey = `${STATE_KEY}:${scopeKey(`${connection}|${from}`)}`
    const newKey = `${STATE_KEY}:${scopeKey(`${connection}|${to}`)}`

    if (oldKey === stateKey() || newKey === stateKey()) {
      // The last counters may still be in memory: make them part of the family being moved.
      void persistBufferedMetrics(true)
      forgetInMemory()
      $desktopMetricsGate.set(null)
    }

    void renameConnectionMetricsScope(scopeKey(`${connection}|${from}`), scopeKey(`${connection}|${to}`))
    await DesktopFrameMetrics.migrate(oldKey, newKey)
  }
}

/** Periodic/visibility tick: close a finished day, persist, and send what finished. A hidden
 *  window writes synchronously so a suspend cannot drop the last counters, while the frame
 *  collector still checkpoints every tick to observe visibility transitions and peer GC. */
export function tickDesktopMetrics(): void {
  const hidden = typeof document !== 'undefined' && document.visibilityState === 'hidden'

  if (hidden) {
    void persistBufferedMetrics(true)
  }

  void persistBufferedMetrics(false)
  void flushPendingDays()

  if (desktopMetricsEnabled() && request && frameMetrics?.isCurrent()) {
    void flushConnectionDays(request, scope)
  }
}
/** Test-only: write buffered counters locally without draining the outbox. */
export function persistDesktopMetricsForTests(): void {
  void persistBufferedMetrics(true)
}

/** Test-only: forget in-memory state (localStorage is the test's to clear). */
export function resetDesktopMetricsForTests(): void {
  boundOwner = requestScopeOwner()
  scope = scopeKey(boundOwner)
  preConsent = []
  request = null
  queue = []
  brokenFirstUse = null
  firstUseSeq = 0
  firstUseChain = Promise.resolve()
  flushingDays = false
  botCount = 0
  lastInteractionAt = 0
  buffer = null
  if (persistTimer !== null) {
    clearTimeout(persistTimer)
    persistTimer = null
  }
  frameMetrics?.stop()
  frameMetrics = null
  visibleMaxSpanMs = 0
  areaOpenedAt.clear()
  openFlows.clear()
  recentClicks.clear()
  cancelPendingBackendDrop()
  lastBackendExitAt = 0
  $desktopMetricsGate.set(null)
}

/** Prefix of the per-profile local record (`<prefix>:<scope hash>`). */
export const DESKTOP_METRICS_STATE_KEY = STATE_KEY
