import { errorMessageOf, type GatewayFailureKind, gatewayFailureKind, updatingMachine } from '@hermes/shared'
import { atom } from 'nanostores'

import { translateNow } from '@/i18n'
import { sshAttachMessage } from '@/lib/boot-copy'
import { offerCloudSignInRefusal } from '@/lib/browser-transport'
import { cloudSignInNoticeId } from '@/lib/cloud-signin-refusal'
import { errorPageText } from '@/lib/error-page-text'
import { isErrorTextTooLarge } from '@/lib/error-size'
import { gatewayRefusalDetail, isOutOfSyncRpcParams } from '@/lib/gateway-rpc'
import { servedByHermesCloud } from '@/lib/hermes-cloud-host'
import { isProviderSetupErrorMessage } from '@/lib/provider-setup-errors'
import { isTimeoutError } from '@/lib/with-timeout'
import type { AskOwner } from '@/store/ask-hermes'
import { keepClosedError, readingTimeMs } from '@/store/closed-errors'
import { type ErrorToastCategory, recordFriction } from '@/store/desktop-metrics'
import { type ErrorOrigin, errorOrigin, needsAccount } from '@/store/error-origin'
import { requestBackendRestart, requestRoute } from '@/store/recovery-requests'
import { $connection } from '@/store/session'
import { portalPresentation } from '@/store/shell-presentation'
import { isHudWindow, isSecondaryWindow } from '@/store/windows'

import {
  decodeSshGatewayAttachIpcMessage,
  sshGatewayAttachErrorKind
} from '../../../shared/src/ssh-gateway-attach-errors'

export type NotificationKind = 'error' | 'warning' | 'info' | 'success'

export interface NotificationAction {
  label: string
  onClick: () => void
}

export type NotificationPlacement = 'default' | 'bottom-right'

export interface AppNotification {
  id: string
  kind: NotificationKind
  /** When set, renders this codicon instead of the default kind icon. */
  icon?: string
  /** When set, tints the icon and message with this CSS color (severity ramp). */
  accentColor?: string
  /** Secondary detail line rendered below the message, muted (e.g. "$220.00 cap"). */
  meta?: string
  title?: string
  message: string
  detail?: string
  /** Render `detail` already expanded. */
  detailOpen?: boolean
  action?: NotificationAction
  /** Second, quieter button beside `action` (e.g. "Disable" next to "Sign in"). */
  secondaryAction?: NotificationAction
  /** Set on an error without a button that Hermes can be asked about. */
  origin?: ErrorOrigin
  onDismiss?: () => void
  createdAt: number
  placement?: NotificationPlacement
  /** Survives clearNotifications: a standing offer, not feedback on the last turn. */
  persistent?: boolean
  /** Needs nothing from the person: closes once it was on view this long (components/notification-clock.ts),
   *  and is kept in Notifications. */
  closesAfterMs?: number
  /** Equal for two messages that are the same (sameAsKey); its own for one with a callback. */
  sameAs?: string
  /** How often it came up while open, when more than once. */
  count?: number
}

export interface NotificationInput {
  /** False when a new chat cannot help: it would fail the same way, or there is nothing to fix. */
  askHermes?: false
  /** The agent the error belongs to, when what reported it says so (a chat turn's event does). */
  owner?: AskOwner
  id?: string
  kind?: NotificationKind
  icon?: string
  accentColor?: string
  meta?: string
  title?: string
  message: string
  detail?: string
  detailOpen?: boolean
  action?: NotificationAction
  secondaryAction?: NotificationAction
  onDismiss?: () => void
  /** 0: stays until closed. An error or warning without a button closes by itself otherwise, so say 0 when it
   *  reports lost or unsaved work, or something only the person can put right. */
  durationMs?: number
  placement?: NotificationPlacement
  persistent?: boolean
}

let notificationCounter = 0
const timers = new Map<string, ReturnType<typeof setTimeout>>()

export const $notifications = atom<AppNotification[]>([])

function defaultDuration(kind: NotificationKind) {
  if (kind === 'error' || kind === 'warning') {
    return 0
  }

  return 5_000
}

// Only interruptions worth a top-center toast: errors, warnings, and anything
// with an action button the user needs to notice and click (restart gateway,
// update available, sign-in prompts). Everything else — the bulk of routine
// "saved"/"enabled"/"archived" confirmations across settings, MCP, cron,
// profiles, messaging — is ambient feedback and defaults to a quiet
// bottom-right toast instead. Callers can still force `placement: 'default'`
// for a specific case.
function defaultPlacement(kind: NotificationKind, action?: NotificationAction): NotificationPlacement {
  if (kind === 'error' || kind === 'warning' || action) {
    return 'default'
  }

  return 'bottom-right'
}

const needsNotice = (kind: NotificationKind) => kind === 'error' || kind === 'warning'

/** Only the redesign's own window has Notifications: a popped-out chat, the HUD and the classic shell do not. */
const hasNotificationsPage = () => portalPresentation() && !isSecondaryWindow() && !isHudWindow()

/** Whether only the person can put it right: free space, sign in, pay, or set up a model. `error` is what was
 *  raised, when there is one: its status and raw text say more than the sentence shown. */
function needsPerson({ detail, message, title }: NotificationInput, error: unknown): boolean {
  return (
    needsAccount(error) ||
    [title, message, detail, errorText(error, '')].some(
      text =>
        text &&
        !isErrorTextTooLarge(text) &&
        (isDiskFullErrorMessage(text) ||
          STORAGE_CODE_RE.test(text) ||
          needsAccount({ message: text }) ||
          isProviderSetupErrorMessage(text))
    )
  )
}

/** Whether a message is there until the person closes it, whatever time the caller gave. */
const staysOpen = (input: NotificationInput, error: unknown): boolean =>
  Boolean(input.action ?? input.secondaryAction ?? input.persistent) ||
  input.durationMs === 0 ||
  needsPerson(input, error)

/** How long one that may close has to be on view; undefined where it would be gone for good. */
function closingTime(input: NotificationInput): number | undefined {
  if (!hasNotificationsPage()) {
    return undefined
  }

  const shown = [input.title, input.message, input.meta, input.detailOpen && input.detail].filter(Boolean).join(' ')

  return Math.max(readingTimeMs(shown), input.durationMs ?? 0)
}

/** Equal for two messages that say the same about the same agent on the same page, and stay or close alike. */
function sameAsKey(input: NotificationInput, stays: boolean, origin: ErrorOrigin | undefined): string {
  const { detail, id, kind, message, meta, owner, title } = input

  return JSON.stringify([id, kind, title, message, meta, detail, stays, owner, origin, window.location.hash])
}

function cleanErrorText(value: string) {
  return value.replace(/^Error:\s*/, '').trim()
}

interface ObjectDetail {
  key?: unknown
  kind?: unknown
  message?: unknown
}

// FastAPI routes that raise with a dict detail ({message, kind} for SSH reach) carry the sentence in detail.message.
function objectDetail(text: string): ObjectDetail | undefined {
  const start = text.indexOf('{')

  if (start < 0) {
    return undefined
  }

  try {
    const detail = (JSON.parse(text.slice(start)) as { detail?: unknown } | null)?.detail

    return detail && typeof detail === 'object' ? (detail as ObjectDetail) : undefined
  } catch {
    return undefined
  }
}

function objectDetailMessage(text: string): string | undefined {
  const message = objectDetail(text)?.message

  return typeof message === 'string' && message.trim() ? message.trim() : undefined
}

/** True when an error string is a disk-full / ENOSPC / SQLITE_FULL / quota failure. */
export function isDiskFullErrorMessage(message: string): boolean {
  return (
    /no space left on device/i.test(message) ||
    /not enough space/i.test(message) ||
    /database or disk is full/i.test(message) ||
    /\bENOSPC\b/i.test(message) ||
    /\bSQLITE_FULL\b/i.test(message) ||
    /\bEDQUOT\b/i.test(message) ||
    /disk quota exceeded/i.test(message) ||
    /disk full/i.test(message) ||
    /full disk/i.test(message)
  )
}

/**
 * One backend's disk-full signal. Every failing session and subagent on the same
 * (connection, profile) shares one disk, so they collapse into one toast and one
 * OS notification instead of N identical copies.
 */
export function diskFullNotificationKey(connectionId?: null | string, profile?: null | string): string {
  return `disk-full:${connectionId ?? 'local'}:${profile ?? 'default'}`
}

/** Disk-full repeats arrive together and outlast the tick-sized dedupe window: one
 *  OS notification per half-minute is enough to say the disk is still full. */
export const DISK_FULL_NOTIFICATION_TTL_MS = 30_000

/** Settings deep links the summariser can attach to a toast. */
const KEYS_ROUTE = (envKey: string) => `/settings?tab=keys&key=${encodeURIComponent(envKey)}`
const GATEWAY_SETTINGS_ROUTE = '/settings?tab=gateway'
const MAINTENANCE_ROUTE = '/command-center?section=maintenance'
const COMPRESSION_MODEL_ROUTE = '/settings?tab=config:model&aux=compression'

/** One-click recoveries reused by several rules. */
export const RECOVERY_ACTIONS = {
  openUpdates: (): NotificationAction => ({
    label: translateNow('notifications.updateHermes'),
    onClick: () => void import('@/store/updates').then(({ openUpdatesWindow }) => openUpdatesWindow())
  }),
  reload: (): NotificationAction => ({
    label: translateNow('commandCenter.reloadWindow'),
    onClick: () => window.location.reload()
  }),
  restartHermes: (): NotificationAction => ({
    label: translateNow('notifications.actions.restartHermes'),
    onClick: requestBackendRestart
  }),
  openKeys: (envKey: string): NotificationAction => ({
    label: translateNow('notifications.actions.openKeys'),
    onClick: () => requestRoute(KEYS_ROUTE(envKey))
  }),
  openGateways: (): NotificationAction => ({
    label: translateNow('notifications.actions.openGateways'),
    onClick: () => requestRoute(GATEWAY_SETTINGS_ROUTE)
  }),
  openMaintenance: (): NotificationAction => ({
    label: translateNow('notifications.actions.openMaintenance'),
    onClick: () => requestRoute(MAINTENANCE_ROUTE)
  }),
  openCompressionModel: (): NotificationAction => ({
    label: translateNow('assistant.thread.errorChooseCompressionModel'),
    onClick: () => requestRoute(COMPRESSION_MODEL_ROUTE)
  })
}

/** Structured storage failure codes the backend puts in RPC/HTTP error data
 *  (`storage_errors.classify_persistence_error`). */
const STORAGE_CODE_RE = /['"]code['"]\s*:\s*['"](storage_[a-z_]+|sqlite_[a-z_]+|disk_full)['"]/i

/** The backend an untagged notification is about: this window's active connection, whose
 *  descriptor carries the profile it is on ('default' when it names none). */
function activeDiskFullNotificationKey(): string {
  const connection = $connection.get()

  return diskFullNotificationKey(connection?.connectionId, connection?.profile)
}

// An Error, or the plain object a gateway re-auth is over preload: both name the failure in `message`.
const carriesMessage = (error: unknown): boolean =>
  error instanceof Error ||
  (typeof error === 'object' && error !== null && typeof (error as { message?: unknown }).message === 'string')

const errorText = (error: unknown, fallback: string): string =>
  carriesMessage(error) ? errorMessageOf(error) : typeof error === 'string' ? error : fallback

/** Whether *error* is the storage-full failure: the disk-full summary sentence, an ENOSPC /
 *  SQLITE_FULL / quota phrasing, or a structured storage code in the RPC error data that the
 *  plain-text rules cannot read. They all describe the one database behind the backend, so
 *  their repeats share one toast. */
function isDiskFullFailure(error: unknown, readable: { category: ErrorToastCategory; detail?: string }): boolean {
  if (readable.category === 'disk_full') {
    return true
  }

  const text = errorText(error, '')

  if (isErrorTextTooLarge(text)) {
    return false
  }

  return STORAGE_CODE_RE.test(text) || STORAGE_CODE_RE.test(readable.detail ?? '')
}

/** True when notifyError would show *error* as the disk-full alert (and so name its toast). */
export function isDiskFullError(error: unknown, fallback = ''): boolean {
  return isDiskFullFailure(error, readableError(error, fallback))
}

interface ErrorSummaryRule {
  /** The toast's error category for friction telemetry (a closed code-defined set, never the text). */
  category: ErrorToastCategory
  test: (msg: string) => boolean
  summarize: (msg: string) => string
  /** Recovery button attached to the toast when this rule matches. */
  action?: (msg: string) => NotificationAction
}

const ERROR_SUMMARIES: ErrorSummaryRule[] = [
  {
    // Disk full / ENOSPC — session DB write, backend crash, or any path that
    // bubbles "no space left" / SQLITE_FULL through notifyError. Match before
    // generic length truncation so the user gets a clear "free space" toast
    // instead of a silent send or a raw errno dump.
    category: 'disk_full',
    test: isDiskFullErrorMessage,
    summarize: () => translateNow('notifications.errors.diskFull'),
    action: () => RECOVERY_ACTIONS.openMaintenance()
  },
  {
    // Any other classified storage failure (locked, corrupt, read-only …):
    // the Maintenance panel runs the doctor that names the fix.
    category: 'storage_failure',
    test: msg => STORAGE_CODE_RE.test(msg),
    summarize: () => translateNow('notifications.errors.storageFailure'),
    action: () => RECOVERY_ACTIONS.openMaintenance()
  },
  {
    category: 'gateway_auth_failed',
    test: msg => /['"]code['"]\s*:\s*['"]gateway_auth_failed['"]/i.test(msg),
    summarize: () => translateNow('notifications.errors.gatewayAuthFailed'),
    action: () => RECOVERY_ACTIONS.openGateways()
  },
  {
    category: 'api_key_rejected',
    test: msg => /incorrect api key provided/i.test(msg) || /['"]code['"]\s*:\s*['"]invalid_api_key['"]/i.test(msg),
    summarize: () => translateNow('notifications.errors.openaiRejectedApiKey'),
    action: () => RECOVERY_ACTIONS.openKeys('OPENAI_API_KEY')
  },
  {
    category: 'api_key_missing',
    test: msg => /neither voice_tools_openai_key nor openai_api_key is set/i.test(msg),
    summarize: () => translateNow('notifications.errors.openaiTtsNeedsKey'),
    action: () => RECOVERY_ACTIONS.openKeys('OPENAI_API_KEY')
  },
  {
    category: 'api_key_missing',
    test: msg => /ELEVENLABS_API_KEY not set/i.test(msg),
    summarize: () => translateNow('notifications.errors.elevenLabsNeedsKey'),
    action: () => RECOVERY_ACTIONS.openKeys('ELEVENLABS_API_KEY')
  },
  {
    category: 'api_key_rejected',
    // Both paths name the provider by its label ("ElevenLabs Scribe STT error (HTTP 401): ...");
    // older backends still say "ElevenLabs STT API error (HTTP 401)".
    test: msg => /ElevenLabs[\w ]* STT (?:API )?error \(HTTP 401\)/i.test(msg),
    summarize: () => translateNow('notifications.errors.elevenLabsRejectedKey'),
    action: () => RECOVERY_ACTIONS.openKeys('ELEVENLABS_API_KEY')
  },
  {
    // The transcriber's autodetect found nothing that can run here; its own text lists every
    // provider and runs past the toast limit, which collapsed it to a bare "failed".
    category: 'api_key_missing',
    test: msg => /No STT provider available\b/.test(msg),
    summarize: () => translateNow('notifications.errors.noSttProvider')
  },
  {
    category: 'method_not_allowed',
    test: msg => /method not allowed/i.test(msg),
    summarize: () => translateNow('notifications.errors.methodNotAllowed'),
    action: () => RECOVERY_ACTIONS.restartHermes()
  },
  {
    // Its own sentence says where to turn the microphone on, so it is shown as it is.
    category: 'microphone_permission',
    test: msg => /^Windows is blocking the microphone\b/.test(msg),
    summarize: msg => msg
  },
  {
    category: 'microphone_permission',
    test: msg => /microphone permission/i.test(msg),
    summarize: () => translateNow('notifications.errors.microphonePermission')
  },
  {
    category: 'rpc_out_of_sync',
    test: msg => isOutOfSyncRpcParams(msg),
    summarize: () => translateNow('notifications.errors.rpcOutOfSync'),
    // A Webapp served by Hermes Cloud has no updater: reloading picks up the agent's new app.
    action: () => (servedByHermesCloud() ? RECOVERY_ACTIONS.reload() : RECOVERY_ACTIONS.openUpdates())
  },
  {
    category: 'restart_required',
    test: msg => /Restart required:/i.test(msg),
    summarize: () => translateNow('notifications.errors.codeSkewRestartRequired'),
    action: () => RECOVERY_ACTIONS.restartHermes()
  }
]

const GATEWAY_FAILURE_COPY = {
  connection_changed: 'gatewayConnectionChanged',
  disconnected: 'gatewayDisconnected',
  no_reply: 'gatewayNoReply',
  not_connected: 'gatewayNotConnected',
  restarting: 'gatewayRestarting',
  unreachable: 'gatewayUnreachable'
} as const satisfies Record<GatewayFailureKind, string>

/** A person's sentence for a gateway that is busy, gone or restarting; null for any other failure. */
export function gatewayFailureText(error: unknown): null | string {
  const kind = gatewayFailureKind(error)

  return kind && translateNow(`notifications.errors.${GATEWAY_FAILURE_COPY[kind]}`)
}

function summarizeErrorMessage(message: string, fallback: string) {
  const rule = ERROR_SUMMARIES.find(r => r.test(message))

  if (rule) {
    return { action: rule.action?.(message), category: rule.category, message: rule.summarize(message) }
  }

  return {
    action: undefined,
    category: 'unclassified' as const,
    message: message.length > 180 ? fallback : message || fallback
  }
}

// The owner's refusal of an edit, restore or regenerate whose target is not a live user turn
// (_rewind in persistence/sqlite/authority/_mutation.py): invalid_params on target_message_id. Its detail starts with
// `compacted:` only when compaction summarized the turn; a turn another window already undid, an
// assistant row or an unknown id is stale for another reason. Every other invalid_params keeps the
// generic toast.
function staleRewindRefusal(error: unknown): 'compacted' | 'stale' | null {
  const data = error && typeof error === 'object' ? (error as { data?: unknown }).data : undefined

  if (!data || typeof data !== 'object') {
    return null
  }

  const { detail, field, reason } = data as { detail?: unknown; field?: unknown; reason?: unknown }

  if (reason !== 'invalid_params' || field !== 'target_message_id') {
    return null
  }

  return typeof detail === 'string' && detail.startsWith('compacted:') ? 'compacted' : 'stale'
}

// The owner refuses every model pick and turn on a chat whose launch API key changed or was removed
// (gateway/session_policy_credentials.py): `data.reason` on an RPC error, or the bare code a deferred
// pick's refusal event carries.
function isLaunchCredentialsRefusal(error: unknown): boolean {
  const data = error && typeof error === 'object' ? (error as { data?: { reason?: unknown } }).data : undefined

  if (data && typeof data === 'object' && data.reason === 'launch_credentials_unavailable') {
    return true
  }

  return error instanceof Error && error.message.trim() === 'launch_credentials_unavailable'
}

// A turn the authority holds as `unknown` (Hermes stopped mid-turn) fences its whole session:
// delete, restore, edit and model picks are refused with `unknown_execution` until that turn is
// discarded. The refusal arrives as an RPC reason, a REST `{"detail": ...}` body or the ACP
// sentence; the bare code named no way out, so every surface gets the one that clears it.
const LOST_TURN_RE = /\bunknown_execution\b/

function isLostTurnRefusal(error: unknown): boolean {
  const data = error && typeof error === 'object' ? (error as { data?: { reason?: unknown } }).data : undefined

  if (data && typeof data === 'object' && data.reason === 'unknown_execution') {
    return true
  }

  const raw = error instanceof Error ? error.message : typeof error === 'string' ? error : ''

  return LOST_TURN_RE.test(raw)
}

const ENV_KEY_RE = /^[A-Z][A-Z0-9_]*$/

// The backend's refusal of a vendor API key (`speech/voice/live_auth.py::KeyRejected`, sent as
// `{kind: 'api_key_rejected', message, key}`): its sentence already names the vendor and the key
// the call used, so it is shown whole and its Keys action opens that key, never a summary guessed
// from the vendor's wording. `key` is a `voice.*` config path when the key lives in config.yaml.
function apiKeyRejection(text: string) {
  const detail = objectDetail(text)

  if (detail?.kind !== 'api_key_rejected' || typeof detail.message !== 'string' || !detail.message.trim()) {
    return undefined
  }

  const key = typeof detail.key === 'string' && ENV_KEY_RE.test(detail.key) ? detail.key : undefined

  return {
    action: key ? RECOVERY_ACTIONS.openKeys(key) : undefined,
    category: 'api_key_rejected' as const,
    message: detail.message.trim()
  }
}

// A FastAPI `{"detail": "..."}` string, unescaped: a sentence that quotes something (`\"`) is read
// whole instead of ending at its first quote.
function jsonStringDetail(text: string): string | undefined {
  const quoted = text.match(/"detail"\s*:\s*("(?:[^"\\]|\\.)+")/)?.[1]

  if (!quoted) {
    return undefined
  }

  try {
    return JSON.parse(quoted) as string
  } catch {
    return undefined
  }
}

// Exported so flows that surface errors inline (e.g. ConfirmDialog's onConfirm
// rethrow) can reuse the same IPC-unwrapping + summarizing as notifyError.
export function readableError(
  error: unknown,
  fallback: string
): {
  message: string
  detail?: string
  action?: NotificationAction
  askHermes?: false
  category: ErrorToastCategory
} {
  const staleRewind = staleRewindRefusal(error)

  if (staleRewind) {
    const key = staleRewind === 'compacted' ? 'compactedTurnUnavailable' : 'staleTurnUnavailable'

    return { message: translateNow(`promptNotices.${key}`), askHermes: false, category: 'other' }
  }

  if (isLaunchCredentialsRefusal(error)) {
    // Same sentence and button as the chat's error card: a model pick, retry or option change on
    // this chat repeats the refusal until the user starts a new one.
    return {
      message: translateNow('assistant.thread.errorCodes.launch_credentials_unavailable.body'),
      action: {
        label: translateNow('assistant.thread.errorStartNewSession'),
        onClick: () => void import('@/store/profile').then(({ requestFreshSession }) => requestFreshSession())
      },
      category: 'other'
    }
  }

  if (isLostTurnRefusal(error)) {
    return { message: translateNow('notifications.errors.lostTurnBlocks'), category: 'other' }
  }

  const raw = errorText(error, fallback)

  if (isErrorTextTooLarge(raw)) {
    return { message: translateNow('notifications.errors.tooLarge'), category: 'unclassified' }
  }

  // The page's markup is no detail a person can read; the sentence names its status.
  const errorPage = errorPageText(error)

  if (errorPage) {
    return { message: errorPage, category: 'unclassified' }
  }

  // An SSH gateway attach failure is the host gateway's own reason plus the way out: shown whole,
  // never summarized, shortened or replaced by a generic SSH sentence.
  if (sshGatewayAttachErrorKind(error)) {
    const message =
      decodeSshGatewayAttachIpcMessage(raw)?.message ??
      raw.match(/Error invoking remote method '[^']+': Error: (.+)$/s)?.[1] ??
      raw

    return { message: sshAttachMessage(message), category: 'other' }
  }

  const machine = updatingMachine(raw)

  if (machine) {
    const [title, detail] = [translateNow('boot.errors.machineUpdating', machine), translateNow('boot.errors.machineUpdatingDetail')]

    return { message: `${title}. ${detail}`, askHermes: false, category: 'other' }
  }

  const unwrapped = raw.match(/Error invoking remote method '[^']+': Error: (.+)$/)?.[1] ?? raw
  const cleaned = cleanErrorText(unwrapped)
  const transport = gatewayFailureText(error)

  if (transport) {
    return {
      message: transport,
      detail: cleaned,
      askHermes: false,
      category: gatewayFailureKind(error) === 'no_reply' ? 'timeout' : 'other'
    }
  }

  const keyRejection = apiKeyRejection(cleaned)

  if (keyRejection) {
    return keyRejection
  }

  const rawDetail = jsonStringDetail(cleaned) ?? cleaned
  const classified = summarizeErrorMessage(rawDetail, fallback)
  const plain = classified.category === 'unclassified' ? objectDetailMessage(rawDetail) : undefined
  const detail = plain ?? rawDetail
  const summary = plain ? summarizeErrorMessage(plain, fallback) : classified

  // A refused RPC's message is only its reason code; the gateway names what blocked it in data.detail.
  const shownDetail = detail === summary.message ? gatewayRefusalDetail(error) || undefined : detail

  return {
    message: summary.message,
    detail: shownDetail,
    action: summary.action,
    category: summary.category
  }
}

export function notify(input: NotificationInput): string {
  return showNotification(input, input.kind === 'error' ? 'other' : null)
}

export function notifyAnsweredApproval(permanent: boolean) {
  notify({
    kind: 'info',
    message: translateNow(permanent ? 'assistant.approval.permanentUnconfirmed' : 'assistant.approval.alreadyAnswered')
  })
}

/** The question closed before the answer reached it; one notice per question, however many answers it held. */
export function notifyClosedQuestion(requestId: string) {
  notify({
    id: `closed-question:${requestId}`,
    kind: 'warning',
    durationMs: 0,
    message: translateNow('assistant.clarify.alreadyClosed')
  })
}

function showNotification(
  input: NotificationInput,
  errorCategory: ErrorToastCategory | null,
  error?: unknown
): string {
  const kind = input.kind ?? 'info'

  if (errorCategory) {
    void recordFriction('error_toast', errorCategory)
  }

  // The classic shell shows messages as it always did.
  const redesign = needsNotice(kind) && portalPresentation()
  const stays = redesign && staysOpen(input, error)
  const origin = errorOrigin({ ...input, kind })
  const fresh = `${Date.now()}-${notificationCounter++}`

  // A callback belongs to its own message, so one that has any is never the same as another.
  const mayRepeat = redesign && !(input.action ?? input.secondaryAction ?? input.onDismiss)
  const sameAs = mayRepeat ? sameAsKey(input, stays, origin) : fresh
  const repeat = $notifications.get().find(item => item.sameAs === sameAs)
  const id = input.id ?? repeat?.id ?? fresh
  const closesAfterMs = redesign && !stays ? closingTime(input) : undefined

  const notification: AppNotification = {
    id,
    kind,
    icon: input.icon,
    accentColor: input.accentColor,
    meta: input.meta,
    title: input.title,
    message: input.message,
    detail: input.detail,
    detailOpen: input.detailOpen,
    action: input.action,
    secondaryAction: input.secondaryAction,
    origin,
    onDismiss: input.onDismiss,
    createdAt: Date.now(),
    placement: input.placement ?? defaultPlacement(kind, input.action),
    persistent: input.persistent,
    closesAfterMs,
    sameAs,
    count: repeat ? (repeat.count ?? 1) + 1 : undefined
  }

  globalThis.clearTimeout(timers.get(id))
  timers.delete(id)
  // Visual depth is capped by CardStack, not by discarding queued notifications.
  $notifications.set([notification, ...$notifications.get().filter(item => item.id !== id)])

  // One that closes by itself is timed while it is on view, not from here. In the redesign one that stays does
  // so whatever time the caller gave.
  const duration = stays || closesAfterMs ? 0 : (input.durationMs ?? defaultDuration(kind))

  if (duration > 0) {
    timers.set(
      id,
      globalThis.setTimeout(() => dismissNotification(id), duration)
    )
  }

  return id
}

// Toast copy can omit the stack or shorten the message. Keep both in desktop.log.
function logErrorToDesktopLog(error: unknown, fallback: string): void {
  try {
    const label: string = new URLSearchParams(window.location.search).get('win') ?? 'main'

    const raw: string = error instanceof Error ? (error.stack ?? error.message) : errorText(error, fallback)
    const cause = error instanceof Error && error.cause instanceof DOMException ? `\n  cause: ${error.cause}` : ''

    window.hermesDesktop?.logLine?.(`[renderer error:${label}] ${fallback}: ${raw}${cause}`)
  } catch {
    // A missing or closed IPC bridge must not prevent the error toast.
  }
}

export function notifyError(
  error: unknown,
  fallback: string,
  options: {
    action?: NotificationAction
    askHermes?: false
    /** 0: stays until closed (see NotificationInput). */
    durationMs?: 0
    id?: string
    note?: string
    persistent?: boolean
    secondaryAction?: NotificationAction
  } = {}
): string {
  // A refused Nous login stands as its sign-in prompt (Desktop's arrives as an IPC message, the
  // Webapp's typed): the toast is that prompt, never a second one beside it.
  const refusal = offerCloudSignInRefusal(error)

  if (refusal?.announced) {
    return cloudSignInNoticeId(refusal.connectionId)
  }

  const readable = readableError(error, fallback)
  logErrorToDesktopLog(error, fallback)

  const sentence = /[.!?。！？]$/.test(readable.message) ? readable.message : `${readable.message}.`

  const category: ErrorToastCategory =
    readable.category === 'unclassified' && isTimeoutError(error) ? 'timeout' : readable.category

  const diskFull = isDiskFullFailure(error, readable)

  return showNotification(
    {
      action: options.action ?? readable.action,
      durationMs: options.durationMs,
      persistent: options.persistent,
      secondaryAction: options.secondaryAction,
      askHermes: options.askHermes ?? readable.askHermes ?? (needsAccount(error) ? false : undefined),
      // A caller that can fire again for the same cause names its toast, so the repeat replaces it.
      // A disk-full failure names itself per backend even when the caller forgot: a refused
      // prompt.submit retried N times is still one full disk.
      id: options.id ?? (diskFull ? activeDiskFullNotificationKey() : undefined),
      kind: 'error',
      // Some summaries (disk-full) ARE the caller's label: render that sentence once.
      title: readable.message === fallback.trim() ? undefined : fallback,
      message: options.note ? `${sentence} ${options.note}` : readable.message,
      detail: readable.detail
    },
    category,
    error
  )
}

export function dismissNotification(id: string) {
  globalThis.clearTimeout(timers.get(id))
  timers.delete(id)
  const dismissed = $notifications.get().find(item => item.id === id)
  $notifications.set($notifications.get().filter(item => item.id !== id))
  dismissed?.onDismiss?.()
}

/** Its time on view is over: out of the way, and into Notifications. */
export function closeByItself(id: string) {
  const closed = $notifications.get().find(item => item.id === id)

  if (closed) {
    keepClosedError(closed)
    dismissNotification(id)
  }
}

export function clearNotifications() {
  const all = $notifications.get()
  const cleared = all.filter(item => !item.persistent)

  // Nobody closed these: the next send or another chat did, perhaps before they were read.
  if (hasNotificationsPage()) {
    cleared
      .filter(item => needsNotice(item.kind) && !item.action && !item.secondaryAction)
      .reverse()
      .forEach(keepClosedError)
  }

  $notifications.set(all.filter(item => item.persistent))

  for (const item of cleared) {
    globalThis.clearTimeout(timers.get(item.id))
    timers.delete(item.id)
    item.onDismiss?.()
  }
}
