import type { AppendMessage } from '@assistant-ui/react'
import { jsonRpcErrorReason, JsonRpcGatewayError } from '@hermes/shared'

import { sameSessionBindingOwner, sessionAttachment, type SessionAttachment } from '@/api/session-attachment'
import { translateNow, type Translations } from '@/i18n'
import type { ChatMessage } from '@/lib/chat-messages'
import { isReadFileErrorResult } from '@/lib/desktop-fs'
import { type CommandsCatalogLike, filterDesktopCommandsCatalog } from '@/lib/desktop-slash-commands'
import { isErrorTextTooLarge } from '@/lib/error-size'
import type { ErrorSurface } from '@/lib/error-surface'
import { isBrowserHostedDesktop } from '@/lib/platform'
import { isProviderSetupErrorMessage } from '@/lib/provider-setup-errors'
import { shellCopy } from '@/lib/shell-copy'
import type { VoiceAside } from '@/lib/voice-aside'
import type { ComposerAttachment } from '@/store/composer'
import type { ReplyTarget } from '@/store/reply-target'
import { isSessionNotFoundError } from '@/store/session-gone-latch'
import { isSessionOwnerRoute, requestForSessionProfile, type SessionOwnerRoute } from '@/store/session-request-router'
import { $sessionStates } from '@/store/session-states'

import { registerRecoveredRuntime, singleFlightSessionResume, takeRecoveredAttachment, takeRecoveredRuntime } from './single-flight-resume'
import type { SlashAttachmentSync } from './slash-message'
import type { SubmissionDestination } from './submission-destination'

export type GatewayRequest = <T>(method: string, params?: Record<string, unknown>, timeoutMs?: number) => Promise<T>

export function delay(ms: number): Promise<void> {
  return new Promise(resolve => setTimeout(resolve, ms))
}

export function isSessionIdCandidate(value: string): boolean {
  const trimmed = value.trim()

  return /^\d{8}_\d{6}_[A-Fa-f0-9]{6}$/.test(trimmed) || /^[A-Fa-f0-9]{32}$/.test(trimmed)
}

export function blobToDataUrl(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()

    reader.addEventListener('load', () => {
      if (typeof reader.result === 'string') {
        resolve(reader.result)
      } else {
        reject(new Error(translateNow('desktop.audioReadFailed')))
      }
    })
    reader.addEventListener('error', () => reject(reader.error || new Error(translateNow('desktop.audioReadFailed'))))
    reader.readAsDataURL(blob)
  })
}

export function isProviderSetupError(error: unknown) {
  const message = error instanceof Error ? error.message : String(error)

  return isProviderSetupErrorMessage(message)
}

export function inlineErrorMessage(error: unknown, fallback: string): string {
  const raw = error instanceof Error ? error.message : typeof error === 'string' ? error : fallback

  if (isErrorTextTooLarge(raw)) {
    return translateNow('notifications.errors.tooLarge')
  }

  return (raw.match(/Error invoking remote method '[^']+': Error: (.+)$/)?.[1] ?? raw).replace(/^Error:\s*/, '').trim()
}

/**
 * Thrown when a stale-session recovery resumed successfully but the caller's
 * drift check says the user has since moved on (profile swap, route rebind,
 * a different chat in the foreground). The retry is deliberately NOT attempted:
 * landing it would run the prompt against a session the user is no longer
 * looking at. Callers unwind through their own abort path (#66889).
 */
export class SessionRecoveryAborted extends Error {
  constructor(
    readonly reason: string,
    readonly recoveredSessionId: string
  ) {
    super(`session recovery aborted: ${reason}`)
    this.name = 'SessionRecoveryAborted'
  }
}

export interface SessionRecoveryDeps {
  requestGateway: GatewayRequest
  /**
   * Owning profile for a stored session. A resume without it lands on
   * whichever gateway is active and forks the conversation into the wrong
   * profile's DB (#67603).
   *
   * Injected rather than imported so this module stays free of the session
   * store and the REST layer: the default implementation reaches through
   * `resolveStoredSession` → `getSession()`, a real fetch that makes any unit
   * test of this helper depend on leftover `$sessions` / `$profiles` state.
   */
  resolveProfile?: (storedSessionId: string) => Promise<string | undefined>
  /**
   * Publish the fresh live id. Implementations must update BOTH the hot ref
   * and the `$activeSessionId` atom — a ref-only write leaves the atom
   * pointing at the dead runtime and every atom-reading surface desyncs
   * (#62471).
   */
  onRecovered?: (liveSessionId: string, attachment?: SessionAttachment) => void
  scope?: SessionOwnerRoute
  /**
   * Non-null reason ⇒ abort instead of retrying. Evaluated AFTER the resume
   * and BEFORE the retry, because the resume is the slow await during which a
   * profile switch or route rebind can land.
   */
  driftReason?: () => null | string
}

async function defaultResolveProfile(storedSessionId: string): Promise<string | undefined> {
  // Lazy so utils.ts has no init-time cycle with use-session-actions.
  const { resolveSessionProfile } = await import('../use-session-actions/utils')

  return resolveSessionProfile(storedSessionId)
}

/**
 * Re-register a durable stored session after the gateway dropped its
 * in-memory runtime id (sleep/wake, remote backend restart, long idle).
 * Returns the fresh live id, or null when the resume yields none.
 */
export async function resumeStoredRuntimeSession(
  storedSessionId: string,
  deps: SessionRecoveryDeps
): Promise<null | string> {
  return (await resumeRuntimeAttachment(storedSessionId, deps))?.runtimeId ?? null
}

export async function resumeRuntimeAttachment(storedSessionId: string, deps: SessionRecoveryDeps, deadRuntimeId?: string) {
  const browser = isBrowserHostedDesktop()

  const owner = deps.scope ?? (browser
    ? await import('../use-session-actions/utils').then(module => module.resolveSessionOwner(storedSessionId))
    : undefined)

  const exact = isSessionOwnerRoute(owner) ? owner : undefined
  const scope = exact ? { connectionId: exact.connectionId, profile: exact.targetProfile ?? exact.profile } : undefined

  if (browser && !scope) {
    throw new Error('Cannot recover a session without its exact route')
  }

  const cached = scope && takeRecoveredAttachment(storedSessionId, scope, deadRuntimeId)

  if (cached) {
    return { runtimeId: cached.runtimeId, attachment: cached }
  }

  const resumed = await singleFlightSessionResume(storedSessionId, async () => {
    const resolveProfile = deps.resolveProfile ?? defaultResolveProfile
    const profile = scope?.profile ?? await resolveProfile(storedSessionId)

    const params = {
      session_id: storedSessionId,
      source: 'desktop',
      omit_messages: true,
      ...(profile ? { profile } : {})
    }

    return browser
      ? requestForSessionProfile<{ session_id: string }>(exact, deps.requestGateway, 'session.resume', params)
      : deps.requestGateway<{ session_id: string }>('session.resume', params)
  }, { scope })

  const attachment = sessionAttachment(resumed)

  if (browser && (!scope || !attachment?.isCurrent() || attachment.connectionId !== scope.connectionId || attachment.profile !== scope.profile)) {
    throw new Error('Recovered session belongs to a different route')
  }

  return resumed?.session_id ? { runtimeId: resumed.session_id, attachment } : undefined
}

/**
 * Single resolver for "the runtime session id I hold is dead."
 *
 * Every session-scoped RPC needs this, not just `prompt.submit`. Attach,
 * `/compress`, checkpoint restore, and interrupt all run against the same
 * runtime id and all used to surface a raw "session not found" after sleep —
 * while plain text silently recovered, which is why the bug reads as "text
 * works, images don't."
 *
 * Runs `call(sessionId)`. On a stale-session error it resumes the stored
 * session ONCE, republishes the fresh id, and retries. Bounded to a single
 * retry: a second failure is a real error, not a stale binding.
 *
 * A resume that itself 404s (a never-persisted first-submit draft has no DB
 * row until its first successful submit) rethrows the ORIGINAL error rather
 * than the confusing secondary one (#67539).
 */
export async function withSessionNotFoundResume<T>(
  sessionId: string,
  storedSessionId: null | string | undefined,
  call: (liveSessionId: string) => Promise<T>,
  deps: SessionRecoveryDeps,
  options?: { alsoTimeout?: boolean }
): Promise<{ recovered: boolean; result: T; sessionId: string }> {
  const initialBinding = isBrowserHostedDesktop() ? $sessionStates.get()[sessionId] : undefined
  const scope = deps.scope ?? initialBinding?.transcriptOwner

  try {
    return { recovered: false, result: await call(sessionId), sessionId }
  } catch (err) {
    // A starved backend loop rejects with a timeout that is indistinguishable
    // from a dead runtime on the client side (#55578). Opt-in per caller:
    // submit recovers from it, a compress/attach retry should not mask a
    // genuinely slow LLM-bound call.
    const recoverable = isSessionNotFoundError(err) || (Boolean(options?.alsoTimeout) && isGatewayTimeoutError(err))

    if (!recoverable || !storedSessionId) {
      throw err
    }

    // A previous recovery for this stored session already minted a runtime
    // that its caller drift-aborted away from. Reuse it before resuming
    // again — re-minting would strand yet another runtime for the reaper.
    const cachedRecoveredId = takeRecoveredRuntime(storedSessionId, sessionId)

    if (cachedRecoveredId) {
      const cachedDrift = deps.driftReason?.()

      if (cachedDrift) {
        // Still drifted: keep the runtime findable for whoever acts next.
        registerRecoveredRuntime(storedSessionId, cachedRecoveredId)
        throw new SessionRecoveryAborted(cachedDrift, cachedRecoveredId)
      }

      try {
        deps.onRecovered?.(cachedRecoveredId)

        return { recovered: true, result: await call(cachedRecoveredId), sessionId: cachedRecoveredId }
      } catch (cachedErr) {
        // The cached runtime died in the meantime; fall through to a fresh
        // resume only for the same stale-session class, otherwise surface it.
        if (!isSessionNotFoundError(cachedErr)) {
          throw cachedErr
        }
      }
    }

    let recovered: Awaited<ReturnType<typeof resumeRuntimeAttachment>>

    try {
      recovered = await resumeRuntimeAttachment(storedSessionId, { ...deps, scope }, sessionId)
    } catch {
      throw err
    }

    if (!recovered) {
      throw err
    }

    const { runtimeId: recoveredId, attachment } = recovered
    const currentBinding = initialBinding && $sessionStates.get()[sessionId]

    const bindingChanged = initialBinding && (
      !currentBinding || currentBinding.storedSessionId !== initialBinding.storedSessionId ||
      !sameSessionBindingOwner(currentBinding.transcriptOwner, initialBinding.transcriptOwner)
    )

    const drift = deps.driftReason?.() || (bindingChanged ? 'session binding changed' : null)

    if (drift) {
      // Do NOT abandon the freshly-minted runtime: adoption is wrong here
      // (the user moved on), so record it in the stored->runtime recovery
      // cache. The next action targeting this stored session reuses it
      // instead of minting another orphan (#91276).
      registerRecoveredRuntime(storedSessionId, recoveredId, attachment)
      throw new SessionRecoveryAborted(drift, recoveredId)
    }

    deps.onRecovered?.(recoveredId, attachment)

    return { recovered: true, result: await call(recoveredId), sessionId: recoveredId }
  }
}

/**
 * Is the session a prompt is about to run against currently mid-turn?
 *
 * The foreground `busyRef` is NOT the answer. It mirrors whatever chat is on
 * screen, while submit and slash both resolve their target through
 * `resolveTargetSessionId` — routinely a different session (a tile, a route
 * rebind, a session created by this very call). Reading the foreground flag
 * therefore gates one session's send on another session's turn: a stale
 * foreground `true` (a warm resume of a still-running chat leaves one behind)
 * blocks an IDLE target and reports "session busy" about a session doing
 * nothing, and the converse lets a background send fire mid-turn.
 *
 * The published per-session state is authoritative. A known target with no
 * slice yet is idle — never inherit another session's leftover foreground
 * flag (focusing B while A runs). Fall back to the foreground flag only for
 * a true draft (no session id), where that flag must be the focused view's
 * busy, not a process-global lock.
 */
export function isTargetSessionBusy(
  sessionStates: Record<string, { busy: boolean }>,
  sessionId: null | string,
  foregroundBusy: boolean
): boolean {
  if (!sessionId) {
    return foregroundBusy
  }

  return Boolean(sessionStates[sessionId]?.busy)
}

// Gateway JSON-RPC calls reject with "request timed out: <method>" when the
// backend event loop is starved (e.g. a poller spin or a heavy async-injected
// turn). For prompt.submit this is indistinguishable from a dead runtime
// session on the client side — recovery must treat it like one (#55578):
// resume the SELECTED stored session and retry, instead of surfacing an error
// that leads to a null activeSessionId and a silently minted new session.
export function isGatewayTimeoutError(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error)

  return /request timed out/i.test(message)
}

// The gateway refuses prompt.submit while a turn is running (4009 "session
// busy"). It's a transient concurrency guard, never a user-facing error: a
// submit racing the settle edge (or a rewind interrupting mid-turn) just waits
// a beat for the turn to wind down, then lands. Bounded so a genuinely stuck
// turn still surfaces eventually.
export const SESSION_BUSY_RETRY_TIMEOUT_MS = 6_000
export const SESSION_BUSY_RETRY_INTERVAL_MS = 150

/**
 * prompt.submit refused an unconfirmed truncation that would archive later user turns (#133716).
 * The server counts turns with its own predicate, so it can refuse a cut the client judged shallow:
 * callers roll back at once (the submit wrote nothing), ask, and re-run the action with the deep cut
 * forced, so the retry re-reads and re-validates the session like any first attempt.
 */
export const GATEWAY_DEEP_TRUNCATE_REFUSED_CODE = 4033

export function isDeepTruncateRefusal(error: unknown): boolean {
  return error instanceof JsonRpcGatewayError && error.code === GATEWAY_DEEP_TRUNCATE_REFUSED_CODE
}

export function isSessionBusyError(error: unknown): boolean {
  // The shared owner answers its typed reason (`session_busy`), the legacy sidecar prose.
  return /session[ _]busy/i.test(error instanceof Error ? error.message : String(error))
}

/** A busy refusal because another writer holds the compression lock (`field: 'compression'`). */
export function isCompressionBusyError(error: unknown): boolean {
  const data =
    error instanceof JsonRpcGatewayError ? (error.data as { field?: unknown; reason?: unknown } | undefined) : null

  return data?.reason === 'session_busy' && data.field === 'compression'
}

/** A refusal the backend issued before admitting anything, so an identityless retry cannot duplicate a turn. */
export function isPreAdmissionRefusal(error: unknown): boolean {
  if (!error || typeof error !== 'object' || !('code' in error)) {
    return false
  }

  const { code, message } = error as { code?: unknown; message?: unknown }

  return code === 4094 || (code === 4000 && typeof message === 'string' && /submission_id/.test(message))
}

/** prompt.submit refused because this principal's submission id on this session is ALREADY admitted
 *  with another payload (persistence.authority.vocabulary.ADMITTED_REQUEST_CONFLICT): the send was delivered.
 *  Every other `admission_conflict` (route, binding, lineage) names no such field and stays an error. */
export function isAdmittedSubmissionConflict(error: unknown): boolean {
  const data =
    error instanceof JsonRpcGatewayError ? (error.data as { field?: unknown; reason?: unknown } | undefined) : null

  return data?.reason === 'admission_conflict' && data.field === 'request_id'
}

// prompt.submit refused because another surface (TUI, messaging gateway)
// holds this session's lease (4090 / SESSION_NOT_OWNED, #106217). The gateway
// stamps the machine reason in `error.data.reason`; the prose fallback covers
// backends older than that contract. Deterministic until the owner lets go —
// Retry reproduces it, so the card offers "Start new session" instead.
export function isSessionNotOwnedError(error: unknown): boolean {
  const reason = jsonRpcErrorReason(error)

  return reason === 'SESSION_NOT_OWNED' || /already has a live owner/i.test(error instanceof Error ? error.message : '')
}

// prompt.submit refused because the gateway that owns this chat is mid-turn and could not queue
// the send (4090 / SESSION_OWNER_BUSY, #140385). Transient: the turn ends on its own.
export function isSessionOwnerBusyError(error: unknown): boolean {
  return jsonRpcErrorReason(error) === 'SESSION_OWNER_BUSY'
}

// The refused send's staged images are gone server-side: SESSION_OWNER_BUSY unstages them (#140968),
// and any refusal whose prose says the image was removed did the same.
export function refusalDroppedImages(error: unknown): boolean {
  return (
    isSessionOwnerBusyError(error) || /\bimages?\b[^.]*\bremoved\b/i.test(error instanceof Error ? error.message : '')
  )
}

// 4090 covers both a refusal and a forward whose receipt was lost after a
// possible commit. The error card and Quick Entry must agree before offering Retry.
function isUnconfirmedForward(error: unknown): boolean {
  return jsonRpcErrorReason(error) === 'SESSION_OWNER_UNCONFIRMED'
}

// The error card's surface for an ownership refusal: another surface owns the session (#106217,
// deterministic: drop Retry, offer a new session), or the gateway owner is mid-turn and could not
// queue the send (#140385, transient: Retry once the turn ends), or the chat is stored history
// nothing can continue (deterministic). Empty for any other error.
export function ownershipErrorSurface(error: unknown): { errorSurface?: ErrorSurface } {
  if (isUnconfirmedForward(error)) {
    // The owner may already hold the send: a Retry would run a second copy.
    return { errorSurface: { layer: 'gateway', code: 'SESSION_OWNER_UNCONFIRMED', retryable: false } }
  }

  if (isSessionNotOwnedError(error)) {
    return { errorSurface: { layer: 'gateway', code: 'SESSION_NOT_OWNED', retryable: false } }
  }

  if (jsonRpcErrorReason(error) === 'session_read_only') {
    return { errorSurface: { layer: 'gateway', code: 'session_read_only', retryable: false } }
  }

  return isSessionOwnerBusyError(error)
    ? { errorSurface: { layer: 'gateway', code: 'SESSION_OWNER_BUSY', retryable: true } }
    : {}
}

// RT-37: a legacy backend handed this prompt to the gateway that owns the chat, where it waits in
// the owner's FIFO behind the gateway's turn. The queued-row card (the backend's
// pending_submissions) stands for it until the owner starts it: no optimistic bubble or spinner.
export function isForwardedReceipt(
  legacyAccepted: boolean,
  result: { forwarded?: boolean | null; status?: string } | undefined
): boolean {
  return legacyAccepted && result?.forwarded === true && result.status === 'queued'
}

/** A typed stop ends voice chat without a turn. Only the identityless legacy path can also
 * cancel a stale generated goal resume without an admission; owner receipts still need validation. */
export function isNoTurnReceipt(
  legacyAccepted: boolean,
  result: { voice_stopped?: boolean; status?: string } | undefined
): boolean {
  return result?.voice_stopped === true || (legacyAccepted && result?.status === 'cancelled')
}

const sleep = (ms: number) => new Promise<void>(resolve => setTimeout(resolve, ms))

// Retry a gateway call across transient "session busy" so it never reaches the
// user — the turn settles within the deadline and the call lands.
export async function withSessionBusyRetry<T>(call: () => Promise<T>): Promise<T> {
  const deadline = Date.now() + SESSION_BUSY_RETRY_TIMEOUT_MS

  for (;;) {
    try {
      return await call()
    } catch (err) {
      if (isSessionBusyError(err) && Date.now() < deadline) {
        await sleep(SESSION_BUSY_RETRY_INTERVAL_MS)

        continue
      }

      throw err
    }
  }
}

// After Stop, the renderer clears busy immediately while the gateway may still
// be winding down. Edit/restore that only checks busy then submits without
// interrupt-first and hits 4009 session busy. A short per-session cooldown
// keeps interrupt-first on for that window (#83855).
export const RECENT_INTERRUPT_COOLDOWN_MS = 3_000

const _recentlyInterruptedUntil = new Map<string, number>()

export function markSessionRecentlyInterrupted(sessionId: string, now = Date.now()): void {
  if (!sessionId) {
    return
  }

  _recentlyInterruptedUntil.set(sessionId, now + RECENT_INTERRUPT_COOLDOWN_MS)
}

export function isSessionRecentlyInterrupted(sessionId: string, now = Date.now()): boolean {
  const until = _recentlyInterruptedUntil.get(sessionId)

  if (until === undefined) {
    return false
  }

  if (now >= until) {
    _recentlyInterruptedUntil.delete(sessionId)

    return false
  }

  return true
}

/** Milliseconds left on the session's Stop cooldown (0 when none). */
export function recentInterruptRemainingMs(sessionId: string, now = Date.now()): number {
  return isSessionRecentlyInterrupted(sessionId, now) ? (_recentlyInterruptedUntil.get(sessionId) ?? now) - now : 0
}

export function clearSessionRecentlyInterrupted(sessionId?: string): void {
  if (sessionId) {
    _recentlyInterruptedUntil.delete(sessionId)

    return
  }

  _recentlyInterruptedUntil.clear()
}

/** Whether a rewind/edit should interrupt before submit — busy OR recent Stop. */
export function shouldInterruptBeforeRewind(opts: { busy: boolean; sessionId: string; now?: number }): boolean {
  return opts.busy || isSessionRecentlyInterrupted(opts.sessionId, opts.now)
}

// Hard guard: at most one prompt.submit in flight per session. Every submit
// path — user Enter, queue drain, busy-retry, slash fallthrough — funnels
// through submitPromptText. Without this, a stalled turn (e.g. a context-bloated
// session whose first call hangs) let the SAME prompt launch several real turns
// at once (the "message stacked 5×" bug). Keyed by stored/active session id.
// Entries expire so a hung submit cannot permanently block the session (#83855).
export const SUBMIT_IN_FLIGHT_TTL_MS = 30_000

const _submitInFlightAt = new Map<string, number>()

export function isSubmitInFlight(key: string, now = Date.now()): boolean {
  const acquiredAt = _submitInFlightAt.get(key)

  if (acquiredAt === undefined) {
    return false
  }

  if (now - acquiredAt >= SUBMIT_IN_FLIGHT_TTL_MS) {
    _submitInFlightAt.delete(key)

    return false
  }

  return true
}

/** Returns true when the lock was acquired; false when another fresh hold blocks. */
export function acquireSubmitInFlight(key: string, now = Date.now()): boolean {
  if (isSubmitInFlight(key, now)) {
    return false
  }

  _submitInFlightAt.set(key, now)

  return true
}

export function releaseSubmitInFlight(key: string): void {
  _submitInFlightAt.delete(key)
}

export function clearSubmitInFlight(): void {
  _submitInFlightAt.clear()
}

export function base64FromDataUrl(dataUrl: string): string {
  const comma = dataUrl.indexOf(',')

  return comma >= 0 ? dataUrl.slice(comma + 1) : ''
}

export function imageFilenameFromPath(filePath: string): string {
  return filePath.split(/[\\/]/).filter(Boolean).pop() || 'image.png'
}

// Remote gateway: the local composer-image file lives on THIS machine's disk,
// not the gateway's, so read the bytes here and upload them via
// image.attach_bytes. Returns null when the file can't be read.
//
// Always re-reads from disk rather than trusting `attachment.previewUrl` as a
// cache: once a thumbnail is generated, `attachImagePath` keeps only the
// bounded (≤512px) `thumbnailUrl` and drops `previewUrl` — so a cached
// `previewUrl` is never guaranteed to be the full-resolution bytes the model
// needs, and trusting it here would risk silently uploading a downscaled copy.
export async function readImageForRemoteAttach(
  filePath: string
): Promise<{ contentBase64: string; filename: string } | null> {
  const dataUrl = await window.hermesDesktop?.readFileDataUrl(filePath)

  if (isReadFileErrorResult(dataUrl)) {
    return null
  }

  const contentBase64 = dataUrl ? base64FromDataUrl(dataUrl) : ''

  return contentBase64 ? { contentBase64, filename: imageFilenameFromPath(filePath) } : null
}

// A path-only local file.attach the gateway could not read (macOS TCC denies a
// launchd gateway ~/Downloads and ~/Desktop): retry once with Electron-read bytes.
export function isLocalFilePathReadFallbackError(err: unknown): boolean {
  if (!(err instanceof JsonRpcGatewayError)) {
    return false
  }

  const data = err.data as { field?: unknown; reason?: unknown } | undefined

  if (data?.reason === 'permission_denied' && data.field === 'path') {
    return true
  }

  // Older gateways (<= v1.0.0) mapped source-file EPERM/PermissionError in
  // gateway/session_ancillary.py::attach_file to storage_unavailable (#149139).
  return data?.reason === 'storage_unavailable' || err.message === 'storage_unavailable'
}

// Read a non-image file as a data URL for upload via file.attach. Returns null
// when the desktop bridge can't read the file (e.g. it was moved/deleted).
// Prefer the attach-specific IPC (256 MiB) so remote uploads are not stuck on
// the preview/Settings default; fall back for older Electron shells.
export async function readFileDataUrlForAttach(filePath: string): Promise<string | null> {
  const reader = window.hermesDesktop?.readFileDataUrlForAttach ?? window.hermesDesktop?.readFileDataUrl

  if (!reader) {
    return null
  }

  const dataUrl = await reader(filePath)

  if (isReadFileErrorResult(dataUrl)) {
    return null
  }

  return dataUrl || null
}

// The attach/preview IPC base64-loads the whole file into memory and rejects
// with a raw "file is too large (N bytes; limit M bytes)" string when over
// cap. In remote mode every attachment's bytes go through that read, so a big
// file surfaces that internal message verbatim in the failure toast. Translate
// it into a friendly "too large to upload to the remote machine" line, parsing
// the limit out of the message so it tracks the real cap. Non-cap errors pass
// through unchanged.
export function friendlyRemoteAttachError(err: unknown, label: string): Error {
  const message = err instanceof Error ? err.message : String(err)

  if (!/too large/i.test(message)) {
    return err instanceof Error ? err : new Error(message)
  }

  const limitBytes = Number(message.match(/limit (\d+) bytes/)?.[1])
  const cap = Number.isFinite(limitBytes) && limitBytes > 0 ? ` (max ${Math.floor(limitBytes / (1024 * 1024))} MB)` : ''

  return new Error(
    shellCopy({
      classic: `${label} is too large to upload to the remote gateway${cap}.`,
      redesign: `${label} is too large to upload to the remote machine${cap}.`
    })
  )
}

export function renderCommandsCatalog(catalog: CommandsCatalogLike, copy: Translations['desktop']): string {
  const desktopCatalog = filterDesktopCommandsCatalog(catalog)

  const sections = desktopCatalog.categories?.length
    ? desktopCatalog.categories
    : [{ name: copy.desktopCommands, pairs: desktopCatalog.pairs ?? [] }]

  const body = sections
    .filter(section => section.pairs.length > 0)
    .map(section => {
      const rows = section.pairs.map(([cmd, desc]) => `${cmd.padEnd(18)} ${desc}`)

      return [`${section.name}:`, ...rows].join('\n')
    })
    .join('\n\n')

  const tail = [
    desktopCatalog.skill_count ? copy.skillCommandsAvailable(desktopCatalog.skill_count) : '',
    desktopCatalog.warning ? copy.warningLine(desktopCatalog.warning) : ''
  ]
    .filter(Boolean)
    .join('\n')

  return [body || 'No desktop commands available.', tail].filter(Boolean).join('\n\n')
}

export function slashStatusText(command: string, output: string): string {
  return [`slash:${command}`, output.trim()].filter(Boolean).join('\n')
}

/**
 * Format the JSON reply from a gateway RPC surfaced as `kind: 'rpc'` in
 * desktop-slash-commands.ts. Kept here (instead of slash.ts) so it has no
 * React / store dependencies and can be unit-tested in isolation.
 *
 * The renderer follows the field conventions shared by the gateway handlers
 * we route to today:
 * - `session.compress`: { summary: { headline, token_line, note, noop } }
 *   (only used if /compress ever moves to `rpc`; it's an `action` today
 *   because it needs transcript replacement)
 * - `session.status`:   { output: "<multi-line plain text>" }
 * - `session.save`:     { file: "<absolute path>" }
 * - `session.usage`:    { calls, input, output, total, credits_lines? }
 * - `session.steer`:    { status: 'queued' | 'rejected', text }
 * - `process.stop`:     { killed: boolean }
 * - `agents.list`:      { processes: [{ session_id, command, status, uptime }] }
 *
 * Any RPC whose response doesn't match these shapes falls through to a
 * JSON.stringify dump so we never silently swallow data.
 */
export function renderRpcResult(response: unknown, name: string): string {
  if (!response || typeof response !== 'object') {
    return ''
  }

  const r = response as Record<string, unknown>

  const summary = r.summary as { headline?: string; token_line?: string; note?: string; noop?: boolean } | undefined

  if (summary && typeof summary === 'object' && typeof summary.headline === 'string' && summary.headline) {
    const lines: string[] = [`${summary.noop ? '' : '✓ '}${summary.headline}`]

    if (summary.token_line) {
      lines.push(`  ${summary.token_line}`)
    }

    if (summary.note) {
      lines.push(`  ${summary.note}`)
    }

    return lines.join('\n')
  }

  // session.steer — { status: 'queued' | 'rejected', text }
  if (r.status === 'queued' || r.status === 'rejected') {
    const text = typeof r.text === 'string' ? r.text : ''

    if (r.status === 'queued') {
      return text ? `Steered · "${text}" queued for next tool call` : 'Steered next tool call'
    }

    return 'Steer rejected — agent declined input'
  }

  // process.stop — { killed: number }
  if ('killed' in r && typeof r.killed === 'number') {
    return r.killed > 0
      ? `Stopped ${r.killed} background process${r.killed === 1 ? '' : 'es'}.`
      : 'No background processes to stop.'
  }

  // session.save — { file }
  if (typeof r.file === 'string' && r.file) {
    return `Saved transcript to ${r.file}`
  }

  // session.status — { output }
  if (typeof r.output === 'string' && r.output) {
    return r.output
  }

  // session.usage — { calls, input, output, total, credits_lines? }
  if ('total' in r || 'input' in r || 'output' in r || 'calls' in r) {
    const calls = Number(r.calls ?? 0)
    const input = Number(r.input ?? 0)
    const output = Number(r.output ?? 0)
    const total = Number(r.total ?? 0)

    const lines: string[] = [
      `Usage: ${calls.toLocaleString()} calls · ${input.toLocaleString()} in / ${output.toLocaleString()} out · ${total.toLocaleString()} total`
    ]

    if (Array.isArray(r.credits_lines)) {
      for (const line of r.credits_lines) {
        if (typeof line === 'string' && line.trim()) {
          lines.push(line.trim())
        }
      }
    }

    return lines.join('\n')
  }

  // agents.list — { processes: [{ session_id, command, status, uptime }] }
  if (Array.isArray(r.processes)) {
    if (r.processes.length === 0) {
      return 'No background tasks running.'
    }

    return r.processes
      .map(p => {
        if (!p || typeof p !== 'object') {
          return ''
        }

        const proc = p as Record<string, unknown>
        const status = typeof proc.status === 'string' ? proc.status : 'unknown'
        const command = typeof proc.command === 'string' ? proc.command : ''
        const sessionId = typeof proc.session_id === 'string' ? proc.session_id : ''
        const uptime = proc.uptime

        const meta: string[] = []

        if (typeof uptime === 'number' && uptime >= 0) {
          meta.push(`${uptime}s`)
        }

        if (sessionId) {
          meta.push(sessionId)
        }

        const tail = meta.length ? ` (${meta.join(' · ')})` : ''

        return `• [${status}] ${command}${tail}`
      })
      .filter(Boolean)
      .join('\n')
  }

  // Generic fallback — keeps us honest if the gateway adds new fields we
  // haven't shaped yet.
  return `/${name}: ${JSON.stringify(r)}`
}

export function appendText(message: AppendMessage): string {
  return message.content
    .map(part => ('text' in part ? part.text : ''))
    .join('')
    .trim()
}

/** The one visible-user filter every user-ordinal computation must share —
 *  truncate ordinals, ordinal→index resolution, and survivor-rowId rebinding
 *  all rely on counting exactly the same turns. */
export function isVisibleUserMessage(message: ChatMessage): boolean {
  return message.role === 'user' && !message.hidden
}

/** A failed turn closes with an assistant error card, or — when the backend had
 *  no usable error surface — with the Hermes failed-turn notice hydrated as a
 *  system message. The notice IS the failure marker, never a success reply. */
function closesFailedTurn(next: ChatMessage | undefined): boolean {
  return (
    (next?.role === 'assistant' && Boolean(next.error)) ||
    (next?.role === 'system' && Boolean(next.failedTurnRetry))
  )
}

/**
 * A user turn the gateway stored that then failed: the prompt has its row id (from the
 * submit receipt, or the stored row on a refresh) and an error closed the turn. It IS
 * in backend history, so it keeps its ordinal, and a retry rewinds it and admits the
 * prompt anew instead of appending a second copy below the failure (#111868 made
 * every admitted prompt durable before its turn runs).
 */
export function isAdmittedFailedTurn(messages: readonly ChatMessage[], index: number): boolean {
  return messages[index]?.rowId !== undefined && closesFailedTurn(messages[index + 1])
}

/**
 * A user turn whose submit failed: the optimistic bubble stayed in the
 * transcript (followed by an assistant error), but the turn never reached the
 * gateway, so it does not exist in backend history. Every backend-facing
 * user-turn count must skip these or every later ordinal overshoots the
 * gateway's index and the rewind mis-aims / gets refused (#41275, #86573).
 */
export function isFailedUserTurn(messages: readonly ChatMessage[], index: number): boolean {
  return closesFailedTurn(messages[index + 1]) && !isAdmittedFailedTurn(messages, index)
}

/**
 * Whether a failed-turn notice may offer its inline resend. Only the latest
 * failed turn in a writable chat qualifies: a newer user prompt means the
 * failure is history, a read-only surface (watch window, historical page,
 * stored transcript) cannot admit a turn, and a running/deduping retry must not
 * admit a second copy. Callers still gate the actual submit on the same rules.
 */
export function failedTurnRetryAllowed(input: {
  hasPayload: boolean
  newerUserTurn: boolean
  readOnly: boolean
  running: boolean
  retrying: boolean
}): boolean {
  return input.hasPayload && !input.newerUserTurn && !input.readOnly && !input.running && !input.retrying
}

/**
 * Indices of the user turns the backend also knows about — visible AND not
 * failed. This is the ONE ordinal space shared with the gateway: truncate
 * ordinals, ordinal→index resolution, survivor-rowId rebinding, and durable
 * row-id resolution all iterate exactly this list.
 */
export function visibleUserMessageIndices(messages: readonly ChatMessage[]): number[] {
  const indices: number[] = []

  for (let index = 0; index < messages.length; index += 1) {
    if (isVisibleUserMessage(messages[index]) && !isFailedUserTurn(messages, index)) {
      indices.push(index)
    }
  }

  return indices
}

export function visibleUserOrdinal(messages: readonly ChatMessage[], end: number): number {
  return visibleUserMessageIndices(messages).filter(index => index < end).length
}

export function visibleUserIndexAtOrdinal(messages: readonly ChatMessage[], targetOrdinal: number): number {
  const indices = visibleUserMessageIndices(messages)

  return targetOrdinal >= 0 && targetOrdinal < indices.length ? indices[targetOrdinal] : -1
}

export interface SubmitTextOptions {
  /** A split pane stages and submits through its own session, never the foreground composer. */
  submitSlashPrompt?: (text: string, options?: SubmitTextOptions) => Promise<boolean>
  syncSlashAttachments?: SlashAttachmentSync
  /** Hands the invocation's unconsumed files back to the draft it came from. `text`: an
   *  ambiguous side send (a /steer whose receipt was lost) also returns its words, never re-sent. */
  onAttachmentsUnconsumed?: (attachments: ComposerAttachment[], info: { prefill: boolean; text?: string }) => void
  /** Original slash invocation: retries must not re-expand a prepared prompt. */
  retryText?: string
  /** Captured by slash dispatch before asynchronous expansion. */
  destination?: SubmissionDestination
  /** Stable caller-owned identity; retain across uncertain admission retries. */
  submission_id?: string
  attachments?: ComposerAttachment[]
  /** The composer scope key that was actually loaded when this text was
   *  submitted (see use-composer-draft's activeQueueSessionKeyRef). Compared
   *  against the resolved submit target in sessionContextDrift — a mismatch
   *  means the composer and the session-side refs disagreed about which
   *  session this send belongs to (#59305). Omit for non-composer submits
   *  (queue drain, steer, external submit requests): the check is a no-op
   *  without it. */
  composerScope?: string | null
  /** The mounted composer’s scroll target while its runtime is unresolved. */
  composerScrollSurface?: string
  /** This submit's fresh draft acquired a stored key. Never fired for navigation. */
  onComposerScopeAssigned?: (scope: string) => void
  /** What the transcript shows for this send, when it differs from the text
   *  the agent receives. A `/skill` invocation expands into the whole skill
   *  body — model-facing scaffolding the UI must never render — so the slash
   *  dispatcher passes the invocation (`/work fix the leak`) here. */
  displayText?: string
  /** Context for the agent only (a composer middleware's, e.g. Bot Mode's resolved @mentions),
   *  appended to the text the agent receives (a `/skill` send's expanded body included) as the
   *  gateway's model-facing `api_text`; the transcript shows and stores the text without it. */
  agentNote?: string
  /** `hidden` types the persisted user row (display_kind) so no bubble
   *  renders anywhere — the off-screen path for widget intents. The agent
   *  still receives the text as a normal user turn. */
  displayKind?: 'hidden'
  /** Opaque backend reference for a generated resume, resolved only when this turn drains. */
  goalResume?: string
  /** Per-turn client surface the gateway turns into a model-bound note. The
   *  HUD sets `hud` from its own store; a GPT-Live delegation passes
   *  `voice-live` (spoken transcript in, speakable prose out). */
  surface?: 'voice-live'
  /** With `surface: 'voice-live'`: the recent spoken exchange, appended to the
   *  model-bound note by the gateway (never persisted, never rendered). */
  voiceContext?: string
  /** A spoken turn from the chained voice conversation: the gateway runs it on
   *  `auxiliary.voice_chat` (the session model when that slot is on auto). */
  voiceTurn?: boolean
  /** Said aloud to a voice chat as an aside's follow-up (lib/voice-aside.ts): the bubble is the
   *  words, flagged; the backend frames them for the model. */
  voiceAside?: VoiceAside
  /** Quote-reply target (HADESK-838): the transcript shows the typed text alone; the
   *  persisted row carries `display_metadata.reply_to` for the header, and the backend
   *  frames the quoted excerpt for the model. Optional to every older backend. */
  replyTo?: ReplyTarget
  fromQueue?: boolean
  interruptTurn?: boolean
  /** Called once with the EXACT session identity the backend accepted the
   *  prompt into — the live runtime id after any stale-runtime recovery, plus
   *  the durable stored id when the caller knows it. A caller that must prove
   *  delivery to another surface (Quick Entry) uses this instead of guessing
   *  from the foreground session. Never called for a rejected or aborted
   *  submit, and never for slash commands, which never reach prompt.submit. */
  onAccepted?: (identity: { runtimeSessionId: string; storedSessionId: null | string }) => void
  /** A prompt was dispatched but no admission or definite refusal came back. */
  onDeliveryUnknown?: () => void
  /** Runtime session id to submit into. Queue drains pass this so a
   *  backgrounded/source session cannot be replaced by the current foreground
   *  session between enqueue and drain. */
  sessionId?: string | null
  /** Stable stored session id for optimistic/cache updates and stale-runtime
   *  recovery. Distinct from the runtime session id minted by the gateway. */
  storedSessionId?: string | null
}

/** The model-facing `api_text` (`cli_turn_v1`) of a send carrying agent-only context: the text
 *  the agent would receive, then the note. The persisted row keeps the text without it. */
export function agentOnlyTextParam(
  text: string,
  options: Pick<SubmitTextOptions, 'agentNote'> | undefined
): { api_text?: string } {
  return options?.agentNote ? { api_text: text + options.agentNote } : {}
}

/** A backend older than `api_text` (v0.23.0) refusing it as an unknown key before any handler ran. */
function isApiTextRefusal(error: unknown): boolean {
  return (
    error instanceof JsonRpcGatewayError &&
    error.code === 4000 &&
    error.message.startsWith('invalid params for prompt.submit: api_text:')
  )
}

/** Distinguish lost receipts from explicit RPC refusals before a caller offers a resend. */
export function reportUncertainDelivery(error: unknown, options?: SubmitTextOptions) {
  if (isUnconfirmedForward(error)) {
    options?.onDeliveryUnknown?.()

    return
  }
  if (error instanceof JsonRpcGatewayError && typeof error.code === 'number' && error.code >= 4000 && error.code < 5000) {
    return
  }
  if (!isSessionBusyError(error) && !isSessionNotFoundError(error)) {
    options?.onDeliveryUnknown?.()
  }
}

/**
 * Send `prompt.submit` *params*; a backend that predates `api_text` gets the send once more with the
 * agent-only note inlined into `text`, which the chat then shows and stores, as it did before the field.
 */
export async function submitWithAgentNoteFallback<T>(
  params: Record<string, unknown>,
  send: (params: Record<string, unknown>) => Promise<T>
): Promise<T> {
  try {
    return await send(params)
  } catch (error) {
    if (typeof params.api_text !== 'string' || !isApiTextRefusal(error)) {
      throw error
    }

    const { api_text: inlined, ...rest } = params

    return send({ ...rest, text: inlined })
  }
}

/** A backend that predates `reply_to` refusing it before any handler ran: the tui gateway's Pydantic
 *  `prompt.submit` answers 4000, the canonical gateway refuses unknown submit fields as 4001
 *  invalid_params (`gateway/session_controls.py`). */
function isReplyToRefusal(error: unknown): boolean {
  if (!(error instanceof JsonRpcGatewayError)) {
    return false
  }

  return (
    (error.code === 4000 && error.message.startsWith('invalid params for prompt.submit: reply_to:')) ||
    (error.code === 4001 && (error.data as { reason?: unknown } | undefined)?.reason === 'invalid_params')
  )
}

/**
 * Send `prompt.submit` *params*; a backend that does not accept `reply_to` gets the send once more
 * without it (the quote degrades to a plain message), keeping every other param — `submission_id`
 * included — intact.
 */
export async function submitWithReplyToFallback<T>(
  params: Record<string, unknown>,
  send: (params: Record<string, unknown>) => Promise<T>
): Promise<T> {
  try {
    return await send(params)
  } catch (error) {
    if (!('reply_to' in params) || !isReplyToRefusal(error)) {
      throw error
    }

    const { reply_to: _replyTo, ...rest } = params

    return send(rest)
  }
}
