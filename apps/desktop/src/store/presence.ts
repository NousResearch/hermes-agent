/**
 * Tell the backend when the user is at this window's session (`client.activity`), so a phone
 * notification plugin can stay quiet for a reply the user is here to see.
 *
 * A report is a claim that the user is at this computer AND this window can show them this
 * session's reply. A false claim silences a phone for a reply nobody sees, so whatever the reporter
 * last told a connection is corrected the moment it stops being true, and whenever it is not sure
 * (which backend, which session, whether it can alert) it claims nothing: the backend ages a record
 * by itself, so silence is always safe.
 *
 * Evidence, not focus: with the OS idle clock from main (`electron/presence.ts`) the evidence is
 * input anywhere on the computer, blended with live DOM input inside this window while it is
 * visible and focused (and neither locked nor suspended) so a lagging OS idle clock cannot override
 * active typing. Without a system clock (the Webapp, Desktop on Linux) it is pointer/key/wheel/
 * touch input inside this document while it is visible. Focus and visibility gate reporting but
 * never count as input. Nothing here renders: the reporter lives in timers and listeners.
 */

import type { ClientActivityParams } from '@hermes/shared'

import { $routesVersion } from '@/app/routes'

import type { PresenceSnapshot } from '../../electron/presence'

import { $browserNotificationPermission } from './browser-notification-permission'
import { $gateway } from './gateway'
import { $primaryGatewayGeneration, $primaryGatewayRoute } from './gateway-primary-route'
import { gatewayState } from './gateway-registry-state'
import { $gatewaySocketStates } from './gateway-socket-states'
import {
  $nativeNotifyPrefs,
  noteDesktopChatSession,
  readHostNotifySupport,
  turnDoneHostCanAlert,
  turnDoneNotificationWouldFire
} from './native-notifications'
import { nativeNotifyBaselineRemainingMs } from './notify-baseline'
import {
  PRESENCE_MAX_SESSIONS,
  presenceView,
  primaryPresenceChannel,
  visibleChatSignature,
  visibleChatStores
} from './presence-view'
import { $activeSessionId, $gatewayState, $selectedStoredSessionId } from './session'
import { $focusedStoredSessionId, $focusedTreePaneId } from './session-focus'
import { $sessionStates, $sessionTiles } from './session-states'

/** Evidence younger than this counts as the user being here. */
export const PRESENCE_ACTIVE_SECONDS = 60
/** At most one heartbeat per this interval while no new input advances the reported timestamp. */
export const PRESENCE_REPORT_MS = 45_000
/** Small jitter guard so 1ms IPC latency does not push a 45s heartbeat to the next 15s tick. */
const PRESENCE_REPORT_JITTER_MS = 1000
/** Refresh early when new input advances the reported timestamp once it is this old. */
const PRESENCE_STALE_INPUT_MS = 30_000
/** How often the renderer re-reads its evidence; main's pushes also wake a throttled hidden window. */
const PRESENCE_TICK_MS = 15_000

/** Input here that ends an idle spell on the OS clock: let the OS count it, then ask main again. */
const PRESENCE_WAKE_MS = 250
/** At most one such question per this interval, for input the OS clock does not count. */
const PRESENCE_WAKE_GAP_MS = 1000

/** Rate-limit diagnostic warnings for rejected `client.activity` RPCs. */
const PRESENCE_WARN_GAP_MS = 60_000
/** Bounded exponential backoff for transient `client.activity` RPC failures (2s, 4s, 8s). */
const PRESENCE_RETRY_BASE_MS = 2_000
const PRESENCE_MAX_RETRIES = 3
const NON_RETRYABLE_RPC_CODES = new Set([-32601, 4000, 4001])

const PAGE_INPUT_EVENTS = ['pointerdown', 'pointermove', 'keydown', 'wheel', 'touchstart'] as const

export interface PresenceInputs {
  system: boolean
  /** OS idle seconds as of `now`; null without a system clock. */
  systemIdleSeconds: null | number
  locked: boolean
  suspended: boolean
  /** Last input inside this document, recorded only while it was visible (same clock as `now`). */
  lastPageInputAt: null | number
  visible: boolean
  focused: boolean
  now: number
}

export interface PresenceEvidence {
  active: boolean
  basis: ClientActivityParams['basis']
  /** Seconds since the newest input evidence; null when there is none. */
  idleSeconds: null | number
}

/** What this window can say about the user being here. */
export function presenceEvidence(inputs: PresenceInputs): PresenceEvidence {
  const pageIdleSeconds =
    inputs.lastPageInputAt === null ? null : Math.max(0, (inputs.now - inputs.lastPageInputAt) / 1000)

  if (inputs.system) {
    let idleSeconds = inputs.systemIdleSeconds

    if (!inputs.locked && !inputs.suspended && inputs.visible && inputs.focused && pageIdleSeconds !== null) {
      idleSeconds = idleSeconds === null ? pageIdleSeconds : Math.min(idleSeconds, pageIdleSeconds)
    }

    const active = !inputs.locked && !inputs.suspended && idleSeconds !== null && idleSeconds < PRESENCE_ACTIVE_SECONDS

    return { active, basis: 'system', idleSeconds }
  }

  // A hidden page cannot be where the user is looking, whatever its last input was.
  const active = inputs.visible && pageIdleSeconds !== null && pageIdleSeconds < PRESENCE_ACTIVE_SECONDS

  return { active, basis: 'page', idleSeconds: pageIdleSeconds }
}

export interface PresenceChannel {
  readonly clientActivity: boolean
  /** The backend keeps a connection-level record, so `sessions: []` with `can_alert: true` claims the
   *  user is at this computer. Absent or false on a session-only backend, which reads that frame as a
   *  withdrawal that erases input it saw, so no connection-level claim goes there. */
  readonly clientActivityConnection?: boolean
  /** `'open'` only once the connection is negotiated; a report never waits for it. */
  readonly connectionState: string
  /** Opaque identity of the current open socket generation, used to detect per-channel reconnects. */
  readonly socketIdentity?: object | null
  /** Optional hook firing when `clientActivity` or `clientActivityConnection` flips to `true`. */
  onCapabilitiesChange?: (handler: () => void) => () => void
  request<T>(method: string, params: Record<string, unknown>): Promise<T>
}

export interface PresenceChannelSessions {
  channel: PresenceChannel | null
  /** Sessions to claim on `channel`; empty represents a connection-level claim (needs `clientActivityConnection`). */
  sessions: string[]
  covered?: boolean
}

/** What this window presents, with the connection a submit for it would use (`presence-view.ts`). */
export type PresenceView =
  /** Nothing in view; `channel` is the window's primary connection. */
  | { kind: 'none'; channel: PresenceChannel | null }
  /** In view, but the backend could not tell it from another session on the same socket; `channel` is the shared primary socket when known, and `sessionId` is preserved only for local interactive chat tracking. */
  | { kind: 'unroutable'; channel?: PresenceChannel | null; sessionId?: string }
  /** `channel` is null while the owning connection is not open. */
  | { kind: 'session'; channel: PresenceChannel | null; sessionId: string; covered?: boolean }
  /** Zero or more visible chat sessions grouped per owning channel. */
  | {
      kind: 'sessions'
      entries: PresenceChannelSessions[]
      channel?: PresenceChannel | null
      trackedSessionIds?: string[]
    }

export interface PresenceSystemSource {
  get: () => Promise<PresenceSnapshot>
  onChange: (callback: (snapshot: PresenceSnapshot) => void) => () => void
}

export interface PresenceCanAlertOptions {
  /** True when the reported session's pane is covered (preserved for session-only or unfocused views). */
  covered?: boolean
}

export interface PresenceReporterDeps {
  view: () => PresenceView
  /** This client can get the user's attention (for `sessionId`, or at the computer when `null`). */
  canAlert: (sessionId: null | string, options?: PresenceCanAlertOptions) => boolean
  visible: () => boolean
  focused: () => boolean
  /** Where page input is listened for (the document). */
  inputTarget: EventTarget
  /** Primary gateway connection for PC-wide away notifications when viewing another backend. */
  primaryChannel?: () => PresenceChannel | null
  system?: PresenceSystemSource
  /** Monotonic milliseconds: a wall-clock change must not make old input look fresh. */
  now?: () => number
}

/** The evidence the settings readout shows: its basis and how long ago the newest input was; null
 *  when none was seen yet. */
export interface PresenceInputAge {
  basis: PresenceEvidence['basis']
  idleSeconds: null | number
}

export interface PresenceReporter {
  /** Re-read the evidence (asking main for a fresh idle time when it has one) and report if due. */
  refresh: () => void
  /** Emit synchronously using cached evidence (recording `idle_seconds: 0` when visible+focused
   *  and `touchInput` is true), then reconcile asynchronously with the OS clock if present. */
  flush: (options?: { touchInput?: boolean }) => void
  evidence: () => PresenceEvidence
  inputAge: () => PresenceInputAge
  /** A connection reopened: whatever it was told is gone, so the next claim goes out at once.
   *  When `channel` is supplied, only that channel's state is cleared. */
  reconnected: (channel?: PresenceChannel) => void
  stop: () => void
}

/** What the reporter last told one connection: an active claim (per-session or connection-level),
 *  or a withdrawal (`active: false`). */
interface Statement {
  active: boolean
  at: number
  canAlert: boolean
  idleSeconds: number
  reportedInputAt: number
  sessions: string[]
}

interface TargetClaim {
  covered: boolean
  sessions: string[]
}

const usable = (channel: null | PresenceChannel | undefined): channel is PresenceChannel =>
  channel?.connectionState === 'open' && channel.clientActivity === true

function sameSessions(left: readonly string[], right: readonly string[]): boolean {
  return left.length === right.length && left.every((id, index) => id === right[index])
}

function rpcErrorCode(error: unknown): number | undefined {
  const code = (error as { code?: unknown } | null)?.code

  return typeof code === 'number' ? code : undefined
}

function mergeSessionIds(existing: string[], incoming: readonly string[]): void {
  for (const id of incoming) {
    if (existing.length >= PRESENCE_MAX_SESSIONS) {
      return
    }

    if (!existing.includes(id)) {
      existing.push(id)
    }
  }
}

function collectTargets(view: PresenceView): Map<PresenceChannel, TargetClaim> {
  const targets = new Map<PresenceChannel, TargetClaim>()

  if (view.kind === 'none' || view.kind === 'unroutable') {
    if (usable(view.channel) && view.channel.clientActivityConnection === true) {
      targets.set(view.channel, { covered: false, sessions: [] })
    }

    return targets
  }

  if (view.kind === 'session') {
    if (usable(view.channel)) {
      targets.set(view.channel, { covered: Boolean(view.covered), sessions: [view.sessionId] })
    }

    return targets
  }

  for (const entry of view.entries) {
    if (!usable(entry.channel)) {
      continue
    }

    if (entry.sessions.length === 0 && entry.channel.clientActivityConnection !== true) {
      continue
    }

    const current = targets.get(entry.channel) ?? { covered: false, sessions: [] }
    mergeSessionIds(current.sessions, entry.sessions)
    current.covered = current.covered || Boolean(entry.covered)
    targets.set(entry.channel, current)
  }

  return targets
}

function collectAwayTargets(
  view: PresenceView,
  told: ReadonlyMap<PresenceChannel, Statement>,
  primary: PresenceChannel | null | undefined
): Set<PresenceChannel> {
  const targets = new Set(told.keys())

  if (view.channel) {
    targets.add(view.channel)
  }

  if (view.kind === 'sessions') {
    for (const entry of view.entries) {
      if (entry.channel) {
        targets.add(entry.channel)
      }
    }
  }

  if (primary) {
    targets.add(primary)
  }

  return targets
}

function isClaimDue(
  last: Statement | undefined,
  sessions: readonly string[],
  canAlert: boolean,
  idleSeconds: number,
  at: number,
  wasActive: boolean,
  force: boolean
): boolean {
  if (!wasActive || !last?.active || !sameSessions(last.sessions, sessions) || last.canAlert !== canAlert) {
    return true
  }

  if (at - last.at >= PRESENCE_REPORT_MS - PRESENCE_REPORT_JITTER_MS) {
    return true
  }

  const currentInputAt = at - idleSeconds * 1000

  // Check real input advancement (>= jitter guard to ignore integer-second OS clock truncation)
  // rather than `idleSeconds < last.idleSeconds`, which stays false when `last.idleSeconds === 0`.
  if (
    at - last.reportedInputAt >= PRESENCE_STALE_INPUT_MS &&
    currentInputAt - last.reportedInputAt >= PRESENCE_REPORT_JITTER_MS
  ) {
    return true
  }

  return force && (currentInputAt > last.reportedInputAt || at - last.at >= PRESENCE_REPORT_JITTER_MS)
}

export function createPresenceReporter(deps: PresenceReporterDeps): PresenceReporter {
  const now = deps.now ?? (() => performance.now())
  const startedAt = now()
  let snapshot: PresenceSnapshot = {
    system: false,
    idleSeconds: null,
    locked: false,
    suspended: false,
    seq: -1,
    sampledAt: 0
  }
  // Idle seconds as of `snapshotAt`, after the delivery delay.
  let snapshotIdle: null | number = null
  let snapshotAt = startedAt
  let lastPageInputAt: null | number = null
  let active = false
  let stopped = false
  let pendingEvaluate: ReturnType<typeof setTimeout> | null = null
  let wakeAskedAt = Number.NEGATIVE_INFINITY
  let lastWarnAt = Number.NEGATIVE_INFINITY
  const told = new Map<PresenceChannel, Statement>()
  // The newest statement each connection accepted, with its send order: what it holds after a failure.
  const confirmed = new Map<PresenceChannel, { order: number; statement: Statement }>()
  let sent = 0
  // Connections already told `away` in this lock/suspend episode.
  const awayTold = new Set<PresenceChannel>()
  const retries = new Map<PresenceChannel, { attempts: number; timer: ReturnType<typeof setTimeout> | null }>()
  const seenSocket = new WeakMap<PresenceChannel, object>()

  const evidence = (at = now()): PresenceEvidence =>
    presenceEvidence({
      ...snapshot,
      systemIdleSeconds: snapshotIdle === null ? null : snapshotIdle + (at - snapshotAt) / 1000,
      lastPageInputAt,
      visible: deps.visible(),
      focused: deps.focused(),
      now: at
    })

  const clearRetry = (channel: PresenceChannel) => {
    const entry = retries.get(channel)

    if (entry?.timer) {
      clearTimeout(entry.timer)
    }

    retries.delete(channel)
  }

  const forget = (channel: PresenceChannel) => {
    told.delete(channel)
    confirmed.delete(channel)
    awayTold.delete(channel)
    clearRetry(channel)
  }

  const checkSocketIdentity = (channel: PresenceChannel) => {
    const identity = channel.socketIdentity

    if (identity == null) {
      return
    }

    const previous = seenSocket.get(channel)

    if (previous !== undefined && previous !== identity) {
      forget(channel)
    }

    seenSocket.set(channel, identity)
  }

  const warnRejected = (error: unknown, code: number | undefined) => {
    const at = now()

    if (at - lastWarnAt < PRESENCE_WARN_GAP_MS) {
      return
    }

    lastWarnAt = at
    const reason = error instanceof Error ? error.message : String(error)
    console.warn('[presence] client.activity failed', code !== undefined ? { code, reason } : { reason })
  }

  const scheduleRetry = (channel: PresenceChannel, code: number | undefined) => {
    if (stopped || !usable(channel) || (code !== undefined && NON_RETRYABLE_RPC_CODES.has(code))) {
      return
    }

    const prev = retries.get(channel)
    const attempts = (prev?.attempts ?? 0) + 1

    if (attempts > PRESENCE_MAX_RETRIES) {
      return
    }

    if (prev?.timer) {
      clearTimeout(prev.timer)
    }

    const timer = setTimeout(
      () => {
        const current = retries.get(channel)

        if (current) {
          current.timer = null
        }

        if (!stopped) {
          refresh()
        }
      },
      PRESENCE_RETRY_BASE_MS * 2 ** (attempts - 1)
    )

    retries.set(channel, { attempts, timer })
  }

  // Checked at the moment of sending, never queued: a connection that is not ready drops the report,
  // and the next evaluation after it is ready sends a fresh one.
  const send = (channel: PresenceChannel, params: ClientActivityParams, statement: Statement) => {
    if (!usable(channel)) {
      forget(channel)

      return
    }

    const pendingRetry = retries.get(channel)

    if (pendingRetry?.timer) {
      clearTimeout(pendingRetry.timer)
      pendingRetry.timer = null
    }

    const order = (sent += 1)
    told.set(channel, statement)
    // A refused or failed report must never reach the user or the connection. It was not told,
    // though: the connection holds the newest statement it accepted (an older one still in flight
    // or failed is not that), and a bounded retry corrects it again. Only while the failed one
    // is still the newest statement, so a late failure cannot undo a later report.
    channel.request('client.activity', { ...params }).then(
      () => {
        clearRetry(channel)

        if ((confirmed.get(channel)?.order ?? 0) < order) {
          confirmed.set(channel, { order, statement })
        }
      },
      (error: unknown) => {
        const code = rpcErrorCode(error)
        warnRejected(error, code)

        if (told.get(channel) !== statement) {
          return
        }

        const held = confirmed.get(channel)?.statement

        if (held) {
          told.set(channel, held)
        } else {
          told.delete(channel)
        }

        awayTold.delete(channel)
        scheduleRetry(channel, code)
      }
    )
  }

  // An empty list withdraws everything this connection holds without claiming any input.
  const withdraw = (channel: PresenceChannel, current: PresenceEvidence, away = false) => {
    const at = now()
    const idleSeconds = current.idleSeconds ?? PRESENCE_ACTIVE_SECONDS

    send(
      channel,
      {
        ...(away ? { away: true } : { can_alert: false }),
        basis: current.basis,
        idle_seconds: idleSeconds,
        sessions: []
      },
      { active: false, at, canAlert: false, idleSeconds, reportedInputAt: at - idleSeconds * 1000, sessions: [] }
    )
  }

  // Away once per episode on every connection that holds a statement, owns the view, or is the
  // window's primary connection (server-seen input, a submit, may be there before any report).
  const reportAway = (view: PresenceView, current: PresenceEvidence) => {
    for (const channel of collectAwayTargets(view, told, deps.primaryChannel?.())) {
      checkSocketIdentity(channel)

      if (usable(channel) && !awayTold.has(channel)) {
        awayTold.add(channel)
        withdraw(channel, current, true)
      }
    }
  }

  const claim = (
    channel: PresenceChannel,
    target: TargetClaim,
    current: PresenceEvidence,
    wasActive: boolean,
    force: boolean
  ) => {
    const last = told.get(channel)
    const canAlert =
      target.sessions.length === 0
        ? deps.canAlert(null)
        : target.sessions.every(id => deps.canAlert(id, target.covered ? { covered: true } : undefined))

    if (current.active && current.idleSeconds !== null) {
      const at = now()

      if (isClaimDue(last, target.sessions, canAlert, current.idleSeconds, at, wasActive, force)) {
        send(
          channel,
          {
            basis: current.basis,
            can_alert: canAlert,
            idle_seconds: current.idleSeconds,
            sessions: [...target.sessions]
          },
          {
            active: true,
            at,
            canAlert,
            idleSeconds: current.idleSeconds,
            reportedInputAt: at - current.idleSeconds * 1000,
            sessions: [...target.sessions]
          }
        )
      }

      return
    }

    // Stale evidence: nothing new to claim, but a claim that stopped being true is withdrawn.
    if (last?.active && (!sameSessions(last.sessions, target.sessions) || (last.canAlert && !canAlert))) {
      withdraw(channel, current)
    }
  }

  const evaluate = (force = false, at?: number) => {
    const current = evidence(at)
    const wasActive = active
    const view = deps.view()
    const away = snapshot.locked || snapshot.suspended
    active = current.active

    for (const channel of [...told.keys()]) {
      checkSocketIdentity(channel)

      if (!usable(channel)) {
        forget(channel)
      }
    }

    if (away) {
      return reportAway(view, current)
    }

    awayTold.clear()
    const targets = collectTargets(view)

    for (const channel of targets.keys()) {
      checkSocketIdentity(channel)
    }

    for (const [channel, statement] of [...told]) {
      if (!targets.has(channel) && statement.active) {
        withdraw(channel, current)
      }
    }

    for (const [channel, target] of targets) {
      claim(channel, target, current, wasActive, force)
    }
  }

  // Main samples in order; a reply or push older than the newest adopted one is ignored, so a late
  // pre-lock answer can never undo a lock.
  const adopt = (next: PresenceSnapshot) => {
    if (next.seq < snapshot.seq) {
      return
    }

    // Page input from before a sleep or lock is no evidence after it, however the clock counted it.
    if ((snapshot.suspended && !next.suspended) || (snapshot.locked && !next.locked)) {
      lastPageInputAt = null
    }

    snapshot = next
    // A late delivery to a throttled window must not read as fresher than it is.
    snapshotIdle = next.idleSeconds === null ? null : next.idleSeconds + Math.max(0, Date.now() - next.sampledAt) / 1000
    snapshotAt = now()
    evaluate()
  }

  // A held snapshot ages between main's pushes; asking again keeps idle time exact.
  const refresh = () => {
    if (!deps.system) {
      return evaluate()
    }

    deps.system.get().then(
      next => !stopped && adopt(next),
      () => !stopped && evaluate()
    )
  }

  const flush = ({ touchInput = true }: { touchInput?: boolean } = {}) => {
    if (stopped) {
      return
    }

    if (pendingEvaluate !== null) {
      clearTimeout(pendingEvaluate)
      pendingEvaluate = null
    }

    const at = now()

    if (touchInput && !snapshot.locked && !snapshot.suspended && deps.visible() && deps.focused()) {
      lastPageInputAt = at
    }

    if (!deps.system || snapshot.seq >= 0 || touchInput) {
      evaluate(touchInput, at)
    }

    if (deps.system) {
      refresh()
    }
  }

  const hasStaleReportedInput = (at: number): boolean => {
    for (const statement of told.values()) {
      if (statement.active && at - statement.reportedInputAt >= PRESENCE_STALE_INPUT_MS) {
        return true
      }
    }

    return false
  }

  // Passive, capture-phase, and only a timestamp: the report itself is rate-limited above. The two
  // exceptions are input that ends an idle spell and fresh input once the server's reported input
  // timestamp is >= 30s old, which must refresh now rather than waiting for the next tick.
  const onPageInput = () => {
    if (!deps.visible()) {
      return
    }

    const at = now()
    lastPageInputAt = at

    if ((active && !hasStaleReportedInput(at)) || pendingEvaluate !== null) {
      return
    }

    const wait = snapshot.system ? Math.max(PRESENCE_WAKE_MS, wakeAskedAt + PRESENCE_WAKE_GAP_MS - at) : 0

    pendingEvaluate = setTimeout(() => {
      pendingEvaluate = null

      if (!snapshot.system) {
        return evaluate()
      }

      wakeAskedAt = now()
      refresh()
    }, wait)
  }

  const listenerOptions: AddEventListenerOptions = { capture: true, passive: true }

  for (const type of PAGE_INPUT_EVENTS) {
    deps.inputTarget.addEventListener(type, onPageInput, listenerOptions)
  }

  const inputAge = (): PresenceInputAge => {
    const { basis, idleSeconds } = evidence()

    return { basis, idleSeconds }
  }

  const reconnected = (channel?: PresenceChannel) => {
    if (channel) {
      forget(channel)

      return
    }

    for (const key of [...told.keys(), ...confirmed.keys(), ...awayTold, ...retries.keys()]) {
      forget(key)
    }
  }

  const offSystem = deps.system?.onChange(adopt)
  refresh()
  const ticker = setInterval(refresh, PRESENCE_TICK_MS)

  return {
    refresh,
    flush,
    evidence,
    inputAge,
    reconnected,
    stop: () => {
      stopped = true
      clearInterval(ticker)

      if (pendingEvaluate !== null) {
        clearTimeout(pendingEvaluate)
      }

      for (const channel of [...retries.keys()]) {
        clearRetry(channel)
      }

      offSystem?.()

      for (const type of PAGE_INPUT_EVENTS) {
        deps.inputTarget.removeEventListener(type, onPageInput, listenerOptions)
      }
    }
  }
}

const documentVisible = () => document.visibilityState === 'visible'
const documentFocused = () => document.hasFocus()
const windowFocused = () => documentVisible() && documentFocused()

let windowReporter: PresenceReporter | null = null

/** This window's reporter, for the settings readout; null until the gateway boot starts it. */
export function windowPresenceReporter(): PresenceReporter | null {
  return windowReporter
}

/** Re-read what is in view now: for a view change no store or DOM event announces (a router move). */
export function refreshWindowPresence(): void {
  windowReporter?.refresh()
}

/** Synchronously flush presence right before `prompt.submit` leaves the renderer, if a reporter is active. */
export function flushPresenceForSubmit(): void {
  windowReporter?.flush()
}

function boundPresenceKey(): string {
  const states = $sessionStates.get()
  const activeId = $activeSessionId.get() ?? ''
  const activeStored = states[activeId]?.storedSessionId ?? ''
  const tiles = $sessionTiles.get()

  if (tiles.length === 0) {
    return `${activeId}:${activeStored}`
  }

  const tileKey = tiles
    .map(tile =>
      tile.runtimeId ? `${tile.storedSessionId}=${tile.runtimeId}:${states[tile.runtimeId]?.storedSessionId ?? ''}` : ''
    )
    .join('|')

  return `${activeId}:${activeStored}#${tileKey}`
}

function trackViewSessions(current: PresenceView): void {
  if (current.kind === 'session' || (current.kind === 'unroutable' && current.sessionId)) {
    noteDesktopChatSession(current.sessionId)
  } else if (current.kind === 'sessions' && current.trackedSessionIds) {
    for (const id of current.trackedSessionIds) {
      noteDesktopChatSession(id)
    }
  }
}

function livePresenceChannels(): Set<PresenceChannel> {
  const channels = new Set<PresenceChannel>()
  const primary = primaryPresenceChannel()
  const active = $gateway.get()

  if (primary) {
    channels.add(primary)
  }

  if (active) {
    channels.add(active)
  }

  for (const entry of gatewayState().secondaries.values()) {
    channels.add(entry.gateway)
  }

  return channels
}

function createChannelWatcher(
  reporter: PresenceReporter,
  isStopped: () => boolean,
  onCapabilities: (channel: PresenceChannel) => void
) {
  const capUnsubs = new Map<PresenceChannel, () => void>()
  const knownSockets = new WeakMap<PresenceChannel, { identity: object | null | undefined; state: string }>()

  const sync = () => {
    const channels = livePresenceChannels()

    for (const [channel, off] of capUnsubs) {
      if (!channels.has(channel)) {
        off()
        capUnsubs.delete(channel)
      }
    }

    for (const channel of channels) {
      const prev = knownSockets.get(channel)
      const identity = channel.socketIdentity
      const state = channel.connectionState
      const reopened =
        prev !== undefined &&
        state === 'open' &&
        (prev.state !== 'open' || (identity != null && prev.identity !== undefined && prev.identity !== identity))

      if (reopened) {
        reporter.reconnected(channel)
      }

      knownSockets.set(channel, { identity, state })

      if (!capUnsubs.has(channel) && channel.onCapabilitiesChange) {
        capUnsubs.set(
          channel,
          channel.onCapabilitiesChange(() => {
            if (!isStopped()) {
              // Record the already-observed socket state before flushing so a follow-up
              // `$gatewaySocketStates` tick for the same open socket does not reset and resend.
              knownSockets.set(channel, { identity: channel.socketIdentity, state: channel.connectionState })
              onCapabilities(channel)
            }
          })
        )
      }
    }
  }

  const stop = () => {
    for (const off of capUnsubs.values()) {
      off()
    }

    capUnsubs.clear()
  }

  return { stop, sync }
}

/** Start this window's reporter; called once by the hook that owns the gateway connection. */
export function startPresenceReporter(): () => void {
  const reporter = createPresenceReporter({
    // While this window is visible and focused, the user is actively in Hermes Desktop (every
    // visible chat session and the connection-level record can alert; covered sessions are only
    // reported on session-only backends or while unfocused). When unfocused/backgrounded, `can_alert`
    // matches whether Desktop's own turn-done OS notification would fire / host can alert.
    canAlert: (sessionId, options) => {
      if (sessionId !== null) {
        return (!options?.covered && windowFocused()) || turnDoneNotificationWouldFire(sessionId)
      }

      return windowFocused() || turnDoneHostCanAlert()
    },
    focused: documentFocused,
    inputTarget: document,
    primaryChannel: primaryPresenceChannel,
    system: window.hermesDesktop?.presence,
    view: () => {
      const current = presenceView(windowFocused())
      trackViewSessions(current)

      return current
    },
    visible: documentVisible
  })

  let stopped = false
  let baselineTimer: ReturnType<typeof setTimeout> | null = null
  let baselineDeadline = 0

  const clearBaselineTimer = () => {
    if (baselineTimer !== null) {
      clearTimeout(baselineTimer)
      baselineTimer = null
      baselineDeadline = 0
    }
  }

  const scheduleBaselineExpiry = () => {
    if (stopped || windowFocused()) {
      clearBaselineTimer()

      return
    }

    const remaining = nativeNotifyBaselineRemainingMs()

    if (remaining <= 0) {
      clearBaselineTimer()

      return
    }

    const deadline = Date.now() + remaining

    if (baselineTimer !== null && baselineDeadline === deadline) {
      return
    }

    clearBaselineTimer()
    baselineDeadline = deadline
    baselineTimer = setTimeout(() => {
      baselineTimer = null
      baselineDeadline = 0

      if (!stopped) {
        onView()
      }
    }, remaining)
  }

  const watcher = createChannelWatcher(
    reporter,
    () => stopped,
    channel => {
      reporter.reconnected(channel)
      scheduleBaselineExpiry()
      reporter.flush({ touchInput: false })
    }
  )

  const onView = () => {
    watcher.sync()
    scheduleBaselineExpiry()
    reporter.refresh()
  }

  // Main's answer about OS notifications decides can_alert in a background window: ask now, not at
  // the first blur, and read presence again once it is in.
  void readHostNotifySupport()?.then(() => !stopped && onView())
  let lastBoundKey = boundPresenceKey()
  let lastVisibleKey = visibleChatSignature()
  watcher.sync()
  scheduleBaselineExpiry()

  const offs = [
    $activeSessionId.listen(() => {
      // Update the binding snapshot immediately so a runtime rebind of the same stored session
      // still registers as a change when `$sessionStates` later publishes the new runtime's binding.
      lastBoundKey = boundPresenceKey()
      onView()
    }),
    $selectedStoredSessionId.listen(onView),
    $gateway.listen(onView),
    $gatewaySocketStates.listen(onView),
    $primaryGatewayRoute.listen(onView),
    $primaryGatewayGeneration.listen(onView),
    $sessionTiles.listen(() => {
      lastBoundKey = boundPresenceKey()
      lastVisibleKey = visibleChatSignature()
      onView()
    }),
    $focusedStoredSessionId.listen(onView),
    $focusedTreePaneId.listen(onView),
    $routesVersion.listen(onView),
    // Only the active runtime's and open tiles' bindings matter; the map changes with every delta.
    $sessionStates.listen(() => {
      const next = boundPresenceKey()

      if (next !== lastBoundKey) {
        lastBoundKey = next
        onView()
      }
    }),
    // The layout changes with every drag; only chat pane visibility changes matter.
    ...visibleChatStores().map(store =>
      store.listen(() => {
        const next = visibleChatSignature()

        if (next !== lastVisibleKey) {
          lastVisibleKey = next
          onView()
        }
      })
    ),
    $nativeNotifyPrefs.listen(onView),
    $browserNotificationPermission.listen(onView),
    $gatewayState.listen(state => {
      // Every (re)connection starts with an empty presence record on the backend.
      if (state === 'open') {
        reporter.reconnected($gateway.get() ?? undefined)
      }

      onView()
    })
  ]

  // The route on screen decides what is in view. In-app moves arrive through usePresenceRoute (the
  // router pushes history without a hashchange); this covers a hash edited from outside the router.
  window.addEventListener('hashchange', onView)
  window.addEventListener('focus', onView)
  window.addEventListener('blur', onView)
  document.addEventListener('visibilitychange', onView)
  windowReporter = reporter

  return () => {
    stopped = true
    clearBaselineTimer()
    watcher.stop()
    offs.forEach(off => off())
    window.removeEventListener('hashchange', onView)
    window.removeEventListener('focus', onView)
    window.removeEventListener('blur', onView)
    document.removeEventListener('visibilitychange', onView)
    reporter.stop()

    if (windowReporter === reporter) {
      windowReporter = null
    }
  }
}
