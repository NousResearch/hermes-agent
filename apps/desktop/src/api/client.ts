import {
  BROWSER_NATIVE_DIAL,
  type CanonicalClientIdentity,
  type ConnectionState,
  type GatewayClientOptions,
  type GatewayEvent,
  type GatewayEventName,
  GatewayReauthRequiredError,
  GatewayTransportError,
  isRelayGatewayCloseCode,
  jsonRpcErrorReason,
  JsonRpcGatewayClient,
  requestTimedOutText,
  type ServerRequest,
  type ServerRequestHandler,
  type UserDeviceDescriptor
} from '@hermes/shared'
import { atom, map, type MapStore } from 'nanostores'

import type { HermesApiRequest, HermesConnection, HermesLocalFileUploadRequest } from '@/global'
import { desktopClientIdentity, desktopClientIdentitySync } from '@/lib/client-identity'
import { errorKind, gatewayCloseLine } from '@/lib/identity-trace'
import { isBrowserHostedDesktop } from '@/lib/platform'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { deviceDeclaration, registerDeviceDeclarer } from '@/store/user-device'

import {
  CanonicalDesktopProtocol,
  canonicalProfile,
  canonicalPromptParams,
  canonicalSessionKey,
  openGatewaySocket,
  recordCanonicalOwner,
  splitRewindSubmit,
  StalePromptError
} from './canonical-protocol'
import { DialReadiness, GATEWAY_NOT_CONNECTED_MESSAGE, remainingRequestBudget } from './dial-readiness'
import {
  ATTACH_REQUIRED,
  legacyParams,
  mayNameDialedProfile,
  PARENT_ATTACH_REQUIRED,
  refusesParams
} from './method-wire-rules'
import {
  type AttachSnapshotFence,
  type BoundPendingStop,
  isTransientStopFailure,
  PendingStopBuffer,
  stopPin,
  USER_STOP
} from './pending-stops'
import { QuestionSets, reportAnswerReceipt } from './prompt-answers'

// Desktop startup fires a burst of read-only data calls (config, profiles,
// model info/options, cron) the moment the backend passes readiness. On a
// profile-heavy or remote install these can each take tens of seconds — e.g.
// /api/profiles runs list_profiles(), which does a recursive skill-tree walk
// per profile — so the 15s default (DEFAULT_FETCH_TIMEOUT_MS in hardening.ts)
// times out a backend that is alive-but-busy, surfacing as a spurious
// "Timed out connecting to Hermes backend" that hangs the UI (#48504).
//
// Give the boot burst a generous per-call timeout instead of raising the
// global default: interactive/runtime calls and the liveness poll (/api/status)
// keep the short default so a genuinely-dead backend is still detected fast.
export const STARTUP_REQUEST_TIMEOUT_MS = 60_000
const DEFAULT_GATEWAY_REQUEST_TIMEOUT_MS = 30_000
// prompt.submit is effectively fire-and-forget: turn completion is signaled by
// stream / message.complete events, NOT by the RPC return. A long turn (MoA
// presets running references + aggregator in series, deep reasoning, large tool
// chains) can legitimately take minutes to ACK, so bounding the ack by the
// generic 30s default surfaces a false "request timed out" toast while the turn
// is still running and will succeed (issue #55024). Match the backend's
// agent-turn ceiling (agent.gateway_timeout = 1800s) so the ack timeout only
// ever fires when the turn itself would have been abandoned server-side.
export const PROMPT_SUBMIT_REQUEST_TIMEOUT_MS = 1_800_000

export { GATEWAY_NOT_CONNECTED_MESSAGE }

// Canonical shared prompts (`gateway/session_pending_controls.py`) travel as
// `approval.request` / `clarify.request` EVENTS keyed by `prompt_id` and are
// answered through `approval.respond` / `clarify.respond`. The renderer only
// knows server→client REQUESTS (#110521), so each prompt event is delivered to
// the same `onRequest` registry as a request whose `respond` issues the RPC.
const CANONICAL_PROMPT_EVENTS: Record<string, 'approval' | 'clarify'> = {
  'approval.request': 'approval',
  'clarify.request': 'clarify'
}
// Socket states in which a prompt's answer cannot leave this window (dropped, failed, redialing).
const SOCKET_DOWN: ReadonlySet<ConnectionState> = new Set(['closed', 'connecting', 'error'])

// Distinguishes an omitted (launch-profile) route from an explicit `'default'` profile:
// `canonicalSessionKey` folds both into `'default'`, which would collide when the same
// segment id exists in both a named launch profile and the explicit `'default'` profile.
function resumedOwnerKey(sessionId: string, profile: unknown): string {
  return JSON.stringify([typeof profile === 'string' && profile ? profile : '', sessionId])
}

// A caller timeout of 0 (or less) means no deadline, as in the shared channel, which arms no timer
// The onboarding due check can pass 0 while its boot-overlay way out remains available.
function requestDeadline(timeoutMs: number | undefined): number {
  const budget = timeoutMs ?? DEFAULT_GATEWAY_REQUEST_TIMEOUT_MS

  return budget > 0 ? Date.now() + budget : Number.POSITIVE_INFINITY
}

export type GatewaySessionWire = 'canonical' | 'legacy'

/** The window's own socket, or a pooled one for another profile / saved connection. */
export type GatewaySocketRole = 'primary' | 'secondary'

/** The resolved connection a dial is for: where its backend runs. */
export type GatewayDialTarget = Pick<HermesConnection, 'connectionId' | 'deviceTarget' | 'launcher' | 'mode' | 'profile' | 'sharedRemote'>

/** Only a remote connection (URL, SSH, Hermes Cloud) reaches another machine; a plugin-launched
 *  profile backend runs on this one. */
export const reachesOtherMachine = (target: GatewayDialTarget) => target.mode === 'remote' && !target.launcher

// Shared by the primary and pool. Keep ended generations fenced even after a fresh login.
const endedLogins = new Set<string>()
const remoteChats = new Set<HermesGateway>()
let stopWatchingLogouts: (() => void) | undefined

export class HermesGateway extends JsonRpcGatewayClient {
  private loginId = ''

  get signedOut(): boolean {
    return endedLogins.has(this.loginId)
  }

  private canonical = false
  private desktopLocal = false
  /** The resolved connection this gateway dials (the window's, or a secondary's): read at declaration time. */
  private readonly dialTarget: () => GatewayDialTarget | null
  /** Methods this gateway takes no `profile` on, learned from its refusal. */
  private readonly profilelessMethods = new Set<string>()
  // The connection a close line names: a secondary's dial target may hide its resolved descriptor's id.
  private readonly closeLogTarget: () => GatewayDialTarget | null
  // What this socket was dialed for, kept so a later re-target (a dev hot-reload adoption) cannot rename it.
  private dialedLogTarget: GatewayDialTarget | null = null
  private nativeDial = false
  private readonly readiness = new DialReadiness(() => super.connectionState === 'open')
  private readonly protocol = new CanonicalDesktopProtocol()
  private readonly pendingStops = new PendingStopBuffer()
  // The app's transport retry re-sends a Stop's own params object after a reconnect: keyed by it, the
  // retry stays on the run the click captured instead of the one the reconnect found.
  private readonly stopTargets = new WeakMap<object, BoundPendingStop>()
  // The generation each attach on THIS socket found running: the app's transport retry of a Stop
  // sends only to that same run, never to an idle or newer one.
  private readonly runningAtAttach = new Map<string, unknown>()
  // A session's last attached owner, kept across passive redials (null when ambiguous): a redial
  // forgets the routes, and a Stop clicked before the re-attach must still bind under that owner.
  private readonly stopOwners = new Map<string, null | string>()
  private readonly promptHandlers = new Set<ServerRequestHandler>()
  private readonly questionSets = new QuestionSets()
  // A stored ID can exist in several profile islands (for example after import).
  private readonly deliveredPrompts = new Map<string, { sessionId: string; profile: string }>()
  // A local gateway serves all profiles. Explicit chat owners survive a redial;
  // subscriptions and implicit launch-profile guesses belong to one socket only.
  private readonly localOwners = new Map<string, Set<string>>()
  // Tentative routes label frames arriving before the ACK, never outbound calls.
  private readonly attaching = new Set<{ sid: string; profile: string }>()
  private readonly sessionProfiles = new Map<string, Set<string>>()
  private readonly profileAliases = new Map<string, string>()
  private readonly replayProfiles = new Map<string, { sessionId: string; profile: string }>()
  private readonly displayProfiles = new Map<string, string>()
  private readonly eventRoutes = new WeakMap<GatewayEvent, string>()
  private readonly reconciledEpochs = new Set<string>()
  // Frames of an ambiguous (session, epoch) parked until its owner probes settle.
  private readonly parkedFrames = new Map<string, Array<() => void>>()
  private connectionGeneration = 0
  private readonly focusedRuntimeId: () => string | null | undefined

  override onRequest(handler: ServerRequestHandler): () => void {
    this.promptHandlers.add(handler)
    const off = super.onRequest(request => {
      this.questionSets.remember(request)

      return handler(request)
    })

    return () => {
      this.promptHandlers.delete(handler)
      off()
    }
  }

  private deliverCanonicalPrompt(
    event: { type: string; session_id?: string; profile?: string; payload?: unknown },
    replayed: boolean
  ) {
    const kind = CANONICAL_PROMPT_EVENTS[event.type]
    const p = event.payload as Record<string, unknown> | undefined
    const sid = event.session_id

    if (!kind || !p || !sid || typeof p.prompt_id !== 'string') {
      return
    }

    const id = p.prompt_id
    const profile = canonicalProfile(event.profile)
    const generation = this.connectionGeneration

    if (this.deliveredPrompts.has(id)) {
      return
    }

    this.deliveredPrompts.set(id, { sessionId: sid, profile })
    const params = canonicalPromptParams(kind, sid, p)

    let settled = false

    const request: ServerRequest = {
      id,
      method: kind,
      params,
      replayed,
      // False when the socket that raised the prompt is gone (nothing sent): the card stays up, and
      // `answerApproval` / the reconnect snapshot take it from there.
      respond: result => {
        if (settled) {
          return true
        }

        if (generation !== this.connectionGeneration || SOCKET_DOWN.has(super.connectionState)) {
          return false
        }
        settled = true

        // A clarify reply without an answer (skip, Stop, cancel) is the empty answer the
        // authority records as skipped; `clarify.respond` refuses a missing field.
        // A batched schedule card's allow carries the jobs it kept (`include`); without it the
        // gateway saves every job on the card. preparePromptResponse drops it for any other prompt.
        const answer =
          kind === 'clarify'
            ? { answer: typeof result.answer === 'string' ? result.answer : '' }
            : { choice: result.choice, ...(Array.isArray(result.include) ? { include: result.include } : {}) }

        void this.request(`${kind}.respond`, { session_id: sid, profile, request_id: id, ...answer }).catch(() =>
          this.recoverCanonicalPrompt(id, sid, profile, generation)
        )

        return true
      },
      // A card this window declined (a stopped session) is not delivered: the next authoritative
      // snapshot that still lists the prompt shows it again. Only answered prompts stay deduplicated.
      fail: () => {
        if (settled) {
          return true
        }

        settled = true

        if (generation === this.connectionGeneration) {
          this.deliveredPrompts.delete(id)
        }

        return true
      }
    }

    recordCanonicalOwner(request, this.displayProfiles.get(canonicalSessionKey(sid, profile)) ?? profile)

    for (const handler of this.promptHandlers) {
      if (handler(request) !== false) {
        return
      }
    }
  }

  private async recoverCanonicalPrompt(
    id: string,
    sessionId: string,
    profile: string,
    generation: number
  ): Promise<void> {
    if (generation !== this.connectionGeneration || !this.deliveredPrompts.has(id)) {
      return
    }

    this.deliveredPrompts.delete(id)

    // A lost reply may have committed. Reopen a card only if the authority's
    // snapshot still lists it; never resend an approval from a cached event.
    try {
      await this.request('session.resume', { session_id: sessionId, profile })
    } catch {
      // A disconnected socket will reconcile its pending prompts on reattach.
    }
  }

  // A page coming back (a phone's backgrounded tab) may have slept through settles on a socket that survived.
  private readonly onPageVisible = (): void => {
    if (document.visibilityState === 'visible') { void this.resyncPrompts() }
  }

  /** Re-read the open prompts of every session this cache still holds one for: each owner's attach
   *  snapshot replaces them and their cards. A redial and a return to the page run it, after the
   *  socket's replay, for what that replay could not carry (a truncated window, a lost settle). */
  async resyncPrompts(): Promise<void> {
    if (!this.canonical || !this.readiness.ready) { return }

    await Promise.allSettled(this.protocol.promptOwners().map(async owner => {
      if (await this.sessionReplayBarrier(owner.session_id) === false) { return }
      await this.reattach(owner.session_id, owner.profile)
    }))
  }

  /** *routine*: the caller's typed note that this close is expected housekeeping (see `onClientClose`). */
  override close(reason = 'close', { routine = false }: { routine?: boolean } = {}): void {
    // close() forgets the attachments before the shared client closes the socket: keep the sessions
    // this socket served for its close line (`onClientClose`).
    this.closingSessions ??= [...this.attached]
    this.closingRoutine = routine
    remoteChats.delete(this)
    if (typeof document !== 'undefined') { document.removeEventListener('visibilitychange', this.onPageVisible) }
    this.readiness.fail()
    this.connectionGeneration++
    this.deliveredPrompts.clear()
    this.sessionProfiles.clear()
    this.attaching.clear()
    this.profileAliases.clear()
    this.retainReplayOwners()
    this.displayProfiles.clear()
    this.reconciledEpochs.clear()
    this.parkedFrames.clear()
    this.attached.clear()
    this.resumedAs.clear()
    this.pendingStops.clear()
    this.stopOwners.clear()

    try {
      super.close(reason)
    } finally {
      this.closingSessions = null
      this.closingRoutine = false
    }
  }

  private closingSessions: null | string[] = null
  private closingRoutine = false

  /** One desktop.log line per socket this renderer closes itself: the server only logs a bare 1005.
   *  A browser-hosted Desktop (Webapp) keeps no desktop.log. */
  protected override onClientClose(reason: string): void {
    // Logging never breaks a close: no renderer bridge (a non-window host) means no line.
    const logLine = typeof window === 'undefined' ? undefined : window.hermesDesktop?.logLine

    if (!logLine || isBrowserHostedDesktop()) {
      return
    }

    const target = this.dialedLogTarget ?? this.closeLogTarget()
    const saved = target?.connectionId && target.connectionId !== 'local'
    const role = this.role === 'secondary' && saved ? 'saved-connection' : this.role
    const sessions = this.closingSessions ?? [...this.attached]

    // A routine one-off close that served no session is housekeeping, not a disconnect: no line.
    if (this.closingRoutine && sessions.length === 0) {
      return
    }

    try {
      logLine(gatewayCloseLine({ connectionId: target?.connectionId, profile: target?.profile, reason, role, sessions }))
    } catch {
      // A diagnostic line must not turn a close into a throw.
    }
  }

  // An epoch's owner qualifies the shared client's retained replay cursor, not this socket's
  // attachments: it lives exactly as long as that cursor, so a redial replays to the same owner.
  private retainReplayOwners(): void {
    const cursors = this.getSeqWatermarks()

    for (const [epoch, owner] of this.replayProfiles) {
      if (!(owner.sessionId in cursors)) {
        this.replayProfiles.delete(epoch)
      }
    }
  }

  override on<K extends GatewayEventName>(type: K, handler: (event: GatewayEvent<K>) => void): () => void {
    // Named listeners run before wildcard listeners in the shared client.
    // Normalize before either kind sees the prompt, including replay delivery.
    return super.on<K>(type, event => this.deliverNormalized(event, handler as (event: GatewayEvent) => void))
  }

  override onAny(handler: (event: GatewayEvent) => void): () => void {
    return super.onAny(event => this.deliverNormalized(event, handler))
  }

  private deliverNormalized(event: GatewayEvent, handler: (event: GatewayEvent) => void): void {
    const key = JSON.stringify([event.session_id, event.replay_epoch])
    // While an owner probe for this (session, epoch) runs, its frames wait and deliver in order.
    const parked = this.canonical && event.session_id ? this.parkedFrames.get(key) : undefined

    const deliver = () => {
      if (!this.canonical || this.normalizeCanonicalEvent(event)) {
        handler(event)
      }
    }

    if (parked) {
      parked.push(deliver)
    } else if (!this.canonical || this.normalizeCanonicalEvent(event)) {
      handler(event)
    } else {
      // The owner probe this frame just started may establish its route; it is the first frame parked.
      this.parkedFrames.get(key)?.push(deliver)
    }
  }

  private beginAttachment(method: string, params: Record<string, unknown>) {
    const pending = typeof params.session_id === 'string' && ['session.resume', 'session.activate'].includes(method)
      ? { sid: params.session_id, profile: canonicalProfile(params.profile) } : null
    if (pending) { this.attaching.add(pending) }

    return () => { if (pending) { this.attaching.delete(pending) } }
  }

  private confirmLocalOwner(params: Record<string, unknown>, resolved: unknown, snapshot: { session_id?: string }) {
    const sid = snapshot.session_id
    if (!sid || params.profile === undefined || this.dialTarget()?.mode !== 'local') { return }

    // Remember lineage, not subscription. Even before the list loads we have
    // two confirmed names: the requested segment and its logical owner.
    const profile = canonicalProfile(resolved)
    const ids = this.localOwners.get(profile) ?? new Set<string>()
    for (const id of localLineage(sid, profile)) { ids.add(id) }
    if (typeof params.session_id === 'string') { ids.add(params.session_id) }
    this.localOwners.set(profile, ids)
  }

  private frameProfiles(sid: string): Set<string> {
    const profiles = new Set(this.sessionProfiles.get(sid))
    for (const pending of this.attaching) {
      if (pending.sid === sid) { profiles.add(pending.profile) }
    }
    return profiles
  }

  private rememberSessionProfile(sessionId: string, profile: unknown): void {
    const profiles = this.sessionProfiles.get(sessionId) ?? new Set<string>()
    profiles.add(this.resolveSessionProfile(sessionId, profile))
    this.sessionProfiles.set(sessionId, profiles)
  }

  private resolveSessionProfile(sessionId: string, profile: unknown): string {
    return this.profileAliases.get(canonicalSessionKey(sessionId, profile)) ?? canonicalProfile(profile)
  }

  private snapshotRoute(params: Record<string, unknown>, snapshot: any): Record<string, unknown> {
    const sid = snapshot?.session_id

    if (typeof sid !== 'string') {
      return params
    }

    const previous = canonicalProfile(params.profile)
    const replayOwner = this.replayProfiles.get(snapshot.replay_epoch)
    const named = snapshot.info?.profile_name

    const profile =
      typeof named === 'string' && named ? named : replayOwner?.sessionId === sid ? replayOwner.profile : previous

    if (typeof params.profile === 'string' && params.profile) {
      this.profileAliases.set(canonicalSessionKey(sid, previous), profile)
    }

    if (typeof snapshot.info?.profile_id === 'string') {
      this.profileAliases.set(canonicalSessionKey(sid, snapshot.info.profile_id), profile)
    }

    // The implicit route of a named launch profile and its explicit name are
    // one owner. Store retry identities under that stable name across redials.
    return profile === previous ? params : { ...params, profile }
  }

  private normalizeCanonicalEvent(event: GatewayEvent): boolean {
    if (!event.session_id) {
      return true
    }

    const owner = event.replay_epoch ? this.replayProfiles.get(event.replay_epoch) : undefined
    const profiles = this.frameProfiles(event.session_id)

    let profile =
      owner?.sessionId === event.session_id
        ? owner.profile
        : (this.eventRoutes.get(event) ??
          (profiles?.size === 1 ? profiles.values().next().value : profiles?.size ? undefined : 'default'))

    if (profile === undefined) {
      this.reconcileAmbiguousEvent(event.session_id, event.replay_epoch)

      return false
    }

    profile = this.resolveSessionProfile(event.session_id, profile)
    // The renderer already understands an owner profile tag on shared-socket events.
    this.eventRoutes.set(event, profile)
    event.profile = this.displayProfiles.get(canonicalSessionKey(event.session_id, profile)) ?? profile
    recordCanonicalOwner(event, event.profile)
    this.protocol.event({ ...event, profile })
    this.retireSettledRun(event, profile)

    return true
  }

  // The owner reporting the attached run idle revokes the attach's proof that it is still running, so an
  // automatic Stop retry cannot hold a queue after the turn ended. A replay from an older run cannot.
  private retireSettledRun(event: GatewayEvent, profile: string): void {
    const info = event.payload as AttachSnapshotFence | undefined
    const key = canonicalSessionKey(event.session_id, profile)

    if (
      event.type === 'session.info' &&
      info?.running === false &&
      (event.execution_generation ?? info.execution_generation) === this.runningAtAttach.get(key)
    ) {
      this.runningAtAttach.delete(key)
    }
  }

  private reconcileAmbiguousEvent(sessionId: string, epoch?: string): void {
    const key = JSON.stringify([sessionId, epoch])

    if (this.reconciledEpochs.has(key)) {
      return
    }

    this.reconciledEpochs.add(key)
    this.parkedFrames.set(key, [])
    const generation = this.connectionGeneration

    // A new/unknown replay epoch cannot choose between equal stored IDs. One
    // authoritative snapshot per known owner recovers cards and establishes routes.
    const probes = [...this.frameProfiles(sessionId)].map(profile =>
      this.request('session.resume', { session_id: sessionId, profile })
    )

    void Promise.allSettled(probes).then(results => {
      if (generation !== this.connectionGeneration) {
        return
      }

      const parked = this.parkedFrames.get(key) ?? []
      this.parkedFrames.delete(key)

      // No owner answered: a later frame probes again instead of being dropped until reconnect.
      if (!results.some(result => result.status === 'fulfilled')) {
        this.reconciledEpochs.delete(key)

        return
      }

      for (const deliver of parked) {
        deliver()
      }
    })
  }

  protected override isDesktopLocal(): boolean {
    return this.desktopLocal
  }

  protected override clientIdentitySync(): CanonicalClientIdentity {
    return desktopClientIdentitySync()
  }

  protected override clientIdentity(): Promise<CanonicalClientIdentity> {
    return desktopClientIdentity()
  }

  /** Never to This device's own gateway: its tools already run here. Names that machine's agents set Off. */
  protected override userDevice(): null | Promise<null | UserDeviceDescriptor> {
    const target = this.dialTarget()

    return target && reachesOtherMachine(target) ? deviceDeclaration(target.deviceTarget?.connectionId ?? target.connectionId ?? null) : null
  }

  /** Opaque identity of this open dial. Each connect gets its own readiness promise,
   * even when a client, registry id or tunnel URL is reused for another backend. */
  get socketIdentity(): object | null {
    return this.connectionState === 'open' ? this.readiness.promise : null
  }

  /** The session wire this connection negotiated; null until its readiness settles. */
  get sessionWire(): GatewaySessionWire | null {
    return this.readiness.ready ? (this.canonical ? 'canonical' : 'legacy') : null
  }

  // `open` is reported once the wire is known; a socket waiting for readiness is still connecting.
  override get connectionState(): ConnectionState {
    const state = super.connectionState

    return state === 'open' && !this.readiness.ready ? 'connecting' : state
  }

  override onState(handler: (state: ConnectionState) => void): () => void {
    const { deliver, release } = this.readiness.hold(handler)
    const off = super.onState(deliver)

    return () => {
      release()
      off()
    }
  }

  override async connect(wsUrl: string): Promise<void> {
    if (this.connectionState === 'open' || this.connectionState === 'connecting') {
      return this.readiness.promise
    }

    const generation = ++this.connectionGeneration
    this.dialedLogTarget = this.closeLogTarget()
    const params = new URL(wsUrl).searchParams
    this.loginId = params.get('desktop_login') ?? ''
    if (this.loginId) {
      stopWatchingLogouts ??= window.hermesDesktop?.onRemoteLogout?.(id => {
        endedLogins.add(id)
        for (const chat of Array.from(remoteChats).filter(chat => chat.loginId === id)) {
          chat.close('remote sign-in ended')
        }
      })
      if (this.signedOut) {
        throw new GatewayReauthRequiredError('Remote sign-in required')
      }
      remoteChats.add(this)
    }
    const dial = params.get('native_dial')
    this.nativeDial = dial !== null
    // Browser-hosted dials use native_dial=browser for canonical readiness, not local-Desktop authority.
    this.desktopLocal = Boolean(dial) && dial !== BROWSER_NATIVE_DIAL
    this.canonical = this.nativeDial
    this.runningAtAttach.clear()
    this.attached.clear()
    this.resumedAs.clear()
    this.deliveredPrompts.clear()
    this.sessionProfiles.clear()
    this.attaching.clear()
    this.profileAliases.clear()
    this.retainReplayOwners()
    this.displayProfiles.clear()
    this.reconciledEpochs.clear()
    this.parkedFrames.clear()

    const ready = this.readiness.begin(generation, this.nativeDial)

    try {
      // The transport's own rejection names a dial that never opened (#41566); readiness only
      // speaks for a socket that did.
      await super.connect(wsUrl)
      await ready
    } catch (error) {
      this.readiness.failDial(ready, error instanceof Error ? error : new Error(GATEWAY_NOT_CONNECTED_MESSAGE))

      if (generation === this.connectionGeneration) {
        const detail = error instanceof Error ? `: ${errorKind(error)}` : ''
        this.invalidate('Hermes gateway protocol negotiation failed', `protocol negotiation failed${detail}`)
      }

      throw error
    }

    if (typeof document !== 'undefined') { document.addEventListener('visibilitychange', this.onPageVisible) }
    // A redial: the dropped socket may have missed settles, newer requests or a generation change.
    void this.resyncPrompts()
  }

  // Sessions attached over THIS socket. An authority subscription is per
  // transport: when routing moves a session to another socket (a profile split,
  // a redial) the new socket must resume before it may submit or respond.
  private attached = new Set<string>()
  // A resume of a stored transcript segment attaches its logical owner under another id; requests
  // naming the segment go to that owner (the id the subscription is keyed by).
  private resumedAs = new Map<string, string>()

  /** The runtime currently focused on screen, supplied by the renderer's focus owner. */
  protected override replayFirst(): string | undefined {
    return this.focusedRuntimeId() || undefined
  }

  protected override resolveHelloReplayProfile(
    sessionId: string,
    epoch: string | undefined
  ): string | null | undefined {
    // Runs on `resumed_handshake: true` (canonical session authority) before `gateway.ready`
    // listeners flip `this.canonical`. Mirror `routeCanonicalParams`: resolve sibling profiles
    // from `replayProfiles` and omit unknown cursors rather than routing them to the launch profile.
    if (typeof epoch === 'string' && epoch) {
      const owner = this.replayProfiles.get(epoch)

      if (!owner || owner.sessionId !== sessionId) {
        return null
      }

      return owner.profile
    }

    const profiles = this.sessionProfiles.get(sessionId)

    if (profiles?.size) {
      if (profiles.size !== 1) {
        return null
      }

      const profile = profiles.values().next().value!

      return profile === 'default' ? undefined : profile
    }

    return undefined
  }

  // The verbs above, plus every edit fenced by the chat's revision: only an attach on this socket
  // teaches that revision, and only an attached chat has a live owner to edit.
  private attachesSession(method: string, params: Record<string, unknown>): boolean {
    return ATTACH_REQUIRED.has(method) || this.protocol.editsSession(method, params)
  }

  private localChatOwners(method: string, sid: unknown, params: Record<string, unknown>): Set<string> | undefined {
    if (typeof sid !== 'string' || this.dialTarget()?.mode !== 'local') {
      return undefined
    }

    if (!this.attachesSession(method, params) && !PARENT_ATTACH_REQUIRED.has(method) &&
        method !== 'session.resume' && method !== 'session.activate') {
      return undefined
    }
    const owners = new Set<string>()
    for (const [profile, ids] of this.localOwners) {
      if (ids.has(sid) || localLineage(sid, profile).some(id => ids.has(id))) { owners.add(profile) }
    }
    return owners.size ? owners : undefined
  }

  private namesDialedProfile(method: string): boolean {
    return mayNameDialedProfile(method) && !this.profilelessMethods.has(method)
  }

  /** Send *prepared*. When the gateway refuses the profile this client added to a request naming no
   *  chat (a method, or an older gateway, that takes none), send it once more as the caller wrote it. */
  private async sendRouted<T>(
    method: string,
    prepared: Record<string, unknown>,
    requested: Record<string, unknown>,
    deadline: number,
    signal?: AbortSignal
  ): Promise<T> {
    try {
      return await super.request<T>(method, prepared, remainingRequestBudget(deadline, signal), signal)
    } catch (error) {
      const added = prepared.profile !== undefined && requested.profile === undefined
      const chat = requested.session_id ?? requested.parent_session_id

      if (!added || chat !== undefined || !this.dialTarget()?.sharedRemote || !refusesParams(error)) {
        throw error
      }

      const { profile: _added, ...bare } = prepared
      const result = await super.request<T>(method, bare, remainingRequestBudget(deadline, signal), signal)
      this.profilelessMethods.add(method)

      return result
    }
  }

  private routeUnpinnedSession(
    method: string,
    sid: unknown,
    params: Record<string, unknown>
  ): Record<string, unknown> {
    const owners = this.localChatOwners(method, sid, params)
    const attached = this.sessionProfiles.get(String(sid ?? ''))
    const profiles = owners && attached ? new Set([...owners, ...attached]) : owners ?? attached

    if (profiles?.size) {
      if (profiles.size !== 1) {
        throw new Error('Session ID belongs to several profiles; select its owner profile before continuing')
      }

      const profile = profiles.values().next().value!

      if (profile !== 'default' || owners) {
        params = { ...params, profile }
      }
    } else {
      // A shared remote socket is dialed for one profile, but a dashboard/OAuth grant binds it to
      // the launch profile: an unpinned session RPC (a cold or first post-reconnect resume) would
      // miss in the launch store with `not_found`, and one naming no session (`session.active_list`)
      // would list the launch profile's chats (#170968), so name the profile this socket was dialed for.
      const target = this.dialTarget()
      const scope = target?.sharedRemote ? target.profile?.trim() : ''

      if (scope && (typeof sid === 'string' || (scope !== 'default' && this.namesDialedProfile(method)))) {
        params = { ...params, profile: scope }
      }
    }

    return params
  }

  private routeCanonicalParams(method: string, params: Record<string, unknown>): Record<string, unknown> {
    if (method === 'session.events.since' && params.profile === undefined && typeof params.replay_epoch === 'string') {
      const owner = this.replayProfiles.get(params.replay_epoch)

      // The shared client's reconnect cursor predates the new socket's
      // attachments. Never route an unknown old cursor to the launch profile.
      if (!owner || owner.sessionId !== params.session_id) {
        throw new Error('Replay owner unavailable; reopen the session')
      }

      params = { ...params, profile: owner.profile }
    }

    // Prompt callbacks carry session identity, while sibling sessions share the
    // primary socket. Keep the route learned from their successful attachment.
    const sid = this.attachParent(method, params) ?? params.session_id ?? params.parent_session_id

    if (typeof sid === 'string' && params.profile !== undefined) {
      params = { ...params, profile: this.resolveSessionProfile(sid, params.profile) }
    }

    if (params.profile === undefined) {
      params = this.routeUnpinnedSession(method, sid, params)
    }

    return params
  }

  override async request<T>(
    method: string,
    params: Record<string, unknown> = {},
    timeoutMs?: number,
    signal?: AbortSignal
  ): Promise<T> {
    const generation = this.connectionGeneration
    const deadline = requestDeadline(timeoutMs)
    // A person's Stop is fenced to the run it was clicked on when a generation is cached for its route:
    // read here, before a readiness wait or re-attach can advance the cache, so a resend only reaches that run.
    const userStop = method === 'session.interrupt' && USER_STOP in params
    const boundStop = userStop ? this.captureStopTarget(params) : null

    if (method === 'prompt.resume_queue') {
      this.pendingStops.releaseHold(params.session_id, params.profile)
    }

    if (!boundStop) {
      return this.dispatchRequest<T>(method, params, timeoutMs, deadline, generation, signal)
    }

    // A new Stop supersedes one buffered for the same session, so the attach it may trigger sends only it;
    // a retry of a Stop already superseded changes nothing.
    const retry = this.pendingStops.isRetry(boundStop)
    this.pendingStops.begin(boundStop)

    try {
      return await this.dispatchRequest<T>(method, params, timeoutMs, deadline, generation, signal, {
        retry,
        stop: boundStop
      })
    } catch (error) {
      // The owner no longer has the clicked run: session recovery would stop whatever run a resume finds.
      if (this.canonical && jsonRpcErrorReason(error) === 'not_found') {
        throw new Error('The run this Stop was clicked on is no longer available', { cause: error })
      }

      if (isTransientStopFailure(error)) {
        this.pendingStops.remember(boundStop)
      }

      throw error
    }
  }

  private async dispatchRequest<T>(
    method: string,
    params: Record<string, unknown>,
    timeoutMs: number | undefined,
    deadline: number,
    generation: number,
    signal?: AbortSignal,
    bound?: { retry: boolean; stop: BoundPendingStop }
  ): Promise<T> {
    // Once readiness has settled (always, on a native dial) a request sends at once, as on main.
    if (!this.readiness.ready) {
      // The channel's own timeout text, which callers match (`plugins.manage`'s timedOut).
      const seconds = Math.round((timeoutMs ?? DEFAULT_GATEWAY_REQUEST_TIMEOUT_MS) / 1000)
      await this.readiness.wait(
        deadline,
        signal,
        () => new GatewayTransportError('no_reply', requestTimedOutText(seconds, method))
      )
      this.requireConnectionGeneration(generation)
    }

    if (!this.canonical) {
      const reply = await super.request<T>(method, legacyParams(method, params), remainingRequestBudget(deadline, signal), signal)
      reportAnswerReceipt(method, params, reply)

      return reply
    }

    // A bound Stop goes to the owner and run its click captured, not to the route a redial re-learned.
    params = bound?.stop.params ?? params
    const redirected = this.canonicalRedirect<T>(method, params, timeoutMs, deadline, signal)

    if (redirected) {
      return redirected
    }

    // Routing can add a socket-local profile. Only the caller's choice survives redial.
    const requested = params
    params = this.routeCanonicalParams(method, this.questionSets.route(method, params))

    // Attached already (every turn after a chat's first): no await, so the frame leaves in the
    // caller's task instead of behind the render its optimistic UI just scheduled.
    params = this.needsAttach(method, params)
      ? await this.attachForRequest(method, params, deadline, signal)
      : this.attachedParams(method, params)
    this.requireConnectionGeneration(generation)
    // The attach may have identified the named launch profile behind an
    // implicit route. Its revision and generation are cached under that owner.
    params = this.routeCanonicalParams(method, params)

    if (bound) {
      params = this.checkedStopParams(bound.stop, params, bound.retry)
    }

    // Answered locally only once the owner's route is known: a named launch profile's
    // retained rewind is keyed under its name, which a redial forgets until the attach.
    const local = this.protocol.localAnswer(method, params)

    if (local) {
      return local as T
    }

    // The clarify card answers a whole question set as one form: declared, the owner asks the
    // turn's multi-question clarify as ONE request; undeclared, one card per question. An older
    // owner refuses the unknown key, so it rides only where `client.capabilities` advertised it.
    if (method === 'prompt.submit' && this.backendClarifyBatch) {
      params = { ...params, clarify_batch: true }
    }

    let prepared: Record<string, unknown>

    try {
      prepared = this.protocol.prepare(method, params)
    } catch (error) {
      if (!(error instanceof StalePromptError) || typeof params.session_id !== 'string') { throw error }
      const fresh = await this.preparePromptAfterResync(method, params, deadline, signal)
      this.requireConnectionGeneration(generation)

      // The owner no longer holds the prompt: nothing is left to answer, as when another viewer answered first.
      if (!fresh) { return { status: 'already_resolved', prompt_id: params.prompt_id ?? params.request_id } as T }
      prepared = fresh
    }

    return this.sendPrepared<T>(method, params, requested, prepared, generation, deadline, signal)
  }

  /** *requested*: the caller's own params, before routing added a socket-local profile. */
  private async sendPrepared<T>(
    method: string,
    params: Record<string, unknown>,
    requested: Record<string, unknown>,
    prepared: Record<string, unknown>,
    generation: number,
    deadline: number,
    signal?: AbortSignal
  ): Promise<T> {
    const wireMethod = this.protocol.wire(method, prepared)
    const finishAttachment = this.beginAttachment(method, params)

    try {
      let result: T

      try {
        result = await this.sendRouted<T>(wireMethod, prepared, requested, deadline, signal)
      } catch (error) {
        if (!this.protocol.retryableFence(prepared, error)) {
          throw error
        }

        // The refusal carried the owner's current fences: one retry at them, never a loop.
        this.protocol.failure(prepared, error)
        this.requireConnectionGeneration(generation)
        prepared = this.protocol.prepare(method, params)
        result = await super.request<T>(wireMethod, prepared, remainingRequestBudget(deadline, signal), signal)
      }

      this.requireConnectionGeneration(generation)

      if (['session.resume', 'session.create', 'session.activate'].includes(method)) {
        prepared = this.snapshotRoute(prepared, result)
      }

      // A settle follow-up (compress -> resume) inherits the caller's deadline and cancellation.
      const followUp = (m: string, p: Record<string, unknown>) => {
        this.requireConnectionGeneration(generation)

        return this.request(m, p, remainingRequestBudget(deadline, signal), signal)
      }

      const settled = (await this.protocol.settle(
        method,
        prepared,
        this.protocol.result(method, prepared, result),
        followUp
      )) as T

      this.requireConnectionGeneration(generation)

      // Live cards and restored approvals share this path, even after the card has closed.
      reportAnswerReceipt(method, prepared, settled)

      if (method === 'session.resume') {
        this.rememberResumedOwner(params, prepared.profile, settled as { session_id?: unknown })
      }

      if (method === 'session.resume' || method === 'session.create' || method === 'session.activate') {
        this.confirmLocalOwner(requested, prepared.profile, settled as { session_id?: string })
        this.adoptAttachedSnapshot(
          settled as { session_id?: string; prompts?: Array<Record<string, unknown>> },
          prepared.profile
        )
      }

      return settled
    } catch (error) {
      this.protocol.failure(prepared, error)
      throw error
    } finally {
      finishAttachment()
    }
  }

  // A canonical connection binds at once; a dial whose wire is still unknown binds too, from the
  // generation the previous canonical socket cached (a legacy peer gets `execution_generation` stripped).
  // `key` is the click's own params object, which the app's transport retry re-sends.
  private captureStopTarget(params: Record<string, unknown>, key: object = params): BoundPendingStop | null {
    const pin = stopPin(params)

    if (pin) {
      const pinned = this.stopTargets.get(pin)

      // Pinned on another client before the route lookup: that client owns the clicked run, not this one.
      if (!pinned) {
        throw new Error('The Stop owner changed while routing; press Stop again')
      }

      return pinned
    }

    const captured = this.stopTargets.get(key)

    if (captured) {
      return captured
    }

    if ((!this.canonical && this.readiness.ready) || typeof params.session_id !== 'string' || !params.session_id) {
      return null
    }

    const sessionId = params.session_id
    const routed = this.stopRoute(sessionId, params)
    const profile = canonicalProfile(routed.profile)
    const executionGeneration = this.protocol.executionGeneration(sessionId, profile)

    if (typeof executionGeneration !== 'number') {
      // An unbound click supersedes a buffered Stop of its own owner only.
      this.pendingStops.forgetSession(sessionId, profile)

      return null
    }

    const stop = {
      sessionId,
      profile,
      executionGeneration,
      params: { ...routed, execution_generation: executionGeneration },
      requestedProfile: canonicalProfile(params.profile)
    }

    this.pendingStops.trackHold(stop)
    this.stopTargets.set(key, stop)

    return stop
  }

  // A redial forgets the session routes until an attach re-learns them; the owner the last attach
  // found still names the run the person saw. An ambiguous one is refused like any ambiguous route.
  private stopRoute(sessionId: string, params: Record<string, unknown>): Record<string, unknown> {
    const routed = this.routeCanonicalParams('session.interrupt', params)
    const owner = routed.profile === undefined ? this.stopOwners.get(sessionId) : undefined

    if (owner === null) {
      throw new Error('Session ID belongs to several profiles; select its owner profile before continuing')
    }

    return owner && owner !== 'default' ? { ...routed, profile: owner } : routed
  }

  /**
   * Binds a person's Stop on THIS client (the session's known owner) before a route lookup awaits, so a
   * snapshot arriving meanwhile cannot move it to a newer run. The pin survives the routing layers'
   * spreads and is refused by any other client (store/gateway-shared-route.ts).
   */
  pinRoutedStop(params: Record<string, unknown>, profile?: string): Record<string, unknown> {
    const routed = profile === undefined ? params : { ...params, profile }
    const pin = stopPin(params) ?? params

    return this.captureStopTarget(routed, pin) ? { ...routed, [USER_STOP]: pin } : routed
  }

  // After the attach: the Stop must still name its captured owner, and an automatic retry needs that
  // attach to have found the clicked run still running, with no newer run or idle report since. Its params
  // are read now, since a queue Resume during the attach or the route lookup releases the hold.
  private checkedStopParams(
    stop: BoundPendingStop,
    routed: Record<string, unknown>,
    retry: boolean
  ): Record<string, unknown> {
    const key = canonicalSessionKey(stop.sessionId, stop.profile)
    const sessionId = routed.session_id
    const resumedOwner =
      this.resumedAs.get(resumedOwnerKey(stop.sessionId, stop.params.profile)) ??
      this.resumedAs.get(resumedOwnerKey(stop.sessionId, routed.profile))
    if (
      canonicalProfile(routed.profile) !== stop.profile ||
      (sessionId !== stop.sessionId && sessionId !== resumedOwner)
    ) {
      throw new Error('The Stop target changed during the reconnect; press Stop again')
    }

    if (
      retry &&
      (this.runningAtAttach.get(key) !== stop.executionGeneration ||
        this.protocol.executionGeneration(stop.sessionId, stop.profile) !== stop.executionGeneration)
    ) {
      throw new Error('The run this Stop was clicked on is no longer running')
    }

    return { ...this.pendingStops.paramsForSend(stop), session_id: sessionId }
  }

  private deliverPendingStop(sessionId: string, profile: unknown, snapshot: AttachSnapshotFence): void {
    const stop = this.pendingStops.claimForSnapshot(sessionId, profile, snapshot)

    if (!stop) {
      return
    }

    const target = `session ${stop.sessionId} generation ${stop.executionGeneration}`
    const timeoutMs = DEFAULT_GATEWAY_REQUEST_TIMEOUT_MS

    // The session is attached already (adoptAttachedSnapshot), so the frame leaves in this task.
    // The user was told this Stop failed; its resend is logged so a turn that stops later is explained.
    void this.dispatchRequest(
      'session.interrupt',
      stop.params,
      timeoutMs,
      requestDeadline(timeoutMs),
      this.connectionGeneration,
      undefined,
      { retry: false, stop }
    )
      .then(() => {
        console.warn(`[gateway] resent a Stop that failed before the reconnect (${target}): accepted`)
        this.pendingStops.finishDelivery(stop)
      })
      .catch(error => {
        console.warn(`[gateway] resent a Stop that failed before the reconnect (${target}): failed`, error)
        this.pendingStops.finishDelivery(stop, error)
      })
  }

  // Requests the canonical wire answers as other requests: a truncating submit (edit / regenerate /
  // restore) is the owner's rewind, then the submit; a clarify lock is the prompt owner's respond.
  private canonicalRedirect<T>(
    method: string,
    params: Record<string, unknown>,
    timeoutMs: number | undefined,
    deadline: number,
    signal?: AbortSignal
  ): Promise<T> | null {
    const rewind = method === 'prompt.submit' ? splitRewindSubmit(params) : null

    if (rewind) {
      return (async () => {
        if (rewind.rewind) {
          await this.request('session.rewind', rewind.rewind, remainingRequestBudget(deadline, signal), signal)
        }

        return this.request<T>('prompt.submit', rewind.submit, remainingRequestBudget(deadline, signal), signal)
      })()
    }

    if (method !== 'clarify.lock') {
      return null
    }

    const id = String(params.request_id ?? '')

    // A question set (`srq-…`) locks on the generic wire, once its chat is attached (`questionSets`).
    if (id.startsWith('srq-')) {
      return null
    }

    // A redial wipes the delivered-prompt record while the card stays up; the protocol's prompt cache
    // outlives it (only a `.settled` frame drops an entry). Answer through it: `clarify.respond`'s attach
    // re-resumes the session on this socket, so the authority's snapshot re-fences the prompt. The generic
    // `clarify.lock` would only answer `expired`, clearing the card as if the answer had landed. A
    // question's owner is immutable even when a second profile attaches an equal stored session ID.
    const promptOwner = this.deliveredPrompts.get(id) ?? this.protocol.promptOwner(id, params.profile)

    if (!promptOwner) {
      throw new Error('Clarify prompt owner unavailable; reopen the session before answering')
    }

    const answer = typeof params.answer === 'string' ? params.answer : ''

    return this.request<T>(
      'clarify.respond',
      { session_id: promptOwner.sessionId, profile: promptOwner.profile, request_id: id, answer },
      timeoutMs,
      signal
    )
  }

  // A card can outlive this socket's prompt cache: a page asleep (a phone's backgrounded tab) misses the
  // settle, a newer request or the turn's generation change, and every answer was refused until a
  // reload. Re-read the owner's open prompts once. The same prompt still open at the snapshot's
  // generation takes the user's answer. Null only when the owner's complete prompt list leaves it out:
  // a snapshot with no list, or one still listing a prompt this cache cannot answer, proves no settle,
  // so the stale refusal stands (no send) and the snapshot has refreshed the cards for a fresh answer.
  private async preparePromptAfterResync(method: string, params: Record<string, unknown>, deadline: number, signal?: AbortSignal): Promise<Record<string, unknown> | null> {
    const snapshot = await this.reattach(String(params.session_id), params.profile, remainingRequestBudget(deadline, signal), signal) as { prompts?: unknown } | undefined

    try {
      return this.protocol.prepare(method, params)
    } catch (error) {
      if (!(error instanceof StalePromptError)) { throw error }
      const id = params.prompt_id ?? params.request_id
      const listed = Array.isArray(snapshot?.prompts) ? snapshot.prompts as Array<Record<string, unknown> | null> : null

      if (listed && !listed.some(prompt => prompt?.prompt_id === id)) { return null }
      throw error
    }
  }

  // A resume on this socket without the transcript: the attach, and the owner's word on the session's open prompts.
  private reattach(sessionId: string, profile: unknown, timeoutMs?: number, signal?: AbortSignal): Promise<unknown> {
    return this.request('session.resume', {
      session_id: sessionId, defer_history: true, omit_messages: true,
      ...(profile ? { profile } : {})
    }, timeoutMs, signal)
  }

  private requireConnectionGeneration(generation: number): void {
    if (generation !== this.connectionGeneration) {
      throw new GatewayTransportError('connection_changed', 'Hermes gateway connection changed; reopen the session')
    }
  }

  private rememberResumedOwner(
    params: Record<string, unknown>,
    resolvedProfile: unknown,
    settled: { session_id?: unknown }
  ): void {
    const requested = params.session_id
    const owner = settled.session_id

    if (typeof requested !== 'string' || typeof owner !== 'string' || !owner || owner === requested) {
      return
    }

    const requestedKey = resumedOwnerKey(requested, params.profile)
    this.resumedAs.set(requestedKey, owner)

    if (typeof resolvedProfile === 'string' && resolvedProfile) {
      const resolvedKey = resumedOwnerKey(requested, resolvedProfile)
      const explicitRequest = typeof params.profile === 'string' && params.profile !== ''

      // Never let an implicit (no-profile) resume overwrite a mapping learned for an explicit profile.
      if (resolvedKey !== requestedKey && (explicitRequest || !this.resumedAs.has(resolvedKey))) {
        this.resumedAs.set(resolvedKey, owner)
      }
    }
  }

  private isAttached(sessionId: string, profile: unknown): boolean {
    const key = resumedOwnerKey(sessionId, profile)

    return this.attached.has(key) || this.resumedAs.has(key)
  }

  // The gateway stops counting this socket as watching an archived chat: using it again has to resume it first.
  private forgetAttachment(sessionId: string, profile: unknown): void {
    this.attached.delete(resumedOwnerKey(sessionId, profile))

    if (canonicalProfile(profile) === 'default') {
      this.attached.delete(resumedOwnerKey(sessionId, undefined))
    }

    for (const [segment, owner] of this.resumedAs) {
      if (owner === sessionId) { this.resumedAs.delete(segment) }
    }
  }

  // Resume the session (and, for branch-like methods, its parent) on THIS socket before a
  // method that needs an authority subscription here. Returns the params to send: a session
  // named by a transcript segment is addressed by the owner id its resume returned.
  private attachParentKey(
    method: string,
    params: Record<string, unknown>
  ): 'parent_session_id' | 'session_id' | 'session_key' | null {
    if (!PARENT_ATTACH_REQUIRED.has(method)) {
      return null
    }

    for (const key of ['parent_session_id', 'session_id', 'session_key'] as const) {
      if (typeof params[key] === 'string' && params[key]) {
        return key
      }
    }

    return null
  }

  private attachParent(method: string, params: Record<string, unknown>): string | null {
    const key = this.attachParentKey(method, params)

    return key ? (params[key] as string) : null
  }

  private needsAttach(method: string, params: Record<string, unknown>): boolean {
    const sid = typeof params.session_id === 'string' ? params.session_id : null
    const parent = this.attachParent(method, params)

    return Boolean(
      (sid && this.attachesSession(method, params) && !this.isAttached(sid, params.profile)) ||
        (parent && !this.isAttached(parent, params.profile))
    )
  }

  // A session named by a transcript segment is addressed by the owner id its resume returned.
  private attachedParams(method: string, params: Record<string, unknown>): Record<string, unknown> {
    let next = params
    const sid = typeof params.session_id === 'string' ? params.session_id : null

    if (sid && this.attachesSession(method, params)) {
      const owner = this.resumedAs.get(resumedOwnerKey(sid, params.profile))

      if (owner) {
        next = { ...next, session_id: owner }
      }
    }

    const parentKey = this.attachParentKey(method, next)

    if (parentKey) {
      const parent = next[parentKey] as string
      const owner = this.resumedAs.get(resumedOwnerKey(parent, params.profile))

      if (owner) {
        next = { ...next, [parentKey]: owner }
      }
    }

    return next
  }

  private async attachForRequest(
    method: string,
    params: Record<string, unknown>,
    deadline: number,
    signal?: AbortSignal
  ): Promise<Record<string, unknown>> {
    const sid = typeof params.session_id === 'string' ? params.session_id : null

    const resume = (sessionId: string) =>
      this.reattach(sessionId, params.profile, remainingRequestBudget(deadline, signal), signal)

    if (sid && this.attachesSession(method, params) && !this.isAttached(sid, params.profile)) {
      await resume(sid)
    }

    const parent = this.attachParent(method, params)

    if (typeof parent === 'string' && parent && !this.isAttached(parent, params.profile)) {
      await resume(parent)
    }

    return this.attachedParams(method, params)
  }

  private adoptAttachedSnapshot(
    settled: AttachSnapshotFence & {
      session_id?: string
      last_sequence?: unknown
      replay_epoch?: string
      info?: { profile_name?: string }
      prompts?: Array<Record<string, unknown>>
    },
    profile?: unknown
  ): void {
    // Prompts still open on the authority re-deliver like `open_requests` after a reconnect.
    const sid = settled.session_id

    if (sid) {
      this.attached.add(resumedOwnerKey(sid, profile))

      if (profile === undefined) {
        this.attached.add(resumedOwnerKey(sid, 'default'))
      }
      this.rememberSessionProfile(sid, profile)
      this.runningAtAttach.set(
        canonicalSessionKey(sid, profile),
        settled.running === true ? settled.execution_generation : undefined
      )
      this.stopOwners.set(sid, this.sessionProfiles.get(sid)?.size === 1 ? canonicalProfile(profile) : null)

      if (settled.info?.profile_name) {
        this.displayProfiles.set(canonicalSessionKey(sid, profile), settled.info.profile_name)
      }

      if (typeof settled.replay_epoch === 'string') {
        this.replayProfiles.set(settled.replay_epoch, { sessionId: sid, profile: canonicalProfile(profile) })
        this.seedReplayCursor(sid, settled.replay_epoch, settled.last_sequence)
      }

      this.deliverPendingStop(sid, profile, settled)

      // A cached prompt the snapshot no longer lists settled while this socket was not watching: its
      // card comes down as on the owner's own settle frame, routed by the snapshot's epoch.
      const retired = Array.isArray(settled.prompts) ? this.protocol.retireUnlistedPrompts(sid, profile, settled.prompts) : []

      for (const prompt of retired) {
        this.dispatchEvent({
          type: `${prompt.kind}.settled` as 'approval.settled' | 'clarify.settled',
          session_id: sid,
          ...(typeof settled.replay_epoch === 'string' ? { replay_epoch: settled.replay_epoch } : {}),
          payload: { prompt_id: String(prompt.prompt_id), execution_generation: prompt.execution_generation as number | undefined }
        })
      }
    }

    for (const prompt of settled.prompts ?? []) {
      this.deliverCanonicalPrompt(
        { type: `${prompt.kind}.request`, session_id: sid, profile: canonicalProfile(profile), payload: prompt },
        true
      )
    }
  }

  /** Which of the window's sockets this is, for its close line: `secondary` sockets of a saved
   *  connection other than this device's log as `saved-connection`. */
  private readonly role: GatewaySocketRole

  constructor({
    dialTarget = () => null,
    closeLogTarget = dialTarget,
    focusedRuntimeId = () => null,
    role = 'primary',
    ...options
  }: Pick<GatewayClientOptions, 'workingSessionCount'> & {
    closeLogTarget?: () => GatewayDialTarget | null
    dialTarget?: () => GatewayDialTarget | null
    focusedRuntimeId?: () => string | null | undefined
    role?: GatewaySocketRole
  } = {}) {
    super({
      ...options,
      replySurface: 'desktop',
      closedErrorMessage: 'Hermes gateway connection closed',
      connectErrorMessage: 'Could not connect to Hermes gateway',
      createRequestId: nextId => nextId,
      notConnectedErrorMessage: GATEWAY_NOT_CONNECTED_MESSAGE,
      // The channel already answered -32603; surface the crash in devtools like the dial-failure sink.
      onRequestHandlerError: (error, request) =>
        console.error(`[gateway] server request handler crashed for ${request.method} (${request.id}):`, error),
      onSocketClose: event => {
        if (isRelayGatewayCloseCode(event.code)) {
          console.warn(
            `[gateway] relay closed socket (code=${event.code}${event.reason ? `, reason=${event.reason}` : ''})`
          )
        }

        return false
      },
      onUncorrelatedError: error =>
        console.error(`[gateway] error frame with no request id (code ${error.code ?? 'none'}): ${error.message}`),
      // The channel already answered -32601; note the missing registry in devtools.
      onUnhandledRequest: request =>
        console.warn(`[gateway] Hermes Desktop has no server-request registry for ${request.method} (${request.id})`),
      requestTimeoutMs: DEFAULT_GATEWAY_REQUEST_TIMEOUT_MS,
      socketFactory: openGatewaySocket
    })
    // The wire follows the peer's explicit advertisement, read before any subscriber runs; a
    // native dial is canonical by provenance.
    super.on('gateway.ready', event =>
      this.readiness.adoptReady(this.connectionGeneration, () => {
        this.canonical = event.payload?.session_authority === true
      })
    )
    super.onState(state => {
      const close = state === 'closed' ? this.lastSocketClose : null
      const detail =
        close && isRelayGatewayCloseCode(close.code)
          ? close.reason
            ? `code ${close.code}: ${close.reason}`
            : `code ${close.code}`
          : undefined

      if (state === 'closed') {
        remoteChats.delete(this)
      }
      this.readiness.trackTransport(state, detail)
    })
    this.dialTarget = dialTarget
    this.closeLogTarget = closeLogTarget
    this.role = role
    this.focusedRuntimeId = focusedRuntimeId
    registerDeviceDeclarer(this)
    this.onEvent(event => {
      this.questionSets.settle(event)

      if (!this.canonical) {
        return
      }

      if (event.type in CANONICAL_PROMPT_EVENTS) {
        this.deliverCanonicalPrompt({ ...event, profile: this.eventRoutes.get(event) }, false)
      } else if (event.type.endsWith('.settled')) {
        const id = (event.payload as { prompt_id?: unknown } | undefined)?.prompt_id

        if (typeof id === 'string') {
          this.deliveredPrompts.delete(id)
        }
      } else if ((event.type as string) === 'session.updated' && event.session_id &&
          (event.payload as { archived?: unknown } | undefined)?.archived === true) {
        this.forgetAttachment(event.session_id, this.eventRoutes.get(event))
      }
    })
  }
}

// Profile that profile-scoped REST settings (config/env/skills/tools/model/…)
// should target. Mirrors $activeGatewayProfile, pushed in from the store via
// setApiRequestProfile so this module needs no store import (avoids a cycle).
// Electron main consumes request.profile as request scope. Local calls whose
// REST handlers accept profile reuse the primary dashboard via ?profile=;
// unscoped handlers retain a profile backend. Remote overrides still route to
// their owning backend. Null → primary, so single-profile users are unaffected.
interface ApiRequestScope {
  profile: string | null
  connectionId: string | null
}

// This is the request authority, not a second copy in a presentation store.
export const $apiRequestScope: MapStore<ApiRequestScope> = map<ApiRequestScope>({ profile: null, connectionId: null })

export function setApiRequestProfile(profile: null | string): void {
  $apiRequestScope.setKey('profile', profile || null)
}

// An explicit scope (string or object, not `undefined`/`null`) is a user
// pointing a scope selector (Settings "Applies to", Capabilities, Messaging)
// at another profile — a visible action whose cold dial may take the pool's
// reserved foreground slot (#111651). The ambient path and the deliberate
// `null` → primary path stay untagged (main's background default) so
// hydration cannot consume that slot. The tag rides on the scope helper itself
// so no api/ helper can carry a scope without it.
export function profileScoped(profile?: null | string): { priority?: 'foreground'; profile?: string } {
  const selected = profile === undefined ? $apiRequestScope.get().profile : profile

  return {
    ...(selected ? { profile: selected } : {}),
    ...(profile == null ? {} : { priority: 'foreground' as const })
  }
}

/** A session's OWNER as a request scope: a profile belongs to ONE gateway, so
 *  a Bot on another connection is (its connection, its profile) — never the
 *  active connection with the Bot's profile name. Missing halves fall back to
 *  the ambient scope; an explicit connection — `'local'` included — overrides
 *  the ambient tag `hermesApi` spreads underneath (as capabilityScoped does). */
export interface OwnerScope {
  /** Carry a Capabilities scope's auth-host pin through a freeze (see freezeCapabilityScope). */
  authHost?: true
  connectionId?: null | string
  profile?: null | string
}

export function ownerScoped(owner?: OwnerScope): { connectionId?: string; priority?: 'foreground'; profile?: string } {
  return {
    ...profileScoped(owner?.profile || undefined),
    ...(owner?.connectionId ? { connectionId: owner.connectionId } : {})
  }
}

/** An owner resolved ONCE for one operation (a recording, a voice conversation).
 *  `null` halves mean "untagged": the primary profile / the connection an
 *  untagged request lands on. They are never re-read from the ambient scope
 *  later, so a gateway/profile switch mid-operation cannot move its tail
 *  (release, transcription) to another backend. */
export interface ResolvedOwner {
  connectionId: null | string
  profile: null | string
}

/** Fill an owner's missing halves from the ambient scope, now. */
export function resolveOwnerNow(owner?: OwnerScope): ResolvedOwner {
  const ambient = $apiRequestScope.get()

  return {
    connectionId: owner?.connectionId || ambient.connectionId || null,
    profile: owner?.profile || ambient.profile || null
  }
}

/** `hermesApi` for a resolved owner: its tags are sent verbatim, with no
 *  ambient connection spread underneath. An untagged half stays untagged. A
 *  named profile is always explicit here, so it carries the foreground
 *  priority `profileScoped` gives explicit profiles (voice is user-driven). */
const inFlightGetsByTransport = new WeakMap<object, Map<string, Promise<unknown>>>()

/** Hermes Cloud machines whose socket is open now, as the gateway store reports them: one that is
 *  answering is not woken by a request. */
const answeringCloudMachines = new Set<string>()

/** The store's report of a registry connection's socket opening (true) or dropping (false). */
export function setConnectionAnswering(connectionId: null | string, answering: boolean): void {
  if (!connectionId) {
    return
  }

  if (answering) {
    answeringCloudMachines.add(connectionId)
  } else {
    answeringCloudMachines.delete(connectionId)
  }
}

/**
 * The one place a renderer REST call is decided to be the user's or automatic, for a Hermes Cloud
 * machine (INTENT: user requests wake, background never does). It is the user's under the browser's
 * own user activation (a click or key press just now) or while that machine's socket is open (it
 * is answering, so nothing wakes); anything else — a hydrate after a gateway restart or reconnect,
 * a refresh, a poll — goes as background contact (`passive`), which the relay and Electron main
 * refuse for a machine that is not confirmed awake instead of waking it.
 */
function backgroundUnlessUser(request: HermesApiRequest): HermesApiRequest {
  const connectionId = request.connectionId ?? ''

  if (
    request.passive ||
    navigator.userActivation?.isActive !== false ||
    answeringCloudMachines.has(connectionId) ||
    !$connectionsRegistry.get()?.connections.some(row => row.id === connectionId && row.cloudMachineId)
  ) {
    return request
  }

  return { ...request, passive: true }
}

function callApiCoalesced<T>(request: HermesApiRequest, { fresh = false }: { fresh?: boolean } = {}): Promise<T> {
  const resolved = backgroundUnlessUser(request)
  const transport = window.hermesDesktop.api
  const method = (resolved.method ?? 'GET').toUpperCase()

  // A transfer poll must not share an unpinned request for the same mutable connection ID.
  if (
    method !== 'GET' ||
    resolved.body !== undefined ||
    resolved.upload !== undefined ||
    resolved.expectedTransferUrl !== undefined
  ) {
    return transport<T>(resolved)
  }

  let inFlight = inFlightGetsByTransport.get(transport)

  if (!inFlight) {
    inFlight = new Map()
    inFlightGetsByTransport.set(transport, inFlight)
  }

  const key = `${resolved.connectionId ?? ''}\0${resolved.profile ?? ''}\0${resolved.passive ? '1' : '0'}\0${resolved.priority ?? ''}\0${resolved.path}`
  const existing = fresh ? undefined : inFlight.get(key)

  if (existing) {
    return existing as Promise<T>
  }

  const pending = Promise.resolve(transport<T>(resolved)).finally(() => {
    if (inFlight.get(key) === pending) {
      inFlight.delete(key)
    }
  })

  inFlight.set(key, pending)

  return pending
}

export function hermesApiAs<T>(owner: ResolvedOwner, request: HermesApiRequest): Promise<T> {
  return callApiCoalesced<T>({
    ...(owner.connectionId ? { connectionId: owner.connectionId } : {}),
    ...(owner.profile ? { priority: 'foreground' as const, profile: owner.profile } : {}),
    ...request
  })
}

/** Profile that profile-scoped REST/WS calls should target (null → primary).
 *  Read-only twin of setApiRequestProfile for modules (e.g. voice playback)
 *  that build their own connection URLs and must stay on the same backend. */
export function getApiRequestProfile(): null | string {
  return $apiRequestScope.get().profile
}

// Registry connection serving the active gateway (null → the local pool).
// Pushed from store/gateway's setActive — the single seam BOTH
// ensureGatewayProfile and ensureGatewayAgent funnel through — so WS calls
// that dial their own backend (pluginSocket) resolve it through the SAME
// source of truth those paths maintain for $connection. That makes the plugin
// socket follow registry-agent activations too, not just profile switches.
// Same no-store-import contract as profile scope (avoids a cycle).

export function setApiRequestConnection(connectionId: null | string): void {
  $apiRequestScope.setKey('connectionId', connectionId || null)
}

// Registry connection scope for a REST request. A registered remote gateway
// owns its own state.db — cron jobs and their run sessions live THERE — so
// requests for gateway-owned data must carry the connection id for the main
// process to route them to that host (hermes:api's registry branch). Null
// resolves to no tag, keeping single-source users byte-identical; explicit
// 'local' must remain tagged when the legacy primary points elsewhere.
export function connectionScoped(): { connectionId?: string } {
  const connectionId: string | null = $apiRequestScope.get().connectionId

  return connectionId ? { connectionId } : {}
}

// Whether the window's primary connection is the local pool. Pushed from
// store/session's setConnection (same no-store-import contract as profile scope)
// so api/ helpers can name the backend an UNTAGGED request lands on without
// importing the heavy session store — which would close a module cycle
// through @/hermes.
let _apiLocalMode = false

/** Reactive twin of the local-mode flag, for caches keyed by the serving connection. */
export const $apiRequestLocalMode = atom(false)

export function setApiRequestLocalMode(local: boolean): void {
  _apiLocalMode = local
  $apiRequestLocalMode.set(local)
}

/** The connection an ambient (untagged) request is served by: the registry
 *  tag when one is active, else `'local'` for the local pool. Identity only —
 *  never send this as a request pin (an explicit `'local'` bypasses Electron's
 *  legacy per-profile remote overrides). */
export function ambientOwnerConnectionId(): string | undefined {
  return $apiRequestScope.get().connectionId ?? (_apiLocalMode ? 'local' : undefined)
}

/** Send a REST request to the renderer's active registry source. Request-level
 *  routing may override the active source for an explicitly-owned resource.
 *
 *  Helpers under `api/` go through here rather than calling the preload bridge
 *  directly, so the connection tag cannot be forgotten on a new one.
 *  capabilityScoped() now emits an explicit `connectionId` for EVERY object
 *  pin — `'local'` included — so a pin always overrides the ambient tag spread
 *  underneath it. (It used to omit the key for 'local', which made the pin
 *  unable to beat the ambient tag; helpers then had to bypass this wrapper.) */
export function hermesApi<T>(request: HermesApiRequest): Promise<T> {
  return callApiCoalesced<T>({ ...connectionScoped(), ...request })
}

/** `hermesApi` for a chat image or clip that Electron main reads from this machine and uploads.
 *  Null when this shell cannot: the caller sends the bytes itself. */
export async function uploadLocalFile<T>(request: HermesLocalFileUploadRequest): Promise<null | T> {
  const upload = window.hermesDesktop?.uploadLocalFile

  if (!upload) {
    return null
  }

  const { connectionId, passive, profile } = backgroundUnlessUser({ ...connectionScoped(), ...request })

  try {
    return await upload<T>({ ...request, connectionId, passive, profile })
  } catch (error) {
    // A new page can run on the main process from before an update.
    if (error instanceof Error && error.message.includes("No handler registered for 'hermes:uploadLocalFile'")) {
      return null
    }

    throw error
  }
}

/** `hermesApi` for a read that must reflect a mutation just made: never joins a GET already in
 *  flight (it may predate the write), while later identical GETs join this one. */
export function hermesApiFresh<T>(request: HermesApiRequest): Promise<T> {
  return callApiCoalesced<T>({ ...connectionScoped(), ...request }, { fresh: true })
}

// ── Capability scope: (connection, profile) routing for the Capabilities
// surface (skills / toolsets / MCP / hub / env / toolset config) ────────────
//
// A profile is not a machine-global name — it belongs to ONE gateway. The
// Capabilities surface can be pointed at any (connection, profile) pair
// (CapabilitiesView's scope selector, Bot Mode's fixedProfile/fixedConnection), so
// its REST helpers accept either the legacy string form or an explicit scope
// object:
//
//   - `undefined` / string → the legacy profile path, PLUS the active registry
//     connection tag (connectionScoped, same contract the cron helpers adopted
//     in #87882). Without the tag, a window activated onto a registered remote
//     gateway read the LOCAL pool's skills/tools/MCP — the wrong machine.
//   - `{ connectionId, profile }` → explicit pin. A non-empty connection id —
//     `'local'` INCLUDED — is sent through so Electron's registry resolver
//     owns the routing. Dropping the `'local'` pin (the pre-#91564 behavior,
//     when an absent id always meant the local pool) silently re-routes a
//     "This device" pick to the registry PRIMARY once that primary is a
//     remote/cloud/ssh gateway: the v1 fallback route treats a remote registry
//     primary as global-remote, so the explicit pin is the ONLY way back to
//     this machine (see apiRequestRegistryConnectionId in Electron main).
//   `authHost` pins `local`/`default` to THIS machine's own default profile even under a remote
//   override for `default`: the Nous auth host that mints Hermes Cloud passes, so the Cloud sign-in
//   lands on the same login the mint reads (Electron main's nousAuthHostRequest).
export type ProfileScope =
  | undefined
  | null
  | string
  | { authHost?: true; connectionId?: null | string; pinnedRoute?: true; profile?: null | string }

export function capabilityScoped(scope?: ProfileScope): {
  authHost?: true
  connectionId?: string
  priority?: 'foreground'
  profile?: string
} {
  if (scope && typeof scope === 'object') {
    const profile = (scope.profile ?? '').trim()
    const connectionId = (scope.connectionId ?? '').trim()

    return {
      ...(scope.authHost ? { authHost: true as const } : {}),
      ...(profile ? { profile } : {}),
      ...(connectionId ? { connectionId } : {}),
      priority: 'foreground'
    }
  }

  return { ...profileScoped(scope), ...connectionScoped() }
}

/** Stable cache-key for a capability scope: `profile` for the ambient/legacy
 *  path, `connectionId::profile` for ANY explicit pin — `local` included. An
 *  explicit "This device" pick and the ambient path are no longer guaranteed
 *  to hit the same backend (a remote registry PRIMARY makes the ambient path
 *  remote), so sharing the bare-profile cache row between them painted one
 *  machine's config under the other's scope (AGENTS.md scope-in-key rule). */
export function profileScopeKey(scope?: ProfileScope): string {
  if (scope && typeof scope === 'object') {
    const profile = (scope.profile ?? '').trim() || 'default'
    const connectionId = (scope.connectionId ?? '').trim()

    const key = connectionId ? `${connectionId}::${profile}` : profile

    // Not the same backend as the ordinary pin under a remote override for `default`.
    return scope.authHost ? `${key}::auth-host` : key
  }

  return (scope ?? '').trim() || 'default'
}

/** Freeze a capability scope's routing into an owner NOW: a dialog or a probe
 *  that outlives a profile/connection activation keeps the endpoint it was
 *  opened against instead of silently following the new one. Resolved exactly
 *  like the request would have been, so `capabilityScoped(frozen)` reproduces
 *  the same pins (an explicit scope is already literal; an ambient one is the
 *  ambient pair at freeze time). */
export function freezeCapabilityScope(scope?: ProfileScope): OwnerScope {
  const resolved = capabilityScoped(scope)

  return {
    ...(resolved.authHost ? { authHost: true as const } : {}),
    connectionId: resolved.connectionId ?? null,
    profile: resolved.profile ?? null
  }
}

/** Registry connection id that connection-scoped WS calls should target
 *  (null → the local pool). Read-only twin of setApiRequestConnection. */
export function getApiRequestConnection(): null | string {
  return $apiRequestScope.get().connectionId
}

// ── Session-owner pin for session-scoped REST reads (#125372) ──────────────
//
// A read of /api/sessions/{id}[/messages|/timeline|/messages/around] only
// means anything on the backend that OWNS the row. The store already resolves
// that owner (knownOwnerForSession: tile route → persisted hint → tagged row)
// and pushes the resolver here — same no-store-import seam as
// setApiRequestProfile — so read helpers stop riding the WINDOW's ambient
// connection onto a host that answers 404 "Session not found".

export interface SessionReadOwnerRoute {
  connectionId?: null | string
  profile?: null | string
  targetProfile?: null | string
}

export type SessionOwnerResolver = (sessionId: string) => SessionReadOwnerRoute | null | string | undefined

type LocalLineage = (id: string, profile: string) => string[]
let localLineage: LocalLineage = id => [id]
let _sessionOwnerResolver: SessionOwnerResolver | null = null

export function setSessionOwnerResolver(resolver: SessionOwnerResolver | null, lineage?: LocalLineage): void {
  localLineage = lineage ?? (id => [id])
  _sessionOwnerResolver = resolver
}

/** The connection pin a session-scoped READ must carry for `id`, or {} when
 *  the caller already pinned a connection, no exact owner is known, or the
 *  owner is the ambient connection. Pins 'local' too (the only way back to
 *  this device when the primary is a remote registry source). When the caller
 *  named no profile, the owner's backend-facing profile rides along: the
 *  answering host resolves ?profile= against ITS OWN profiles. */
export function sessionReadOwnerPin(id: string, profile?: ProfileScope): { connectionId?: string; profile?: string } {
  if (profile && typeof profile === 'object' && String(profile.connectionId ?? '').trim()) {
    return {}
  }

  const owner = _sessionOwnerResolver?.(id)

  if (!owner || typeof owner === 'string') {
    return {}
  }

  const connectionId = String(owner.connectionId ?? '').trim()

  if (!connectionId || connectionId === (ambientOwnerConnectionId() ?? 'local')) {
    return {}
  }

  const ownerProfile = String(owner.targetProfile || owner.profile || '').trim()

  return {
    connectionId,
    ...(profile == null && ownerProfile ? { profile: ownerProfile } : {})
  }
}

function requestedProfileOf(profile?: ProfileScope): string {
  if (typeof profile === 'string') {
    return profile.trim()
  }

  return profile?.profile?.trim() || ''
}

function ownerProfileMatches(owner: SessionReadOwnerRoute, requested: string): boolean {
  const target = String(owner.targetProfile || '').trim()
  const base = String(owner.profile || '').trim()

  if (!target && !base) {
    return false
  }

  return requested === target || requested === base
}

function buildMutationPinOverride(
  connectionId: string,
  resolvedProfile: string,
  requested: string,
  needsConnectionOverride: boolean
): { connectionId?: string; profile?: string } {
  const needsProfileOverride = Boolean(resolvedProfile && resolvedProfile !== requested)

  if (!needsConnectionOverride && !needsProfileOverride) {
    return {}
  }

  return {
    ...(needsConnectionOverride ? { connectionId } : {}),
    ...(needsProfileOverride ? { profile: resolvedProfile } : {})
  }
}

/** Profile-aware connection pin for session-scoped MUTATIONS and mutation
 *  snapshots. Unlike `sessionReadOwnerPin`, this compares the requested profile
 *  against the cached owner's real profile before redirecting, so a copied or
 *  imported profile sharing the same session id never sends an explicitly
 *  scoped write to another profile's gateway. */
export function sessionMutationOwnerPin(
  id: string,
  profile?: ProfileScope
): { connectionId?: string; profile?: string } {
  if (profile && typeof profile === 'object' && (profile.pinnedRoute || String(profile.connectionId ?? '').trim())) {
    return {}
  }

  const owner = _sessionOwnerResolver?.(id)

  if (!owner || typeof owner === 'string') {
    return {}
  }

  const connectionId = String(owner.connectionId ?? '').trim()
  const needsConnectionOverride = Boolean(connectionId && connectionId !== ambientOwnerConnectionId())
  const requested = requestedProfileOf(profile)
  const resolvedProfile = String(owner.targetProfile || owner.profile || '').trim()

  if (requested) {
    return ownerProfileMatches(owner, requested)
      ? buildMutationPinOverride(connectionId, resolvedProfile, requested, needsConnectionOverride)
      : {}
  }

  if (!needsConnectionOverride) {
    return {}
  }

  return {
    connectionId,
    ...(resolvedProfile ? { profile: resolvedProfile } : {})
  }
}

/** The backend a gateway FILE request naming session `id` must go to: the owner's
 *  backend-facing profile, plus its connection when that is not the ambient one.
 *  Null when no owner profile is known. A file route looks `session_id` up in
 *  the profile the request names, so the id must never travel with another
 *  profile: a caller that gets null names no session at all. */
export function sessionFileOwnerScope(id: string): { connectionId?: string; profile: string } | null {
  const owner = _sessionOwnerResolver?.(id)

  if (!owner) {
    return null
  }

  if (typeof owner === 'string') {
    const profile = owner.trim()

    return profile ? { profile } : null
  }

  const profile = String(owner.targetProfile || owner.profile || '').trim()

  if (!profile) {
    return null
  }

  const connectionId = String(owner.connectionId ?? '').trim()

  return connectionId && connectionId !== ambientOwnerConnectionId()
    ? { connectionId, profile }
    : { profile }
}
