import { backendScopeKey } from '@hermes/shared'
import { atom } from 'nanostores'

import { WakeAudioHandoff, type WakeUtteranceLease } from '@/lib/wake-audio-handoff'
import { type ClientWakeCaptureHandle, startClientWakeCapture, WakeFeedError } from '@/lib/wake-client-capture'
import {
  $gateway,
  activeGatewayRoute,
  ensureActiveGatewayOpen,
  isActivePrimary,
  retainGatewayForAgent
} from '@/store/gateway'

// "Hey Hermes" wake-word listener state for the composer toggle. The gateway is
// the single source of truth (the listener lives in the backend and is shared
// with the TUI under a single-owner mic lease); this atom is the renderer's
// cache of that truth, refreshed from every wake.* RPC response we see.

export interface WakeWordState {
  /** Wake word can run at all (deps + mic + key). With `enabled` false too, hides the toggle. */
  available: boolean
  /** Config truth (wake_word.enabled) — keeps the ear mounted through transient refusals. */
  enabled: boolean
  /** The listener is armed and owned by this surface. */
  listening: boolean
  /** Armed, but the engine fails on every frame: `notice` holds the backend's hint. */
  engineFailing: boolean
  /** Last failure reason/hint (start refused, unavailable, …) for the tooltip. */
  notice: string
  /** A toggle RPC is in flight — guards double-clicks. */
  pending: boolean
  /** Human-facing wake phrase, e.g. "hey hermes". */
  phrase: string
  /** Agents' phrases the listener will not answer to, and why: the switch says so. */
  unheard: WakeUnheardPhrase[]
  /** On for this session only: the gesture armed it but `wake_word.enabled` could not be saved
   *  (why). Re-arms after a voice turn re-try the save instead of reading config's "off". */
  unsaved: string
  /** The saved state that save was refused on (`persist_if`): a retry writes only over that, so
   *  an "off" chosen elsewhere meanwhile is kept and this session's "on" is dropped. */
  unsavedIf: string
}

/** `cannot_spell`: the keyword model has no pieces for it. `taken_by`: another agent keeps it. */
export interface WakeUnheardPhrase {
  phrase: string
  profile: string
  reason: 'cannot_spell' | 'taken_by' | string
  taken_by?: null | string
}

const INITIAL_WAKE_WORD_STATE: WakeWordState = {
  available: false,
  enabled: false,
  engineFailing: false,
  listening: false,
  notice: '',
  pending: false,
  phrase: '',
  unheard: [],
  unsaved: '',
  unsavedIf: ''
}

export const $wakeWord = atom<WakeWordState>(INITIAL_WAKE_WORD_STATE)

/** Active client mic stream for remote wake (capture: client). */
let clientCapture: ClientWakeCaptureHandle | null = null
/** Retention + first-utterance handoff for the active capture (one per capture). */
let activeHandoff: WakeAudioHandoff | null = null
/** The in-flight offer for the active handoff — duplicates share it. Kept
 *  through consumption as a re-mint guard: once taken/cancelled the lease is
 *  owned elsewhere and must never be offered again. */
let activeOffer: WakeUtteranceOffer | null = null
/** The transport that armed the active capture: offers, pause/resume/re-arm
 *  for this wake go here, never to whatever `$gateway` points at later. */
let captureRequester: WakeRequester | null = null
/** Bumped by every stop and start: a mic that opens after a newer stop/start is closed, not kept.
 *  Two arms racing (a reconnect and a foreground re-open) each opened a stream, one handle
 *  overwrote the other, and the orphan kept feeding past stop and voice. */
let captureEpoch = 0
/** False while an offer awaits consumption: its release (TTL expiry) must
 *  re-arm the ear. Set once the offer is consumed/cancelled/expired. */
let offerHandled = true
/** The client mic failed (refused, dead track, stalled graph, deaf feed): the ear stays off for
 *  this session until the user turns it on again. `wake_word.enabled` stays as saved, so every
 *  passive arm (gateway open, reconnect, end of a voice turn) re-armed a failing mic on a cadence
 *  and "stop listening" never held (#145749). Only the toggle clears it. */
let heldOffByCaptureFailure = false
/** Bumped by every capture failure: an arm or resume already waiting on a reply when the mic
 *  failed is stale and must not re-open it. */
let captureHoldEpoch = 0

/** The mic failed after `hold` was read, and the user has turned the ear on again since. */
const userReArmedSince = (hold: number) => hold !== captureHoldEpoch && !heldOffByCaptureFailure

function teardownCapture(): void {
  clientCapture?.stop()
  clientCapture = null
  activeHandoff = null
  activeOffer = null
  captureRequester = null
}

/** Stop client-side PCM capture (also called on wake.detected before voice).
 *  External teardown wins over any pending offer's re-arm. */
export function stopClientCapture(): void {
  captureEpoch += 1
  offerHandled = true
  const handoff = activeHandoff
  activeHandoff = null
  activeOffer = null
  // Cancelling the handoff fires onRelease → teardownCapture (idempotent).
  handoff?.cancel()
  teardownCapture()
}

/** The route a wake turn belongs to: the listener connection + resolved profile. */
export interface WakeUtteranceOwner {
  connectionId: null | string
  profile: string
}

/** A valid wake's owner-addressed handoff: the retained pre-event PCM plus a
 *  single-use lease to the first voice utterance. `generation` keys duplicate
 *  wake events to the same handoff; `connectionId`/`profile` are the route the
 *  wake is addressed to (may differ from the active profile), and `ownerKey`
 *  keys it the same way the composer resolves its chat owner. */
export interface WakeUtteranceOffer {
  lease: WakeUtteranceLease
  generation: number
  connectionId: null | string
  profile: string
  ownerKey: string
  /** The transport that armed this listener — pause/resume/re-arm for this
   *  wake go here, never to whatever `$gateway` points at later. */
  request: WakeRequester
}

/** Lifecycle of the active client wake handoff, for duplicate-detection and
 *  owner gating. `absent`: no client handoff (server-local capture or none). */
export type WakeUtteranceHandoffPhase = 'absent' | 'claimed' | 'offered' | 'recording'

/** The current handoff phase: absent → offered → claimed → recording → absent. */
export function wakeUtteranceHandoffPhase(): WakeUtteranceHandoffPhase {
  const offer = activeOffer

  if (!offer) {
    return 'absent'
  }

  if (offer.lease.state === 'offered') {
    return offerHandled ? 'claimed' : 'offered'
  }

  return offer.lease.state === 'recording-first-utterance' ? 'recording' : 'absent'
}

/**
 * A valid wake detected: keep the mic stream alive (stop feeding the detector
 * only) and lease the retained PCM to the first voice utterance. Returns null
 * when there is no client handoff to offer (server-local capture, already
 * recording, or a terminal handoff) — the caller falls back to a plain voice
 * start. Duplicate wake events get the SAME offer for the same generation.
 */
export function offerWakeUtterance(
  owner: WakeUtteranceOwner = { connectionId: null, profile: 'default' }
): WakeUtteranceOffer | null {
  const capture = clientCapture
  const handoff = activeHandoff
  const requester = captureRequester

  if (!capture?.active || !handoff || !requester) {
    return null
  }

  if (activeOffer) {
    return !offerHandled && activeOffer.lease.state === 'offered' ? activeOffer : null
  }

  // The look-back covers the base window plus the measured wake.feed round
  // trip: the detection event lags what was said by about one feed RTT, and
  // that lag is exactly the speech the handoff must keep.
  const lease = handoff.offer(capture.feedRoundTripMs() ?? 0)

  if (!lease) {
    return null
  }

  offerHandled = false
  // Stop detector feeding WITHOUT stopping the track — the handoff needs the
  // same capture chain to keep producing samples for the first utterance.
  capture.pauseFeed()

  const connectionId = owner.connectionId ?? null
  const profile = String(owner.profile ?? '').trim() || 'default'

  activeOffer = {
    lease,
    generation: handoff.generation,
    connectionId,
    profile,
    ownerKey: backendScopeKey(connectionId, profile),
    request: requester
  }

  return activeOffer
}

/** Non-consuming look at the pending offer (owner gate before the start
 *  request latch is burned). */
export function peekWakeUtteranceOffer(): WakeUtteranceOffer | null {
  return !offerHandled && activeOffer?.lease.state === 'offered' ? activeOffer : null
}

/** Single consumption: the voice conversation owns re-arm from here (its end
 *  runs the config-aware reconcile), so an offer release must not re-arm. */
export function takeWakeUtteranceOffer(): WakeUtteranceOffer | null {
  const offer = peekWakeUtteranceOffer()

  if (!offer) {
    return null
  }

  offerHandled = true

  return offer
}

/** Abandon an unconsumed offer (an explicit mic start takes the device): the
 *  lease cancels, the capture chain releases, and re-arm is the caller's. */
export function cancelWakeUtteranceOffer(): void {
  const offer = peekWakeUtteranceOffer()

  if (!offer) {
    return
  }

  offerHandled = true
  activeOffer = null
  offer.lease.cancel()
}

/** Abandon a pending offer that no composer will consume (routing/owner
 *  failure before voice starts): release its capture chain and re-arm the ear
 *  on the transport that armed it. Returns false when there was no offer. */
export function releaseWakeUtteranceOffer(): boolean {
  const offer = peekWakeUtteranceOffer()

  if (!offer) {
    return false
  }

  offerHandled = true
  activeOffer = null
  // A live home keeps its metadata on re-arm; with no home (direct start)
  // ride the transport that armed this capture instead of ambient $gateway.
  const rearm = home ? undefined : offer.request
  offer.lease.cancel()
  void resumeWakeAfterVoice(rearm).catch(() => undefined)

  return true
}

async function maybeStartClientCapture(result: WakeStartResponse | null | undefined): Promise<void> {
  stopClientCapture()
  const epoch = captureEpoch
  // The home this capture feeds: a failure must stop THAT backend's ear and release only it, not
  // a replacement armed (e.g. after a connection switch) while the mic request was pending.
  const owner = home

  if (!result?.started) {
    return
  }

  const mode = (result.capture || '').toLowerCase()

  if (mode !== 'client' && mode !== 'remote' && mode !== 'external') {
    return
  }

  // Pin the transport for this capture: feed, error recovery and re-arm must
  // reach the socket that armed the listener, not whatever `$gateway` points
  // at after an async hop (profile swap, reconnect). With a home (every real
  // arm) this is its request; with no socket up yet the lazy requester keeps
  // the historical fail-honest behavior (feeds fail loudly, #119089).
  const onScreen = $gateway.get()
  const pinnedRequester: WakeRequester = home?.request ?? (onScreen ? socketRequester(onScreen) : gatewayRequester)
  captureRequester = pinnedRequester

  let handoff: WakeAudioHandoff

  handoff = new WakeAudioHandoff({
    // Exactly-once terminal cleanup: drop buffers, track and context. An
    // offer nobody consumed (TTL expiry) re-arms the ear; a consumed one is
    // the voice conversation's to re-arm at its end.
    onRelease: () => {
      // A newer capture owns the chain now — its lifecycle is not ours.
      if (activeHandoff !== handoff) {
        return
      }

      const orphaned = !offerHandled
      offerHandled = true
      const pinned = captureRequester
      // A live home keeps its metadata on re-arm; with no home (direct start)
      // ride the transport that armed this capture instead of ambient $gateway.
      const rearm = home ? undefined : (pinned ?? undefined)
      teardownCapture()

      if (orphaned) {
        void resumeWakeAfterVoice(rearm).catch(() => undefined)
      }
    }
  })

  activeHandoff = handoff
  offerHandled = true

  const failed = (error: Error) => {
    if (epoch !== captureEpoch) {
      return // a newer start or stop owns the mic and the switch now
    }

    stopClientCapture()
    $wakeWord.set({ ...$wakeWord.get(), engineFailing: false, listening: false, notice: error.message, pending: false, unheard: [] })

    // Refused or failed feeds are the link (a backend restart, sleep, a Wi-Fi blip, a lease lost
    // to a reconnect), not the mic: keep the home and its reconnect re-arm, and no hold.
    if (error instanceof WakeFeedError || owner?.isOpen() === false) {
      // Still ours on an open socket (feed_audio failing, a hung backend timing out): release the
      // detector so it does not keep the wake lock while this ear shows off. Not another owner's.
      if (owner?.isOpen() !== false && !(error instanceof WakeFeedError && error.reason === 'not_owner')) {
        void (owner?.request ?? pinnedRequester)('wake.stop', {}).catch(() => undefined)
      }

      return
    }

    heldOffByCaptureFailure = true
    captureHoldEpoch += 1

    // Best-effort: release the server lease this capture held.
    void (owner?.request ?? pinnedRequester)('wake.stop', {})
      .catch(() => undefined)
      .finally(() => {
        if (home === owner) {
          leaveWakeHome()
        }
      })
  }

  try {
    const capture = await startClientWakeCapture({
      frameLength: result.frame_length,
      request: pinnedRequester,
      // Every resampled frame (silence included) feeds the retention ring so
      // the pre-event window stays gapless through feed-queue drops.
      onFrame: frame => handoff.write(frame),
      // The continuous PCM chain can die after arming (dead track, stalled
      // graph, sustained silence, refused feeds — #119089). A "listening" ear
      // that can never fire is worse than an honest off state, so mirror the
      // start-failure path: drop the capture, show the reason, release the lease.
      onError: failed
    })

    if (epoch === captureEpoch) {
      clientCapture = capture
    } else {
      capture.stop()
    }
  } catch (error) {
    failed(error instanceof Error ? error : new Error('Failed to open the client microphone for wake word'))
  }
}

export interface WakeStatusResponse {
  /** Armed but the selected backend input delivers only silence. */
  audio_silent?: boolean
  available?: boolean
  /** local | client | auto — where PCM is captured. */
  capture?: string
  configured_surface?: string
  /** Config truth (wake_word.enabled) — drives post-voice re-arm. */
  enabled?: boolean
  /** Armed, but the engine fails on every frame: detection cannot fire (see `hint`). */
  engine_error?: string
  frame_length?: number
  hint?: string
  input_device?: WakeInputDeviceStatus
  listening?: boolean
  local_input_available?: boolean
  owned_by_caller?: boolean
  owner_surface?: string | null
  phrase?: string
  provider?: string
  sample_rate?: number
  unheard?: WakeUnheardPhrase[] | null
}

export interface WakeStartResponse {
  capture?: string
  enabled_persisted?: boolean
  persist_error?: null | string
  persist_if?: null | string
  frame_length?: number
  hint?: string
  owner_surface?: string | null
  phrase?: string
  provider?: string
  reason?: string
  sample_rate?: number
  started?: boolean
  unheard?: WakeUnheardPhrase[] | null
}

export interface WakeStopResponse {
  disabled_persisted?: boolean
  reason?: string | null
  stopped?: boolean
}

export interface WakeInputDeviceStatus {
  default_samplerate?: number
  error?: string
  hostapi?: string
  hostapi_index?: number
  max_input_channels?: number
  name?: string
  selector?: number | string | null
}

/** Minimal requester shape — satisfied by both `useGatewayRequest`'s
 *  `requestGateway` and the `$gateway` instance wrapper below. */
export type WakeRequester = <T>(method: string, params?: Record<string, unknown>) => Promise<T>

// First-use wake.start lazy-installs the detection engine (onnxruntime is a
// large wheel) — that legitimately takes minutes. The default 30s WS timeout
// fired mid-install, leaving a dead button that went blue on its own later.
const WAKE_START_TIMEOUT_MS = 180_000

type WakeSocket = NonNullable<ReturnType<typeof $gateway.get>>

const socketRequester =
  (gateway: WakeSocket): WakeRequester =>
  <T>(method: string, params: Record<string, unknown> = {}) =>
    method === 'wake.start'
      ? gateway.request<T>(method, params, WAKE_START_TIMEOUT_MS)
      : gateway.request<T>(method, params)

const gatewayRequester: WakeRequester = async <T>(method: string, params: Record<string, unknown> = {}) => {
  const gateway = $gateway.get()

  if (!gateway) {
    throw new Error('Hermes gateway unavailable')
  }

  return socketRequester(gateway)<T>(method, params)
}

/** The socket holding the listener's lease. The backend leases the listener to the transport that
 *  called `wake.start` and refuses `wake.feed`/`stop`/`pause`/`resume` from any other (`not_owner`).
 *  A routing requester (`$gateway`, the chat controller's) re-picks its socket per call and follows
 *  the agent on screen, so once the route moved (an agent switch, or boot settling on a named
 *  agent) the mic fed a socket without the lease: a deaf ear that no toggle could re-arm ("another
 *  surface owns the listener"). So one arm keeps one home: the socket of the agent on screen when
 *  it armed, on whichever backend serves it. Its route is held open (a pooled secondary is pruned
 *  once no chat there is open, and its close drops the lease), and its reconnect re-arms. A home
 *  lives while the listener is armed; a stop or a refused start gives it up. */
interface WakeHome {
  /** The registry connection of the backend whose listener this is (null: local / unknown). */
  connectionId: null | string
  profile: string
  socket: WakeSocket | WakeRequester
  /** The home socket is open (an explicit requester has no socket state: always). */
  isOpen: () => boolean
  leave: () => void
  request: WakeRequester
  /** A registered secondary socket: a connection apply closes only the primary and the legacy
   *  profile-only pool, so a listener homed here keeps running through it. */
  survivesConnectionSwitch: boolean
}

let home: WakeHome | null = null
/** Bumped when every pending arm must be dropped (a connection switch, a reset): an arm still
 *  dialing its route then would restore the outgoing socket as home after the switch. */
let homeEpoch = 0

const wakeRequester: WakeRequester = (method, params) => (home?.request ?? gatewayRequester)(method, params)

function leaveWakeHome(): void {
  home?.leave()
  home = null
}

/** The connection whose backend holds the armed listener: a detection belongs to it. */
export function wakeListenerConnectionId(): null | string {
  return home?.connectionId ?? null
}

/** A connection apply swaps the backend under this window. The old backend's ear must not open
 *  chats on the new one: stop it (config stays on) and give the home up; the gateway-open re-arm
 *  after the switch takes the new connection's agent as home. */
export function releaseWakeForConnectionSwitch(): void {
  const request = home?.request

  // Every arm still in flight was aimed before the switch: drop it (the re-arm after the switch
  // reconciles). A listener the switch leaves running keeps its home.
  homeEpoch += 1

  if (home?.survivesConnectionSwitch) {
    return
  }

  stopClientCapture()
  leaveWakeHome()

  if (request) {
    void request('wake.stop', {}).catch(() => undefined)
  }

  $wakeWord.set({ ...$wakeWord.get(), listening: false, pending: false })
}

/** The armed listener's home, else a new one: `socket` (an explicit requester) or the agent on screen. */
async function wakeHome(socket?: WakeRequester, expected?: WakeHome): Promise<WakeRequester> {
  if (socket) {
    leaveWakeHome()
    home = {
      connectionId: null,
      profile: activeGatewayRoute().profile,
      socket,
      isOpen: () => true,
      leave: () => undefined,
      request: socket,
      survivesConnectionSwitch: false
    }

    return socket
  }

  if (home) {
    return wakeRequester
  }

  // Boot reports the gateway open a beat before the route publishes its socket: wait for it.
  const epoch = homeEpoch
  const route = activeGatewayRoute()
  const survivesConnectionSwitch = !isActivePrimary() && route.connectionId != null
  const gateway = await ensureActiveGatewayOpen()

  if (!gateway) {
    return wakeRequester
  }

  const release = await retainGatewayForAgent(route.connectionId, route.profile).catch(() => () => undefined)

  if (epoch !== homeEpoch) {
    release()

    throw new Error('wake arm superseded by a connection switch')
  }

  if (home) {
    // Another arm took a home while this one dialed.
    release()

    return wakeRequester
  }

  if (expected && (gateway !== expected.socket || route.profile !== expected.profile || route.connectionId !== expected.connectionId)) {
    release()

    return wakeRequester
  }

  // onState reports the current state first; only a reconnect re-arms (the backend dropped the
  // listener with the old connection).
  let open = gateway.connectionState === 'open'

  const unwatch = gateway.onState(state => {
    const reopened = state === 'open' && !open
    const dropped = state !== 'open' && open
    open = state === 'open'

    if (dropped && clientCapture) {
      // The backend's listener went with the connection: stop feeding it (no hold, the mic is fine).
      stopClientCapture()
      $wakeWord.set({ ...$wakeWord.get(), listening: false })
    }

    if (reopened) {
      void armWakeWord()
    }
  })

  home = {
    ...route,
    socket: gateway,
    isOpen: () => open,
    leave: () => {
      unwatch()
      release()
    },
    request: socketRequester(gateway),
    survivesConnectionSwitch
  }

  return wakeRequester
}

// Friendly text for the gateway's wake refusal codes (mirrors the TUI's
// START_REASON_TEXT). Unknown codes fall through raw so new server-side
// codes stay visible instead of silently disappearing.
const REASON_TEXT: Record<string, string> = {
  disabled: 'click to enable',
  disabled_for_surface: 'scoped to another surface (config wake_word.surface)',
  not_owner: 'another surface owns the listener',
  owned: 'another surface owns the listener',
  disabled_elsewhere: 'turned off on another surface',
  // No phrase can be heard; the switch names each one from `unheard` over this.
  unheard: 'no wake phrase can be heard',
  unavailable: 'unavailable'
}

const noticeFrom = (result: { hint?: string; reason?: string | null } | null | undefined): string => {
  const hint = result?.hint?.trim()

  if (hint) {
    return hint
  }

  const reason = result?.reason?.trim()

  return reason ? (REASON_TEXT[reason] ?? reason) : ''
}

/** Why the wake word is not listening (mic refused or missing, engine unavailable, another
 *  surface owns the mic), including a first enable that failed before config flipped on, or why a
 *  listening ear cannot fire (its engine fails every frame); '' while it arms, is simply off, or
 *  listens fine. */
export function wakeWordProblem(state: WakeWordState): string {
  if (state.listening) {
    return state.engineFailing ? state.notice : '' // armed, yet it can never fire
  }

  return state.pending || state.notice === REASON_TEXT.disabled ? '' : state.notice
}

/** Agents' phrases the ear will not answer to: while it listens, or when it refused to arm
 *  because it could hear none of them (`reason: 'unheard'`). */
export function wakeWordUnheard(state: WakeWordState): WakeUnheardPhrase[] {
  // Off for any other reason (mic denied, another surface, stopped): that reason wins.
  return state.listening || state.notice === REASON_TEXT.unheard ? state.unheard : []
}

/** A not-listening status keeps the "no phrase can be heard" refusal (and its list) unless it
 *  brings a reason of its own. */
function offNotice(status: WakeStatusResponse | null | undefined, current: WakeWordState): string {
  return noticeFrom(status) || (current.notice === REASON_TEXT.unheard ? current.notice : '')
}

/** Sync the atom from a `wake.status` payload (mount / gateway-ready). */
export function applyWakeStatus(status: WakeStatusResponse | null | undefined): void {
  const current = $wakeWord.get()
  const listening = Boolean(status?.listening)
  // "Armed but deaf" (a silent input, or an engine failing every frame) keeps its hint visible
  // in the tooltip even though the toggle shows listening.
  const deaf = Boolean(status?.audio_silent || status?.engine_error)
  const notice = listening && !deaf ? '' : offNotice(status, current)

  $wakeWord.set({
    ...current,
    available: Boolean(status?.available),
    enabled: Boolean(status?.enabled),
    engineFailing: listening && Boolean(status?.engine_error),
    listening,
    notice,
    phrase: status?.phrase?.trim() || current.phrase,
    unheard: listening ? (status?.unheard ?? []) : wakeWordUnheard({ ...current, listening, notice })
  })
}

/** Sync the atom from a `wake.start` response. A `{started:false, reason}`
 *  refusal keeps the toggle off and surfaces the reason as the tooltip. */
export function applyWakeStartResult(result: WakeStartResponse | null | undefined): void {
  const current = $wakeWord.get()

  if (result?.started) {
    // Passive arms never get here while held (they return early or go stale), so a start that
    // lands now is a gesture: the toggle, `/wake on`, any surface that turned it on again.
    heldOffByCaptureFailure = false
    $wakeWord.set({
      ...current,
      available: true,
      enabled: true,
      engineFailing: false,
      listening: true,
      notice: '',
      pending: false,
      phrase: result.phrase?.trim() || current.phrase,
      unheard: result.unheard ?? [],
      unsaved: result.persist_error?.trim() ?? '',
      unsavedIf: result.persist_error ? (result.persist_if ?? '') : ''
    })
    void maybeStartClientCapture(result)

    return
  }

  stopClientCapture()
  leaveWakeHome()

  $wakeWord.set({
    ...current,
    // The backend probes requirements on start; an explicit "unavailable"
    // refusal means the feature can't run here right now. Keep `enabled`
    // (config truth) as-is so the button stays mounted through transient
    // refusals instead of vanishing mid-session.
    available: result?.reason === 'unavailable' ? false : current.available,
    engineFailing: false,
    listening: false,
    notice: noticeFrom(result),
    pending: false,
    unheard: result?.unheard ?? [],
    unsaved: '',
    unsavedIf: ''
  })
}

/** Sync the atom from a `wake.stop` response. `{stopped:false, reason:'not_owner'}`
 *  still means WE are not listening, so the toggle lands on off either way. */
export function applyWakeStopResult(result: WakeStopResponse | null | undefined): void {
  const current = $wakeWord.get()

  stopClientCapture()
  leaveWakeHome()
  $wakeWord.set({
    ...current,
    enabled: result?.disabled_persisted ? false : current.enabled,
    engineFailing: false,
    listening: false,
    notice: result?.stopped ? '' : noticeFrom(result),
    pending: false,
    unheard: [],
    unsaved: '',
    unsavedIf: ''
  })
}

/** A listener armed with client capture whose PCM feeder is not running here: open the mic. */
function reattachClientFeeder(status: WakeStatusResponse): void {
  const mode = (status.capture || '').toLowerCase()

  if (mode === 'client' || mode === 'remote' || mode === 'external') {
    void maybeStartClientCapture({ capture: 'client', frame_length: status.frame_length ?? 1280, started: true })
  }
}

/**
 * Gateway-ready sync + auto-arm (wiring.tsx). Queries `wake.status` first so
 * the button knows availability/phrase even when arming is refused, then arms
 * the listener for this surface exactly like the historical auto-arm did.
 * Best-effort: a gateway without the wake.* methods leaves the atom at its
 * hidden default.
 */
export async function armWakeWord(socket?: WakeRequester): Promise<void> {
  if (heldOffByCaptureFailure) {
    return
  }

  // A connection switch during any await below means this arm was aimed at the old backend; a
  // capture failure meanwhile means the mic it would open is the one that just failed.
  const epoch = homeEpoch
  const hold = captureHoldEpoch
  let armedHome: null | WakeHome = null

  try {
    const request = await wakeHome(socket)
    armedHome = home
    // A switch that left this home running (a registered secondary) does not make the arm stale.
    const stale = () =>
      hold !== captureHoldEpoch || (epoch !== homeEpoch && !(armedHome?.survivesConnectionSwitch && home === armedHome))

    const status = await request<WakeStatusResponse>('wake.status', {
      client_capture: true,
      surface: 'gui'
    })

    if (stale()) {
      return
    }

    applyWakeStatus(status)

    if (!status?.available || status.listening) {
      // Armed already (e.g. another surface/restart) — reattach feeder if client.
      if (status?.listening) {
        reattachClientFeeder(status)
      }

      return
    }

    const result = await request<WakeStartResponse>('wake.start', {
      surface: 'gui',
      client_capture: true
    })

    if (stale()) {
      // Started on the old backend after the switch released it, or after the mic failed: stop it,
      // unless the user has turned it on again since: that newer start owns the listener now.
      if (!userReArmedSince(hold)) {
        void (armedHome?.request ?? request)('wake.stop', {}).catch(() => undefined)
      }

      return
    }

    applyWakeStartResult(result)
  } catch {
    // Older backends / transient failures — keep whatever we last knew.
  } finally {
    // Nothing armed (no engine, refused, stale, failed): keep no backend for a later start to
    // land on — but only the home this arm owns; a newer arm may already hold another.
    if (!$wakeWord.get().listening && armedHome && home === armedHome) {
      leaveWakeHome()
    }
  }
}

/** First arm may lazy-install the engine (a large wheel), so this is generous, not a latency SLA. */
const WAKE_TOGGLE_TIMEOUT_MS = 120_000
const WAKE_TOGGLE_TIMEOUT_TEXT = "the wake word didn't respond — try again"

// A start remembers the home that sent it and the foreground route at that moment. While a home is
// armed, a different home means the user moved; once the UI timeout released it, a different
// foreground route does.
interface WakeIssuer {
  home: WakeHome
  route: ReturnType<typeof activeGatewayRoute>
  socket: ReturnType<typeof $gateway.get>
}

const sameHome = (a: WakeHome, b: WakeHome) =>
  a.socket === b.socket && a.profile === b.profile && a.connectionId === b.connectionId

function movedFrom(issuer: WakeIssuer): boolean {
  if (home) {
    return !sameHome(home, issuer.home)
  }

  const route = activeGatewayRoute()

  return $gateway.get() !== issuer.socket || route.profile !== issuer.route.profile || route.connectionId !== issuer.route.connectionId
}

let wakeClick = 0

/** The composer button's click handler: stop when listening, start otherwise. */
export async function toggleWakeWord(socket?: WakeRequester): Promise<void> {
  const state = $wakeWord.get()

  if (state.pending) {
    return
  }

  if (!state.listening) {
    heldOffByCaptureFailure = false // the user turning it on again is what lifts the hold
  }

  $wakeWord.set({
    ...state,
    // First arm may lazy-install the detection engine — say so instead of
    // freezing a silent disabled button for the duration.
    notice: state.listening ? '' : 'arming — first use may take a minute while the engine installs',
    pending: true
  })

  const click = ++wakeClick
  // A moved reply never reaches the normal settle path: clear the switch only while this click still owns it.
  const settleMovedClick = () => {
    if (click === wakeClick && $wakeWord.get().pending) {
      $wakeWord.set({ ...$wakeWord.get(), pending: false })
    }
  }
  let issuer: WakeIssuer | undefined
  const toggle = async () => {
    const request = await wakeHome(socket)

    if (state.listening) {
      applyWakeStopResult(await request<WakeStopResponse>('wake.stop', { persist: true }))
    } else {
      // persist: true — a deliberate click is consent, so the backend flips
      // wake_word.enabled in config.yaml (on/off) and the choice sticks for
      // future sessions. Auto-arm (armWakeWord) never passes it.
      if (home) {
        const { connectionId, profile } = home
        issuer = socket
          ? { home, route: activeGatewayRoute(), socket: $gateway.get() }
          : { home, route: { connectionId, profile }, socket: home.socket as WakeSocket }
      }
      const result = await request<WakeStartResponse>('wake.start', { persist: true, surface: 'gui', client_capture: true })
      // Timeout dropped the route hold and reconnect watcher. Restore both before the
      // feeder starts, or the next agent switch redirects every subsequent request.
      if (result?.started && issuer && !home && !movedFrom(issuer)) {
        await wakeHome(socket, issuer.home).catch(() => undefined)
      }
      if (!issuer || (!movedFrom(issuer) && (!result?.started || home))) {
        applyWakeStartResult(result)
      } else {
        if (result?.started) {
          void issuer.home.request('wake.stop', {}).catch(() => undefined)
        }
        settleMovedClick()
      }
    }
  }

  try {
    // A backend that never answers (a dial that hangs, a sleeping machine) must not leave the
    // switch pending forever: give up, say so, and let the user click again. A reply that lands
    // later still applies, so the switch ends on the backend's truth.
    await Promise.race([
      toggle(),
      sleep(WAKE_TOGGLE_TIMEOUT_MS).then(() => {
        if ($wakeWord.get().pending) {
          throw new Error(WAKE_TOGGLE_TIMEOUT_TEXT)
        }
      })
    ])
  } catch (error) {
    if (issuer && movedFrom(issuer)) {
      settleMovedClick()
      return
    }
    if (!state.listening) {
      leaveWakeHome()
    }

    const current = $wakeWord.get()

    $wakeWord.set({
      ...current,
      notice: error instanceof Error ? error.message : String(error),
      pending: false
    })
  }
}

/** Free the mic for a voice conversation, on the socket that holds the listener's lease. */
export async function pauseWakeWord(): Promise<void> {
  await wakeRequester('wake.pause', {})
}

const sleep = (ms: number) => new Promise<void>(resolve => setTimeout(resolve, ms))

/**
 * Post-voice-turn reconcile: the wake word is a persistent setting, so ending a
 * voice conversation must land the listener back where config says it belongs.
 * `wake.resume` alone isn't enough — the mic can still be held by the just-torn
 * -down WebRTC capture, and a fire-and-forget resume that loses that race left
 * the ear silently off until the user re-toggled. Resume, then verify against
 * `wake.status` (config `enabled` is the authority) and re-arm, with a couple
 * of spaced retries to ride out mic-release latency. Never passes `persist` —
 * this is a passive path and must not flip config.
 */
export async function resumeWakeAfterVoice(socket?: WakeRequester): Promise<void> {
  if (heldOffByCaptureFailure) {
    return
  }

  const hold = captureHoldEpoch
  const failedMeanwhile = () => hold !== captureHoldEpoch
  const request = socket ? await wakeHome(socket) : wakeRequester
  // On for this session though config could not record it: config's "off" is not the user's,
  // unless it changed since (the backend refuses the retry then: `disabled_elsewhere`).
  const { unsaved: unsavedReason, unsavedIf } = $wakeWord.get()
  const unsaved = Boolean(unsavedReason)

  try {
    await request('wake.resume', {})
  } catch {
    // Older backend without wake.* — nothing to reconcile.
    return
  }

  for (let attempt = 0; attempt < 3; attempt++) {
    try {
      const status = await request<WakeStatusResponse>('wake.status', {
        client_capture: true,
        surface: 'gui'
      })

      if (failedMeanwhile()) {
        return
      }

      applyWakeStatus(status)

      // Config says off (or the feature can't run) — off is the correct rest
      // state. A user /wake off during the voice turn stays respected.
      if ((!status?.enabled && !unsaved) || !status?.available) {
        return
      }

      if (status.listening) {
        // Server lease is still armed (e.g. wake.resume after voice).
        // Client PCM was stopped on wake.detected — reattach if needed.
        reattachClientFeeder(status)

        return
      }

      const started = await request<WakeStartResponse>('wake.start', {
        surface: 'gui',
        client_capture: true,
        // Re-arm as the gesture did, and try the save again over the same saved state only.
        ...(unsaved ? { persist: true, ...(unsavedIf ? { persist_if: unsavedIf } : {}) } : {})
      })

      if (failedMeanwhile()) {
        if (!userReArmedSince(hold)) {
          void request('wake.stop', {}).catch(() => undefined) // armed after the mic failed: undo it
        }

        return
      }

      applyWakeStartResult(started)

      if (started?.started) {
        return
      }

      // Another surface holds the mic lease — theirs to keep. Or the user turned wake off
      // elsewhere since this session's unsaved "on": that off stands.
      if (started?.reason === 'owned' || started?.reason === 'disabled_elsewhere') {
        return
      }
    } catch {
      // Transient (mic still releasing) — fall through to the next attempt.
    }

    await sleep(1500)
  }
}

/** Test-only reset. */
export function resetWakeWordState(): void {
  stopClientCapture()
  offerHandled = true
  heldOffByCaptureFailure = false
  homeEpoch += 1
  leaveWakeHome()
  $wakeWord.set(INITIAL_WAKE_WORD_STATE)
}
