import { atom } from 'nanostores'

import { type ClientWakeCaptureHandle, startClientWakeCapture } from '@/lib/wake-client-capture'
import { $gateway } from '@/store/gateway'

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
  /** Last failure reason/hint (start refused, unavailable, …) for the tooltip. */
  notice: string
  /** A toggle RPC is in flight — guards double-clicks. */
  pending: boolean
  /** Human-facing wake phrase, e.g. "hey hermes". */
  phrase: string
}

const INITIAL_WAKE_WORD_STATE: WakeWordState = {
  available: false,
  enabled: false,
  listening: false,
  notice: '',
  pending: false,
  phrase: ''
}

export const $wakeWord = atom<WakeWordState>(INITIAL_WAKE_WORD_STATE)

/** Active client mic stream for remote wake (capture: client). */
let clientCapture: ClientWakeCaptureHandle | null = null

// Bumped by every stop: a capture still opening its microphone when voice
// takes over must be torn down on arrival, not adopted as the live feed.
let captureEpoch = 0

// Bumped only when a voice engine reserves the microphone. A wake.start/status reply to a request
// issued before that is stale however late it lands, so it must not open a browser capture
// (the cached `listening` flag can still read false while that arm is in flight).
let handoffGeneration = 0

/** Reserve the microphone for a voice engine: drops the browser feed and fences every in-flight arm. */
export function reserveVoiceHandoff(): void {
  handoffGeneration += 1
  stopClientCapture()
}

/** Stop client-side PCM capture (also called on wake.detected before voice). */
export function stopClientCapture(): void {
  captureEpoch += 1
  clientCapture?.stop()
  clientCapture = null
}

async function maybeStartClientCapture(
  result: WakeStartResponse | null | undefined,
  generation: number
): Promise<void> {
  if (generation !== handoffGeneration) {
    return
  }

  stopClientCapture()
  const epoch = captureEpoch

  if (!result?.started) {
    return
  }

  const mode = (result.capture || '').toLowerCase()

  if (mode !== 'client' && mode !== 'remote' && mode !== 'external') {
    return
  }

  try {
    const capture = await startClientWakeCapture({
      frameLength: result.frame_length,
      request: gatewayRequester,
      // The continuous PCM chain can die after arming (dead track, stalled
      // graph, sustained silence, refused feeds — #119089). A "listening" ear
      // that can never fire is worse than an honest off state, so mirror the
      // start-failure path: drop the capture, show the reason, release the lease.
      onError: error => {
        stopClientCapture()
        const failed = $wakeWord.get()
        $wakeWord.set({
          ...failed,
          listening: false,
          notice: error.message,
          pending: false
        })

        // Best-effort: release server lease if client mic failed.
        void gatewayRequester('wake.stop', {}).catch(() => undefined)
      }
    })

    if (epoch === captureEpoch) {
      clientCapture = capture
    } else {
      capture.stop()
    }
  } catch (error) {
    const current = $wakeWord.get()
    $wakeWord.set({
      ...current,
      listening: false,
      notice: error instanceof Error ? error.message : 'Failed to open the client microphone for wake word',
      pending: false
    })

    // Best-effort: release server lease if client mic failed.
    try {
      await gatewayRequester('wake.stop', {})
    } catch {
      // ignore
    }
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
}

export interface WakeStartResponse {
  capture?: string
  enabled_persisted?: boolean
  frame_length?: number
  hint?: string
  owner_surface?: string | null
  phrase?: string
  provider?: string
  reason?: string
  sample_rate?: number
  started?: boolean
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

const gatewayRequester: WakeRequester = async <T>(method: string, params: Record<string, unknown> = {}) => {
  const gateway = $gateway.get()

  if (!gateway) {
    throw new Error('Hermes gateway unavailable')
  }

  return method === 'wake.start'
    ? gateway.request<T>(method, params, WAKE_START_TIMEOUT_MS)
    : gateway.request<T>(method, params)
}

// Friendly text for the gateway's wake refusal codes (mirrors the TUI's
// START_REASON_TEXT). Unknown codes fall through raw so new server-side
// codes stay visible instead of silently disappearing.
const REASON_TEXT: Record<string, string> = {
  disabled: 'click to enable',
  disabled_for_surface: 'scoped to another surface (config wake_word.surface)',
  not_owner: 'another surface owns the listener',
  owned: 'another surface owns the listener',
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

/** Sync the atom from a `wake.status` payload (mount / gateway-ready). */
export function applyWakeStatus(status: WakeStatusResponse | null | undefined): void {
  const current = $wakeWord.get()
  const listening = Boolean(status?.listening)
  // "Armed but deaf" keeps its input-device hint visible in the tooltip even
  // though the toggle shows listening.
  const silent = Boolean(status?.audio_silent)

  $wakeWord.set({
    ...current,
    available: Boolean(status?.available),
    enabled: Boolean(status?.enabled),
    listening,
    notice: listening && !silent ? '' : noticeFrom(status),
    phrase: status?.phrase?.trim() || current.phrase
  })
}

/** Sync the atom from a `wake.start` response. A `{started:false, reason}`
 *  refusal keeps the toggle off and surfaces the reason as the tooltip. */
export function applyWakeStartResult(
  result: WakeStartResponse | null | undefined,
  generation: number = handoffGeneration
): void {
  const current = $wakeWord.get()

  if (generation !== handoffGeneration) {
    $wakeWord.set({ ...current, pending: false })

    return
  }

  if (result?.started) {
    $wakeWord.set({
      ...current,
      available: true,
      enabled: true,
      listening: true,
      notice: '',
      pending: false,
      phrase: result.phrase?.trim() || current.phrase
    })
    void maybeStartClientCapture(result, generation)

    return
  }

  stopClientCapture()

  $wakeWord.set({
    ...current,
    // The backend probes requirements on start; an explicit "unavailable"
    // refusal means the feature can't run here right now. Keep `enabled`
    // (config truth) as-is so the button stays mounted through transient
    // refusals instead of vanishing mid-session.
    available: result?.reason === 'unavailable' ? false : current.available,
    listening: false,
    notice: noticeFrom(result),
    pending: false
  })
}

/**
 * The one way to arm the listener: the handoff generation is captured BEFORE the RPC is
 * dispatched (or taken from the caller when it started earlier), so a reply that lands after
 * a voice engine reserved the microphone is dropped before it touches state or opens capture.
 * Resolves `null` when the reply was fenced that way, so callers skip their own follow-ups.
 */
export async function startWakeWord(
  dispatch: () => Promise<WakeStartResponse>,
  generation: number = handoffGeneration
): Promise<WakeStartResponse | null> {
  // Voice already reserved the microphone: dispatching would arm a listener that contends with it.
  if (generation !== handoffGeneration) {
    return null
  }

  const result = await dispatch()

  applyWakeStartResult(result, generation)

  return generation === handoffGeneration ? result : null
}

/** Sync the atom from a `wake.stop` response. `{stopped:false, reason:'not_owner'}`
 *  still means WE are not listening, so the toggle lands on off either way. */
export function applyWakeStopResult(result: WakeStopResponse | null | undefined): void {
  const current = $wakeWord.get()

  stopClientCapture()
  $wakeWord.set({
    ...current,
    enabled: result?.disabled_persisted ? false : current.enabled,
    listening: false,
    notice: result?.stopped ? '' : noticeFrom(result),
    pending: false
  })
}

/**
 * Gateway-ready sync + auto-arm (wiring.tsx). Queries `wake.status` first so
 * the button knows availability/phrase even when arming is refused, then arms
 * the listener for this surface exactly like the historical auto-arm did.
 * Best-effort: a gateway without the wake.* methods leaves the atom at its
 * hidden default.
 */
export async function armWakeWord(request: WakeRequester = gatewayRequester): Promise<void> {
  const generation = handoffGeneration

  try {
    const status = await request<WakeStatusResponse>('wake.status', {
      client_capture: true,
      surface: 'gui'
    })

    if (generation !== handoffGeneration) {
      return
    }

    applyWakeStatus(status)

    if (!status?.available || status.listening) {
      // Armed already (e.g. another surface/restart) — reattach feeder if client.
      if (status?.listening) {
        const mode = (status.capture || '').toLowerCase()

        if (mode === 'client' || mode === 'remote' || mode === 'external') {
          void maybeStartClientCapture(
            { started: true, capture: 'client', frame_length: status.frame_length ?? 1280 },
            generation
          )
        }
      }

      return
    }

    await startWakeWord(
      () => request<WakeStartResponse>('wake.start', { surface: 'gui', client_capture: true }),
      generation
    )
  } catch {
    // Older backends / transient failures — keep whatever we last knew.
  }
}

/** The composer button's click handler: stop when listening, start otherwise. */
export async function toggleWakeWord(request: WakeRequester = gatewayRequester): Promise<void> {
  const state = $wakeWord.get()
  const generation = handoffGeneration

  if (state.pending) {
    return
  }

  $wakeWord.set({
    ...state,
    // First arm may lazy-install the detection engine — say so instead of
    // freezing a silent disabled button for the duration.
    notice: state.listening ? '' : 'arming — first use may take a minute while the engine installs',
    pending: true
  })

  // A synchronous store subscriber can reserve the handoff while the pending flag is applied;
  // the fenced start below would then never settle it.
  if (generation !== handoffGeneration) {
    $wakeWord.set({ ...$wakeWord.get(), notice: state.notice, pending: false })

    return
  }

  try {
    if (state.listening) {
      applyWakeStopResult(await request<WakeStopResponse>('wake.stop', { persist: true }))
    } else {
      // persist: true — a deliberate click is consent, so the backend flips
      // wake_word.enabled in config.yaml (on/off) and the choice sticks for
      // future sessions. Auto-arm (armWakeWord) never passes it.
      await startWakeWord(
        () => request<WakeStartResponse>('wake.start', { persist: true, surface: 'gui', client_capture: true }),
        generation
      )
    }
  } catch (error) {
    const current = $wakeWord.get()

    $wakeWord.set({
      ...current,
      notice: error instanceof Error ? error.message : String(error),
      pending: false
    })
  }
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
export async function resumeWakeAfterVoice(request: WakeRequester = gatewayRequester): Promise<void> {
  // Taken after voice released the microphone: only a newer handoff may invalidate these replies.
  const generation = handoffGeneration

  try {
    await request('wake.resume', {})
  } catch {
    // Older backend without wake.* — nothing to reconcile.
    return
  }

  for (let attempt = 0; attempt < 3; attempt++) {
    // Voice took the microphone again: re-arming now would contend with it.
    if (generation !== handoffGeneration) {
      return
    }

    try {
      const status = await request<WakeStatusResponse>('wake.status', {
        client_capture: true,
        surface: 'gui'
      })

      if (generation !== handoffGeneration) {
        return
      }

      applyWakeStatus(status)

      // Config says off (or the feature can't run) — off is the correct rest
      // state. A user /wake off during the voice turn stays respected.
      if (!status?.enabled || !status.available) {
        return
      }

      if (status.listening) {
        // Server lease is still armed (e.g. wake.resume after voice).
        // Client PCM was stopped on wake.detected — reattach if needed.
        const mode = (status.capture || '').toLowerCase()

        if (mode === 'client' || mode === 'remote' || mode === 'external') {
          void maybeStartClientCapture(
            { started: true, capture: 'client', frame_length: status.frame_length ?? 1280 },
            generation
          )
        }

        return
      }

      const started = await startWakeWord(
        () => request<WakeStartResponse>('wake.start', { surface: 'gui', client_capture: true }),
        generation
      )

      // Fenced: voice reserved the microphone while the re-arm was in flight.
      if (started === null || started.started) {
        return
      }

      // Another surface holds the mic lease — theirs to keep.
      if (started.reason === 'owned') {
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
  $wakeWord.set(INITIAL_WAKE_WORD_STATE)
}
