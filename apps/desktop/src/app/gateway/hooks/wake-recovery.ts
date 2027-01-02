import {
  decideLivenessForceClose,
  JsonRpcGatewayError,
  LIVENESS_PROBE_TIMEOUT_MS,
  LIVENESS_REPROBE_DELAY_MS
} from '@hermes/shared'

// Paired browser tab-wake events (visibilitychange followed by focus) fire within the same wake
// gesture; coalescing prevents a freshly launched wake dial from queueing an immediate back-to-back retry.
const PAIRED_WAKE_COALESCE_MS = 250

export type ReconnectAttemptSource = 'backoff' | 'manual' | 'request' | 'wake'

/** A manual reconnect is the user's own open: it may re-ask a refused Cloud sign-in (main parks
 *  every other dial behind the Sign in again prompt). */
export function userWakeOpts(source: ReconnectAttemptSource): { wake: true } | undefined {
  return source === 'manual' ? { wake: true } : undefined
}

export type WakeSignalSource = 'focus' | 'manual' | 'online' | 'power-resume' | 'visibility'

export interface PrimaryDialOutcome {
  readonly connected: boolean
  readonly reauthError: unknown
}

export interface LivenessProbeToken {
  readonly routeEpoch: number
  readonly socketGeneration: number
}

export type LivenessProbeOutcome =
  | { readonly status: 'alive'; readonly token: LivenessProbeToken }
  | { readonly status: 'dead'; readonly token: LivenessProbeToken }
  | { readonly status: 'deferred'; readonly token: LivenessProbeToken }
  | { readonly status: 'stale'; readonly token: LivenessProbeToken }

export interface ReconnectAttemptToken {
  readonly id: number
  readonly routeEpoch: number
  readonly source: ReconnectAttemptSource
  readonly startedAt: number
}

export type ReconnectFinishAction = 'backoff' | 'none' | 'prompt'

export interface WakeRecoveryOptions {
  canProbe: () => boolean
  canReconnect: (source?: ReconnectAttemptSource) => boolean
  getWorkingSessionCount: () => number
  onReprobeForceClose: () => void
  probe: () => Promise<unknown>
}

export interface WakeRecoveryCoordinator {
  awaitActiveDial: () => Promise<PrimaryDialOutcome> | null
  beginReconnectAttempt: (source?: ReconnectAttemptSource) => null | ReconnectAttemptToken
  consumeForceClose: (token: LivenessProbeToken) => boolean
  dispose: () => void
  finishReconnectAttempt: (token: ReconnectAttemptToken) => ReconnectFinishAction
  isReconnecting: () => boolean
  isRouteCurrent: (token: { readonly routeEpoch: number }) => boolean
  noteRouteChange: () => void
  noteSocketClosed: () => void
  noteSocketOpen: () => void
  noteWakeWhileReconnecting: (source: WakeSignalSource) => boolean
  probeLiveness: (source?: WakeSignalSource) => Promise<LivenessProbeOutcome>
  settleReconnectDial: (token: ReconnectAttemptToken, outcome: PrimaryDialOutcome) => void
}

export interface PrimaryRecoveryHandlerOptions<TGateway> {
  gateway: TGateway
  getReauthError: () => unknown
  isOpen: () => boolean
  isUnavailable: () => boolean
  startRequestReconnect: () => void
  wakeRecovery: Pick<WakeRecoveryCoordinator, 'awaitActiveDial' | 'isReconnecting'>
}

export function createPrimaryRecoveryHandler<TGateway>({
  gateway,
  getReauthError,
  isOpen,
  isUnavailable,
  startRequestReconnect,
  wakeRecovery
}: PrimaryRecoveryHandlerOptions<TGateway>): () => Promise<{ gateway: TGateway | null; reauthError: unknown }> {
  return async () => {
    if (isOpen()) {
      return { gateway, reauthError: null }
    }

    if (isUnavailable()) {
      return { gateway: null, reauthError: null }
    }

    const reauthError = getReauthError()

    if (reauthError) {
      return { gateway: null, reauthError }
    }

    let dial = wakeRecovery.awaitActiveDial()

    if (!dial) {
      if (wakeRecovery.isReconnecting()) {
        return { gateway: null, reauthError: null }
      }

      startRequestReconnect()
      dial = wakeRecovery.awaitActiveDial()
    }

    if (!dial) {
      return { gateway: null, reauthError: null }
    }

    const outcome = await dial

    return {
      gateway: outcome.connected && !isUnavailable() ? gateway : null,
      reauthError: outcome.reauthError
    }
  }
}

/** Call `desktop.revalidateConnection` with bounded timeout, forcing cache drop on auth recovery. */
export function revalidateGatewayDescriptor(
  revalidateConnection:
    | ((opts?: { connectionId?: null | string; force?: boolean; primary?: boolean }) => Promise<unknown>)
    | undefined,
  options: { connectionId?: null | string; force?: boolean; primary?: boolean } = {}
): Promise<unknown> {
  if (!revalidateConnection) {
    return Promise.resolve()
  }

  return options.force
    ? revalidateConnection({ connectionId: options.connectionId ?? null, force: true, primary: options.primary })
    : revalidateConnection()
}

/** Join any in-flight primary reconnect dial instead of returning while revalidation/dial is pending.
 *  Returns `'done'` when the caller should stop (aborted, reauth surfaced, or already connected
 *  without needing a forced descriptor reset), or `'redial'` when a fresh manual dial should run. */
export async function joinInFlightPrimaryReconnect(
  wakeRecovery: Pick<WakeRecoveryCoordinator, 'awaitActiveDial' | 'isReconnecting'>,
  options: { forceRevalidate?: boolean; isCurrent: () => boolean }
): Promise<'done' | 'redial'> {
  while (wakeRecovery.isReconnecting()) {
    const activeDial = wakeRecovery.awaitActiveDial()

    if (!activeDial) {
      break
    }

    const outcome = await activeDial

    if (!options.isCurrent()) {
      return 'done'
    }

    if (outcome.reauthError || (outcome.connected && !options.forceRevalidate)) {
      return 'done'
    }
  }

  return options.isCurrent() ? 'redial' : 'done'
}

function tokensMatch(a: LivenessProbeToken, b: LivenessProbeToken): boolean {
  return a.socketGeneration === b.socketGeneration && a.routeEpoch === b.routeEpoch
}

function isPairedTabWakeSignal(source: WakeSignalSource): boolean {
  return source === 'focus' || source === 'visibility'
}

export function createWakeRecovery(options: WakeRecoveryOptions): WakeRecoveryCoordinator {
  let socketGeneration = 0
  let routeEpoch = 0
  let consecutiveFailures = 0
  let reprobeTimer: null | ReturnType<typeof setTimeout> = null
  let reprobeToken: LivenessProbeToken | null = null

  let inFlightProbe: {
    strongEvidence: boolean
    id: number
    promise: Promise<LivenessProbeOutcome>
    token: LivenessProbeToken
  } | null = null

  let nextProbeId = 0
  let consumedForceCloseToken: LivenessProbeToken | null = null

  let activeAttempt: null | ReconnectAttemptToken = null
  let activeDial: {
    attemptId: number
    promise: Promise<PrimaryDialOutcome>
    resolve: (outcome: PrimaryDialOutcome) => void
  } | null = null
  let nextAttemptId = 0
  let pendingWakeNudgeRouteEpoch: null | number = null

  const clearActiveDial = (outcome: PrimaryDialOutcome, attemptId?: number) => {
    if (!activeDial || (attemptId !== undefined && activeDial.attemptId !== attemptId)) {
      return
    }

    const { resolve } = activeDial
    activeDial = null
    resolve(outcome)
  }

  const currentToken = (): LivenessProbeToken => ({ routeEpoch, socketGeneration })

  const isTokenCurrent = (token: LivenessProbeToken): boolean =>
    token.socketGeneration === socketGeneration && token.routeEpoch === routeEpoch

  const isRouteCurrent = (token: { readonly routeEpoch: number }): boolean => token.routeEpoch === routeEpoch

  const clearReprobeTimer = () => {
    if (reprobeTimer !== null) {
      clearTimeout(reprobeTimer)
      reprobeTimer = null
    }

    reprobeToken = null
  }

  const resetLivenessState = () => {
    consecutiveFailures = 0
    clearReprobeTimer()
    inFlightProbe = null
    consumedForceCloseToken = null
  }

  const consumeForceClose = (token: LivenessProbeToken): boolean => {
    if (!isTokenCurrent(token) || !options.canProbe()) {
      return false
    }

    if (consumedForceCloseToken && tokensMatch(consumedForceCloseToken, token)) {
      return false
    }

    consumedForceCloseToken = token

    return true
  }

  const scheduleReprobe = (token: LivenessProbeToken) => {
    if (!isTokenCurrent(token) || !options.canProbe()) {
      return
    }

    if (reprobeTimer !== null && reprobeToken && tokensMatch(reprobeToken, token)) {
      return
    }

    clearReprobeTimer()
    reprobeToken = token
    reprobeTimer = setTimeout(() => {
      const scheduledToken = reprobeToken

      reprobeTimer = null
      reprobeToken = null

      if (!scheduledToken || !isTokenCurrent(scheduledToken) || !options.canProbe()) {
        return
      }

      void runProbe(scheduledToken, true).then(outcome => {
        if (outcome.status === 'dead' && consumeForceClose(outcome.token)) {
          options.onReprobeForceClose()
        }
      })
    }, LIVENESS_REPROBE_DELAY_MS)
  }

  const settleProbeFailure = (
    token: LivenessProbeToken,
    probeErr: unknown,
    strongEvidence: boolean
  ): LivenessProbeOutcome => {
    if (!isTokenCurrent(token) || !options.canProbe()) {
      return { status: 'stale', token }
    }

    // Backends older than gateway.ping answer -32601, which proves the socket is alive.
    if (probeErr instanceof JsonRpcGatewayError && probeErr.code === -32601) {
      consecutiveFailures = 0
      clearReprobeTimer()

      return { status: 'alive', token }
    }

    consecutiveFailures += 1

    // Focus and visibility only say the user came back, so silence is as inconclusive as it is mid-turn:
    // a gateway busy with a branch or a large resume counts no working session. They get the same one
    // re-probe before the close, which a tab whose socket died in its sleep still needs.
    const workingSessionCount = options.getWorkingSessionCount()

    const decision = decideLivenessForceClose({
      consecutiveFailures,
      workingSessionCount: strongEvidence ? workingSessionCount : Math.max(1, workingSessionCount)
    })

    if (!decision.close) {
      scheduleReprobe(token)

      return { status: 'deferred', token }
    }

    consecutiveFailures = 0
    clearReprobeTimer()

    return { status: 'dead', token }
  }

  const runProbe = (token: LivenessProbeToken, strongEvidence: boolean): Promise<LivenessProbeOutcome> => {
    if (!isTokenCurrent(token) || !options.canProbe()) {
      return Promise.resolve({ status: 'stale', token })
    }

    if (inFlightProbe && tokensMatch(inFlightProbe.token, token)) {
      if (strongEvidence) {
        inFlightProbe.strongEvidence = true
      }

      return inFlightProbe.promise
    }

    const probeId = (nextProbeId += 1)
    let settled = false

    const entry = {
      strongEvidence,
      id: probeId,
      promise: null as unknown as Promise<LivenessProbeOutcome>,
      token
    }

    entry.promise = (async (): Promise<LivenessProbeOutcome> => {
      try {
        await options.probe()

        if (!isTokenCurrent(token) || !options.canProbe()) {
          return { status: 'stale', token }
        }

        consecutiveFailures = 0
        clearReprobeTimer()

        return { status: 'alive', token }
      } catch (probeErr) {
        return settleProbeFailure(token, probeErr, entry.strongEvidence)
      } finally {
        settled = true

        if (inFlightProbe?.id === probeId) {
          inFlightProbe = null
        }
      }
    })()

    if (!settled) {
      inFlightProbe = entry
    }

    return entry.promise
  }

  // A gateway that answers nobody keeps its probe pending. A caller waiting to go on (the reconnect
  // after a restart, which later clicks join) hears "not dead" after twice the ping budget; the verdict
  // still closes the socket when it comes.
  const boundedProbe = (token: LivenessProbeToken): Promise<LivenessProbeOutcome> => {
    const verdict = runProbe(token, true)

    return new Promise(resolve => {
      const timer = setTimeout(() => {
        resolve({ status: 'deferred', token })
        void verdict.then(outcome => {
          if (outcome.status === 'dead' && consumeForceClose(outcome.token)) {
            options.onReprobeForceClose()
          }
        })
      }, LIVENESS_PROBE_TIMEOUT_MS * 2)

      void verdict.then(outcome => {
        clearTimeout(timer)
        resolve(outcome)
      })
    })
  }

  const probeLiveness = (source: WakeSignalSource = 'manual'): Promise<LivenessProbeOutcome> => {
    const token = currentToken()
    const strongEvidence = !isPairedTabWakeSignal(source)

    if (!options.canProbe()) {
      return Promise.resolve({ status: 'stale', token })
    }

    if (inFlightProbe && tokensMatch(inFlightProbe.token, token)) {
      return source === 'manual' ? boundedProbe(token) : runProbe(token, strongEvidence)
    }

    if (reprobeTimer !== null && reprobeToken && tokensMatch(reprobeToken, token)) {
      return Promise.resolve({ status: 'deferred', token })
    }

    return source === 'manual' ? boundedProbe(token) : runProbe(token, strongEvidence)
  }

  const beginReconnectAttempt = (source: ReconnectAttemptSource = 'backoff'): null | ReconnectAttemptToken => {
    if (activeAttempt !== null || !options.canReconnect(source)) {
      return null
    }

    activeAttempt = {
      id: (nextAttemptId += 1),
      routeEpoch,
      source,
      startedAt: Date.now()
    }

    let resolveDial!: (outcome: PrimaryDialOutcome) => void

    const promise = new Promise<PrimaryDialOutcome>(resolve => {
      resolveDial = resolve
    })

    activeDial = {
      attemptId: activeAttempt.id,
      promise,
      resolve: resolveDial
    }

    return activeAttempt
  }

  const settleReconnectDial = (token: ReconnectAttemptToken, outcome: PrimaryDialOutcome) => {
    clearActiveDial(outcome, token.id)
  }

  const awaitActiveDial = (): Promise<PrimaryDialOutcome> | null => activeDial?.promise ?? null

  // Wait out the active attempt's bounded deadline rather than superseding it: a superseded browser
  // ticket mint's late 401 navigates to login before throwing.
  const noteWakeWhileReconnecting = (source: WakeSignalSource): boolean => {
    if (activeAttempt === null || !options.canReconnect()) {
      return false
    }

    if (
      activeAttempt.source === 'wake' &&
      isPairedTabWakeSignal(source) &&
      activeAttempt.routeEpoch === routeEpoch &&
      Date.now() - activeAttempt.startedAt < PAIRED_WAKE_COALESCE_MS
    ) {
      return false
    }

    pendingWakeNudgeRouteEpoch = routeEpoch

    return true
  }

  const finishReconnectAttempt = (token: ReconnectAttemptToken): ReconnectFinishAction => {
    clearActiveDial({ connected: false, reauthError: null }, token.id)

    if (activeAttempt?.id === token.id) {
      activeAttempt = null
    }

    if (!options.canReconnect()) {
      pendingWakeNudgeRouteEpoch = null

      return 'none'
    }

    const runPromptRetry =
      pendingWakeNudgeRouteEpoch !== null &&
      pendingWakeNudgeRouteEpoch === routeEpoch &&
      token.routeEpoch === routeEpoch

    pendingWakeNudgeRouteEpoch = null

    return runPromptRetry ? 'prompt' : 'backoff'
  }

  const noteSocketOpen = () => {
    socketGeneration += 1
    pendingWakeNudgeRouteEpoch = null
    resetLivenessState()
  }

  const noteSocketClosed = () => {
    socketGeneration += 1
    resetLivenessState()
  }

  const noteRouteChange = () => {
    routeEpoch += 1
    pendingWakeNudgeRouteEpoch = null
    clearActiveDial({ connected: false, reauthError: null })
    resetLivenessState()
  }

  const dispose = () => {
    socketGeneration += 1
    routeEpoch += 1
    pendingWakeNudgeRouteEpoch = null
    activeAttempt = null
    clearActiveDial({ connected: false, reauthError: null })
    resetLivenessState()
  }

  return {
    awaitActiveDial,
    beginReconnectAttempt,
    consumeForceClose,
    dispose,
    finishReconnectAttempt,
    isReconnecting: () => activeAttempt !== null,
    isRouteCurrent,
    noteRouteChange,
    noteSocketClosed,
    noteSocketOpen,
    noteWakeWhileReconnecting,
    probeLiveness,
    settleReconnectDial
  }
}
