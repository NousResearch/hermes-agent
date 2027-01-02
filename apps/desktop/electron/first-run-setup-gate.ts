import { assertLocalBackendAllowed, isLightVariant, isRemoteOnly } from './install-stamp'

export type LocalSetupKind = 'none' | 'installed' | 'bundled'

export interface FirstRunSetupBackend {
  activeRoot?: string
  kind?: string
  platform?: string
  /** What the local setup card represents: 'none' = installer offer, the rest = use existing. */
  local?: LocalSetupKind
}

interface FirstRunSetupGateOptions {
  hideChoice?: () => void
  log?: (message: string) => void
  onChosen?: () => void
  onStuck?: (backend: FirstRunSetupBackend, stuckAfterMs: number) => void
  promptChoice?: (backend: FirstRunSetupBackend) => void
  stuckAfterMs?: number
}

export type FirstRunSetupDecision = 'continue-local' | 'remote-applied' | 'reset'

/** Setup starts in the main window, but a second Light window can be showing it too. */
export const reachesEveryWindow = (eventType: string): boolean =>
  eventType === 'dismissed' || (eventType === 'setup-choice' && isLightVariant())

export function createFirstRunSetupGate({
  hideChoice,
  log,
  onChosen,
  onStuck,
  promptChoice,
  stuckAfterMs = 120000
}: FirstRunSetupGateOptions = {}) {
  let localBootstrapConfirmed = false
  let localGatewayWasReady = false

  let waiter: {
    promise: Promise<FirstRunSetupDecision>
    resolve: (decision: FirstRunSetupDecision) => void
  } | null = null

  let stuckTimer: ReturnType<typeof setTimeout> | null = null

  const clearStuckTimer = () => {
    if (stuckTimer) {
      clearTimeout(stuckTimer)
      stuckTimer = null
    }
  }

  const armStuckTimer = (backend: FirstRunSetupBackend) => {
    clearStuckTimer()

    if (!Number.isFinite(stuckAfterMs) || stuckAfterMs <= 0 || typeof log !== 'function') {
      return
    }

    stuckTimer = setTimeout(() => {
      onStuck?.(backend, stuckAfterMs)
      log(
        `[bootstrap] still waiting for first-run setup choice after ${Math.round(stuckAfterMs / 1000)}s ` +
          `(platform=${backend?.platform || 'unknown'})`
      )
    }, stuckAfterMs)

    if (typeof stuckTimer.unref === 'function') {
      stuckTimer.unref()
    }
  }

  // A failed probe during reconnect does not undo a successful local boot. Every
  // installer entry (primary, secondary profiles, gateway restarts) asks this first:
  // never wait for setup or reuse consent from an earlier first-run install.
  const refuseReinstallAfterReady = (backend?: FirstRunSetupBackend | null, repairRequested = false) => {
    if (backend?.kind === 'bootstrap-needed' && localGatewayWasReady && !repairRequested) {
      throw new Error('Could not verify the existing local Hermes installation. Retry the gateway connection.')
    }
  }

  const wait = async (backend?: FirstRunSetupBackend | null, repairRequested = false) => {
    if (!isRemoteOnly()) {
      refuseReinstallAfterReady(backend, repairRequested)

      if (backend?.kind !== 'bootstrap-needed' || localBootstrapConfirmed) {
        return 'continue-local' as const
      }
    }

    if (waiter) {
      return waiter.promise
    }

    const choice = backend ?? {}
    promptChoice?.(choice)
    armStuckTimer(choice)

    let resolveWaiter: (decision: FirstRunSetupDecision) => void = () => {}

    const promise = new Promise<FirstRunSetupDecision>(resolve => {
      resolveWaiter = resolve
    })

    waiter = { promise, resolve: resolveWaiter }

    return promise
  }

  const settleWaiter = (decision: FirstRunSetupDecision) => {
    clearStuckTimer()

    if (!waiter) {
      return false
    }

    const activeWaiter = waiter
    waiter = null
    activeWaiter.resolve(decision)

    if (decision !== 'reset') {
      onChosen?.()
    }

    return true
  }

  const continueLocal = () => {
    assertLocalBackendAllowed()
    localBootstrapConfirmed = true
    settleWaiter('continue-local')
  }

  /** Light's setup added a local agent and opens it. False when no setup waits. */
  const openAddedAgent = () => {
    assertLocalBackendAllowed()
    const resumed = settleWaiter('continue-local')

    if (resumed) {
      hideChoice?.()
    }

    return resumed
  }

  const resetForRetry = () => {
    // Reset paths are followed by a renderer reload / fresh startHermes() call.
    // Settle the old boot explicitly so it cannot fall through into local
    // bootstrap and cannot leak a forever-pending connection promise.
    settleWaiter('reset')
  }

  const resetForRepair = () => {
    resetForRetry()
    localBootstrapConfirmed = false
  }

  const abandonForRemoteApply = () => {
    // Resume the gated startHermes() with an explicit remote decision. The
    // caller re-resolves the newly-persisted remote config instead of falling
    // through into local bootstrap or leaking the original connection promise.
    const resumedWaiter = settleWaiter('remote-applied')

    if (!resumedWaiter) {
      return false
    }

    localBootstrapConfirmed = false
    hideChoice?.()

    return true
  }

  const isLocalBootstrapConfirmed = () => localBootstrapConfirmed
  const hasWaiter = () => Boolean(waiter)

  const markLocalGatewayReady = () => {
    localGatewayWasReady = true
  }

  const wasLocalGatewayReady = () => localGatewayWasReady

  return {
    abandonForRemoteApply,
    continueLocal,
    hasWaiter,
    isLocalBootstrapConfirmed,
    markLocalGatewayReady,
    openAddedAgent,
    refuseReinstallAfterReady,
    resetForRepair,
    resetForRetry,
    wait,
    wasLocalGatewayReady
  }
}
