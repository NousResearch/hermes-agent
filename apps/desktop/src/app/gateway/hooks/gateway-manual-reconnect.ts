import { translateNow } from '@/i18n'
import { hostHas } from '@/lib/host-capabilities'
import { RECONNECT_ATTEMPT_TIMEOUT_MS, withTimeout } from '@/lib/with-timeout'
import { triggerInPlaceBootRetry } from '@/store/boot'
import type { GatewayReconnectOptions } from '@/store/gateway-reconnect'

import type { WakeRecoveryCoordinator } from './wake-recovery'

export interface ActiveReconnectTracker {
  begin: (id: number) => () => void
  wait: () => Promise<void>
}

export function createActiveReconnectTracker(): ActiveReconnectTracker {
  let active: { id: number; promise: Promise<void> } | null = null

  return {
    begin(id) {
      let resolve!: () => void
      const promise = new Promise<void>(done => {
        resolve = done
      })

      active = { id, promise }

      return () => {
        if (active?.id === id) {
          active = null
        }

        resolve()
      }
    },
    async wait() {
      await active?.promise
    }
  }
}

export interface GatewayReconnectDeps {
  activeProfile: () => string
  attemptPrimaryManualReconnect: (profile: string) => Promise<void>
  clearBootRetryTimer: () => void
  clearReconnectTimer: () => void
  closeActiveSecondary: () => void
  closePrimaryManual: () => void
  ensureActiveSecondaryOpen: () => Promise<unknown>
  gatewayOpen: () => boolean
  isBootCompleted: () => boolean
  isBootFailed: () => boolean
  isCancelled: () => boolean
  isPrimaryActive: () => boolean
  isSwitching: () => boolean
  resetBootstrap?: () => Promise<unknown>
  resetPrimaryReauth: () => void
  resetReconnectBackoff: () => void
  waitForActiveReconnect: () => Promise<void>
  wakeRecovery: WakeRecoveryCoordinator
}

async function retryIncompleteBoot(deps: GatewayReconnectDeps): Promise<void> {
  deps.clearBootRetryTimer()

  // A failed local boot latches `backendStartFailure` in main; clear it before
  // re-running boot so manual Reconnect actually re-ensures instead of replaying
  // the latched failure (mirrors BootFailureOverlay's Retry — #164424).
  if (deps.isBootFailed() && hostHas('gatewayManagement') && deps.resetBootstrap) {
    await withTimeout(deps.resetBootstrap(), RECONNECT_ATTEMPT_TIMEOUT_MS, 'Timed out resetting backend startup state')
  }

  if (!triggerInPlaceBootRetry()) {
    throw new Error(translateNow('boot.errors.desktopBootFailed'))
  }
}

async function runRestartFollowthrough(deps: GatewayReconnectDeps): Promise<void> {
  if (deps.gatewayOpen()) {
    const outcome = await deps.wakeRecovery.probeLiveness()

    if (outcome.status !== 'dead') {
      return
    }

    if (deps.wakeRecovery.consumeForceClose(outcome.token)) {
      deps.closePrimaryManual()
    } else if (!deps.wakeRecovery.isRouteCurrent(outcome.token) || deps.gatewayOpen()) {
      return
    }
  }

  if (deps.isCancelled() || deps.isSwitching()) {
    return
  }

  deps.clearReconnectTimer()
  deps.resetReconnectBackoff()

  if (deps.wakeRecovery.isReconnecting()) {
    deps.wakeRecovery.noteWakeWhileReconnecting('manual')

    return
  }

  await deps.attemptPrimaryManualReconnect(deps.activeProfile())
}

async function runManualPrimaryReconnect(deps: GatewayReconnectDeps): Promise<void> {
  deps.resetPrimaryReauth()
  deps.closePrimaryManual()
  deps.clearReconnectTimer()
  deps.resetReconnectBackoff()

  if (deps.wakeRecovery.isReconnecting()) {
    deps.wakeRecovery.noteWakeWhileReconnecting('manual')
    await deps.waitForActiveReconnect()

    return
  }

  await deps.attemptPrimaryManualReconnect(deps.activeProfile())
}

/**
 * Execute a `reconnectGateway()` request on behalf of `useGatewayBoot`.
 * Manual calls never silently no-op: an incomplete boot triggers an in-place
 * boot retry, an active switch rejects with a localized message, and an
 * in-flight background reconnect is awaited instead of returning immediately.
 */
export async function executeGatewayReconnect(
  deps: GatewayReconnectDeps,
  options?: GatewayReconnectOptions
): Promise<void> {
  const isManual = options?.source !== 'restart-followthrough'

  if (deps.isCancelled()) {
    if (isManual) {
      throw new Error('Gateway reconnect is unavailable')
    }

    return
  }

  if (deps.isSwitching()) {
    if (isManual) {
      throw new Error(translateNow('boot.errors.reconnectSwitchInFlight'))
    }

    return
  }

  if (!deps.isBootCompleted()) {
    if (isManual) {
      await retryIncompleteBoot(deps)
    }

    return
  }

  if (!deps.isPrimaryActive()) {
    deps.closeActiveSecondary()

    if (!(await deps.ensureActiveSecondaryOpen())) {
      throw new Error('Hermes gateway is not connected')
    }

    return
  }

  if (isManual) {
    await runManualPrimaryReconnect(deps)

    return
  }

  await runRestartFollowthrough(deps)
}
