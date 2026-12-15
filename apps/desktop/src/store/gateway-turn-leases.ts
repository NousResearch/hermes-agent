import { gatewayState } from './gateway-registry-state'

// Whole-turn lease bookkeeping keyed by `<route scope>\u0000<session id>`: the timers that settle a
// finished turn's lease and the release callbacks themselves live in the registry state.

export const turnLeaseKey = (scope: string, sessionId: string): string => `${scope}\u0000${sessionId}`

export function cancelTurnLeaseRelease(key: string): void {
  const timers = gatewayState().turnLeaseReleaseTimers
  const timer = timers.get(key)

  if (timer !== undefined) {
    clearTimeout(timer)
    timers.delete(key)
  }
}

export function releaseTurnLeasesForScope(scope: string): void {
  const prefix = `${scope}\u0000`
  const { turnLeaseReleaseTimers, turnLeases } = gatewayState()

  for (const [key, timer] of [...turnLeaseReleaseTimers]) {
    if (key.startsWith(prefix)) {
      clearTimeout(timer)
      turnLeaseReleaseTimers.delete(key)
    }
  }

  for (const [key, release] of [...turnLeases]) {
    if (key.startsWith(prefix)) {
      release()
    }
  }
}
