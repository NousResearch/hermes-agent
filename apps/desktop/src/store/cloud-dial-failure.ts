import { atom } from 'nanostores'

import { cloudRealFailureReason } from '@/lib/cloud-cold-start'
import { $connectionsRegistry } from '@/store/connection-registry-state'

/**
 * The real failure (not a cold start, not a sign-in refusal) the user's own dial of a Hermes Cloud
 * machine last met, by saved row id: a stopped machine, lost access, an update it needs. While one
 * stands, that machine reads as what it is (machine-status.ts), never "Connected", and nothing
 * redials it on its own; the user's next open or Reconnect clears it and tries again.
 */
export const $cloudDialFailures = atom<Readonly<Record<string, string>>>({})

export function noteCloudDialFailure(connectionId: null | string | undefined, error: unknown): void {
  if (!connectionId) {
    return
  }

  const current = $cloudDialFailures.get()
  const message = error ? (error instanceof Error ? error.message : String(error)) : null

  if (message === null) {
    if (connectionId in current) {
      const { [connectionId]: _cleared, ...rest } = current
      $cloudDialFailures.set(rest)
    }

    return
  }

  $cloudDialFailures.set({ ...current, [connectionId]: message })
}

export function cloudDialFailure(connectionId: null | string | undefined): null | string {
  return connectionId ? ($cloudDialFailures.get()[connectionId] ?? null) : null
}

/** One dial of saved row *connectionId* settled (*err* null = it opened). For a Hermes Cloud row, a
 *  REAL failure (`cloudRealFailureReason`: stopped, access lost) is recorded with its reason; any
 *  other outcome (opened, asleep, waking, refused, unserved) clears it, since the machine answered
 *  as available. Returns whether a real failure now stands: that machine waits on the user, so
 *  nothing redials it in the background. Every Cloud dial (the window's own, a secondary socket)
 *  records through here, so every surface reads the same failure. */
export function noteCloudRowDialOutcome(connectionId: null | string | undefined, err: unknown): boolean {
  const cloud = $connectionsRegistry.get()?.connections.some(row => row.id === connectionId && row.cloudMachineId)

  if (!cloud) {
    return false
  }

  const reason = err ? cloudRealFailureReason(err) : null
  noteCloudDialFailure(connectionId, reason)

  return reason !== null
}
