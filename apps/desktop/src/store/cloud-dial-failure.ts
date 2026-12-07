import { atom } from 'nanostores'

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
