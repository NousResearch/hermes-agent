import { createHash } from 'node:crypto'

interface DispatchRoute {
  authMode?: string | null
  baseUrl?: string | null
  connectionId?: string | null
  gatewayEndpoint?: unknown
  headers?: Record<string, string>
  remoteKind?: string | null
  token?: string | null
}

function dispatchRouteKey(connection: DispatchRoute): string | null {
  // Match joinBackendApiUrl, preserving path prefixes and SSH forward ports. A native
  // gateway grant is profile-specific and cannot be inferred from the remote credentials.
  const url = connection.baseUrl?.replace(/\/+$/, '')

  if (!url || connection.gatewayEndpoint) {
    return null
  }

  // OAuth can use a connection-private cookie jar. Keep all credentials out of map keys.
  const { authMode, connectionId, headers, remoteKind, token } = connection
  const partition = authMode === 'oauth' ? connectionId : null

  return createHash('sha256')
    .update(JSON.stringify([url, remoteKind, authMode, partition, token, Object.entries(headers ?? {})]))
    .digest('hex')
}

type DispatchRequest = (path: string, options: { timeoutMs: number; freshSocket?: boolean }) => Promise<unknown>
export type CurrentDispatchRequest = () => DispatchRequest | undefined

export interface DispatchProbeOwner {
  connectionId?: string | null
  generation: number
  isCurrent: () => boolean
  key: string | null
  request: DispatchRequest
}

export function createDispatchProbeOwner<TConnection extends DispatchRoute>(
  connection: TConnection,
  isCached: () => boolean,
  probe: (connection: TConnection, ...args: Parameters<DispatchRequest>) => Promise<unknown>
): DispatchProbeOwner {
  const routeKey = dispatchRouteKey(connection)

  return {
    connectionId: connection.connectionId,
    generation: ++attemptSequence,
    isCurrent: () => isCached() && dispatchRouteKey(connection) === routeKey,
    // OAuth resolves a bearer or cookie at request time. Even the same connection ID
    // can change identity mid-probe, so its route key can check edits but not share a verdict.
    key: connection.authMode === 'oauth' ? null : routeKey,
    request: (path, options) => probe(connection, path, options)
  }
}

// Order validations when they start, not when their sockets finally answer.
// A delayed pre-login success must not mask a newer post-logout failure.
let attemptSequence = 0
const dispatchAnswers = new WeakMap<object, number>()

export const lastDispatchAnswer = (descriptor: object) => dispatchAnswers.get(descriptor) ?? 0

export function recordDispatchAnswer(descriptor: object, owner: DispatchProbeOwner): void {
  dispatchAnswers.set(descriptor, Math.max(lastDispatchAnswer(descriptor), owner.generation))
}

interface DispatchFlight {
  startedAfter: number
  owners: DispatchProbeOwner[]
  pending: Promise<void>
}

// A later foreground dispatch must be able to supersede a stalled detached confirmation.
const flights = {
  dispatch: new Map<string, DispatchFlight>(),
  fullWindow: new Map<string, DispatchFlight>()
}

/** Share only a liveness verdict, never a descriptor or its retire/reconnect path. */
export function shareDispatchProbe(
  phase: keyof typeof flights,
  owner: DispatchProbeOwner,
  run: (currentRequest: CurrentDispatchRequest) => Promise<void>,
  lastAnswer = 0
): Promise<void> {
  const { key } = owner

  if (!key) {
    return run(() => (owner.isCurrent() ? owner.request : undefined))
  }

  const dispatches = flights[phase]
  const existing = dispatches.get(key)

  // Pool entries can already be gone while teardown is still draining, before cache eviction.
  if (existing && existing.startedAfter >= lastAnswer && existing.owners.some(item => item.isCurrent())) {
    existing.owners.push(owner)

    return existing.pending
  }

  // Re-select both the descriptor and its transport before each request. The leader
  // may disappear during the pause or while /api/health is pending on an old gateway.
  const startedAfter = attemptSequence
  const owners = [owner]

  const pending = run(() => owners.find(item => item.isCurrent())?.request).finally(() => {
    if (dispatches.get(key)?.pending === pending) {
      dispatches.delete(key)
    }
  })

  dispatches.set(key, { owners, pending, startedAfter })

  return pending
}

/** A same-URL credential edit or a recycled id must not inherit an outstanding probe. */
export function forgetDispatchProbes(connectionId: string): void {
  for (const dispatches of Object.values(flights)) {
    for (const [key, flight] of dispatches) {
      if (flight.owners.some(owner => owner.connectionId === connectionId)) {
        dispatches.delete(key)
      }
    }
  }
}
