import { atom } from 'nanostores'

// Routes Desktop keeps connected for the window's lifetime (store/gateway-persistence).
// A leaf module, so store/gateway can consult it without importing its consumer.
// Counted per route: a route stays kept until every holder has released it.
const kept = new Map<string, number>()
const openedListeners = new Set<() => void>()
const secondaryOpenedListeners = new Set<(connectionId: string) => void>()

/** Secondary connectionIds whose post-connect session refresh is currently in flight (HADESK-234).
 *  Sidebar agent cards use this to show "Loading…" instead of flashing "No chats yet". */
export const $hydratingSecondaryConnections = atom<ReadonlySet<string>>(new Set())

export function markSecondaryConnectionsHydrating(ids: Iterable<string>): void {
  const current = $hydratingSecondaryConnections.get()
  let next: Set<string> | null = null

  for (const id of ids) {
    if (id && !current.has(id)) {
      next ??= new Set(current)
      next.add(id)
    }
  }

  if (next) {
    $hydratingSecondaryConnections.set(next)
  }
}

export function clearSecondaryConnectionsHydrating(ids?: Iterable<string>): void {
  const current = $hydratingSecondaryConnections.get()

  if (current.size === 0) {
    return
  }

  if (!ids) {
    $hydratingSecondaryConnections.set(new Set())

    return
  }

  let next: Set<string> | null = null

  for (const id of ids) {
    if (current.has(id)) {
      next ??= new Set(current)
      next.delete(id)
    }
  }

  if (next) {
    $hydratingSecondaryConnections.set(next)
  }
}

const routeKey = (connectionId: null | string, profile: string) => `${connectionId ?? ''}\u0000${profile}`

/** Keep one route's socket open against every idle-dispose path. Returns the release (idempotent). */
export function keepRoute(connectionId: string, profile: string): () => void {
  const key = routeKey(connectionId, profile)
  kept.set(key, (kept.get(key) ?? 0) + 1)
  let released = false

  return () => {
    if (released) {
      return
    }

    released = true
    const holders = (kept.get(key) ?? 1) - 1

    if (holders > 0) {
      kept.set(key, holders)
    } else {
      kept.delete(key)
    }
  }
}

export function isKeptRoute(connectionId: null | string, profile: string): boolean {
  return kept.has(routeKey(connectionId, profile))
}

/** Fires each time a kept route's socket opens, first dial or automatic reconnect alike. */
export function onKeptRouteOpened(handler: () => void): () => void {
  openedListeners.add(handler)

  return () => openedListeners.delete(handler)
}

export function keptRouteOpened(connectionId: null | string, profile: string): void {
  secondaryRouteOpened(connectionId)

  if (isKeptRoute(connectionId, profile)) {
    openedListeners.forEach(handler => handler())
  }
}

/** Fires when any secondary connection's socket opens (kept or on-demand), carrying its connectionId. */
export function onSecondaryRouteOpened(handler: (connectionId: string) => void): () => void {
  secondaryOpenedListeners.add(handler)

  return () => secondaryOpenedListeners.delete(handler)
}

export function secondaryRouteOpened(connectionId: null | string): void {
  const id = connectionId?.trim()

  if (!id) {
    return
  }

  secondaryOpenedListeners.forEach(handler => handler(id))
}
