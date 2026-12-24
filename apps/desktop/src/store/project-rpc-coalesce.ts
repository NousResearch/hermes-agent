import { $gateway } from './gateway'
import { $gatewayBootGeneration, $projectsChangeTick } from './live-sync'

/** Short-lived in-flight + settled coalescer for `projects.list` and `projects.tree` RPCs.
 *
 *  Both `store/projects.ts` (driven by `useBackgroundSync` on `projects.changed` / `wake` /
 *  `PortalSidebar`'s 1.2 s timer) and `store/portal-projects-sync.ts` (driven by
 *  `useSyncPortalBackendProjects` on `$projects` updates and its 800 ms `$projectsChangeTick`
 *  debounce) issue identical `projects.list` and `projects.tree` RPCs for the same owner within
 *  ~100–1,200 ms. Sharing the in-flight promise and the settled payload for a brief window tagged
 *  with `(bootGeneration, projectsChangeTick)` turns those duplicate `~88 KB` reads into one RPC
 *  while guaranteeing a fresh read on every new `projects.changed`, reconnect, or explicit
 *  invalidation (mutations, structural `sessions.changed`). */
const MAX_SETTLED_ENTRIES = 64

type ProjectsRpcMethod = 'projects.list' | 'projects.tree'

interface SettledEntry {
  settledAt: number
  value: unknown
}

const inFlight = new Map<string, Promise<unknown>>()
const settled = new Map<string, SettledEntry>()
const gatewayIds = new WeakMap<object, number>()
let nextGatewayId = 1

function gatewayTagFor(gw: null | object): number {
  if (!gw) {
    return 0
  }

  let id = gatewayIds.get(gw)

  if (id === undefined) {
    id = nextGatewayId++
    gatewayIds.set(gw, id)
  }

  return id
}

function stableParamsKey(params: Record<string, unknown>): string {
  const keys = Object.keys(params).sort()

  return JSON.stringify(keys.map(k => [k, params[k]]))
}

export function projectsRpcOwnerKey(connectionId: null | string | undefined, profile: null | string | undefined): string {
  const conn = !connectionId || connectionId === 'local' ? 'local' : connectionId

  return `${conn}\u0001${profile || 'default'}`
}

export function invalidateProjectsRpcCoalesce(ownerKeyPrefix?: string): void {
  if (!ownerKeyPrefix) {
    settled.clear()
    inFlight.clear()

    return
  }

  for (const key of [...settled.keys()]) {
    if (key.startsWith(`${ownerKeyPrefix}\u0000`)) {
      settled.delete(key)
    }
  }

  for (const key of [...inFlight.keys()]) {
    if (key.startsWith(`${ownerKeyPrefix}\u0000`)) {
      inFlight.delete(key)
    }
  }
}

/** Drop settled and in-flight `projects.tree` coalescer entries across every
 *  profile (including `'all'`) for a connection after structural `sessions.changed`
 *  or deletion notices, so a pre-delete cached tree cannot be replayed. */
export function invalidateProjectsTreeForConnection(connectionId?: null | string): void {
  const conn = connectionId === undefined ? null : !connectionId || connectionId === 'local' ? 'local' : connectionId
  const matches = (key: string) =>
    key.includes('\u0000projects.tree\u0000') && (conn === null || key.startsWith(`${conn}\u0001`))

  for (const key of [...settled.keys()]) {
    if (matches(key)) {
      settled.delete(key)
    }
  }

  for (const key of [...inFlight.keys()]) {
    if (matches(key)) {
      inFlight.delete(key)
    }
  }
}

/** Drop all settled and in-flight `projects.list` and `projects.tree` coalescer
 *  entries across every profile (including `'all'`) for a connection after a local
 *  project mutation (before optimistic update and on settle/rollback). */
export function invalidateProjectsRpcForConnection(connectionId?: null | string): void {
  const conn = connectionId === undefined ? null : !connectionId || connectionId === 'local' ? 'local' : connectionId

  for (const key of [...settled.keys()]) {
    if (conn === null || key.startsWith(`${conn}\u0001`)) {
      settled.delete(key)
    }
  }

  for (const key of [...inFlight.keys()]) {
    if (conn === null || key.startsWith(`${conn}\u0001`)) {
      inFlight.delete(key)
    }
  }
}

export function coalescedProjectsRpc<T>(
  ownerKey: string,
  method: ProjectsRpcMethod,
  params: Record<string, unknown>,
  run: () => Promise<T>,
  maxAgeMs = 0,
  gatewayRef: null | object = $gateway?.get?.() ?? null
): Promise<T> {
  const gwTag = gatewayTagFor(gatewayRef)

  if (gwTag === 0) {
    return run()
  }

  const bootGeneration = $gatewayBootGeneration.get()
  const projectsTick = $projectsChangeTick.get()
  const key = `${ownerKey}\u0000${gwTag}\u0000${bootGeneration}\u0000${projectsTick}\u0000${method}\u0000${stableParamsKey(params)}`
  const now = Date.now()

  if (maxAgeMs > 0 && gwTag !== 0) {
    const cached = settled.get(key)

    if (cached && now - cached.settledAt <= maxAgeMs) {
      return Promise.resolve(cached.value as T)
    }

    const pending = inFlight.get(key)

    if (pending) {
      return pending as Promise<T>
    }
  }

  // Drop any older settled payload as soon as a fresh request starts so a
  // concurrent passive follower joins the newer in-flight RPC instead of reading
  // the pre-refresh entry.
  settled.delete(key)

  let raw: Promise<T>

  try {
    raw = Promise.resolve(run())
  } catch (error) {
    return Promise.reject(error)
  }

  const promise = raw
    .then(value => {
      if (gwTag !== 0 && inFlight.get(key) === promise) {
        settled.delete(key)
        settled.set(key, { settledAt: Date.now(), value })

        if (settled.size > MAX_SETTLED_ENTRIES) {
          const oldest = settled.keys().next().value

          if (oldest !== undefined) {
            settled.delete(oldest)
          }
        }
      }

      return value
    })
    .finally(() => {
      if (inFlight.get(key) === promise) {
        inFlight.delete(key)
      }
    })

  if (gwTag !== 0) {
    inFlight.set(key, promise)
  }

  return promise
}
