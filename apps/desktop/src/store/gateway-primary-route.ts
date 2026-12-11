import { atom } from 'nanostores'

/** The window primary socket's own route, whichever gateway is in front. */
export interface PrimaryGatewayRoute {
  /** Registry source the primary socket serves, when known. */
  connectionId: null | string
  /** `baseUrl` of the primary descriptor, when the socket published one. */
  baseUrl?: null | string
  /** Resolved mode of the primary's descriptor: a `local` primary is ONE
   *  `hermes serve --profile <primary>` child and can never stand in for a
   *  pooled profile's own backend. */
  mode: 'local' | 'remote' | null
  /** Listen port of the primary descriptor, when the socket published one. */
  port?: null | number
}

/** True when `conn` is the local primary's own process.
 *
 *  A re-ensure can hand back that process without `sharedPrimary` (main now
 *  thinks the caller's profile IS the primary). A second socket to it joins
 *  the same fan-out and, on this desktop, overflows the renderer stack.
 *  A pooled profile on another port or URL still needs its own socket. An
 *  unknown primary endpoint fails closed: guessing would mint on the wrong
 *  owner. */
export function primaryRouteFields(
  connectionId: null | string,
  mode: 'local' | 'remote' | null,
  endpoint?: { baseUrl?: string; port?: number } | null
): PrimaryGatewayRoute {
  return {
    baseUrl: String(endpoint?.baseUrl ?? '').trim() || null,
    connectionId,
    mode,
    port: typeof endpoint?.port === 'number' ? endpoint.port : null
  }
}

export function sameLocalPrimaryEndpoint(
  primary: PrimaryGatewayRoute,
  conn: { baseUrl?: string; mode?: string; port?: number } | null | undefined
): boolean {
  if (primary.mode !== 'local' || conn?.mode !== 'local') {
    return false
  }

  const primaryUrl = String(primary.baseUrl ?? '').trim()
  const connUrl = String(conn.baseUrl ?? '').trim()

  if (primaryUrl && connUrl) {
    return primaryUrl === connUrl
  }

  return typeof primary.port === 'number' && typeof conn.port === 'number' && primary.port === conn.port
}

const ROUTE_KEY = Symbol.for('hermes.desktop.primaryGatewayRoute')

// Same dev-HMR rule as the gateway registry state: a re-evaluated module must
// hand back the SAME atom, or existing subscribers are orphaned. Production has
// no `import.meta.hot`, so this is a plain module-local atom there.
function routeAtom() {
  const initial: PrimaryGatewayRoute = { connectionId: null, mode: null }

  if (import.meta.hot) {
    const store = globalThis as unknown as { [ROUTE_KEY]?: ReturnType<typeof atom<PrimaryGatewayRoute>> }

    return (store[ROUTE_KEY] ??= atom<PrimaryGatewayRoute>(initial))
  }

  return atom<PrimaryGatewayRoute>(initial)
}

/** store/gateway.ts's setPrimaryGateway / setPrimaryGatewayConnectionId are its only writers.
 *  Unlike $connection, which follows the gateway in front (a foregrounded local secondary
 *  reports `local` beside a remote primary) and goes null on a reconnect blip, this keeps
 *  the last recorded primary until a new primary socket replaces it. */
export const $primaryGatewayRoute = routeAtom()
