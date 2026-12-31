import { atom } from 'nanostores'

/** The window primary socket's own route, whichever gateway is in front. */
export interface PrimaryGatewayRoute {
  /** Registry source the primary socket serves, when known. */
  connectionId: null | string
  /** Resolved mode of the primary's descriptor: a `local` primary is ONE
   *  `hermes serve --profile <primary>` child and can never stand in for a
   *  pooled profile's own backend. */
  mode: 'local' | 'remote' | null
}

const ROUTE_KEY = Symbol.for('hermes.desktop.primaryGatewayRoute')
const GENERATION_KEY = Symbol.for('hermes.desktop.primaryGatewayGeneration')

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

function generationAtom() {
  if (import.meta.hot) {
    const store = globalThis as unknown as { [GENERATION_KEY]?: ReturnType<typeof atom<number>> }

    return (store[GENERATION_KEY] ??= atom<number>(0))
  }

  return atom<number>(0)
}

/** store/gateway.ts's setPrimaryGateway / setPrimaryGatewayConnectionId are its only writers.
 *  Unlike $connection, which follows the gateway in front (a foregrounded local secondary
 *  reports `local` beside a remote primary) and goes null on a reconnect blip, this keeps
 *  the last recorded primary until a new primary socket replaces it. */
export const $primaryGatewayRoute = routeAtom()

/** Monotonic generation incremented whenever setPrimaryGateway swaps the primary socket or profile,
 *  or a primary gateway connection switch commits. */
export const $primaryGatewayGeneration = generationAtom()

export function bumpPrimaryGatewayGeneration(): void {
  $primaryGatewayGeneration.set($primaryGatewayGeneration.get() + 1)
}

/** Reset route when the primary socket changes and bump generation on any socket/profile swap. */
export function notePrimaryGatewaySwap(gatewayChanged: boolean, profileChanged: boolean): void {
  if (gatewayChanged) {
    $primaryGatewayRoute.set({ connectionId: null, mode: null })
  }

  if (gatewayChanged || profileChanged) {
    bumpPrimaryGatewayGeneration()
  }
}
