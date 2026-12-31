import { atom } from 'nanostores'

const SOCKET_STATES_KEY = Symbol.for('hermes.desktop.gatewaySocketStates')

// Same dev-HMR rule as the gateway registry state: a re-evaluated module must hand back the SAME
// atom, or existing subscribers are orphaned. Production has no `import.meta.hot`.
function socketStatesAtom() {
  if (import.meta.hot) {
    const store = globalThis as unknown as { [SOCKET_STATES_KEY]?: ReturnType<typeof atom<number>> }

    return (store[SOCKET_STATES_KEY] ??= atom<number>(0))
  }

  return atom<number>(0)
}

/** Bumped on socket reports and changes to which profiles share the primary. `$gatewayState`
 *  follows only the active route; passive readers re-check their own `gatewayRouteState()` here. */
export const $gatewaySocketStates = socketStatesAtom()

export function noteGatewaySocketState(): void {
  $gatewaySocketStates.set($gatewaySocketStates.get() + 1)
}
