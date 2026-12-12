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

/** Bumped whenever any gateway socket, primary or pooled, reports a state. `$gatewayState` follows
 *  only the window's active route, so a surface describing ANOTHER route subscribes here and
 *  re-reads `gatewayRouteState()` for its own. store/gateway.ts's reportGatewayState is the only
 *  writer. */
export const $gatewaySocketStates = socketStatesAtom()

export function noteGatewaySocketState(): void {
  $gatewaySocketStates.set($gatewaySocketStates.get() + 1)
}
