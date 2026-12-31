import type { ClientSessionState } from '@/app/types'

/**
 * Whole seconds the running turn has taken, on this window's clock from start to now. Undefined for a turn this
 * window joined midway: its start is the gateway's stamp, and the two clocks need not agree.
 */
export function measuredTurnSeconds(
  state: Pick<ClientSessionState, 'adoptedRunningTurn' | 'turnStartedAt'>
): number | undefined {
  return state.turnStartedAt && !state.adoptedRunningTurn
    ? Math.max(1, Math.round((Date.now() - state.turnStartedAt) / 1000))
    : undefined
}
