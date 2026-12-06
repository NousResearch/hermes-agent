import type { VoiceStatus } from './types'

/**
 * Escape halts the running turn only when no dictation owns the key and the turn is not parked
 * waiting on the user. Kept outside `ChatBar` so both the editor handler and the global handler
 * share one branch and the function's complexity budget stays flat.
 */
export function escapeHaltsTurn(awaitingInput: boolean, busy: boolean, voiceStatus: VoiceStatus): boolean {
  return busy && !awaitingInput && voiceStatus === 'idle'
}
