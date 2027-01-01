/**
 * Escape halts the running turn, and a dictation with it like the Stop button, unless the turn is
 * parked waiting on the user.
 */
export function escapeHaltsTurn(awaitingInput: boolean, busy: boolean): boolean {
  return busy && !awaitingInput
}
