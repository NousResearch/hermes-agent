// Shared with agent/interrupt_control.py: the runtime wait-for-model sentinel is
// cancellation metadata (never assistant prose), and the unknown fallback is one
// stable line on every surface — no session id, no log path.
export const INTERRUPT_LINE_PREFIX = 'Operation interrupted:'
export const INTERRUPT_WAITING_FOR_MODEL_STEM = 'Operation interrupted: waiting for model response'
export const INTERRUPT_UNKNOWN_REASON =
  'Operation interrupted: the turn stopped before a reason was recorded.'
// Backend wire text, for matching only: the notices the app writes itself are localized.
export const INTERRUPT_STOPPED_BY_USER = 'Operation interrupted: stopped by user.'
const USER_STOP_INTERRUPT_LINES = [
  INTERRUPT_STOPPED_BY_USER,
  'Operation interrupted: stopped for a new user message.'
]

/** True only for the plain user-stop copy lines (runtime metadata, not a reply). */
export function isUserStopInterruptText(text: unknown): boolean {
  return (
    typeof text === 'string' && USER_STOP_INTERRUPT_LINES.includes(text.trim())
  )
}

const BARE_INTERRUPT_FORMS = ['Operation interrupted.', 'Operation interrupted', 'Operation interrupted…']

/** True when interrupted text carries no reason: empty, the bare placeholder, or the wait sentinel. */
export function isReasonlessInterruptText(text: unknown): boolean {
  if (typeof text !== 'string') {
    return false
  }

  const stripped = text.trim()

  if (!stripped) {
    return true
  }

  return stripped.startsWith(INTERRUPT_WAITING_FOR_MODEL_STEM) || BARE_INTERRUPT_FORMS.includes(stripped)
}

/** The system stop reason an interrupted complete carries only on `error`, else '': the wait sentinel
 *  is metadata and the user knows about their own stop. */
export function statedStopReason(status: string | undefined, error: string): string {
  return status !== 'interrupted' || isReasonlessInterruptText(error) || isUserStopInterruptText(error) ? '' : error
}
