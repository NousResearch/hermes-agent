import type { ComposerConfirmedIdentity, ComposerConfirmedResult } from '@/app/chat/composer/confirmed-submit'
import type { DesktopCommandSurface } from '@/lib/desktop-slash-commands'
import { isReplyPaused } from '@/store/paused-replies'
import { $sessions, resolveComposerSessionKey } from '@/store/session'
import { $sessionStates } from '@/store/session-states'

import { isTargetSessionBusy } from './utils'

/**
 * The confirmed-submit guard a plugin's `submitConfirmed` hands the prompt pipeline
 * (structurally `ConfirmedSubmitGuard` from confirmed-submit). A slash command carrying one may
 * only reach the backend as ONE direct prompt (`/learn`, a skill): whatever cannot end in this
 * prompt's own admission (a desktop action, picker, rpc, alias, prefill, queued or busy kickoff)
 * is refused before it has any effect, never run and reported after.
 */
export interface SlashConfirmedGuard {
  readonly expect: Readonly<ComposerConfirmedIdentity>
  verify: () => ComposerConfirmedResult | null
  settle: (result: ComposerConfirmedResult) => void
}

export const CONFIRMED_SLASH_INVALID: ComposerConfirmedResult = { reason: 'invalid', status: 'unavailable' }
export const CONFIRMED_SLASH_BUSY: ComposerConfirmedResult = { reason: 'busy', status: 'unavailable' }
export const CONFIRMED_SLASH_NOT_ADMITTED: ComposerConfirmedResult = { reason: 'not-admitted', status: 'unconfirmed' }

/** Only a command the backend owns (an exec row, or a skill / built-in the desktop has no row
 *  for) can come back as a direct prompt; every other surface is a local effect. */
export function confirmedSlashSurfaceAllowed(surface: DesktopCommandSurface | undefined): boolean {
  return !surface || surface.kind === 'exec'
}

/** The dispatch kinds a confirmed slash may submit: a direct prompt and nothing else. */
export function confirmedSlashDispatchAllowed(type: string): boolean {
  return type === 'send' || type === 'skill'
}

/** Busy or paused the way `queueKickoffIfSessionBusy` judges it, without queueing anything: a
 *  confirmed prompt is refused where a plain kickoff would wait in the queue. */
export function confirmedTargetBusy(sessionId: string, storedSessionId: null | string, foregroundBusy: boolean) {
  const states = $sessionStates.get()
  const stored = storedSessionId ?? states[sessionId]?.storedSessionId ?? null
  const queueKey = resolveComposerSessionKey(stored, $sessions.get()) || stored || sessionId

  return isReplyPaused(queueKey, sessionId) || isTargetSessionBusy(states, sessionId, foregroundBusy)
}
