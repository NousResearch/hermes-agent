import type { ComposerConfirmedResult } from '@/app/chat/composer/confirmed-submit'
import type { DesktopCommandSurface } from '@/lib/desktop-slash-commands'
import { isReplyPaused } from '@/store/paused-replies'
import { $sessions, resolveComposerSessionKey } from '@/store/session'
import { $sessionStates } from '@/store/session-states'

import { isTargetSessionBusy } from './utils'

export const CONFIRMED_SLASH_INVALID: ComposerConfirmedResult = { reason: 'invalid', status: 'unavailable' }
export const CONFIRMED_SLASH_BUSY: ComposerConfirmedResult = { reason: 'busy', status: 'unavailable' }
export const CONFIRMED_SLASH_NOT_ADMITTED: ComposerConfirmedResult = { reason: 'not-admitted', status: 'unconfirmed' }

/** Only /learn has a dedicated prompt builder that cannot run a plugin or a quick command. */
export function confirmedSlashSurfaceAllowed(name: string, surface: DesktopCommandSurface | undefined): boolean {
  return name === 'learn' && (!surface || surface.kind === 'exec')
}

/** Busy or paused the way `queueKickoffIfSessionBusy` judges it, without queueing anything: a
 *  confirmed prompt is refused where a plain kickoff would wait in the queue. */
export function confirmedTargetBusy(sessionId: string, storedSessionId: null | string, foregroundBusy: boolean) {
  const states = $sessionStates.get()
  const stored = storedSessionId ?? states[sessionId]?.storedSessionId ?? null
  const queueKey = resolveComposerSessionKey(stored, $sessions.get()) || stored || sessionId

  return isReplyPaused(queueKey, sessionId) || isTargetSessionBusy(states, sessionId, foregroundBusy)
}
