import type { GatewayRequest } from '@/app/session/hooks/use-prompt-actions/utils'
import type { Translations } from '@/i18n'
import { type NotificationKind, notify, notifyError } from '@/store/notifications'

import { type LostSteerOutcome, steerQueuedPromptReconciled } from './lost-steer-receipt'

/** The notice for a Steer whose acknowledgement was lost and whose turn then ended. It reports
 *  delivery only: whether the correction changed anything is for the user to check. A message the
 *  queue ran as its own turn was delivered, so its notice never invites sending it again. */
function lostSteerNotice(t: Translations, outcome: Exclude<LostSteerOutcome, 'steered'>) {
  const c = t.composer

  const notices: Record<typeof outcome, { kind: NotificationKind; message: string; title: string }> = {
    consumed: { kind: 'warning', title: c.steerAnsweredTitle, message: c.steerAnsweredBody },
    needs_confirmation: { kind: 'warning', title: c.steerUnansweredTitle, message: c.steerUnansweredBody },
    ran_separately: { kind: 'info', title: c.steerRanSeparatelyTitle, message: c.steerRanSeparatelyBody },
    ran_separately_failed: {
      kind: 'warning',
      title: c.steerRanSeparatelyFailedTitle,
      message: c.steerRanSeparatelyFailedBody
    },
    unknown: { kind: 'warning', title: c.steerUnknownTitle, message: c.steerUnknownBody }
  }

  return notices[outcome]
}

/** Steer a message the gateway holds in its queue: the row's Steer button and a second Enter. The owner
 *  consumes the admission so it never also runs, and the pending fanout retires the card. A lost
 *  acknowledgement is reconciled from the owner's receipt and reported, never resent; a refusal leaves
 *  the message in its queue place, so neither ever stops the running turn. */
export function steerServerQueued(
  sessionId: string | null | undefined,
  queueSessionKey: string,
  id: string,
  request: GatewayRequest,
  t: Translations
): Promise<boolean> {
  return steerQueuedPromptReconciled(sessionId, queueSessionKey, id, request).then(
    outcome => {
      if (outcome !== 'steered') {
        notify({
          id: `lost-steer:${id}`,
          ...lostSteerNotice(t, outcome),
          ...(outcome === 'ran_separately' ? {} : { durationMs: 0 })
        })
      }

      return outcome === 'steered'
    },
    (error: unknown) => {
      notifyError(error, t.composer.queueStuckTitle)

      return false
    }
  )
}
