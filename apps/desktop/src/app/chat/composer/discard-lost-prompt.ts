import type { PromptReceiptResult } from '@hermes/shared'

import type { GatewayRequest } from '@/app/session/hooks/use-prompt-actions/utils'
import { ownerHoldsQueueOf, unparkQueuedPrompts } from '@/store/composer-queue'
import { type ReplyTarget, replyToWire } from '@/store/reply-target'
import { isSessionOwnerResolutionError } from '@/store/session-owner-resolution'
import { knownOwnerForSession, requestForOwnedSession } from '@/store/session-states'

export async function discardLostPrompt(
  sessionId: string | null | undefined,
  queueSessionKey: string,
  admissionId: string,
  request: GatewayRequest
): Promise<unknown> {
  const targetSessionId = sessionId ?? queueSessionKey

  // The owning socket's canonical protocol supplies the UNKNOWN admission's
  // generation. The current live execution generation may already be newer.
  return requestForOwnedSession(queueSessionKey, request, 'prompt.resolve_unknown', {
    session_id: targetSessionId,
    admission_id: admissionId
  })
}

/** Release the queued rows a Stop held on the owner (`session.interrupt` `hold_queue`): the FIFO
 *  runs again. Its pending fanout repaints every window's panel as not paused. */
export async function resumeHeldQueue(
  sessionId: string | null | undefined,
  queueSessionKey: string,
  request: GatewayRequest
): Promise<unknown> {
  return requestForOwnedSession(queueSessionKey, request, 'prompt.resume_queue', {
    session_id: sessionId ?? queueSessionKey
  })
}

/** Resume a parked queue. An owner that holds the queue (a Stop's `hold_queue`) releases it first:
 *  until it has, the panel stays parked, so a refused release leaves Resume there to retry. */
export async function resumeParkedQueue(
  sessionId: string | null | undefined,
  queueSessionKey: string,
  request: GatewayRequest | undefined
): Promise<void> {
  if (request && ownerHoldsQueueOf(queueSessionKey)) {
    await resumeHeldQueue(sessionId, queueSessionKey, request)
  }

  unparkQueuedPrompts(queueSessionKey)
}

/** Withdraw a server-queued admission. The authority settles every waiter and its pending fanout
 *  retires the card; a row that started meanwhile is stopped in the same RPC (no follow-up
 *  session.interrupt needed). Same owner routing as discardLostPrompt. */
export async function cancelQueuedPrompt(
  sessionId: string | null | undefined,
  queueSessionKey: string,
  admissionId: string,
  request: GatewayRequest
): Promise<unknown> {
  return requestForOwnedSession(queueSessionKey, request, 'prompt.cancel', {
    session_id: sessionId ?? queueSessionKey,
    admission_id: admissionId
  })
}

/** Deliver a server-queued admission as a steer into the running turn. The authority consumes the
 *  admission (it never also runs) and its pending fanout retires the card; a refusal
 *  (admission_started, session_idle) leaves it queued. */
export async function steerQueuedPrompt(
  sessionId: string | null | undefined,
  queueSessionKey: string,
  admissionId: string,
  request: GatewayRequest
): Promise<unknown> {
  return requestForOwnedSession(queueSessionKey, request, 'prompt.steer_queued', {
    session_id: sessionId ?? queueSessionKey,
    admission_id: admissionId
  })
}

/** What a Steer whose acknowledgement never arrived actually reached, read back from the owner's
 *  durable `prompt.receipt`. `steered`: it landed in the live turn. `consumed` / `needs_confirmation`
 *  / `unknown`: it was steered into a turn that then ended, and a model response came back after it
 *  was sent / none came back / there is no evidence. Neither says the correction was applied. */
export type LostSteerOutcome = 'consumed' | 'needs_confirmation' | 'steered' | 'unknown'

const ownerIdentity = (queueSessionKey: string) => JSON.stringify(knownOwnerForSession(queueSessionKey) ?? null)

/** Steer a server-queued admission; if the acknowledgement is lost, ask the SAME owner what the
 *  admission reached instead of guessing. Never re-sends: the only follow-up is a read. Rejects with
 *  the steer's own error when the steer provably never landed (no owner to send it to, or the
 *  receipt shows the admission still queued or settled some other way), so the row's normal
 *  failure path (it stays queued, the user may retry by hand) is unchanged. */
export async function steerQueuedPromptReconciled(
  sessionId: string | null | undefined,
  queueSessionKey: string,
  admissionId: string,
  request: GatewayRequest
): Promise<LostSteerOutcome> {
  const ownerBefore = ownerIdentity(queueSessionKey)

  try {
    await steerQueuedPrompt(sessionId, queueSessionKey, admissionId, request)

    return 'steered'
  } catch (steerError) {
    if (isSessionOwnerResolutionError(steerError)) {
      throw steerError
    }

    let receipt: PromptReceiptResult

    try {
      receipt = await requestForOwnedSession<PromptReceiptResult>(queueSessionKey, request, 'prompt.receipt', {
        session_id: sessionId ?? queueSessionKey,
        admission_id: admissionId
      })
    } catch {
      return 'unknown'
    }

    // Evidence from a backend that no longer owns this chat (or about another admission) proves
    // nothing about where the steer went.
    if (receipt?.admission_id !== admissionId || ownerIdentity(queueSessionKey) !== ownerBefore) {
      return 'unknown'
    }

    if (receipt.status === 'terminal' && receipt.outcome === 'steered') {
      return 'steered'
    }

    if (receipt.status === 'terminal' && receipt.outcome === 'interrupted') {
      return receipt.steer_evidence ?? 'unknown'
    }

    throw steerError
  }
}

/** Replace a server-queued admission with edited text: the authority cancels it and admits the
 *  edit as a new admission at the back of the FIFO, in one write. `submissionId` is the edit's
 *  identity: a retry of an unconfirmed save reuses it, and the owner replays a committed one. */
export async function replaceQueuedPrompt(
  sessionId: string | null | undefined,
  queueSessionKey: string,
  admissionId: string,
  text: string,
  submissionId: string,
  request: GatewayRequest,
  replyTo?: ReplyTarget
): Promise<unknown> {
  return requestForOwnedSession(queueSessionKey, request, 'prompt.replace_queued', {
    session_id: sessionId ?? queueSessionKey,
    admission_id: admissionId,
    submission_id: submissionId,
    text,
    // The owner keeps a quote the edit omits; send this one only when the composer holds it.
    ...(replyTo ? { reply_to: replyToWire(replyTo) } : {})
  })
}
