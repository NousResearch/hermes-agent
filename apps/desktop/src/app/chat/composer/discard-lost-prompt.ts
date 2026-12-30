import type { GatewayRequest } from '@/app/session/hooks/use-prompt-actions/utils'
import { ownerHoldsQueueOf, unparkQueuedPrompts } from '@/store/composer-queue'
import { type ReplyTarget, replyToWire } from '@/store/reply-target'
import { requestForOwnedSession } from '@/store/session-states'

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

/** Run a server-queued admission next, alone: the owner puts it ahead of its FIFO, interrupts the turn
 *  running now and resumes a queue a Stop held. Its pending fanout repaints the panel. */
export async function sendQueuedPromptNext(
  sessionId: string | null | undefined,
  queueSessionKey: string,
  admissionId: string,
  request: GatewayRequest
): Promise<void> {
  await requestForOwnedSession(queueSessionKey, request, 'prompt.send_queued_next', {
    session_id: sessionId ?? queueSessionKey,
    admission_id: admissionId
  })
  unparkQueuedPrompts(queueSessionKey)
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
