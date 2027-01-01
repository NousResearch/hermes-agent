import type { GatewayEvent, ServerRequest } from '@hermes/shared'

/**
 * Tell the person when the gateway did not use the answer they gave. Both receipts are successful replies:
 * `already_resolved` for an approval or a single question, `expired` for one of a question set. A retry
 * after a lost reply gets them too, so the notice never says which answer won. A skip (an empty answer)
 * loses nothing and stays quiet.
 */
export function reportAnswerReceipt(method: string, params: Record<string, unknown>, receipt: unknown): void {
  const status = (receipt as { status?: unknown } | null | undefined)?.status

  if (method === 'approval.respond' && status === 'already_resolved') {
    void import('@/store/notifications').then(({ notifyAnsweredApproval }) =>
      notifyAnsweredApproval(params.choice === 'always')
    )
  }

  const closed =
    (method === 'clarify.respond' && status === 'already_resolved') ||
    (method === 'clarify.lock' && status === 'expired')

  if (closed && params.answer) {
    void import('@/store/notifications').then(({ notifyClosedQuestion }) =>
      notifyClosedQuestion(String(params.prompt_id ?? params.request_id))
    )
  }
}

/** Whether the gateway used an answer. False: the request had already ended (`already_resolved` from
 *  the session owner, `resolved: 0` from the approval queue). An older gateway's bare reply counts. */
export function answerCounts(receipt: unknown): boolean {
  const { resolved, status } = (receipt ?? {}) as { resolved?: unknown; status?: unknown }

  return status !== 'already_resolved' && resolved !== 0
}

const replies = new Map<string, Promise<boolean>>()

/** Keep the reply to prompt *id*'s answer for `answerCounted` while it is on its way. */
export function trackReply(id: string, reply: Promise<unknown>): void {
  replies.set(
    id,
    reply.then(answerCounts, () => false).finally(() => replies.delete(id))
  )
}

/** Whether the answer just sent for prompt *id* was used. A wire without a receipt counts it as used. */
export const answerCounted = (id: string | undefined): Promise<boolean> =>
  replies.get(id ?? '') ?? Promise.resolve(true)

/**
 * The chat behind each open question set (`srq-…`). `clarify.lock` names only the question, and the gateway
 * takes it only from a socket attached to that chat: after a redial the client has to know which one to
 * resume, or the gateway answers `expired` while the question still waits.
 */
export class QuestionSets {
  private readonly sessions = new Map<string, string>()

  remember(request: ServerRequest): void {
    if (request.method === 'clarify' && typeof request.params.session_id === 'string') {
      this.sessions.set(request.id, request.params.session_id)
    }
  }

  settle(event: GatewayEvent): void {
    if (event.type === 'request.cancel') {
      this.sessions.delete(String((event.payload as { id?: unknown } | undefined)?.id ?? ''))
    }
  }

  /** `params` with the question's chat, for the client's own routing; the wire never carries it. */
  route(method: string, params: Record<string, unknown>): Record<string, unknown> {
    const sessionId = method === 'clarify.lock' ? this.sessions.get(String(params.request_id ?? '')) : undefined

    return sessionId ? { ...params, session_id: sessionId } : params
  }
}
