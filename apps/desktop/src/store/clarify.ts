import { atom, computed } from 'nanostores'

import { translateNow } from '@/i18n'
import { bareChoice } from '@/lib/clarify-choice'

import {
  $clarifyEdits,
  discardClarifyEdits,
  recoverClarifyEdits,
  setClarifyEditsSubmitting,
  stagedClarifyAnswers,
  stageLockedAnswers
} from './clarify-edits'
import { $gateway } from './gateway'
import { notifyError } from './notifications'
import { registerParkedCardAnswer } from './parked-card-answers'
import { forgetServerRequest, hasOpenServerRequest, respondToServerRequest } from './server-requests'
import { $activeSessionId } from './session'
import { requestForOwnedSession } from './session-states'

export interface ClarifyQuestion {
  qid: string
  question: string
  choices: string[] | null
  multiSelect: boolean
}

export interface ClarifyRequest {
  requestId: string
  /** Local receipt time (Unix seconds), used to reject stale resume cleanup. */
  receivedAt?: number
  sessionId: string | null
  questions: ClarifyQuestion[]
  /** Answers already locked server-side (reconnect replay): qid → answer, null = skipped. */
  lockedAnswers?: Record<string, null | string>
}

export { bareChoice, RECOMMENDED_LABEL } from '@/lib/clarify-choice'

/**
 * Per-choice display cap. The clarify tool enforces the same limit at the
 * source (`tools/clarify_tool.py::MAX_CHOICE_CHARS`) and declares it in the
 * schema, so an over-limit choice is rejected before any surface renders;
 * this filter is the last line of defence against a stale/other producer.
 * Not a one-line label limit — long option text wraps (`wrap-anywhere`),
 * newlines are kept so option reasons can read as multiple lines.
 */
export const MAX_CHOICE_CHARS = 8000

/**
 * Validate and normalize a choices array.
 *
 * Keeps non-blank strings (newlines allowed) whose bare text is within
 * MAX_CHOICE_CHARS; drops everything else and returns an empty array when
 * nothing usable survives — the caller then falls back to a free-text
 * answer instead of dead buttons.
 */
export function normalizeChoices(choices: unknown): string[] {
  if (!Array.isArray(choices)) {
    return []
  }

  return choices.filter(
    (c): c is string => typeof c === 'string' && c.trim().length > 0 && bareChoice(c).length <= MAX_CHOICE_CHARS
  )
}

/**
 * Validate and normalize a batch clarify payload's `questions` array.
 *
 * Keeps entries with a non-blank string `qid` and `question`; per-question
 * choices go through `normalizeChoices` (all-blank → open-ended) and
 * multi_select is only honored alongside surviving choices. Returns an empty
 * array when nothing usable remains — the caller treats that as "not a
 * batch" instead of rendering an unanswerable form.
 */
export function normalizeQuestions(questions: unknown): ClarifyQuestion[] {
  if (!Array.isArray(questions)) {
    return []
  }

  const normalized: ClarifyQuestion[] = []

  for (const entry of questions) {
    if (typeof entry !== 'object' || entry === null) {
      continue
    }

    const row = entry as Record<string, unknown>
    const qid = typeof row.qid === 'string' ? row.qid.trim() : ''
    const question = typeof row.question === 'string' ? row.question.trim() : ''

    if (!qid || !question) {
      continue
    }

    const choices = normalizeChoices(row.choices)

    normalized.push({
      choices: choices.length > 0 ? choices : null,
      multiSelect: row.multi_select === true && choices.length > 0,
      qid,
      question
    })
  }

  return normalized
}

// Pending clarify requests keyed by the runtime session id that raised them.
// Storing per-session (instead of one shared slot) lets a *background* session
// park its clarify request while the user is looking at a different chat, then
// resolve it once they switch over — without a second concurrent clarify
// clobbering the first. A request with no session id lands under the empty key.
const keyFor = (sessionId: string | null | undefined): string => sessionId ?? ''

export const $clarifyRequests = atom<Record<string, ClarifyRequest>>({})

// The clarify request for the currently-viewed session. The inline ClarifyTool
// only ever mounts inside the active session's transcript, so it reads this
// focus-scoped view rather than reaching into the whole map.
export const $clarifyRequest = computed(
  [$clarifyRequests, $activeSessionId],
  (requests, activeId) => requests[keyFor(activeId)] ?? null
)

/** The clarify request for one specific session — the tile counterpart of the
 *  active-session `$clarifyRequest` view (same map, fixed key). */
export const sessionClarifyRequest = (sessionId: string | null) =>
  computed($clarifyRequests, requests => requests[keyFor(sessionId)] ?? null)

export function setClarifyRequest(request: ClarifyRequest): void {
  const requests = $clarifyRequests.get()
  const replaced = requests[keyFor(request.sessionId)]

  // Before the card reads the request, so it never paints a locked answer as open.
  stageLockedAnswers(request)
  $clarifyRequests.set({ ...requests, [keyFor(request.sessionId)]: request })
  forgetSettledClarify(request.requestId)

  if (replaced) {
    recoverRemovedClarify(replaced)
  }
}

/** Whether a card for this request is parked on any session. A resume can re-deliver one request under
 *  a new runtime id before the old runtime's entry is cleared. */
const isClarifyParked = (requestId: string): boolean =>
  Object.values($clarifyRequests.get()).some(request => request.requestId === requestId)

/** `request` left the store. Every removal ends here, so whichever path runs first (settlement, cancel,
 *  Stop, turn end, reclaim, a newer card) recovers the edits. A submit or Skip discards them first. */
function recoverRemovedClarify(request: ClarifyRequest): void {
  if (!isClarifyParked(request.requestId)) {
    recoverClarifyEdits(request)
  }
}

/**
 * Tool results the renderer already knows for requests it answered, keyed by
 * request id. The card settles from this the moment it is answered, so a skip
 * or a typed answer never falls back to a bare tool row when the tool's own
 * `tool.complete` is late or never lands (a stopped turn).
 */
export const $settledClarifyResults = atom<Record<string, Record<string, unknown>>>({})

function forgetSettledClarify(requestId: string): void {
  const settled = $settledClarifyResults.get()

  if (requestId in settled) {
    const next = { ...settled }
    delete next[requestId]
    $settledClarifyResults.set(next)
  }
}

function settleClarify(request: ClarifyRequest, result: Record<string, unknown>): void {
  $settledClarifyResults.set({ ...$settledClarifyResults.get(), [request.requestId]: result })
}

/** Remove a parked card. Its unsent edits go to the chat's composer draft, except on a global reset. */
export function clearClarifyRequest(requestId?: string, sessionId?: string | null): void {
  const requests = $clarifyRequests.get()

  // Targeted clear when the caller knows the session (the common path from the
  // inline ClarifyTool answering its own request).
  if (sessionId !== undefined) {
    const key = keyFor(sessionId)
    const current = requests[key]

    if (!current || (requestId && current.requestId !== requestId)) {
      return
    }

    const next = { ...requests }
    delete next[key]
    $clarifyRequests.set(next)
    recoverRemovedClarify(current)

    return
  }

  if (!requestId) {
    $clarifyRequests.set({})
    $clarifyEdits.set({})

    return
  }

  // Fallback with no session hint: drop every entry matching the request id.
  const removed = Object.values(requests).find(value => value.requestId === requestId)

  if (removed) {
    $clarifyRequests.set(
      Object.fromEntries(Object.entries(requests).filter(([, value]) => value.requestId !== requestId))
    )
    recoverRemovedClarify(removed)
  }
}

/** Whether `sessionId` has a clarify parked on it right now (imperative read —
 *  the composer checks this on Enter, not on every render). */
export const hasClarifyRequest = (sessionId: string | null | undefined): boolean =>
  Boolean($clarifyRequests.get()[keyFor(sessionId)])

/** Clear a stale card at a turn boundary, but keep it while its backend request is still waiting. */
export function clearSettledClarifyRequest(sessionId: string | null): void {
  const request = $clarifyRequests.get()[keyFor(sessionId)]

  if (request && !hasOpenServerRequest(request.requestId)) {
    clearClarifyRequest(request.requestId, sessionId)
  }
}

/** A locked answer as the server's result carries it: a multi-select answer is stored as a JSON list. */
function lockedAnswer(question: ClarifyQuestion, raw: string): string | string[] {
  if (!question.multiSelect) {
    return raw
  }

  try {
    const parsed: unknown = JSON.parse(raw)

    return Array.isArray(parsed) ? parsed.map(String) : raw
  } catch {
    return raw
  }
}

/**
 * Skip a parked card: clear it, answer its request with no pick, and settle it
 * as skipped. The card's Skip button uses this, and so does the composer for a
 * message that cannot be an answer (a slash command, attachments).
 */
export function skipClarify(request: ClarifyRequest): void {
  // Clear first: the answer is already decided, and an in-flight RPC must not
  // leave a live card the user can answer a second time.
  discardClarifyEdits(request.requestId)
  clearClarifyRequest(request.requestId, request.sessionId)

  respondToServerRequest(request.requestId, {})

  settleClarify(request, {
    outcome: 'cancelled',
    // Answers locked server-side before a reconnect stand: the server merges them into its result too.
    responses: request.questions.map(question => {
      const locked = request.lockedAnswers?.[question.qid]

      return locked
        ? { question: question.question, status: 'answered', user_response: lockedAnswer(question, locked) }
        : { question: question.question, status: 'unanswered', user_response: null }
    })
  })
}

export async function skipClarifyRequest(sessionId: string | null | undefined): Promise<boolean> {
  const request = $clarifyRequests.get()[keyFor(sessionId)]

  if (!request) {
    return false
  }

  skipClarify(request)

  return true
}

/** Answer the clarify parked on `sessionId` with composer text: the answer to its first question not yet locked. */
function answerClarifyText(sessionId: string, text: string): null | Promise<boolean> {
  const request = $clarifyRequests.get()[keyFor(sessionId)]

  if (!request) {
    return null
  }

  return lockTypedAnswer(request, text)
}

registerParkedCardAnswer('clarify', {
  $requests: $clarifyRequests,
  answer: answerClarifyText,
  waiting: hasClarifyRequest
})

/** The choice typed text names (any case, as the messaging path matches labels), else the words themselves. */
function typedAnswer(question: ClarifyQuestion, text: string): string {
  const typed = text.toLowerCase()
  const answer = question.choices?.map(bareChoice).find(choice => choice.toLowerCase() === typed) ?? text

  return question.multiSelect ? JSON.stringify([answer]) : answer
}

type Gateway = NonNullable<ReturnType<typeof $gateway.get>>

/**
 * Complete a clarify request: lock every question's answer (null = skipped) in one ordered run. Questions
 * the server already holds an answer for go first, so a card edit to one lands before the last open
 * question's lock closes the request. The card's Confirm and a composer answer that leaves nothing open
 * both end here, so neither drops an answer the other staged. Rejects when a lock fails.
 *
 * The card's edits are in flight meanwhile: the server's settlement can remove the card before the last
 * lock's reply lands, and that is not an abandoned edit. A reply that says the request had already ended
 * leaves them unsent. After a failure the caller decides, once it knows whether the card is back.
 */
export async function finalizeClarify(
  gateway: Gateway,
  request: ClarifyRequest,
  answers: Record<string, null | string>
): Promise<{ status?: string }> {
  const locked = request.lockedAnswers ?? {}
  const held = request.questions.filter(question => locked[question.qid] !== undefined)
  const open = request.questions.filter(question => locked[question.qid] === undefined)
  let reply: { status?: string } = {}

  setClarifyEditsSubmitting(request.requestId, true)

  // Sequential, not Promise.all: a reordered burst could close the batch with a missing answer. Each lock
  // rides the session's OWNER socket (a profile / Bot Chat switch re-points ambient elsewhere).
  for (const question of [...held, ...open]) {
    reply = await requestForOwnedSession<{ status?: string }>(
      request.sessionId,
      <R>(...args: Parameters<Gateway['request']>) => gateway.request<R>(...args),
      'clarify.lock',
      { answer: answers[question.qid] ?? null, question_id: question.qid, request_id: request.requestId }
    )
  }

  // The last lock resolved the batch server-side (or its wait already ended), so no response frame is owed.
  forgetServerRequest(request.requestId)

  // The two receipts for an answer the gateway did not use (`reportAnswerReceipt`).
  if (reply.status === 'expired' || reply.status === 'already_resolved') {
    releaseClarifyEdits(request)
  } else {
    discardClarifyEdits(request.requestId)
  }

  return reply
}

/** A send did not land: the edits are unsent again, on the card if it is still parked, else recovered. */
export function releaseClarifyEdits(request: ClarifyRequest): void {
  setClarifyEditsSubmitting(request.requestId, false)
  recoverRemovedClarify(request)
}

/** Tell the question's owner that someone is filling in its card: the owner's timeout starts again. */
export function reportClarifyActivity(gateway: Gateway, request: ClarifyRequest): Promise<unknown> | undefined {
  if (!request.sessionId) {
    return undefined
  }

  return requestForOwnedSession(
    request.sessionId,
    <R>(...args: Parameters<Gateway['request']>) => gateway.request<R>(...args),
    'clarify.activity',
    { request_id: request.requestId, session_id: request.sessionId }
  )
}

/**
 * A request's typed answers are locked one at a time in answer order, as the card's Confirm does: an
 * answer is not sent after an earlier one failed, so the server never holds a later answer without it.
 */
const lockChains = new Map<string, Promise<boolean>>()

function lockTypedAnswer(request: ClarifyRequest, text: string): null | Promise<boolean> {
  const gateway = $gateway.get()
  const question = request.questions.find(entry => request.lockedAnswers?.[entry.qid] === undefined)

  if (!gateway || !question) {
    return null
  }

  const answer = typedAnswer(question, text)
  const lockedAnswers = { ...request.lockedAnswers, [question.qid]: answer }
  const last = request.questions.every(entry => lockedAnswers[entry.qid] !== undefined)
  // The answer that leaves nothing open completes the request with the card's edits to earlier answers.
  const finalAnswers = last
    ? { ...request.lockedAnswers, ...stagedClarifyAnswers(request), [question.qid]: answer }
    : {}

  // The store changes before the RPC returns, so a second Enter locks the next question, not this one again.
  if (last) {
    setClarifyEditsSubmitting(request.requestId, true)
    clearClarifyRequest(request.requestId, request.sessionId)
    settleClarify(request, {
      outcome: 'submitted',
      responses: request.questions.map(entry => {
        const final = finalAnswers[entry.qid]

        return final
          ? { question: entry.question, status: 'answered', user_response: lockedAnswer(entry, final) }
          : { question: entry.question, status: 'skipped', user_response: null }
      })
    })
  } else {
    setClarifyRequest({ ...request, lockedAnswers })
  }

  const previous = lockChains.get(request.requestId) ?? Promise.resolve(true)

  const sent = previous.then(async earlierSaved => {
    if (earlierSaved) {
      try {
        const reply = last
          ? await finalizeClarify(gateway, request, finalAnswers)
          : await requestForOwnedSession<{ status?: string }>(
              request.sessionId,
              <R>(...args: Parameters<Gateway['request']>) => gateway.request<R>(...args),
              'clarify.lock',
              { answer, question_id: question.qid, request_id: request.requestId }
            )

        if (reply.status === 'expired') {
          // The wait already ended; the tool's own result says how.
          forgetSettledClarify(request.requestId)
        }

        return true
      } catch (error) {
        notifyError(error, translateNow('assistant.clarify.sendFailed'))
      }
    }

    forgetSettledClarify(request.requestId)
    rollBackTypedAnswer(request, question.qid, answer)

    return false
  })

  lockChains.set(request.requestId, sent)

  void sent
    .then(() => {
      if (lockChains.get(request.requestId) === sent) {
        lockChains.delete(request.requestId)
      }
    })
    .then(() => {
      // A step after the composer took its failed words back: that replaces the whole draft.
      if (last && $clarifyEdits.get()[request.requestId]?.submitting) {
        releaseClarifyEdits(request)
      }
    })

  return sent
}

/** Undo one failed lock without touching answers locked after it. */
function rollBackTypedAnswer(request: ClarifyRequest, qid: string, answer: string): void {
  const current = $clarifyRequests.get()[keyFor(request.sessionId)]

  // The last answer cleared the card: bring it back while the server still waits. Its edits never left
  // the store, so a retry sends them again rather than the older locks. An explicit empty set tells the
  // store the failed lock is gone, so the same words typed again count as a new answer.
  if (!current && hasOpenServerRequest(request.requestId)) {
    setClarifyRequest({ ...request, lockedAnswers: request.lockedAnswers ?? {} })

    return
  }

  if (current?.requestId !== request.requestId || current.lockedAnswers?.[qid] !== answer) {
    return
  }

  const kept = { ...current.lockedAnswers }
  delete kept[qid]
  setClarifyRequest({ ...current, lockedAnswers: kept })
}
