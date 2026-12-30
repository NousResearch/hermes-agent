import { atom } from 'nanostores'

import { bareChoice } from '@/lib/clarify-choice'

import type { ClarifyQuestion, ClarifyRequest } from './clarify'
import { appendSessionDraft, freshDraftScope } from './composer'
import { $sessions, resolveComposerSessionKey } from './session'
import { storedSessionIdForRuntimeId } from './session-states'

/** A question's staged picks and typed text. `other` says whether a single-select's answer is the
 *  typed text: picking a choice or moving the cursor turns it off but keeps the text, so choosing
 *  Other again brings the draft back. A multi-select always counts its text. */
export interface ClarifyStage {
  choices: string[]
  draft: string
  other: boolean
}

export const emptyStage: ClarifyStage = { choices: [], draft: '', other: false }

/** What a card holds for one request, by qid. */
export interface ClarifyEdits {
  /** Questions whose stage is the user's own unsent edit, not a copy of a server-locked answer. */
  edited: Record<string, true>
  /** The locked answers already staged. A lock seen before leaves a later edit alone. */
  seenLocks: Record<string, null | string>
  staged: Record<string, ClarifyStage>
  /** The chat's durable id while the runtime still mapped to it: a reclaim drops that mapping first. */
  storedSessionId: null | string
  /** The answers are on their way to the server, so removing the card does not abandon them yet. */
  submitting: boolean
}

const noEdits: ClarifyEdits = { edited: {}, seenLocks: {}, staged: {}, storedSessionId: null, submitting: false }

/**
 * Unsent card edits by request id, kept here so they outlive the card's component (a remount, a
 * session switch). The id names one request in one chat and a reconnect re-delivers it unchanged, so
 * edits follow a replay and never reach another request that asks the same words.
 */
export const $clarifyEdits = atom<Record<string, ClarifyEdits>>({})

function writeEdits(requestId: string, edits: ClarifyEdits | null): void {
  const next = { ...$clarifyEdits.get() }

  if (edits) {
    next[requestId] = edits
  } else {
    delete next[requestId]
  }

  $clarifyEdits.set(next)
}

/** Change one question's stage from the card. */
export function editClarifyStage(
  request: ClarifyRequest,
  qid: string,
  change: (stage: ClarifyStage) => ClarifyStage
): void {
  const edits = $clarifyEdits.get()[request.requestId] ?? noEdits
  const stored = request.sessionId ? storedSessionIdForRuntimeId(request.sessionId) : null

  writeEdits(request.requestId, {
    ...edits,
    edited: { ...edits.edited, [qid]: true },
    staged: { ...edits.staged, [qid]: change(edits.staged[qid] ?? emptyStage) },
    storedSessionId: stored || edits.storedSessionId
  })
}

/** The answer a question's staged picks and typed text make, or null when nothing is staged. */
export function answerFromStage(question: ClarifyQuestion, stage: ClarifyStage = emptyStage): null | string {
  const draft = stage.draft.trim()

  if (question.multiSelect) {
    // The typed text is an additional answer, not a replacement for the staged choices.
    const combined = [...stage.choices.map(bareChoice), ...(draft ? [draft] : [])]

    return combined.length > 0 ? JSON.stringify(combined) : null
  }

  if (stage.choices.length > 0) {
    return bareChoice(stage.choices[0])
  }

  return stage.other && draft ? draft : null
}

/** The answers a request's card stages (qid → answer, null = cleared). */
export function stagedClarifyAnswers(request: ClarifyRequest): Record<string, null | string> {
  const staged = $clarifyEdits.get()[request.requestId]?.staged ?? {}

  return Object.fromEntries(
    request.questions
      .filter(question => question.qid in staged)
      .map(question => [question.qid, answerFromStage(question, staged[question.qid])])
  )
}

function stageFromLock(question: ClarifyQuestion, answer: string): ClarifyStage {
  const options = question.choices ?? []
  let answers = [answer]

  if (question.multiSelect) {
    try {
      const parsed: unknown = JSON.parse(answer)

      if (Array.isArray(parsed) && parsed.every(value => typeof value === 'string')) {
        answers = parsed
      }
    } catch {
      // Older/non-JSON replies remain a one-value replay below.
    }
  }

  // Words that name no choice (typed in the composer) go to the free-text field as words, not JSON.
  const draft = answers.filter(value => !options.some(choice => bareChoice(choice) === value)).join(', ')

  return { choices: options.filter(choice => answers.includes(bareChoice(choice))), draft, other: Boolean(draft) }
}

/**
 * Stage a request's locked answers (a reconnect replay, or text typed in the composer). A newly locked
 * answer replaces what the card staged, so Confirm never re-sends an older pick; an answer seen before
 * is left alone, so a later edit on the card stands.
 */
export function stageLockedAnswers(request: ClarifyRequest): void {
  const locks = request.lockedAnswers

  if (!locks) {
    return
  }

  const edits = $clarifyEdits.get()[request.requestId] ?? noEdits
  const edited = { ...edits.edited }
  const staged = { ...edits.staged }

  for (const question of request.questions) {
    const answer = locks[question.qid]

    if (answer !== undefined && answer !== null && edits.seenLocks[question.qid] !== answer) {
      staged[question.qid] = stageFromLock(question, answer)
      delete edited[question.qid]
    }
  }

  writeEdits(request.requestId, { ...edits, edited, seenLocks: locks, staged })
}

/** The answers were sent or the user skipped the card: nothing is left to recover. */
export function discardClarifyEdits(requestId: string): void {
  if (requestId in $clarifyEdits.get()) {
    writeEdits(requestId, null)
  }
}

/** Mark the edits in flight or, when the send did not land, unsent again. */
export function setClarifyEditsSubmitting(requestId: string, submitting: boolean): void {
  const edits = $clarifyEdits.get()[requestId]

  if (edits && edits.submitting !== submitting) {
    writeEdits(requestId, { ...edits, submitting })
  }
}

/** Whether a stage says just what the server already holds: a locked question was focused, not changed. */
function restatesLock(question: ClarifyQuestion, stage: ClarifyStage, answer: null | string | undefined): boolean {
  if (answer === undefined || answer === null) {
    return false
  }

  const locked = stageFromLock(question, answer)

  return stage.draft === locked.draft && stage.choices.join('\n') === locked.choices.join('\n')
}

/** Every unsent edit under the question it answers. A kept draft counts even when a pick replaced it. */
function unsentAnswers(request: ClarifyRequest, edits: ClarifyEdits): string {
  return request.questions
    .filter(question => edits.edited[question.qid])
    .map(question => {
      const stage = edits.staged[question.qid] ?? emptyStage

      if (restatesLock(question, stage, edits.seenLocks[question.qid])) {
        return ''
      }

      const answer = [stage.choices.map(bareChoice).join(', '), stage.draft.trim()].filter(Boolean).join('\n')

      return answer && `${question.question.trim().replace(/^/gm, '> ')}\n\n${answer}`
    })
    .filter(Boolean)
    .join('\n\n')
}

/**
 * The request's card is gone without its edits being sent: move them to its chat's composer draft.
 * Taking the edits makes this run once however many removal paths fire for one request.
 */
export function recoverClarifyEdits(request: ClarifyRequest): void {
  const edits = $clarifyEdits.get()[request.requestId]

  if (!edits || edits.submitting) {
    return
  }

  writeEdits(request.requestId, null)
  const text = unsentAnswers(request, edits)

  if (!text) {
    return
  }

  // Drafts are keyed by the durable session (its lineage root once listed), never by the runtime id a
  // stored session claims (`composerQueueScopeKey`).
  const { sessionId } = request
  const stored = (sessionId && storedSessionIdForRuntimeId(sessionId)) || edits.storedSessionId
  const durable = resolveComposerSessionKey(stored, $sessions.get())

  appendSessionDraft(stored && durable ? [durable, stored] : [sessionId || freshDraftScope()], text)
}
