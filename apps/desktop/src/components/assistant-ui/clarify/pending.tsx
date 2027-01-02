'use client'

import { useStore } from '@nanostores/react'
import { type FormEvent, useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { Loader } from '@/components/ui/loader'
import { useI18n } from '@/i18n'
import { triggerHaptic } from '@/lib/haptics'
import { MessageQuestion } from '@/lib/icons'
import {
  $clarifyPicks,
  bareChoice,
  type ClarifyPicks,
  type ClarifyQuestion,
  type ClarifyRequest,
  clearClarifyRequest,
  finalizeClarify,
  forgetClarifyPicks,
  NO_CLARIFY_PICKS,
  registerClarifyStage,
  skipClarify,
  updateClarifyPicks
} from '@/store/clarify'
import { $gateway } from '@/store/gateway'
import { reconnectAction } from '@/store/gateway-reconnect'
import { notifyError } from '@/store/notifications'

import { ClarifyConfirmBar } from './core/confirm-bar'
import { type ClarifyStage, emptyStage, QuestionBlock } from './core/question-block'
import { CLARIFY_ICON_CLASS, ClarifyShell } from './core/shell'
import { useClarifyActivity } from './core/use-clarify-activity'
import { useClarifyKeys } from './core/use-clarify-keys'
import type { ClarifyArgs } from './parse'
import { handleClarifySubmitShortcut } from './submit-shortcut'
import { UndeliveredNotice } from './undelivered-notice'

type Stage = Record<string, ClarifyStage>

/** The answer a question's staged picks and typed text make, or null when nothing is staged. */
function answerFromStage(question: ClarifyQuestion, stage: Stage[string] = emptyStage): null | string {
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

/** The composer's answer that leaves nothing open completes the request with what this card staged. */
function useClarifyStage(requestId: string | undefined, questions: ClarifyQuestion[], staged: Stage) {
  const stagedRef = useRef(staged)
  stagedRef.current = staged

  useEffect(() => {
    if (!requestId) {
      return
    }

    return registerClarifyStage(requestId, () =>
      Object.fromEntries(
        questions
          .filter(question => question.qid in stagedRef.current)
          .map(question => [question.qid, answerFromStage(question, stagedRef.current[question.qid])])
      )
    )
  }, [questions, requestId])
}

/**
 * A card's staged picks and seen locks for one open request. They live in
 * `$clarifyPicks`, not in the mount: the card remounts while its request is
 * open, and a pick made before the remount must still be there to confirm.
 */
function useClarifyPicks(requestId: string | undefined) {
  const allPicks = useStore($clarifyPicks)
  const { seenLocks, staged } = (requestId && allPicks[requestId]) || NO_CLARIFY_PICKS

  const update = useCallback(
    (change: (current: ClarifyPicks) => ClarifyPicks) => {
      if (requestId) {
        updateClarifyPicks(requestId, change)
      }
    },
    [requestId]
  )

  const setStaged = useCallback(
    (next: (current: ClarifyPicks['staged']) => ClarifyPicks['staged']) =>
      update(current => ({ ...current, staged: next(current.staged) })),
    [update]
  )

  const setSeenLocks = useCallback(
    (locks: ClarifyPicks['seenLocks']) => update(current => ({ ...current, seenLocks: locks })),
    [update]
  )

  return { seenLocks, setSeenLocks, setStaged, staged }
}

/** Live batch card: all questions at once, staged locally, ONE confirm.
 * Picks and drafts stay on the client (`useClarifyPicks`) — nothing reaches the server
 * until the user presses the single
 * "Confirm and continue" button, which sends the per-question locks
 * back-to-back and completes the batch. Staged answers stay editable up to
 * that moment. The per-question wire protocol is unchanged (the TUI/CLI
 * still lock incrementally); this card just batches its locks at the end. */
export function ClarifyToolPending({
  fromArgs,
  onAnswered,
  request,
  undelivered
}: {
  fromArgs?: ClarifyArgs
  onAnswered: () => void
  request: ClarifyRequest | null
  undelivered: boolean
}) {
  const { t } = useI18n()
  const copy = t.assistant.clarify
  const gateway = useStore($gateway)

  // qids only exist on the gateway request — args are a hydration-race
  // fallback for display, never answerable (no ids to respond with).
  const liveQuestions = request?.questions ?? []
  const ready = Boolean(request?.requestId) && liveQuestions.length > 0

  // Preview items from the tool args: same question text/choices, synthetic
  // qids, shown disabled until the live request lands (or indefinitely when
  // the caller has no gateway request at all — e.g. an external tool call —
  // so the user sees the question instead of an endless spinner). ONE form
  // renders both states: every control is disabled while !ready, so nothing
  // is ever staged under a synthetic qid and the swap to live qids is clean.
  const previewQuestions: ClarifyQuestion[] = useMemo(
    () =>
      (fromArgs?.questions ?? []).map((entry, index) => ({
        choices: entry.choices ?? null,
        multiSelect: entry.multiSelect ?? false,
        qid: `args-${index}`,
        question: entry.question
      })),
    [fromArgs]
  )

  const questions = ready ? liveQuestions : previewQuestions

  const requestId = request?.requestId
  const [submitting, setSubmitting] = useState(false)

  // Locked answers (a reconnect replay, or text typed in the composer) stage
  // their questions. A newly locked answer replaces what the card staged, so
  // Confirm never re-sends an older pick; an answer seen before is left alone,
  // so a later edit on the card stands.
  const { seenLocks, setSeenLocks, setStaged, staged } = useClarifyPicks(requestId)

  // A canonical gateway answers a batch one card at a time through the SAME
  // mounted tool row: a new live request is a new card, so the previous card's
  // submit latch must not carry over (that left question 2 disabled behind
  // question 1's spinner). Its picks are keyed by the new request id already.
  const [cardRequestId, setCardRequestId] = useState(requestId)

  if (requestId !== cardRequestId) {
    setCardRequestId(requestId)

    if (requestId) {
      setSubmitting(false)
    }
  }

  useEffect(() => {
    const lockedAnswers = request?.lockedAnswers

    if (!lockedAnswers) {
      return
    }

    setSeenLocks(lockedAnswers)

    setStaged(current => {
      const next = { ...current }

      for (const question of questions) {
        const answer = lockedAnswers[question.qid]

        if (answer === undefined || answer === null || seenLocks[question.qid] === answer) {
          continue
        }

        const options = question.choices ?? []
        let replayedAnswers = [answer]

        if (question.multiSelect) {
          try {
            const parsed = JSON.parse(answer)

            if (Array.isArray(parsed) && parsed.every(value => typeof value === 'string')) {
              replayedAnswers = parsed
            }
          } catch {
            // Older/non-JSON replies remain a one-value replay below.
          }
        }

        const matchedChoices = options.filter(choice => replayedAnswers.includes(bareChoice(choice)))
        // Words that name no choice (typed in the composer) go to the free-text field as words, not JSON.
        const draft = replayedAnswers.filter(value => !options.some(choice => bareChoice(choice) === value)).join(', ')
        next[question.qid] = { choices: matchedChoices, draft, other: Boolean(draft) }
      }

      return next
    })
    // eslint-disable-next-line react-hooks/exhaustive-deps -- keyed by the replay map only
  }, [request?.lockedAnswers])

  const stageFor = (qid: string) => staged[qid] ?? emptyStage

  const stagedAnswer = useCallback(
    (question: ClarifyQuestion) => answerFromStage(question, staged[question.qid]),
    [staged]
  )

  const answeredCount = questions.filter(q => stagedAnswer(q) !== null).length
  const canConfirm = answeredCount > 0

  const confirmAll = useCallback(async () => {
    if (!request || !gateway) {
      notifyError(
        new Error(request ? copy.gatewayDisconnected : copy.notReady),
        copy.sendFailed,
        request ? { action: reconnectAction() } : {}
      )

      return
    }

    setSubmitting(true)

    try {
      await finalizeClarify(
        gateway,
        request,
        Object.fromEntries(questions.map(question => [question.qid, stagedAnswer(question)]))
      )

      triggerHaptic('submit')
      onAnswered()
      // tool.complete lands next → ClarifyToolSettled.
      clearClarifyRequest(request.requestId, request.sessionId)
      forgetClarifyPicks(request.requestId)
    } catch (error) {
      notifyError(error, copy.sendFailed)
      setSubmitting(false)
    }
  }, [copy, gateway, onAnswered, questions, request, stagedAnswer])

  const touched = useClarifyActivity(gateway, request)

  // Every edit a person makes to the card goes through here (a reconnect's replayed answers do not).
  const editStage = useCallback(
    (edit: (current: Stage) => Stage) => {
      touched()
      setStaged(edit)
    },
    [setStaged, touched]
  )

  const toggleChoice = useCallback((question: ClarifyQuestion, choice: string) => {
    editStage(current => {
      const stage = current[question.qid] ?? emptyStage

      const next = question.multiSelect
        ? stage.choices.includes(choice)
          ? stage.choices.filter(value => value !== choice)
          : [...stage.choices, choice]
        : [choice]

      // Multi-select keeps the typed text alongside the toggled choices; a
      // single-select pick replaces Other as the answer but keeps its text.
      return { ...current, [question.qid]: { ...stage, choices: next, other: Boolean(question.multiSelect) } }
    })
  }, [editStage])

  const draftFor = useCallback((question: ClarifyQuestion, value: string) => {
    editStage(current => {
      const stage = current[question.qid] ?? emptyStage

      // Multi-select keeps the staged choices while the free-text field is
      // edited; single-select stays mutually exclusive.
      return {
        ...current,
        [question.qid]: { choices: question.multiSelect ? stage.choices : [], draft: value, other: true }
      }
    })
  }, [editStage])

  const cancelAll = useCallback(async () => {
    if (!request) {
      return
    }

    onAnswered()
    // A response with no `answers` is the cancel-all (the plain Esc path).
    skipClarify(request)
  }, [onAnswered, request])

  const handleSubmit = useCallback(
    (event: FormEvent<HTMLFormElement>) => {
      event.preventDefault()

      if (ready && canConfirm) {
        void confirmAll()
      }
    },
    [canConfirm, confirmAll, ready]
  )

  // Moving the cursor un-picks a single-select; the typed Other text is kept, never wiped.
  const clearStage = useCallback((question: ClarifyQuestion) => {
    editStage(current => ({
      ...current,
      [question.qid]: { ...(current[question.qid] ?? emptyStage), choices: [], other: false }
    }))
  }, [editStage])

  // Choosing a single-select's Other field (focus, its letter, Enter on its row) makes the
  // typed text the answer again and drops the earlier pick, as on a choice row.
  const chooseOther = useCallback((question: ClarifyQuestion) => {
    if (question.multiSelect) {
      return
    }

    editStage(current => ({
      ...current,
      [question.qid]: { ...(current[question.qid] ?? emptyStage), choices: [], other: true }
    }))
  }, [editStage])

  const isStaged = useCallback((question: ClarifyQuestion) => stagedAnswer(question) !== null, [stagedAnswer])

  const formRef = useRef<HTMLFormElement | null>(null)

  useClarifyStage(ready ? request?.requestId : undefined, questions, staged)

  const keys = useClarifyKeys({
    enabled: ready && !submitting,
    formRef,
    isStaged,
    onClear: clearStage,
    onConfirm: () => void confirmAll(),
    onToggle: toggleChoice,
    questions
  })

  const disabled = submitting || !ready

  if (questions.length === 0) {
    return (
      <ClarifyShell aria-label={copy.loadingQuestion} className="my-1.5 grid min-h-12 place-items-center" role="status">
        <Loader aria-hidden="true" className="size-6 text-(--ui-text-tertiary)" role="presentation" type="rose-curve" />
      </ClarifyShell>
    )
  }

  return (
    <form
      aria-busy={ready || undelivered ? undefined : 'true'}
      className="my-1.5 grid gap-4"
      data-clarify-batch={questions.length}
      data-clarify-batch-preview={ready ? undefined : ''}
      data-clarify-choices={ready ? questions[keys.activeQuestion]?.choices?.length || undefined : undefined}
      onKeyDownCapture={handleClarifySubmitShortcut}
      onSubmit={handleSubmit}
      ref={formRef}
    >
      {ready || undelivered ? null : (
        <span className="sr-only" role="status">
          {copy.loadingQuestion}
        </span>
      )}
      <ClarifyShell className="grid gap-3">
        <div className="flex items-start gap-2">
          <span className="flex-1 text-[0.6875rem] leading-4 text-(--ui-text-tertiary)">
            {questions.length === 1 ? copy.oneQuestion : copy.questionProgress(answeredCount, questions.length)}
          </span>
          <MessageQuestion aria-hidden className={CLARIFY_ICON_CLASS} />
        </div>
        {undelivered ? <UndeliveredNotice /> : null}
        {questions.map((question, index) => (
          <QuestionBlock
            cursor={ready && keys.activeQuestion === index ? keys.cursorRow : null}
            disabled={disabled}
            key={question.qid}
            onActivate={() => keys.focusQuestion(index)}
            onDraft={value => draftFor(question, value)}
            onOtherFocus={() => {
              keys.onOtherFocus(index)
              chooseOther(question)
            }}
            onOtherSubmit={() => keys.submitOther(index)}
            onPick={choiceIndex => keys.pick(index, choiceIndex)}
            question={question}
            staged={stageFor(question.qid)}
          />
        ))}
      </ClarifyShell>

      {undelivered ? null : (
        <ClarifyConfirmBar
          canConfirm={canConfirm}
          disabled={disabled}
          onSkip={() => void cancelAll()}
          submitting={submitting}
        />
      )}
    </form>
  )
}
