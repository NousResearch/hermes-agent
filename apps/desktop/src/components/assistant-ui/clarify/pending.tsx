'use client'

import { useStore } from '@nanostores/react'
import { type FormEvent, useCallback, useMemo, useRef, useState } from 'react'

import { Loader } from '@/components/ui/loader'
import { useI18n } from '@/i18n'
import { triggerHaptic } from '@/lib/haptics'
import { MessageQuestion } from '@/lib/icons'
import { useStoreSelector } from '@/lib/use-session-slice'
import {
  type ClarifyQuestion,
  type ClarifyRequest,
  clearClarifyRequest,
  finalizeClarify,
  releaseClarifyEdits,
  skipClarify
} from '@/store/clarify'
import { $clarifyEdits, answerFromStage, type ClarifyStage, editClarifyStage, emptyStage } from '@/store/clarify-edits'
import { $gateway } from '@/store/gateway'
import { reconnectAction } from '@/store/gateway-reconnect'
import { notifyError } from '@/store/notifications'

import { ClarifyConfirmBar } from './core/confirm-bar'
import { QuestionBlock } from './core/question-block'
import { CLARIFY_ICON_CLASS, ClarifyShell } from './core/shell'
import { useClarifyActivity } from './core/use-clarify-activity'
import { useClarifyKeys } from './core/use-clarify-keys'
import type { ClarifyArgs } from './parse'
import { handleClarifySubmitShortcut } from './submit-shortcut'
import { UndeliveredNotice } from './undelivered-notice'

const noStages: Record<string, ClarifyStage> = {}

/** Live batch card: all questions at once, staged locally, ONE confirm.
 * Picks and drafts stay in this window (`$clarifyEdits`, so they outlive the
 * component) — nothing reaches the server until the user presses the single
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

  const requestId = request?.requestId ?? ''
  const edits = useStoreSelector($clarifyEdits, all => all[requestId])
  const staged = edits?.staged ?? noStages
  const [confirming, setConfirming] = useState(false)
  // The store's flag covers a card remounted while its answers are still on their way.
  const submitting = confirming || Boolean(edits?.submitting)

  // A canonical gateway answers a batch one card at a time through the SAME
  // mounted tool row: a new live request is a new card, so the previous card's
  // submit latch must not carry over (that left question 2 disabled behind
  // question 1's spinner). Its edits are keyed by request, so they cannot.
  const [cardRequestId, setCardRequestId] = useState(request?.requestId)

  if (request?.requestId !== cardRequestId) {
    setCardRequestId(request?.requestId)

    if (request?.requestId) {
      setConfirming(false)
    }
  }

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

    setConfirming(true)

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
    } catch (error) {
      notifyError(error, copy.sendFailed)
      setConfirming(false)
      releaseClarifyEdits(request)
    }
  }, [copy, gateway, onAnswered, questions, request, stagedAnswer])

  const touched = useClarifyActivity(gateway, request)

  // Every edit a person makes to the card goes through here (a reconnect's replayed answers do not).
  const edit = useCallback(
    (question: ClarifyQuestion, change: (stage: ClarifyStage) => ClarifyStage) => {
      if (request) {
        touched()
        editClarifyStage(request, question.qid, change)
      }
    },
    [request, touched]
  )

  const toggleChoice = useCallback(
    (question: ClarifyQuestion, choice: string) =>
      edit(question, stage => {
        const choices = question.multiSelect
          ? stage.choices.includes(choice)
            ? stage.choices.filter(value => value !== choice)
            : [...stage.choices, choice]
          : [choice]

        // Multi-select keeps the typed text alongside the toggled choices; a
        // single-select pick replaces Other as the answer but keeps its text.
        return { ...stage, choices, other: question.multiSelect }
      }),
    [edit]
  )

  // Multi-select keeps the staged choices while the free-text field is
  // edited; single-select stays mutually exclusive.
  const draftFor = useCallback(
    (question: ClarifyQuestion, value: string) =>
      edit(question, stage => ({ choices: question.multiSelect ? stage.choices : [], draft: value, other: true })),
    [edit]
  )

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
  const clearStage = useCallback(
    (question: ClarifyQuestion) => edit(question, stage => ({ ...stage, choices: [], other: false })),
    [edit]
  )

  // Choosing a single-select's Other field (focus, its letter, Enter on its row) makes the
  // typed text the answer again and drops the earlier pick, as on a choice row.
  const chooseOther = useCallback(
    (question: ClarifyQuestion) => {
      if (!question.multiSelect) {
        edit(question, stage => ({ ...stage, choices: [], other: true }))
      }
    },
    [edit]
  )

  const isStaged = useCallback((question: ClarifyQuestion) => stagedAnswer(question) !== null, [stagedAnswer])

  const formRef = useRef<HTMLFormElement | null>(null)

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
