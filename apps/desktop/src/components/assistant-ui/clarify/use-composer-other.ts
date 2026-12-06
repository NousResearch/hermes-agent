import { useStore } from '@nanostores/react'
import { type RefObject, useCallback, useEffect, useMemo } from 'react'

import { type ComposerTarget, requestComposerFocus } from '@/app/chat/composer/focus'
import { RICH_INPUT_SLOT } from '@/app/chat/composer/rich-editor'
import {
  type ClarifyQuestion,
  type ClarifyRequest,
  leaveClarifyOther,
  onClarifyOtherReturn,
  sessionClarifyOther,
  setClarifyOther
} from '@/store/clarify'

type Stage = Record<string, { choices: string[]; draft: string }>

/** The chat surface (its composer and transcript) a card sits in. */
const composerSurface = (formRef: RefObject<HTMLFormElement | null>) =>
  formRef.current?.closest<HTMLElement>('[data-composer-target]') ?? null

interface ComposerOtherOptions {
  clearStage: (question: ClarifyQuestion) => void
  formRef: RefObject<HTMLFormElement | null>
  /** The live request, or null while the card is a preview. */
  request: ClarifyRequest | null
  staged: Stage
}

/**
 * "Other" on a live card hands typing to the main composer (the chat surface the card sits in), which
 * then answers that question on Enter (`answerClarifyText`). A single-select Other replaces the pick, so
 * a later pick on the card ends Other mode; a multi-select one carries the card's picks along.
 */
export function useComposerOther({ clearStage, formRef, request, staged }: ComposerOtherOptions) {
  const sessionId = request?.sessionId
  const $other = useMemo(() => sessionClarifyOther(sessionId), [sessionId])
  const target = useStore($other)
  const typing = target && request && target.requestId === request.requestId ? target : null

  const handOff = useCallback(
    (question: ClarifyQuestion) => {
      if (!request) {
        return
      }

      if (!question.multiSelect) {
        clearStage(question)
      }

      setClarifyOther(request.sessionId, {
        choices: question.multiSelect ? (staged[question.qid]?.choices ?? []) : [],
        qid: question.qid,
        requestId: request.requestId
      })

      const target = composerSurface(formRef)?.dataset.composerTarget as ComposerTarget | undefined

      requestComposerFocus(target ?? 'active')
    },
    [clearStage, formRef, request, staged]
  )

  const picked = typing ? (staged[typing.qid]?.choices ?? []) : []
  const pickedKey = picked.join('\n')
  const multiSelect = request?.questions.find(question => question.qid === typing?.qid)?.multiSelect

  // Picks made on the card while the composer types keep Other mode in step with them.
  useEffect(() => {
    if (!typing || !request) {
      return
    }

    if (!multiSelect) {
      if (picked.length > 0) {
        setClarifyOther(request.sessionId, null)
      }
    } else if (pickedKey !== typing.choices.join('\n')) {
      setClarifyOther(request.sessionId, { ...typing, choices: picked })
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps -- keyed by the picks, not their array identity
  }, [multiSelect, pickedKey, request, typing])

  // Esc in this surface's composer while it types the answer gives the keyboard back to the card.
  // Bubble phase, after the composer's own Esc (closing its @ / slash menu) had its turn.
  useEffect(() => {
    if (!typing || !request) {
      return
    }

    const onKeyDown = (event: globalThis.KeyboardEvent) => {
      const editor = (event.target as HTMLElement | null)?.closest?.(`[data-slot="${RICH_INPUT_SLOT}"]`)
      const surface = composerSurface(formRef)

      if (event.key !== 'Escape' || event.defaultPrevented || !editor || (surface && !surface.contains(editor))) {
        return
      }

      event.preventDefault()
      leaveClarifyOther(request.sessionId)
    }

    window.addEventListener('keydown', onKeyDown)

    return () => window.removeEventListener('keydown', onKeyDown)
  }, [formRef, request, typing])

  return { handOff, typingQid: typing?.qid ?? null }
}

/** When the composer gives the keyboard back (Esc, or an answer with questions still open), the card
 *  takes it with its cursor on that question's Other row, so its shortcuts and Enter work again. The
 *  composer is blurred rather than the row focused: the redesign hands programmatic focus inside the
 *  transcript straight back to the composer, and the card's keys only stand down for a focused field. */
export function useClarifyOtherReturn(
  formRef: RefObject<HTMLFormElement | null>,
  request: ClarifyRequest | null,
  questions: ClarifyQuestion[],
  focusRow: (index: number, row: number) => void
) {
  useEffect(() => {
    if (!request) {
      return
    }

    return onClarifyOtherReturn(target => {
      const index = questions.findIndex(question => question.qid === target.qid)

      if (target.requestId !== request.requestId || index < 0) {
        return
      }

      focusRow(index, questions[index]?.choices?.length ?? 0)

      // After the composer's own keydown: an Enter that answered must not also activate the row.
      window.setTimeout(() => {
        const active = formRef.current?.ownerDocument.activeElement
        const editor = active?.closest<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)
        const surface = composerSurface(formRef)

        if (editor && (!surface || surface.contains(editor))) {
          editor.blur()
        }
      }, 0)
    })
  }, [focusRow, formRef, questions, request])
}
