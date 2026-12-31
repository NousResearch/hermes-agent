import { type RefObject, useCallback, useEffect, useState } from 'react'

import { clarifyCardOwnsKey } from '@/lib/keybinds/composer-focus-keys'
import type { ClarifyQuestion } from '@/store/clarify'

import { arrowMove, focusedChoice, isForeignKeystroke, shortcutIndex } from './use-clarify-keys-handlers'

interface ClarifyKeysOptions {
  columns?: number
  enabled: boolean
  formRef: RefObject<HTMLFormElement | null>
  initialRow?: number
  isStaged: (question: ClarifyQuestion, row?: number) => boolean
  onClear?: (question: ClarifyQuestion) => void
  onConfirm: () => void
  onToggle: (question: ClarifyQuestion, choice: string) => void
  other?: boolean
  questions: ClarifyQuestion[]
  shortcuts?: boolean
}

export function useClarifyKeys({
  columns,
  enabled,
  formRef,
  initialRow = 0,
  isStaged,
  onClear,
  onConfirm,
  onToggle,
  other = true,
  questions,
  shortcuts = true
}: ClarifyKeysOptions) {
  const [cursor, setCursor] = useState({ question: 0, row: initialRow })
  const questionIndex = Math.min(cursor.question, Math.max(questions.length - 1, 0))
  const active = questions[questionIndex]
  const choices = active?.choices ?? []
  const otherRows = other ? 1 : 0
  const row = Math.min(cursor.row, choices.length - 1 + otherRows)

  const focusQuestion = useCallback(
    (index: number) => setCursor(current => (current.question === index ? current : { question: index, row: 0 })),
    []
  )

  const focusRow = useCallback(
    (index: number, choiceIndex: number) =>
      setCursor(current =>
        current.question === index && current.row === choiceIndex ? current : { question: index, row: choiceIndex }
      ),
    []
  )

  const onOtherFocus = useCallback(
    (index: number) => setCursor({ question: index, row: questions[index]?.choices?.length ?? 0 }),
    [questions]
  )

  const focusOther = useCallback(
    (index: number) => {
      onOtherFocus(index)

      const block = formRef.current?.querySelectorAll<HTMLElement>('[data-clarify-batch-question]')[index]

      block?.querySelector<HTMLTextAreaElement>('textarea')?.focus()
    },
    [formRef, onOtherFocus]
  )

  // A multi-select is never "open": zero picks is a valid answer ("pick any"). Counting it
  // open would let plain Enter jump onto its first row, where Enter only toggles a choice,
  // so mashing Enter would flip that choice on and off forever and never send the set.
  const isOpen = useCallback(
    (question: ClarifyQuestion | undefined) => Boolean(question && !question.multiSelect && !isStaged(question)),
    [isStaged]
  )

  const nextUnstaged = useCallback(
    (index: number): null | number => {
      for (let offset = 1; offset < questions.length; offset += 1) {
        const candidate = (index + offset) % questions.length

        if (isOpen(questions[candidate])) {
          return candidate
        }
      }

      return null
    },
    [isOpen, questions]
  )

  const pick = useCallback(
    (index: number, choiceIndex: number) => {
      const question = questions[index]
      const choice = question?.choices?.[choiceIndex]

      if (!question || choice === undefined) {
        return
      }

      onToggle(question, choice)

      const next = question.multiSelect ? null : nextUnstaged(index)

      if (next !== null && !questions[next]?.choices?.length) {
        focusOther(next)

        return
      }

      setCursor(next === null ? { question: index, row: choiceIndex } : { question: next, row: 0 })
    },
    [focusOther, nextUnstaged, onToggle, questions]
  )

  const move = useCallback(
    (delta: number, wrap = true) => {
      const itemCount = choices.length + otherRows

      if (!active || (!wrap && (row + delta < 0 || row + delta >= itemCount))) {
        return
      }

      if (!active.multiSelect) {
        onClear?.(active)
      }

      setCursor({ question: questionIndex, row: (row + delta + itemCount) % itemCount })
    },
    [active, choices.length, onClear, otherRows, questionIndex, row]
  )

  // Plain Enter submits the set only once no question is open, from any question (the last one
  // included); otherwise it moves to the first open one, so a set is never sent half answered by
  // accident (Cmd/Ctrl+Enter still submits from anywhere).
  const advance = useCallback(() => {
    const next = questions.findIndex(isOpen)

    if (next < 0) {
      onConfirm()
    } else if (questions[next]?.choices?.length) {
      setCursor({ question: next, row: 0 })
    } else {
      focusOther(next)
    }
  }, [focusOther, isOpen, onConfirm, questions])

  /** Enter in a question's Other field: once it holds an answer, the same as Enter on a staged row. */
  const submitOther = useCallback(
    (index: number) => {
      const question = questions[index]

      if (!question || !isStaged(question)) {
        return
      }

      // The field gives the card its keys back, or the next question's rows could not take them.
      const field = formRef.current?.ownerDocument.activeElement

      if (field instanceof HTMLElement) {
        field.blur()
      }

      advance()
    },
    [advance, formRef, isStaged, questions]
  )

  const activate = useCallback(() => {
    if (!active) {
      return
    }

    const choice = active.choices?.[row]

    if (active.multiSelect && choice !== undefined) {
      pick(questionIndex, row)

      return
    }

    // Tab can reach another choice while an earlier pick stands: Enter picks the focused one, never sends the old.
    if (isStaged(active, row) && focusedChoice(formRef.current)?.ariaPressed !== 'false') {
      advance()

      return
    }

    if (choice !== undefined) {
      pick(questionIndex, row)

      return
    }

    focusOther(questionIndex)
  }, [active, advance, focusOther, formRef, isStaged, pick, questionIndex, row])

  // A choice the highlight left gives up focus, or it would pull the highlight back to itself when
  // the window regains focus. Only a blur: the composer claims any focus a script moves.
  useEffect(() => {
    const focused = focusedChoice(formRef.current)
    const block = formRef.current?.querySelectorAll<HTMLElement>('[data-clarify-batch-question]')[questionIndex]

    if (focused !== block?.querySelectorAll('button[data-choice]')[row]) {
      focused?.blur()
    }
  }, [formRef, questionIndex, row])

  useEffect(() => {
    if (!enabled || !active) {
      return
    }

    const pickByIndex = (event: globalThis.KeyboardEvent, index: number) => {
      if (index < choices.length) {
        event.preventDefault()
        pick(questionIndex, index)
      } else if (other && index === choices.length) {
        event.preventDefault()
        focusOther(questionIndex)
      }
    }

    const onKeyDown = (event: globalThis.KeyboardEvent) => {
      if (isForeignKeystroke(event, formRef.current)) {
        return
      }

      const arrow = arrowMove(event.key, columns)

      if (arrow) {
        if (choices.length > 0) {
          event.preventDefault()
          move(arrow.delta, arrow.wrap)
        }

        return
      }

      const index = shortcuts ? shortcutIndex(event.key) : null

      if (index !== null) {
        pickByIndex(event, index)

        return
      }

      if (event.key === 'Enter') {
        event.preventDefault()
        activate()
      }

      // Space picks (or toggles) the highlighted row and never sends the card.
      if (event.key === ' ' && clarifyCardOwnsKey(event)) {
        event.preventDefault()

        if (!event.repeat) {
          pickByIndex(event, row)
        }
      }
    }

    window.addEventListener('keydown', onKeyDown)

    return () => window.removeEventListener('keydown', onKeyDown)
  }, [
    activate,
    active,
    choices.length,
    columns,
    enabled,
    focusOther,
    formRef,
    move,
    other,
    pick,
    questionIndex,
    row,
    shortcuts
  ])

  return {
    activeQuestion: questionIndex,
    cursorRow: row,
    focusOther,
    focusQuestion,
    focusRow,
    onOtherFocus,
    pick,
    submitOther
  }
}
