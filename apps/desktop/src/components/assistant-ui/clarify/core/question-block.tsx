'use client'

import type { KeyboardEvent } from 'react'

import { Textarea } from '@/components/ui/textarea'
import { useI18n } from '@/i18n'
import { isSubmitEnter } from '@/lib/ime'
import { cn } from '@/lib/utils'
import type { ClarifyQuestion } from '@/store/clarify'

import { ChoiceButton, KeyBadge, letterFor, OPTION_ROW_CLASS } from './choice-row'
import { CLARIFY_TEXTAREA_CLASS } from './shell'

interface QuestionBlockProps {
  cursor: null | number
  disabled: boolean
  onActivate: () => void
  /** Tab reached a choice: the highlight follows, so Space and Enter act on the focused row. */
  onChoiceFocus: (index: number) => void
  onDraft: (value: string) => void
  /** Focus moved into the question's own answer field (Other, or an open-ended question's). */
  onOtherFocus: () => void
  /** Plain Enter in the Other field: answer it like Enter on a staged row. */
  onOtherSubmit: () => void
  onPick: (index: number) => void
  question: ClarifyQuestion
  staged: ClarifyStage
}

/** One question's interactive block inside the live batch card. */
export function QuestionBlock({
  cursor,
  disabled,
  onActivate,
  onChoiceFocus,
  onDraft,
  onOtherFocus,
  onOtherSubmit,
  onPick,
  question,
  staged
}: QuestionBlockProps) {
  const { t } = useI18n()
  const copy = t.assistant.clarify
  const choices = question.choices ?? []
  const otherActive = cursor === choices.length
  // A single-select's kept draft only counts once Other is the pick again.
  const otherSelected = Boolean(staged.draft.trim()) && (question.multiSelect || staged.other)

  return (
    <div
      className="grid gap-1"
      data-clarify-batch-question={question.qid}
      onFocus={onActivate}
      onPointerDown={onActivate}
    >
      <div className="flex items-start gap-2">
        <span className="flex-1 whitespace-pre-wrap font-medium leading-(--conversation-line-height)">
          {question.question}
        </span>
        {choices.length > 0 ? (
          <span
            className="mt-px shrink-0 rounded-sm bg-(--chrome-action-hover) px-1 py-px text-[0.625rem] text-(--ui-text-tertiary)"
            data-clarify-select-mode={question.multiSelect ? 'multi' : 'single'}
          >
            {question.multiSelect ? copy.multiSelectHint : copy.singleSelectHint}
          </span>
        ) : null}
      </div>

      {choices.length > 0 ? (
        <div className="grid gap-px" role="group">
          {choices.map((choice, index) => (
            <ChoiceButton
              active={cursor === index}
              char={letterFor(index)}
              choice={choice}
              disabled={disabled}
              key={`${index}-${choice}`}
              keyShortcuts={cursor === null ? undefined : `${letterFor(index)} ${index + 1}`}
              onClick={() => onPick(index)}
              onFocus={() => onChoiceFocus(index)}
              selected={staged.choices.includes(choice)}
            />
          ))}
          <label
            className={cn(OPTION_ROW_CLASS, 'items-center', otherActive && 'bg-(--chrome-action-hover)')}
            data-clarify-other-row={question.qid}
            data-highlighted={otherActive || undefined}
          >
            <KeyBadge
              char={letterFor(choices.length)}
              disabled={disabled}
              preview={otherActive}
              selected={otherSelected}
            />
            {/* The answer is typed here, in the card: the main composer stays the user's own. */}
            <Textarea
              aria-current={otherActive || undefined}
              aria-keyshortcuts={cursor === null ? undefined : `${letterFor(choices.length)} ${choices.length + 1}`}
              className={CLARIFY_TEXTAREA_CLASS}
              disabled={disabled}
              onChange={event => onDraft(event.target.value)}
              onFocus={onOtherFocus}
              onKeyDown={event => otherFieldKeyDown(event, onOtherSubmit)}
              placeholder={copy.other}
              rows={1}
              size="sm"
              value={staged.draft}
            />
          </label>
        </div>
      ) : (
        <Textarea
          className={CLARIFY_TEXTAREA_CLASS}
          disabled={disabled}
          onChange={event => onDraft(event.target.value)}
          onFocus={onOtherFocus}
          placeholder={copy.placeholder}
          rows={1}
          size="sm"
          value={staged.draft}
        />
      )}
    </div>
  )
}

/** Enter (not Shift+Enter, not an IME commit) answers; Esc gives the keyboard back to the choice rows.
 *  Enter in an empty field sends nothing: it must never submit a different, earlier pick. */
function otherFieldKeyDown(event: KeyboardEvent<HTMLTextAreaElement>, submit: () => void) {
  if (event.key === 'Escape') {
    event.preventDefault()
    event.currentTarget.blur()
  } else if (isSubmitEnter(event) && !event.shiftKey && !event.metaKey && !event.ctrlKey && !event.altKey) {
    event.preventDefault()

    if (event.currentTarget.value.trim()) {
      submit()
    }
  }
}

/** A question's staged picks and typed text. `other` says whether a single-select's answer is the
 *  typed text: picking a choice or moving the cursor turns it off but keeps the text, so choosing
 *  Other again brings the draft back. A multi-select always counts its text. */
export interface ClarifyStage {
  choices: string[]
  draft: string
  other: boolean
}

export const emptyStage: ClarifyStage = { choices: [], draft: '', other: false }
