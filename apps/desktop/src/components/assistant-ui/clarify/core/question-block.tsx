'use client'

import { MessageTextContent } from '@/components/assistant-ui/markdown-text'
import { Textarea } from '@/components/ui/textarea'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'
import type { ClarifyQuestion } from '@/store/clarify'

import { ChoiceButton, KeyBadge, letterFor, OPTION_ROW_CLASS } from './choice-row'
import { CLARIFY_TEXTAREA_CLASS } from './shell'

interface QuestionBlockProps {
  cursor: null | number
  disabled: boolean
  onActivate: () => void
  onDraft: (value: string) => void
  /** Picks Other: the main composer takes the typing. */
  onOther: () => void
  /** Focus moved into an open-ended question's own answer field. */
  onOtherFocus: () => void
  onPick: (index: number) => void
  /** The main composer is typing this question's Other answer. */
  otherTyping: boolean
  question: ClarifyQuestion
  staged: { choices: string[]; draft: string }
}

/** One question's interactive block inside the live batch card. */
export function QuestionBlock({
  cursor,
  disabled,
  onActivate,
  onDraft,
  onOther,
  onOtherFocus,
  onPick,
  otherTyping,
  question,
  staged
}: QuestionBlockProps) {
  const { t } = useI18n()
  const copy = t.assistant.clarify
  const choices = question.choices ?? []
  const otherActive = cursor === choices.length

  return (
    <div
      className="grid gap-1"
      data-clarify-batch-question={question.qid}
      onFocus={onActivate}
      onPointerDown={onActivate}
    >
      <div className="flex items-start gap-2">
        {/* Markdown, not plain text: a question may carry a formatted summary. */}
        <div className="min-w-0 flex-1 font-medium leading-(--conversation-line-height)" data-clarify-question-text="">
          <MessageTextContent media={false} text={question.question} />
        </div>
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
              selected={staged.choices.includes(choice)}
            />
          ))}
          {/* Other hands typing to the main composer (no inline field): its Enter answers this question. */}
          <button
            aria-current={otherActive || undefined}
            aria-keyshortcuts={cursor === null ? undefined : `${letterFor(choices.length)} ${choices.length + 1}`}
            aria-pressed={otherTyping || Boolean(staged.draft.trim())}
            className={cn(
              OPTION_ROW_CLASS,
              'text-(--ui-text-secondary) hover:bg-(--chrome-action-hover) hover:text-(--ui-text-primary)',
              (otherActive || otherTyping) && 'bg-(--chrome-action-hover) text-(--ui-text-primary)'
            )}
            data-choice
            data-clarify-other-row={question.qid}
            data-highlighted={otherActive || undefined}
            disabled={disabled}
            onClick={onOther}
            type="button"
          >
            <KeyBadge
              char={letterFor(choices.length)}
              preview={otherActive || otherTyping}
              selected={Boolean(staged.draft.trim())}
            />
            <span className="flex-1 wrap-anywhere">{staged.draft.trim() || copy.other}</span>
          </button>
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

export const emptyStage = { choices: [] as string[], draft: '' }
