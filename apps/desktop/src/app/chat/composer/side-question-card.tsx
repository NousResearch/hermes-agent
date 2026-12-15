import { useStore } from '@nanostores/react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Input } from '@/components/ui/input'
import { useI18n } from '@/i18n'
import {
  $stagedSideQuestions,
  clearStagedSideQuestion,
  sideQuestionText,
  type StagedSideQuestion,
  stagedSideQuestionFor,
  stageSideQuestion
} from '@/store/side-question-stage'

import { requestComposerSubmit } from './focus'
import { useComposerScope, useComposerSurfaceId } from './scope'

/**
 * A side question staged from highlighted transcript prose (see
 * `store/side-question-stage.ts`). It has its own question field, so the
 * composer draft below it is never replaced, and it sends only on Ask, as
 * `/btw` through the composer's own submit path (which runs it beside a live
 * reply). It renders only in the pane the selection came from, and only while
 * that pane still shows the session the selection was made in.
 */
export function SideQuestionCard({ sessionId }: { sessionId: null | string | undefined }) {
  const surfaceId = useComposerSurfaceId()
  const staged = stagedSideQuestionFor(useStore($stagedSideQuestions), surfaceId, sessionId)

  return staged ? (
    // Keyed by pane AND chat too: another chat staging the same message id and excerpt is a
    // new card, never the old one with its typed question.
    <StagedCard
      key={`${staged.surfaceId}:${staged.sessionId}:${staged.messageId}:${staged.excerpt}`}
      sessionId={sessionId}
      staged={staged}
    />
  ) : null
}

function StagedCard({ sessionId, staged }: { sessionId: null | string | undefined; staged: StagedSideQuestion }) {
  const { t } = useI18n()
  const copy = t.composer.sideQuestion
  const scope = useComposerScope()
  const question = staged.question ?? ''

  const attribution =
    staged.role === 'user'
      ? copy.fromYourMessage
      : staged.turnPrompt
        ? copy.fromReplyTo(staged.turnPrompt)
        : copy.fromReply

  const ask = () => {
    // The pane may have moved to another chat, or the excerpt been replaced, since
    // this card rendered: send only while the store still holds THIS staged entry
    // for the chat the pane shows now, so a question never crosses chats.
    const current = stagedSideQuestionFor($stagedSideQuestions.get(), staged.surfaceId, sessionId)

    if (!question.trim() || current !== staged) {
      return
    }

    // Cleared only once the composer took it; one refusing requests (its backend starting or
    // stopping, input off) leaves the card and the typed question as they were.
    if (
      requestComposerSubmit(sideQuestionText(staged, question, attribution), {
        surfaceId: staged.surfaceId,
        target: scope.target
      })
    ) {
      clearStagedSideQuestion(staged.surfaceId)
    }
  }

  return (
    <div
      aria-label={copy.title}
      className="mx-2 mb-1.5 flex flex-col gap-1.5 rounded-lg border border-border/70 bg-muted/40 px-3 py-2 text-sm"
      data-slot="composer-side-question"
      onKeyDown={event => {
        if (event.key === 'Escape' && !event.nativeEvent.isComposing && event.nativeEvent.keyCode !== 229) {
          event.preventDefault()
          event.stopPropagation()
          clearStagedSideQuestion(staged.surfaceId)
        }
      }}
      role="form"
    >
      <div className="flex items-center gap-1.5 text-xs text-muted-foreground">
        <Codicon className="size-3.5" name="comment-discussion" />
        <span className="min-w-0 flex-1 truncate">{attribution}</span>
        <Button
          aria-label={copy.dismiss}
          className="size-5"
          onClick={() => clearStagedSideQuestion(staged.surfaceId)}
          size="icon"
          type="button"
          variant="ghost"
        >
          <Codicon className="size-3.5" name="close" />
        </Button>
      </div>
      <blockquote
        className="max-h-24 overflow-y-auto whitespace-pre-wrap border-l-2 border-border pl-2 text-xs text-foreground/80"
        data-slot="composer-side-question-excerpt"
      >
        {staged.excerpt}
      </blockquote>
      <div className="flex items-center gap-1.5">
        <Input
          aria-label={copy.placeholder}
          autoFocus
          className="flex-1"
          onChange={event => {
            if ($stagedSideQuestions.get()[staged.surfaceId] === staged) {
              stageSideQuestion({ ...staged, question: event.target.value })
            }
          }}
          onKeyDown={event => {
            if (event.nativeEvent.isComposing || event.nativeEvent.keyCode === 229) {
              return
            }
            if (event.key === 'Enter') {
              event.preventDefault()
              event.stopPropagation()
              ask()
            }
          }}
          placeholder={copy.placeholder}
          size="sm"
          value={question}
        />
        <Button data-slot="side-question-ask" disabled={!question.trim()} onClick={ask} size="sm" type="button">
          {copy.ask}
        </Button>
      </div>
    </div>
  )
}
