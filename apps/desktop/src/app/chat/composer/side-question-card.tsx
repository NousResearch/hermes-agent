import { useStore } from '@nanostores/react'
import { type FormEvent, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'
import {
  $stagedSideQuestions,
  clearStagedSideQuestion,
  sideQuestionText,
  type StagedSideQuestion,
  stagedSideQuestionFor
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
    <StagedCard key={`${staged.messageId}:${staged.excerpt}`} sessionId={sessionId} staged={staged} />
  ) : null
}

function StagedCard({ sessionId, staged }: { sessionId: null | string | undefined; staged: StagedSideQuestion }) {
  const { t } = useI18n()
  const copy = t.composer.sideQuestion
  const scope = useComposerScope()
  const [question, setQuestion] = useState('')

  const attribution =
    staged.role === 'user'
      ? copy.fromYourMessage
      : staged.turnPrompt
        ? copy.fromReplyTo(staged.turnPrompt)
        : copy.fromReply

  const ask = (event: FormEvent) => {
    event.preventDefault()

    // The pane may have moved to another chat since the card rendered; the
    // question belongs to the chat the excerpt came from, so it never crosses.
    if (!question.trim() || sessionId !== staged.sessionId) {
      return
    }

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
    <form
      aria-label={copy.title}
      className="mx-2 mb-1.5 flex flex-col gap-1.5 rounded-lg border border-border/70 bg-muted/40 px-3 py-2 text-sm"
      data-slot="composer-side-question"
      onSubmit={ask}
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
        <input
          aria-label={copy.placeholder}
          autoFocus
          className="h-7 min-w-0 flex-1 rounded-md border border-border bg-background px-2 text-sm outline-none focus-visible:ring-1 focus-visible:ring-ring"
          onChange={event => setQuestion(event.target.value)}
          onKeyDown={event => {
            if (event.key === 'Escape') {
              event.stopPropagation()
              clearStagedSideQuestion(staged.surfaceId)
            }
          }}
          placeholder={copy.placeholder}
          value={question}
        />
        <Button disabled={!question.trim()} size="sm" type="submit">
          {copy.ask}
        </Button>
      </div>
    </form>
  )
}
