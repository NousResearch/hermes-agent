import { useStore } from '@nanostores/react'
import { useMemo } from 'react'

import { requestComposerFocus, requestComposerInsertAcked, requestComposerSubmit } from '@/app/chat/composer/focus'
import type { InteractiveDiffLines } from '@/components/chat/diff-lines'
import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import { Codicon } from '@/components/ui/codicon'
import { Textarea } from '@/components/ui/textarea'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { type DiffLine, diffLineKey } from '@/lib/diff-parse'
import { isSubmitEnter } from '@/lib/ime'
import { formatCombo } from '@/lib/keybinds/combo'
import { cn } from '@/lib/utils'
import { notifyError } from '@/store/notifications'
import { $reviewDiff, $reviewShipInfo, reviewCommentReader } from '@/store/review'
import {
  $reviewCommentDraft,
  $reviewCommentDraftText,
  $reviewComments,
  addReviewComment,
  cancelReviewCommentDraft,
  clearReviewComments,
  prepareReviewCommentHandoff,
  removeReviewComment,
  removeSentReviewComments,
  type ReviewComment,
  startReviewComment,
  toggleReviewCommentHeld
} from '@/store/review-comments'
import { prStudioTarget } from '@/store/review-pr-studio'

import { handOffReviewNotesToPrStudio } from './pr-studio-handoff'

const ICON = '0.85rem'

function lineLabel(comment: Pick<ReviewComment, 'endLine' | 'line'>): string {
  return comment.endLine && comment.endLine !== comment.line
    ? `${comment.line}-${comment.endLine}`
    : String(comment.line)
}

function lineKeys(side: string, line: number, endLine: number | undefined): string[] {
  const keys: string[] = []

  for (let n = line; n <= (endLine ?? line); n += 1) {
    keys.push(`${side}:${n}`)
  }

  return keys
}

/** Diff-row wiring for the review pane: which rows of the selected file carry
 *  a current comment (marker; outdated notes are not drawn on whatever line
 *  now has their number), which rows the draft covers, and the click that
 *  starts a draft or, with Shift, extends it along the same side. Null
 *  without a selected file so the panel stays inert. */
export function useReviewCommentLines(selectedPath: null | string): InteractiveDiffLines | undefined {
  const comments = useStore($reviewComments)
  const draft = useStore($reviewCommentDraft)
  const diff = useStore($reviewDiff)

  return useMemo(() => {
    if (!selectedPath) {
      return undefined
    }

    const commented = new Set(
      comments
        .filter(comment => comment.path === selectedPath && !comment.stale)
        .flatMap(comment => lineKeys(comment.side, comment.line, comment.endLine))
    )

    const selectedKeys = new Set(
      draft && draft.path === selectedPath && !draft.stale ? lineKeys(draft.side, draft.line, draft.endLine) : []
    )

    const onLineClick = (line: DiffLine, extend: boolean) => {
      if (!diffLineKey(line)) {
        return
      }

      const side = line.newNo != null ? 'new' : 'old'
      const no = line.newNo ?? line.oldNo ?? 0

      if (extend && draft && draft.path === selectedPath && draft.side === side && !draft.stale) {
        const start = Math.min(draft.line, no)
        const end = Math.max(draft.endLine ?? draft.line, no)

        startReviewComment({ ...draft, anchor: undefined, endLine: end, line: start }, diff)

        return
      }

      startReviewComment({ kind: line.kind, line: no, path: selectedPath, side, snippet: line.text }, diff)
    }

    return { commented, onLineClick, selectedKeys }
  }, [comments, diff, draft, selectedPath])
}

/** Line comments under the selected file's diff: the draft editor for the
 *  clicked diff row, the running list across files (each note checked into
 *  the next send or held back for a later one), and the one-click hand-off
 *  that sends the checked notes to the owning chat's agent (the ship bar's
 *  requestComposerSubmit path). Renders nothing until a line is clicked or a
 *  comment exists, so the pane is unchanged for non-commenting users. */
export function ReviewComments() {
  const { t } = useI18n()
  const c = t.statusStack.coding
  const comments = useStore($reviewComments)
  const draft = useStore($reviewCommentDraft)
  const body = useStore($reviewCommentDraftText)
  const shipInfo = useStore($reviewShipInfo)
  const setBody = (text: string) => $reviewCommentDraftText.set(text)

  if (!draft && comments.length === 0) {
    return null
  }

  const submitDraft = () => {
    if (!draft || !body.trim()) {
      return
    }

    addReviewComment({ ...draft, body: body.trim() })
    setBody('')
  }

  const batchSize = comments.filter(comment => !comment.held).length

  // Every note is re-checked against its file's current diff first, so an
  // outdated note goes out labelled as such. Only the notes checked at the
  // click go, to the chat the pane belonged to then; the held ones stay for
  // a later send. If the pane moved to another chat meanwhile, nothing goes.
  const sendToAgent = async () => {
    const handoff = await prepareReviewCommentHandoff(reviewCommentReader())

    if (!handoff) {
      return
    }

    if ('unreadable' in handoff) {
      notifyError(new Error(c.commentsNotRechecked(handoff.unreadable.join(', '))), c.sendComments)

      return
    }

    if (!requestComposerSubmit(handoff.prompt, { target: handoff.target })) {
      notifyError(new Error(c.agentShipUnavailable), c.sendComments)

      return
    }

    removeSentReviewComments(handoff.ids)
  }

  // Same prompt, dropped into the owning chat's draft instead of sent, so the
  // user can add context before the agent sees it.
  const editInComposer = async () => {
    const handoff = await prepareReviewCommentHandoff(reviewCommentReader())

    if (!handoff) {
      return
    }

    if ('unreadable' in handoff) {
      notifyError(new Error(c.commentsNotRechecked(handoff.unreadable.join(', '))), c.editCommentsInComposer)

      return
    }

    // Keep the notes unless a composer actually took the prompt.
    if (!(await requestComposerInsertAcked(handoff.prompt, { mode: 'block', target: handoff.target }))) {
      notifyError(new Error(c.agentShipUnavailable), c.editCommentsInComposer)

      return
    }

    requestComposerFocus(handoff.target)
    removeSentReviewComments(handoff.ids)
  }

  return (
    <div
      className="flex min-h-0 shrink flex-col gap-1.5 overflow-y-auto border-t border-(--ui-stroke-secondary) p-2"
      data-suppress-pane-reveal-side=""
    >
      {draft && (
        <div className="flex flex-col gap-1">
          <div className="truncate font-mono text-[0.64rem] text-(--ui-text-tertiary)" title={draft.snippet}>
            {c.commentOnLine(draft.path, lineLabel(draft))}
          </div>
          <div className="relative">
            <Textarea
              autoFocus
              className="field-sizing-content max-h-32 min-h-0 resize-none pr-9"
              onChange={event => setBody(event.target.value)}
              onKeyDown={event => {
                if ((event.metaKey || event.ctrlKey) && isSubmitEnter(event)) {
                  event.preventDefault()
                  submitDraft()
                }

                if (event.key === 'Escape') {
                  cancelReviewCommentDraft()
                  setBody('')
                }
              }}
              placeholder={c.commentPlaceholder(formatCombo('mod+enter'))}
              value={body}
            />
            <span className="absolute inset-y-0 right-1 flex items-start pt-1">
              <Tip label={c.addComment}>
                <Button
                  aria-label={c.addComment}
                  className="size-6"
                  disabled={!body.trim()}
                  onClick={submitDraft}
                  size="icon-xs"
                  variant="ghost"
                >
                  <Codicon name="check" size={ICON} />
                </Button>
              </Tip>
            </span>
          </div>
        </div>
      )}

      {comments.length > 0 && (
        <>
          <div className="flex items-center gap-1">
            <span className="min-w-0 flex-1 text-[0.66rem] font-medium text-(--ui-text-secondary)">
              {batchSize === comments.length
                ? c.commentsCount(comments.length)
                : c.commentsSelected(batchSize, comments.length)}
            </span>
            <Tip label={c.clearComments}>
              <Button
                aria-label={c.clearComments}
                className="size-6"
                onClick={clearReviewComments}
                size="icon-xs"
                variant="ghost"
              >
                <Codicon name="trash" size={ICON} />
              </Button>
            </Tip>
          </div>
          <div className="flex max-h-44 flex-col gap-1 overflow-auto">
            {comments.map(comment => (
              <div
                className="group flex items-start gap-1 rounded-md bg-(--ui-control-background) px-1.5 py-1"
                data-review-comment-held={comment.held ? '' : undefined}
                key={comment.id}
              >
                <Checkbox
                  aria-label={c.includeCommentInSend}
                  checked={!comment.held}
                  className="mt-0.5 size-3.5"
                  onCheckedChange={() => toggleReviewCommentHeld(comment.id)}
                />
                <div className={cn('min-w-0 flex-1', comment.held && 'opacity-60')}>
                  <div className="flex min-w-0 items-center gap-1 font-mono text-[0.62rem] text-(--ui-text-tertiary)">
                    <span className="min-w-0 truncate">
                      {comment.path}:{lineLabel(comment)}
                    </span>
                    {comment.stale && (
                      <Tip label={c.commentOutdatedHint}>
                        <span
                          className="shrink-0 rounded-sm border border-(--ui-status-warning) px-1 font-sans text-[0.58rem] leading-3.5 text-(--ui-status-warning)"
                          data-review-comment-stale=""
                        >
                          {c.commentOutdated}
                        </span>
                      </Tip>
                    )}
                  </div>
                  <div className={cn('text-[0.68rem] wrap-break-word text-(--ui-text-secondary)')}>{comment.body}</div>
                </div>
                <Tip label={c.removeComment}>
                  <Button
                    aria-label={c.removeComment}
                    className="size-5 shrink-0 opacity-0 group-hover:opacity-100"
                    onClick={() => removeReviewComment(comment.id)}
                    size="icon-xs"
                    variant="ghost"
                  >
                    <Codicon name="close" size="0.7rem" />
                  </Button>
                </Tip>
              </div>
            ))}
          </div>
          <div className="flex items-center justify-center gap-1">
            <Button
              className="min-w-0 justify-center text-[0.7rem] text-muted-foreground/85 hover:text-foreground"
              disabled={batchSize === 0}
              onClick={() => void sendToAgent()}
              size="sm"
              variant="ghost"
            >
              <span className="truncate underline underline-offset-2">{c.sendComments}</span>
            </Button>
            <Tip label={c.editCommentsInComposer}>
              <Button
                aria-label={c.editCommentsInComposer}
                className="size-6 shrink-0"
                disabled={batchSize === 0}
                onClick={() => void editInComposer()}
                size="icon-xs"
                variant="ghost"
              >
                <Codicon name="edit" size={ICON} />
              </Button>
            </Tip>
          </div>
          {prStudioTarget(shipInfo.pr) && (
            <div className="flex items-center justify-center">
              <Tip label={c.prStudioHandoffTip}>
                <Button
                  className="min-w-0 justify-center text-[0.7rem] text-muted-foreground/85 hover:text-foreground"
                  disabled={batchSize === 0}
                  onClick={() => void handOffReviewNotesToPrStudio(c)}
                  size="sm"
                  variant="ghost"
                >
                  <Codicon name="git-pull-request" size={ICON} />
                  <span className="truncate">{c.prStudioHandoff}</span>
                </Button>
              </Tip>
            </div>
          )}
        </>
      )}
    </div>
  )
}
