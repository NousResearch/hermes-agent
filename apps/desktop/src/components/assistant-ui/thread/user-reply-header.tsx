import { type FC } from 'react'

import { requestComposerFocus } from '@/app/chat/composer/focus'
import { Codicon } from '@/components/ui/codicon'
import { Tip } from '@/components/ui/tooltip'
import type { Translations } from '@/i18n/types'
import { triggerHaptic } from '@/lib/haptics'
import { jumpToReplyTarget } from '@/lib/reply-jump'
import { cn } from '@/lib/utils'
import { replyExcerpt, type ReplyTarget, setReplyTarget } from '@/store/reply-target'

type ThreadCopy = Translations['assistant']['thread']

export const USER_ACTION_ICON_BUTTON_CLASS =
  'grid place-items-center rounded-md bg-transparent text-(--ui-text-secondary) transition-colors hover:bg-(--ui-control-active-background) hover:text-foreground disabled:cursor-default disabled:text-(--ui-text-quaternary) disabled:opacity-70'

export const USER_ACTION_ICON_SIZE = '0.6875rem'

/** Attributes marking this bubble as a quote target for `setReplyTarget`/the thread's jump. The
 *  row anchor is unconditional: a persisted quote header in a watch window must still jump. */
export function replyTargetAttrs(
  enabled: boolean,
  messageId: string | undefined,
  rowId: number | undefined,
  sessionKey: null | string | undefined
): Record<string, string | undefined> {
  return {
    ...(enabled
      ? {
          'data-reply-message-id': messageId,
          'data-reply-role': 'user',
          'data-reply-session-key': sessionKey ?? undefined
        }
      : {}),
    'data-reply-row-id': rowId !== undefined ? String(rowId) : undefined
  }
}

/** The Reply action and its jump-target attributes share one gate: a watch
 *  window, a scope-less composer or an attachment-only/empty turn has no
 *  quotable line. Kept out of the message component's branch budget. */
export function replyGate(
  readOnly: boolean,
  scopeKey: null | string | undefined,
  text: string,
  startReply: () => void
): { canReply: boolean; contentAttrs: Record<string, string>; onReply: (() => void) | undefined } {
  const canReply = !readOnly && Boolean(scopeKey) && Boolean(replyExcerpt(text))

  return {
    canReply,
    contentAttrs: canReply ? { 'data-reply-content': '' } : {},
    onReply: canReply ? startReply : undefined
  }
}

/** Install a message as the composer's pending quote; shared by user and assistant actions. */
export function startReplyToMessage({
  author,
  messageId,
  readOnly,
  rowId,
  scopeKey,
  target,
  text
}: {
  author: ReplyTarget['author']
  messageId: string
  readOnly: boolean
  rowId: number | undefined
  scopeKey: null | string | undefined
  target: Parameters<typeof requestComposerFocus>[0]
  text: string
}): boolean {
  if (readOnly || !scopeKey) {
    return false
  }

  const excerpt = replyExcerpt(text)

  if (!excerpt) {
    return false
  }

  triggerHaptic('selection')
  setReplyTarget(scopeKey, {
    messageId,
    author,
    excerpt,
    ...(rowId !== undefined ? { rowId } : {})
  })
  requestComposerFocus(target)

  return true
}

/** The persisted quote above a message: "Replying to <author>: <excerpt>", clickable to jump. */
export const UserReplyHeader: FC<{ copy: ThreadCopy; reply?: ReplyTarget }> = ({ copy, reply }) => {
  if (!reply) {
    return null
  }

  const author = reply.author === 'user' ? copy.replyTargetUser : copy.replyTargetAgent

  return (
    <button
      className="mb-1 flex max-w-full items-center gap-1.5 rounded-md border-s-2 border-(--ui-accent) bg-(--ui-control-hover-background)/40 px-2 py-0.5 text-left text-[0.6875rem] leading-5"
      data-slot="aui_user-reply-header"
      onClick={event => {
        event.preventDefault()
        event.stopPropagation()
        jumpToReplyTarget(reply, event.currentTarget)
      }}
      type="button"
    >
      <Codicon aria-hidden className="shrink-0 text-(--ui-text-tertiary)" name="reply" size="0.75rem" />
      <span className="min-w-0 truncate">
        <span className="text-(--ui-text-tertiary)">{copy.replyingTo(author)}: </span>
        <span className="text-(--ui-text-secondary)">{reply.excerpt}</span>
      </span>
    </button>
  )
}

/** The Reply affordance in a user bubble's action tail (desktop hover and touch). */
export const UserReplyActionButton: FC<{ label: string; onReply: () => void; touch: boolean }> = ({
  label,
  onReply,
  touch
}) => (
  <Tip label={label}>
    <button
      aria-label={label}
      className={cn('pointer-events-auto', touch ? 'size-8' : 'size-5', USER_ACTION_ICON_BUTTON_CLASS)}
      onClick={event => {
        event.preventDefault()
        event.stopPropagation()
        onReply()
      }}
      onPointerDown={event => {
        event.preventDefault()
        event.stopPropagation()
      }}
      type="button"
    >
      <Codicon name="reply" size={USER_ACTION_ICON_SIZE} />
    </button>
  </Tip>
)
