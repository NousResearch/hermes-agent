import { Codicon } from '@/components/ui/codicon'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import type { Translations } from '@/i18n/types'
import { useStoreSelector } from '@/lib/use-session-slice'
import { $replyTargets, clearReplyTarget, type ReplyTarget } from '@/store/reply-target'

import { ReplyComments } from './reply-comments'

type ThreadCopy = Translations['assistant']['thread']

/** What this message replies to: the comments on selected passages, and the pending quote. */
export function ComposerReplyBar({ onSend, sessionKey }: { onSend: () => void; sessionKey: null | string | undefined }) {
  return (
    <>
      <ReplyComments onSend={onSend} sessionKey={sessionKey} />
      <PendingReply sessionKey={sessionKey} />
    </>
  )
}

/** The compact quote above the composer: "Replying to <author>: <excerpt>", with an explicit
 *  dismiss button. Escape is handled by the chat's own cancel owner (useComposerEscCancel), which
 *  drops this quote before halting the turn and yields to any sheet/page opened above the chat.
 *  Scoped by the composer's durable chat key, so a pending reply never follows a tab/session switch. */
function PendingReply({ sessionKey }: { sessionKey: null | string | undefined }) {
  const copy = useI18n().t.assistant.thread
  const reply = useStoreSelector($replyTargets, targets => (sessionKey ? targets[sessionKey] : undefined))

  return reply && sessionKey ? <ReplyBarBody copy={copy} reply={reply} sessionKey={sessionKey} /> : null
}

function ReplyBarBody({
  copy,
  reply,
  sessionKey
}: {
  copy: ThreadCopy
  reply: ReplyTarget
  sessionKey: string
}) {
  const author = reply.author === 'user' ? copy.replyTargetUser : copy.replyTargetAgent

  return (
    <div
      className="mx-1 mb-1 flex min-w-0 items-center gap-2 rounded-lg border border-(--ui-stroke-tertiary) bg-(--ui-bg-elevated) px-2.5 py-1.5 text-[length:var(--conversation-caption-font-size)] leading-5"
      data-slot="composer-reply-bar"
    >
      <Codicon aria-hidden className="shrink-0 text-(--ui-text-tertiary)" name="reply" size="0.75rem" />
      <span className="min-w-0 flex-1 truncate text-left">
        <span className="text-(--ui-text-tertiary)">{copy.replyingTo(author)}: </span>
        <span className="text-(--ui-text-secondary)">{reply.excerpt}</span>
      </span>
      <Tip label={copy.cancelReply}>
        <button
          aria-label={copy.cancelReply}
          className="grid size-5 shrink-0 place-items-center rounded-md bg-transparent text-(--ui-text-tertiary) transition-colors hover:bg-(--ui-control-hover-background) hover:text-foreground"
          onClick={() => clearReplyTarget(sessionKey)}
          type="button"
        >
          <Codicon name="close" size="0.75rem" />
        </button>
      </Tip>
    </div>
  )
}
