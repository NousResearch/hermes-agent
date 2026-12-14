import { useEffect } from 'react'

import { Codicon } from '@/components/ui/codicon'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import type { Translations } from '@/i18n/types'
import { ESCAPE_PRIORITY, isTopEscapeLayer, pushEscapeLayer } from '@/lib/escape-layers'
import { useStoreSelector } from '@/lib/use-session-slice'
import { $replyTargets, clearReplyTarget, type ReplyTarget } from '@/store/reply-target'

import { getActiveComposer } from './focus'
import { useComposerScope } from './scope'

type ThreadCopy = Translations['assistant']['thread']

/** The compact quote above the composer: "Replying to <author>: <one line>",
 *  with an explicit cancel. Scoped by the composer's durable chat key, so a
 *  pending reply never follows a tab/session switch. */
export function ComposerReplyBar({ sessionKey }: { sessionKey: null | string | undefined }) {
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
  const scope = useComposerScope()
  // A reply bar lives in ONE composer; Esc cancels it before the running turn
  // underneath (the editor's own keydown handles the focused case). In a split
  // layout only the ACTIVE composer's bar may consume the key.
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (
        event.key !== 'Escape' ||
        event.defaultPrevented ||
        !isTopEscapeLayer(ESCAPE_PRIORITY.replyBar) ||
        getActiveComposer('focus') !== scope.target
      ) {
        return
      }

      event.preventDefault()
      clearReplyTarget(sessionKey)
    }

    window.addEventListener('keydown', onKeyDown)
    const release = pushEscapeLayer(ESCAPE_PRIORITY.replyBar)

    return () => {
      window.removeEventListener('keydown', onKeyDown)
      release()
    }
  }, [scope.target, sessionKey])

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
