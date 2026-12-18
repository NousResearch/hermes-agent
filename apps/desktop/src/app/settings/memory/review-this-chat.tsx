import { useStore } from '@nanostores/react'
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import type { MemoryLayersTranslations } from '@/i18n/types_memory_layers'
import { $chatReviews, type ChatReview, markChatReviewNotStarted, markChatReviewPending } from '@/store/chat-review'
import { activeGatewayConnectionId, activeGatewayProfileKey, requestGatewayForAgent } from '@/store/gateway'
import { $activeSessionId, $selectedStoredSessionId, $sessions } from '@/store/session'

import { ListRow, Pill } from '../primitives'
import { SettingsCard } from '../settings-card'

type Copy = MemoryLayersTranslations['reviewChat']

const TONE: Record<ChatReview['state'], 'destructive' | 'success' | 'warn' | undefined> = {
  failed: 'destructive',
  not_started: 'warn',
  pending: undefined,
  saved: 'success',
  staged: 'warn',
  stopped: 'warn',
  unchanged: undefined
}

/** The outcome line: no changes, a failure and changes waiting for approval never share wording. */
export function chatReviewOutcome(c: Copy, review: ChatReview): string {
  switch (review.state) {
    case 'pending':
      return c.pendingDesc
    case 'not_started':
      return review.note || c.notStartedDesc
    case 'failed':
      return c.failedDesc(review.error || c.unknownError)
    case 'stopped':
      return c.stoppedDesc
    case 'unchanged':
      return c.unchangedDesc
    case 'saved':
      return c.savedDesc(review.saved ?? 0)
    case 'staged':
      return [review.saved ? c.savedDesc(review.saved) : '', c.stagedDesc(review.staged ?? 0)].filter(Boolean).join(' ')
  }
}

function replyText(result: unknown): string {
  if (result && typeof result === 'object' && 'output' in result) {
    return String((result as { output?: unknown }).output ?? '').trim()
  }

  return typeof result === 'string' ? result.trim() : ''
}

/** Settings › Memory & Context › Persistent memory: review the open chat (`/refine`) and show what
 *  that one review covered and how it ended. It never reads or rebuilds any other chat. */
export function ReviewThisChat() {
  const { t } = useI18n()
  const c = t.settings.memoryLayers.reviewChat
  const sessionId = useStore($activeSessionId)
  const storedId = useStore($selectedStoredSessionId)
  const sessions = useStore($sessions)
  const reviews = useStore($chatReviews)
  const [sending, setSending] = useState(false)
  const row = sessions.find(session => session.id === storedId)
  const title = (row?.title || row?.preview || '').trim() || c.untitled
  const review = sessionId ? reviews[sessionId] : undefined
  const busy = sending || review?.state === 'pending'

  const start = async () => {
    if (!sessionId) {
      return
    }

    setSending(true)
    markChatReviewPending(sessionId, title)

    try {
      const result = await requestGatewayForAgent<unknown>(
        activeGatewayConnectionId(),
        activeGatewayProfileKey(),
        'slash.exec',
        { command: 'refine', session_id: sessionId }
      )

      const reply = replyText(result)

      // The started reply opens with the review glyph; anything else ("Nothing to refine yet",
      // "failed to start") means no review is running and no report will follow.
      if (!reply.startsWith('⚗') && $chatReviews.get()[sessionId]?.state === 'pending') {
        markChatReviewNotStarted(sessionId, reply)
      }
    } catch (error) {
      markChatReviewNotStarted(sessionId, error instanceof Error ? error.message : String(error))
    } finally {
      setSending(false)
    }
  }

  return (
    <SettingsCard classicClassName="grid gap-1" data-testid="review-this-chat">
      <ListRow
        action={
          <Button
            disabled={!sessionId || busy}
            onClick={() => void start()}
            size="xs"
            type="button"
            variant="textStrong"
          >
            {busy ? c.running : c.action}
          </Button>
        }
        description={sessionId ? c.scopeDesc(review?.title || title) : c.noChatDesc}
        title={c.title}
      />
      {review ? (
        <ListRow
          action={<Pill tone={TONE[review.state]}>{c.state[review.state]}</Pill>}
          description={chatReviewOutcome(c, review)}
          title={review.messages ? c.readMessages(review.messages) : c.lastReview}
        />
      ) : null}
    </SettingsCard>
  )
}
