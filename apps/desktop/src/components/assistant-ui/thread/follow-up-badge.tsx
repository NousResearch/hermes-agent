import { useAuiState } from '@assistant-ui/react'

import { useI18n } from '@/i18n'
import type { ChatMessage } from '@/lib/chat-messages'
import { ArrowUpRight, CornerDownRight, Layers3, MessageQuestion } from '@/lib/icons'

const badges = {
  steer: [CornerDownRight, 'text-(--ui-green)'],
  redirect: [ArrowUpRight, 'text-(--ui-orange)'],
  mixed: [ArrowUpRight, 'text-(--ui-orange)'],
  queue: [Layers3, 'text-(--ui-blue)'],
  btw: [MessageQuestion, 'text-(--ui-purple)']
} as const

/** The action is historical. Never infer it from today's session policy or the text. */
export function FollowUpBadge() {
  const mode = useAuiState(s => s.message.metadata.custom?.followUp as ChatMessage['followUp'])
  const applied = useAuiState(s => s.message.metadata.custom?.applied === true)
  const pending = useAuiState(s => !!s.message.metadata.custom?.correctionId && !s.message.metadata.custom.rowId && s.thread.isRunning)
  const copy = useI18n().t.composer.followUp

  if (!mode || !Object.hasOwn(badges, mode)) {
    return null
  }

  const [Icon, tone] = badges[mode]
  const labels = {
    steer: copy.steer,
    redirect: copy.interrupt,
    mixed: `${copy.steer} / ${copy.interrupt}`,
    queue: copy.queue,
    btw: copy.aside
  }
  const status = applied ? copy.applied : pending ? copy.pending : null

  return (
    <div className="mb-1 flex items-center gap-1 text-xs font-medium text-muted-foreground" data-slot="follow-up-badge">
      <Icon aria-hidden className={tone} size={14} />
      {labels[mode]}
      {status && <span role="status">· {status}</span>}
    </div>
  )
}
