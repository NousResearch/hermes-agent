import { Box, Text } from '@hermes/ink'

import type { QueueBlocker } from '../hooks/useQueue.js'
import { useT } from '../i18n/useT.js'
import { queueRetryShortcut } from '../lib/platform.js'
import { compactPreview } from '../lib/text.js'
import type { Theme } from '../theme.js'

export const QUEUE_WINDOW = 3

export function getQueueWindow(queueLen: number, queueEditIdx: number | null) {
  const start =
    queueEditIdx === null ? 0 : Math.max(0, Math.min(queueEditIdx - 1, Math.max(0, queueLen - QUEUE_WINDOW)))

  const end = Math.min(queueLen, start + QUEUE_WINDOW)

  return { end, showLead: start > 0, showTail: end < queueLen, start }
}

export function QueuedMessages({ blocker, cols, queueEditIdx, queued, t }: QueuedMessagesProps) {
  const { canonical, chatBits: { queued: T } } = useT()

  if (!queued.length) {
    return null
  }

  const q = getQueueWindow(queued.length, queueEditIdx)

  return (
    <Box flexDirection="column" marginTop={1}>
      <Text color={t.color.muted} dimColor>
        {`${T.header(queued.length)}${queueEditIdx !== null ? T.editing(queueEditIdx + 1) : ''}`}
      </Text>

      {blocker && (
        <Text color={t.color.warn}>
          {blocker === 'retryable' ? canonical.queue.blockedRetry(queueRetryShortcut) : canonical.queue.blockedDiscard}
        </Text>
      )}

      {q.showLead && (
        <Text color={t.color.muted} dimColor>
          {' '}
          …
        </Text>
      )}

      {queued.slice(q.start, q.end).map((item, i) => {
        const idx = q.start + i
        const active = queueEditIdx === idx

        return (
          <Text color={active ? t.color.accent : t.color.muted} dimColor key={`${idx}-${item.slice(0, 16)}`}>
            {active ? '▸' : ' '} {idx + 1}. {compactPreview(item, Math.max(16, cols - 10))}
          </Text>
        )
      })}

      {q.showTail && (
        <Text color={t.color.muted} dimColor>
          {'  '}
          {T.more(queued.length - q.end)}
        </Text>
      )}
    </Box>
  )
}

interface QueuedMessagesProps {
  blocker: QueueBlocker | null
  cols: number
  queueEditIdx: number | null
  queued: string[]
  t: Theme
}
