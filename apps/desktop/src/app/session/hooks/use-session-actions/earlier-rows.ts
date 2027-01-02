import type { ChatMessage } from '@/lib/chat-messages'

import { transcriptRowIds } from './pending-turn-identity'

/**
 * `page` with the rows on screen above its first row in front of it. A refreshed page holds only the
 * newest rows; when it opens on a row the baseline already showed further down, the rows above that one
 * are earlier history the page does not reach, not rows it dropped.
 */
export function withEarlierRows(page: ChatMessage[], baseline: ChatMessage[], current: ChatMessage[]): ChatMessage[] {
  const first = page[0]?.id
  const start = first === undefined ? -1 : baseline.findIndex(message => message.id === first)

  if (start <= 0) {
    return page
  }

  const above = new Set(baseline.slice(0, start).map(message => message.id))
  const ids = new Set(page.map(message => message.id))
  const rows = new Set(page.flatMap(transcriptRowIds))

  const earlier = current.filter(
    message => above.has(message.id) && !ids.has(message.id) && !transcriptRowIds(message).some(id => rows.has(id))
  )

  return earlier.length ? [...earlier, ...page] : page
}
