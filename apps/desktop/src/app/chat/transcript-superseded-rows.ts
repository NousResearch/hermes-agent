import { transcriptRowIds } from '@/app/session/hooks/use-session-actions/pending-turn-identity'
import { type ChatMessage, isLocalSystemNotice } from '@/lib/chat-messages'

import { heldBy } from './transcript-backfill-overlap'

/** Index of the first window message the page holds from its start, or the window's length. */
function firstRowThePageCovers(previous: ChatMessage[], page: ChatMessage[]): number {
  const first = previous.findIndex(heldBy(page))

  if (first < 0) {
    return previous.length
  }

  const at = page.findIndex(message => heldBy([message])(previous[first]))
  // Only the page's own first row can be cut, and a prompt is a single row.
  const cut = (index: number) => index === 0 && page[0].role !== 'user'

  const sameStart = page[at].messageUid !== undefined && page[at].messageUid === previous[first].messageUid

  if (cut(at) && !sameStart) {
    return first + 1
  }

  // The window can start inside a reply the page has whole. Its rows have no identity in common when
  // a compaction re-saved them, but both copies end right above the same prompt.
  const above = previous.slice(0, first).findLastIndex(message => !isLocalSystemNotice(message))
  const sameReply = previous[first].role === 'user' && page[at - 1]?.role === 'assistant' && !cut(at - 1)

  return sameReply && previous[above]?.role === 'assistant' ? above : first
}

/**
 * The window's rows that the page shows are no longer stored. The page is one unbroken run of the
 * transcript up to its newest row, so from the first message both sides hold, a stored window row the
 * page lacks is gone: a rewind dropped it, or a compaction re-saved it and the page draws the new copy.
 * Ids cannot tell, because a re-saved row's new id is higher than those of the turns drawn after it.
 * The narration a live reply sealed before its tools has no stored id and goes with its reply.
 */
export function supersededRows(previous: ChatMessage[], page: ChatMessage[], pageNewest: number): Set<ChatMessage> {
  const pageRowIds = new Set(page.flatMap(transcriptRowIds))
  const superseded = new Set<ChatMessage>()
  const start = firstRowThePageCovers(previous, page)

  const isSealedNarration = (message: ChatMessage | undefined): message is ChatMessage =>
    message?.role === 'assistant' &&
    Boolean(message.interim) &&
    !message.pending &&
    !message.error &&
    !transcriptRowIds(message).length

  for (let index = start; index < previous.length; index += 1) {
    const message = previous[index]
    const rowIds = transcriptRowIds(message)

    if (!rowIds.length || rowIds.some(rowId => rowId > pageNewest)) {
      continue
    }

    const gone = rowIds.some(rowId => !pageRowIds.has(rowId))

    if (gone) {
      superseded.add(message)
    }

    if (gone || message.persistedTurn?.complete) {
      for (let at = index - 1; at >= start && isSealedNarration(previous[at]); at -= 1) {
        superseded.add(previous[at])
      }
    }
  }

  return superseded
}
