import type { ChatMessage } from '@/lib/chat-messages'

/** Each stored row a list draws: its row id and the uid that outlives it. */
function storedRows(messages: ChatMessage[]): { rowId: number; uid: string }[] {
  return messages.flatMap(message => [
    ...(message.rowId !== undefined && message.messageUid ? [{ rowId: message.rowId, uid: message.messageUid }] : []),
    ...message.parts.flatMap(part =>
      part.type === 'text' && part.sourceRowId !== undefined && part.sourceMessageUid
        ? [{ rowId: part.sourceRowId, uid: part.sourceMessageUid }]
        : []
    )
  ])
}

/**
 * `previous` with the row ids `page` stores its messages under now. A compaction saves the messages it
 * keeps again as new rows under the same uid, so a window drawn before it holds ids nothing stores any
 * more, and a merge by row id would draw both copies. An id the page still holds is left alone.
 */
export function withCurrentRowIds(previous: ChatMessage[], page: ChatMessage[]): ChatMessage[] {
  const rows = storedRows(page)
  const held = new Set(rows.map(row => row.rowId))
  const byUid = new Map(rows.map(row => [row.uid, row.rowId]))
  const moved = new Map<number, number>()

  for (const { rowId, uid } of storedRows(previous)) {
    const current = byUid.get(uid)

    if (current !== undefined && !held.has(rowId)) {
      moved.set(rowId, current)
    }
  }

  if (!moved.size) {
    return previous
  }

  const now = (rowId: number | undefined) => (rowId === undefined ? undefined : moved.get(rowId))

  return previous.map(message => {
    const rowId = now(message.rowId)
    const carried = message.parts.some(part => part.type === 'text' && now(part.sourceRowId) !== undefined)

    if (rowId === undefined && !carried) {
      return message
    }

    return {
      ...message,
      ...(rowId !== undefined && { rowId }),
      ...(carried && {
        parts: message.parts.map(part => {
          const sourceRowId = part.type === 'text' ? now(part.sourceRowId) : undefined

          return sourceRowId === undefined ? part : { ...part, sourceRowId }
        })
      })
    }
  })
}

/** What identifies a line or tool call of a reply; undefined for the parts a reader can do without. */
function contentKey(part: ChatMessage['parts'][number]): string | undefined {
  if (part.type === 'tool-call') {
    return `tool ${part.toolCallId}`
  }

  return part.type === 'text' ? `text ${part.sourceRowId ?? part.text}` : undefined
}

/**
 * `page` with its opening reply joined to the part of that reply the window holds. A page can open inside
 * a long turn the window already holds up to an earlier row: both copies share rows, neither carries the
 * other, and the merge would draw the shared ones twice. The window's part runs to the first shared row
 * and the page's copy continues from there, unless that would leave out a line or tool call of either.
 */
export function withOpeningReplyJoined(page: ChatMessage[], window: ChatMessage[]): ChatMessage[] {
  const at = page.findIndex(message => message.rowId !== undefined)
  const opening = page[at]

  if (opening?.role !== 'assistant') {
    return page
  }

  const textRow = (part: ChatMessage['parts'][number]) => (part.type === 'text' ? part.sourceRowId : undefined)
  const rows = opening.parts.map(textRow)

  for (const held of window) {
    const heldRows = held.parts.map(textRow)
    const from = rows.findIndex(row => row !== undefined && heldRows.includes(row))

    if (held.role !== 'assistant' || held.pending || held.rowId === undefined || from < 0) {
      continue
    }

    const startsEarlier = held.rowId < opening.rowId!
    const goesFurther = rows.some(row => row !== undefined && !heldRows.includes(row) && row > held.rowId!)

    if (!startsEarlier || !goesFurther) {
      return page
    }

    const { id, rowId, messageUid } = held
    const parts = [...held.parts.slice(0, heldRows.indexOf(rows[from])), ...opening.parts.slice(from)]

    const kept = new Set([undefined, ...parts.map(contentKey)])

    if (![...held.parts, ...opening.parts].every(part => kept.has(contentKey(part)))) {
      return page
    }

    return page.map((message, index) => (index === at ? { ...opening, id, rowId, messageUid, parts } : message))
  }

  return page
}
