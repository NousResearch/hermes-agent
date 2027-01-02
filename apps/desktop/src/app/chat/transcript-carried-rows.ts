import type { PersistedTurn } from '@hermes/shared'

import { transcriptRowIds } from '@/app/session/hooks/use-session-actions/pending-turn-identity'
import { holdsToolResult } from '@/app/session/hooks/use-session-actions/replaced-reply'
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

/** The row ids stored under each uid, in reading order. */
function rowIdsByUid(rows: { rowId: number; uid: string }[]): Map<string, number[]> {
  const byUid = new Map<string, number[]>()

  for (const { rowId, uid } of rows) {
    const ids = byUid.get(uid) ?? []

    if (!ids.includes(rowId)) {
      byUid.set(uid, [...ids, rowId])
    }
  }

  return byUid
}

/** `receipt` with its row ids as they are now; a missing or null field stays as it is. */
function movedReceipt(receipt: PersistedTurn, moved: Map<number, number>): PersistedTurn {
  const now = (id: number) => moved.get(id) ?? id
  const { final_assistant_row_id: final, user_row_id: user, user_row_ids: users } = receipt

  return {
    ...receipt,
    row_ids: receipt.row_ids.map(now),
    ...(user != null && { user_row_id: now(user) }),
    ...(users && { user_row_ids: users.map(now) }),
    ...(final != null && { final_assistant_row_id: now(final) })
  }
}

/**
 * `previous` with the row ids `page` stores its messages under now. A compaction saves the messages it
 * keeps again as new rows under the same uid, so a window drawn before it holds ids nothing stores any
 * more, and a merge by row id would draw both copies. An id the page still holds is left alone. A receipt
 * names the same rows, so its ids move along, also on a live bubble that has no uid of its own. A row below
 * a moved one, and past the last the page holds under its old id, was saved again or dropped with it: it goes.
 * An older version of a regenerated answer stays with its newest: storage keeps no other, so no page holds it.
 */
export function withCurrentRowIds(previous: ChatMessage[], page: ChatMessage[]): ChatMessage[] {
  const rows = storedRows(page)
  const held = new Set(rows.map(row => row.rowId))
  const current = rowIdsByUid(rows)
  const moved = new Map<number, number>()

  // Damaged history can show several rows under one uid. With one of them off the page none can be told apart.
  for (const [uid, ids] of rowIdsByUid(storedRows(previous).filter(row => !held.has(row.rowId)))) {
    const now = current.get(uid)

    if (now?.length === ids.length) {
      ids.forEach((id, index) => moved.set(id, now[index]))
    }
  }

  if (!moved.size) {
    return previous
  }

  const now = (rowId: number | undefined) => (rowId === undefined ? undefined : moved.get(rowId))
  const pageRows = new Set(page.flatMap(transcriptRowIds))
  const pageNewest = Math.max(...pageRows)
  const newestKept = Math.max(...previous.flatMap(transcriptRowIds).filter(id => pageRows.has(id)))

  const firstMoved = previous.findIndex(message => transcriptRowIds(message).some(id => moved.has(id)))
  const newestVersion = new Map(previous.map(message => [message.branchGroupId, message]))
  let gone = false

  const kept = previous.toReversed().filter((message, fromEnd) => {
    const ids = transcriptRowIds(message)

    if (message.branchGroupId && newestVersion.get(message.branchGroupId) !== message) {
      return !gone
    }

    // The narration a live turn drew has no row of its own: it goes with its answer.
    if (ids.length || message.role !== 'assistant' || message.pending) {
      gone =
        previous.length - 1 - fromEnd > firstMoved &&
        ids.length > 0 &&
        ids.every(id => !moved.has(id) && id > newestKept && id < pageNewest)
    }

    return !gone
  })

  return kept.reverse().map(message => {
    const rowId = now(message.rowId)
    const carried = message.parts.some(part => part.type === 'text' && now(part.sourceRowId) !== undefined)
    const receipt = message.persistedTurn
    const renamed = receipt && [...receipt.row_ids, receipt.user_row_id].some(id => now(id ?? undefined) !== undefined)

    if (rowId === undefined && !carried && !renamed) {
      return message
    }

    return {
      ...message,
      ...(rowId !== undefined && { rowId }),
      ...(renamed && { persistedTurn: movedReceipt(receipt, moved) }),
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

/** How many of `reply`'s stored rows `held` covers too. The parts of one row share its timestamp. */
function sharedRowCount(reply: ChatMessage, held: ChatMessage): number {
  const own = new Map(held.parts.map(part => [contentKey(part), part]))
  const rows = new Set<number | string | undefined>()

  for (const part of reply.parts) {
    const key = contentKey(part)
    const copy = key === undefined ? undefined : own.get(key)

    if (copy && !(part.type === 'tool-call' && part.unpairedStoredToolResult)) {
      rows.add(part.timestamp)
    }

    if (part.type === 'tool-call' && copy?.type === 'tool-call' && part.storedResultRowId && copy.storedResultRowId) {
      rows.add(`result ${part.toolCallId}`)
    }
  }

  return rows.size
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

    // The joined reply starts where the window's does, so it also starts a turn of its own when that did.
    const { afterHiddenPrompt, afterSummary, id, rowId, messageUid } = held

    // A refresh can bring a call without its result, or a preview of one the window holds in full.
    const fuller = (part: ChatMessage['parts'][number]) =>
      part.type !== 'tool-call'
        ? part
        : (held.parts.find(
            own => own.type === 'tool-call' && own.toolCallId === part.toolCallId && !holdsToolResult(part, own)
          ) ?? part)

    const parts = [...held.parts.slice(0, heldRows.indexOf(rows[from])), ...opening.parts.slice(from).map(fuller)]

    const kept = new Set([undefined, ...parts.map(contentKey)])

    if (![...held.parts, ...opening.parts].every(part => kept.has(contentKey(part)))) {
      return page
    }

    const serverRowSpan = (held.serverRowSpan ?? 1) + (opening.serverRowSpan ?? 1) - sharedRowCount(opening, held)
    const joined = { ...opening, id, rowId, messageUid, afterHiddenPrompt, afterSummary, parts, serverRowSpan }

    return page.map((message, index) => (index === at ? joined : message))
  }

  return page
}
