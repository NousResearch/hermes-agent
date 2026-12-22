/**
 * A refreshed page that holds a whole turn the window drew live supersedes the
 * window's copy of that turn, decided by the turn's completion receipt.
 *
 * The stored-id merge (transcript-backfill `mergeOverlappingTail`) pairs rows
 * by stored id. A live turn reaches it with stored ids on only some of its rows:
 * a stopped turn binds none, a steered turn's receipt is not `complete`, and the
 * narration the stream sealed before each tool never has one. Those rows used
 * to travel as "unstored" rows beside the stored copies the page brings, so the
 * whole turn, prompt included, rendered twice (#139741), or the narration
 * re-rendered under the final answer once the duplicate final collapsed
 * (#141771).
 *
 * `message.complete.persisted_turn` names every stored row of the turn
 * (`row_ids`) and the turn's own prompt (`submission_id`, `user_row_id(s)`).
 * The page is one contiguous run of the newest stored rows, so a page that
 * holds the turn's first row and reaches its last row holds the whole turn.
 * The window's rows from that prompt to the receipt bubble are then the live
 * copy of rows the page carries, and only the page's copy is kept. A local
 * notice drawn between them (see `isLocalSystemNotice`) is no row of the turn
 * and is never dropped.
 */

import type { PersistedTurn } from '@hermes/shared'

import { isRowId, isTurnUserBubble, receiptUserRowIds } from '@/app/session/hooks/use-message-stream/receipt-user-rows'
import { transcriptRowIds } from '@/app/session/hooks/use-session-actions/pending-turn-identity'
import { type ChatMessage, chatMessageText, isLocalSystemNotice } from '@/lib/chat-messages'

/** Index of the turn's prompt in the window, by the receipt's own identity. */
function receiptPromptIndex(window: ChatMessage[], receipt: PersistedTurn, before: number): number {
  const submission = typeof receipt.submission_id === 'string' && receipt.submission_id ? receipt.submission_id : ''
  const userRows = [receipt.user_row_id, ...(receipt.user_row_ids ?? [])].filter(isRowId)

  for (let index = before; index >= 0; index -= 1) {
    const message = window[index]

    if (message.role !== 'user') {
      continue
    }

    if (
      (submission && message.id === `user-${submission}`) ||
      (message.rowId !== undefined && userRows.includes(message.rowId))
    ) {
      // A steer row of the same turn sits after the prompt: keep walking while
      // an earlier user row still belongs to this receipt.
      const earlier = receiptPromptIndex(window, receipt, index - 1)

      return earlier >= 0 && earlier < index ? earlier : index
    }
  }

  return -1
}

/** First and last stored row of the receipt on `message`, when it names any. */
function receiptBounds(message: ChatMessage): null | { first: number; last: number; receipt: PersistedTurn } {
  const receipt = message.persistedTurn
  const rows = (receipt?.row_ids ?? []).filter(isRowId)

  return receipt && rows.length ? { first: Math.min(...rows), last: Math.max(...rows), receipt } : null
}

/** Window indices of the turn ending at `end`, or none when its identity is incomplete. */
function windowTurnIndices(window: ChatMessage[], end: number, first: number, last: number, receipt: PersistedTurn) {
  const start = receiptPromptIndex(window, receipt, end)

  if (start < 0) {
    return []
  }

  const indices: number[] = []

  for (let index = start; index <= end; index += 1) {
    // A notice this window drew mid-turn (a /btw answer, a fallback switch) is
    // not a row of the turn: the page cannot carry it, so it stays.
    if (isLocalSystemNotice(window[index])) {
      continue
    }

    const ids = transcriptRowIds(window[index])

    // A row that carries a stored id outside the turn is not this turn's copy:
    // the pairing is wrong, so nothing is dropped.
    if (ids.some(id => id < first || id > last)) {
      return []
    }

    indices.push(index)
  }

  return indices
}

/** Stored ids of the reply text rows the page paints (an answer or a stopped partial, never a tool row). */
const pageReplyRows = (page: ChatMessage[]): Set<number> =>
  new Set(
    page.flatMap(message =>
      message.role === 'assistant'
        ? message.parts.flatMap(part =>
            part.type === 'text' && part.sourceRowId !== undefined ? [part.sourceRowId] : []
          )
        : []
    )
  )

/**
 * Whether the page's copy of the turn includes its reply. A receipt that is not `complete` can
 * address only the rows that were stored (agent/persisted_turn_receipt.py): when the final answer
 * failed to store, the turn's last stored row is a tool row and the window's bubble is the only copy
 * of the answer. Proven by a complete receipt, by the page painting the turn's last stored row as
 * reply text, or by a stopped turn (everything it produced before the stop is stored).
 */
function pageHoldsTheReply(message: ChatMessage, last: number, replyRows: Set<number>): boolean {
  return Boolean(message.persistedTurn?.complete || message.interrupted) || replyRows.has(last)
}

/** Window indices of the receipt turn ending at `end` that the page holds whole. */
function receiptTurnIndices(
  window: ChatMessage[],
  end: number,
  pageRows: Set<number>,
  replyRows: Set<number>
): number[] {
  const bounds = receiptBounds(window[end])

  if (
    !bounds ||
    !pageRows.has(bounds.first) ||
    Math.max(...pageRows) < bounds.last ||
    !pageHoldsTheReply(window[end], bounds.last, replyRows)
  ) {
    return []
  }

  return windowTurnIndices(window, end, bounds.first, bounds.last, bounds.receipt)
}

/** The window without the turns the page holds whole, and where their notices go. */
export interface ReceiptTurnDrop {
  window: ChatMessage[]
  /**
   * A local notice drawn inside a dropped turn, by message id, mapped to the
   * stored id of the next dropped row of that turn (a steer prompt, the final
   * answer). The page carries that row, so the notice goes in front of the
   * page's copy and stays inside its own turn. Anchored to the next row the
   * window still holds instead, it slid below a later turn whose prompt only
   * the page carries (a background-process completion turn).
   */
  noticeAnchors: Map<string, number>
}

/**
 * Stored id of the first dropped row after `at`. A steer prompt the window
 * drew before its row was written carries no id yet; when the turn's user
 * bubbles pair one-to-one with the receipt's user rows, it takes its row's id,
 * so the notice stays above the steer instead of sliding to the final answer.
 */
function nextDroppedRowId(
  window: ChatMessage[],
  indices: number[],
  at: number,
  receipt: PersistedTurn
): number | undefined {
  const userIndices = indices.filter(index => isTurnUserBubble(window[index]))
  const userRows = receiptUserRowIds(receipt)
  const paired = userIndices.length === userRows.length

  for (const index of indices) {
    if (index <= at) {
      continue
    }

    const ids = transcriptRowIds(window[index])

    if (ids.length) {
      return ids[0]
    }

    const userRow = paired ? userRows[userIndices.indexOf(index)] : undefined

    if (userRow !== undefined) {
      return userRow
    }
  }

  return undefined
}

/** Drop the window rows whose turn the page holds whole, by the turn's receipt. */
export function dropReceiptTurnsThePageHolds(window: ChatMessage[], page: ChatMessage[]): ReceiptTurnDrop {
  const pageRows = new Set(page.flatMap(transcriptRowIds))
  const noticeAnchors = new Map<string, number>()

  if (!pageRows.size) {
    return { window, noticeAnchors }
  }

  const dropped = settledReplyCopies(window, page)
  const replyRows = pageReplyRows(page)

  window.forEach((message, index) => {
    if (!message.persistedTurn || message.pending) {
      return
    }

    const indices = receiptTurnIndices(window, index, pageRows, replyRows)

    indices.forEach(at => dropped.add(at))

    for (let at = indices[0] ?? index; at < index; at += 1) {
      const anchor = isLocalSystemNotice(window[at])
        ? nextDroppedRowId(window, indices, at, message.persistedTurn)
        : undefined

      if (anchor !== undefined) {
        noticeAnchors.set(window[at].id, anchor)
      }
    }
  })

  return { window: dropped.size ? window.filter((_, index) => !dropped.has(index)) : window, noticeAnchors }
}

const toolCallIds = (messages: ChatMessage[]): Set<string> =>
  new Set(
    messages.flatMap(message =>
      message.parts.flatMap(part => (part.type === 'tool-call' && part.toolCallId ? [part.toolCallId] : []))
    )
  )

/** History folds narrated tool steps and the final answer into a single
 * bubble. Compare the complete run under one known prompt, across folds. */
export function storesLiveReply(rows: ChatMessage[], live: ChatMessage[]): boolean {
  const text = live.map(chatMessageText).join('').trim()
  if (!text || text !== rows.map(chatMessageText).join('').trim()) {
    return false
  }
  const stored = toolCallIds(rows)
  return [...toolCallIds(live)].every(id => stored.has(id))
}

/** Without a completion receipt, use the prompt row as the identity. Retire
 * the whole run only when the page carries its answer and every tool. */
function settledReplyCopies(window: ChatMessage[], page: ChatMessage[]): Set<number> {
  const dropped = new Set<number>()
  const turns = new Map<number, ChatMessage[]>()
  let current: ChatMessage[] | undefined

  for (const row of page) {
    if (row.role === 'assistant') {
      current?.push(row)
    } else {
      current = undefined
      if (row.role === 'user' && row.rowId !== undefined) {
        current = []
        turns.set(row.rowId, current)
      }
    }
  }

  window.forEach((prompt, index) => {
    if (prompt.role !== 'user' || prompt.rowId === undefined) {
      return
    }

    const rows = turns.get(prompt.rowId)
    if (!rows?.length) {
      return
    }

    let end = index + 1
    while (window[end]?.role === 'assistant') {
      end++
    }
    const live = window.slice(index + 1, end)
    if (
      live.at(-1)?.interim ||
      live.some(
        row =>
          row.pending || row.error || row.hidden || row.interrupted || row.persistedTurn || transcriptRowIds(row).length
      )
    ) {
      return
    }

    if (storesLiveReply(rows, live)) {
      live.forEach((_, offset) => dropped.add(index + 1 + offset))
    }
  })

  return dropped
}

/** Preserve the stream's order and its pre-boundary tools, but prefer a
 * result the page has received since the live card was drawn. */
export function withStoredToolResults(live: ChatMessage, stored: ChatMessage): ChatMessage {
  const completed = new Map(
    stored.parts.flatMap(part =>
      part.type === 'tool-call' && part.toolCallId && part.result !== undefined
        ? [[part.toolCallId, part] as const]
        : []
    )
  )

  if (!completed.size) {
    return live
  }

  const parts = live.parts.map(part => {
    if (part.type !== 'tool-call' || !part.toolCallId) {
      return part
    }

    const fresh = completed.get(part.toolCallId)

    if (!fresh || (part.result !== undefined && !part.resultTruncated)) {
      return part
    }

    // The first row can be just a result. Its placeholder arguments and
    // inferred status must never replace the call the window actually saw.
    return {
      ...part,
      completedAt: fresh.completedAt ?? part.completedAt,
      isError: part.isError || fresh.isError,
      result: fresh.result,
      storedResultToolName: fresh.storedResultToolName ?? fresh.toolName,
      toolResultMetadata: fresh.toolResultMetadata,
      resultRowId: fresh.resultRowId,
      resultTruncated: fresh.resultTruncated,
      resultBytes: fresh.resultBytes,
      resultChars: fresh.resultChars
    }
  })

  return { ...live, parts }
}

/**
 * A page starting mid-turn can fold the same answer under a different tool row.
 * Keep the complete bubble in the page's slot. Its renderer id also retires an
 * unbound live copy before dropping the next prompt strands it at the tail.
 * A shared answer row proves identity. Without one, require matching tool
 * calls and the same reply, never prose alone.
 */
export function restoreBoundaryReply(window: ChatMessage[], page: ChatMessage[]): ChatMessage[] {
  const head = page[0]

  if (head?.role !== 'assistant') {
    return page
  }

  const calls = toolCallIds([head])
  const reply = chatMessageText(head).trim()
  const targets = pageReplyRows([head])

  // Providers can reuse the same call id in every turn. Without a shared
  // reply row, only the bubble just before the same next prompt can match.
  const next = page.find(row => row.role === 'user')?.rowId
  const boundary = next === undefined ? -1 : window.findIndex(row => row.role === 'user' && row.rowId === next)
  const whole = window.findLast((message, index) => {
    if (message.role !== 'assistant' || message.pending || message.interim || message.error) {
      return false
    }

    const held = toolCallIds([message])

    if (!held.size || ![...calls].every(call => held.has(call))) {
      return false
    }

    // A tool-only fold before the page's first prompt has no stored id.
    if (!reply) {
      return head.rowId === undefined && calls.size > 0 && index === boundary - 1
    }

    if (chatMessageText(message).trim() !== reply) {
      return false
    }

    const rows = transcriptRowIds(message)

    return rows.length
      ? rows.some(id => targets.has(id))
      : calls.size > 0 && (index === boundary - 1 || message.persistedTurn?.row_ids.some(id => targets.has(id)))
  })

  if (!whole) {
    return page
  }

  if (!reply) {
    return [withStoredToolResults(whole, head), ...page.slice(1)]
  }

  if (whole.rowId !== undefined && whole.rowId === head.rowId && toolCallIds([whole]).size === calls.size) {
    return page
  }

  // A receipt can be incomplete or absent. Give an unbound reply its actual
  // stored text row, never the last tool result in an incomplete receipt.
  const rowId = whole.rowId ?? [...targets].at(-1)
  const restored = withStoredToolResults(whole, head)

  return [{ ...restored, ...head, id: whole.id, rowId, parts: restored.parts }, ...page.slice(1)]
}

/** The window and page with the page's partial copies of boundary-cut turns swapped for the live rows. */
export interface BoundaryCutSwap {
  window: ChatMessage[]
  page: ChatMessage[]
}

/**
 * The page's copy of the receipt bubble, kept as the turn's receipt bubble: it
 * keeps the receipt, so the next refresh recognises the same turn again, and
 * the tool cards the live bubble drew in front of the reply (the last step's
 * tool, which the dropped partial copy carried), which a text-only reply row
 * cannot express.
 */
function asReceiptBubble(row: ChatMessage, live: ChatMessage, receipt: PersistedTurn): ChatMessage {
  const stored = toolCallIds([row])
  const tools = live.parts.filter(part => part.type === 'tool-call' && part.toolCallId && !stored.has(part.toolCallId))

  return { ...row, persistedTurn: row.persistedTurn ?? receipt, parts: [...tools, ...row.parts] }
}

/**
 * A turn longer than one page settles with the newest page starting inside it:
 * the page holds the turn's later narration and tool rows (folded under the
 * page's first row), a turn user row the window never drew (the iteration-limit
 * notice) and the reply, but not the prompt. The window drew the whole turn
 * live, and its narration bubbles carry no stored ids, so the stored-id merge
 * kept every live bubble AND the page's partial copy: the turn's later steps
 * drew twice, and the extra copy pushed the prompt out of the render window.
 *
 * When the window holds the receipt turn from its prompt and the page starts
 * after the turn's first row, the window's unbound live bubbles are the whole
 * run. A page assistant row inside the receipt with unbound steps, no bound
 * rows except the final reply and every tool call present in the window is that
 * run's partial copy: it goes, and the live bubbles take its place in the page,
 * so the page's own rows after it (the notice, the reply) keep their stored
 * order. A standalone reply keeps the page's copy (see `asReceiptBubble`);
 * a folded reply moves with the live steps instead.
 */
export function swapPageRowsCutByTheBoundaryForLiveCopy(window: ChatMessage[], page: ChatMessage[]): BoundaryCutSwap {
  const pageRows = page.flatMap(transcriptRowIds)

  if (!pageRows.length) {
    return { window, page }
  }

  const pageFirst = Math.min(...pageRows)
  let swapped = { window, page }

  window.forEach((message, end) => {
    const bounds = message.persistedTurn && !message.pending ? receiptBounds(message) : null

    if (!bounds || bounds.first >= pageFirst || bounds.last < pageFirst) {
      return
    }

    const turn = windowTurnIndices(window, end, bounds.first, bounds.last, bounds.receipt).map(index => window[index])
    const isLive = (row: ChatMessage) => row.role === 'assistant' && !transcriptRowIds(row).length
    const bound = new Set(turn.flatMap(transcriptRowIds))
    const turnTools = toolCallIds(turn)

    // Without a notice the page folds the final answer into the last tool
    // run. Only that answer may already be bound, never a standalone reply.
    const final = message.rowId === bounds.receipt.final_assistant_row_id ? message.rowId : undefined
    const partial = (row: ChatMessage) => {
      const rows = transcriptRowIds(row)

      return (
        row.role === 'assistant' &&
        rows.some(id => !bound.has(id)) &&
        rows.every(id => id >= bounds.first && id <= bounds.last && (id === final || !bound.has(id))) &&
        [...toolCallIds([row])].every(id => turnTools.has(id))
      )
    }

    if (!turn.some(isLive) || !swapped.page.some(partial)) {
      return
    }

    // The stored-id merge already carries each run of unbound bubbles with
    // the bound steer that follows it, even when that steer predates the page.
    // Only the run after the last steer needs a slot in the refreshed page.
    const lastUser = turn.findLastIndex(row => row.role === 'user' && row.rowId !== undefined)
    const userId = turn[lastUser]?.rowId ?? bounds.first
    const trailing = turn.slice(lastUser + 1).filter(isLive)
    const moved = new Set<ChatMessage>()

    const rest = swapped.page.flatMap(row => {
      if (partial(row)) {
        if (transcriptRowIds(row).every(id => id < userId)) {
          return []
        }

        const replacement = moved.size ? [] : trailing
        replacement.forEach(bubble => moved.add(bubble))

        if (final !== undefined && transcriptRowIds(row).includes(final)) {
          moved.add(message)
          return [...replacement, message]
        }

        return replacement
      }

      return [
        row.rowId !== undefined && row.rowId === message.rowId ? asReceiptBubble(row, message, bounds.receipt) : row
      ]
    })

    swapped = { window: swapped.window.filter(row => !moved.has(row)), page: rest }
  })

  return swapped
}

/**
 * A turn stopped during its tool run ends on stored rows no page paints: the
 * tool result folds into its call and the empty closing assistant row is
 * skipped. A page that holds the turn therefore never reaches its last row,
 * the window's live copy was never dropped, and the page's copy of the
 * narration and tool drew beside it. When the page holds the stopped turn's
 * first row but not its last, the window's live copy (its receipt bound by the
 * interrupted completion, carrying the "Response stopped" mark) is the whole
 * turn, and the page's rows inside the receipt are the partial copy that goes.
 */
export function dropPageRowsOfStoppedTurns(window: ChatMessage[], page: ChatMessage[]): ChatMessage[] {
  const pageRows = new Set(page.flatMap(transcriptRowIds))

  if (!pageRows.size) {
    return page
  }

  const pageLast = Math.max(...pageRows)
  const liveRows = new Set<number>()

  window.forEach((message, index) => {
    const bounds = message.interrupted && !message.pending ? receiptBounds(message) : null

    if (
      bounds &&
      pageRows.has(bounds.first) &&
      pageLast < bounds.last &&
      windowTurnIndices(window, index, bounds.first, bounds.last, bounds.receipt).length
    ) {
      bounds.receipt.row_ids.filter(isRowId).forEach(id => liveRows.add(id))
    }
  })

  const partial = (message: ChatMessage) => {
    const rows = transcriptRowIds(message)

    return rows.length > 0 && rows.every(id => liveRows.has(id))
  }

  return liveRows.size && page.some(partial) ? page.filter(message => !partial(message)) : page
}

/**
 * The newest page can start inside an older tool turn. History folds that turn
 * under its first stored row, so the page's fold carries only the rows from
 * the page boundary on, under a different first row than the window's fold of
 * the same turn. Paired by first row, both folds rendered and the turn's later
 * narration and answer appeared again under the whole turn (#141771). A page
 * fold whose stored rows the window's fold all carries, while the window's
 * fold also carries rows older than the page, is that turn cut by the page
 * boundary: the window's whole fold stays and the page's partial copy goes.
 *
 * A fold records only its first row and its text rows, not the tool-call rows
 * between them. A page that opens on one of those tool-call rows names it as
 * its first row, and no window message lists it. A row inside the window
 * fold's span that no window message claims is one that fold absorbed, when
 * the page fold is the same role and shares one of the fold's listed rows.
 */
export function dropPageFoldsCutByTheBoundary(window: ChatMessage[], page: ChatMessage[]): ChatMessage[] {
  const pageRows = page.flatMap(transcriptRowIds)

  if (!pageRows.length) {
    return page
  }

  const pageFirst = Math.min(...pageRows)
  const windowRows = new Set(window.flatMap(transcriptRowIds))

  const wholeFolds = window
    .map(message => ({ role: message.role, rows: transcriptRowIds(message) }))
    .filter(({ rows }) => rows.some(id => id < pageFirst))
    .map(({ role, rows }) => ({ first: Math.min(...rows), last: Math.max(...rows), role, rows: new Set(rows) }))

  const carries = (whole: (typeof wholeFolds)[number], message: ChatMessage, rows: number[]) => {
    if (rows.every(id => whole.rows.has(id))) {
      return true
    }

    const absorbed = (id: number) => id > whole.first && id < whole.last && !windowRows.has(id)

    return (
      message.role === whole.role &&
      rows.some(id => whole.rows.has(id)) &&
      rows.every(id => whole.rows.has(id) || absorbed(id))
    )
  }

  const cut = (message: ChatMessage) => {
    const rows = transcriptRowIds(message)

    return rows.length > 0 && wholeFolds.some(whole => carries(whole, message, rows))
  }

  return page.some(cut) ? page.filter(message => !cut(message)) : page
}
