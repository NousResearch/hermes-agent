/**
 * Overlap walker for a refreshed transcript tail: read older pages until one
 * shares a durable row with the displayed window, so
 * `graftRefreshedTailOntoBackfill` can retain the live prefix. Extracted from
 * transcript-backfill.ts to keep that module focused.
 */
import { transcriptRowIds } from '@/app/session/hooks/use-session-actions/pending-turn-identity'
import { type ChatMessage, heldSubmissionIds, isLocalSystemNotice } from '@/lib/chat-messages'

/** The set of durable row ids a window holds. */
export function durableRowIds(messages: ChatMessage[]): Set<number> {
  return new Set(messages.flatMap(message => (message.rowId === undefined ? [] : [message.rowId])))
}

/** Every send a prompt stands for: the ones its stored row names, or the one its live copy is named after. */
const sendsOf = (message: ChatMessage): string[] =>
  message.role !== 'user'
    ? []
    : message.id.startsWith('user-')
      ? [message.id.slice('user-'.length), ...heldSubmissionIds(message)]
      : heldSubmissionIds(message)

/**
 * Whether a page holds a message, under the same row id or as the copy a compaction re-saved under a
 * newer one. The copy keeps its `message_uid`; a prompt drawn live has no uid, but its send names it.
 */
export function heldBy(page: ChatMessage[]): (message: ChatMessage) => boolean {
  const rowIds = new Set(page.flatMap(transcriptRowIds))
  const uids = new Set(page.flatMap(message => message.messageUid ?? []))
  const sends = new Set(page.flatMap(sendsOf))

  return message =>
    transcriptRowIds(message).some(id => rowIds.has(id)) ||
    (message.messageUid !== undefined && uids.has(message.messageUid)) ||
    sendsOf(message).some(send => sends.has(send))
}

type ToolCallPart = Extract<ChatMessage['parts'][number], { type: 'tool-call' }>

/** The held turn's tool calls still waiting for a result, by call id. */
function openToolCalls(existing: ChatMessage[]): Map<string, [number, number]> {
  const open = new Map<string, [number, number]>()

  for (let index = existing.length - 1; index >= 0 && existing[index].role !== 'user'; index--) {
    existing[index].parts.forEach((part, partIndex) => {
      if (
        part.type === 'tool-call' &&
        part.toolCallId &&
        !Object.hasOwn(part, 'result') &&
        !open.has(part.toolCallId)
      ) {
        open.set(part.toolCallId, [index, partIndex])
      }
    })
  }

  return open
}

/**
 * A page limit can fall between a tool call and its result. Each page is
 * hydrated on its own, so the newer page opens with that result as an unpaired
 * stored part, and the render-time tool fold drops it as a repeat of the call's
 * id. Hand each such result to the call in the held turn that still waits for
 * it, the way hydrating both rows on one page would.
 */
export function joinBoundaryToolResults(existing: ChatMessage[], newerPage: ChatMessage[]) {
  const open = openToolCalls(existing)
  const firstPrompt = newerPage.findIndex(message => message.role === 'user')
  const joined = [...existing]
  const page = [...newerPage]
  let changed = false

  for (let index = 0; open.size && index < (firstPrompt < 0 ? page.length : firstPrompt); index++) {
    const parts = page[index].parts.filter(part => {
      const id = part.type === 'tool-call' && part.unpairedStoredToolResult ? part.toolCallId : undefined
      const target = id === undefined ? undefined : open.get(id)

      if (!target || id === undefined || part.type !== 'tool-call') {
        return true
      }

      const [messageIndex, partIndex] = target
      const message = joined[messageIndex]

      const answered: ToolCallPart = {
        ...(message.parts[partIndex] as ToolCallPart),
        completedAt: part.completedAt,
        isError: part.isError,
        result: part.result,
        storedResultToolName: part.toolName,
        toolResultMetadata: part.toolResultMetadata,
        ...(part.resultTruncated
          ? {
              resultRowId: part.resultRowId,
              resultTruncated: true,
              ...(part.resultBytes !== undefined ? { resultBytes: part.resultBytes } : {}),
              ...(part.resultChars !== undefined ? { resultChars: part.resultChars } : {})
            }
          : {})
      }

      joined[messageIndex] = {
        ...message,
        parts: message.parts.map((each, at) => (at === partIndex ? answered : each))
      }
      open.delete(id)

      return false
    })

    if (parts.length !== page[index].parts.length) {
      page[index] = { ...page[index], parts }
      changed = true
    }
  }

  return changed
    ? { existing: joined, newerPage: page.filter(message => message.parts.length > 0) }
    : { existing, newerPage }
}

const REFRESH_OVERLAP_PAGE_LIMIT = 4

/** The page would replace a settled live reply, but starts too late to hold every tool call it drew. */
function cutsReplyItReplaces(page: ChatMessage[], previous: ChatMessage[]): boolean {
  const rowIds = new Set(page.flatMap(transcriptRowIds))

  const toolIds = new Set(
    page.flatMap(row => row.parts.flatMap(part => (part.type === 'tool-call' ? [part.toolCallId] : [])))
  )

  return previous.some(
    message =>
      !message.pending &&
      rowIds.has(message.persistedTurn?.final_assistant_row_id ?? -1) &&
      message.parts.some(part => part.type === 'tool-call' && !toolIds.has(part.toolCallId))
  )
}

/**
 * The page starts inside a reply that a compaction re-saved: the reply in front of the page's first
 * prompt is in the window too, but its final row is not in the page. The two copies share no final
 * row to pair them by, so the page has to reach back to that turn's prompt.
 */
function startsInsideResavedReply(page: ChatMessage[], previous: ChatMessage[]): boolean {
  const next = page.findIndex(message => message.role === 'user')

  if (next <= 0) {
    return false
  }

  const at = previous.findIndex(heldBy([page[next]]))
  const reply = previous.slice(0, Math.max(0, at)).findLast(message => !isLocalSystemNotice(message))
  const finalRow = reply?.role === 'assistant' ? transcriptRowIds(reply).at(-1) : undefined

  return finalRow !== undefined && !page.some(message => transcriptRowIds(message).includes(finalRow))
}

const startsTooLate = (page: ChatMessage[], previous: ChatMessage[]): boolean =>
  cutsReplyItReplaces(page, previous) || startsInsideResavedReply(page, previous)

/** The oldest send the window has no stored id for. */
function oldestUnsavedSend(previous: ChatMessage[]): string | undefined {
  return previous.find(message => message.role === 'user' && message.rowId === undefined)?.id
}

/** Whether the page holds the stored copy of `send`. */
function holdsStoredSend(page: ChatMessage[], send: string | undefined): boolean {
  return page.some(message => heldSubmissionIds(message).some(id => `user-${id}` === send))
}

/**
 * A refresh begins at the newest persisted row. A tool-heavy turn can fill
 * that page entirely, putting its first durable row after the rendered
 * transcript. Read a small, bounded number of older pages until one shares a
 * durable row, so graftRefreshedTailOntoBackfill can retain the live prefix.
 * Stored ids only grow, so once a page reaches below the oldest rendered id
 * no older page can overlap. A newer turn can share a row while the page still
 * cuts an older reply it replaces, so keep reading until that reply is whole:
 * the retained history would leave no way to scroll to the missing calls.
 */
export interface OverlapExtendOptions {
  /** Maximum older pages to walk past the newest page (default: `REFRESH_OVERLAP_PAGE_LIMIT`). */
  maxPages?: number
  /** Propagate older-page fetch errors instead of falling back to the newest page alone. */
  propagateError?: boolean
  /** Abort paging early if the caller's resume/refresh became stale. */
  shouldContinue?: () => boolean
}

interface OverlapWalkState {
  olderPages: ChatMessage[][]
  overlap: ChatMessage[] | undefined
  sendOnly: ChatMessage[] | undefined
  shared: boolean
}

function collectOlderPages(state: OverlapWalkState, refreshedTail: ChatMessage[]): ChatMessage[] {
  return state.olderPages.reduce<ChatMessage[]>((held, olderPage) => {
    // Offset paging can refetch rows the walk already holds — or even shift forward
    // past held's end after concurrent inserts. Only rows strictly before the first
    // shared durable row belong ahead of `held`, preserving supplied transcript order
    // (including compaction re-saved prompts) without prepending newer suffix rows.
    const heldRowIds = durableRowIds(held)
    const firstShared = olderPage.findIndex(message => message.rowId !== undefined && heldRowIds.has(message.rowId))
    const prefix = firstShared >= 0 ? olderPage.slice(0, firstShared) : olderPage
    const joined = joinBoundaryToolResults(prefix, held)

    return [...joined.existing, ...joined.newerPage]
  }, refreshedTail)
}

function keepCollectedPage(state: OverlapWalkState, refreshedTail: ChatMessage[]): ChatMessage[] {
  return state.shared && state.olderPages.length > 0 ? collectOlderPages(state, refreshedTail) : refreshedTail
}

function oldestDurableRowId(messages: ChatMessage[]): number | undefined {
  let oldest: number | undefined

  for (const message of messages) {
    if (message.rowId !== undefined && (oldest === undefined || message.rowId < oldest)) {
      oldest = message.rowId
    }
  }

  return oldest
}

function pageHasOnlySeenRows(older: ChatMessage[], seenRowIds: Set<number>): boolean {
  const rowIds = older.flatMap((message) => (message.rowId === undefined ? [] : [message.rowId]))

  return rowIds.length > 0 && !rowIds.some((rowId) => !seenRowIds.has(rowId))
}

function notePageRows(older: ChatMessage[], seenRowIds: Set<number>): void {
  for (const message of older) {
    if (message.rowId !== undefined) {
      seenRowIds.add(message.rowId)
    }
  }
}

function placesSend(page: ChatMessage[], send: string | undefined): boolean {
  return send === undefined || holdsStoredSend(page, send)
}

function passedOlderWindow(state: OverlapWalkState, pageOldest: number | undefined, oldestPrevious: number): boolean {
  return !state.shared && pageOldest !== undefined && pageOldest < oldestPrevious
}

/** Fold one older page into the walk; resolves the window when its overlap is whole. */
function foldOlderPage(
  state: OverlapWalkState,
  page: ChatMessage[],
  context: {
    previous: ChatMessage[]
    refreshedTail: ChatMessage[]
    send: string | undefined
    sharesPrevious: (messages: ChatMessage[]) => boolean
  }
): ChatMessage[] | undefined {
  state.olderPages.push(page)
  state.shared ||= context.sharesPrevious(page)

  const extended = collectOlderPages(state, context.refreshedTail)

  if (holdsStoredSend(page, context.send)) {
    state.sendOnly ??= extended
  }

  if (state.shared && !startsTooLate(extended, context.previous)) {
    state.overlap ??= extended

    if (placesSend(extended, context.send)) {
      return extended
    }
  }

  return undefined
}

function bestCollectedPage(state: OverlapWalkState, refreshedTail: ChatMessage[]): ChatMessage[] {
  if (state.overlap) {
    return state.overlap
  }

  return state.shared ? keepCollectedPage(state, refreshedTail) : (state.sendOnly ?? refreshedTail)
}

export async function extendRefreshPageToOverlap(
  refreshedTail: ChatMessage[],
  previous: ChatMessage[],
  readOlderPage: () => Promise<ChatMessage[] | null>,
  options?: OverlapExtendOptions
): Promise<ChatMessage[]> {
  if (!refreshedTail.length) {
    return refreshedTail
  }

  const previousRowIds = durableRowIds(previous)

  // Streamed or optimistic rows carry no stored id: nothing can overlap.
  if (previousRowIds.size === 0) {
    return refreshedTail
  }

  const sharesPrevious = (messages: ChatMessage[]) =>
    messages.some((message) => message.rowId !== undefined && previousRowIds.has(message.rowId))

  // A page that starts inside an unsaved send's own turn draws its answer without its prompt, so the
  // window's prompt would land below it: read back to the stored copy.
  const send = oldestUnsavedSend(previous)
  const startsShared = sharesPrevious(refreshedTail)
  const state: OverlapWalkState = {
    olderPages: [],
    overlap: startsShared && !startsTooLate(refreshedTail, previous) ? refreshedTail : undefined,
    sendOnly: undefined,
    shared: startsShared
  }

  if (state.overlap && placesSend(refreshedTail, send)) {
    return state.overlap
  }

  const oldestPrevious = Math.min(...previousRowIds)
  const maxPages = options?.maxPages ?? REFRESH_OVERLAP_PAGE_LIMIT
  const seenRowIds = new Set(durableRowIds(refreshedTail))

  for (let page = 0; page < maxPages; page += 1) {
    if (options?.shouldContinue && !options.shouldContinue()) {
      return refreshedTail
    }

    let older: ChatMessage[] | null

    try {
      older = await readOlderPage()
    } catch (error) {
      if (options?.propagateError) {
        throw error
      }

      // A refresh failure must retain today's newest-page behavior.
      break
    }

    if (older === null) {
      break
    }

    // A page whose raw rows all hydrated to hidden (e.g. heartbeat / NO_REPLY)
    // is not exhausted; keep paging within maxPages and shouldContinue.
    if (older.length === 0) {
      continue
    }

    // A page that brings no unseen durable row is a backend repeating itself and
    // cannot reach painted history. Offset paging can repeat a page's minimum row
    // id while concurrent inserts shift the window, so only unseen rows prove
    // progress; the walk stays bounded by maxPages either way.
    if (pageHasOnlySeenRows(older, seenRowIds)) {
      break
    }

    notePageRows(older, seenRowIds)
    const pageOldest = oldestDurableRowId(older)
    const settled = foldOlderPage(state, older, { previous, refreshedTail, send, sharesPrevious })

    if (settled) {
      return settled
    }
    if (passedOlderWindow(state, pageOldest, oldestPrevious)) {
      break
    }
  }

  return bestCollectedPage(state, refreshedTail)
}
