/**
 * ON-DEMAND OLDER-PAGE BACKFILL for the transcript window.
 *
 * Tail hydration (`getLatestSessionMessages`) loads only the newest page of a
 * session. "Show earlier" first pages the DOM budget, then the in-memory store
 * window — and when the whole in-memory transcript is materialized but the
 * REST hydration was truncated (`transcript-tail` bookkeeping), this module
 * fetches the next older page and merges it into the session store.
 *
 * Offsets follow the backend's `order: 'latest'` semantics: measured back
 * from the NEWEST persisted row. Rows persisted after hydration shift that
 * origin, so a fetched page can overlap rows we already hold and even extend
 * past the cached tail. Shared durable rows anchor the merge on either side;
 * the offset still advances by the fetched count, which self-corrects the
 * drift on the next page.
 */

import { isLiveStreamBubble, pageHoldsLiveRow } from '@/app/chat/transcript-live-copy'
import {
  dropPageFoldsCutByTheBoundary,
  dropPageRowsOfStoppedTurns,
  dropReceiptTurnsThePageHolds,
  restoreBoundaryReply,
  storesLiveReply,
  swapPageRowsCutByTheBoundaryForLiveCopy,
  withStoredToolResults
} from '@/app/chat/transcript-receipt-turns'
import { cutTurnSeam, matchSettledTurns, pageOrder, windowOrder, withStrays } from '@/app/chat/transcript-settled-turns'
import { transcriptRowIds } from '@/app/session/hooks/use-session-actions/pending-turn-identity'
import { getOlderSessionMessages, getSessionMessages, type ProfileScope } from '@/hermes'
import { type ChatMessage, chatMessageText, heldSubmissionIds, toChatMessages } from '@/lib/chat-messages'
import {
  recordTranscriptBackfillPage,
  tailStateFromPage,
  type TranscriptProfileScope,
  type TranscriptTailState,
  transcriptTailState
} from '@/store/transcript-tail'
import type { SessionMessage, SessionMessagesResponse } from '@/types/hermes'

/**
 * Compaction projection can stamp the session's opening USER row
 * `display_kind: hidden` (#96875): the durable store holds the greeting but
 * hydration drops the row, so paging to the very top of a compacted session
 * renders only the first assistant reply. When an older page carries the
 * opening user turn, clear the hidden stamp (keeping the content as the
 * display projection) so `toChatMessages` keeps it on screen. Only the
 * FIRST user row with content is unhidden — later hidden rows stay hidden
 * (model scaffolding, muted turns), and an opening row with no content
 * was never a greeting.
 */
export function unhideOpeningUserRows(messages: SessionMessage[]): SessionMessage[] {
  const openingIndex = messages.findIndex(message => message.role === 'user')

  if (openingIndex < 0) {
    return messages
  }

  const opening = messages[openingIndex]

  if (opening.display_kind !== 'hidden') {
    return messages
  }

  const content = opening.display_content ?? opening.content

  if (content == null || content === '') {
    return messages
  }

  return messages.map((message, index) => {
    if (index !== openingIndex) {
      return message
    }

    const { display_kind: _hidden, ...rest } = message

    return {
      ...rest,
      display_content: typeof content === 'string' ? content : String(content)
    }
  })
}

/** Older rows likely exist beyond what the in-memory store holds. */
export function transcriptBackfillAvailable(
  storedSessionId: null | string | undefined,
  profile?: TranscriptProfileScope
): boolean {
  return Boolean(transcriptTailState(storedSessionId, profile)?.possiblyTruncated)
}

/**
 * Merge a fetched page into the in-memory transcript, deduplicating rows
 * the store already holds (offset drift makes overlap normal — see module doc).
 * A page with no shared row is presumed older; overlapping pages use their
 * shared rows to place fresh messages before, within, or after the cached tail.
 * Preserves reference identity when nothing changes: handing React a fresh
 * array of the same messages re-renders the runtime for nothing.
 */
function retiredOptimisticUserIndices(existing: ChatMessage[], olderPage: ChatMessage[]): Set<number> {
  const storedSubmissions = new Set(
    olderPage.flatMap(message => (message.role === 'user' ? heldSubmissionIds(message).map(id => `user-${id}`) : []))
  )
  const retired = new Set<number>()

  if (storedSubmissions.size === 0) {
    return retired
  }

  existing.forEach((message, index) => {
    if (message.role === 'user' && message.rowId === undefined && storedSubmissions.has(message.id)) {
      retired.add(index)
    }
  })

  return retired
}

export function mergeOlderTranscriptPage(existing: ChatMessage[], olderPage: ChatMessage[]): ChatMessage[] {
  // Backfill only makes sense under an already-hydrated tail. An empty store
  // here means the session was swapped or wiped mid-fetch; prepending would
  // paint the older page as the whole conversation.
  if (existing.length === 0 || olderPage.length === 0) {
    return existing
  }

  const retired = retiredOptimisticUserIndices(existing, olderPage)

  const existingRowIndices = new Map<number, number>()
  const existingIdIndices = new Map<string, number>()
  // Part-level durable identity. Hydration folds a turn's tool rows and its
  // final reply into one bubble addressed by its FIRST source row
  // (message.rowId), while the final reply rides inside as a text part with
  // its own sourceRowId. Message-level matching alone misses that shared
  // final row and appends the fold next to the settled live bubble, so the
  // same reply renders twice (#123801).
  const existingPartRowIndices = new Map<number, number>()

  existing.forEach((message, index) => {
    if (message.rowId !== undefined) {
      existingRowIndices.set(message.rowId, index)
    }

    for (const part of message.parts) {
      if (part.sourceRowId !== undefined) {
        existingPartRowIndices.set(part.sourceRowId, index)
      }
    }

    existingIdIndices.set(message.id, index)
  })

  // The offset counts backwards from the newest durable row. While a long
  // turn persists, an "older" page can overlap the cached tail AND extend
  // beyond its end. Position fresh rows by the shared anchors, not by the
  // page's requested direction.
  const insertions = new Map<number, ChatMessage[]>()
  let pending: ChatMessage[] = []
  let lastAnchor = -1

  const heldRowAnchor = (row: number) => existingRowIndices.get(row) ?? existingPartRowIndices.get(row)

  // A fetched fold is only a duplicate when EVERY row it carries is already
  // held; one unheld row (narration beside a tool call) means dropping it
  // would lose that content, so it is appended as before.
  const partRowAnchor = (message: ChatMessage): number | undefined => {
    const anchors = transcriptRowIds(message).map(heldRowAnchor)

    if (!anchors.length || anchors.includes(undefined)) {
      return undefined
    }

    // With a rowId the fold is addressed by its FIRST source row, the same key
    // hydration uses. Without one its part rows are the only identity, and the
    // last of them is the turn's final reply — the row the settled live bubble
    // holds (#123801) — so preceding pending rows land before that bubble.
    return message.rowId !== undefined ? anchors[0] : anchors[anchors.length - 1]
  }

  for (const message of olderPage) {
    const anchor =
      (message.rowId !== undefined ? existingRowIndices.get(message.rowId) : undefined) ??
      existingIdIndices.get(message.id) ??
      partRowAnchor(message)

    if (anchor === undefined) {
      pending.push(message)

      continue
    }

    if (pending.length) {
      insertions.set(anchor, [...(insertions.get(anchor) ?? []), ...pending])
      pending = []
    }

    lastAnchor = anchor
  }

  if (pending.length) {
    const position = lastAnchor < 0 ? 0 : lastAnchor + 1
    insertions.set(position, [...(insertions.get(position) ?? []), ...pending])
  }

  if (insertions.size === 0 && retired.size === 0) {
    return existing
  }

  const merged: ChatMessage[] = []

  for (let index = 0; index <= existing.length; index++) {
    const additions = insertions.get(index)

    if (additions) {
      merged.push(...additions)
    }

    if (index < existing.length && !retired.has(index)) {
      merged.push(existing[index])
    }
  }

  return merged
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
function joinBoundaryToolResults(existing: ChatMessage[], newerPage: ChatMessage[]) {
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

/**
 * Append a newer historical page to an open display window, skipping any
 * message already covered by durable row id, renderer id, or folded part rows.
 * Preserves reference identity when nothing new is appended.
 */
export function mergeNewerTranscriptPage(held: ChatMessage[], fetched: ChatMessage[]): ChatMessage[] {
  if (held.length === 0 || fetched.length === 0) {
    return held
  }

  const { existing, newerPage } = joinBoundaryToolResults(held, fetched)
  const existingRowIds = new Set<number>()
  const existingIds = new Set<string>()
  const existingPartRowIds = new Set<number>()

  for (const message of existing) {
    if (message.rowId !== undefined) {
      existingRowIds.add(message.rowId)
    }

    for (const part of message.parts) {
      if (part.sourceRowId !== undefined) {
        existingPartRowIds.add(part.sourceRowId)
      }
    }

    existingIds.add(message.id)
  }

  const additions: ChatMessage[] = []

  for (const message of newerPage) {
    if (message.rowId !== undefined && existingRowIds.has(message.rowId)) {
      continue
    }

    if (existingIds.has(message.id)) {
      continue
    }

    const sourceRows = transcriptRowIds(message)

    if (sourceRows.length > 0 && sourceRows.every(row => existingRowIds.has(row) || existingPartRowIds.has(row))) {
      continue
    }

    additions.push(message)
  }

  return additions.length ? [...existing, ...additions] : existing
}

/**
 * Re-anchor a refreshed TAIL onto a transcript that has backfilled older
 * pages. Background refreshes and post-turn rehydrates re-read only the
 * newest page; replacing the store with that page outright would silently
 * drop everything "Show earlier" already loaded. Find where the refreshed
 * tail begins inside the previous transcript and keep the older prefix when
 * that prefix is actually earlier. An anchor on the first on-screen row is a
 * real match: the page replaces the window from there. A page that already
 * contains every on-screen row replaces the window. When the page overlaps
 * the screen but that splice would put an older stored id after a newer one,
 * merge by stored id. The fresh page wins where both sides share an id, and
 * a row with no stored id stays at the end. A page that shares no stored id
 * is the transcript now on screen, whether a compaction rewrite or a different
 * session, and replaces the window. A live stream bubble never blocks the
 * replace: the page cannot carry it by id, and the callers' pending-turn
 * reconcilers re-attach a live row the page has not persisted yet. A
 * standalone interim row is not one of those: they never restore it.
 */
function pageCoversWindow(previous: ChatMessage[], refreshedIds: Set<string>, refreshedRowIds: Set<number>): boolean {
  return previous.every(
    message =>
      isLiveStreamBubble(message) ||
      (message.rowId !== undefined && refreshedRowIds.has(message.rowId)) ||
      refreshedIds.has(message.id)
  )
}

function durableRowIds(messages: ChatMessage[]): Set<number> {
  return new Set(messages.flatMap(message => (message.rowId === undefined ? [] : [message.rowId])))
}

/** A text-only refresh can omit the live tool bubble after the turn settles. */
function retainCompletedTurnTools(messages: ChatMessage[], previous: ChatMessage[]): ChatMessage[] {
  const previousFinalIndex = previous.findLastIndex(
    message => message.role === 'assistant' && message.rowId !== undefined && Boolean(chatMessageText(message).trim())
  )

  if (previousFinalIndex < 0) {
    return messages
  }

  const previousFinal = previous[previousFinalIndex]

  const finalIndex = messages.findIndex(
    message => message.role === 'assistant' && message.rowId === previousFinal.rowId
  )

  if (finalIndex < 0 || chatMessageText(messages[finalIndex]).trim() !== chatMessageText(previousFinal).trim()) {
    return messages
  }

  const previousUserIndex = previous.findLastIndex(
    (message, index) => index < previousFinalIndex && message.role === 'user'
  )

  const userIndex = messages.findLastIndex((message, index) => index < finalIndex && message.role === 'user')

  if (
    previousUserIndex < 0 ||
    userIndex < 0 ||
    previous[previousUserIndex].rowId === undefined ||
    previous[previousUserIndex].rowId !== messages[userIndex].rowId
  ) {
    return messages
  }

  const existingIds = new Set(
    messages
      .slice(userIndex + 1, finalIndex + 1)
      .flatMap(message => message.parts.flatMap(part => (part.type === 'tool-call' ? [part.toolCallId] : [])))
  )

  const missing = previous.slice(previousUserIndex + 1, previousFinalIndex + 1).flatMap(message =>
    message.parts.filter(part => {
      if (part.type !== 'tool-call' || (part.result === undefined && part.completedAt === undefined)) {
        return false
      }

      if (existingIds.has(part.toolCallId)) {
        return false
      }

      existingIds.add(part.toolCallId)

      return true
    })
  )

  if (!missing.length) {
    return messages
  }

  return messages.map((message, index) =>
    index === finalIndex ? { ...message, parts: [...missing, ...message.parts] } : message
  )
}

function sharesDurableRow(first: ChatMessage[], second: ChatMessage[]): boolean {
  const rowIds = durableRowIds(first)

  return second.some(message => message.rowId !== undefined && rowIds.has(message.rowId))
}

interface StoredRowSlot {
  message: ChatMessage
  /** Rows without a stored id (e.g. a page-local tool fold) that precede this row. */
  leading: ChatMessage[]
}

/** A running turn has no receipt yet. When the page stores its send, drop that live prompt and
 *  everything trailing it from the grafted window so the pending-turn reconcilers every caller
 *  runs next see the same boundary as the short-chat path and re-attach live streams and queued
 *  follow-ups in order. */
function withoutLiveTurnsThePageStores(
  trailing: ChatMessage[],
  page: ChatMessage[],
  previous: ChatMessage[]
): ChatMessage[] {
  const stored = new Set(page.flatMap(message => heldSubmissionIds(message).map(id => `user-${id}`)))
  const start = trailing.findIndex(message => message.role === 'user' && stored.has(message.id))

  if (start >= 0) {
    return trailing.slice(0, start)
  }

  if (!trailing.some(isUnboundPrompt)) {
    return trailing
  }

  const copies = newPromptsWithoutSendIds(page, previous)

  return copies.size ? withoutPairedPrompts(trailing, copies, page) : trailing
}

// Prompt text → stack of turns in reverse send order. Each turn maps reply text to a page slot.
type StoredPromptCopies = Map<string, Map<string, number>[]>

function withoutPairedPrompts(trailing: ChatMessage[], copies: StoredPromptCopies, page: ChatMessage[]): ChatMessage[] {
  const stream = trailing.findLastIndex(message => message.role === 'assistant' && message.pending)
  const lastSend = trailing.findLastIndex((message, index) => message.role === 'user' && (stream < 0 || index < stream))

  // A queued repeat would be mistaken for a stored send by the pending-turn
  // reconciler. Keep the stream and queue in place in that case (#162028).
  const queuedRepeat =
    stream >= 0 &&
    trailing.some(
      (message, index) => index > stream && message.role === 'user' && copies.has(chatMessageText(message).trim())
    )
  const kept: ChatMessage[] = []
  let storedReplies: Map<string, number> | undefined
  let pairedUntil = 0

  for (const [index, message] of trailing.entries()) {
    if (index < pairedUntil) {
      continue
    }
    if (message.role === 'user') {
      // Leave a stopped last send in place until its interrupted completion binds the prompt.
      storedReplies =
        (index < lastSend || (index === lastSend && stream >= 0)) && isUnboundPrompt(message)
          ? copies.get(chatMessageText(message).trim())?.pop()
          : undefined

      if (storedReplies) {
        if (index === lastSend && stream >= 0 && !queuedRepeat) {
          pairStoredReply(trailing[stream], storedReplies, page)
          return kept
        }

        continue
      }
    }

    if (message.interim && storedReplies) {
      pairedUntil = storedNarrationEnd(trailing, index, storedReplies, page)
      if (pairedUntil > index) {
        continue
      }
    }

    if (message.role === 'assistant' && storedReplies && pairStoredReply(message, storedReplies, page)) {
      continue
    }

    kept.push(message)
  }

  return kept.length === trailing.length ? trailing : kept
}

function storedNarrationEnd(
  trailing: ChatMessage[],
  index: number,
  slots: Map<string, number>,
  page: ChatMessage[]
): number {
  let end = index + 1
  while (trailing[end]?.role === 'assistant') {
    end++
  }
  const run = trailing.slice(index, end)
  const rows = [...slots.values()].reverse().map(slot => page[slot])
  return !run.some(row => row.pending || row.error) && storesLiveReply(rows, run) ? end : index
}

/** Pair each stored reply once, enriching only the freshly assembled page. */
function pairStoredReply(live: ChatMessage, slots: Map<string, number>, page: ChatMessage[]): boolean {
  const text = chatMessageText(live).trim()
  for (const [reply, slot] of slots) {
    const stored = page[slot]
    if (live.pending && ownsStoredStep(live, stored)) {
      page[slot] = withStoredToolResults(live, stored)
    } else if (text && (text === reply || (live.interrupted && reply.startsWith(text)))) {
      page[slot] = withLiveTools(stored, live)
    } else if (live.interrupted && !reply && ownsStoredStep(live, stored)) {
      page[slot] = withStoredToolResults(live, stored)
    } else {
      continue
    }
    slots.delete(reply)
    return true
  }
  return false
}

function ownsStoredStep(live: ChatMessage, stored: ChatMessage): boolean {
  const ids = new Set(live.parts.flatMap(part => (part.type === 'tool-call' ? [part.toolCallId] : [])))
  return (
    !ids.has('') &&
    chatMessageText(live).trim().startsWith(chatMessageText(stored).trim()) &&
    stored.parts.some(part => part.type === 'tool-call') &&
    stored.parts.every(part => part.type !== 'tool-call' || (!!part.toolCallId && ids.has(part.toolCallId)))
  )
}

/** After the first refresh the prompt is bound. Match the same pending
 * stream by that prompt on later reads, even for a silent tool step. Only a
 * queued repeat of the prompt needs this: without one the stream is the tail,
 * and holding it here cut a reply that committed across a reconnect. */
function retainPendingStep(previous: ChatMessage[], page: ChatMessage[]): ChatMessage[] {
  const stream = previous.findLastIndex(message => message.role === 'assistant' && message.pending)
  const prompt = previous[stream - 1]
  if (prompt?.role !== 'user' || prompt.rowId === undefined) {
    return page
  }

  const words = chatMessageText(prompt).trim()

  if (!previous.slice(stream + 1).some(row => row.role === 'user' && chatMessageText(row).trim() === words)) {
    return page
  }

  const slot = page.findIndex(row => row.role === 'user' && row.rowId === prompt.rowId) + 1
  const step = page[slot]
  if (!slot || slot !== page.length - 1 || step?.role !== 'assistant' || !ownsStoredStep(previous[stream], step)) {
    return page
  }

  return [...page.slice(0, slot), withStoredToolResults(previous[stream], step)]
}

function withLiveTools(stored: ChatMessage, live: ChatMessage): ChatMessage {
  const ids = new Set(stored.parts.flatMap(part => (part.type === 'tool-call' ? [part.toolCallId] : [])))
  const missing = live.parts.filter(part => part.type === 'tool-call' && !ids.has(part.toolCallId))
  const parts = missing.length ? [...missing, ...stored.parts] : stored.parts

  if (live.pending) {
    return { ...live, parts, rowId: stored.rowId }
  }

  return missing.length || live.interrupted
    ? { ...stored, parts, interrupted: live.interrupted ?? stored.interrupted }
    : stored
}

function isUnboundPrompt(message: ChatMessage): boolean {
  return (
    message.role === 'user' &&
    !message.hidden &&
    !heldSubmissionIds(message).length &&
    !transcriptRowIds(message).length
  )
}

/** Some backends store no send id. Only rows newer than the entire held window
 *  can represent a live send. Stack them newest first so each occurrence pairs
 *  with one live prompt in send order, even for repeated words (#162028). */
function newPromptsWithoutSendIds(page: ChatMessage[], previous: ChatMessage[]): StoredPromptCopies {
  let newestHeld = 0

  for (const message of previous) {
    for (const id of transcriptRowIds(message)) {
      newestHeld = Math.max(newestHeld, id)
    }
  }

  const copies: StoredPromptCopies = new Map()
  let replies = new Map<string, number>()

  for (let index = page.length - 1; index >= 0; index -= 1) {
    const message = page[index]

    if (message.rowId !== undefined && message.rowId <= newestHeld) {
      break
    }

    if (message.role === 'assistant') {
      const reply = chatMessageText(message).trim()

      replies.set(reply, index)
    } else if (message.role === 'user') {
      const text = chatMessageText(message).trim()

      if (text && message.rowId !== undefined && !message.hidden && !heldSubmissionIds(message).length) {
        const turns = copies.get(text) ?? []
        turns.push(replies)
        copies.set(text, turns)
      }

      replies = new Map<string, number>()
    }
  }

  return copies
}

/**
 * Stored-id merge for a page that overlaps the window but does not anchor in
 * front of it. A row with no stored id travels with the next stored row after
 * it, so a page-local fold stays in front of the row it preceded. Rows with no
 * stored id after the last stored row stay at the end (page first, then live).
 * A stored window row newer than every row both sides share and older than the
 * page's newest row is no longer stored, so it is not kept: an in-place
 * compaction archives its head under the same ids but re-inserts the carried
 * tail under fresh ids (the page holds those copies), and a rewind drops rows.
 */
function mergeOverlappingTail(previous: ChatMessage[], refreshedTail: ChatMessage[]): ChatMessage[] {
  // A folded reply can be the only shared row. Restore its own address before
  // checking for overlap; compaction, rewind or a different session still wins.
  const receiptDrop = dropReceiptTurnsThePageHolds(previous, refreshedTail)
  const cut = swapPageRowsCutByTheBoundaryForLiveCopy(receiptDrop.window, refreshedTail)

  if (!sharesDurableRow(previous, cut.page)) {
    return refreshedTail
  }

  const refreshedIds = new Set(refreshedTail.map(message => message.id))
  const refreshedBySource = new Map<number, ChatMessage>()

  for (const message of refreshedTail) {
    for (const rowId of transcriptRowIds(message)) {
      refreshedBySource.set(rowId, message)
    }
  }

  // Rows keep the order they were read in; ids alone can put a compacted row below newer ones.
  const order = new Map([...windowOrder(previous), ...pageOrder(refreshedTail)])
  const sortKey = (rowId: number) => order.get(rowId) ?? rowId

  const pageNewest = Math.max(...refreshedBySource.keys())

  const newestShared = Math.max(
    ...previous.flatMap(message => transcriptRowIds(message).filter(rowId => refreshedBySource.has(rowId)))
  )

  // The overlap check above can pass on a live copy the boundary swap put in
  // the page, which the raw page does not hold. With no row both sides really
  // share there is no gap to prove, so nothing is dropped.
  const noLongerStored = (message: ChatMessage): boolean => {
    const rowIds = transcriptRowIds(message)

    return (
      Number.isFinite(newestShared) &&
      rowIds.length > 0 &&
      rowIds.every(rowId => sortKey(rowId) > newestShared && rowId < pageNewest)
    )
  }

  const byRowId = new Map<number, StoredRowSlot>()
  // Local notices of a dropped turn, keyed by the page row they precede.
  const anchored = new Map<number, ChatMessage[]>()

  const anchorNotice = (message: ChatMessage): boolean => {
    const anchor = receiptDrop.noticeAnchors.get(message.id)
    const slot = anchor === undefined ? undefined : refreshedBySource.get(anchor)?.rowId

    if (slot === undefined) {
      return false
    }

    anchored.set(slot, [...(anchored.get(slot) ?? []), message])

    return true
  }

  // The page rows that actually land on screen. Computed before placing the
  // previous window so the live-copy check sees the filtered page, not the raw one.
  const freshRows = dropPageRowsOfStoppedTurns(previous, dropPageFoldsCutByTheBoundary(previous, cut.page))
  const freshRowHoldsLiveRow = pageHoldsLiveRow(freshRows, previous)

  // A window row with no stored id stays unless the page carries it already,
  // by its own id or as the hydrated copy of a live row.
  const windowKeepsUnstoredRow = (message: ChatMessage): boolean =>
    !refreshedIds.has(message.id) && !freshRowHoldsLiveRow(message)

  const place = (messages: ChatMessage[], fresh: boolean): ChatMessage[] => {
    let pending: ChatMessage[] = []

    for (const message of messages) {
      const sourceIds = transcriptRowIds(message)
      const folded = sourceIds.length ? refreshedBySource.get(sourceIds[0]) : undefined

      // A completed live reply is addressed by its final row; hydration can
      // fold that row into an earlier tool bubble. Give both the fold's slot,
      // so the fresh copy replaces the live one without losing its leading rows.
      // Partial/live bubbles may still hold an uncommitted suffix.
      const covered =
        !fresh &&
        !message.pending &&
        !message.interim &&
        !message.error &&
        message.durableComplete !== false &&
        message.persistedTurn?.complete !== false &&
        folded?.role === message.role &&
        sourceIds.every(id => refreshedBySource.get(id) === folded)

      const rowId = covered ? (folded?.rowId ?? message.rowId) : message.rowId

      if (rowId === undefined) {
        // The fresh page's copy of an unstored row wins over the window's:
        // re-appending a live copy the page already holds renders the turn twice.
        if (fresh || windowKeepsUnstoredRow(message)) {
          pending.push(message)
        }

        continue
      }

      const existing = byRowId.get(rowId)

      if (!fresh && existing) {
        pending = []

        continue
      }

      // The fresh page replaces the row; keep the window's leading rows when
      // the page brought none of its own for it.
      const leading = fresh && existing && pending.length === 0 ? existing.leading : pending
      byRowId.set(rowId, { message, leading })
      pending = []
    }

    return pending
  }

  const rawPreviousTrailing = place(
    cut.window.filter(message => !anchorNotice(message) && !noLongerStored(message)),
    false
  )

  const refreshedTrailing = place(freshRows, true)

  const drawnAt = new Map([...previous, ...refreshedTail].map((message, index) => [message.rowId, index]))

  const stored = [...byRowId.entries()]
    .sort(
      ([left], [right]) =>
        sortKey(left) - sortKey(right) || (drawnAt.get(left) ?? -1) - (drawnAt.get(right) ?? -1) || left - right
    )
    .flatMap(([rowId, { leading, message }]) => [...leading, ...(anchored.get(rowId) ?? []), message])

  const page = [...stored, ...refreshedTrailing]
  const previousTrailing = withoutLiveTurnsThePageStores(rawPreviousTrailing, page, previous)

  // A notice whose anchor row the page dropped after all still stays on screen.
  const unplaced = [...anchored.entries()].filter(([rowId]) => !byRowId.has(rowId)).flatMap(([, notices]) => notices)

  return [...page, ...previousTrailing, ...unplaced]
}

export function graftRefreshedTailOntoBackfill(page: ChatMessage[], held: ChatMessage[]): ChatMessage[] {
  const refreshedTail = retainPendingStep(held, page)

  if (refreshedTail.length === 0 || held.length === 0) {
    return refreshedTail
  }

  // Finished turns the page holds are the page's to draw, whatever stored ids their
  // live rows have: a compaction gives the same turn new ones (#162028).
  const { strays, window } = matchSettledTurns(held, refreshedTail)

  const seam = cutTurnSeam(window, refreshedTail)

  if (seam) {
    const rest = refreshedTail.slice(seam.pageStart)
    const after = window.slice(seam.windowEnd)

    return withStrays(
      [...window.slice(0, seam.windowEnd), ...(rest.length ? graftOntoWindow(rest, after) : after)],
      strays
    )
  }

  return withStrays(graftOntoWindow(refreshedTail, window), strays)
}

function graftOntoWindow(refreshedTail: ChatMessage[], previous: ChatMessage[]): ChatMessage[] {
  if (previous.length === 0) {
    return refreshedTail
  }

  // The first rendered message can be a page-local tool fold whose id is not
  // durable. Anchor on the first shared persisted row anywhere in the page.
  const refreshedRowIds = durableRowIds(refreshedTail)

  const firstDurable = refreshedTail.find(message => message.rowId !== undefined)

  const anchor = firstDurable === undefined ? -1 : previous.findIndex(message => message.rowId === firstDurable.rowId)

  const anchorRowId = firstDurable?.rowId

  // A hit on the first row, or a hit after a prefix whose stored ids are all
  // earlier, is the backfill anchor. A hit further down on a row that was
  // glued on late is not: the prefix is newer than the match.
  const prefixIsEarlier =
    anchor > 0 &&
    anchorRowId !== undefined &&
    previous.slice(0, anchor).every(message => message.rowId === undefined || message.rowId < anchorRowId)

  if (anchor === 0) {
    return retainCompletedTurnTools(restoreBoundaryReply(previous.slice(0, 1), refreshedTail), previous)
  }

  if (prefixIsEarlier) {
    // A page-local tool fold can sit in front of the anchor on BOTH sides: the
    // window's copy was hydrated from the same page, and the refreshed page
    // re-emits that row with the same id. Keeping both copies makes the graft
    // non-idempotent — the refreshed window comes back one row longer than the
    // local window on every read, and a duplicate fold accumulates per refresh.
    // Drop only the prefix copies the page already carries. Every durable
    // prefix row keeps travelling in front of the refreshed tail, and so does
    // an unstored row the page has no copy of (it can only have come from an
    // older page).
    const earlier = previous.slice(0, anchor)
    const tail = restoreBoundaryReply(previous.slice(0, anchor + 1), refreshedTail)
    const refreshedIds = new Set(tail.map(message => message.id))

    const prefix = earlier.filter(message => !refreshedIds.has(message.id))

    return retainCompletedTurnTools(prefix.length ? [...prefix, ...tail] : tail, previous)
  }

  const refreshedIds = new Set(refreshedTail.map(message => message.id))

  // The page already contains everything on screen, including a live row the
  // tail really did cover. Take the page. This is what keeps a finished reply
  // through a long tool turn.
  if (pageCoversWindow(previous, refreshedIds, refreshedRowIds)) {
    return retainCompletedTurnTools(refreshedTail, previous)
  }

  const tail = restoreBoundaryReply(previous, refreshedTail)

  return retainCompletedTurnTools(mergeOverlappingTail(previous, tail), previous)
}

const REFRESH_OVERLAP_PAGE_LIMIT = 4

/**
 * Reader for the pages older than a refreshed newest page. Paging follows the
 * transcript-tail rules: it starts at the page's own offset and stops once a
 * page comes back short, or without pagination metadata (a legacy backend
 * already returned everything).
 */
export function olderPageReader(
  storedSessionId: string,
  scope: ProfileScope,
  page: null | Pick<SessionMessagesResponse, 'messages' | 'pagination'> | undefined
): () => Promise<ChatMessage[]> {
  let state = page ? tailStateFromPage(page) : undefined

  return async () => {
    if (!state?.possiblyTruncated) {
      return []
    }

    const usedCursor = Boolean(state.nextCursor)
    const older = state.nextCursor
      ? await getOlderSessionMessages(storedSessionId, scope, state.nextOffset, undefined, state.nextCursor)
      : await getOlderSessionMessages(storedSessionId, scope, state.nextOffset)
    state = tailStateFromPage(older, undefined, usedCursor ? state.nextOffset : undefined)

    return toChatMessages(older.messages)
  }
}

/**
 * A refresh begins at the newest persisted row. A tool-heavy turn can fill
 * that page entirely, putting its first durable row after the rendered
 * transcript. Read a small, bounded number of older pages until one shares a
 * durable row, so graftRefreshedTailOntoBackfill can retain the live prefix.
 * Stored ids only grow, so once a page reaches below the oldest rendered id
 * no older page can overlap.
 */
export async function extendRefreshPageToOverlap(
  refreshedTail: ChatMessage[],
  previous: ChatMessage[],
  readOlderPage: () => Promise<ChatMessage[]>
): Promise<ChatMessage[]> {
  if (!refreshedTail.length || !previous.length) {
    return refreshedTail
  }

  const previousRowIds = durableRowIds(previous)

  // Streamed or optimistic rows carry no stored id: nothing can overlap.
  if (previousRowIds.size === 0) {
    return refreshedTail
  }

  const sharesPrevious = (messages: ChatMessage[]) =>
    messages.some(message => message.rowId !== undefined && previousRowIds.has(message.rowId))

  if (sharesPrevious(refreshedTail)) {
    return refreshedTail
  }

  const oldestPrevious = Math.min(...previousRowIds)
  let extended = refreshedTail

  for (let page = 0; page < REFRESH_OVERLAP_PAGE_LIMIT; page += 1) {
    let older: ChatMessage[]

    try {
      older = await readOlderPage()
    } catch {
      // A refresh failure must retain today's newest-page behavior.
      return refreshedTail
    }

    if (!older.length) {
      return refreshedTail
    }

    const { existing, newerPage } = joinBoundaryToolResults(older, extended)
    extended = [...existing, ...newerPage]

    if (sharesPrevious(older)) {
      return extended
    }

    if (older.some(message => message.rowId !== undefined && message.rowId < oldestPrevious)) {
      return refreshedTail
    }
  }

  return refreshedTail
}

export interface BackfillRequest {
  /** Durable stored session id — the tail bookkeeping key. */
  storedSessionId: string
  /** Owner scope captured when the tail was hydrated. */
  profile?: TranscriptProfileScope
  /** Stale-response guard: called after the fetch resolves; when it reports
   *  false (the user switched sessions mid-flight) the page is discarded and
   *  the bookkeeping is left untouched, mirroring the isCurrentResume()
   *  pattern in use-session-actions. */
  isCurrent: () => boolean
  /** Apply the converted older page to the session's message store. The
   *  callback owns WHERE the messages live (session-state cache vs the global
   *  draft atom) and must merge via `mergeOlderTranscriptPage`. Return false
   *  when the page added nothing, so the backfill reads the next one. */
  applyOlderPage: (olderPage: ChatMessage[]) => boolean | void
  /** The transcript the store holds now. Without it a click reads one page. */
  heldMessages?: () => ChatMessage[]
}

// Held pages one click reads past before it stops; the next click carries on.
const MAX_HELD_PAGES = 8

// One fetch per stored session at a time. Keyed by stored id (not runtime id)
// so a mid-fetch runtime rebind cannot double-fetch the same page.
const inflightByStoredSessionId = new Map<string, Promise<boolean>>()

/** Test-only: drop in-flight guards between cases. */
export function _resetTranscriptBackfillForTests(): void {
  inflightByStoredSessionId.clear()
}

/**
 * Fetch older pages until one adds rows to the store, or older pages run out.
 *
 * A refresh records its newest page as the tail, so the offset can point at
 * pages the store already holds. Pages that add nothing are read past, at most
 * `MAX_HELD_PAGES` per click; an empty store or a page that repeats the last
 * one stops the walk. A refresh that replaces the tail mid-walk restarts the
 * walk from it, at most twice, for a caller that passes `heldMessages`; others
 * keep the one-page discard. Resolves undefined when the walk was abandoned.
 */
async function walkToOlderRows(
  request: BackfillRequest
): Promise<{ olderRows: SessionMessage[]; tail: TranscriptTailState } | undefined> {
  const { profile, storedSessionId } = request
  let tail = transcriptTailState(storedSessionId, profile)
  let heldPages = 0
  let restarts = 0
  let previousPage = ''

  while (tail?.possiblyTruncated) {
    const usedCursor = Boolean(tail.nextCursor)
    let page

    try {
      page = tail.nextCursor
        ? await getOlderSessionMessages(storedSessionId, tail.profile, tail.nextOffset, undefined, tail.nextCursor)
        : await getOlderSessionMessages(storedSessionId, tail.profile, tail.nextOffset)
    } catch {
      // Non-fatal: the action stays available and the next click retries.
      return undefined
    }

    // A route can stay put while rewind or revalidation replaces its tail.
    // This page belongs to the exact tail generation we fetched against, not
    // merely the same stored id. Never graft it onto a newer display history.
    const current = transcriptTailState(storedSessionId, profile)

    if (!request.isCurrent() || !current) {
      return undefined
    }

    if (current !== tail) {
      if (!request.heldMessages || restarts >= 2) {
        return undefined
      }

      restarts += 1
      tail = current
      heldPages = 0
      previousPage = ''

      continue
    }

    const held = request.heldMessages?.() ?? []

    // A response without pagination metadata is a legacy backend that ignored
    // the paging query and returned the FULL transcript one-shot. The merge
    // prepends whatever prefix the store is missing, and the recorded state
    // marks the session fully loaded so the REST action retires.
    recordTranscriptBackfillPage(storedSessionId, page, profile, { usedCursor })
    const olderRows = unhideOpeningUserRows(page.messages)
    const added = request.applyOlderPage(toChatMessages(olderRows)) !== false
    // The same rows as the page before is a backend repeating itself.
    const pageRows = page.messages.map(row => row.row_id ?? row.id).join(',')
    const repeated = pageRows === previousPage
    previousPage = pageRows
    tail = transcriptTailState(storedSessionId, profile) ?? tail

    if (added || !held.length || repeated || !tail.possiblyTruncated || (heldPages += 1) >= MAX_HELD_PAGES) {
      return { olderRows, tail }
    }
  }

  return undefined
}

/**
 * Fetch the next older page for a session and prepend it via
 * `applyOlderPage`. Resolves true when the walk handed a page to
 * `applyOlderPage`, whether or not it added rows. Concurrent calls for the
 * same session share one fetch.
 */
export function backfillOlderTranscriptPage(request: BackfillRequest): Promise<boolean> {
  const { profile, storedSessionId } = request
  const inflightKey = JSON.stringify([profile || null, storedSessionId])
  const inflight = inflightByStoredSessionId.get(inflightKey)

  if (inflight) {
    return inflight
  }

  const run = (async () => {
    const walked = await walkToOlderRows(request)

    if (!walked) {
      return false
    }

    const { olderRows, tail } = walked

    // #96875: paging can reach the top while the opening USER turn is still
    // missing — the durable row is compaction-projected to display_kind=hidden
    // (dropped at hydration) or sits before the last reachable `latest` page.
    // Once the tail bookkeeping reports the session fully loaded and the page
    // that landed carries no user turn, fetch the oldest display rows once and
    // prepend the opening user turn. Best-effort: a failure keeps the older
    // page that already landed.
    const openingTurnLoaded = olderRows.some(message => message.role === 'user' && message.display_kind !== 'hidden')

    if (!openingTurnLoaded && !transcriptTailState(storedSessionId, profile)?.possiblyTruncated) {
      try {
        const origin = await getSessionMessages(storedSessionId, tail.profile, {
          includeCompacted: true,
          limit: 20,
          offset: 0,
          order: 'oldest'
        })

        if (request.isCurrent()) {
          request.applyOlderPage(toChatMessages(unhideOpeningUserRows(origin.messages)))
        }
      } catch {
        // Origin fetch is best-effort; the already-applied older page stays.
      }
    }

    return true
  })().finally(() => {
    inflightByStoredSessionId.delete(inflightKey)
  })

  inflightByStoredSessionId.set(inflightKey, run)

  return run
}
