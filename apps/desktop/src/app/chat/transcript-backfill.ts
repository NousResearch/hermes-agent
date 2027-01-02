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
  swapPageRowsCutByTheBoundaryForLiveCopy
} from '@/app/chat/transcript-receipt-turns'
import { replyAfterLastTool } from '@/app/session/hooks/use-session-actions/committed-reply'
import { optimisticSend } from '@/app/session/hooks/use-session-actions/optimistic-user-dedup'
import { transcriptRowIds } from '@/app/session/hooks/use-session-actions/pending-turn-identity'
import { getOlderSessionMessages, getSessionMessages, type ProfileScope } from '@/hermes'
import {
  type ChatMessage,
  chatMessageText,
  concatPartsByToolCall,
  heldSubmissionIds,
  isLocalSystemNotice,
  toChatMessages
} from '@/lib/chat-messages'
import {
  recordTranscriptBackfillPage,
  tailStateFromPage,
  type TranscriptProfileScope,
  type TranscriptTailState,
  transcriptTailState
} from '@/store/transcript-tail'
import type { SessionMessage, SessionMessagesResponse } from '@/types/hermes'

import {
  durableMessageKey,
  isDurableSyntheticId,
  joinBoundaryToolResults
} from './transcript-backfill-overlap'
import { withCurrentRowIds, withOpeningReplyJoined } from './transcript-carried-rows'

function isHiddenCompactionHandoff(message: SessionMessage): boolean {
  if (message.row_kind === 'compaction') {
    return true
  }

  if (message.display_kind !== 'hidden') {
    return false
  }

  let metadata: unknown = message.display_metadata

  if (typeof metadata === 'string') {
    try {
      metadata = JSON.parse(metadata)
    } catch {
      metadata = null
    }
  }

  if (metadata && typeof metadata === 'object' && (metadata as Record<string, unknown>).compaction_boundary === true) {
    return true
  }

  const rawText = typeof message.content === 'string' ? message.content : typeof message.text === 'string' ? message.text : ''
  const trimmed = rawText.trimStart()

  return trimmed.startsWith('[CONTEXT COMPACTION') || trimmed.startsWith('[PRIOR CONTEXT —')
}

function isNonDurableBoundary(message: ChatMessage): boolean {
  return Boolean(message.compactionBoundary) && message.rowId === undefined && !isDurableSyntheticId(message.id)
}

function withUniqueId(message: ChatMessage, usedIds: Set<string>): ChatMessage {
  if (!usedIds.has(message.id)) {
    usedIds.add(message.id)

    return message
  }

  let suffix = 1

  while (usedIds.has(`${message.id}#${suffix}`)) {
    suffix += 1
  }

  const uniqueId = `${message.id}#${suffix}`
  usedIds.add(uniqueId)

  return { ...message, id: uniqueId }
}

/**
 * Compaction projection can stamp the session's opening USER row
 * `display_kind: hidden` (#96875): the durable store holds the greeting but
 * hydration drops the row, so paging to the very top of a compacted session
 * renders only the first assistant reply. When an older page carries the
 * opening user turn, clear the hidden stamp (keeping the content as the
 * display projection) so `toChatMessages` keeps it on screen. Only the
 * FIRST user row with content is unhidden — later hidden rows stay hidden
 * (model scaffolding, muted turns), and an opening row with no content
 * was never a greeting. Never unhide a compaction handoff or a hidden user
 * row preceded by assistant/tool turns.
 */
export function unhideOpeningUserRows(messages: SessionMessage[]): SessionMessage[] {
  const openingIndex = messages.findIndex(message => message.role === 'user')

  if (openingIndex < 0) {
    return messages
  }

  if (messages.slice(0, openingIndex).some(message => message.role === 'assistant' || message.role === 'tool')) {
    return messages
  }

  const opening = messages[openingIndex]

  if (opening.display_kind !== 'hidden' || isHiddenCompactionHandoff(opening)) {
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
    if (message.role === 'user' && message.rowId === undefined && storedSubmissions.has(optimisticSend(message))) {
      retired.add(index)
    }
  })

  return retired
}

function hasSharedOlderAnchor(
  olderPage: ChatMessage[],
  existingDurableIndices: ReadonlyMap<string, number>,
  existingIdIndices: ReadonlyMap<string, number>,
  partRowAnchor: (message: ChatMessage) => number | undefined
): boolean {
  return olderPage.some(message => {
    const key = durableMessageKey(message)

    return (
      (key !== undefined && existingDurableIndices.has(key)) ||
      (!isNonDurableBoundary(message) && existingIdIndices.has(message.id)) ||
      (!message.compactionBoundary && partRowAnchor(message) !== undefined)
    )
  })
}

function placeBoundaryInSlot(
  byRowId: Map<number, StoredRowSlot>,
  freshReplacedBoundaries: Set<number>,
  rowId: number,
  message: ChatMessage,
  pending: ChatMessage[],
  fresh: boolean
): void {
  const existing = byRowId.get(rowId)
  const leading =
    fresh && existing && pending.length === 0 ? existing.leading : pending.length ? pending : (existing?.leading ?? [])

  if (!fresh) {
    const boundaries = existing?.boundaries.some(item => item.id === message.id)
      ? existing.boundaries
      : [...(existing?.boundaries ?? []), message]
    byRowId.set(rowId, { boundaries, leading, message: existing?.message })

    return
  }

  if (!freshReplacedBoundaries.has(rowId)) {
    freshReplacedBoundaries.add(rowId)
    byRowId.set(rowId, { boundaries: [message], leading, message: existing?.message })

    return
  }

  const boundaries = existing?.boundaries.some(item => item.id === message.id)
    ? existing.boundaries.map(item => (item.id === message.id ? message : item))
    : [...(existing?.boundaries ?? []), message]
  byRowId.set(rowId, { boundaries, leading, message: existing?.message })
}

function resolveOlderMessageAnchor(
  message: ChatMessage,
  sharesAnyDurableAnchor: boolean,
  existingDurableIndices: ReadonlyMap<string, number>,
  existingIdIndices: ReadonlyMap<string, number>,
  partRowAnchor: (message: ChatMessage) => number | undefined
): number | undefined {
  const durableKey = durableMessageKey(message)

  if (durableKey !== undefined) {
    const byDurable = existingDurableIndices.get(durableKey)

    if (byDurable !== undefined) {
      return byDurable
    }
  }

  if (!(isNonDurableBoundary(message) && !sharesAnyDurableAnchor)) {
    const byId = existingIdIndices.get(message.id)

    if (byId !== undefined) {
      return byId
    }
  }

  return message.compactionBoundary ? undefined : partRowAnchor(message)
}

export function mergeOlderTranscriptPage(existing: ChatMessage[], olderPage: ChatMessage[]): ChatMessage[] {
  // Backfill only makes sense under an already-hydrated tail. An empty store
  // here means the session was swapped or wiped mid-fetch; prepending would
  // paint the older page as the whole conversation.
  if (existing.length === 0 || olderPage.length === 0) {
    return existing
  }

  const retired = retiredOptimisticUserIndices(existing, olderPage)

  const existingDurableIndices = new Map<string, number>()
  const existingNonBoundaryRowIndices = new Map<number, number>()
  const existingIdIndices = new Map<string, number>()
  // Part-level durable identity. Hydration folds a turn's tool rows and its
  // final reply into one bubble addressed by its FIRST source row
  // (message.rowId), while the final reply rides inside as a text part with
  // its own sourceRowId. Message-level matching alone misses that shared
  // final row and appends the fold next to the settled live bubble, so the
  // same reply renders twice (#123801).
  const existingPartRowIndices = new Map<number, number>()

  existing.forEach((message, index) => {
    const key = durableMessageKey(message)

    if (key !== undefined) {
      existingDurableIndices.set(key, index)
    }

    if (!message.compactionBoundary && message.rowId !== undefined) {
      existingNonBoundaryRowIndices.set(message.rowId, index)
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

  const heldRowAnchor = (row: number) => existingNonBoundaryRowIndices.get(row) ?? existingPartRowIndices.get(row)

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

  const sharesAnyDurableAnchor = hasSharedOlderAnchor(
    olderPage,
    existingDurableIndices,
    existingIdIndices,
    partRowAnchor
  )

  for (const message of olderPage) {
    const anchor = resolveOlderMessageAnchor(
      message,
      sharesAnyDurableAnchor,
      existingDurableIndices,
      existingIdIndices,
      partRowAnchor
    )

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

  const usedIds = new Set(existing.filter((_, index) => !retired.has(index)).map(message => message.id))
  const merged: ChatMessage[] = []

  for (let index = 0; index <= existing.length; index++) {
    const additions = insertions.get(index)

    if (additions) {
      merged.push(...additions.map(message => (isNonDurableBoundary(message) ? withUniqueId(message, usedIds) : message)))
    }

    if (index < existing.length && !retired.has(index)) {
      merged.push(existing[index])
    }
  }

  return merged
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
  const existingDurableKeys = new Set<string>()
  const existingNonBoundaryRowIds = new Set<number>()
  const existingIds = new Set<string>()
  const existingPartRowIds = new Set<number>()

  for (const message of existing) {
    const key = durableMessageKey(message)

    if (key !== undefined) {
      existingDurableKeys.add(key)
    }

    if (!message.compactionBoundary && message.rowId !== undefined) {
      existingNonBoundaryRowIds.add(message.rowId)
    }

    for (const part of message.parts) {
      if (part.sourceRowId !== undefined) {
        existingPartRowIds.add(part.sourceRowId)
      }
    }

    existingIds.add(message.id)
  }

  const sharesAnyDurableAnchor = newerPage.some(message => {
    const key = durableMessageKey(message)

    if (key !== undefined && existingDurableKeys.has(key)) {
      return true
    }

    if (!isNonDurableBoundary(message) && existingIds.has(message.id)) {
      return true
    }

    if (message.compactionBoundary) {
      return false
    }

    const sourceRows = transcriptRowIds(message)

    return sourceRows.length > 0 && sourceRows.every(row => existingNonBoundaryRowIds.has(row) || existingPartRowIds.has(row))
  })

  const usedIds = new Set(existingIds)
  const additions: ChatMessage[] = []

  for (const message of newerPage) {
    const durableKey = durableMessageKey(message)

    if (durableKey !== undefined && existingDurableKeys.has(durableKey)) {
      continue
    }

    if (!(isNonDurableBoundary(message) && !sharesAnyDurableAnchor) && existingIds.has(message.id)) {
      continue
    }

    const sourceRows = transcriptRowIds(message)

    if (
      !message.compactionBoundary &&
      sourceRows.length > 0 &&
      sourceRows.every(row => existingNonBoundaryRowIds.has(row) || existingPartRowIds.has(row))
    ) {
      continue
    }

    additions.push(isNonDurableBoundary(message) ? withUniqueId(message, usedIds) : message)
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
function pageCoversWindow(
  previous: ChatMessage[],
  refreshedIds: Set<string>,
  refreshedDurableKeys: Set<string>
): boolean {
  return previous.every(message => {
    if (isLiveStreamBubble(message)) {
      return true
    }

    const key = durableMessageKey(message)

    return (key !== undefined && refreshedDurableKeys.has(key)) || refreshedIds.has(message.id)
  })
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
  const keys = new Set(
    first.flatMap(message => {
      const key = durableMessageKey(message)

      return key === undefined ? [] : [key]
    })
  )

  return second.some(message => {
    const key = durableMessageKey(message)

    return key !== undefined && keys.has(key)
  })
}

interface StoredRowSlot {
  /** Gateway compaction boundaries sharing this physical row_id with a message row. */
  boundaries: ChatMessage[]
  message?: ChatMessage
  /** Rows without a stored id (e.g. a page-local tool fold) that precede this row. */
  leading: ChatMessage[]
}

/** A running turn has no receipt yet. When the page stores its send, drop that live prompt and
 *  everything trailing it from the grafted window so the pending-turn reconcilers every caller
 *  runs next see the same boundary as the short-chat path and re-attach live streams and queued
 *  follow-ups in order. A mid-turn send opens no turn: only its bubble and the narration the page
 *  holds go, since a `/btw` answer or newer narration below it may be stored nowhere. */
function withoutLiveTurnsThePageStores(trailing: ChatMessage[], page: ChatMessage[]): ChatMessage[] {
  const stored = new Set(page.flatMap(message => heldSubmissionIds(message).map(id => `user-${id}`)))
  const start = trailing.findIndex(message => message.role === 'user' && stored.has(message.id))
  const kept = start < 0 ? trailing : trailing.slice(0, start)
  const isStoredSend = (message: ChatMessage) => message.role === 'user' && stored.has(optimisticSend(message))
  const sent = kept.findIndex(isStoredSend)

  if (sent < 0) {
    return kept
  }

  const send = optimisticSend(kept[sent])
  const prompt = page.findIndex(message => heldSubmissionIds(message).some(id => `user-${id}` === send))
  const saved = page.slice(prompt + 1).map(message => (message.role === 'assistant' ? chatMessageText(message) : ''))

  const isSavedNarration = (message: ChatMessage) => {
    const text = message.role === 'assistant' && message.interim ? chatMessageText(message).trim() : ''

    return text !== '' && saved.some(stored => stored.includes(text))
  }

  return kept.filter((message, index) => index < sent || !(isStoredSend(message) || isSavedNarration(message)))
}

/** Without a named final row, partial/live bubbles may still hold an uncommitted suffix. */
function isAddressedByItsFinalRow(message: ChatMessage): boolean {
  if (message.pending || message.interim || message.error) {
    return false
  }

  return (
    message.persistedTurn?.final_assistant_row_id !== undefined ||
    (message.durableComplete !== false && message.persistedTurn?.complete !== false)
  )
}

/**
 * Each stored row's place: the lowest stored id at or after it in its own list, then how far in
 * front of that id it sits. Both lists arrive in transcript order, but a compaction re-saves an
 * earlier message under a newer id, so the row's own id would sort it below its own answer.
 */
function transcriptPlaces(messages: ChatMessage[]): Map<number, [lowest: number, ahead: number]> {
  const places = new Map<number, [number, number]>()
  let place: [number, number] = [Infinity, 0]

  for (const { rowId } of messages.toReversed()) {
    if (rowId !== undefined) {
      place = rowId < place[0] ? [rowId, 0] : [place[0], place[1] + 1]
      places.set(rowId, place)
    }
  }

  return places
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
    if (message.compactionBoundary) {
      continue
    }

    for (const rowId of transcriptRowIds(message)) {
      refreshedBySource.set(rowId, message)
    }
  }

  for (const message of refreshedTail) {
    if (!message.compactionBoundary) {
      continue
    }

    for (const rowId of transcriptRowIds(message)) {
      if (!refreshedBySource.has(rowId)) {
        refreshedBySource.set(rowId, message)
      }
    }
  }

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
      rowIds.every(rowId => rowId > newestShared && rowId < pageNewest)
    )
  }

  const windowPlaces = transcriptPlaces(previous)
  const pagePlaces = transcriptPlaces(refreshedTail)
  const placeOf = (rowId: number) => pagePlaces.get(rowId) ?? windowPlaces.get(rowId) ?? [rowId, 0]

  const byRowId = new Map<number, StoredRowSlot>()
  // Local notices of a dropped turn, keyed by the page row they precede.
  const anchored = new Map<number, ChatMessage[]>()

  const anchorNotice = (message: ChatMessage): boolean => {
    const anchor = receiptDrop.noticeAnchors.get(message.id)
    const slot = anchor === undefined ? undefined : refreshedBySource.get(anchor)?.rowId

    if (slot === undefined) {
      return false
    }

    if (windowKeepsUnstoredRow(message)) {
      anchored.set(slot, [...(anchored.get(slot) ?? []), message])
    }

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

  const freshReplacedBoundaries = new Set<number>()

  const place = (messages: ChatMessage[], fresh: boolean): ChatMessage[] => {
    let pending: ChatMessage[] = []

    for (const message of messages) {
      const sourceIds = transcriptRowIds(message)
      const folded = !message.compactionBoundary && sourceIds.length ? refreshedBySource.get(sourceIds[0]) : undefined

      // A completed live reply is addressed by its final row; hydration can
      // fold that row into an earlier tool bubble. Give both the fold's slot,
      // so the fresh copy replaces the live one without losing its leading rows.
      const covered =
        !fresh &&
        !message.compactionBoundary &&
        isAddressedByItsFinalRow(message) &&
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

      if (message.compactionBoundary) {
        placeBoundaryInSlot(byRowId, freshReplacedBoundaries, rowId, message, pending, fresh)
        pending = []

        continue
      }

      if (!fresh && existing?.message) {
        pending = []

        continue
      }

      // The fresh page replaces the row; keep the window's leading rows when
      // the page brought none of its own for it, and keep any co-located boundaries.
      const leading = fresh && existing && pending.length === 0 ? existing.leading : pending
      byRowId.set(rowId, { boundaries: existing?.boundaries ?? [], leading, message })
      pending = []
    }

    return pending
  }

  const rawPreviousTrailing = place(
    cut.window.filter(message => !anchorNotice(message) && !noLongerStored(message)),
    false
  )

  const refreshedTrailing = place(freshRows, true)

  const stored = [...byRowId.entries()]
    .sort(([left], [right]) => {
      const [leftLowest, leftAhead] = placeOf(left)
      const [rightLowest, rightAhead] = placeOf(right)

      return leftLowest - rightLowest || rightAhead - leftAhead
    })
    .flatMap(([rowId, { boundaries, leading, message }]) => [
      ...leading,
      ...boundaries,
      ...withoutLiveTurnsThePageStores(anchored.get(rowId) ?? [], refreshedTail),
      ...(message ? [message] : [])
    ])

  const previousTrailing = withoutLiveTurnsThePageStores(rawPreviousTrailing, [...stored, ...refreshedTrailing])

  // A notice whose anchor row the page dropped after all still stays on screen.
  const unplaced = [...anchored.entries()].filter(([rowId]) => !byRowId.has(rowId)).flatMap(([, notices]) => notices)

  return [...stored, ...refreshedTrailing, ...previousTrailing, ...unplaced]
}

// On reload the prompt can lose its row id until the resubmission is stored.
// Only fall back to text at the same turn boundary, never to answer text alone.
function refreshedPromptIndex(messages: ChatMessage[], previous: ChatMessage[], user: number) {
  const prompt = previous[user]
  // Local notices between turns have no counterpart on the stored page.
  let before = user - 1
  while (before >= 0 && isLocalSystemNotice(previous[before])) {
    before--
  }
  const boundary = previous[before]?.rowId
  const ids = heldSubmissionIds(prompt)

  return messages.findIndex((row, i) => {
    if (row.role !== 'user') {
      return false
    }
    if (ids.length) {
      const stored = heldSubmissionIds(row)
      if (stored.length) {
        return stored.some(id => ids.includes(id))
      }
    }
    if (prompt.rowId !== undefined) {
      return row.rowId === prompt.rowId
    }
    const anchored = before < 0 ? i === 0 : boundary !== undefined && messages[i - 1]?.rowId === boundary
    return anchored && chatMessageText(row) === chatMessageText(prompt)
  })
}

// A stored tool round can include narration before the call. Only prose
// after the call is an answer that supersedes the settled local stream.
function completeToolRound(stored: ChatMessage, live: ChatMessage): ChatMessage | undefined {
  const call = stored.parts.findLast(part => part.type === 'tool-call')

  if (!call || replyAfterLastTool(stored).trim()) {
    return
  }

  if (live.parts.some(part => part.type === 'tool-call')) {
    const sameCall = live.parts.some(part => part.type === 'tool-call' && part.toolCallId === call.toolCallId)

    if (!call.toolCallId || !sameCall) {
      return
    }

    // Do not prepend narration the stream already contains.
    if (chatMessageText(live).trim().startsWith(chatMessageText(stored).trim())) {
      return live
    }
  }

  return { ...live, parts: concatPartsByToolCall(stored.parts, live.parts) }
}

// Rewinding a later turn rebinds survivor rowIds, not their old receipts.
// Within an unchanged folded turn the receipt still names its final row.
function branchReplyRowId(reply: ChatMessage) {
  const { persistedTurn, rowId } = reply

  if (rowId !== undefined && persistedTurn && !persistedTurn.row_ids.includes(rowId)) {
    return rowId
  }

  return persistedTurn?.final_assistant_row_id ?? rowId
}

function refreshedBranch(
  messages: ChatMessage[],
  previous: ChatMessage[],
  user: number,
  latest: ChatMessage
): { anchor: ChatMessage; answer: ChatMessage } | undefined {
  const finalId = branchReplyRowId(latest)
  const stored = messages.find(
    row =>
      row === latest || (finalId !== undefined && row.role === 'assistant' && transcriptRowIds(row).includes(finalId))
  )

  if (stored) {
    return { anchor: stored, answer: stored }
  }

  // A missing durable answer may have been rewound. Only a settled stream
  // without a receipt can be ahead of the stored page.
  if (finalId !== undefined || user < 0 || latest.pending || latest.interim || latest.error) {
    return
  }

  const text = chatMessageText(latest).trim()
  const index = refreshedPromptIndex(messages, previous, user)

  if (!text || index < 0) {
    return
  }

  const reply = messages[index + 1]

  if (reply?.role === 'assistant' && chatMessageText(reply).trim() === text) {
    return { anchor: reply, answer: reply }
  }

  if (latest.durableComplete || latest !== previous.findLast(row => !isLocalSystemNotice(row))) {
    return
  }

  if (!reply) {
    return { anchor: messages[index], answer: latest }
  }

  if (reply === messages.at(-1) && reply.role === 'assistant' && !reply.error) {
    const answer = completeToolRound(reply, latest)

    if (answer) {
      return { anchor: reply, answer }
    }
  }
}

/** Storage keeps only the latest answer. Its alternatives and the reader's selection live in this window. */
export function graftRefreshedTailOntoBackfill(page: ChatMessage[], held: ChatMessage[]): ChatMessage[] {
  const previous = withCurrentRowIds(held, page)
  const refreshedTail = withOpeningReplyJoined(page, previous)

  if (!refreshedTail.length || !previous.some(message => message.branchGroupId)) {
    return graftTail(refreshedTail, previous)
  }

  const groups = new Map<string, { user: number; replies: ChatMessage[] }>()
  let user = -1

  for (const [index, message] of previous.entries()) {
    if (message.role === 'user') {
      user = index
    } else if (message.role === 'assistant' && message.branchGroupId) {
      const group = groups.get(message.branchGroupId) ?? { user, replies: [] }

      group.replies.push(message)
      groups.set(message.branchGroupId, group)
    }
  }

  // Older alternatives must not anchor the page or lend tools to the new answer.
  const current = previous.filter(
    row => row.role !== 'assistant' || !row.branchGroupId || groups.get(row.branchGroupId)?.replies.at(-1) === row
  )
  const messages = graftTail(refreshedTail, current)
  const present = new Set(messages.map(row => row.id))
  const restore = new Map<ChatMessage, ChatMessage[]>()

  for (const [branchGroupId, { user, replies }] of groups) {
    if (replies.length < 2) {
      continue
    }

    const latest = replies.at(-1)!
    const match = refreshedBranch(messages, previous, user, latest)

    if (!match) {
      continue
    }

    const { anchor, answer } = match
    // The stream can emit narration as a separate interim row. Hydration
    // folds it into the tool turn; it isn't another answer to switch to.
    const siblings = replies.filter(reply => reply !== latest && !reply.interim && !present.has(reply.id))

    // A prompt-only page ends before the answer, so keep the prompt too.
    if (anchor.role === 'user') {
      siblings.unshift(anchor)
    }

    // The reader can have the narration open; it folded into this answer, so this answer is the one to show.
    const earlierOpen = replies.some(reply => reply !== latest && !reply.interim && !reply.hidden)
    const hidden = latest.hidden && earlierOpen

    siblings.push(answer === latest && hidden === latest.hidden ? latest : { ...answer, branchGroupId, hidden })
    restore.set(anchor, siblings)
  }

  return restore.size ? messages.flatMap(row => restore.get(row) ?? row) : messages
}

function graftTail(refreshedTail: ChatMessage[], previous: ChatMessage[]): ChatMessage[] {
  if (refreshedTail.length === 0 || previous.length === 0) {
    return refreshedTail
  }

  // The first rendered message can be a page-local tool fold whose id is not
  // durable. Anchor on the first shared persisted row anywhere in the page.
  const refreshedDurableKeys = new Set(
    refreshedTail.flatMap(message => {
      const key = durableMessageKey(message)

      return key === undefined ? [] : [key]
    })
  )

  const firstDurable = refreshedTail.find(message => message.rowId !== undefined)
  const firstKey = firstDurable === undefined ? undefined : durableMessageKey(firstDurable)
  const anchor = firstKey === undefined ? -1 : previous.findIndex(message => durableMessageKey(message) === firstKey)
  const anchorRowId = firstDurable?.rowId

  // A hit on the first row, or a hit after a prefix whose stored ids are all
  // earlier, is the backfill anchor. A hit further down on a row that was
  // glued on late is not: the prefix is newer than the match.
  const prefixIsEarlier =
    anchor > 0 &&
    anchorRowId !== undefined &&
    previous
      .slice(0, anchor)
      .every(
        message =>
          message.rowId === undefined ||
          message.rowId < anchorRowId ||
          (message.rowId === anchorRowId && Boolean(message.compactionBoundary) && !firstDurable?.compactionBoundary)
      )

  if (anchor === 0) {
    return retainCompletedTurnTools(refreshedTail, previous)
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
    const refreshedIds = new Set(refreshedTail.map(message => message.id))

    const prefix = previous
      .slice(0, anchor)
      .filter(message => message.rowId !== undefined || !refreshedIds.has(message.id))

    return retainCompletedTurnTools(prefix.length ? [...prefix, ...refreshedTail] : refreshedTail, previous)
  }

  const refreshedIds = new Set(refreshedTail.map(message => message.id))

  if (firstDurable === undefined) {
    const firstSynthetic = refreshedTail.find(message => isDurableSyntheticId(message.id))
    const syntheticAnchor =
      firstSynthetic === undefined ? -1 : previous.findIndex(message => message.id === firstSynthetic.id)

    if (syntheticAnchor === 0) {
      return retainCompletedTurnTools(refreshedTail, previous)
    }

    if (syntheticAnchor > 0) {
      const prefix = previous.slice(0, syntheticAnchor)

      if (prefix.every(message => !refreshedIds.has(message.id))) {
        return retainCompletedTurnTools([...prefix, ...refreshedTail], previous)
      }
    }
  }

  // The page already contains everything on screen, including a live row the
  // tail really did cover. Take the page. This is what keeps a finished reply
  // through a long tool turn.
  if (pageCoversWindow(previous, refreshedIds, refreshedDurableKeys)) {
    return retainCompletedTurnTools(refreshedTail, previous)
  }

  return retainCompletedTurnTools(mergeOverlappingTail(previous, refreshedTail), previous)
}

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
): () => Promise<ChatMessage[] | null> {
  let state = page ? tailStateFromPage(page) : undefined

  return async () => {
    if (!state?.possiblyTruncated) {
      return null
    }

    const usedCursor = Boolean(state.nextCursor)
    const older = state.nextCursor
      ? await getOlderSessionMessages(storedSessionId, scope, state.nextOffset, undefined, state.nextCursor)
      : await getOlderSessionMessages(storedSessionId, scope, state.nextOffset)
    state = tailStateFromPage(older, undefined, usedCursor ? state.nextOffset : undefined)

    if (older.messages.length === 0 && !state.possiblyTruncated) {
      return null
    }

    return toChatMessages(older.messages)
  }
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
  /** Rows per page, when the usual page is not enough. */
  limit?: number
}

/**
 * Page size for a transcript that starts mid-turn: large enough to reach the prompt of nearly every
 * turn in one read. Each further page costs another round trip and another layout of the turn.
 */
const TURN_START_PAGE_ROWS = 360

export function olderPageRows(held: readonly ChatMessage[]): number | undefined {
  return held.some(message => message.role === 'user' && !message.hidden) ? undefined : TURN_START_PAGE_ROWS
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
        ? await getOlderSessionMessages(storedSessionId, tail.profile, tail.nextOffset, request.limit, tail.nextCursor)
        : await getOlderSessionMessages(
            storedSessionId,
            tail.profile,
            tail.nextOffset,
            ...(request.limit ? [request.limit] : [])
          )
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
    const nextTail = transcriptTailState(storedSessionId, profile) ?? tail
    const olderRows = nextTail.possiblyTruncated ? page.messages : unhideOpeningUserRows(page.messages)
    const added = request.applyOlderPage(toChatMessages(olderRows)) !== false
    // The same rows as the page before is a backend repeating itself.
    const pageRows = page.messages.map(row => row.row_id ?? row.id).join(',')
    const repeated = pageRows === previousPage
    previousPage = pageRows
    tail = nextTail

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
