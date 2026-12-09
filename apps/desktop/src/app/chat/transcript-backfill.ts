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

import {
  dropPageFoldsCutByTheBoundary,
  dropPageRowsOfStoppedTurns,
  dropReceiptTurnsThePageHolds,
  swapPageRowsCutByTheBoundaryForLiveCopy
} from '@/app/chat/transcript-receipt-turns'
import { transcriptRowIds } from '@/app/session/hooks/use-session-actions/pending-turn-identity'
import { getOlderSessionMessages, getSessionMessages, type ProfileScope } from '@/hermes'
import { type ChatMessage, chatMessageText, toChatMessages } from '@/lib/chat-messages'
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
    olderPage.flatMap(message =>
      message.role === 'user' && message.submissionId ? [`user-${message.submissionId}`] : []
    )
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

const roleUidKey = (role: ChatMessage['role'], uid: string): string => `${role}:${uid}`

/** Unique non-empty backend `message_uid` values this message represents, in arrival order. */
export function transcriptMessageUids(message: ChatMessage): string[] {
  const uids: string[] = []

  const add = (value: string | undefined) => {
    const trimmed = typeof value === 'string' ? value.trim() : ''

    if (trimmed && !uids.includes(trimmed)) {
      uids.push(trimmed)
    }
  }

  add(message.messageUid)

  if (message.sourceMessageUids) {
    for (const uid of message.sourceMessageUids) {
      add(uid)
    }
  }

  return uids
}

function isUidMergeEligible(message: ChatMessage): boolean {
  return !message.pending && !message.interim && !message.error && message.persistedTurn?.complete !== false
}

/**
 * Uids that must be covered before another message may supersede `message`.
 * When hydration stamped `part.sourceMessageUid` on visible text/reasoning
 * parts, those visible source rows are required (so a WS `/compress` projection
 * that omits empty tool-call-only assistant rows still matches its REST-hydrated
 * counterpart via shared reply/narration uids, while a partial fold missing a
 * visible reply row is never dropped). Otherwise falls back to all uids on the
 * message.
 */
function requiredMessageUids(message: ChatMessage): string[] {
  const partUids: string[] = []

  for (const part of message.parts) {
    const trimmed = typeof part.sourceMessageUid === 'string' ? part.sourceMessageUid.trim() : ''

    if (trimmed && !partUids.includes(trimmed)) {
      partUids.push(trimmed)
    }
  }

  if (partUids.length) {
    const primary = typeof message.messageUid === 'string' ? message.messageUid.trim() : ''

    if (primary && !partUids.includes(primary)) {
      partUids.unshift(primary)
    }

    return partUids
  }

  return transcriptMessageUids(message)
}

/**
 * Same-role `message_uid` coverage: true when `candidate` and `target` share
 * `role`, both carry non-empty uids, and every required uid of `candidate` is
 * present on `target` (never matching on prose equality alone, and never
 * dropping a folded visible source row that `target` omits).
 */
export function sameRoleMessageUidMatch(candidate: ChatMessage, target: ChatMessage): boolean {
  if (candidate.role !== target.role) {
    return false
  }

  const candidateUids = requiredMessageUids(candidate)
  const targetUids = transcriptMessageUids(target)

  if (!candidateUids.length || !targetUids.length) {
    return false
  }

  const targetSet = new Set(targetUids)

  return candidateUids.every(uid => targetSet.has(uid))
}

function indexRoleUids(messages: ChatMessage[]): Set<string> {
  const uids = new Set<string>()

  for (const message of messages) {
    for (const uid of transcriptMessageUids(message)) {
      uids.add(roleUidKey(message.role, uid))
    }
  }

  return uids
}

function coveredByRoleUids(message: ChatMessage, roleUids: Set<string>): boolean {
  if (!isUidMergeEligible(message)) {
    return false
  }

  const uids = requiredMessageUids(message)

  return uids.length > 0 && uids.every(uid => roleUids.has(roleUidKey(message.role, uid)))
}

interface ExistingTranscriptIndex {
  rowIndices: Map<number, number>
  idIndices: Map<string, number>
  partRowIndices: Map<number, number>
  uidIndices: Map<string, number>
}

function buildExistingTranscriptIndex(existing: ChatMessage[]): ExistingTranscriptIndex {
  const rowIndices = new Map<number, number>()
  const idIndices = new Map<string, number>()
  // Part-level durable identity. Hydration folds a turn's tool rows and its
  // final reply into one bubble addressed by its FIRST source row
  // (message.rowId), while the final reply rides inside as a text part with
  // its own sourceRowId. Message-level matching alone misses that shared
  // final row and appends the fold next to the settled live bubble, so the
  // same reply renders twice (#123801).
  const partRowIndices = new Map<number, number>()
  // Compaction re-mints durable row ids while preserving backend message_uid.
  // Indexing role-scoped uids keeps carried turns anchored across rewrites.
  const uidIndices = new Map<string, number>()

  existing.forEach((message, index) => {
    if (message.rowId !== undefined) {
      rowIndices.set(message.rowId, index)
    }

    for (const part of message.parts) {
      if (part.sourceRowId !== undefined) {
        partRowIndices.set(part.sourceRowId, index)
      }
    }

    for (const uid of transcriptMessageUids(message)) {
      const key = roleUidKey(message.role, uid)

      if (!uidIndices.has(key)) {
        uidIndices.set(key, index)
      }
    }

    idIndices.set(message.id, index)
  })

  return { rowIndices, idIndices, partRowIndices, uidIndices }
}

// A fetched fold is only a duplicate when EVERY row (or message_uid) it
// carries is already held; one unheld row (narration beside a tool call) means
// dropping it would lose that content, so it is appended as before.
function findOlderMessageAnchor(message: ChatMessage, index: ExistingTranscriptIndex): number | undefined {
  const direct =
    (message.rowId !== undefined ? index.rowIndices.get(message.rowId) : undefined) ?? index.idIndices.get(message.id)

  if (direct !== undefined) {
    return direct
  }

  const rowAnchors = transcriptRowIds(message).map(row => index.rowIndices.get(row) ?? index.partRowIndices.get(row))

  if (rowAnchors.length && !rowAnchors.includes(undefined)) {
    // With a rowId the fold is addressed by its FIRST source row, the same key
    // hydration uses. Without one its part rows are the only identity, and the
    // last of them is the turn's final reply — the row the settled live bubble
    // holds (#123801) — so preceding pending rows land before that bubble.
    return message.rowId !== undefined ? rowAnchors[0] : rowAnchors[rowAnchors.length - 1]
  }

  const uidAnchors = requiredMessageUids(message).map(uid => index.uidIndices.get(roleUidKey(message.role, uid)))

  if (!uidAnchors.length || uidAnchors.includes(undefined)) {
    return undefined
  }

  return message.messageUid !== undefined ? uidAnchors[0] : uidAnchors[uidAnchors.length - 1]
}

/**
 * When `pending` holds strictly older pre-compaction rows whose durable row ids
 * precede newer summary/rewritten rows in `existing[lastAnchor + 1 .. anchor - 1]`
 * (for example `/compress` calling `mergeOlderTranscriptPage(postCompress, preCompress)`),
 * insert `pending` before those newer rows so `[U1, A1, SUMMARY, U2', A2']` stays
 * in chronological order instead of placing `U1, A1` after `SUMMARY`.
 */
function pendingInsertionIndex(
  existing: ChatMessage[],
  pending: ChatMessage[],
  anchor: number,
  lastAnchor: number
): number {
  const pendingRowIds = pending.flatMap(transcriptRowIds)

  if (!pendingRowIds.length) {
    return anchor
  }

  const maxPendingRowId = Math.max(...pendingRowIds)
  const lowerBound = Math.max(0, lastAnchor + 1)
  let position = anchor

  while (position > lowerBound) {
    const leadingRowIds = transcriptRowIds(existing[position - 1])

    if (!leadingRowIds.length || Math.min(...leadingRowIds) <= maxPendingRowId) {
      break
    }

    position -= 1
  }

  return position
}

export function mergeOlderTranscriptPage(existing: ChatMessage[], olderPage: ChatMessage[]): ChatMessage[] {
  // Backfill only makes sense under an already-hydrated tail. An empty store
  // here means the session was swapped or wiped mid-fetch; prepending would
  // paint the older page as the whole conversation.
  if (existing.length === 0 || olderPage.length === 0) {
    return existing
  }

  const retired = retiredOptimisticUserIndices(existing, olderPage)
  const index = buildExistingTranscriptIndex(existing)

  // The offset counts backwards from the newest durable row. While a long
  // turn persists, an "older" page can overlap the cached tail AND extend
  // beyond its end. Position fresh rows by the shared anchors, not by the
  // page's requested direction.
  const insertions = new Map<number, ChatMessage[]>()
  let pending: ChatMessage[] = []
  let lastAnchor = -1

  for (const message of olderPage) {
    const anchor = findOlderMessageAnchor(message, index)

    if (anchor === undefined) {
      pending.push(message)

      continue
    }

    if (pending.length) {
      const insertAt = pendingInsertionIndex(existing, pending, anchor, lastAnchor)
      insertions.set(insertAt, [...(insertions.get(insertAt) ?? []), ...pending])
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

  for (let i = 0; i <= existing.length; i++) {
    const additions = insertions.get(i)

    if (additions) {
      merged.push(...additions)
    }

    if (i < existing.length && !retired.has(i)) {
      merged.push(existing[i])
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

function isNewerMessageAlreadyHeld(
  message: ChatMessage,
  existingRowIds: Set<number>,
  existingIds: Set<string>,
  existingPartRowIds: Set<number>,
  existingRoleUids: Set<string>
): boolean {
  if ((message.rowId !== undefined && existingRowIds.has(message.rowId)) || existingIds.has(message.id)) {
    return true
  }

  const sourceRows = transcriptRowIds(message)

  if (sourceRows.length > 0 && sourceRows.every(row => existingRowIds.has(row) || existingPartRowIds.has(row))) {
    return true
  }

  const sourceUids = requiredMessageUids(message)

  return sourceUids.length > 0 && sourceUids.every(uid => existingRoleUids.has(roleUidKey(message.role, uid)))
}

/**
 * Append a newer historical page to an open display window, skipping any
 * message already covered by durable row id, renderer id, folded part rows,
 * or same-role message_uid. Preserves reference identity when nothing new is appended.
 */
export function mergeNewerTranscriptPage(held: ChatMessage[], fetched: ChatMessage[]): ChatMessage[] {
  if (held.length === 0 || fetched.length === 0) {
    return held
  }

  const { existing, newerPage } = joinBoundaryToolResults(held, fetched)
  const existingRowIds = new Set<number>()
  const existingIds = new Set<string>()
  const existingPartRowIds = new Set<number>()
  const existingRoleUids = new Set<string>()

  for (const message of existing) {
    if (message.rowId !== undefined) {
      existingRowIds.add(message.rowId)
    }

    for (const part of message.parts) {
      if (part.sourceRowId !== undefined) {
        existingPartRowIds.add(part.sourceRowId)
      }
    }

    for (const uid of transcriptMessageUids(message)) {
      existingRoleUids.add(roleUidKey(message.role, uid))
    }

    existingIds.add(message.id)
  }

  const additions = newerPage.filter(
    message => !isNewerMessageAlreadyHeld(message, existingRowIds, existingIds, existingPartRowIds, existingRoleUids)
  )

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
 * is the transcript now on screen — a compaction rewrite or a different
 * session — and replaces the window.
 */
function pageCoversWindow(
  previous: ChatMessage[],
  refreshedIds: Set<string>,
  refreshedRowIds: Set<number>,
  refreshedRoleUids: Set<string>
): boolean {
  return previous.every(
    message =>
      (message.rowId !== undefined && refreshedRowIds.has(message.rowId)) ||
      refreshedIds.has(message.id) ||
      coveredByRoleUids(message, refreshedRoleUids)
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
function withoutLiveTurnsThePageStores(trailing: ChatMessage[], page: ChatMessage[]): ChatMessage[] {
  const stored = new Set(page.flatMap(message => (message.submissionId ? [`user-${message.submissionId}`] : [])))
  const start = trailing.findIndex(message => message.role === 'user' && stored.has(message.id))

  return start < 0 ? trailing : trailing.slice(0, start)
}

function resolveCoveredPreviousRowId(
  message: ChatMessage,
  refreshedBySource: Map<number, ChatMessage>
): number | undefined {
  const sourceIds = transcriptRowIds(message)
  const folded = sourceIds.length ? refreshedBySource.get(sourceIds[0]) : undefined

  // A completed live reply is addressed by its final row; hydration can
  // fold that row into an earlier tool bubble. Give both the fold's slot,
  // so the fresh copy replaces the live one without losing its leading rows.
  // Partial/live bubbles may still hold an uncommitted suffix.
  const covered =
    isUidMergeEligible(message) &&
    message.durableComplete !== false &&
    folded?.role === message.role &&
    sourceIds.every(id => refreshedBySource.get(id) === folded)

  return covered ? (folded?.rowId ?? message.rowId) : message.rowId
}

/**
 * Find already-placed `previous` slot(s) in `byRowId` whose same-role
 * `message_uid`s are all covered by a re-minted `freshMessage`. Replaces the
 * earliest matching slot in place (preserving chronological position with zero
 * duplication) and carries over any leading rows from merged slots.
 */
function claimPreviousUidSlot(
  freshMessage: ChatMessage,
  byRowId: Map<number, StoredRowSlot>,
  previousSlots: Set<number>
): { leading: ChatMessage[]; slot: number } | undefined {
  const freshUids = transcriptMessageUids(freshMessage)

  if (!freshUids.length) {
    return undefined
  }

  const freshUidSet = new Set(freshUids)
  const matchingSlots: number[] = []

  for (const [slot, entry] of byRowId.entries()) {
    if (!previousSlots.has(slot) || entry.message.role !== freshMessage.role || !isUidMergeEligible(entry.message)) {
      continue
    }

    const prevUids = requiredMessageUids(entry.message)

    if (prevUids.length > 0 && prevUids.every(uid => freshUidSet.has(uid))) {
      matchingSlots.push(slot)
    }
  }

  if (!matchingSlots.length) {
    return undefined
  }

  matchingSlots.sort((a, b) => a - b)
  const [primary, ...secondary] = matchingSlots
  const leading = [...(byRowId.get(primary)?.leading ?? [])]

  for (const extra of secondary) {
    leading.push(...(byRowId.get(extra)?.leading ?? []))
    byRowId.delete(extra)
    previousSlots.delete(extra)
  }

  previousSlots.delete(primary)

  return { leading, slot: primary }
}

function migrateAnchoredNotices(anchored: Map<number, ChatMessage[]>, fromSlot: number, toSlot: number): void {
  if (fromSlot === toSlot) {
    return
  }

  const moved = anchored.get(fromSlot)

  if (!moved) {
    return
  }

  anchored.set(toSlot, [...(anchored.get(toSlot) ?? []), ...moved])
  anchored.delete(fromSlot)
}

/**
 * Stored-id merge for a page that overlaps the window but does not anchor in
 * front of it. A row with no stored id travels with the next stored row after
 * it, so a page-local fold stays in front of the row it preceded. Rows with no
 * stored id after the last stored row stay at the end (page first, then live).
 */
function mergeOverlappingTail(previous: ChatMessage[], refreshedTail: ChatMessage[]): ChatMessage[] {
  // Compaction, rewind, or a different session arrives as new stored ids.
  // This function is the path that puts that page on screen.
  if (!sharesDurableRow(previous, refreshedTail)) {
    return refreshedTail
  }

  const refreshedIds = new Set(refreshedTail.map(message => message.id))
  const refreshedRoleUids = indexRoleUids(refreshedTail)
  const refreshedBySource = new Map<number, ChatMessage>()

  for (const message of refreshedTail) {
    for (const rowId of transcriptRowIds(message)) {
      refreshedBySource.set(rowId, message)
    }
  }

  const byRowId = new Map<number, StoredRowSlot>()
  const previousSlots = new Set<number>()
  // A turn the page holds whole is the page's to draw, whatever stored ids
  // its live rows managed to bind (see transcript-receipt-turns).
  const receiptDrop = dropReceiptTurnsThePageHolds(previous, refreshedTail)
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

  const place = (messages: ChatMessage[], fresh: boolean): ChatMessage[] => {
    let pending: ChatMessage[] = []

    for (const message of messages) {
      const rowId = fresh ? message.rowId : resolveCoveredPreviousRowId(message, refreshedBySource)

      if (rowId === undefined) {
        // The fresh page's copy of an unstored row wins over the window's.
        if (fresh || (!refreshedIds.has(message.id) && !coveredByRoleUids(message, refreshedRoleUids))) {
          pending.push(message)
        }

        continue
      }

      if (fresh) {
        const claimed = byRowId.has(rowId) ? undefined : claimPreviousUidSlot(message, byRowId, previousSlots)
        const targetSlot = claimed ? claimed.slot : rowId
        const existing = byRowId.get(targetSlot)
        const priorLeading = claimed ? claimed.leading : existing?.leading
        const leading = pending.length === 0 && priorLeading ? priorLeading : pending

        if (claimed) {
          migrateAnchoredNotices(anchored, rowId, targetSlot)
        }

        byRowId.set(targetSlot, { message, leading })
        previousSlots.delete(targetSlot)
        pending = []

        continue
      }

      if (byRowId.has(rowId)) {
        pending = []

        continue
      }

      byRowId.set(rowId, { message, leading: pending })
      previousSlots.add(rowId)
      pending = []
    }

    return pending
  }

  // A turn longer than the page: its live bubbles replace the page's partial copy.
  const cut = swapPageRowsCutByTheBoundaryForLiveCopy(receiptDrop.window, refreshedTail)

  const rawPreviousTrailing = place(
    cut.window.filter(message => !anchorNotice(message)),
    false
  )

  const freshRows = dropPageRowsOfStoppedTurns(previous, dropPageFoldsCutByTheBoundary(previous, cut.page))
  const refreshedTrailing = place(freshRows, true)

  const stored = [...byRowId.entries()]
    .sort((left, right) => left[0] - right[0])
    .flatMap(([rowId, { leading, message }]) => [...leading, ...(anchored.get(rowId) ?? []), message])

  const previousTrailing = withoutLiveTurnsThePageStores(rawPreviousTrailing, [...stored, ...refreshedTrailing])

  // A notice whose anchor row the page dropped after all still stays on screen.
  const unplaced = [...anchored.entries()].filter(([rowId]) => !byRowId.has(rowId)).flatMap(([, notices]) => notices)

  return [...stored, ...refreshedTrailing, ...previousTrailing, ...unplaced]
}

function findFirstDurableAnchor(previous: ChatMessage[], firstDurable: ChatMessage | undefined): number {
  if (firstDurable === undefined) {
    return -1
  }

  const byRowId = previous.findIndex(message => message.rowId === firstDurable.rowId)

  if (byRowId >= 0) {
    return byRowId
  }

  return previous.findIndex(message => isUidMergeEligible(message) && sameRoleMessageUidMatch(message, firstDurable))
}

export function graftRefreshedTailOntoBackfill(refreshedTail: ChatMessage[], previous: ChatMessage[]): ChatMessage[] {
  if (refreshedTail.length === 0 || previous.length === 0) {
    return refreshedTail
  }

  // The first rendered message can be a page-local tool fold whose id is not
  // durable. Anchor on the first shared persisted row anywhere in the page,
  // falling back to same-role message_uid when compaction re-minted row ids.
  const refreshedRowIds = durableRowIds(refreshedTail)
  const refreshedRoleUids = indexRoleUids(refreshedTail)
  const firstDurable = refreshedTail.find(message => message.rowId !== undefined)
  const anchor = findFirstDurableAnchor(previous, firstDurable)

  if (anchor === 0) {
    return retainCompletedTurnTools(refreshedTail, previous)
  }

  const anchorRowId = anchor > 0 ? (previous[anchor].rowId ?? firstDurable?.rowId) : undefined

  // A hit on the first row, or a hit after a prefix whose stored ids are all
  // earlier (and not already covered by the refreshed tail), is the backfill
  // anchor. A hit further down on a row that was glued on late is not: the
  // prefix is newer than the match.
  const prefixIsEarlier =
    anchor > 0 &&
    anchorRowId !== undefined &&
    previous
      .slice(0, anchor)
      .every(
        message =>
          message.rowId === undefined ||
          (message.rowId < anchorRowId &&
            !refreshedRowIds.has(message.rowId) &&
            !coveredByRoleUids(message, refreshedRoleUids))
      )

  const refreshedIds = new Set(refreshedTail.map(message => message.id))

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
    const prefix = previous
      .slice(0, anchor)
      .filter(
        message =>
          message.rowId !== undefined ||
          (!refreshedIds.has(message.id) && !coveredByRoleUids(message, refreshedRoleUids))
      )

    return retainCompletedTurnTools(prefix.length ? [...prefix, ...refreshedTail] : refreshedTail, previous)
  }

  // The page already contains everything on screen, including a live row the
  // tail really did cover. Take the page. This is what keeps a finished reply
  // through a long tool turn.
  if (pageCoversWindow(previous, refreshedIds, refreshedRowIds, refreshedRoleUids)) {
    return retainCompletedTurnTools(refreshedTail, previous)
  }

  return retainCompletedTurnTools(mergeOverlappingTail(previous, refreshedTail), previous)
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

  const previousRoleUids = indexRoleUids(previous)

  const sharesPrevious = (messages: ChatMessage[]) =>
    messages.some(
      message =>
        (message.rowId !== undefined && previousRowIds.has(message.rowId)) ||
        coveredByRoleUids(message, previousRoleUids)
    )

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

    extended = [...older, ...extended]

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
