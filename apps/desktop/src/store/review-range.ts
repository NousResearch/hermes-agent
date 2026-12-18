import { atom } from 'nanostores'

import { renderedRowIds } from '@/components/assistant-ui/thread/row-keys'
import type { HermesReviewSnapshot, HermesReviewTargetMode } from '@/global'
import { storedRendererRow } from '@/lib/chat-messages/stored-ids'
import type { ChatMessage } from '@/lib/chat-messages/types'
import { renderedReplyId, toRuntimeMessage } from '@/lib/chat-runtime'
import { desktopGit, desktopGitFor, type GitOwnerRoute } from '@/lib/desktop-git'

import type { SessionOwnerScope } from './session-request-router'
import { runtimeSessionOwner } from './session-runtime-owners'

// Pinned Review comparisons: one past turn, or the work since a chosen base.
//
// A turn is bounded by two snapshots of its repository's working tree (tracked +
// untracked), taken when the turn starts and when it settles. Each snapshot is a
// git tree id written without touching the user's index, refs or files, so the
// range shows exactly that turn's interval — its mid-turn commits and its
// uncommitted edits, nothing from the turns before or after. Nothing references
// those trees, so git's own gc eventually prunes them; Review then says the range
// is unavailable instead of showing anything else. The record list is bounded and
// lives only in this window (a reload starts it empty).
//
// A chosen base resolves to an immutable commit id when it is picked; the ref is
// re-resolved on every refresh only to DISCLOSE that it moved, never to change the
// pinned comparison behind the user's back.
//
// Every record and pin carries the machine that owns its checkout: two gateways can
// each have a repository at the same absolute path, so the path alone never names
// one. Snapshots, lists, diffs and re-resolves go to that owner's git only, never
// this window's or another gateway's.

/** The gateway whose git owns a checkout; null is this window's own git (the local or
 *  primary backend). */
export type ReviewGitOwner = GitOwnerRoute | null

/** The git that owns `owner`'s checkouts. Another gateway's checkout is only ever read
 *  through that gateway: undefined when it is unreachable, never another machine's git. */
export const reviewGitFor = (owner: ReviewGitOwner): ReturnType<typeof desktopGit> =>
  owner ? desktopGitFor(owner) : desktopGit()

/** The machine a runtime's own events proved it runs on (a bare profile pool is local). */
export function runtimeGitOwner(runtimeId: null | string | undefined): ReviewGitOwner {
  const owner = runtimeSessionOwner(runtimeId)

  return owner && typeof owner === 'object' && owner.connectionId
    ? { connectionId: owner.connectionId, profile: owner.profile }
    : null
}

/** The machine a turn runs on, bound when it starts: its runtime's event-proven owner, else the
 *  route its create dialled. A fresh chat's first turn starts before any of its events arrive, so
 *  preserve the create's explicit machine ID even when its transport uses the primary socket.
 *  The later event names that same registry machine, not a bare window-local route. */
export function turnGitOwner(runtimeId: string, createOwner: SessionOwnerScope): ReviewGitOwner {
  if (runtimeSessionOwner(runtimeId)) {
    return runtimeGitOwner(runtimeId)
  }

  return createOwner && typeof createOwner === 'object' && createOwner.connectionId
    ? { connectionId: createOwner.connectionId, profile: createOwner.profile }
    : null
}

export const sameGitOwner = (a: ReviewGitOwner | undefined, b: ReviewGitOwner | undefined): boolean =>
  (a ?? null) === (b ?? null) || (Boolean(a && b) && a!.connectionId === b!.connectionId && a!.profile === b!.profile)

/** One key per (machine, checkout path). */
export const reviewRepoKey = (owner: ReviewGitOwner, cwd: null | string): string =>
  owner ? `${owner.connectionId}::${owner.profile}::${cwd ?? ''}` : (cwd ?? '')

/** Turns kept per window, across every repository (oldest dropped first). */
export const MAX_REVIEW_TURN_RECORDS = 40
const PROMPT_LABEL_CHARS = 80

export interface ReviewTurnRecord {
  runtimeId: string
  /** The stored chat the turn settled in (null while a new chat had none yet). */
  conversation?: null | string
  /** The reply's renderer id when it settled: a live id, matched only while that bubble is on screen. */
  replyId?: string
  /** The durable rows the settled reply stands for (its tool-only tail included). They survive the
   *  live → stored re-key, a remount and a settle that happened off screen; the renderer id does not. */
  replyRows?: readonly number[]
  id: string
  cwd: string
  /** The machine the turn ran on, bound when it started. */
  owner: ReviewGitOwner
  /** The prompt that started the turn, trimmed for a one-line label. */
  prompt: string
  startedAt: number
  /** Null when the start could not be snapshotted (off a repo, past the bounds). */
  start: HermesReviewSnapshot | null
  /** Undefined while the turn runs; null when the settle snapshot failed. */
  end?: HermesReviewSnapshot | null
}

interface PinBase {
  cwd: string
  owner: ReviewGitOwner
  /** Immutable ends: tree or commit ids, never a moving name like HEAD. */
  base: string
  head: string
}

export interface ReviewTurnPin extends PinBase {
  kind: 'turn'
  turnId: string
  prompt: string
  /** HEAD at the turn's start and settle; different when it committed mid-turn. */
  startHead: null | string
  endHead: null | string
  /** The tree changed between the previous turn's settle and this turn's start:
   *  another writer (the user, another tool) edited files in between. Those edits
   *  are NOT in this range. */
  changedBefore: boolean
}

export interface ReviewTargetPin extends PinBase {
  kind: 'target'
  ref: string
  mode: HermesReviewTargetMode
  /** The commit the ref named when it was pinned. */
  target: string
}

export type ReviewPin = ReviewTargetPin | ReviewTurnPin

/** What a re-resolve of a pinned ref found: the base, target and tip it would pin now (at least
 *  one differs from the pin), or that it is gone. */
export type ReviewPinDrift = { gone: true } | { gone: false; head: string; sha: string; target: string }

export const $reviewTurnRecords = atom<ReviewTurnRecord[]>([])
export const $reviewPin = atom<null | ReviewPin>(null)
/** The pinned range's objects are gone (git pruned a snapshot): nothing is listed in its place. */
export const $reviewPinUnavailable = atom(false)
export const $reviewPinDrift = atom<null | ReviewPinDrift>(null)

export const reviewPinSpec = (pin: ReviewPin): string => `${pin.base}..${pin.head}`

const openTurnByRuntime = new Map<string, string>()
const startByTurn = new Map<string, Promise<void>>()
let turnSeq = 0

function patchTurn(id: string, patch: Partial<ReviewTurnRecord>): void {
  $reviewTurnRecords.set($reviewTurnRecords.get().map(record => (record.id === id ? { ...record, ...patch } : record)))
}

async function snapshotOf(owner: ReviewGitOwner, cwd: string): Promise<HermesReviewSnapshot | null> {
  try {
    return (await reviewGitFor(owner)?.review?.snapshot?.(cwd)) ?? null
  } catch {
    return null
  }
}

/** How long a send waits for its turn's start snapshot before it goes without one. */
export const PRE_SUBMIT_SNAPSHOT_WAIT_MS = 1500

interface PreSubmitStart {
  cwd: null | string
  owner: ReviewGitOwner
  start: Promise<HermesReviewSnapshot | null>
}

/** Start snapshots taken before a send's prompt left, for the turn that send starts. */
const preSubmitStarts = new Map<string, PreSubmitStart>()

export interface PreSubmitTurnStart {
  /** Settles once the snapshot is in or its wait ran out; null when there is nothing to wait for. */
  ready: null | Promise<void>
  /** The send was refused or abandoned: no turn will bind this snapshot. */
  discard: () => void
  /** The send was retried on a recovered runtime: the snapshot belongs to that runtime's turn. */
  moveTo: (runtimeId: string) => void
}

/** A send is about to start a turn on `runtimeId` that has no start snapshot yet: a new chat learns
 *  its folder only after its prompt is on the wire, so a snapshot taken when the turn starts could
 *  already hold the turn's first edit. Snapshot `cwd` on `owner` now, before the prompt leaves, for
 *  that turn to bind when it starts. Past `waitMs`, or without a folder, the turn's start is
 *  unavailable: never a later snapshot, never another machine's. A turn that already started had its
 *  snapshot requested before the send, so there is nothing to take. */
export function snapshotTurnStartBeforeSubmit(
  runtimeId: string,
  cwd: null | string | undefined,
  owner: ReviewGitOwner,
  waitMs = PRE_SUBMIT_SNAPSHOT_WAIT_MS
): PreSubmitTurnStart {
  if (openTurnByRuntime.has(runtimeId)) {
    return { discard: () => undefined, moveTo: () => undefined, ready: null }
  }

  const folder = cwd?.trim() || null
  let timer: ReturnType<typeof setTimeout> | undefined

  const start = folder
    ? Promise.race([
        snapshotOf(owner, folder),
        new Promise<null>(resolve => {
          timer = setTimeout(() => resolve(null), waitMs)
        })
      ]).finally(() => clearTimeout(timer))
    : Promise.resolve(null)

  const entry: PreSubmitStart = { cwd: folder, owner, start }
  let key = runtimeId

  preSubmitStarts.set(key, entry)

  const discard = () => {
    if (preSubmitStarts.get(key) === entry) {
      preSubmitStarts.delete(key)
    }
  }

  return {
    discard,
    moveTo: next => {
      if (preSubmitStarts.get(key) === entry && next !== key) {
        discard()
        key = next
        preSubmitStarts.set(key, entry)
      }
    },
    ready: folder ? start.then(() => undefined) : null
  }
}

/** The snapshot a starting turn binds: the one its send took before the prompt left, when it was
 *  taken on this turn's machine and folder (anything else is unavailable), else a fresh one. */
function turnStartSnapshot(runtimeId: string, cwd: string, owner: ReviewGitOwner): Promise<HermesReviewSnapshot | null> {
  const primed = preSubmitStarts.get(runtimeId)

  if (!primed) {
    return snapshotOf(owner, cwd)
  }

  preSubmitStarts.delete(runtimeId)

  return primed.cwd === cwd && sameGitOwner(primed.owner, owner) ? primed.start : Promise.resolve(null)
}

/** A turn started in `owner`'s `cwd`: open its record and snapshot the tree it starts from. */
export function beginReviewTurn(runtimeId: string, cwd: string, prompt: string, owner: ReviewGitOwner): void {
  const id = `turn-${(turnSeq += 1)}`
  const label = prompt.replace(/\s+/g, ' ').trim().slice(0, PROMPT_LABEL_CHARS)
  const kept = $reviewTurnRecords.get().slice(-(MAX_REVIEW_TURN_RECORDS - 1))

  openTurnByRuntime.set(runtimeId, id)
  $reviewTurnRecords.set([...kept, { cwd, id, owner, runtimeId, prompt: label, start: null, startedAt: Date.now() }])
  startByTurn.set(
    id,
    turnStartSnapshot(runtimeId, cwd, owner).then(start => patchTurn(id, { start }))
  )
}

/** A message as the transcript renders it (assistant-ui's shape). */
export interface ReplyMessage {
  id: string
  role?: string
  content?: unknown
  metadata?: { custom?: Record<string, unknown> }
}

const rowList = (value: unknown): number[] =>
  Array.isArray(value) ? value.filter((row): row is number => typeof row === 'number' && Number.isInteger(row)) : []

/** The durable rows one rendered message stands for: its own and its parts' source rows, the stored
 *  row its renderer id was made from (a tool-only bubble has no other), and the non-prompt rows of a
 *  turn receipt it carries. Row ids only: never its text, position or time. */
export function replyRowsOf(message: ReplyMessage): number[] {
  const custom = message.metadata?.custom
  const prompts = new Set(rowList(custom?.turnUserRowIds))
  const named = storedRendererRow(message.id)

  const rows = [
    ...renderedRowIds(message),
    ...(named === undefined ? [] : [named]),
    ...rowList(custom?.turnRowIds).filter(row => !prompts.has(row))
  ]

  return [...new Set(rows)]
}

/** What a settled turn's reply is: the bubble the transcript renders it as (a tool-only tail folds
 *  into the bubble before it) and every durable row that bubble and its tail stand for. */
export function settledReply(
  messages: readonly ChatMessage[],
  conversation: null | string
): { conversation: null | string; id?: string; rows: number[] } {
  const id = renderedReplyId(messages)
  const start = id === undefined ? -1 : messages.findLastIndex(message => message.id === id)
  const group = start < 0 ? [] : messages.slice(start)

  return { conversation, id, rows: [...new Set(group.flatMap(message => replyRowsOf(toRuntimeMessage(message))))] }
}

/** The runtime's turn settled: snapshot where it ended (after its start snapshot, never before). */
export function endReviewTurn(
  runtimeId: string,
  reply: { conversation?: null | string; id?: string; rows?: readonly number[] } = {}
): Promise<void> {
  const id = openTurnByRuntime.get(runtimeId)
  const record = id ? $reviewTurnRecords.get().find(candidate => candidate.id === id) : undefined

  openTurnByRuntime.delete(runtimeId)
  // A send's start snapshot lives for the busy span it was taken in, never into a later turn.
  preSubmitStarts.delete(runtimeId)

  if (!id || !record) {
    return Promise.resolve()
  }

  const started = startByTurn.get(id) ?? Promise.resolve()

  startByTurn.delete(id)

  return started.then(async () =>
    patchTurn(id, {
      conversation: reply.conversation ?? null,
      replyId: reply.id,
      replyRows: reply.rows ?? [],
      end: await snapshotOf(record.owner, record.cwd)
    })
  )
}

/** The transcript a reply link is drawn in: its chat, the machine running it, and its folder. */
export interface ReplyScope {
  conversation: null | string
  cwd: null | string
  owner: ReviewGitOwner
  runtimeId: null | string
}

const inScope = (record: ReviewTurnRecord, scope: ReplyScope): boolean =>
  record.cwd === scope.cwd &&
  sameGitOwner(record.owner, scope.owner) &&
  (record.conversation ? record.conversation === scope.conversation : record.runtimeId === scope.runtimeId)

const replyIndexCache = new WeakMap<
  readonly ReplyMessage[],
  WeakMap<readonly ReviewTurnRecord[], Map<string, Map<string, ReviewTurnRecord>>>
>()

/** Each in-scope record's reply bubble: the LAST assistant message carrying any of its durable rows
 *  (one reply per turn, however hydration splits it), else, while its live bubble is still on screen,
 *  that renderer id. A message two records claim is nobody's. Cached per transcript and record list. */
function replyIndex(
  records: readonly ReviewTurnRecord[],
  scope: ReplyScope,
  messages: readonly ReplyMessage[]
): Map<string, ReviewTurnRecord> {
  const byRecords = replyIndexCache.get(messages) ?? new WeakMap()
  replyIndexCache.set(messages, byRecords)
  const byScope = byRecords.get(records) ?? new Map<string, Map<string, ReviewTurnRecord>>()
  byRecords.set(records, byScope)
  const scopeKey = JSON.stringify([scope.conversation, scope.cwd, scope.owner, scope.runtimeId])
  const cached = byScope.get(scopeKey)

  if (cached) {
    return cached
  }

  const lastByRow = new Map<number, number>()

  messages.forEach((message, index) => {
    if (message.role === 'assistant') {
      for (const row of replyRowsOf(message)) {
        lastByRow.set(row, index)
      }
    }
  })

  const index = new Map<string, ReviewTurnRecord>()
  const claimed = new Set<string>()

  for (const record of records) {
    if (!inScope(record, scope)) {
      continue
    }

    const at = Math.max(-1, ...(record.replyRows ?? []).map(row => lastByRow.get(row) ?? -1))

    const id =
      at >= 0
        ? messages[at]!.id
        : record.replyId && messages.some(message => message.id === record.replyId)
          ? record.replyId
          : undefined

    if (id === undefined) {
      continue
    }

    if (claimed.has(id)) {
      index.delete(id)
    } else {
      claimed.add(id)
      index.set(id, record)
    }
  }

  byScope.set(scopeKey, index)

  return index
}

/** The recorded turn whose reply is `messageId` in this transcript. Old transcript actions must never
 *  fall back to the current working tree. */
export function recordedTurnForMessage(
  records: readonly ReviewTurnRecord[],
  scope: ReplyScope,
  messages: readonly ReplyMessage[],
  messageId: string
): ReviewTurnPin | null {
  const record = replyIndex(records, scope, messages).get(messageId)

  return record && record.start?.tree !== record.end?.tree ? turnPin(record, records) : null
}

/** A settled turn's pin, or null when either end was not recorded. `changedBefore` compares its
 *  start with the previous recorded turn in the same repository. */
export function turnPin(record: ReviewTurnRecord, records: readonly ReviewTurnRecord[]): null | ReviewTurnPin {
  if (!record.start || !record.end) {
    return null
  }

  const index = records.findIndex(candidate => candidate.id === record.id)

  const previous = records
    .slice(0, Math.max(index, 0))
    .reverse()
    .find(candidate => candidate.cwd === record.cwd && sameGitOwner(candidate.owner, record.owner) && candidate.end)

  return {
    base: record.start.tree,
    changedBefore: Boolean(previous?.end && previous.end.tree !== record.start.tree),
    cwd: record.cwd,
    endHead: record.end.head,
    head: record.end.tree,
    kind: 'turn',
    owner: record.owner,
    prompt: record.prompt,
    startHead: record.start.head,
    turnId: record.id
  }
}

/** Settled turns recorded in `owner`'s `cwd`, newest first (running turns are not reviewable yet). */
export function settledTurnsIn(
  cwd: null | string,
  owner: ReviewGitOwner,
  records: readonly ReviewTurnRecord[]
): ReviewTurnRecord[] {
  return cwd
    ? records
        .filter(record => record.cwd === cwd && sameGitOwner(record.owner, owner) && record.end !== undefined)
        .reverse()
    : []
}
