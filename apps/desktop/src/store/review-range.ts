import { atom } from 'nanostores'

import type { HermesReviewSnapshot, HermesReviewTargetMode } from '@/global'
import { desktopGit, desktopGitFor, type GitOwnerRoute } from '@/lib/desktop-git'

import { isPrimaryRegistryRoute } from './gateway-shared-route'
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
 *  only the create's route names a remote gateway then; a route on this window's primary socket,
 *  or a bare profile, is this window's own git. Never the pane's or another chat's owner. */
export function turnGitOwner(runtimeId: string, createOwner: SessionOwnerScope): ReviewGitOwner {
  if (runtimeSessionOwner(runtimeId)) {
    return runtimeGitOwner(runtimeId)
  }

  return createOwner &&
    typeof createOwner === 'object' &&
    createOwner.connectionId &&
    !isPrimaryRegistryRoute(createOwner.connectionId, createOwner.profile)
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
  replyId?: string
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
  /** Immutable ends: a tree or commit id, and an id or HEAD. */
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

/** What a re-resolve of a pinned ref found: it moved (and maybe its merge base did), or it is gone. */
export type ReviewPinDrift = { gone: true } | { gone: false; sha: string; target: string }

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

/** A turn started in `owner`'s `cwd`: open its record and snapshot the tree it starts from. */
export function beginReviewTurn(runtimeId: string, cwd: string, prompt: string, owner: ReviewGitOwner): void {
  const id = `turn-${(turnSeq += 1)}`
  const label = prompt.replace(/\s+/g, ' ').trim().slice(0, PROMPT_LABEL_CHARS)
  const kept = $reviewTurnRecords.get().slice(-(MAX_REVIEW_TURN_RECORDS - 1))

  openTurnByRuntime.set(runtimeId, id)
  $reviewTurnRecords.set([...kept, { cwd, id, owner, runtimeId, prompt: label, start: null, startedAt: Date.now() }])
  startByTurn.set(
    id,
    snapshotOf(owner, cwd).then(start => patchTurn(id, { start }))
  )
}

/** The runtime's turn settled: snapshot where it ended (after its start snapshot, never before). */
export function endReviewTurn(runtimeId: string, replyId?: string): Promise<void> {
  const id = openTurnByRuntime.get(runtimeId)
  const record = id ? $reviewTurnRecords.get().find(candidate => candidate.id === id) : undefined

  openTurnByRuntime.delete(runtimeId)

  if (!id || !record) {
    return Promise.resolve()
  }

  const started = startByTurn.get(id) ?? Promise.resolve()

  startByTurn.delete(id)

  return started.then(async () => patchTurn(id, { replyId, end: await snapshotOf(record.owner, record.cwd) }))
}

/** Old transcript actions must never fall back to the current working tree. */
export function recordedTurnForMessage(
  records: readonly ReviewTurnRecord[],
  runtimeId: null | string,
  cwd: null | string,
  replyId: string
): ReviewTurnPin | null {
  const matches = records.filter(r => r.runtimeId === runtimeId && r.cwd === cwd && r.replyId === replyId)
  const record = matches.length === 1 ? matches[0] : null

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
