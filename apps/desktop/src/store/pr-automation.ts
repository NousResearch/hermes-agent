// PR automation in the review pane: the repository-governed "merge when ready"
// request and the per-chat review watch.
//
// Authority: GitHub owns auto-merge state, so every write is followed by a read
// back and the UI shows only what GitHub returned. The review watch is this
// window's own opt-in intent: it lives in memory, bound to the chat that armed
// it, polls only while Desktop is open and stops itself on a base change, a
// closed PR or a spent budget. It never sends, pushes or posts; a draft waits
// for the user.

import { atom } from 'nanostores'

import type { HermesPrMergeMethod, HermesPrMergePolicy, HermesPrReviewFeedback } from '@/global'
import { desktopGit } from '@/lib/desktop-git'
import {
  armWatch,
  type PrFeedbackWatch,
  type PrRepairDraft,
  resumeWatch,
  stepWatch,
  type TrustedAssociation
} from '@/lib/pr-feedback-watch'

import { reviewRepoCwd } from './review'

export const PR_WATCH_POLL_MS = 60_000

export interface PrWatchEntry {
  chatTarget: string
  cwd: string
  drafts: PrRepairDraft[]
  error: null | string
  lastCheckedAt: number
  number: number
  url: string
  watch: PrFeedbackWatch
}

const EMPTY_POLICY: HermesPrMergePolicy = { ghReady: false, pr: null, repo: null }

export const $prMergePolicy = atom<HermesPrMergePolicy>(EMPTY_POLICY)
export const $prMergeBusy = atom(false)
export const $prWatches = atom<Record<string, PrWatchEntry>>({})

let policySeq = 0
let pollTimer: ReturnType<typeof setInterval> | null = null

export const prWatchKey = (chatTarget: string, cwd: string, number: number) =>
  `${chatTarget}\u0000${cwd}\u0000${number}`

function reviewBridge() {
  return desktopGit()?.review ?? null
}

// ── Merge when ready ─────────────────────────────────────────────────────────

export async function refreshMergePolicy(number: null | number | undefined): Promise<void> {
  const seq = (policySeq += 1)
  const cwd = reviewRepoCwd()
  const review = reviewBridge()

  if (!cwd || !review?.mergePolicy || !number) {
    $prMergePolicy.set(EMPTY_POLICY)

    return
  }

  try {
    const policy = await review.mergePolicy(cwd, number)

    if (seq === policySeq) {
      $prMergePolicy.set(policy)
    }
  } catch {
    if (seq === policySeq) {
      $prMergePolicy.set(EMPTY_POLICY)
    }
  }
}

async function writeAutoMerge(write: () => Promise<HermesPrMergePolicy>): Promise<HermesPrMergePolicy> {
  $prMergeBusy.set(true)
  policySeq += 1

  try {
    const verified = await write()

    $prMergePolicy.set(verified)

    return verified
  } finally {
    $prMergeBusy.set(false)
  }
}

/** Ask GitHub to merge at `headSha` with `method` once its rules pass. Resolves
 *  with the state GitHub reports afterwards; rejects with GitHub's reason. */
export async function requestAutoMerge(method: HermesPrMergeMethod, headSha: string): Promise<HermesPrMergePolicy> {
  const cwd = reviewRepoCwd()
  const review = reviewBridge()
  const number = $prMergePolicy.get().pr?.number

  if (!cwd || !review?.enableAutoMerge || !number) {
    throw new Error('No pull request to update')
  }

  const verified = await writeAutoMerge(() => review.enableAutoMerge(cwd, { headSha, method, number }))

  if (!verified.pr?.autoMerge) {
    throw new Error('GitHub did not record the auto-merge request')
  }

  return verified
}

export async function revokeAutoMerge(): Promise<HermesPrMergePolicy> {
  const cwd = reviewRepoCwd()
  const review = reviewBridge()
  const number = $prMergePolicy.get().pr?.number

  if (!cwd || !review?.disableAutoMerge || !number) {
    throw new Error('No pull request to update')
  }

  const verified = await writeAutoMerge(() => review.disableAutoMerge(cwd, { number }))

  if (verified.pr?.autoMerge) {
    throw new Error('GitHub still reports auto-merge as on')
  }

  return verified
}

// ── Review watch ─────────────────────────────────────────────────────────────

function patchWatch(key: string, patch: (entry: PrWatchEntry) => PrWatchEntry | null): void {
  const current = $prWatches.get()
  const entry = current[key]

  if (!entry) {
    return
  }

  const next = { ...current }
  const updated = patch(entry)

  if (updated) {
    next[key] = updated
  } else {
    delete next[key]
  }

  $prWatches.set(next)
  syncPollTimer()
}

async function readFeedback(cwd: string, number: number): Promise<HermesPrReviewFeedback> {
  const review = reviewBridge()

  if (!review?.feedback) {
    throw new Error('This backend cannot read pull request reviews')
  }

  return review.feedback(cwd, number)
}

/** Arm the watch for `chatTarget` on the PR open in the pane. Reviews already
 *  on the PR are treated as seen. */
export async function armPrWatch(
  chatTarget: string,
  pr: { number: number; url: string },
  options: { budget?: number; trusted?: TrustedAssociation[] } = {}
): Promise<string> {
  const cwd = reviewRepoCwd()

  if (!cwd) {
    throw new Error('No repository for this chat')
  }

  const snapshot = await readFeedback(cwd, pr.number)
  const watch = armWatch(snapshot, options)

  if (!watch) {
    throw new Error('GitHub did not return an open pull request')
  }

  const key = prWatchKey(chatTarget, cwd, pr.number)

  $prWatches.set({
    ...$prWatches.get(),
    [key]: {
      chatTarget,
      cwd,
      drafts: [],
      error: null,
      lastCheckedAt: Date.now(),
      number: pr.number,
      url: pr.url,
      watch
    }
  })
  syncPollTimer()

  return key
}

export function disarmPrWatch(key: string): void {
  patchWatch(key, () => null)
}

export function dismissRepairDraft(key: string, reviewId: string): void {
  patchWatch(key, entry => ({ ...entry, drafts: entry.drafts.filter(d => d.reviewId !== reviewId) }))
}

export async function resumePrWatch(key: string): Promise<void> {
  const entry = $prWatches.get()[key]

  if (!entry) {
    return
  }

  const snapshot = await readFeedback(entry.cwd, entry.number)

  patchWatch(key, current => ({ ...current, watch: resumeWatch(current.watch, snapshot) }))
}

/** One poll of one watch. Exported for the poll timer and for tests. */
export async function pollPrWatch(key: string, now = Date.now()): Promise<void> {
  const entry = $prWatches.get()[key]

  if (!entry || entry.watch.status !== 'watching') {
    return
  }

  try {
    const snapshot = await readFeedback(entry.cwd, entry.number)

    patchWatch(key, current => {
      const step = stepWatch(current.watch, snapshot, now)

      return {
        ...current,
        drafts: [...current.drafts, ...step.drafts],
        error: null,
        lastCheckedAt: now,
        watch: step.watch
      }
    })
  } catch (err) {
    patchWatch(key, current => ({
      ...current,
      error: err instanceof Error ? err.message : String(err),
      lastCheckedAt: now
    }))
  }
}

export async function pollPrWatches(): Promise<void> {
  await Promise.all(Object.keys($prWatches.get()).map(key => pollPrWatch(key)))
}

function syncPollTimer(): void {
  const active = Object.values($prWatches.get()).some(entry => entry.watch.status === 'watching')

  if (active && !pollTimer) {
    pollTimer = setInterval(() => void pollPrWatches(), PR_WATCH_POLL_MS)
  } else if (!active && pollTimer) {
    clearInterval(pollTimer)
    pollTimer = null
  }
}
