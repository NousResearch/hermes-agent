import type { ReviewReadAccess } from '@hermes/shared/review-read-command'
import { atom, computed } from 'nanostores'

import { togglePaneReveal } from '@/components/pane-shell'
import { isNarrowViewport, isPaneVisible, revealTreePane } from '@/components/pane-shell/tree/store'
import type { HermesReviewFile, HermesReviewScope, HermesReviewShipInfo, HermesReviewTargetMode } from '@/global'
import { type ChatMessage, chatMessageText } from '@/lib/chat-messages'
import { isExcludedPath } from '@/lib/excluded-paths'
import { requestOneShot } from '@/lib/oneshot'
import { Codecs, persistentAtom } from '@/lib/persisted'
import { modeBound } from '@/store/interface-mode'

import { refreshRepoStatus, repoStatusForCwd } from './coding-status'
import { noteAreaClosed, recordFeatureUse } from './desktop-metrics'
import { stampSessionPrBranch } from './pull-requests'
import {
  $reviewPin,
  $reviewPinDrift,
  $reviewPinUnavailable,
  beginReviewTurn,
  endReviewTurn,
  reviewGitFor,
  type ReviewGitOwner,
  type ReviewPin,
  reviewPinSpec,
  reviewRepoKey,
  runtimeGitOwner,
  settledReply,
  turnGitOwner
} from './review-range'
import { $activeSessionId, $busy, $currentCwd, $selectedStoredSessionId, $sessions } from './session'
import { $focusedStoredSessionId } from './session-focus'
import { $runtimeSessionOwnersVersion, runtimeSessionOwner } from './session-runtime-owners'
import { $focusedWorkspaceCwd, $sessionStates, $sessionTiles, storedSessionCwd } from './session-states'
import { $workspaceChangeTick } from './workspace-events'

// State for the review pane: the working-tree changed-file list, the selected
// file's diff, and the git mutations (stage / unstage / revert). The active
// session's cwd is the repo; the pane reads git as the source of truth, the
// same bounded "re-probe on structural edges" model as the coding rail.
//
// Diff scope is selectable: 'uncommitted' (the review-before-commit default),
// 'branch' (committed work vs the trunk merge-base), and 'lastTurn' (everything
// since the current turn began, driven by the $reviewTurnBase HEAD capture).
// 'range' is a read-only comparison pinned to object ids ($reviewPin, see
// review-range.ts): one past turn, or the work since a chosen base. It is never
// restored on reload. Mutations and the commit/PR ship bar are uncommitted-only.

// Must match the review <Pane id> in desktop-controller (the forced-reveal
// event is addressed by pane id).
export const REVIEW_PANE_ID = 'review'

const OPEN_KEY = 'hermes.desktop.reviewOpen'
const COMMIT_DEFAULT_KEY = 'hermes.desktop.reviewCommitDefault'
const TREE_MODE_KEY = 'hermes.desktop.reviewTreeMode'
const SCOPE_KEY = 'hermes.desktop.reviewScope'
const SELECTED_KEY = 'hermes.desktop.reviewSelectedPath'
const REVIEW_REFRESH_DEBOUNCE_MS = 100
const SHIP_INFO_STALE_MS = 30_000

// Persisted so the pane stays open across reloads (like the other rail panes).
// Simple mode rests it closed without touching the preference; ⌘G still opens
// it for the session.
const $reviewOpenPref = persistentAtom(OPEN_KEY, false, Codecs.bool)

export const $reviewOpen = modeBound('reviewOpen', $reviewOpenPref, open => $reviewOpenPref.set(open))

// The split-button's remembered default action ('commit' | 'commitPush').
export type CommitAction = 'commit' | 'commitPush'

export const $reviewCommitDefault = persistentAtom<CommitAction>(COMMIT_DEFAULT_KEY, 'commit', {
  decode: raw => (raw === 'commitPush' ? 'commitPush' : 'commit'),
  encode: value => value
})

// Changed-file layout: a flat path list (VS Code's default) or a folder tree.
export type ReviewTreeMode = 'list' | 'tree'

export const $reviewTreeMode = persistentAtom<ReviewTreeMode>(TREE_MODE_KEY, 'tree', {
  decode: raw => (raw === 'list' ? 'list' : 'tree'),
  encode: value => value
})

export function toggleReviewTreeMode(): void {
  $reviewTreeMode.set($reviewTreeMode.get() === 'tree' ? 'list' : 'tree')
}

// Diff scope for the review pane. 'uncommitted' (staged+unstaged+untracked) is
// the review-before-commit default; 'branch' shows committed work vs the trunk
// merge-base; 'lastTurn' shows everything (committed + uncommitted) since the
// most recent turn began. Persisted like the tree-mode toggle.
export const $reviewScope = persistentAtom<HermesReviewScope>(SCOPE_KEY, 'uncommitted', {
  decode: raw => (raw === 'branch' || raw === 'lastTurn' ? raw : 'uncommitted'),
  encode: value => value
})

// HEAD sha per repo cwd, captured when the most recent turn started in that
// repo — the baseRef for the 'lastTurn' scope. Keyed by cwd so a pinned tile
// worktree or a background session gets its own baseline instead of inheriting
// the foreground cwd's. Empty until a turn has been observed for a given cwd.
//
// Normalization contract: keys are written from `state.cwd.trim()` at capture
// and read through `repoCwd()` (which trims too). Both sides ultimately carry
// the same gateway-reported absolute path for a given repo, so they match
// byte-for-byte; any other divergence (trailing slash, symlink, case) would
// silently miss and degrade lastTurn to empty rather than mislead.
//
// Capture is best-effort and inherently racy: HEAD is resolved asynchronously
// after `busy` flips, so a turn that commits immediately can beat the reply
// and bake its own commits into the baseline (lastTurn then shows slightly
// less than the turn changed). Accepted — the alternative is blocking turn
// start on a git probe.
export const $reviewTurnBase = atom<Record<string, string>>({})

// Cap on tracked baselines. Bounded by repos-worked-in in practice, but a
// long-lived session shouldn't hoard stale entries for abandoned worktrees:
// beyond the cap, the least-recently-captured cwd is evicted.
const MAX_TURN_BASES = 8

function recordTurnBase(cwd: string, sha: string): void {
  const prev = $reviewTurnBase.get()

  if (prev[cwd] === sha) {
    return
  }

  // Re-insert the cwd so object key order tracks recency (oldest first),
  // then evict from the front beyond the cap.
  const rest = Object.entries(prev).filter(([key]) => key !== cwd)

  while (rest.length >= MAX_TURN_BASES) {
    rest.shift()
  }

  rest.push([cwd, sha])
  $reviewTurnBase.set(Object.fromEntries(rest))
}

export const $reviewFiles = atom<HermesReviewFile[]>([])
export const $reviewLoading = atom(false)
export const $reviewRangeReadFailed = atom(false)
// False when the active session isn't in a local git repo (detached/fresh chat,
// remote backend). Lets the pane say "not a repo" instead of stranding on a
// skeleton or implying a clean repo with "no changes".
export const $reviewIsRepo = atom(true)

// Largest single-file churn (added + removed) in the current diff. Drives the
// per-row data bars: each file's bar is its churn relative to this max, so the
// biggest file fills the row and the rest scale down against it.
export const $reviewMaxChurn = computed($reviewFiles, files =>
  files.reduce((max, file) => Math.max(max, file.added + file.removed), 0)
)
// Persisted so a relaunch restores the file you were diffing (its diff is
// re-fetched in refreshReview once the file is confirmed still changed).
export const $reviewSelectedPath = persistentAtom<null | string>(SELECTED_KEY, null, Codecs.nullableText)
export const $reviewDiff = atom<null | string>(null)
export const $reviewDiffLoading = atom(false)
// The selected file's diff read failed (IPC, git or connection error). Distinct from an empty
// diff: the pane offers Retry instead of saying there is nothing to show, and Refresh re-reads it.
export const $reviewDiffFailed = atom(false)

// Ship state: gh availability + this branch's PR, and a busy flag for the
// commit/push/PR action bar (disables buttons + shows progress).
export const $reviewShipInfo = atom<HermesReviewShipInfo>({ ghReady: false, pr: null })
export const $reviewShipBusy = atom(false)

// True while a commit message is being generated (drives the input's spinner).
export const $reviewCommitMsgBusy = atom(false)

// The pane's repo scope. Null = follow the ACTIVE session's cwd (the classic
// behavior). A tile's rail opens the pane pinned to ITS worktree instead —
// tiles can sit in different worktrees than main, and reviewing "the diff I'm
// looking at" must mean that tile's repo, not whatever main happens to be on.
export const $reviewScopeCwd = atom<null | string>(null)
// The composer target that opened the pane. The review pane is a shared
// surface, but its "let the agent ship it" action must return to the session
// whose worktree the user is reviewing, not broadcast to every mounted tile.
export const $reviewScopeTarget = atom('main')

/** The stored id of the chat the open pane belongs to when that chat is NOT the focused one, else
 *  null. A pane opened for a tile stays pinned to it, and a main-chat pane stays on the main chat,
 *  when focus moves elsewhere (2e3e9c17654); the header names that chat so the diff on screen is
 *  never mistaken for the focused chat's. A focused draft (no stored id yet) is another chat too. */
export const $reviewPinnedChatId = computed(
  [$reviewOpen, $reviewScopeTarget, $selectedStoredSessionId, $focusedStoredSessionId],
  (open, target, selected, focused) => {
    const owner = target === 'main' ? selected : target.startsWith('tile:') ? target.slice('tile:'.length) : null

    return open && owner && owner !== focused ? owner : null
  }
)

/** The repo the pane is reading right now: its pinned scope, else the active
 *  session's cwd. Exported for pane helpers that join repo-relative paths. */
export const reviewRepoCwd = (): null | string => $reviewScopeCwd.get()?.trim() || $currentCwd.get()?.trim() || null

const repoCwd = reviewRepoCwd

/** The machine whose checkout the pane reads: the gateway running the pane's chat (its tile's
 *  runtime when scoped to a tile, else the main chat's). A same-path checkout on another gateway
 *  is a different repository. A tile whose runtime binding was dropped (a reconnect stores it
 *  back to its durable form) still names its machine through its exact owner route. Undefined
 *  when the pane's tile is gone: no machine is known, so nothing is read or changed rather than
 *  this window's same-path checkout. */
export function reviewOwner(): ReviewGitOwner | undefined {
  const target = $reviewScopeTarget.get()

  if (!target.startsWith('tile:')) {
    return runtimeGitOwner($activeSessionId.get())
  }

  const storedSessionId = target.slice('tile:'.length)
  const tile = $sessionTiles.get().find(candidate => candidate.storedSessionId === storedSessionId)

  if (!tile) {
    return undefined
  }

  // The runtime's own events are what turn records are keyed by, so they win while bound.
  if (tile.runtimeId && runtimeSessionOwner(tile.runtimeId)) {
    return runtimeGitOwner(tile.runtimeId)
  }

  const route = tile.ownerRoute

  // An un-routed tile rides this window's own socket, so its checkout is this window's.
  return route?.connectionId ? { connectionId: route.connectionId, profile: route.profile } : null
}

/** One key per (machine, checkout path); an unknown machine never matches any real repository. */
const repoKeyFor = (owner: ReviewGitOwner | undefined, cwd: null | string): string =>
  owner === undefined ? `?unowned::${cwd ?? ''}` : reviewRepoKey(owner, cwd)

/** The pane's repository identity: machine + path. Async results are kept only while it holds. */
const paneRepoKey = (): string => repoKeyFor(reviewOwner(), repoCwd())

/** Recomputed whenever anything naming the pane's repository changes (path, chat, owner proof). */
export const $reviewRepoKey = computed(
  [$reviewScopeCwd, $currentCwd, $reviewScopeTarget, $activeSessionId, $sessionTiles, $runtimeSessionOwnersVersion],
  () => paneRepoKey()
)

type ReviewBridge = NonNullable<NonNullable<NonNullable<Window['hermesDesktop']>['git']>['review']>
let reviewRefreshSeq = 0
let reviewRefreshTimer: ReturnType<typeof setTimeout> | null = null
let reviewSelectionSeq = 0
// Bumped whenever the pinned comparison changes (pinned, re-pinned, cleared). A read reporting the
// pin's snapshot missing applies only while the generation it was asked under is still current.
let reviewPinGeneration = 0
let shipInfoSeq = 0
let shipInfoLastCheckedAt = 0

// The two things every review op needs: the repo cwd + its owner's git. Null when
// either is missing (no session, owner unreachable), so callers bail in one line.
function reviewCtx(): { cwd: string; key: string; owner: ReviewGitOwner; review: ReviewBridge } | null {
  const cwd = repoCwd()
  const owner = reviewOwner()
  const review = owner === undefined ? undefined : reviewGitFor(owner)?.review

  return cwd && owner !== undefined && review ? { cwd, key: repoKeyFor(owner, cwd), owner, review } : null
}

// The scope + base ref for the current read. 'lastTurn' diffing is baseRef-
// driven (Electron recomputes the merge-base itself for 'branch'), so only the
// last-turn baseline — looked up for the pane's own repo cwd — is passed.
function reviewReadParams(): { scope: HermesReviewScope; baseRef: null | string } {
  const scope = $reviewScope.get()

  if (scope === 'range') {
    const pin = $reviewPin.get()

    return { scope, baseRef: pin ? reviewPinSpec(pin) : null }
  }

  if (scope !== 'lastTurn') {
    return { scope, baseRef: null }
  }

  const cwd = repoCwd()

  return { scope, baseRef: cwd ? ($reviewTurnBase.get()[repoKeyFor(reviewOwner(), cwd)] ?? null) : null }
}

// ── Reads ────────────────────────────────────────────────────────────────────

export async function refreshReview(): Promise<boolean> {
  // A direct refresh supersedes an already-queued debounce for the same live
  // context. Without this, openReviewForPath() can start a list request only
  // for the timer to overtake it before the requested file is selected.
  if (reviewRefreshTimer) {
    clearTimeout(reviewRefreshTimer)
    reviewRefreshTimer = null
  }

  const intentKey = paneRepoKey()
  const ctx = reviewCtx()
  const seq = (reviewRefreshSeq += 1)
  const selectionSeq = reviewSelectionSeq
  const ownsList = () => seq === reviewRefreshSeq && paneRepoKey() === intentKey

  if (!$reviewOpen.get() || !ctx) {
    if (ownsList()) {
      $reviewFiles.set([])
      $reviewIsRepo.set(Boolean(ctx))

      // Critical: clear loading on the no-cwd / not-a-repo path too. It's set
      // true (optimistically) before a refresh is scheduled, so skipping it here
      // strands the pane on a forever-skeleton for a fresh, detached chat.
      $reviewLoading.set(false)
    }

    return ownsList()
  }

  const { cwd, review } = ctx

  $reviewIsRepo.set(true)
  $reviewLoading.set(true)

  try {
    const { scope, baseRef } = reviewReadParams()
    const pinGeneration = reviewPinGeneration

    if (scope === 'range') {
      void recheckReviewTarget()
    }

    const result = await review.list(cwd, scope, baseRef)

    // A pruned snapshot is a fact about the pin itself, not about this request: while that pin is
    // still the one on screen, drop the rows and the selection however newer list or selection
    // work raced it (a persisted path would otherwise strand on a range that can no longer diff).
    if (
      scope === 'range' &&
      result.unavailable === 'missing' &&
      pinStillCurrent(pinGeneration) &&
      paneRepoKey() === intentKey
    ) {
      markPinnedRangeUnavailable()

      return true
    }

    // Ignore a result that resolved after the cwd moved on.
    if (!ownsList()) {
      return false
    }

    $reviewRangeReadFailed.set(false)
    $reviewPinUnavailable.set(false)

    // Hide dep/build/cache dirs and OS noise even when the repo tracks them —
    // .gitignored paths are already dropped upstream by `git status`.
    const files = result.files.filter(file => !isExcludedPath(file.path))

    $reviewFiles.set(files)

    // Drop the selection if the file is gone (staged away, reverted) so the diff
    // pane doesn't strand on a ghost; otherwise lazily fetch its diff so a
    // restored (persisted) selection re-renders on boot.
    if (selectionSeq === reviewSelectionSeq) {
      const selected = $reviewSelectedPath.get()
      const selectedFile = selected ? files.find(file => file.path === selected) : null

      if (selected && !selectedFile) {
        clearReviewSelection()
      } else if (selectedFile && ($reviewDiff.get() === null || $reviewDiffFailed.get())) {
        // A restored selection, or one whose last read failed: Refresh and Retry re-read it.
        void selectReviewFile(selectedFile)
      }
    }

    return true
  } catch {
    if (ownsList()) {
      // A pinned pair is immutable. A failed refresh says nothing about its contents.
      if ($reviewScope.get() === 'range' && $reviewPin.get()) {
        $reviewRangeReadFailed.set(!$reviewPinUnavailable.get())
      } else {
        $reviewFiles.set([])
      }
    }

    return ownsList()
  } finally {
    if (ownsList()) {
      $reviewLoading.set(false)
    }
  }
}

function scheduleReviewRefresh(): void {
  if (!$reviewOpen.get()) {
    return
  }

  if (reviewRefreshTimer) {
    clearTimeout(reviewRefreshTimer)
  }

  // Scheduling is itself a newer list intent. Invalidate in-flight work now,
  // not when the debounce fires, so an older catch/finally cannot mutate the
  // repository that is waiting for the timer.
  reviewRefreshSeq += 1

  reviewRefreshTimer = setTimeout(() => {
    reviewRefreshTimer = null
    void refreshReview()
  }, REVIEW_REFRESH_DEBOUNCE_MS)
}

export async function selectReviewFile(file: HermesReviewFile): Promise<void> {
  const seq = (reviewSelectionSeq += 1)
  $reviewSelectedPath.set(file.path)

  const intentKey = paneRepoKey()
  const ctx = reviewCtx()

  const ownsSelection = () =>
    seq === reviewSelectionSeq && $reviewSelectedPath.get() === file.path && paneRepoKey() === intentKey

  // A new read supersedes the previous one's failure (the pane shows its loading state instead).
  $reviewDiffFailed.set(false)

  if (!ctx) {
    if (ownsSelection()) {
      $reviewDiff.set(null)
    }

    return
  }

  $reviewDiffLoading.set(true)

  const { scope, baseRef } = reviewReadParams()
  const pinGeneration = reviewPinGeneration

  try {
    const diff = await ctx.review.diff(ctx.cwd, file.path, scope, baseRef, file.staged)

    if (ownsSelection()) {
      $reviewDiff.set(diff || '')
    }
  } catch (error) {
    // Both Git backends signal a pruned snapshot explicitly. IPC may prefix the message.
    const missing = String(error).includes('Review range unavailable: missing')

    // Confirmed gone for the pin still on screen: that holds whichever selection asked.
    if (missing && scope === 'range' && pinStillCurrent(pinGeneration) && paneRepoKey() === intentKey) {
      markPinnedRangeUnavailable()

      return
    }

    // Anything else is a failed read, not an empty diff: keep it retryable.
    if (ownsSelection()) {
      $reviewDiff.set(null)
      $reviewDiffFailed.set(true)
    }
  } finally {
    if (ownsSelection()) {
      $reviewDiffLoading.set(false)
    }
  }
}

/** The pinned range went missing mid-view: show the unavailable state, and keep an older list
 *  answer (read before the snapshot went) from restoring its rows. */
function markPinnedRangeUnavailable(): void {
  reviewRefreshSeq += 1
  $reviewRangeReadFailed.set(false)
  $reviewPinUnavailable.set(true)
  $reviewFiles.set([])
  $reviewLoading.set(false)
  clearReviewSelection()
}

/** The pin a read was asked under is still the pin the pane shows. */
function pinStillCurrent(generation: number): boolean {
  return generation === reviewPinGeneration && $reviewScope.get() === 'range' && $reviewPin.get() !== null
}

export function clearReviewSelection(): void {
  reviewSelectionSeq += 1
  $reviewSelectedPath.set(null)
  $reviewDiff.set(null)
  $reviewDiffLoading.set(false)
  $reviewDiffFailed.set(false)
}

/** Retry a failed diff: refresh the list, then re-read the selected file if it is still listed
 *  and its read has not already been restarted by the refresh. */
export async function retryReviewDiff(): Promise<void> {
  await refreshReview()

  const selected = $reviewSelectedPath.get()
  const file = selected && $reviewDiffFailed.get() ? $reviewFiles.get().find(f => f.path === selected) : null

  if (file) {
    await selectReviewFile(file)
  }
}

// ── View state ───────────────────────────────────────────────────────────────

export async function refreshShipInfo(): Promise<void> {
  const ctx = reviewCtx()
  const seq = (shipInfoSeq += 1)

  if (!ctx) {
    $reviewShipInfo.set({ ghReady: false, pr: null })

    return
  }

  try {
    const info = await ctx.review.shipInfo(ctx.cwd)

    if (seq === shipInfoSeq && paneRepoKey() === ctx.key) {
      $reviewShipInfo.set(info)
      shipInfoLastCheckedAt = Date.now()
    }
  } catch {
    if (seq === shipInfoSeq) {
      $reviewShipInfo.set({ ghReady: false, pr: null })
      shipInfoLastCheckedAt = Date.now()
    }
  }
}

function refreshShipInfoIfStale(): void {
  if (Date.now() - shipInfoLastCheckedAt > SHIP_INFO_STALE_MS) {
    void refreshShipInfo()
  }
}

/** Open the pane scoped to `scopeCwd` (a tile's worktree), or to the active
 *  session's cwd when null — see `$reviewScopeCwd`. Keep the originating
 *  composer target alongside it for agent-ship actions. */
export function openReview(scopeCwd: null | string = null, scopeTarget = 'main'): void {
  $reviewScopeCwd.set(scopeCwd?.trim() || null)
  $reviewScopeTarget.set(scopeTarget.trim() || 'main')
  $reviewOpen.set(true)
  recordFeatureUse('review_pane')
  void refreshReview()
  void refreshShipInfo()
}

export function closeReview(): void {
  noteAreaClosed('review_pane')
  $reviewOpen.set(false)
  $reviewScopeCwd.set(null)
  $reviewScopeTarget.set('main')
  clearReviewSelection()
}

/** Where Review opens when the user asks without naming a chat (⌘G, the side panel's "+" menu,
 *  the tree bringing the pane back): a focused split tile's repo and composer, the same folder
 *  Files shows, else the main chat (a null scope follows its live cwd). The folder and composer
 *  always come from the same chat: a tile whose folder is not known yet falls back to the main
 *  chat for both, since a null scope reads the main chat's repo. */
export function focusedReviewOrigin(): { cwd: null | string; target: string } {
  const focused = $focusedStoredSessionId.get()
  const tileCwd = focused && focused !== $selectedStoredSessionId.get() ? $focusedWorkspaceCwd.get().trim() : ''

  return tileCwd ? { cwd: tileCwd, target: `tile:${focused}` } : { cwd: null, target: 'main' }
}

/** Open Review for a request: `requester` is the asking chat's composer target ('main' or
 *  'tile:<id>', e.g. the agent's focus_pane call), or null when no chat asked (the tour, the tree
 *  bringing the pane back), which means the focused chat. A pane pinned to a tile keeps its pin
 *  unless that tile is the one asking, so another chat's agent never swaps the diff on screen. A
 *  pin to a tile that has since closed is no pin: its composer is gone, so Review follows the
 *  asking (or focused) chat instead of shipping to nothing. */
export function openReviewFor(requester: null | string): void {
  const pinnedCwd = $reviewScopeCwd.get()

  if (pinnedCwd && requester !== $reviewScopeTarget.get() && pinStillOpen($reviewScopeTarget.get())) {
    openReview(pinnedCwd, $reviewScopeTarget.get())

    return
  }

  const origin = requester ? reviewOriginForTarget(requester) : focusedReviewOrigin()

  openReview(origin.cwd, origin.target)
}

/** The pane's chat is still open: the main chat always is; a tile only while it has a tile. */
function pinStillOpen(target: string): boolean {
  const tile = target.startsWith('tile:') ? target.slice('tile:'.length) : ''

  return !tile || $sessionTiles.get().some(candidate => candidate.storedSessionId === tile)
}

/** A named chat's repo and composer: a tile with a known folder, else the main chat (the same
 *  same-chat fallback as `focusedReviewOrigin`). */
function reviewOriginForTarget(target: string): { cwd: null | string; target: string } {
  const tile = target.startsWith('tile:') ? target.slice('tile:'.length) : ''
  const cwd = tile ? sessionWorkspaceCwd(tile) : ''

  return cwd ? { cwd, target } : { cwd: null, target: 'main' }
}

/** A chat's folder for Review: its open tile's live runtime cwd, else its loaded row's. */
function sessionWorkspaceCwd(storedSessionId: string): string {
  const runtimeId = $sessionTiles.get().find(tile => tile.storedSessionId === storedSessionId)?.runtimeId

  return storedSessionCwd(storedSessionId, runtimeId ? $sessionStates.get()[runtimeId]?.cwd : undefined)
}

/** ⌘G: toggle Review for the chat the user is working in. */
export function toggleFocusedReview(): void {
  const origin = focusedReviewOrigin()

  toggleReview(origin.cwd, origin.target)
}

export function toggleReview(scopeCwd: null | string = null, scopeTarget = 'main'): void {
  // Narrow width: the pane is a collapsed overlay (like the sidebar under ⌘B).
  // Make sure its data is loaded, then slide it in/out via the forced-reveal pin
  // — never the docked open state, which a 0px track would render invisibly.
  if (isNarrowViewport()) {
    const target = scopeTarget.trim() || 'main'

    const originChanged =
      ($reviewScopeCwd.get() ?? null) !== (scopeCwd?.trim() || null) || $reviewScopeTarget.get() !== target

    if (!$reviewOpen.get() || originChanged) {
      openReview(scopeCwd, target)
    }

    togglePaneReveal(REVIEW_PANE_ID)

    return
  }

  // Ask the TREE, not `$reviewOpen`. The store stays true while the pane sits
  // behind a sibling tab in the right column or inside a minimized zone, so a
  // boolean flip spent the press re-asserting a value it already held and ⌘G
  // read as a dead key. `revealReview` fronts and un-minimizes; only close when
  // the diff is genuinely the thing on screen.
  if (isPaneVisible(REVIEW_PANE_ID)) {
    closeReview()
  } else {
    revealReview(scopeCwd, scopeTarget)
  }
}

/**
 * Open the review pane and bring it into view. Unlike `toggleReview` this never
 * closes an already-open pane — it's the "take me to the diff" entry point used
 * by the transcript's changed-files card.
 */
export function revealReview(scopeCwd: null | string = null, scopeTarget = 'main'): void {
  const wasOpen = $reviewOpen.get()
  const target = scopeTarget.trim() || 'main'

  if (!wasOpen) {
    openReview(scopeCwd, target)
  } else if (($reviewScopeCwd.get() ?? null) !== (scopeCwd?.trim() || null) || $reviewScopeTarget.get() !== target) {
    // Already open but on another worktree's diff — re-home it. The scope
    // subscription below clears the stale list and re-probes. Keep the
    // originating composer target alongside the cwd for the agent-ship action.
    $reviewScopeCwd.set(scopeCwd?.trim() || null)
    $reviewScopeTarget.set(target)
  }

  if (isNarrowViewport()) {
    // The reveal pin is a toggle, so only fire it when the overlay isn't
    // already slid in — otherwise "show me the diff" would hide the pane.
    if (!wasOpen) {
      togglePaneReveal(REVIEW_PANE_ID)
    }

    return
  }

  revealTreePane(REVIEW_PANE_ID)
}

/** The changed file matching a tool-reported path (absolute or repo-relative). */
function matchReviewFile(files: readonly HermesReviewFile[], path: string): HermesReviewFile | undefined {
  const target = path.replace(/\\/g, '/').replace(/\/+$/, '')

  if (!target) {
    return undefined
  }

  return files.find(file => {
    const candidate = file.path.replace(/\\/g, '/')

    return candidate === target || target.endsWith(`/${candidate}`) || candidate.endsWith(`/${target}`)
  })
}

/** A click on the current change card must leave an earlier reply's comparison. */
export function revealCurrentChanges(scopeCwd: null | string, scopeTarget: string): void {
  revealReview(scopeCwd, scopeTarget)
  // A base still resolving belongs to the comparison this click leaves.
  pinIntentSeq += 1
  if ($reviewScope.get() === 'range') {
    scopeBeforePin = 'uncommitted'
    clearReviewPin()
  }
}

/**
 * Open the review pane on one file's diff. The path comes from a tool call, so
 * it may be absolute while git reports repo-relative — match on the tail.
 */
export async function openReviewForPath(
  path: string,
  scopeCwd: null | string = null,
  scopeTarget = 'main'
): Promise<void> {
  revealCurrentChanges(scopeCwd, scopeTarget)
  const key = paneRepoKey()
  const refreshed = await refreshReview()

  if (!refreshed || paneRepoKey() !== key) {
    return
  }

  const file = matchReviewFile($reviewFiles.get(), path)

  if (file) {
    await selectReviewFile(file)
  }
}

// ── Pinned comparisons (a past turn, a chosen base) ─────────────────────────

// The scope the pane was on before a pin, so clearing the pin goes back to it.
let scopeBeforePin: HermesReviewScope = 'uncommitted'
let targetCheckSeq = 0
// Bumped by every newer comparison choice (a pin, a reset, a scope switch, a repo move): a base
// resolution that answers after one of them is stale even in the same repository.
let pinIntentSeq = 0

/** Show `pin` read-only in the pane ('range' scope). A pin of another repository — another path,
 *  or the same path on another machine — is refused: the pane never reads it from the wrong git. */
export function pinReviewRange(pin: ReviewPin): void {
  if (reviewRepoKey(pin.owner, pin.cwd) !== paneRepoKey()) {
    return
  }

  pinIntentSeq += 1
  const scope = $reviewScope.get()

  if (scope !== 'range') {
    scopeBeforePin = scope
  }

  reviewPinGeneration += 1
  $reviewFiles.set([])
  $reviewRangeReadFailed.set(false)
  $reviewPin.set(pin)
  $reviewPinDrift.set(null)
  $reviewPinUnavailable.set(false)
  $reviewScope.set('range')
  clearReviewSelection()
  void refreshReview()
}

/** Drop the pin and return to the scope the pane had before it. */
export function clearReviewPin(): void {
  targetCheckSeq += 1
  pinIntentSeq += 1
  reviewPinGeneration += 1
  $reviewRangeReadFailed.set(false)
  $reviewPin.set(null)
  $reviewPinDrift.set(null)
  $reviewPinUnavailable.set(false)

  if ($reviewScope.get() === 'range') {
    $reviewScope.set(scopeBeforePin)
    clearReviewSelection()
    void refreshReview()
  }
}

/** Resolve `ref` in the pane's repo and pin the work since it. Returns the refusal (an empty or
 *  option-shaped name, an unknown ref, unrelated history) instead of falling back to another base.
 *  An answer overtaken by a newer choice (another pin, a reset, a scope or repo switch) is dropped. */
export async function pinReviewTarget(
  ref: string,
  mode: HermesReviewTargetMode
): Promise<'invalid' | 'unknown' | 'unrelated' | null> {
  const ctx = reviewCtx()
  const intent = (pinIntentSeq += 1)

  if (!ctx) {
    return 'unknown'
  }

  const resolved = await ctx.review.resolveTarget(ctx.cwd, ref, mode)

  if (intent !== pinIntentSeq || paneRepoKey() !== ctx.key) {
    return null
  }

  if ('error' in resolved) {
    return resolved.error
  }

  // The tip is the HEAD this resolution read, never the literal 'HEAD': the list, every diff and
  // the composer's review request all name the same two commits however HEAD moves later.
  pinReviewRange({
    base: resolved.sha,
    cwd: ctx.cwd,
    head: resolved.head,
    kind: 'target',
    mode: resolved.mode,
    owner: ctx.owner,
    ref: resolved.ref,
    target: resolved.target
  })

  return null
}

/** Re-resolve a pinned ref and DISCLOSE any change to the comparison it would now make: the ref
 *  moved, its merge base moved (HEAD merged or rebased while the ref stayed put), HEAD gained
 *  commits past the pinned tip, or the ref is gone. The pin itself only changes when the user
 *  adopts the new resolution. */
async function recheckReviewTarget(): Promise<void> {
  const pin = $reviewPin.get()
  const ctx = reviewCtx()
  const seq = (targetCheckSeq += 1)

  if (pin?.kind !== 'target' || !ctx || ctx.key !== reviewRepoKey(pin.owner, pin.cwd)) {
    return
  }

  const resolved = await ctx.review
    .resolveTarget(ctx.cwd, pin.ref, pin.mode)
    .catch(() => ({ error: 'unknown' as const }))

  if (seq !== targetCheckSeq || $reviewPin.get() !== pin) {
    return
  }

  if ('error' in resolved) {
    $reviewPinDrift.set({ gone: true })
  } else {
    const same = resolved.target === pin.target && resolved.sha === pin.base && resolved.head === pin.head

    $reviewPinDrift.set(same ? null : { gone: false, head: resolved.head, sha: resolved.sha, target: resolved.target })
  }
}

/** The user accepted the current resolution: re-pin at its base, target AND tip together. */
export function adoptMovedReviewTarget(): void {
  const pin = $reviewPin.get()
  const drift = $reviewPinDrift.get()

  if (pin?.kind === 'target' && drift && !drift.gone) {
    pinReviewRange({ ...pin, base: drift.sha, head: drift.head, target: drift.target })
  }
}

/** The pinned range's two immutable ids, exactly as the list and diffs read them: a review
 *  request never re-reads HEAD, so it names the range on screen even after HEAD moved. */
export async function pinnedReviewEnds(): Promise<null | {
  base: string
  cwd: string
  head: string
  owner: ReviewGitOwner
}> {
  const pin = $reviewPin.get()

  return pin ? { base: pin.base, cwd: pin.cwd, head: pin.head, owner: pin.owner } : null
}

/** How an agent on the pin's own machine reads the pinned range, asked of that machine's backend
 *  only on an explicit "Ask the agent to review". Null when the range is gone or that backend is
 *  unreachable (the caller then inserts nothing rather than a command that cannot run). */
export async function pinnedReviewAccess(): Promise<null | ReviewReadAccess> {
  const ends = $reviewPin.get()
  const review = ends ? reviewGitFor(ends.owner)?.review : null

  if (!ends || !review?.rangeAccess || paneRepoKey() !== reviewRepoKey(ends.owner, ends.cwd)) {
    return null
  }

  const access = await review.rangeAccess(ends.cwd, `${ends.base}..${ends.head}`).catch(() => null)

  // The pin may have been cleared or replaced while the backend answered.
  if (
    !access ||
    'unavailable' in access ||
    $reviewPin.get() !== ends ||
    paneRepoKey() !== reviewRepoKey(ends.owner, ends.cwd) ||
    access.base !== ends.base ||
    access.head !== ends.head
  ) {
    return null
  }

  return { base: access.base, cwd: ends.cwd, head: access.head, objects: access.objects }
}

// ── Mutations ────────────────────────────────────────────────────────────────

// Run a git mutation then re-sync both the review list and the rail's +/- (the
// working tree changed). A failure is swallowed by the caller's notify wrapper.
async function afterMutation(): Promise<void> {
  await refreshReview()
  void refreshRepoStatus(repoCwd())

  const selected = $reviewSelectedPath.get()
  const file = selected ? $reviewFiles.get().find(f => f.path === selected) : null

  // Re-fetch the open diff (staging flips which diff — cached vs worktree).
  if (file) {
    void selectReviewFile(file)
  }
}

export async function stageReviewFile(path: null | string): Promise<void> {
  if ($reviewScope.get() !== 'uncommitted') {
    return
  }

  const ctx = reviewCtx()

  if (!ctx) {
    return
  }

  await ctx.review.stage(ctx.cwd, path)
  await afterMutation()
}

export async function unstageReviewFile(path: null | string): Promise<void> {
  if ($reviewScope.get() !== 'uncommitted') {
    return
  }

  const ctx = reviewCtx()

  if (!ctx) {
    return
  }

  await ctx.review.unstage(ctx.cwd, path)
  await afterMutation()
}

export async function revertReviewFile(path: null | string): Promise<void> {
  if ($reviewScope.get() !== 'uncommitted') {
    return
  }

  const ctx = reviewCtx()

  if (!ctx) {
    return
  }

  await ctx.review.revert(ctx.cwd, path)
  await afterMutation()
}

// Revert is destructive (discards working-tree edits with no undo), so it always
// routes through a confirm dialog. `path === null` means "revert all"; `undefined`
// means no confirm is open. The request is bound to the repository it was asked in
// (machine + checkout path): a confirm whose repository is no longer the pane's is
// refused, never run against whatever the pane reads by then.
export interface ReviewRevertTarget {
  path: null | string
  cwd: string
  key: string
  owner: ReviewGitOwner
}

export const $reviewRevertTarget = atom<ReviewRevertTarget | undefined>(undefined)

/** Open the revert confirm for a single file, or `null` for all changes, in the pane's current
 *  repository. Nothing opens while that repository's machine is unknown. */
export function requestRevert(path: null | string): void {
  const ctx = reviewCtx()

  $reviewRevertTarget.set(ctx ? { cwd: ctx.cwd, key: ctx.key, owner: ctx.owner, path } : undefined)
}

export function cancelRevert(): void {
  $reviewRevertTarget.set(undefined)
}

/** Confirm the pending revert (closes the dialog, then performs it on the repository it was
 *  requested in, through that repository's own machine). */
export async function confirmRevert(): Promise<void> {
  const target = $reviewRevertTarget.get()

  $reviewRevertTarget.set(undefined)

  if (!target || $reviewScope.get() !== 'uncommitted' || target.key !== paneRepoKey()) {
    return
  }

  const review = reviewGitFor(target.owner)?.review

  if (!review) {
    return
  }

  await review.revert(target.cwd, target.path)
  await afterMutation()
}

// ── Ship flow (commit / push / PR) ───────────────────────────────────────────

// Serialize ship actions behind one busy flag so the bar can't double-fire.
async function runShip<T>(action: () => Promise<T>): Promise<T> {
  $reviewShipBusy.set(true)

  try {
    return await action()
  } finally {
    $reviewShipBusy.set(false)
  }
}

export async function commitChanges(message: string, opts: { push?: boolean } = {}): Promise<void> {
  const ctx = reviewCtx()

  if (!ctx || !message.trim()) {
    return
  }

  await runShip(async () => {
    await ctx.review.commit(ctx.cwd, message.trim(), Boolean(opts.push))
    await refreshReview()
    void refreshRepoStatus(repoCwd())
    void refreshShipInfo()
  })
}

// Monotonic token: each generation captures one; Stop (or a newer press) bumps
// it, so a stale resolve is ignored. The model call can't be aborted
// server-side — we just drop its result and free the UI immediately.
let commitGenSeq = 0

/** Abandon any in-flight commit-message generation and re-enable the input. */
export function cancelCommitMessage(): void {
  commitGenSeq += 1
  $reviewCommitMsgBusy.set(false)
}

// Draft a commit message from the working-tree diff via a one-off LLM request
// (outside the conversation — no history, no cache break). `previous` is the
// current box text: handing it back as "don't repeat this" makes a re-press a
// real regen even on greedy / temperature-pinned models. Throws so the UI toasts.
export async function generateCommitMessage(previous = ''): Promise<string> {
  const ctx = reviewCtx()

  if (!ctx?.review.commitContext) {
    return ''
  }

  const gen = (commitGenSeq += 1)
  const live = () => gen === commitGenSeq

  $reviewCommitMsgBusy.set(true)

  try {
    const { diff, recent } = await ctx.review.commitContext(ctx.cwd)

    if (!live() || !diff.trim()) {
      return ''
    }

    const text = await requestOneShot({
      template: 'commit_message',
      temperature: 0.8,
      variables: { avoid: previous, diff, recent_commits: recent }
    })

    return live() ? text : ''
  } finally {
    if (live()) {
      $reviewCommitMsgBusy.set(false)
    }
  }
}

export async function pushChanges(): Promise<void> {
  const ctx = reviewCtx()

  if (!ctx) {
    return
  }

  await runShip(async () => {
    await ctx.review.push(ctx.cwd)
    void refreshShipInfo()
  })
}

// PR button: open the existing PR in the browser, or create one (pushing first)
// then open it. Caller gates this on shipInfo.ghReady.
export async function createOrOpenPr(): Promise<void> {
  const ctx = reviewCtx()

  if (!ctx) {
    return
  }

  const existing = $reviewShipInfo.get().pr

  if (existing?.url) {
    void window.hermesDesktop?.openExternal?.(existing.url)

    return
  }

  await runShip(async () => {
    const { url } = await ctx.review.createPr(ctx.cwd)

    if (url) {
      void window.hermesDesktop?.openExternal?.(url)
    }

    // The session recorded its branch when it started; the checkout may have
    // moved since, so bind the conversation to the branch the PR actually came
    // from — otherwise a session that began on trunk badges whatever else lives
    // on trunk, or nothing.
    const session = $sessions.get().find(s => s.id === $selectedStoredSessionId.get())
    const branch = repoStatusForCwd(ctx.cwd).get()?.branch

    if (session?.git_repo_root && branch) {
      stampSessionPrBranch(session.id, session.git_repo_root, branch)
    }

    void refreshShipInfo()
  })
}

// ── Triggers (module-scope, mirror coding-status.ts) ─────────────────────────

// A file-mutating tool finished (event-driven, not polled) → refresh the open
// pane's changed-file list. gh/PR re-check is NOT here (gh is slow); it runs on
// the settle edge below.
$workspaceChangeTick.subscribe(() => {
  if ($reviewOpen.get()) {
    scheduleReviewRefresh()
  }
})

// Turn settled: final list refresh + the slower gh/PR re-check. `$busy` is the
// ACTIVE session's flag, so this settle edge only fires for the foreground turn.
let prevBusy = $busy.get()

$busy.subscribe(busy => {
  if (prevBusy && !busy && $reviewOpen.get()) {
    scheduleReviewRefresh()
    refreshShipInfoIfStale()
  }

  prevBusy = busy
})

// Last-turn baseline capture: HEAD per repo cwd at the moment a turn started in
// that repo. Driven off $sessionStates (every session — tiles and background
// sessions included) rather than $busy, which only mirrors the foreground: a
// pinned tile worktree or a background turn would otherwise inherit the wrong
// (or no) baseline. Best-effort — a non-repo / remote backend resolves null and
// lastTurn simply shows empty for that cwd.
/** The newest user prompt in a transcript: a past turn's label in Review's compare menu. */
function lastPromptText(messages: readonly ChatMessage[]): string {
  const prompt = [...messages].reverse().find(message => message.role === 'user')

  return prompt ? chatMessageText(prompt) : ''
}

let prevBusyByRuntime: Record<string, boolean> = Object.fromEntries(
  Object.entries($sessionStates.get()).map(([runtimeId, state]) => [runtimeId, state.busy])
)

// Busy spans whose turn has not started yet: a new chat's turn goes busy before its runtime state
// learns its folder (the created view seeds the turn, then applies the runtime's info), so the
// turn starts on the first update that names the folder, still inside the same busy span.
const awaitingTurnCwd = new Set<string>()
const pendingHeads = new Map<string, { runtimeId: string }>()

async function captureTurnHead(runtimeId: string, owner: ReviewGitOwner, cwd: string) {
  const key = reviewRepoKey(owner, cwd)
  const capture = { runtimeId }
  pendingHeads.set(key, capture)
  const bases = $reviewTurnBase.get()

  if (Object.hasOwn(bases, key)) {
    const next = { ...bases }
    delete next[key]
    $reviewTurnBase.set(next)
  }

  try {
    const sha = await reviewGitFor(owner)?.review?.revParse(cwd, 'HEAD')

    if (sha && pendingHeads.get(key) === capture) {
      recordTurnBase(key, sha)
    }
  } catch {
    // A disconnected machine has no usable baseline. Never reuse a previous turn's HEAD.
  } finally {
    if (pendingHeads.get(key) === capture) {
      pendingHeads.delete(key)
    }
  }
}

$sessionStates.subscribe(states => {
  const nextBusy: Record<string, boolean> = {}

  for (const id of awaitingTurnCwd) {
    if (!states[id]) {
      awaitingTurnCwd.delete(id)
    }
  }

  for (const [key, capture] of pendingHeads) {
    if (!states[capture.runtimeId]) {
      pendingHeads.delete(key)
    }
  }

  for (const [runtimeId, state] of Object.entries(states)) {
    nextBusy[runtimeId] = state.busy
    const wasBusy = prevBusyByRuntime[runtimeId] ?? false

    if (state.busy && !wasBusy) {
      awaitingTurnCwd.add(runtimeId)
    }

    if (state.busy && awaitingTurnCwd.has(runtimeId)) {
      const cwd = state.cwd?.trim()

      if (cwd) {
        const owner = turnGitOwner(runtimeId, state.owner)

        awaitingTurnCwd.delete(runtimeId)
        void captureTurnHead(runtimeId, owner, cwd)
        beginReviewTurn(runtimeId, cwd, lastPromptText(state.messages ?? []), owner)
      }
    } else if (!state.busy && wasBusy) {
      awaitingTurnCwd.delete(runtimeId)
      void endReviewTurn(runtimeId, settledReply(state.messages ?? [], state.storedSessionId ?? null))
    }
  }

  prevBusyByRuntime = nextBusy
})

// The pane's repo moved under it. For the classic (unscoped) pane that's the
// active session's cwd changing; for a scoped pane it's a re-home to another
// tile's worktree — and a main-pane cwd change is deliberately IGNORED while
// scoped, so switching sessions in main can't yank the diff you're reviewing.
// Either way: clear the stale file list + selection up front so the pane drops
// straight to its loading skeleton instead of blipping the previous repo's
// diff into the new one.
function onReviewRepoMoved(): void {
  pinIntentSeq += 1
  // A pin belongs to one repository on one machine; it never follows the pane to another.
  const pin = $reviewPin.get()

  if (pin && reviewRepoKey(pin.owner, pin.cwd) !== paneRepoKey()) {
    clearReviewPin()
  }

  invalidateReviewRows()

  if ($reviewOpen.get()) {
    $reviewLoading.set(true)
    scheduleReviewRefresh()
    void refreshShipInfo()
  }
}

// One identity for the pane's repository (path + owning machine): a scoped pane ignores the main
// chat's cwd, and switching between two chats whose checkouts share a path still re-homes it.
let prevRepoKey = $reviewRepoKey.get()

$reviewRepoKey.subscribe(key => {
  if (key !== prevRepoKey) {
    prevRepoKey = key
    onReviewRepoMoved()
  }
})

// Rows own actions in Uncommitted. Never let the next scope or checkout inherit them,
// even if the pane is closed or an earlier read completes after switching back.
function invalidateReviewRows(): void {
  reviewRefreshSeq += 1
  $reviewFiles.set([])
  clearReviewSelection()
  cancelRevert()
  $reviewRangeReadFailed.set(false)
}

$reviewScope.listen(() => {
  pinIntentSeq += 1
  invalidateReviewRows()
})

$reviewTurnBase.listen((bases, previous) => {
  const key = paneRepoKey()

  if ($reviewScope.get() === 'lastTurn' && bases[key] !== previous?.[key]) {
    invalidateReviewRows()
    scheduleReviewRefresh()
  }
})

// An outside terminal may have changed the tree while we were away.
if (typeof window !== 'undefined') {
  window.addEventListener('focus', () => {
    if ($reviewOpen.get()) {
      scheduleReviewRefresh()
      refreshShipInfoIfStale()
    }
  })
}
