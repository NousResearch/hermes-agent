import { atom, computed } from 'nanostores'

import { $apiRequestScope } from '@/api/client'
import { togglePaneReveal } from '@/components/pane-shell'
import { isNarrowViewport, isPaneVisible, revealTreePane } from '@/components/pane-shell/tree/store'
import type { HermesReviewFile, HermesReviewList, HermesReviewScope, HermesReviewShipInfo } from '@/global'
import { desktopFsCacheKey, type DesktopFsSessionScope, desktopGitRoot } from '@/lib/desktop-fs'
import { desktopGit, desktopGitFor, type GitOwnerRoute } from '@/lib/desktop-git'
import { hostHas } from '@/lib/host-capabilities'
import { requestOneShot } from '@/lib/oneshot'
import { cleanPath, comparisonPath, isUnderPath } from '@/lib/path-compare'
import { Codecs, persistentAtom } from '@/lib/persisted'
import { modeBound } from '@/store/interface-mode'

import { refreshRepoStatus, repoStatusForCwd } from './coding-status'
import { noteAreaClosed, recordFeatureUse } from './desktop-metrics'
import { stampSessionPrBranch } from './pull-requests'
import {
  canProbeGitRoot,
  matchReviewFile,
  matchTurnFile,
  probeIsGitRepo,
  resolvePathAgainstBase,
  resolveTurnFilePaths,
  resolveTurnFileRepos,
  type ReviewScopeSource,
  type ReviewTurnFile,
  type ReviewTurnOpenOptions,
  sameRepoPath,
  toReviewTurnFiles,
  turnFilesForRepo,
  turnFilesToReviewFiles,
  type TurnRepoDiscovery,
  withoutDotSegments
} from './review-helpers'
import { $activeSessionId, $busy, $connection, $currentCwd, $selectedStoredSessionId, $sessions } from './session'
import { sessionWorkspaceCwd } from './session-cwd'
import { $focusedStoredSessionId } from './session-focus'
import { $focusedWorkspaceCwd, $sessionStates, $sessionTiles, knownOwnerForSession, ownerConnectionMode } from './session-states'
import { $workspaceChangeTick } from './workspace-events'

export type { ReviewScopeSource, ReviewTurnFile, ReviewTurnOpenOptions } from './review-helpers'

// State for the review pane: the working-tree changed-file list, the selected
// file's diff, and the git mutations (stage / unstage / revert). The active
// session's cwd is the default repo, or a pinned tile / turn-resolved git root;
// when git has no diff (non-repo files or already-merged edits), the pane falls
// back read-only to the turn's captured inline tool diffs.
//
// Diff scope is selectable: 'uncommitted' (the review-before-commit default),
// 'branch' (committed work vs the trunk merge-base), and 'lastTurn' (everything
// since the current turn began, driven by $reviewTurnBase or turn fallback).
// Mutations and the commit/PR ship bar are uncommitted-only.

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
// most recent turn began. The user's choice is persisted like the tree-mode
// toggle; a card open's automatic pick ($reviewAutoScope) is not, so reviewing
// one committed turn never leaves later opens or a relaunch on Last turn/Branch.
const $reviewScopePref = persistentAtom<HermesReviewScope>(SCOPE_KEY, 'uncommitted', {
  decode: raw => (raw === 'branch' || raw === 'lastTurn' ? raw : 'uncommitted'),
  encode: value => value
})

const $reviewAutoScope = atom<HermesReviewScope | null>(null)

const $reviewEffectiveScope = computed([$reviewScopePref, $reviewAutoScope], (pref, auto) => auto ?? pref)

/** The scope the pane reads: the automatic pick while one is active, else the
 *  user's preference. `set` is the user's choice: it persists and ends the pick.
 *  A prototype view rather than a patched store, because the computed store
 *  updates itself through its own `set`. */
export const $reviewScope = Object.assign(Object.create($reviewEffectiveScope) as typeof $reviewEffectiveScope, {
  set(scope: HermesReviewScope): void {
    $reviewAutoScope.set(null)
    $reviewScopePref.set(scope)
  }
})

// HEAD sha per repo cwd, captured when the most recent turn started in that
// repo — the baseRef for the 'lastTurn' scope. Keyed by owner and cwd so a pinned tile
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

function turnBaseKey(cwd: string, target = activeReviewOwnerTarget()): string {
  const owner = target.gitOwner

  return owner ? `${owner.connectionId}\0${owner.profile}\0${cwd}` : cwd
}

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
// Every change behind the list, including rows past the backend's cap: what Stage all, Revert all
// and Commit act on. Read it only next to a non-empty $reviewFiles.
export const $reviewTotal = atom(0)
// How many of those are wholly new folders, which a revert deletes with everything inside.
export const $reviewNewFolders = atom(0)
export const $reviewLoading = atom(false)
// False when the targeted cwd isn't a git repo (detached/fresh chat, non-repo
// home dir, remote non-repo). Lets the pane hide empty git tabs unless showing
// the read-only turn-diff fallback.
export const $reviewIsRepo = atom(true)

// Largest single-file churn (added + removed) in the current diff.
export const $reviewMaxChurn = computed($reviewFiles, files =>
  files.reduce((max, file) => Math.max(max, file.added + file.removed), 0)
)
// Persisted so a relaunch restores the file you were diffing (its diff is
// re-fetched in refreshReview once the file is confirmed still changed).
export const $reviewSelectedPath = persistentAtom<null | string>(SELECTED_KEY, null, Codecs.nullableText)
export const $reviewDiff = atom<null | string>(null)
export const $reviewDiffLoading = atom(false)

/** Why there is no diff: the gateway refused the file (it lies outside the folder it may show, or is not to be
 *  shown at all), or the read failed. Never the gateway's own text: it can name paths. */
export type ReviewDiffProblem = 'failed' | 'outside' | 'refused'
export const $reviewDiffProblem = atom<null | ReviewDiffProblem>(null)

// Both transports reject with "<status>: <body>"; Electron's IPC puts its own prefix before it.
function reviewDiffProblem(error: unknown): ReviewDiffProblem {
  const refusal = /^(?:Error invoking remote method '[^']+': Error: )?403:(.*)/s.exec(
    error instanceof Error ? error.message : String(error)
  )

  return !refusal ? 'failed' : /\boutside\b/i.test(refusal[1]) ? 'outside' : 'refused'
}

// Files a gateway refused, until it shows them again: no later view may show the change recorded in one.
const refusedFiles = new Map<string, ReviewDiffProblem>()
// One key per file: Git lists `src/a.ts` where a captured edit may keep `src/./a.ts`.
const refusalKey = (root: null | string, path: string) =>
  `${currentGatewayKey()}\0${comparisonPath(withoutDotSegments(cleanPath(resolvePathAgainstBase(path, root))))}`

// Ship state: gh availability + this branch's PR, and a busy flag for the
// commit/push/PR action bar (disables buttons + shows progress).
export const $reviewShipInfo = atom<HermesReviewShipInfo>({ ghReady: false, pr: null })
export const $reviewShipBusy = atom(false)

// True while a commit message is being generated (drives the input's spinner).
export const $reviewCommitMsgBusy = atom(false)

// The pane's repo scope. Null = follow the ACTIVE session's cwd (the classic
// behavior). A tile's rail pins the pane to ITS worktree (`source = 'tile'`);
// primary-chat ChangedFilesCard pins to a turn-resolved git root (`source = 'turn'`)
// which resets cleanly when switching sessions or changing the session cwd.
export const $reviewScopeCwd = atom<null | string>(null)
export const $reviewScopeSource = atom<ReviewScopeSource>('session')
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
// Unique git roots detected across the turn's edited files (first-seen order),
// enabling the header repo switcher when edits span multiple repos/worktrees.
export const $reviewDetectedRepos = atom<string[]>([])

// Captured inline tool diffs from the turn that opened Review, used as a
// read-only fallback when editing outside git or when git has no matching diff.
export const $reviewTurnFiles = atom<ReviewTurnFile[]>([])
export const $reviewTurnRoots = atom<Record<string, string | null>>({})
export const $reviewFallbackMode = atom(false)
export const $reviewDiffFromTurn = atom(false)

/** The repo the pane is reading right now: its pinned scope, else the active
 *  session's cwd. Exported for pane helpers that join repo-relative paths. */
export const reviewRepoCwd = (): null | string => $reviewScopeCwd.get()?.trim() || $currentCwd.get()?.trim() || null

const repoCwd = reviewRepoCwd

type GitBridge = NonNullable<NonNullable<Window['hermesDesktop']>['git']>
type ReviewBridge = NonNullable<GitBridge['review']>

interface ReviewOwnerTarget {
  gitOwner?: GitOwnerRoute
  local?: boolean
}

function sessionIdForTarget(target: string): null | string {
  if (target.startsWith('tile:')) {
    const tileStoredId = target.slice('tile:'.length).trim()

    if (tileStoredId) {
      return tileStoredId
    }
  }

  return $selectedStoredSessionId.get() ?? $activeSessionId.get()
}

function ownerTargetForSession(sessionId: null | string | undefined): ReviewOwnerTarget {
  const owner = knownOwnerForSession(sessionId)

  if (!owner || typeof owner === 'string') {
    return {}
  }

  const mode = ownerConnectionMode(owner)
  const connectionId = owner.connectionId?.trim() || (mode === 'local' ? 'local' : undefined)

  // Webapp's local gateway is still a REST destination. Pin both Git and
  // root discovery to its profile, never the foreground chat's route.
  if (hostHas('nativeHostFiles') && (mode === 'local' || connectionId === 'local')) {
    return { local: true }
  }

  if (connectionId) {
    return {
      gitOwner: {
        connectionId,
        profile: (owner.targetProfile ?? owner.profile)?.trim() || 'default'
      }
    }
  }

  return {}
}

function activeReviewOwnerTarget(): ReviewOwnerTarget {
  return ownerTargetForSession(sessionIdForTarget($reviewScopeTarget.get()))
}

function reviewGit(target = activeReviewOwnerTarget()): GitBridge | undefined {
  if (target.gitOwner) {
    return desktopGitFor(target.gitOwner)
  }

  if (target.local && hostHas('nativeHostFiles')) {
    return typeof window === 'undefined' ? undefined : window.hermesDesktop?.git
  }

  return desktopGit()
}

function reviewFsScope(target = activeReviewOwnerTarget()): DesktopFsSessionScope | undefined {
  if (target.gitOwner) {
    return { owner: target.gitOwner }
  }

  if (target.local) {
    return { owner: { connectionId: 'local' } }
  }

  return undefined
}
let reviewRefreshSeq = 0
let reviewOpenSeq = 0
let reviewRefreshTimer: ReturnType<typeof setTimeout> | null = null
let reviewSelectionSeq = 0
let shipInfoSeq = 0
let shipInfoLastCheckedAt = 0
let suppressScopeMove = false
let suppressOpenRefresh = false

function setReviewOpenSilently(open: boolean): void {
  suppressOpenRefresh = true

  try {
    $reviewOpen.set(open)
  } finally {
    suppressOpenRefresh = false
  }
}

function cancelPendingRefresh(): void {
  if (reviewRefreshTimer) {
    clearTimeout(reviewRefreshTimer)
    reviewRefreshTimer = null
  }
}

// Re-home without the subscription's debounced refresh (the caller reads the new
// repo itself). The old rows and open diff still belong to the previous repo, so
// drop them now: nothing may stage, revert or show them against the new cwd while
// its read is in flight.
function setScopeCwdSilently(next: null | string): void {
  const prevRepo = repoCwd()

  suppressScopeMove = true

  try {
    $reviewScopeCwd.set(next)
  } finally {
    suppressScopeMove = false
  }

  if (repoCwd() !== prevRepo && !sameRepoPath(repoCwd(), prevRepo)) {
    clearReviewSelection()
    $reviewFiles.set([])
  }
}

function reviewCtx(): { cwd: string; review: ReviewBridge } | null {
  const cwd = repoCwd()
  const review = reviewGit()?.review

  return cwd && review ? { cwd, review } : null
}

function reviewReadParams(scopeOverride?: HermesReviewScope): { scope: HermesReviewScope; baseRef: null | string } {
  const scope = scopeOverride ?? $reviewScope.get()

  if (scope !== 'lastTurn') {
    return { scope, baseRef: null }
  }

  const cwd = repoCwd()

  return { scope, baseRef: cwd ? ($reviewTurnBase.get()[turnBaseKey(cwd)] ?? null) : null }
}

function canMutateReview(): boolean {
  return $reviewScope.get() === 'uncommitted' && !$reviewFallbackMode.get() && $reviewIsRepo.get()
}

// The captured turn files of the repo the pane reads, so a same-named file that
// another repo's edit captured never answers this repo's row. Mirrors the open
// path: when no capture is attributed to this repo, the whole turn is the source.
function turnFilesForActiveRepo(repo: null | string): ReviewTurnFile[] {
  const turnFiles = $reviewTurnFiles.get()
  const scoped = repo ? turnFilesForRepo(turnFiles, $reviewTurnRoots.get(), repo) : []

  return scoped.length > 0 ? scoped : [...turnFiles]
}

// Leave the read-only fallback. A captured diff on screen is not the live diff
// of the same path, so drop it (keeping the path) and let the live read fetch it.
// Returns true when it dropped a captured diff.
function leaveFallbackMode(): boolean {
  const dropped = $reviewFallbackMode.get() || $reviewDiffFromTurn.get()

  if (dropped) {
    reviewSelectionSeq += 1
    $reviewDiff.set(null)
    $reviewDiffFromTurn.set(false)
    $reviewDiffLoading.set(false)
  }

  $reviewFallbackMode.set(false)

  return dropped
}

function selectTurnDiffEntry(
  file: HermesReviewFile,
  turnFiles: readonly ReviewTurnFile[],
  repoRoot: null | string
): void {
  const matched = matchTurnFile(turnFiles, file.path, repoRoot)
  const refusal = refusedFiles.get(refusalKey(repoRoot, file.path)) ?? null

  reviewSelectionSeq += 1
  $reviewSelectedPath.set(file.path)
  $reviewDiffProblem.set(refusal)
  $reviewDiff.set((!refusal && matched?.diff) || '')
  $reviewDiffFromTurn.set(!refusal)
  $reviewDiffLoading.set(false)
}

function activateTurnFallback(
  turnFiles: readonly ReviewTurnFile[],
  repoRoot: null | string,
  isRepo: boolean,
  selectPath: null | string
): void {
  cancelPendingRefresh()
  reviewRefreshSeq += 1

  const effectiveRoot = isRepo ? repoRoot : null
  const projected = turnFilesToReviewFiles(turnFiles, effectiveRoot)

  $reviewIsRepo.set(isRepo)
  $reviewFallbackMode.set(true)
  $reviewFiles.set(projected)
  $reviewLoading.set(false)

  const picked =
    (selectPath ? matchReviewFile(projected, selectPath, effectiveRoot) : undefined) ?? projected[0] ?? null

  if (picked) {
    selectTurnDiffEntry(picked, turnFiles, effectiveRoot)
  } else {
    clearReviewSelection()
  }
}

function reconcileSelection(files: readonly HermesReviewFile[], selectionSeq: number): void {
  if (selectionSeq !== reviewSelectionSeq) {
    return
  }

  const selected = $reviewSelectedPath.get()
  const selectedFile = selected ? files.find(file => file.path === selected) : null

  if (selected && !selectedFile) {
    clearReviewSelection()
  } else if (selectedFile && [null, 'failed'].includes($reviewDiffProblem.get())) {
    // A loaded diff is re-read in place: the file may have been rewritten since, and line comments
    // re-check their anchors against what is on screen. A refused file stays as it is.
    void selectReviewFile(selectedFile, { quiet: $reviewDiff.get() !== null && $reviewDiffProblem.get() === null })
  }
}

function tryLastTurnFallback(cwd: string, isRepo: boolean): boolean {
  const turnFiles = $reviewTurnFiles.get()

  if (turnFiles.length === 0) {
    return false
  }

  let source: readonly ReviewTurnFile[] = turnFiles

  if (isRepo) {
    // A repo-backed fallback may show the whole turn (no capture attributed to
    // this repo); a refresh must keep showing what the open showed.
    source = $reviewFallbackMode.get()
      ? turnFilesForActiveRepo(cwd)
      : turnFilesForRepo(turnFiles, $reviewTurnRoots.get(), cwd)
  }

  if (source.length === 0) {
    return false
  }

  activateTurnFallback(source, isRepo ? cwd : null, isRepo, $reviewSelectedPath.get())

  return true
}

function handleNonRepoRefresh(cwd: string, scope: HermesReviewScope): void {
  if (($reviewFallbackMode.get() || scope === 'lastTurn') && tryLastTurnFallback(cwd, false)) {
    return
  }

  $reviewIsRepo.set(false)
  $reviewFallbackMode.set(false)
  $reviewFiles.set([])
  clearReviewSelection()
}

function handleMissingReviewCtx(): void {
  if ($reviewFallbackMode.get() && $reviewTurnFiles.get().length > 0) {
    $reviewIsRepo.set(false)
    $reviewLoading.set(false)

    return
  }

  $reviewFiles.set([])
  $reviewIsRepo.set(false)
  $reviewLoading.set(false)
}

// ── Reads ────────────────────────────────────────────────────────────────────

// The list and its counts always come from the same read, whichever path opened the pane.
function setListedChanges(result: HermesReviewList): void {
  $reviewTotal.set(result.total ?? result.files.length)
  $reviewNewFolders.set(result.newFolders ?? result.files.filter(file => file.path.endsWith('/')).length)
  $reviewFiles.set(result.files)
}

// A focus refresh must not evict the selected capture just because an unrelated
// file changed. Switch back to Git when it can supply this file again.
function applyRefreshedFiles(
  cwd: string,
  scope: HermesReviewScope,
  result: HermesReviewList,
  selectionSeq: number
): void {
  const { files } = result
  const selected = $reviewSelectedPath.get()

  if ($reviewFallbackMode.get() && selected && !files.some(file => file.path === selected)) {
    return
  }

  const keepCaptured = scope === 'lastTurn' || $reviewFallbackMode.get()

  if (files.length === 0 && keepCaptured && tryLastTurnFallback(cwd, true)) {
    return
  }

  const ownsSelection = selectionSeq === reviewSelectionSeq
  // A captured diff dropped here (even one the user picked mid-read) must be
  // replaced by the live diff, not left as "No diff".
  const dropped = leaveFallbackMode()

  setListedChanges(result)
  reconcileSelection(files, ownsSelection || dropped ? reviewSelectionSeq : selectionSeq)
}

export async function refreshReview(): Promise<boolean> {
  cancelPendingRefresh()

  const intentCwd = repoCwd()
  const intentGatewayKey = currentGatewayKey()
  const ownerTarget = activeReviewOwnerTarget()
  const fsScope = reviewFsScope(ownerTarget)
  const review = reviewGit(ownerTarget)?.review
  const ctx = intentCwd && review ? { cwd: intentCwd, review } : null
  const seq = (reviewRefreshSeq += 1)
  const selectionSeq = reviewSelectionSeq
  const ownsList = () =>
    seq === reviewRefreshSeq && repoCwd() === intentCwd && currentGatewayKey() === intentGatewayKey

  if (!$reviewOpen.get()) {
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

  if (!ctx) {
    if (ownsList()) {
      handleMissingReviewCtx()
    }

    return ownsList()
  }

  const { cwd, review: activeReview } = ctx
  const probeAvailable = canProbeGitRoot(fsScope)

  if (!probeAvailable) {
    $reviewIsRepo.set(true)
  }

  $reviewLoading.set(true)

  const repoProbe = probeAvailable ? probeIsGitRepo(cwd, fsScope) : Promise.resolve<boolean | null>(null)
  const { scope, baseRef } = reviewReadParams()

  try {
    const [probedIsRepo, result] = await Promise.all([repoProbe, activeReview.list(cwd, scope, baseRef)])

    // Ignore a result that resolved after the cwd moved on.
    if (!ownsList()) {
      return false
    }

    const listProvedRepo = result.files.length > 0 || Boolean(result.base)

    if (probedIsRepo === false && !listProvedRepo) {
      handleNonRepoRefresh(cwd, scope)

      return true
    }

    $reviewIsRepo.set(true)

    // Every change git reports, with no name filter: Revert all, Stage all and
    // Commit act on the whole tree, so a change left out here is lost or
    // committed without the user ever seeing it.
    applyRefreshedFiles(cwd, scope, result, selectionSeq)

    return true
  } catch {
    const probedIsRepo = await repoProbe

    // A failed read keeps the captured fallback on screen rather than blanking it.
    if (ownsList() && !($reviewFallbackMode.get() && tryLastTurnFallback(cwd, probedIsRepo !== false))) {
      $reviewIsRepo.set(probedIsRepo !== false)
      $reviewFiles.set([])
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

  cancelPendingRefresh()
  reviewRefreshSeq += 1

  reviewRefreshTimer = setTimeout(() => {
    reviewRefreshTimer = null
    void refreshReview()
  }, REVIEW_REFRESH_DEBOUNCE_MS)
}

export function selectReviewScope(scope: HermesReviewScope): void {
  // A newer choice: a card open still probing must not overwrite it.
  reviewOpenSeq += 1
  $reviewFallbackMode.set(false)
  $reviewDiffFromTurn.set(false)
  $reviewScope.set(scope)
  clearReviewSelection()
  void refreshReview()
}

/** Show one file's diff. A `quiet` re-read keeps the diff on screen until the new one is in (no
 *  skeleton), and keeps it for good when the read fails. */
export async function selectReviewFile(file: HermesReviewFile, { quiet = false } = {}): Promise<void> {
  if (quiet && $reviewDiffLoading.get()) {
    return
  }

  if ($reviewFallbackMode.get()) {
    const repo = $reviewIsRepo.get() ? repoCwd() : null

    selectTurnDiffEntry(file, turnFilesForActiveRepo(repo), repo)

    return
  }

  const seq = (reviewSelectionSeq += 1)
  $reviewSelectedPath.set(file.path)
  $reviewDiffFromTurn.set(false)
  $reviewDiffProblem.set(null)

  const intentCwd = repoCwd()
  const ctx = reviewCtx()

  const ownsSelection = () =>
    seq === reviewSelectionSeq && $reviewSelectedPath.get() === file.path && repoCwd() === intentCwd

  if (!ctx) {
    if (ownsSelection()) {
      $reviewDiff.set(null)
    }

    return
  }

  const showTurnDiff = (): void => {
    const match = matchTurnFile(
      turnFilesForRepo($reviewTurnFiles.get(), $reviewTurnRoots.get(), ctx.cwd),
      file.path,
      ctx.cwd
    )

    $reviewDiff.set(match?.diff ?? '')
    $reviewDiffFromTurn.set(Boolean(match?.diff))
  }

  const refusal = refusalKey(ctx.cwd, file.path)
  $reviewDiffLoading.set(!quiet)

  try {
    const { scope, baseRef } = reviewReadParams()
    const diff = await ctx.review.diff(ctx.cwd, file.path, scope, baseRef, file.staged)
    refusedFiles.delete(refusal)

    if (!ownsSelection()) {
      return
    }

    if (diff) {
      $reviewDiff.set(diff)
      $reviewDiffFromTurn.set(false)
    } else {
      showTurnDiff()
    }
  } catch (error) {
    const read = reviewDiffProblem(error)

    if (read !== 'failed') {
      refusedFiles.set(refusal, read)
    }

    if (ownsSelection()) {
      const problem = refusedFiles.get(refusal) ?? read

      if (quiet && problem === 'failed') {
        return // the diff on screen stays
      }

      $reviewDiffProblem.set(problem)

      // A refused file stays hidden, the change this chat recorded in it included.
      if (problem === 'failed') {
        showTurnDiff()
      } else {
        $reviewDiff.set('')
        $reviewDiffFromTurn.set(false)
      }
    }
  } finally {
    if (ownsSelection()) {
      $reviewDiffLoading.set(false)
    }
  }
}

/** The diff Review would show for `path` now, for re-checking line comments: '' when the file no
 *  longer differs, null when it cannot be read. */
export async function readReviewDiff(path: string): Promise<null | string> {
  const repo = $reviewIsRepo.get() ? repoCwd() : null

  if ($reviewFallbackMode.get()) {
    return matchTurnFile(turnFilesForActiveRepo(repo), path, repo)?.diff ?? ''
  }

  const ctx = reviewCtx()

  if (!ctx) {
    return null
  }

  const listed = $reviewFiles.get().find(file => file.path === path)

  if (!listed) {
    return ''
  }

  const { scope, baseRef } = reviewReadParams()

  return ctx.review.diff(ctx.cwd, path, scope, baseRef, listed.staged).catch(() => null)
}

export function clearReviewSelection(): void {
  reviewSelectionSeq += 1
  $reviewSelectedPath.set(null)
  $reviewDiff.set(null)
  $reviewDiffFromTurn.set(false)
  $reviewDiffLoading.set(false)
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

    if (seq === shipInfoSeq && repoCwd() === ctx.cwd) {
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

function revealPaneSurface(): void {
  if (isNarrowViewport()) {
    // Open is where Review stands in the wide layout; here only the overlay puts it on screen.
    togglePaneReveal(REVIEW_PANE_ID, 'open')

    return
  }

  revealTreePane(REVIEW_PANE_ID)
}

function resetTurnContext(): void {
  $reviewDetectedRepos.set([])
  $reviewTurnFiles.set([])
  $reviewTurnRoots.set({})
  $reviewFallbackMode.set(false)
  $reviewDiffFromTurn.set(false)
}

// Identical folder names on different machines do not identify the same repo.
function setReviewOwner(target: string): void {
  if ($reviewScopeTarget.get() !== target) {
    resetTurnContext()
    clearReviewSelection()
    $reviewFiles.set([])
    $reviewScopeTarget.set(target)
  }
}

/** Open the pane scoped to `scopeCwd` (a tile's worktree), or to the active
 *  session's cwd when null — see `$reviewScopeCwd`. Keep the originating
 *  composer target alongside it for agent-ship actions. */
export function openReview(scopeCwd: null | string = null, scopeTarget = 'main'): void {
  const trimmed = scopeCwd?.trim() || null
  const target = scopeTarget.trim() || 'main'
  // Portal's `+` menu passes `$focusedWorkspaceCwd` with the default `'main'`
  // target even when the primary chat is focused. Pinning that path as a tile
  // would freeze the pane on the old folder across subsequent primary session
  // switches — keep `'session'` tracking whenever it already matches `$currentCwd`.
  const isTilePin = Boolean(trimmed) && (target !== 'main' || !sameRepoPath(trimmed, $currentCwd.get()))

  reviewOpenSeq += 1
  $reviewScopeSource.set(isTilePin ? 'tile' : 'session')
  leaveFallbackMode()
  setScopeCwdSilently(isTilePin ? trimmed : null)
  setReviewOwner(target)
  // Picking the Review tab runs this again while it is open: still a use, not another opening.
  recordFeatureUse('review_pane', Date.now(), !$reviewOpen.get())
  setReviewOpenSilently(true)
  void refreshReview()
  void refreshShipInfo()
}

export function closeReview(): void {
  reviewOpenSeq += 1
  noteAreaClosed('review_pane')
  $reviewOpen.set(false)
  $reviewScopeSource.set('session')
  $reviewScopeCwd.set(null)
  $reviewScopeTarget.set('main')

  // The automatic pick belonged to that open; the user's scope comes back.
  $reviewAutoScope.set(null)
  resetTurnContext()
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

function setAutoScope(scope: HermesReviewScope): void {
  const current = $reviewScope.get()

  if (scope === current) {
    return
  }

  // A diff fetched under the previous scope is not this scope's diff.
  clearReviewSelection()
  $reviewAutoScope.set(scope === $reviewScopePref.get() ? null : scope)
}

interface ScopeCandidate {
  baseRef: null | string
  scope: HermesReviewScope
}

function buildScopeCandidates(cwd: string): ScopeCandidate[] {
  const candidates: ScopeCandidate[] = [{ baseRef: null, scope: 'uncommitted' }]
  const turnBase = $reviewTurnBase.get()[turnBaseKey(cwd)]

  if (turnBase) {
    candidates.push({ baseRef: turnBase, scope: 'lastTurn' })
  }

  candidates.push({ baseRef: null, scope: 'branch' })

  return candidates
}

function findMatchedFile(
  files: readonly HermesReviewFile[],
  selectPath: null | string,
  targetPaths: readonly string[],
  cwd: string
): HermesReviewFile | undefined {
  if (selectPath) {
    return matchReviewFile(files, selectPath, cwd)
  }

  if (targetPaths.length > 0) {
    for (const path of targetPaths) {
      const hit = matchReviewFile(files, path, cwd)

      if (hit) {
        return hit
      }
    }

    return undefined
  }

  return files[0]
}

// One scope's changes, or null when the read failed: a failed read moves
// on to the next scope and then to the captured turn diff instead of ending
// the open on an empty list.
async function listScopeFiles(
  review: ReviewBridge,
  cwd: string,
  candidate: ScopeCandidate
): Promise<HermesReviewList | null> {
  try {
    return await review.list(cwd, candidate.scope, candidate.baseRef)
  } catch {
    return null
  }
}

async function resolveAndOpenRepoScope(params: {
  cwd: string
  /** The card open this read belongs to; a newer review action supersedes it. */
  openSeq?: number
  selectPath: null | string
  targetPaths: readonly string[]
  turnFiles: readonly ReviewTurnFile[]
  turnRoots: Record<string, string | null>
}): Promise<boolean> {
  const { cwd, openSeq, selectPath, targetPaths, turnFiles, turnRoots } = params

  cancelPendingRefresh()

  const ctx = reviewCtx()
  const seq = (reviewRefreshSeq += 1)

  const ownsList = () =>
    seq === reviewRefreshSeq && repoCwd() === cwd && (openSeq === undefined || openSeq === reviewOpenSeq)

  if (!$reviewOpen.get() || !ctx || ctx.cwd !== cwd) {
    return false
  }

  $reviewIsRepo.set(true)
  leaveFallbackMode()
  $reviewLoading.set(true)

  let uncommitted: HermesReviewList = { base: null, files: [] }

  for (const candidate of buildScopeCandidates(cwd)) {
    const listed = await listScopeFiles(ctx.review, cwd, candidate)

    if (!ownsList()) {
      return false
    }

    if (!listed) {
      continue
    }

    if (candidate.scope === 'uncommitted') {
      uncommitted = listed
    }

    const matched = findMatchedFile(listed.files, selectPath, targetPaths, cwd)

    if (matched) {
      setAutoScope(candidate.scope)
      setListedChanges(listed)
      $reviewLoading.set(false)

      if (selectPath) {
        await selectReviewFile(matched)
      } else {
        reconcileSelection(listed.files, reviewSelectionSeq)
      }

      return true
    }
  }

  const repoTurnFiles = turnFilesForRepo(turnFiles, turnRoots, cwd)
  const fallbackFiles = repoTurnFiles.length > 0 ? repoTurnFiles : turnFiles

  const hasTurnMatch = selectPath
    ? Boolean(matchTurnFile(fallbackFiles, selectPath, cwd)?.diff)
    : fallbackFiles.some(file => Boolean(file.diff))

  if (hasTurnMatch) {
    activateTurnFallback(fallbackFiles, cwd, true, selectPath)

    return true
  }

  setAutoScope('uncommitted')
  setListedChanges(uncommitted)
  $reviewLoading.set(false)

  return true
}

function pickTargetRepo(params: {
  baseCwd: null | string
  clickedPath: null | string
  failed: readonly string[]
  probeAvailable: boolean
  repos: readonly string[]
  rootByPath: Record<string, string | null>
  scopeCwd: null | string
}): null | string {
  const { baseCwd, clickedPath, failed, probeAvailable, repos, rootByPath, scopeCwd } = params
  // A failed root lookup is unknown, not a confirmed non-repo: read the chat (or
  // tile) folder and let its list read decide, which keeps refresh and retry.
  // Only for a file under that folder: one outside it would tail-match a
  // same-named file there, or list other repos' captures as that repo's.
  const unknownRootTarget = scopeCwd?.trim() || baseCwd || null
  const failedUnder = unknownRootTarget ? failed.filter(path => isUnderPath(unknownRootTarget, path)) : []

  if (!probeAvailable) {
    return scopeCwd?.trim() || $currentCwd.get()?.trim() || null
  }

  if (clickedPath) {
    return failedUnder.includes(clickedPath) ? unknownRootTarget : (rootByPath[clickedPath] ?? null)
  }

  if (scopeCwd?.trim()) {
    const matchingTile = repos.find(repo => sameRepoPath(repo, scopeCwd))

    if (matchingTile) {
      return matchingTile
    }
  }

  return repos[0] ?? (failedUnder.length > 0 ? unknownRootTarget : null)
}

async function discoverTurnRepos(params: {
  clickedPath: null | string
  fsScope?: DesktopFsSessionScope
  probeAvailable: boolean
  rawTurnFiles: NonNullable<ReviewTurnOpenOptions['turnFiles']>
}): Promise<TurnRepoDiscovery> {
  const { clickedPath, fsScope, probeAvailable, rawTurnFiles } = params

  if (!probeAvailable) {
    return { failed: [], repos: [], rootByPath: {} }
  }

  if (rawTurnFiles.length > 0) {
    return resolveTurnFileRepos(rawTurnFiles, null, fsScope)
  }

  if (!clickedPath) {
    return { failed: [], repos: [], rootByPath: {} }
  }

  try {
    const trimmedRoot = (await desktopGitRoot(clickedPath, fsScope))?.trim() || null

    return { failed: [], repos: trimmedRoot ? [trimmedRoot] : [], rootByPath: { [clickedPath]: trimmedRoot } }
  } catch {
    return { failed: [clickedPath], repos: [], rootByPath: {} }
  }
}

function applyNonRepoTurnOpen(
  turnFiles: readonly ReviewTurnFile[],
  clickedPath: null | string,
  tile: { cwd: null | string; isTile: boolean }
): void {
  // A tile-owned fallback stays the tile's: a primary chat switch must not drop it.
  $reviewScopeSource.set(tile.isTile ? 'tile' : 'session')
  setScopeCwdSilently(tile.isTile ? tile.cwd : null)

  if (turnFiles.length > 0) {
    activateTurnFallback(turnFiles, null, false, clickedPath)

    return
  }

  cancelPendingRefresh()
  reviewRefreshSeq += 1
  $reviewIsRepo.set(false)
  $reviewFallbackMode.set(false)
  $reviewFiles.set([])
  clearReviewSelection()
  $reviewLoading.set(false)
}

interface TurnOpenParams {
  clickedPath: null | string
  options?: ReviewTurnOpenOptions
  scopeCwd: null | string
  scopeTarget: string
}

// The current turn-backed read (a card open, or a repo pick re-probing the turn's
// captures) while it still discovers repos or probes scopes. A chat switch must
// cancel it and re-read, since it carries the previous chat's turn files; a
// superseded read or an ordinary refresh in flight is not such a read.
let pendingTurnOpenSeq: null | number = null
// Who started that read. While a card open discovers, $reviewScopeSource still
// names the previous pane owner, so a primary chat switch consults this instead.
let pendingTurnOpenOwner: 'primary' | 'tile' = 'primary'

async function trackTurnRead(openSeq: number, owner: 'primary' | 'tile', read: () => Promise<unknown>): Promise<void> {
  pendingTurnOpenSeq = openSeq
  pendingTurnOpenOwner = owner

  try {
    await read()
  } finally {
    if (pendingTurnOpenSeq === openSeq) {
      pendingTurnOpenSeq = null
    }
  }
}

async function openReviewFromTurn(params: TurnOpenParams): Promise<void> {
  const openSeq = (reviewOpenSeq += 1)
  const owner = Boolean(params.scopeCwd?.trim()) || params.scopeTarget.trim() !== 'main' ? 'tile' : 'primary'

  await trackTurnRead(openSeq, owner, () => runTurnOpen(params, openSeq))
}

async function runTurnOpen(params: TurnOpenParams, openSeq: number): Promise<void> {
  const { options, scopeCwd, scopeTarget } = params
  const wasOpen = $reviewOpen.get()
  const target = scopeTarget.trim() || 'main'

  if (!wasOpen) {
    setReviewOpenSilently(true)
    recordFeatureUse('review_pane')
  }

  $reviewLoading.set(true)
  revealPaneSurface()

  const baseCwd = options?.baseCwd?.trim() || scopeCwd?.trim() || $currentCwd.get()?.trim() || null
  // Resolve relative tool paths once, so discovery, matching and fallback rows
  // all name the file the tool edited (`src/a.ts` in `/repo/pkg`).
  const rawTurnFiles = resolveTurnFilePaths(options?.turnFiles ?? [], baseCwd)
  const clickedPath = params.clickedPath ? resolvePathAgainstBase(params.clickedPath, baseCwd) : null
  const turnFiles = toReviewTurnFiles(rawTurnFiles)
  const fsScope = reviewFsScope(ownerTargetForSession(sessionIdForTarget(target)))
  const probeAvailable = canProbeGitRoot(fsScope)
  const { failed, repos, rootByPath } = await discoverTurnRepos({ clickedPath, fsScope, probeAvailable, rawTurnFiles })

  if (openSeq !== reviewOpenSeq || !$reviewOpen.get()) {
    return
  }

  // Take the composer target only once the open commits: a cancelled open must
  // not leave the previous owner's pane on this target.
  setReviewOwner(target)
  $reviewTurnFiles.set(turnFiles)
  $reviewTurnRoots.set(rootByPath)
  $reviewDetectedRepos.set(repos)

  const targetRepo = pickTargetRepo({ baseCwd, clickedPath, failed, probeAvailable, repos, rootByPath, scopeCwd })
  const isTile = Boolean(scopeCwd?.trim()) || target !== 'main'

  if (!targetRepo) {
    applyNonRepoTurnOpen(turnFiles, clickedPath, { cwd: scopeCwd?.trim() || null, isTile })

    return
  }

  const prevRepo = repoCwd()
  const matchesSession = sameRepoPath(targetRepo, $currentCwd.get())
  const nextSource: ReviewScopeSource = isTile ? 'tile' : matchesSession ? 'session' : 'turn'

  if (!sameRepoPath(prevRepo, targetRepo)) {
    clearReviewSelection()
    $reviewFiles.set([])
  }

  $reviewScopeSource.set(nextSource)
  setScopeCwdSilently(nextSource === 'session' ? null : targetRepo)
  void refreshShipInfo()

  const repoTurnFiles = turnFilesForRepo(turnFiles, rootByPath, targetRepo)
  const fallbackPaths = (repoTurnFiles.length > 0 ? repoTurnFiles : turnFiles).map(file => file.path)

  await resolveAndOpenRepoScope({
    cwd: targetRepo,
    openSeq,
    selectPath: clickedPath,
    targetPaths: clickedPath ? [clickedPath] : fallbackPaths,
    turnFiles,
    turnRoots: rootByPath
  })
}

/**
 * Open the review pane and bring it into view. Unlike `toggleReview` this never
 * closes an already-open pane — it's the "take me to the diff" entry point used
 * by the transcript's changed-files card.
 */
export function revealReview(
  scopeCwd: null | string = null,
  scopeTarget = 'main',
  options?: ReviewTurnOpenOptions
): void {
  if (options?.turnFiles && options.turnFiles.length > 0) {
    void openReviewFromTurn({ clickedPath: null, options, scopeCwd, scopeTarget })

    return
  }

  const wasOpen = $reviewOpen.get()
  const target = scopeTarget.trim() || 'main'
  const trimmed = scopeCwd?.trim() || null

  // A newer reveal, even of the context already shown, supersedes a card open
  // still discovering its repo. That open left the pane on its loading
  // skeleton, so an open pane re-reads whatever the reveal leaves in place.
  const cancelsTurnOpen = pendingTurnOpenSeq === reviewOpenSeq

  reviewOpenSeq += 1

  if (!wasOpen) {
    openReview(trimmed, target)
  } else if (($reviewScopeCwd.get() ?? null) !== trimmed || $reviewScopeTarget.get() !== target) {
    $reviewScopeSource.set(trimmed ? 'tile' : 'session')
    leaveFallbackMode()
    setReviewOwner(target)
    setScopeCwdSilently(trimmed)
    void refreshReview()
    void refreshShipInfo()
  }

  if (wasOpen && cancelsTurnOpen) {
    void refreshReview()
  }

  revealPaneSurface()
}

/**
 * Open the review pane on one file's diff. Resolves the file's git root when
 * launched from primary chat or with turn files, falls back across git scopes
 * (`uncommitted` → `lastTurn` → `branch`) when edits were already committed,
 * and falls back read-only to the captured turn diff when git has no diff.
 */
export async function openReviewForPath(
  path: string,
  scopeCwd: null | string = null,
  scopeTarget = 'main',
  options?: ReviewTurnOpenOptions
): Promise<void> {
  const trimmedScope = scopeCwd?.trim() || null
  const hasTurnFiles = Boolean(options?.turnFiles?.length)

  if (trimmedScope && !hasTurnFiles) {
    const wasOpen = $reviewOpen.get()
    const target = scopeTarget.trim() || 'main'

    reviewOpenSeq += 1
    $reviewScopeSource.set('tile')
    setReviewOwner(target)
    setScopeCwdSilently(trimmedScope)

    if (!wasOpen) {
      setReviewOpenSilently(true)
      recordFeatureUse('review_pane')
      void refreshShipInfo()
    }

    revealPaneSurface()

    await resolveAndOpenRepoScope({
      cwd: trimmedScope,
      selectPath: path,
      targetPaths: [path],
      turnFiles: $reviewTurnFiles.get(),
      turnRoots: $reviewTurnRoots.get()
    })

    return
  }

  await openReviewFromTurn({ clickedPath: path, options, scopeCwd: trimmedScope, scopeTarget })
}

/** Switch the open Review pane to another detected repository/worktree. */
export async function switchReviewRepo(targetRepo: string): Promise<void> {
  const trimmed = targetRepo.trim()

  if (!trimmed) {
    return
  }

  const matchesSession = sameRepoPath(trimmed, $currentCwd.get())
  const keepTile = $reviewScopeSource.get() === 'tile'
  const nextSource: ReviewScopeSource = keepTile ? 'tile' : matchesSession ? 'session' : 'turn'

  // The user's repo choice supersedes a card open still discovering repos.
  reviewOpenSeq += 1
  $reviewScopeSource.set(nextSource)
  setScopeCwdSilently(nextSource === 'session' ? null : trimmed)
  clearReviewSelection()
  void refreshShipInfo()

  const turnFiles = $reviewTurnFiles.get()
  const turnRoots = $reviewTurnRoots.get()
  const repoTurnFiles = turnFilesForRepo(turnFiles, turnRoots, trimmed)

  if (repoTurnFiles.length > 0) {
    // Turn-backed like a card open: a chat switch while it lists must cancel it
    // and re-read, or its clean result installs the previous chat's captures.
    const openSeq = reviewOpenSeq

    await trackTurnRead(openSeq, keepTile ? 'tile' : 'primary', () =>
      resolveAndOpenRepoScope({
        cwd: trimmed,
        openSeq,
        selectPath: null,
        targetPaths: repoTurnFiles.map(file => file.path),
        turnFiles,
        turnRoots
      })
    )
  } else {
    leaveFallbackMode()
    await refreshReview()
  }
}

/** Unpin a turn/tile-scoped Review pane and return to the active session's cwd. */
export function resetReviewScopeToSession(): void {
  reviewOpenSeq += 1
  $reviewScopeSource.set('session')
  // The chat folder belongs to the main composer: a tile target here would send
  // "Ask Hermes to open PR" for the main repo to the tile's chat.
  setReviewOwner('main')
  leaveFallbackMode()
  clearReviewSelection()
  setScopeCwdSilently(null)

  if ($reviewOpen.get()) {
    void refreshReview()
    void refreshShipInfo()
  }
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
  if (!canMutateReview()) {
    return
  }

  await reviewGit()?.review?.stage(repoCwd() ?? '', path)
  await afterMutation()
}

export async function unstageReviewFile(path: null | string): Promise<void> {
  if (!canMutateReview()) {
    return
  }

  await reviewGit()?.review?.unstage(repoCwd() ?? '', path)
  await afterMutation()
}

export async function revertReviewFile(path: null | string): Promise<void> {
  if (!canMutateReview()) {
    return
  }

  await reviewGit()?.review?.revert(repoCwd() ?? '', path)
  await afterMutation()
}

// Revert is destructive (discards working-tree edits with no undo), so it always
// routes through a confirm dialog. The target is `{ path }` where `path === null`
// means "revert all"; `undefined` means no confirm is open. We wrap the path in
// an object so the `null` ("all") case is distinguishable from "closed".
export const $reviewRevertTarget = atom<{ path: null | string } | undefined>(undefined)

/** Open the revert confirm for a single file, or `null` for all changes. */
export function requestRevert(path: null | string): void {
  if (!canMutateReview()) {
    return
  }

  $reviewRevertTarget.set({ path })
}

export function cancelRevert(): void {
  $reviewRevertTarget.set(undefined)
}

/** Confirm the pending revert (closes the dialog, then performs it). */
export async function confirmRevert(): Promise<void> {
  const target = $reviewRevertTarget.get()

  $reviewRevertTarget.set(undefined)

  if (target) {
    await revertReviewFile(target.path)
  }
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

  if (!ctx || !message.trim() || !canMutateReview()) {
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

function shouldAutoRefreshOpenPane(): boolean {
  if (!$reviewOpen.get()) {
    return false
  }

  // Keep a non-repo turn-diff fallback intact instead of wiping it with an empty git probe.
  return !($reviewFallbackMode.get() && !$reviewIsRepo.get())
}

$workspaceChangeTick.subscribe(() => {
  if (shouldAutoRefreshOpenPane()) {
    scheduleReviewRefresh()
  }
})

// Turn settled: final list refresh + the slower gh/PR re-check. `$busy` is the
// ACTIVE session's flag, so this settle edge only fires for the foreground turn.
let prevBusy = $busy.get()

$busy.subscribe(busy => {
  if (prevBusy && !busy && shouldAutoRefreshOpenPane()) {
    scheduleReviewRefresh()
    refreshShipInfoIfStale()
  }

  prevBusy = busy
})

// Turn-start order of each capture: a slow root lookup must not overwrite the
// baseline a newer turn already wrote for that root.
let turnBaseCaptureSeq = 0
const turnBaseWrittenSeq = new Map<string, number>()

function recordTurnBaseInOrder(key: string, sha: string, seq: number): void {
  if ((turnBaseWrittenSeq.get(key) ?? 0) > seq) {
    return
  }

  turnBaseWrittenSeq.set(key, seq)
  recordTurnBase(key, sha)
}

// HEAD at turn start, keyed by the turn's cwd and, when that cwd sits below its
// repo root, by the root too: an open from the changed-files card pins the pane
// to the edited file's git root and reads the lastTurn baseline there. The cwd
// entry is published as soon as HEAD resolves, before the root lookup.
async function captureTurnBase(cwd: string, runtimeId?: string): Promise<void> {
  const seq = (turnBaseCaptureSeq += 1)
  const target = ownerTargetForSession(runtimeId)
  const fsScope = reviewFsScope(target)
  const sha = await reviewGit(target)?.review?.revParse(cwd, 'HEAD')

  if (!sha) {
    return
  }

  recordTurnBaseInOrder(turnBaseKey(cwd, target), sha, seq)

  const root = canProbeGitRoot(fsScope) ? (await desktopGitRoot(cwd, fsScope).catch(() => null))?.trim() : null

  if (root && root !== cwd) {
    recordTurnBaseInOrder(turnBaseKey(root, target), sha, seq)
  }
}

// Last-turn baseline capture: HEAD per repo cwd at the moment a turn started in
// that repo. Driven off $sessionStates (every session — tiles and background
// sessions included) rather than $busy, which only mirrors the foreground: a
// pinned tile worktree or a background turn would otherwise inherit the wrong
// (or no) baseline. Best-effort — a non-repo / remote backend resolves null and
// lastTurn simply shows empty for that cwd.
let prevBusyByRuntime: Record<string, boolean> = Object.fromEntries(
  Object.entries($sessionStates.get()).map(([runtimeId, state]) => [runtimeId, state.busy])
)

$sessionStates.subscribe(states => {
  const nextBusy: Record<string, boolean> = {}

  for (const [runtimeId, state] of Object.entries(states)) {
    nextBusy[runtimeId] = state.busy
    const wasBusy = prevBusyByRuntime[runtimeId] ?? false

    if (state.busy && !wasBusy) {
      const cwd = state.cwd?.trim()

      if (cwd) {
        void captureTurnBase(cwd, runtimeId)
      }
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
  if ($reviewOpen.get()) {
    clearReviewSelection()
    $reviewFiles.set([])
    $reviewLoading.set(true)
    scheduleReviewRefresh()
    void refreshShipInfo()
  }
}

function handlePrimarySessionChanged(): void {
  const source = $reviewScopeSource.get()
  const pendingOwner = pendingTurnOpenSeq === reviewOpenSeq ? pendingTurnOpenOwner : null

  // A tile's card open still discovering belongs to the tile, whatever the pane
  // showed before it.
  if (pendingOwner === 'tile') {
    return
  }

  // Tile-pinned review belongs to the tile, not the primary session. A primary
  // card open begun over it still carries the previous chat's turn files, so
  // cancel that open and leave the tile's review as it is.
  if (source === 'tile') {
    if (pendingOwner === 'primary') {
      reviewOpenSeq += 1
      $reviewLoading.set(false)
    }

    return
  }

  // The git list and the open diff of the same repo stay valid across chats, and a
  // cwd change re-homes the pane through $currentCwd. Re-read when the chat
  // lives on another gateway, shows the previous chat's captured turn diff, or
  // the current card open is still running with that chat's turn files.
  const nextGatewayKey = currentGatewayKey()
  const gatewayChanged = nextGatewayKey !== prevGatewayKey

  prevGatewayKey = nextGatewayKey

  const needsReread =
    gatewayChanged || $reviewFallbackMode.get() || $reviewDiffFromTurn.get() || pendingTurnOpenSeq === reviewOpenSeq

  reviewOpenSeq += 1
  resetTurnContext()

  if (source === 'turn') {
    $reviewScopeSource.set('session')
    $reviewScopeCwd.set(null)

    return
  }

  if (needsReread && $reviewOpen.get()) {
    onReviewRepoMoved()
  }
}

// Keyed on the stored chat, not the runtime id: a resumed or recovered runtime
// rebinds $activeSessionId for the same chat, which is not a chat switch.
let prevStoredSessionId = $selectedStoredSessionId.get()

$selectedStoredSessionId.subscribe(next => {
  if (next !== prevStoredSessionId) {
    prevStoredSessionId = next
    handlePrimarySessionChanged()
  }
})

let prevCurrentCwd = $currentCwd.get()

$currentCwd.subscribe(next => {
  if (next === prevCurrentCwd) {
    return
  }

  prevCurrentCwd = next

  const source = $reviewScopeSource.get()

  if (source === 'tile') {
    return
  }

  if (source === 'turn') {
    resetTurnContext()
    $reviewScopeSource.set('session')
    $reviewScopeCwd.set(null)

    return
  }

  if (!$reviewScopeCwd.get()) {
    $reviewFallbackMode.set(false)
    onReviewRepoMoved()
  }
})

let prevScopeCwd = $reviewScopeCwd.get()

$reviewScopeCwd.subscribe(scope => {
  if (scope !== prevScopeCwd) {
    prevScopeCwd = scope

    if (!suppressScopeMove) {
      onReviewRepoMoved()
    }
  }
})

let prevReviewOpen = $reviewOpen.get()

$reviewOpen.subscribe(open => {
  const becameOpen = open && !prevReviewOpen
  prevReviewOpen = open

  // Portal's chat-tool-panel restores `$reviewOpen.set(true)` directly when
  // switching back to a chat whose Review pane was open. Schedule a refresh so
  // stale `$reviewIsRepo = false` from a prior non-repo chat or boot state is
  // replaced with the active chat's repo truth.
  if (becameOpen && !suppressOpenRefresh && shouldAutoRefreshOpenPane()) {
    $reviewLoading.set(true)
    scheduleReviewRefresh()
    void refreshShipInfo()
  }
})

const currentGatewayKey = (): string => {
  const target = activeReviewOwnerTarget()

  if (target.gitOwner) {
    return `owner-remote\0${target.gitOwner.connectionId}\0${target.gitOwner.profile}`
  }

  if (target.local) {
    return 'owner-local'
  }

  const scope = $apiRequestScope.get()

  return `${desktopFsCacheKey($connection.get())}\0${scope.connectionId ?? ''}\0${scope.profile ?? ''}`
}

let prevGatewayKey = currentGatewayKey()

function onGatewayScopeChanged(): void {
  const nextKey = currentGatewayKey()

  if (nextKey === prevGatewayKey) {
    return
  }

  prevGatewayKey = nextKey

  if (shouldAutoRefreshOpenPane()) {
    onReviewRepoMoved()
  }
}

$connection.subscribe(onGatewayScopeChanged)
$apiRequestScope.subscribe(onGatewayScopeChanged)
$sessions.subscribe(onGatewayScopeChanged)
$sessionTiles.subscribe(onGatewayScopeChanged)

if (typeof window !== 'undefined') {
  window.addEventListener('focus', () => {
    if (shouldAutoRefreshOpenPane()) {
      scheduleReviewRefresh()
      refreshShipInfoIfStale()
    }
  })
}