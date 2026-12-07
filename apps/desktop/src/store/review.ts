import { atom, computed } from 'nanostores'

import { $apiRequestScope } from '@/api/client'
import { togglePaneReveal } from '@/components/pane-shell'
import { isNarrowViewport, isPaneVisible, revealTreePane } from '@/components/pane-shell/tree/store'
import type { HermesReviewFile, HermesReviewScope, HermesReviewShipInfo } from '@/global'
import { desktopFsCacheKey, desktopGitRoot } from '@/lib/desktop-fs'
import { desktopGit } from '@/lib/desktop-git'
import { isExcludedPath } from '@/lib/excluded-paths'
import { requestOneShot } from '@/lib/oneshot'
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
  resolveTurnFileRepos,
  type ReviewScopeSource,
  type ReviewTurnFile,
  type ReviewTurnOpenOptions,
  sameRepoPath,
  toReviewTurnFiles,
  turnFilesForRepo,
  turnFilesToReviewFiles
} from './review-helpers'
import { $activeSessionId, $busy, $connection, $currentCwd, $selectedStoredSessionId, $sessions } from './session'
import { $sessionStates } from './session-states'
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
// most recent turn began. Persisted like the tree-mode toggle.
export const $reviewScope = persistentAtom<HermesReviewScope>(SCOPE_KEY, 'uncommitted', {
  decode: raw => (raw === 'branch' || raw === 'lastTurn' ? raw : 'uncommitted'),
  encode: value => value
})

// HEAD sha per repo cwd, captured when the most recent turn started in that
// repo — the baseRef for the 'lastTurn' scope. Keyed by cwd so a pinned tile
// worktree or a background session gets its own baseline instead of inheriting
// the foreground cwd's. Empty until a turn has been observed for a given cwd.
export const $reviewTurnBase = atom<Record<string, string>>({})

const MAX_TURN_BASES = 8

function recordTurnBase(cwd: string, sha: string): void {
  const prev = $reviewTurnBase.get()

  if (prev[cwd] === sha) {
    return
  }

  const rest = Object.entries(prev).filter(([key]) => key !== cwd)

  while (rest.length >= MAX_TURN_BASES) {
    rest.shift()
  }

  rest.push([cwd, sha])
  $reviewTurnBase.set(Object.fromEntries(rest))
}

export const $reviewFiles = atom<HermesReviewFile[]>([])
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

type ReviewBridge = NonNullable<NonNullable<NonNullable<Window['hermesDesktop']>['git']>['review']>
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

function setScopeCwdSilently(next: null | string): void {
  suppressScopeMove = true

  try {
    $reviewScopeCwd.set(next)
  } finally {
    suppressScopeMove = false
  }
}

function reviewCtx(): { cwd: string; review: ReviewBridge } | null {
  const cwd = repoCwd()
  const review = desktopGit()?.review

  return cwd && review ? { cwd, review } : null
}

function reviewReadParams(scopeOverride?: HermesReviewScope): { scope: HermesReviewScope; baseRef: null | string } {
  const scope = scopeOverride ?? $reviewScope.get()

  if (scope !== 'lastTurn') {
    return { scope, baseRef: null }
  }

  const cwd = repoCwd()

  return { scope, baseRef: cwd ? ($reviewTurnBase.get()[cwd] ?? null) : null }
}

function canMutateReview(): boolean {
  return $reviewScope.get() === 'uncommitted' && !$reviewFallbackMode.get() && $reviewIsRepo.get()
}

function selectTurnDiffEntry(file: HermesReviewFile, turnFiles: readonly ReviewTurnFile[], repoRoot: null | string): void {
  const matched = matchTurnFile(turnFiles, file.path, repoRoot)

  reviewSelectionSeq += 1
  $reviewSelectedPath.set(file.path)
  $reviewDiff.set(matched?.diff ?? '')
  $reviewDiffFromTurn.set(true)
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
  } else if (selectedFile && $reviewDiff.get() === null) {
    void selectReviewFile(selectedFile)
  }
}

function tryLastTurnFallback(cwd: string, isRepo: boolean): boolean {
  const turnFiles = $reviewTurnFiles.get()

  if (turnFiles.length === 0) {
    return false
  }

  const scoped = isRepo ? turnFilesForRepo(turnFiles, $reviewTurnRoots.get(), cwd) : turnFiles

  if (scoped.length === 0) {
    return false
  }

  activateTurnFallback(scoped, isRepo ? cwd : null, isRepo, $reviewSelectedPath.get())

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

export async function refreshReview(): Promise<boolean> {
  cancelPendingRefresh()

  const intentCwd = repoCwd()
  const ctx = reviewCtx()
  const seq = (reviewRefreshSeq += 1)
  const selectionSeq = reviewSelectionSeq
  const ownsList = () => seq === reviewRefreshSeq && repoCwd() === intentCwd

  if (!$reviewOpen.get()) {
    if (ownsList()) {
      $reviewFiles.set([])
      $reviewIsRepo.set(Boolean(ctx))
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

  const { cwd, review } = ctx
  const probeAvailable = canProbeGitRoot()

  if (!probeAvailable) {
    $reviewIsRepo.set(true)
  }

  $reviewLoading.set(true)

  const repoProbe = probeAvailable ? probeIsGitRepo(cwd) : Promise.resolve<boolean | null>(null)
  const { scope, baseRef } = reviewReadParams()

  try {
    const [probedIsRepo, result] = await Promise.all([repoProbe, review.list(cwd, scope, baseRef)])

    if (!ownsList()) {
      return false
    }

    const listProvedRepo = result.files.length > 0 || Boolean(result.base)

    if (probedIsRepo === false && !listProvedRepo) {
      handleNonRepoRefresh(cwd, scope)

      return true
    }

    $reviewIsRepo.set(true)

    const files = result.files.filter(file => !isExcludedPath(file.path))

    if (scope === 'lastTurn' && files.length === 0 && tryLastTurnFallback(cwd, true)) {
      return true
    }

    $reviewFallbackMode.set(false)
    $reviewFiles.set(files)
    reconcileSelection(files, selectionSeq)

    return true
  } catch {
    const probedIsRepo = await repoProbe

    if (ownsList()) {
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
  $reviewFallbackMode.set(false)
  $reviewDiffFromTurn.set(false)
  $reviewScope.set(scope)
  clearReviewSelection()
  void refreshReview()
}

export async function selectReviewFile(file: HermesReviewFile): Promise<void> {
  if ($reviewFallbackMode.get()) {
    selectTurnDiffEntry(file, $reviewTurnFiles.get(), $reviewIsRepo.get() ? repoCwd() : null)

    return
  }

  const seq = (reviewSelectionSeq += 1)
  $reviewSelectedPath.set(file.path)
  $reviewDiffFromTurn.set(false)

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

  $reviewDiffLoading.set(true)

  try {
    const { scope, baseRef } = reviewReadParams()
    const diff = await ctx.review.diff(ctx.cwd, file.path, scope, baseRef, file.staged)

    if (!ownsSelection()) {
      return
    }

    if (diff) {
      $reviewDiff.set(diff)
      $reviewDiffFromTurn.set(false)
    } else {
      const turnMatch = matchTurnFile($reviewTurnFiles.get(), file.path, ctx.cwd)

      if (turnMatch?.diff) {
        $reviewDiff.set(turnMatch.diff)
        $reviewDiffFromTurn.set(true)
      } else {
        $reviewDiff.set('')
        $reviewDiffFromTurn.set(false)
      }
    }
  } catch {
    if (ownsSelection()) {
      $reviewDiff.set('')
      $reviewDiffFromTurn.set(false)
    }
  } finally {
    if (ownsSelection()) {
      $reviewDiffLoading.set(false)
    }
  }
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

function revealPaneSurface(wasOpen: boolean): void {
  if (isNarrowViewport()) {
    if (!wasOpen) {
      togglePaneReveal(REVIEW_PANE_ID)
    }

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

  $reviewScopeSource.set(isTilePin ? 'tile' : 'session')
  $reviewFallbackMode.set(false)
  $reviewDiffFromTurn.set(false)
  setScopeCwdSilently(isTilePin ? trimmed : null)
  $reviewScopeTarget.set(target)
  setReviewOpenSilently(true)
  recordFeatureUse('review_pane')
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
  resetTurnContext()
  clearReviewSelection()
}

export function toggleReview(scopeCwd: null | string = null, scopeTarget = 'main'): void {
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

  if (isPaneVisible(REVIEW_PANE_ID)) {
    closeReview()
  } else {
    revealReview(scopeCwd, scopeTarget)
  }
}

interface ScopeCandidate {
  baseRef: null | string
  scope: HermesReviewScope
}

function buildScopeCandidates(cwd: string): ScopeCandidate[] {
  const candidates: ScopeCandidate[] = [{ baseRef: null, scope: 'uncommitted' }]
  const turnBase = $reviewTurnBase.get()[cwd]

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

async function resolveAndOpenRepoScope(params: {
  cwd: string
  selectPath: null | string
  targetPaths: readonly string[]
  turnFiles: readonly ReviewTurnFile[]
  turnRoots: Record<string, string | null>
}): Promise<boolean> {
  const { cwd, selectPath, targetPaths, turnFiles, turnRoots } = params

  cancelPendingRefresh()

  const ctx = reviewCtx()
  const seq = (reviewRefreshSeq += 1)
  const ownsList = () => seq === reviewRefreshSeq && repoCwd() === cwd

  if (!$reviewOpen.get() || !ctx || ctx.cwd !== cwd) {
    return false
  }

  $reviewIsRepo.set(true)
  $reviewFallbackMode.set(false)
  $reviewLoading.set(true)

  const candidates = buildScopeCandidates(cwd)
  let uncommittedFiles: HermesReviewFile[] = []

  try {
    for (const candidate of candidates) {
      const result = await ctx.review.list(cwd, candidate.scope, candidate.baseRef)

      if (!ownsList()) {
        return false
      }

      const files = result.files.filter(file => !isExcludedPath(file.path))

      if (candidate.scope === 'uncommitted') {
        uncommittedFiles = files
      }

      const matched = findMatchedFile(files, selectPath, targetPaths, cwd)

      if (matched) {
        $reviewScope.set(candidate.scope)
        $reviewFallbackMode.set(false)
        $reviewDiffFromTurn.set(false)
        $reviewFiles.set(files)
        $reviewLoading.set(false)

        if (selectPath) {
          await selectReviewFile(matched)
        } else {
          reconcileSelection(files, reviewSelectionSeq)
        }

        return true
      }
    }

    if (!ownsList()) {
      return false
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

    $reviewScope.set('uncommitted')
    $reviewFiles.set(uncommittedFiles)
    $reviewLoading.set(false)

    return true
  } catch {
    if (ownsList()) {
      $reviewFiles.set([])
      $reviewLoading.set(false)
    }

    return false
  }
}

function pickTargetRepo(params: {
  clickedPath: null | string
  probeAvailable: boolean
  repos: readonly string[]
  rootByPath: Record<string, string | null>
  scopeCwd: null | string
}): null | string {
  const { clickedPath, probeAvailable, repos, rootByPath, scopeCwd } = params

  if (!probeAvailable) {
    return scopeCwd?.trim() || $currentCwd.get()?.trim() || null
  }

  if (clickedPath) {
    return rootByPath[clickedPath] ?? null
  }

  if (scopeCwd?.trim()) {
    const matchingTile = repos.find(repo => sameRepoPath(repo, scopeCwd))

    if (matchingTile) {
      return matchingTile
    }
  }

  return repos[0] ?? null
}

async function discoverTurnRepos(params: {
  baseCwd: null | string
  clickedPath: null | string
  probeAvailable: boolean
  rawTurnFiles: NonNullable<ReviewTurnOpenOptions['turnFiles']>
}): Promise<{ repos: string[]; rootByPath: Record<string, string | null> }> {
  const { baseCwd, clickedPath, probeAvailable, rawTurnFiles } = params

  if (!probeAvailable) {
    return { repos: [], rootByPath: {} }
  }

  if (rawTurnFiles.length > 0) {
    return resolveTurnFileRepos(rawTurnFiles, baseCwd)
  }

  if (!clickedPath) {
    return { repos: [], rootByPath: {} }
  }

  const probeTarget = resolvePathAgainstBase(clickedPath, baseCwd)
  const root = probeTarget ? await desktopGitRoot(probeTarget).catch(() => null) : null
  const trimmedRoot = root?.trim() || null

  return {
    repos: trimmedRoot ? [trimmedRoot] : [],
    rootByPath: { [clickedPath]: trimmedRoot }
  }
}

function applyNonRepoTurnOpen(turnFiles: readonly ReviewTurnFile[], clickedPath: null | string): void {
  $reviewScopeSource.set('session')
  setScopeCwdSilently(null)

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

async function openReviewFromTurn(params: {
  clickedPath: null | string
  options?: ReviewTurnOpenOptions
  scopeCwd: null | string
  scopeTarget: string
}): Promise<void> {
  const { clickedPath, options, scopeCwd, scopeTarget } = params
  const openSeq = (reviewOpenSeq += 1)
  const wasOpen = $reviewOpen.get()
  const target = scopeTarget.trim() || 'main'

  $reviewScopeTarget.set(target)

  if (!wasOpen) {
    setReviewOpenSilently(true)
    recordFeatureUse('review_pane')
  }

  $reviewLoading.set(true)
  revealPaneSurface(wasOpen)

  const rawTurnFiles = options?.turnFiles ?? []
  const turnFiles = toReviewTurnFiles(rawTurnFiles)
  const baseCwd = options?.baseCwd?.trim() || scopeCwd?.trim() || $currentCwd.get()?.trim() || null
  const probeAvailable = canProbeGitRoot()
  const { repos, rootByPath } = await discoverTurnRepos({ baseCwd, clickedPath, probeAvailable, rawTurnFiles })

  if (openSeq !== reviewOpenSeq || !$reviewOpen.get()) {
    return
  }

  $reviewTurnFiles.set(turnFiles)
  $reviewTurnRoots.set(rootByPath)
  $reviewDetectedRepos.set(repos)

  const targetRepo = pickTargetRepo({ clickedPath, probeAvailable, repos, rootByPath, scopeCwd })

  if (!targetRepo) {
    applyNonRepoTurnOpen(turnFiles, clickedPath)

    return
  }

  const prevRepo = repoCwd()
  const isTile = Boolean(scopeCwd?.trim()) || target !== 'main'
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

  if (!wasOpen) {
    openReview(trimmed, target)
  } else if (($reviewScopeCwd.get() ?? null) !== trimmed || $reviewScopeTarget.get() !== target) {
    $reviewScopeSource.set(trimmed ? 'tile' : 'session')
    $reviewFallbackMode.set(false)
    $reviewScopeCwd.set(trimmed)
    $reviewScopeTarget.set(target)
  }

  revealPaneSurface(wasOpen)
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

    $reviewScopeSource.set('tile')
    $reviewScopeTarget.set(target)
    setScopeCwdSilently(trimmedScope)

    if (!wasOpen) {
      setReviewOpenSilently(true)
      recordFeatureUse('review_pane')
      void refreshShipInfo()
    }

    revealPaneSurface(wasOpen)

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

  $reviewScopeSource.set(nextSource)
  setScopeCwdSilently(nextSource === 'session' ? null : trimmed)
  clearReviewSelection()
  void refreshShipInfo()

  const turnFiles = $reviewTurnFiles.get()
  const turnRoots = $reviewTurnRoots.get()
  const repoTurnFiles = turnFilesForRepo(turnFiles, turnRoots, trimmed)

  if (repoTurnFiles.length > 0) {
    await resolveAndOpenRepoScope({
      cwd: trimmed,
      selectPath: null,
      targetPaths: repoTurnFiles.map(file => file.path),
      turnFiles,
      turnRoots
    })
  } else {
    $reviewFallbackMode.set(false)
    await refreshReview()
  }
}

/** Unpin a turn/tile-scoped Review pane and return to the active session's cwd. */
export function resetReviewScopeToSession(): void {
  $reviewScopeSource.set('session')
  $reviewFallbackMode.set(false)
  clearReviewSelection()
  setScopeCwdSilently(null)

  if ($reviewOpen.get()) {
    void refreshReview()
    void refreshShipInfo()
  }
}

// ── Mutations ────────────────────────────────────────────────────────────────

async function afterMutation(): Promise<void> {
  await refreshReview()
  void refreshRepoStatus(repoCwd())

  const selected = $reviewSelectedPath.get()
  const file = selected ? $reviewFiles.get().find(f => f.path === selected) : null

  if (file) {
    void selectReviewFile(file)
  }
}

export async function stageReviewFile(path: null | string): Promise<void> {
  if (!canMutateReview()) {
    return
  }

  await desktopGit()?.review?.stage(repoCwd() ?? '', path)
  await afterMutation()
}

export async function unstageReviewFile(path: null | string): Promise<void> {
  if (!canMutateReview()) {
    return
  }

  await desktopGit()?.review?.unstage(repoCwd() ?? '', path)
  await afterMutation()
}

export async function revertReviewFile(path: null | string): Promise<void> {
  if (!canMutateReview()) {
    return
  }

  await desktopGit()?.review?.revert(repoCwd() ?? '', path)
  await afterMutation()
}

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

let commitGenSeq = 0

/** Abandon any in-flight commit-message generation and re-enable the input. */
export function cancelCommitMessage(): void {
  commitGenSeq += 1
  $reviewCommitMsgBusy.set(false)
}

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

let prevBusy = $busy.get()

$busy.subscribe(busy => {
  if (prevBusy && !busy && shouldAutoRefreshOpenPane()) {
    scheduleReviewRefresh()
    refreshShipInfoIfStale()
  }

  prevBusy = busy
})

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
        void desktopGit()
          ?.review?.revParse(cwd, 'HEAD')
          .then(sha => {
            if (sha) {
              recordTurnBase(cwd, sha)
            }
          })
      }
    }
  }

  prevBusyByRuntime = nextBusy
})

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

  // Tile-pinned review belongs to the tile, not the primary session.
  if (source === 'tile') {
    return
  }

  reviewOpenSeq += 1
  resetTurnContext()

  if (source === 'turn') {
    $reviewScopeSource.set('session')
    $reviewScopeCwd.set(null)

    return
  }

  if ($reviewOpen.get()) {
    onReviewRepoMoved()
  }
}

let prevStoredSessionId = $selectedStoredSessionId.get()

$selectedStoredSessionId.subscribe(next => {
  if (next !== prevStoredSessionId) {
    prevStoredSessionId = next
    handlePrimarySessionChanged()
  }
})

let prevActiveSessionId = $activeSessionId.get()

$activeSessionId.subscribe(next => {
  if (next !== prevActiveSessionId) {
    prevActiveSessionId = next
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

if (typeof window !== 'undefined') {
  window.addEventListener('focus', () => {
    if (shouldAutoRefreshOpenPane()) {
      scheduleReviewRefresh()
      refreshShipInfoIfStale()
    }
  })
}
