import { atom, computed } from 'nanostores'

import { togglePaneReveal } from '@/components/pane-shell'
import { isNarrowViewport, isPaneVisible, revealTreePane } from '@/components/pane-shell/tree/store'
import type { HermesReviewFile, HermesReviewScope, HermesReviewShipInfo } from '@/global'
import { desktopGit } from '@/lib/desktop-git'
import { isExcludedPath } from '@/lib/excluded-paths'
import { requestOneShot } from '@/lib/oneshot'
import { Codecs, persistentAtom } from '@/lib/persisted'
import {
  anchorFor,
  diffRevision,
  reanchor,
  type ReviewAnchor,
  type ReviewSide,
  revisionNewBlob,
  selectionDiffRows
} from '@/lib/review-comment-anchors'
import { modeBound } from '@/store/interface-mode'

import { refreshRepoStatus, repoStatusForCwd } from './coding-status'
import { noteAreaClosed, recordFeatureUse } from './desktop-metrics'
import { $activeGatewayProfile } from './profile'
import { stampSessionPrBranch } from './pull-requests'
import {
  $reviewViewedMarks,
  adoptReviewViewed,
  pruneReviewViewed,
  reviewViewedScopeKey,
  setReviewViewed,
  viewedMarksFor
} from './review-viewed'
import { $busy, $currentCwd, $selectedStoredSessionId, $sessions, rememberedSessionProfile } from './session'
import { $focusedStoredSessionId } from './session-focus'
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

// Line comments on the selected file's diff. Anchored to a file + line
// number (new-file side when the row survives, old-file side for removals)
// plus the diff revision (git blob pair) and the surrounding rows it was
// written against, with the row's text kept as a snippet. When the file's
// diff is re-read (the agent edited it, a refresh, before sending) each note
// is re-anchored to identical code or flagged `stale`; it is never moved onto
// a line that now says something else. Pane-session state only: comments are
// a review conversation sent to the agent, never posted anywhere.
export interface ReviewComment {
  /** Revision + context the note was written against; absent when the
   *  file's diff was not loaded (such a note cannot be re-checked). */
  anchor?: ReviewAnchor
  body: string
  /** Marked diff rows of a multi-line selection (shift-click). */
  diffRows?: string[]
  /** Last line of a multi-line selection, same side as `line`. */
  endLine?: number
  /** Kept back from the next send (stays in the list for a later one). */
  held?: boolean
  id: string
  kind: 'add' | 'context' | 'remove'
  line: number
  path: string
  side: ReviewSide
  snippet: string
  /** The code under the note changed after it was written. */
  stale?: boolean
}

export const $reviewComments = atom<ReviewComment[]>([])

let reviewCommentSeq = 0

export function addReviewComment(comment: Omit<ReviewComment, 'id'>): void {
  reviewCommentSeq += 1
  $reviewComments.set([...$reviewComments.get(), { ...comment, id: `rc-${reviewCommentSeq}` }])
  $reviewCommentDraft.set(null)
}

export function removeReviewComment(id: string): void {
  $reviewComments.set($reviewComments.get().filter(comment => comment.id !== id))
}

/** Keep a note out of the next send, or put it back in. */
export function toggleReviewCommentHeld(id: string): void {
  $reviewComments.set(
    $reviewComments.get().map(comment => (comment.id === id ? { ...comment, held: !comment.held } : comment))
  )
}

/** The notes the next send carries: every one not held back. */
export function reviewCommentBatch(): ReviewComment[] {
  return $reviewComments.get().filter(comment => !comment.held)
}

/** After a hand-off, drop exactly the notes that went out. Held notes stay
 *  (with the open draft) for a later send. */
export function removeSentReviewComments(ids: readonly string[]): void {
  const sent = new Set(ids)
  const rest = $reviewComments.get().filter(comment => !sent.has(comment.id))

  if (rest.length === 0) {
    clearReviewComments()

    return
  }

  $reviewComments.set(rest)
}

/** Drop every pending comment AND the open draft: both are anchored to the
 *  checkout they were written against. */
export function clearReviewComments(): void {
  if ($reviewComments.get().length > 0) {
    $reviewComments.set([])
  }

  $reviewCommentDraft.set(null)
}

const DIFF_MARKER: Record<ReviewComment['kind'], string> = { add: '+', context: ' ', remove: '-' }

function commentLocation(comment: ReviewComment): string {
  const range =
    comment.endLine && comment.endLine !== comment.line ? `${comment.line}-${comment.endLine}` : comment.line
  const what = comment.endLine && comment.endLine !== comment.line ? `${comment.side} lines` : `${comment.side} line`

  return `${comment.path}:${range} (${what}${comment.stale ? ', outdated: this code changed after the comment was written' : ''})`
}

/** The prompt handed to the agent: every comment with its file/line anchor
 *  and the diff row(s) it was left on. Outdated notes say so, quoting the
 *  code they were written against. */
export function formatReviewCommentsPrompt(comments: ReviewComment[]): string {
  const lines = comments.map(comment => {
    const diff = comment.diffRows?.length
      ? comment.diffRows.map(row => `\n    ${row}`).join('')
      : ` ${DIFF_MARKER[comment.kind]}${comment.snippet}`

    return `- ${commentLocation(comment)}\n  diff:${diff}\n  comment: ${comment.body}`
  })

  return [
    'Please address these review comments I left on the current diff:',
    '',
    ...lines,
    '',
    'Make the changes, then briefly summarize what you changed for each comment.'
  ].join('\n')
}

// The line a comment is being composed on (set by clicking a diff row in
// the review pane). Lives in the store so the diff panel and the comment
// list under it share one draft.
export type ReviewCommentDraft = Omit<ReviewComment, 'body' | 'id'>

export const $reviewCommentDraft = atom<null | ReviewCommentDraft>(null)

/** Open the draft on a diff row (or, with `endLine`, a run of rows on one
 *  side). The anchor is taken from the selected file's loaded diff. */
export function startReviewComment(draft: ReviewCommentDraft): void {
  const diff = $reviewSelectedPath.get() === draft.path ? $reviewDiff.get() : null
  const endLine = draft.endLine ?? draft.line
  const anchor = draft.anchor ?? (diff ? anchorFor(diff, draft.side, draft.line, endLine) : null)
  const diffRows = diff && endLine > draft.line ? selectionDiffRows(diff, draft.side, draft.line, endLine) : undefined

  $reviewCommentDraft.set({
    ...draft,
    ...(anchor ? { anchor } : {}),
    ...(diffRows?.length ? { diffRows, endLine } : { diffRows: undefined, endLine: undefined })
  })
}

export function cancelReviewCommentDraft(): void {
  $reviewCommentDraft.set(null)
}

function reconcileComment<T extends ReviewCommentDraft>(comment: T, path: string, diff: string): T {
  if (comment.path !== path || !comment.anchor) {
    return comment
  }

  const next = reanchor(comment.anchor, diff)

  // Keep the ORIGINAL anchor on a stale note: if the agent puts the code
  // back, the note matches again.
  if (!next) {
    return comment.stale ? comment : { ...comment, stale: true }
  }

  if (next === comment.anchor && !comment.stale) {
    return comment
  }

  return {
    ...comment,
    anchor: next,
    endLine: comment.endLine == null ? undefined : next.endLine,
    line: next.line,
    stale: false
  }
}

/** Re-check every note (and the open draft) on `path` against its current
 *  diff (`''` = the file no longer differs: every note on it is stale). */
export function reconcileReviewComments(path: string, diff: string): void {
  const comments = $reviewComments.get()
  const next = comments.map(comment => reconcileComment(comment, path, diff))

  if (next.some((comment, i) => comment !== comments[i])) {
    $reviewComments.set(next)
  }

  const draft = $reviewCommentDraft.get()

  if (draft) {
    const reconciled = reconcileComment(draft, path, diff)

    if (reconciled !== draft) {
      $reviewCommentDraft.set(reconciled)
    }
  }
}

/** Re-read the diff of every file that carries a note and re-check the
 *  notes against it, so a send never quotes a line the agent has since
 *  rewritten without saying so. A file no longer in the list has no diff. */
export async function verifyReviewComments(owns: () => boolean = () => true): Promise<void> {
  const ctx = reviewCtx()

  if (!ctx) {
    return
  }

  const { scope, baseRef } = reviewReadParams()
  const paths = [
    ...new Set(
      $reviewComments
        .get()
        .filter(comment => comment.anchor)
        .map(comment => comment.path)
    )
  ]

  await Promise.all(
    paths.map(async path => {
      const listed = $reviewFiles.get().find(file => file.path === path)

      const diff = listed ? await ctx.review.diff(ctx.cwd, path, scope, baseRef, listed.staged).catch(() => null) : ''

      if (diff !== null && repoCwd() === ctx.cwd && owns()) {
        reconcileReviewComments(path, diff || '')
      }
    })
  )
}

/** Which review a hand-off belongs to: the pane's chat, repo, checkout and
 *  diff scope. Anything else on screen when the re-check returns is another
 *  review's notes. */
function reviewCommentOwner(): string {
  const cwd = repoCwd() ?? ''
  const branch = cwd ? (repoStatusForCwd(cwd).get()?.branch ?? '') : ''

  return [$reviewScopeTarget.get(), cwd, branch, $reviewScope.get()].join('\0')
}

export interface ReviewCommentHandoff {
  ids: string[]
  prompt: string
  target: string
}

/** The checked notes, re-checked against their current diffs, as one prompt
 *  for the chat the pane belongs to. The owner and the checked note ids are
 *  taken at the click: null when the pane moved to another chat, repo,
 *  checkout or scope while the diffs were read, or when none of those notes
 *  is left, so a send never carries another review's notes or an empty
 *  wrapper. */
export async function prepareReviewCommentHandoff(): Promise<null | ReviewCommentHandoff> {
  const owner = reviewCommentOwner()
  const target = $reviewScopeTarget.get()
  const ids = new Set(reviewCommentBatch().map(comment => comment.id))

  if (ids.size === 0) {
    return null
  }

  const owns = () => reviewCommentOwner() === owner

  await verifyReviewComments(owns)

  const batch = owns() ? $reviewComments.get().filter(comment => ids.has(comment.id)) : []

  return batch.length > 0
    ? { ids: batch.map(comment => comment.id), prompt: formatReviewCommentsPrompt(batch), target }
    : null
}

// ── Viewed marks ────────────────────────────────────────────────────────────
// Which changed files the reviewer has read, at which revision (see
// review-viewed.ts). `$reviewRevisions` holds the current diff revision of
// every file the pane has re-read for this list; a file counts as viewed only
// while its mark equals that revision.

export const $reviewRevisions = atom<Record<string, string>>({})
// Scope key of the list the revisions/marks were last checked for.
export const $reviewViewedKey = atom<null | string>(null)
// Unmarked files whose content is identical to a marked file that left the
// list (a rename/move): the mark is not carried over, the row says why.
export const $reviewViewedRenames = atom<Record<string, string>>({})

export const $reviewViewedPaths = computed(
  [$reviewViewedMarks, $reviewViewedKey, $reviewRevisions, $reviewFiles],
  (all, key, revisions, files) => {
    const marks = key ? (all[key] ?? {}) : {}

    return new Set(files.filter(file => marks[file.path] && marks[file.path] === revisions[file.path]).map(f => f.path))
  }
)

/** The agent of the chat the pane belongs to (its pinned tile, else the main
 *  chat), not whichever chat has focus: a pane pinned to A keeps A's marks
 *  while B is focused. */
function reviewOwnerProfile(): string {
  const target = $reviewScopeTarget.get()
  const owner = target.startsWith('tile:') ? target.slice('tile:'.length) : $selectedStoredSessionId.get()

  return rememberedSessionProfile($sessions.get(), owner, $activeGatewayProfile.get())
}

// Which review the marks belong to: the owning chat's agent, the checked-out
// branch, and its PR once ship info for that same branch is in.
function viewedKeysFor(cwd: string): { branchKey: string; key: string } {
  const branch = repoStatusForCwd(cwd).get()?.branch ?? ''
  const pr = shipInfoBranch === branch ? $reviewShipInfo.get().pr : null
  const profile = reviewOwnerProfile()
  const keyFor = (review: string) => reviewViewedScopeKey(profile, cwd, $reviewScope.get(), review)
  const branchKey = keyFor(branch)

  return { branchKey, key: pr ? keyFor(`${branch}#${pr.number}`) : branchKey }
}

/** Mark/unmark the selected file as read at the revision on screen. */
export function toggleReviewViewed(path: string): void {
  const key = $reviewViewedKey.get()
  const revision = $reviewRevisions.get()[path]

  if (!key || !revision) {
    return
  }

  setReviewViewed(key, path, $reviewViewedPaths.get().has(path) ? null : revision)
  $reviewViewedRenames.set(Object.fromEntries(Object.entries($reviewViewedRenames.get()).filter(([p]) => p !== path)))
}

/** The next changed file (list order, after the selected one, wrapping) that
 *  is not viewed at its current revision. */
export function nextUnviewedReviewFile(): HermesReviewFile | null {
  const files = $reviewFiles.get()
  const viewed = $reviewViewedPaths.get()
  const from = files.findIndex(file => file.path === $reviewSelectedPath.get())

  for (let step = 1; step <= files.length; step += 1) {
    const file = files[(from + step + files.length) % files.length]

    if (!viewed.has(file.path) && file.path !== $reviewSelectedPath.get()) {
      return file
    }
  }

  return null
}

const NEW_FILE_STATUS = /^[AR?]/
const REVISION_READS = 4

// Re-read the revision of every marked file, drop the marks whose file
// changed or left the list, and, when a dropped mark's content now sits
// under a new path (a move shows as delete + add, or a rename), flag that
// path instead of carrying the mark over. Reads are bounded to the marked
// set, plus new files only when a mark was dropped.
async function syncReviewViewed(
  files: HermesReviewFile[],
  ctx: { cwd: string; review: ReviewBridge },
  owns: () => boolean
): Promise<void> {
  const { branchKey, key } = viewedKeysFor(ctx.cwd)

  adoptReviewViewed(branchKey, key)
  const marks = viewedMarksFor(key)
  const { scope, baseRef } = reviewReadParams()

  // Revisions read for another repo/scope/profile say nothing about this list,
  // except the diff on screen (its re-read follows): its toggle stays usable.
  if ($reviewViewedKey.get() !== key) {
    const selected = $reviewSelectedPath.get()
    const diff = $reviewDiff.get()

    $reviewRevisions.set(selected && diff ? { [selected]: diffRevision(diff) } : {})
    $reviewViewedRenames.set({})
    $reviewViewedKey.set(key)
  }

  const readRevisions = async (queue: HermesReviewFile[]) => {
    const read: Record<string, string> = {}

    const worker = async () => {
      for (let file = queue.shift(); file; file = queue.shift()) {
        const diff = await ctx.review.diff(ctx.cwd, file.path, scope, baseRef, file.staged).catch(() => null)

        if (diff !== null) {
          read[file.path] = diffRevision(diff)
        }
      }
    }

    await Promise.all(Array.from({ length: REVISION_READS }, worker))

    return read
  }

  const marked = await readRevisions(files.filter(file => file.path in marks))
  const listed = new Set(files.map(file => file.path))

  const dropped = Object.entries(marks).filter(
    ([path, revision]) => !listed.has(path) || (path in marked && marked[path] !== revision)
  )

  const blobs = new Map(dropped.map(([path, revision]) => [revisionNewBlob(revision), path]))
  blobs.delete(null)

  // Branch and last-turn lists report every path as `M`, so any unmarked path
  // there may be the new side of a move.
  const mayBeNew = (file: HermesReviewFile) => scope !== 'uncommitted' || NEW_FILE_STATUS.test(file.status)

  const added =
    blobs.size > 0 ? await readRevisions(files.filter(file => !(file.path in marks) && mayBeNew(file))) : {}

  // The pane moved to another chat, agent, branch or PR while reading.
  if (!owns() || viewedKeysFor(ctx.cwd).key !== key) {
    return
  }

  $reviewRevisions.set({ ...$reviewRevisions.get(), ...marked, ...added })

  // A flag stays while its path is still listed and unmarked.
  const renames = Object.fromEntries(
    Object.entries($reviewViewedRenames.get()).filter(([path]) => listed.has(path) && !(path in marks))
  )

  for (const [path, revision] of Object.entries(added)) {
    const from = blobs.get(revisionNewBlob(revision))

    if (from) {
      renames[path] = from
    }
  }

  $reviewViewedRenames.set(renames)
  pruneReviewViewed(key, Object.fromEntries(dropped.map(([path]) => [path, marked[path] ?? ''])))
}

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

type ReviewBridge = NonNullable<NonNullable<NonNullable<Window['hermesDesktop']>['git']>['review']>
let reviewRefreshSeq = 0
let reviewRefreshTimer: ReturnType<typeof setTimeout> | null = null
let reviewSelectionSeq = 0
let reviewDiffReadSeq = 0
let shipInfoSeq = 0
let shipInfoLastCheckedAt = 0
// The branch the current ship info (its PR) was read for.
let shipInfoBranch: null | string = null

// The two things every review op needs: the repo cwd + the IPC bridge. Null when
// either is missing (no session, remote backend), so callers bail in one line.
function reviewCtx(): { cwd: string; review: ReviewBridge } | null {
  const cwd = repoCwd()
  const review = desktopGit()?.review

  return cwd && review ? { cwd, review } : null
}

// The scope + base ref for the current read. 'lastTurn' diffing is baseRef-
// driven (Electron recomputes the merge-base itself for 'branch'), so only the
// last-turn baseline — looked up for the pane's own repo cwd — is passed.
function reviewReadParams(): { scope: HermesReviewScope; baseRef: null | string } {
  const scope = $reviewScope.get()

  if (scope !== 'lastTurn') {
    return { scope, baseRef: null }
  }

  const cwd = repoCwd()

  return { scope, baseRef: cwd ? ($reviewTurnBase.get()[cwd] ?? null) : null }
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

  const intentCwd = repoCwd()
  const ctx = reviewCtx()
  const seq = (reviewRefreshSeq += 1)
  const selectionSeq = reviewSelectionSeq
  const ownsList = () => seq === reviewRefreshSeq && repoCwd() === intentCwd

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
    const result = await review.list(cwd, scope, baseRef)

    // Ignore a result that resolved after the cwd moved on.
    if (!ownsList()) {
      return false
    }

    // Hide dep/build/cache dirs and OS noise even when the repo tracks them —
    // .gitignored paths are already dropped upstream by `git status`.
    const files = result.files.filter(file => !isExcludedPath(file.path))

    $reviewFiles.set(files)
    void syncReviewViewed(files, ctx, ownsList)

    // Drop the selection if the file is gone (staged away, reverted) so the diff
    // pane doesn't strand on a ghost; otherwise lazily fetch its diff so a
    // restored (persisted) selection re-renders on boot.
    if (selectionSeq === reviewSelectionSeq) {
      const selected = $reviewSelectedPath.get()
      const selectedFile = selected ? files.find(file => file.path === selected) : null

      if (selected && !selectedFile) {
        clearReviewSelection()
      } else if (selectedFile) {
        // A loaded diff is re-read in place (no skeleton, no scroll reset):
        // the file may have been rewritten since, and line comments re-check
        // their anchors against what is on screen.
        void selectReviewFile(selectedFile, { quiet: $reviewDiff.get() !== null })
      }
    }

    return true
  } catch {
    if (ownsList()) {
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

export async function selectReviewFile(file: HermesReviewFile, { quiet = false } = {}): Promise<void> {
  // A quiet re-read joins the current selection instead of superseding it,
  // so it can never strand a user-started load's spinner.
  if (quiet && $reviewDiffLoading.get()) {
    return
  }

  const seq = quiet ? reviewSelectionSeq : (reviewSelectionSeq += 1)
  // Every read gets its own number: two quiet re-reads of the same selection
  // share `seq`, and only the newest may publish (an older one finishing
  // last would put old code back on screen and re-check notes against it).
  const read = (reviewDiffReadSeq += 1)
  $reviewSelectedPath.set(file.path)

  const intentCwd = repoCwd()
  const ctx = reviewCtx()

  const ownsSelection = () =>
    seq === reviewSelectionSeq &&
    read === reviewDiffReadSeq &&
    $reviewSelectedPath.get() === file.path &&
    repoCwd() === intentCwd

  if (!ctx) {
    if (ownsSelection()) {
      $reviewDiff.set(null)
    }

    return
  }

  if (!quiet) {
    $reviewDiffLoading.set(true)
  }

  try {
    const { scope, baseRef } = reviewReadParams()
    const diff = await ctx.review.diff(ctx.cwd, file.path, scope, baseRef, file.staged)

    if (ownsSelection()) {
      $reviewDiff.set(diff || '')
    }
  } catch {
    // A failed background re-read keeps what is on screen.
    if (ownsSelection() && !quiet) {
      $reviewDiff.set('')
    }
  } finally {
    if (ownsSelection() && !quiet) {
      $reviewDiffLoading.set(false)
    }
  }
}

export function clearReviewSelection(): void {
  reviewSelectionSeq += 1
  $reviewSelectedPath.set(null)
  $reviewDiff.set(null)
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

  const branch = repoStatusForCwd(ctx.cwd).get()?.branch ?? ''

  try {
    const info = await ctx.review.shipInfo(ctx.cwd)

    if (seq === shipInfoSeq && repoCwd() === ctx.cwd) {
      shipInfoBranch = branch
      $reviewShipInfo.set(info)
      shipInfoLastCheckedAt = Date.now()

      // The PR is now known: viewed marks move to (and are read from) its key.
      if ($reviewOpen.get() && $reviewViewedKey.get() !== viewedKeysFor(ctx.cwd).key) {
        void syncReviewViewed($reviewFiles.get(), ctx, () => repoCwd() === ctx.cwd)
      }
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
  // Comments anchor to the repo they were written against; a different
  // origin starts a fresh review conversation.
  const originChanged =
    ($reviewScopeCwd.get() ?? null) !== (scopeCwd?.trim() || null) ||
    $reviewScopeTarget.get() !== (scopeTarget.trim() || 'main')

  if (originChanged) {
    clearReviewComments()
  }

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
    // Comments were written against the old repo's lines: drop them too.
    clearReviewComments()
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

/**
 * Open the review pane on one file's diff. The path comes from a tool call, so
 * it may be absolute while git reports repo-relative — match on the tail.
 */
export async function openReviewForPath(
  path: string,
  scopeCwd: null | string = null,
  scopeTarget = 'main'
): Promise<void> {
  revealReview(scopeCwd, scopeTarget)
  const cwd = repoCwd()
  const refreshed = await refreshReview()

  if (!refreshed || repoCwd() !== cwd) {
    return
  }

  const file = matchReviewFile($reviewFiles.get(), path)

  if (file) {
    await selectReviewFile(file)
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
  if ($reviewScope.get() !== 'uncommitted') {
    return
  }

  await desktopGit()?.review?.stage(repoCwd() ?? '', path)
  await afterMutation()
}

export async function unstageReviewFile(path: null | string): Promise<void> {
  if ($reviewScope.get() !== 'uncommitted') {
    return
  }

  await desktopGit()?.review?.unstage(repoCwd() ?? '', path)
  await afterMutation()
}

export async function revertReviewFile(path: null | string): Promise<void> {
  if ($reviewScope.get() !== 'uncommitted') {
    return
  }

  await desktopGit()?.review?.revert(repoCwd() ?? '', path)
  await afterMutation()
}

// Revert is destructive (discards working-tree edits with no undo), so it always
// routes through a confirm dialog. The target is `{ path }` where `path === null`
// means "revert all"; `undefined` means no confirm is open. We wrap the path in
// an object so the `null` ("all") case is distinguishable from "closed".
export const $reviewRevertTarget = atom<{ path: null | string } | undefined>(undefined)

/** Open the revert confirm for a single file, or `null` for all changes. */
export function requestRevert(path: null | string): void {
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
// Every diff the pane shows for the selected file re-checks the notes on it.
$reviewDiff.subscribe(diff => {
  const path = $reviewSelectedPath.get()

  if (path && diff !== null) {
    reconcileReviewComments(path, diff)

    const revision = diffRevision(diff)

    if ($reviewRevisions.get()[path] !== revision) {
      $reviewRevisions.set({ ...$reviewRevisions.get(), [path]: revision })
    }
  }
})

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

// The pane's repo moved under it. For the classic (unscoped) pane that's the
// active session's cwd changing; for a scoped pane it's a re-home to another
// tile's worktree — and a main-pane cwd change is deliberately IGNORED while
// scoped, so switching sessions in main can't yank the diff you're reviewing.
// Either way: clear the stale file list + selection up front so the pane drops
// straight to its loading skeleton instead of blipping the previous repo's
// diff into the new one.
function onReviewRepoMoved(): void {
  // Comments quote file:line of the checkout they were written on.
  clearReviewComments()

  if ($reviewOpen.get()) {
    clearReviewSelection()
    $reviewFiles.set([])
    $reviewLoading.set(true)
    scheduleReviewRefresh()
    void refreshShipInfo()
  }
}

$currentCwd.subscribe(() => {
  if (!$reviewScopeCwd.get()) {
    onReviewRepoMoved()
  }
})

let prevScopeCwd = $reviewScopeCwd.get()

$reviewScopeCwd.subscribe(scope => {
  if (scope !== prevScopeCwd) {
    prevScopeCwd = scope
    onReviewRepoMoved()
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
