import { Codecs, persistentAtom } from '@/lib/persisted'

// "Viewed" marks for the local review pane, bound to the exact revision the
// reviewer read. A mark is the file's diff revision (git blob pair, see
// `diffRevision`) stored under profile + repo + diff scope + the review it
// belongs to (checked-out branch, and its pull request once known); it counts only
// while the file's current diff has that same revision, so any later edit,
// amend or rebase that changes the file un-marks it while untouched files
// stay marked. Local only: nothing is written to git or GitHub.
//
// Persisted state scoped by profile in its key, so it joins
// `migrateTilesForProfile` / `dropTilesForProfile` (session-states.ts).

const VIEWED_KEY = 'hermes.desktop.reviewViewed.v1'
const MAX_SCOPES = 24
const MAX_PATHS_PER_SCOPE = 2_000
const SEP = '\u001f'

type ViewedMarks = Record<string, Record<string, string>>

export const $reviewViewedMarks = persistentAtom<ViewedMarks>(VIEWED_KEY, {}, Codecs.json<ViewedMarks>())

/** `review` names what is being reviewed in that checkout: the branch, plus
 *  `#<number>` once its pull request is known, so two branches (or PRs)
 *  reviewed from one worktree never share marks. */
export function reviewViewedScopeKey(profile: string, repo: string, scope: string, review = ''): string {
  return [profile.trim() || 'default', repo.trim(), scope, review].join(SEP)
}

/** Marks made before the review's PR was known (`from`, branch only) are
 *  provisional: the PR the lookup names (`to`) consumes them, keeping its own
 *  mark where both have the path, so no later PR on that branch inherits them. */
export function adoptReviewViewed(from: string, to: string): void {
  const marks = viewedMarksFor(from)

  if (from === to || Object.keys(marks).length === 0) {
    return
  }

  writeScope(from, {})
  writeScope(to, { ...marks, ...viewedMarksFor(to) })
}

function profileOf(key: string): string {
  return key.split(SEP, 1)[0] ?? ''
}

export function viewedMarksFor(key: string): Record<string, string> {
  return $reviewViewedMarks.get()[key] ?? {}
}

function writeScope(key: string, marks: Record<string, string>): void {
  const all = $reviewViewedMarks.get()
  // Re-insert so key order tracks recency; evict the least recent beyond the cap.
  const rest = Object.entries(all).filter(([scopeKey]) => scopeKey !== key)

  if (Object.keys(marks).length > 0) {
    while (rest.length >= MAX_SCOPES) {
      rest.shift()
    }

    const paths = Object.entries(marks)
    rest.push([key, Object.fromEntries(paths.slice(Math.max(0, paths.length - MAX_PATHS_PER_SCOPE)))])
  }

  $reviewViewedMarks.set(Object.fromEntries(rest))
}

export function setReviewViewed(key: string, path: string, revision: null | string): void {
  const marks = { ...viewedMarksFor(key) }

  if (revision) {
    delete marks[path]
    marks[path] = revision
  } else if (path in marks) {
    delete marks[path]
  } else {
    return
  }

  writeScope(key, marks)
}

/** Drop the marks whose file now has a different revision. `current` maps
 *  each re-read path to its revision (`''` = no longer changed); paths
 *  absent from it are left alone. Returns the dropped marks. */
export function pruneReviewViewed(key: string, current: Record<string, string>): Record<string, string> {
  const marks = viewedMarksFor(key)
  const dropped: Record<string, string> = {}
  const kept: Record<string, string> = {}

  for (const [path, revision] of Object.entries(marks)) {
    if (path in current && current[path] !== revision) {
      dropped[path] = revision
    } else {
      kept[path] = revision
    }
  }

  if (Object.keys(dropped).length > 0) {
    writeScope(key, kept)
  }

  return dropped
}

export function dropReviewViewedForProfile(profile: string): void {
  const all = $reviewViewedMarks.get()
  const name = profile.trim()
  const kept = Object.entries(all).filter(([key]) => profileOf(key) !== name)

  if (kept.length !== Object.keys(all).length) {
    $reviewViewedMarks.set(Object.fromEntries(kept))
  }
}

export function migrateReviewViewedForProfile(from: string, to: string): void {
  const all = $reviewViewedMarks.get()
  const source = from.trim()
  const target = to.trim()

  if (!source || !target || source === target || !Object.keys(all).some(key => profileOf(key) === source)) {
    return
  }

  $reviewViewedMarks.set(
    Object.fromEntries(
      Object.entries(all).map(([key, marks]) =>
        profileOf(key) === source ? [[target, ...key.split(SEP).slice(1)].join(SEP), marks] : [key, marks]
      )
    )
  )
}
