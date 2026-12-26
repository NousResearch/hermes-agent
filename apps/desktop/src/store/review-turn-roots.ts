import { atom } from 'nanostores'

import type { HermesReviewFile, HermesReviewList } from '@/global'
import { isExcludedPath } from '@/lib/excluded-paths'

import { projectForCwd } from './project-cwd-match'
import { $projectTree } from './project-tree'

// One turn reviewed across every folder the user attached to the same project.
// Only a named project's declared folders count: the user chose each one, so
// they are the roots Review may read. Auto projects, the Home bucket and repos
// discovered inside a folder never widen the set. Each root keeps its own turn
// baseline and its own read; nothing here writes, and the pane's stage/revert/
// commit keep acting on the one repo the pane is showing.

export type ReviewTurnRootStatus = 'noBaseline' | 'ok' | 'unavailable'

export interface ReviewTurnRoot {
  added: number
  files: HermesReviewFile[]
  label: string
  removed: number
  root: string
  status: ReviewTurnRootStatus
}

/** Per-root last-turn groups for the pane's project; empty unless it has 2+ attached folders. */
export const $reviewTurnRoots = atom<ReviewTurnRoot[]>([])

/** The folders attached to the named project that owns `cwd`, when there are at least two. */
export function attachedTurnRoots(cwd: null | string | undefined): string[] {
  const target = cwd?.trim()

  if (!target) {
    return []
  }

  const named = $projectTree.get().filter(project => !project.isAuto && !project.isNoProject)
  const folders = projectForCwd(named, target)?.folders ?? []
  const roots = [...new Set(folders.map(folder => folder.trim()).filter(Boolean))]

  return roots.length > 1 ? roots : []
}

const rootLabel = (root: string): string =>
  root
    .replace(/[\\/]+$/, '')
    .split(/[\\/]/)
    .pop() || root

let turnRootsSeq = 0

/** Drop the groups (scope left lastTurn, pane closed, or a single-folder project). */
export function clearReviewTurnRoots(): void {
  turnRootsSeq += 1

  if ($reviewTurnRoots.get().length) {
    $reviewTurnRoots.set([])
  }
}

/**
 * Read the last turn independently in each attached root. A root that fails
 * (folder unmounted, repo removed, backend gone) is marked unavailable and the
 * other roots keep their diffs; a root with no captured baseline says so rather
 * than guessing one.
 */
export async function refreshReviewTurnRoots(
  cwd: null | string,
  bases: Record<string, string>,
  list: (root: string, baseRef: string) => Promise<HermesReviewList>
): Promise<void> {
  const roots = attachedTurnRoots(cwd)
  const seq = (turnRootsSeq += 1)

  if (!roots.length) {
    $reviewTurnRoots.set([])

    return
  }

  const settled = await Promise.allSettled(
    roots.map(root => (bases[root] ? list(root, bases[root]) : Promise.resolve(null)))
  )

  if (seq !== turnRootsSeq) {
    return
  }

  $reviewTurnRoots.set(
    roots.map((root, index) => {
      const outcome = settled[index]
      const base = { added: 0, files: [], label: rootLabel(root), removed: 0, root }

      if (outcome.status === 'fulfilled' && !outcome.value) {
        return { ...base, status: 'noBaseline' as const }
      }

      // A read that failed, or that came back without the baseline it was given (the backend
      // answers a missing folder or a non-repo with an empty, base-less list), is unavailable:
      // never shown as "no changes".
      if (outcome.status === 'rejected' || !outcome.value?.base) {
        return { ...base, status: 'unavailable' as const }
      }

      const files = outcome.value.files.filter(file => !isExcludedPath(file.path))

      return {
        ...base,
        added: files.reduce((sum, file) => sum + file.added, 0),
        files,
        removed: files.reduce((sum, file) => sum + file.removed, 0),
        status: 'ok' as const
      }
    })
  )
}
