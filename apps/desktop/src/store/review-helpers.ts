// Pure & bridge-level helpers for the Review pane store: git-root discovery,
// path matching, turn-diff fallback projection, and repo display naming.

import { type ChangedFile, combineChangedFileDiffs } from '@/components/assistant-ui/thread/changed-files'
import type { HermesReviewFile } from '@/global'
import { desktopGitRoot, isDesktopFsRemoteMode } from '@/lib/desktop-fs'
import { cleanPath, comparisonPath } from '@/lib/path-compare'

export type ReviewScopeSource = 'session' | 'tile' | 'turn'

export interface ReviewTurnFile {
  added: number
  /** Combined unified diff captured across edits to this file in the turn. */
  diff: string
  name: string
  path: string
  removed: number
}

export interface ReviewTurnOpenOptions {
  /** Base cwd for resolving relative tool paths (e.g. the view's cwd). */
  baseCwd?: null | string
  /** Files captured from the settled turn's ChangedFilesCard. */
  turnFiles?: readonly ChangedFile[]
}

export function normalizeSlashes(value: string): string {
  return value.replace(/\\/g, '/').replace(/\/+$/, '')
}

function isAbsoluteLike(filePath: string): boolean {
  return /^([a-zA-Z]:[\\/]|\/|\\\\|~(?:[\\/]|$))/.test(filePath)
}

/** Resolve a tool-reported file path against `baseCwd` when it is relative. */
export function resolvePathAgainstBase(filePath: string, baseCwd: null | string): string {
  const trimmed = filePath.trim()

  if (!trimmed || isAbsoluteLike(trimmed)) {
    return trimmed
  }

  const base = baseCwd?.trim().replace(/[/\\]+$/, '')

  return base ? `${base}/${trimmed.replace(/^[/\\]+/, '')}` : trimmed
}

/** True when the active host/bridge can answer `desktopGitRoot` probes. */
export function canProbeGitRoot(): boolean {
  if (isDesktopFsRemoteMode()) {
    return true
  }

  return typeof window !== 'undefined' && typeof window.hermesDesktop?.gitRoot === 'function'
}

/**
 * Determine whether `cwd` belongs to a git repository.
 * Returns `null` when the probe is unavailable or failed transiently so callers
 * can distinguish a confirmed non-repo (`false`) from an unknown probe (`null`).
 */
export async function probeIsGitRepo(cwd: string): Promise<boolean | null> {
  if (!canProbeGitRoot()) {
    return null
  }

  try {
    return (await desktopGitRoot(cwd)) !== null
  } catch {
    return null
  }
}

/**
 * Resolve git roots for a turn's edited files in parallel, deduplicating probes
 * by resolved path and preserving first-seen repo order.
 */
export async function resolveTurnFileRepos(
  files: readonly ChangedFile[],
  baseCwd: null | string
): Promise<{ repos: string[]; rootByPath: Record<string, string | null> }> {
  if (!canProbeGitRoot() || files.length === 0) {
    return { repos: [], rootByPath: {} }
  }

  const probeCache = new Map<string, Promise<string | null>>()

  const probe = (probePath: string): Promise<string | null> => {
    let pending = probeCache.get(probePath)

    if (!pending) {
      pending = desktopGitRoot(probePath)
        .then(root => root?.trim() || null)
        .catch(() => null)
      probeCache.set(probePath, pending)
    }

    return pending
  }

  const entries = await Promise.all(
    files.map(async file => {
      const target = resolvePathAgainstBase(file.path, baseCwd)
      const root = target ? await probe(target) : null

      return [file.path, root] as const
    })
  )

  const rootByPath: Record<string, string | null> = {}
  const seenRepos = new Set<string>()
  const repos: string[] = []

  for (const [filePath, root] of entries) {
    rootByPath[filePath] = root

    if (root) {
      const key = comparisonPath(root)

      if (!seenRepos.has(key)) {
        seenRepos.add(key)
        repos.push(root)
      }
    }
  }

  return { repos, rootByPath }
}

/** Convert `ChangedFile[]` from `deriveChangedFiles` into stored turn-diff entries. */
export function toReviewTurnFiles(files: readonly ChangedFile[]): ReviewTurnFile[] {
  return files.map(file => ({
    added: file.added,
    diff: combineChangedFileDiffs(file.diffs),
    name: file.name,
    path: file.path,
    removed: file.removed
  }))
}

/** Make `filePath` relative to `repoRoot` when it lies under that root. */
export function relativeToRepoRoot(filePath: string, repoRoot: null | string): string {
  const cleanedPath = cleanPath(filePath)

  if (!repoRoot) {
    return cleanedPath
  }

  const cleanedRoot = cleanPath(repoRoot)
  const rootKey = comparisonPath(cleanedRoot)
  const pathKey = comparisonPath(cleanedPath)

  if (pathKey.startsWith(`${rootKey}/`)) {
    return cleanedPath.slice(cleanedRoot.length + 1)
  }

  return cleanedPath
}

/** The changed file matching a tool-reported path (absolute or repo-relative). */
export function matchReviewFile(
  files: readonly HermesReviewFile[],
  path: string,
  repoRoot?: null | string
): HermesReviewFile | undefined {
  const target = normalizeSlashes(path)

  if (!target) {
    return undefined
  }

  if (repoRoot) {
    const rel = relativeToRepoRoot(path, repoRoot)
    const relKey = comparisonPath(rel)
    const exact = files.find(file => comparisonPath(normalizeSlashes(file.path)) === relKey)

    if (exact) {
      return exact
    }
  }

  return files.find(file => {
    const candidate = normalizeSlashes(file.path)

    return candidate === target || target.endsWith(`/${candidate}`) || candidate.endsWith(`/${target}`)
  })
}

/** Find the captured turn-file entry corresponding to a repo-relative or absolute path. */
export function matchTurnFile(
  files: readonly ReviewTurnFile[],
  path: string,
  repoRoot?: null | string
): ReviewTurnFile | undefined {
  const target = normalizeSlashes(path)

  if (!target) {
    return undefined
  }

  const targetKey = comparisonPath(target)

  for (const file of files) {
    const fileNorm = normalizeSlashes(file.path)

    if (comparisonPath(fileNorm) === targetKey) {
      return file
    }

    if (repoRoot) {
      const rel = relativeToRepoRoot(file.path, repoRoot)

      if (comparisonPath(rel) === targetKey) {
        return file
      }
    }

    if (fileNorm.endsWith(`/${target}`) || target.endsWith(`/${fileNorm}`)) {
      return file
    }
  }

  return undefined
}

/** Filter captured turn files to those belonging to `repoRoot` (if known). */
export function turnFilesForRepo(
  turnFiles: readonly ReviewTurnFile[],
  turnRoots: Record<string, string | null>,
  repoRoot: null | string
): ReviewTurnFile[] {
  if (!repoRoot) {
    return [...turnFiles]
  }

  const rootKey = comparisonPath(repoRoot)
  const matched = turnFiles.filter(file => {
    const knownRoot = turnRoots[file.path]

    if (knownRoot !== undefined) {
      return knownRoot !== null && comparisonPath(knownRoot) === rootKey
    }

    const fileKey = comparisonPath(cleanPath(file.path))

    return fileKey.startsWith(`${rootKey}/`)
  })

  return matched
}

/** Project captured turn files into `HermesReviewFile` rows for `ReviewFileTree`. */
export function turnFilesToReviewFiles(
  turnFiles: readonly ReviewTurnFile[],
  repoRoot?: null | string
): HermesReviewFile[] {
  return turnFiles.map(file => ({
    added: file.added,
    path: repoRoot ? relativeToRepoRoot(file.path, repoRoot) : cleanPath(file.path),
    removed: file.removed,
    staged: false,
    status: 'M'
  }))
}

/** True when `a` and `b` denote the same normalized filesystem path. */
export function sameRepoPath(a: null | string | undefined, b: null | string | undefined): boolean {
  if (!a?.trim() || !b?.trim()) {
    return false
  }

  return comparisonPath(a.trim()) === comparisonPath(b.trim())
}

/**
 * Compact display name for a repo/worktree path in the Review header.
 * Uses the basename, or `parent/basename` when multiple detected repos share
 * the same basename so worktrees remain distinguishable.
 */
export function repoDisplayLabel(repoPath: string, allRepos: readonly string[] = []): string {
  const segments = cleanPath(repoPath).split('/').filter(Boolean)
  const base = segments.at(-1) || repoPath

  if (segments.length < 2 || allRepos.length <= 1) {
    return base
  }

  const baseLower = base.toLowerCase()
  const colliding = allRepos.filter(other => {
    const otherBase = cleanPath(other).split('/').filter(Boolean).at(-1) || other

    return otherBase.toLowerCase() === baseLower
  })

  return colliding.length > 1 ? `${segments.at(-2)}/${base}` : base
}
