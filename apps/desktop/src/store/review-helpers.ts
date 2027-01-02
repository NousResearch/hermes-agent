// Pure & bridge-level helpers for the Review pane store: git-root discovery,
// path matching, turn-diff fallback projection, and repo display naming.

import { type ChangedFile, combineChangedFileDiffs } from '@/components/assistant-ui/thread/changed-files'
import type { HermesReviewFile } from '@/global'
import { type DesktopFsSessionScope, desktopGitRoot, isDesktopFsRemoteMode } from '@/lib/desktop-fs'
import { hostHas } from '@/lib/host-capabilities'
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

/** True when the targeted host/bridge can answer `desktopGitRoot` probes. */
export function canProbeGitRoot(scope?: DesktopFsSessionScope): boolean {
  const explicitConnectionId = scope?.owner?.connectionId?.trim() || ''
  const explicitLocal = explicitConnectionId === 'local' && hostHas('nativeHostFiles')
  const explicitRemote = Boolean(explicitConnectionId && explicitConnectionId !== 'local')

  if (explicitRemote) {
    return true
  }

  if (!explicitLocal && isDesktopFsRemoteMode()) {
    return true
  }

  return typeof window !== 'undefined' && typeof window.hermesDesktop?.gitRoot === 'function'
}

/**
 * Determine whether `cwd` belongs to a git repository.
 * Returns `null` when the probe is unavailable or failed transiently so callers
 * can distinguish a confirmed non-repo (`false`) from an unknown probe (`null`).
 */
export async function probeIsGitRepo(cwd: string, scope?: DesktopFsSessionScope): Promise<boolean | null> {
  if (!canProbeGitRoot(scope)) {
    return null
  }

  try {
    return (await desktopGitRoot(cwd, scope)) !== null
  } catch {
    return null
  }
}

/** The turn's files with each relative tool path resolved once against `baseCwd`. */
export function resolveTurnFilePaths(files: readonly ChangedFile[], baseCwd: null | string): ChangedFile[] {
  return files.map(file => ({ ...file, path: resolvePathAgainstBase(file.diskPath || file.path, baseCwd) }))
}

/** Git roots found for a turn's edited files. A path whose lookup failed is in
 *  `failed` and absent from `rootByPath`: unknown, not a confirmed non-repo. */
export interface TurnRepoDiscovery {
  failed: string[]
  repos: string[]
  rootByPath: Record<string, string | null>
}

const LOOKUP_FAILED = Symbol('lookup-failed')

/**
 * Resolve git roots for a turn's edited files in parallel, deduplicating probes
 * by resolved path and preserving first-seen repo order.
 */
export async function resolveTurnFileRepos(
  files: readonly ChangedFile[],
  baseCwd: null | string,
  scope?: DesktopFsSessionScope
): Promise<TurnRepoDiscovery> {
  if (!canProbeGitRoot(scope) || files.length === 0) {
    return { failed: [], repos: [], rootByPath: {} }
  }

  const probeCache = new Map<string, Promise<null | string | typeof LOOKUP_FAILED>>()

  const probe = (probePath: string): Promise<null | string | typeof LOOKUP_FAILED> => {
    let pending = probeCache.get(probePath)

    if (!pending) {
      pending = desktopGitRoot(probePath, scope).then(
        root => root?.trim() || null,
        () => LOOKUP_FAILED
      )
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
  const failed: string[] = []
  const seenRepos = new Set<string>()
  const repos: string[] = []

  for (const [filePath, root] of entries) {
    if (root === LOOKUP_FAILED) {
      failed.push(filePath)

      continue
    }

    rootByPath[filePath] = root

    if (root) {
      const key = comparisonPath(root)

      if (!seenRepos.has(key)) {
        seenRepos.add(key)
        repos.push(root)
      }
    }
  }

  return { failed, repos, rootByPath }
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

/** Drop `.` segments and fold `name/..` pairs, so `/repo/src/./a.ts` compares as `/repo/src/a.ts`. */
export function withoutDotSegments(path: string): string {
  const out: string[] = []

  for (const part of path.split('/')) {
    if (part === '.') {
      continue
    }

    const last = out.at(-1)

    if (part === '..' && last !== undefined && last !== '' && last !== '..') {
      out.pop()
    } else {
      out.push(part)
    }
  }

  return out.join('/')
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
    const normalized = withoutDotSegments(cleanPath(path))
    const rel = relativeToRepoRoot(normalized, repoRoot)
    const relKey = comparisonPath(rel)
    // The tool's own spelling first (captured rows keep it, `src/./a.ts`), then the
    // dot-normalized one, which is how git lists the file.
    const spelledKey = comparisonPath(relativeToRepoRoot(path, repoRoot))
    const exact =
      files.find(file => comparisonPath(normalizeSlashes(file.path)) === spelledKey) ??
      files.find(file => comparisonPath(withoutDotSegments(normalizeSlashes(file.path))) === relKey)

    if (exact) {
      return exact
    }

    // A path under the known root names one repo-relative file. A tail match
    // would take a same-named file elsewhere (`a.ts` for `src/a.ts`) and stop
    // the scope probe before the scope that lists the real one.
    if (rel !== normalized) {
      return undefined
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

  const keysFor = (value: string): string[] =>
    repoRoot ? [comparisonPath(value), comparisonPath(relativeToRepoRoot(value, repoRoot))] : [comparisonPath(value)]

  const exactBy = (normalize: (value: string) => string): ReviewTurnFile | undefined => {
    const targetKeys = new Set(keysFor(normalize(target)))

    return files.find(file => keysFor(normalize(normalizeSlashes(file.path))).some(key => targetKeys.has(key)))
  }

  // Exact matches across every entry first: a nested capture listed earlier
  // (`/repo/src/app.ts`) must not answer the root row (`app.ts`) by suffix. The
  // tool's own spelling wins over the dot-normalized one, since two captured
  // spellings are two rows with their own diffs.
  const exact = exactBy(value => value) ?? exactBy(withoutDotSegments)

  if (exact) {
    return exact
  }

  return files.find(file => {
    const fileNorm = normalizeSlashes(file.path)

    return fileNorm.endsWith(`/${target}`) || target.endsWith(`/${fileNorm}`)
  })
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
