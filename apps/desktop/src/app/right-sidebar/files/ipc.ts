import ignore from 'ignore'

import type { HermesReadDirEntry, HermesReadDirResult } from '@/global'
import {
  desktopFsReadsThisMachine,
  desktopFsRequestRouteKey,
  type DesktopFsSessionScope,
  desktopGitRoot,
  readDesktopDir,
  readDesktopFileDataUrl
} from '@/lib/desktop-fs'
import { ALWAYS_EXCLUDED, SHOW_IGNORED_EXCLUDED } from '@/lib/excluded-paths'
import { cleanPath, comparisonPath, isUnderPath } from '@/lib/path-compare'

import { showsIgnoredFiles } from './prefs'

export type ProjectTreeEntry = HermesReadDirEntry

interface GitignoreRule {
  base: string
  ig: ReturnType<typeof ignore>
}

/** The filesystem one listing pass reads: its calls, and the route its cache entries are keyed by. */
interface ProjectFs {
  gitRoot: (path: string) => Promise<string | null>
  listDir: (path: string) => Promise<HermesReadDirResult>
  readDataUrl: (path: string) => Promise<string>
  route: string
}

/** A project tree's reads, bound once to the filesystem of one session scope. */
export interface ProjectDirReader {
  /** Forgets the git and .gitignore probes cached at or under `rootPath` on this filesystem. */
  clearCache: (rootPath: string) => void
  /** Whether the files are on this computer's disk. */
  onThisMachine: boolean
  /** One directory of the project at `rootPath`, minus excluded and gitignored entries. */
  read: (dirPath: string, rootPath?: string) => Promise<HermesReadDirResult>
  /** The request route the reads go to: the same path on another route is another tree. */
  route: string
}

const gitRootCache = new Map<string, Promise<string | null>>()
const gitignoreCache = new Map<string, Promise<GitignoreRule | null>>()
const nestedRepoCache = new Map<string, Promise<boolean>>()

function decodeDataUrl(dataUrl: string) {
  const match = dataUrl.match(/^data:[^,]*,(.*)$/)
  const data = match?.[1] || ''
  const isBase64 = dataUrl.slice(0, dataUrl.indexOf(',')).includes(';base64')

  if (!isBase64) {
    return decodeURIComponent(data)
  }

  const bytes = Uint8Array.from(atob(data), ch => ch.charCodeAt(0))

  return new TextDecoder().decode(bytes)
}

/** Strict POSIX-style relative path; null if `child` is not inside `root`. */
function relativeTo(root: string, child: string) {
  const r = cleanPath(root)
  const c = cleanPath(child)
  const rKey = comparisonPath(r)
  const cKey = comparisonPath(c)

  if (cKey === rKey) {
    return ''
  }

  return cKey.startsWith(`${rKey}/`) ? c.slice(r.length + 1) : null
}

/** Repo-root → repo-root/a → repo-root/a/b → … for every dir between root and `dir`. */
function ancestorDirs(root: string, dir: string) {
  const r = cleanPath(root)
  const rel = relativeTo(r, dir)

  if (rel === null || rel === '') {
    return [r]
  }

  const dirs = [r]
  let current = r

  for (const part of rel.split('/').filter(Boolean)) {
    current = `${current}/${part}`
    dirs.push(current)
  }

  return dirs
}

async function gitRootFor(fs: ProjectFs, start: string) {
  const key = `${fs.route}:${cleanPath(start)}`
  let cached = gitRootCache.get(key)

  if (!cached) {
    cached = fs.gitRoot(cleanPath(start))
    gitRootCache.set(key, cached)
  }

  return cached
}

/** Read .gitignore at `dir` if it actually exists — never probe missing files. */
async function readGitignore(fs: ProjectFs, dir: string): Promise<GitignoreRule | null> {
  try {
    const listing = await fs.listDir(dir)

    if (!listing.entries.some(e => e.name === '.gitignore' && !e.isDirectory)) {
      return null
    }

    const text = decodeDataUrl(await fs.readDataUrl(`${dir}/.gitignore`))

    return { base: dir, ig: ignore().add(text) }
  } catch {
    return null
  }
}

async function gitignoreFor(fs: ProjectFs, dir: string) {
  const key = `${fs.route}:${cleanPath(dir)}`
  let cached = gitignoreCache.get(key)

  if (!cached) {
    cached = readGitignore(fs, cleanPath(dir))
    gitignoreCache.set(key, cached)
  }

  return cached
}

/**
 * A directory that is the root of its OWN repository is a nested repo (or worktree) root.
 * Never hide those behind the parent's .gitignore: ignoring them there is exactly how the
 * common repo-inside-repo layout keeps a superproject clean, and hiding them makes real,
 * version-controlled work vanish from the tree with no way to reveal it.
 *
 * Ask git, not the directory listing: the readDir bridge strips `.git` entries
 * (FS_READDIR_HIDDEN in electron/fs-read-dir.ts), so a listing probe finds them in tests
 * (mocked listings) but never in production. `git rev-parse --show-toplevel` answers for
 * any directory, ignored or not: a nested repo resolves to itself, an ordinary ignored
 * directory resolves to the parent's root.
 */
async function isNestedRepoRoot(fs: ProjectFs, entry: HermesReadDirEntry): Promise<boolean> {
  if (!entry.isDirectory) {
    return false
  }

  const key = `${fs.route}:${cleanPath(entry.path)}`
  let cached = nestedRepoCache.get(key)

  if (!cached) {
    cached = (async () => {
      try {
        const root = await fs.gitRoot(cleanPath(entry.path))

        return root !== null && comparisonPath(root) === comparisonPath(entry.path)
      } catch {
        return false
      }
    })()
    nestedRepoCache.set(key, cached)
  }

  return cached
}

function ignoredBy(rules: GitignoreRule[], entry: HermesReadDirEntry) {
  return rules.some(rule => {
    const rel = relativeTo(rule.base, entry.path)

    if (rel === null || rel === '') {
      return false
    }

    return rule.ig.ignores(entry.isDirectory ? `${rel}/` : rel)
  })
}

async function filterIgnored(fs: ProjectFs, entries: HermesReadDirEntry[], rootPath: string, dirPath: string) {
  // Opting a project into its ignored files skips the gitignore pass entirely —
  // no git-root probe, no .gitignore reads. ALWAYS_EXCLUDED still applies: `.git`
  // internals and dependency/build dirs are never worth browsing, in any repo.
  if (showsIgnoredFiles(rootPath)) {
    return entries
  }

  // Anchor the rule lookup at the nearest repository root of the LISTED directory,
  // not the project root. A parent repo's .gitignore stops at a nested repo's
  // boundary (git applies ignore rules only within their own repository), so
  // inside dev/<repo> only <repo>'s own .gitignore chain governs. Without this,
  // the parent's `dev/*` pattern matches every entry inside the nested repo and
  // the tree shows an empty folder one level down.
  const root = (await gitRootFor(fs, dirPath)) ?? (await gitRootFor(fs, rootPath))

  if (!root) {
    return entries
  }

  const rules = (await Promise.all(ancestorDirs(root, dirPath).map(dir => gitignoreFor(fs, dir)))).filter(
    (r): r is GitignoreRule => Boolean(r)
  )

  if (rules.length === 0) {
    return entries
  }

  // Probe only entries the rules would hide: a nested repo root stays visible,
  // everything else the parent ignores is filtered as before.
  const visible = await Promise.all(
    entries.map(async entry => {
      if (!ignoredBy(rules, entry)) {
        return entry
      }

      return (await isNestedRepoRoot(fs, entry)) ? entry : null
    })
  )

  return visible.filter((entry): entry is HermesReadDirEntry => entry !== null)
}

async function listProjectDir(fs: ProjectFs, dirPath: string, rootPath: string): Promise<HermesReadDirResult> {
  if (!window.hermesDesktop) {
    return { entries: [], error: 'no-bridge' }
  }

  // The transport-level noise (.git internals, dependency/build dirs) is
  // stripped at both ends, so the reveal floor is SHOW_IGNORED_EXCLUDED —
  // ALWAYS_EXCLUDED names the transports keep (out, vendor, coverage, …)
  // stay browsable in a project that opted into showing ignored files (#55169).
  const showIgnored = showsIgnoredFiles(rootPath)
  const filterSet = showIgnored ? SHOW_IGNORED_EXCLUDED : ALWAYS_EXCLUDED
  const result = await fs.listDir(dirPath)
  const entries = (result?.entries ?? []).filter(entry => !filterSet.has(entry.name))

  return { ...result, entries: showIgnored ? entries : await filterIgnored(fs, entries, rootPath, dirPath) }
}

const scopedReaders = new WeakMap<DesktopFsSessionScope, ProjectDirReader>()

/** Binds a tree's reads to `scope`'s filesystem (absent = the window's). A frozen scope keeps one
 *  reader for as long as its route holds, so the reader's identity can key the tree's effects. */
export function projectDirReader(scope?: DesktopFsSessionScope): ProjectDirReader {
  const route = desktopFsRequestRouteKey({ sessionScope: scope })
  const known = scope && scopedReaders.get(scope)

  if (known?.route === route) {
    return known
  }

  const fs: ProjectFs = {
    gitRoot: path => desktopGitRoot(path, scope),
    listDir: path => readDesktopDir(path, scope),
    readDataUrl: path => readDesktopFileDataUrl(path, scope),
    route
  }

  const reader: ProjectDirReader = {
    clearCache: rootPath => evictCachedUnder(route, rootPath),
    onThisMachine: desktopFsReadsThisMachine(scope),
    read: (dirPath, rootPath = dirPath) => listProjectDir(fs, dirPath, rootPath),
    route
  }

  if (scope) {
    scopedReaders.set(scope, reader)
  }

  return reader
}

/** One directory of the window's filesystem; a session's tree reads through its projectDirReader. */
export function readProjectDir(dirPath: string, rootPath = dirPath): Promise<HermesReadDirResult> {
  return projectDirReader().read(dirPath, rootPath)
}

/** Everything cached (no `rootPath`), or what the window's filesystem cached at or under `rootPath`. */
export function clearProjectDirCache(rootPath?: string) {
  if (!rootPath) {
    gitRootCache.clear()
    gitignoreCache.clear()
    nestedRepoCache.clear()

    return
  }

  projectDirReader().clearCache(rootPath)
}

function evictCachedUnder(route: string, rootPath: string) {
  // The caches are keyed `<route>:<path>` on every path a listing pass
  // touched — the listed directory (gitRootFor(dirPath)), its .gitignore chain
  // (gitignoreFor over ancestorDirs), and the entries the ignore rules probe
  // (isNestedRepoRoot) — all strict descendants of the root, never the root's
  // own key alone. A refresh (use-project-tree) clears so the re-read probes
  // underneath what is on screen, so evict every key at or under the root.
  // Match on a path boundary via isUnderPath — `/repo` must not evict `/repo2`
  // — and only within that route's cache keys.
  const cachePrefix = `${route}:`
  const inScope = (key: string) => key.startsWith(cachePrefix) && isUnderPath(rootPath, key.slice(cachePrefix.length))

  for (const key of gitRootCache.keys()) {
    if (inScope(key)) {
      gitRootCache.delete(key)
    }
  }

  for (const key of gitignoreCache.keys()) {
    if (inScope(key)) {
      gitignoreCache.delete(key)
    }
  }

  for (const key of nestedRepoCache.keys()) {
    if (inScope(key)) {
      nestedRepoCache.delete(key)
    }
  }
}
