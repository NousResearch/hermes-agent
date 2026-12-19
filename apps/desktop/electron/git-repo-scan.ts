// Repo-first discovery: walk bounded roots for Git repositories using only
// Node's fs APIs. Electron owns this machine-local capability; the renderer
// supplies the profile-scoped policy from Hermes config.

import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

const fsp = fs.promises
const DEFAULT_MAX_DEPTH = 3
const MAX_CONCURRENCY = 32
const JUNK_DIRS = new Set(['Applications', 'Library', 'node_modules', 'site-packages', 'vendor', 'venv'])

export interface RepoScanOptions {
  maxDepth?: number
  enabled?: boolean
  excludePaths?: string[]
  // Platform override for the darwin-only TCC media-dir skip (tests force
  // 'darwin' on Linux CI; production omits it).
  platform?: NodeJS.Platform
}

export interface RepoScanPathOptions {
  homeDir?: string
  platform?: NodeJS.Platform
}

// Avoid macOS TCC prompts when the default home scan reaches protected media
// folders. Nested names and explicitly supplied media roots remain scannable.
const MEDIA_ROOT_DIRS = new Set(['Movies', 'Music', 'Pictures', 'Public'])

// These packages look like directories but are TCC-protected and cannot contain
// user repositories, including when stored outside the default media folders.
const LIBRARY_PACKAGE_SUFFIXES = ['.photoslibrary', '.musiclibrary', '.tvlibrary', '.aplibrary']

function isLibraryPackage(name: string): boolean {
  const lower = String(name).toLowerCase()

  return LIBRARY_PACKAGE_SUFFIXES.some(suffix => lower.endsWith(suffix))
}

interface NormalizedScanPath {
  key: string
  value: string
}

function pathApiFor(platform: NodeJS.Platform): path.PlatformPath {
  return platform === 'win32' ? path.win32 : path.posix
}

export function normalizeRepoScanPath(rawPath: string, options: RepoScanPathOptions = {}): NormalizedScanPath | null {
  const platform = options.platform ?? process.platform
  const homeDir = options.homeDir ?? os.homedir()
  const pathApi = pathApiFor(platform)
  const raw = String(rawPath ?? '').trim()

  if (!raw) {
    return null
  }

  let expanded = raw

  if (raw === '~') {
    expanded = homeDir
  } else if (raw.startsWith('~/') || raw.startsWith('~\\')) {
    expanded = pathApi.join(homeDir, raw.slice(2))
  }

  const absolute = pathApi.isAbsolute(expanded) ? expanded : pathApi.resolve(homeDir, expanded)
  const value = pathApi.normalize(absolute)
  const key = platform === 'win32' ? value.toLocaleLowerCase('en-US') : value

  return { key, value }
}

export function repoScanPathIsWithin(candidate: string, parent: string, options: RepoScanPathOptions = {}): boolean {
  const platform = options.platform ?? process.platform
  const pathApi = pathApiFor(platform)
  const candidatePath = normalizeRepoScanPath(candidate, options)
  const parentPath = normalizeRepoScanPath(parent, options)

  if (!candidatePath || !parentPath) {
    return false
  }

  return isWithin(candidatePath, parentPath, pathApi)
}

function isWithin(candidate: NormalizedScanPath, parent: NormalizedScanPath, pathApi: path.PlatformPath): boolean {
  const relative = pathApi.relative(parent.key, candidate.key)

  return (
    relative === '' || (relative !== '..' && !relative.startsWith(`..${pathApi.sep}`) && !pathApi.isAbsolute(relative))
  )
}

async function mapLimit<T>(items: T[], limit: number, fn: (item: T) => Promise<void>): Promise<void> {
  let cursor = 0

  async function worker(): Promise<void> {
    while (cursor < items.length) {
      const index = cursor
      cursor += 1
      await fn(items[index])
    }
  }

  await Promise.all(Array.from({ length: Math.min(limit, items.length) }, () => worker()))
}

/**
 * Scan explicitly configured roots for Git repositories. An empty root list is
 * intentionally a no-op: silently expanding it to the user's home directory
 * traverses the whole home (and, on macOS, can reach TCC-protected locations)
 * during ordinary Desktop startup (#53328). Disabled discovery returns before
 * resolving home or reading the filesystem.
 */
export async function scanGitRepos(roots: string[], options: RepoScanOptions = {}) {
  if (options.enabled === false || !Array.isArray(roots) || roots.length === 0) {
    return []
  }

  const maxDepthValue = Number(options.maxDepth)
  const maxDepth = Number.isFinite(maxDepthValue) && maxDepthValue >= 0 ? maxDepthValue : DEFAULT_MAX_DEPTH
  const platform = options.platform ?? process.platform
  const pathApi = pathApiFor(platform)
  const pathOptions = { platform, homeDir: os.homedir() }

  const searchRoots = [
    ...new Map(
      roots
        .map(root => normalizeRepoScanPath(root, pathOptions))
        .filter((entry): entry is NormalizedScanPath => entry !== null)
        .map(entry => [entry.key, entry.value])
    ).values()
  ]

  // Containment historically normalizes the resolved exclusion again. Resolving
  // ".." can expose trailing whitespace that the second pass trims.
  const exclusions = (options.excludePaths ?? [])
    .map(excluded => {
      const resolved = normalizeRepoScanPath(excluded, pathOptions)

      return resolved && normalizeRepoScanPath(resolved.value, pathOptions)
    })
    .filter((entry): entry is NormalizedScanPath => entry !== null)

  const found = new Map<string, { root: string; label: string }>()

  async function visit(dir: string, depth: number, next: string[]): Promise<void> {
    const candidate = exclusions.length ? normalizeRepoScanPath(dir, pathOptions) : null

    if (candidate && exclusions.some(excluded => isWithin(candidate, excluded, pathApi))) {
      return
    }

    let entries: fs.Dirent[]

    try {
      entries = await fsp.readdir(dir, { withFileTypes: true })
    } catch {
      return
    }

    const gitDir = entries.find(entry => entry.name === '.git' && entry.isDirectory())

    if (gitDir) {
      try {
        await fsp.access(path.join(dir, '.git', 'HEAD'), fs.constants.R_OK)
      } catch {
        return
      }

      const normalized = candidate ?? normalizeRepoScanPath(dir, pathOptions)

      if (normalized) {
        found.set(normalized.key, {
          root: normalized.value,
          label: path.basename(normalized.value) || normalized.value
        })
      }

      return
    }

    if (depth + 1 > maxDepth) {
      return
    }

    for (const entry of entries) {
      if (!entry.isDirectory() || entry.name.startsWith('.') || JUNK_DIRS.has(entry.name)) {
        continue
      }

      // Explicit media roots and nested folders named Music remain scannable.
      if (platform === 'darwin' && ((depth === 0 && MEDIA_ROOT_DIRS.has(entry.name)) || isLibraryPackage(entry.name))) {
        continue
      }

      next.push(path.join(dir, entry.name))
    }
  }

  // A separate pool per directory multiplies the budget at every branch.
  // Share one pool across all roots and parents at the same depth.
  let level = searchRoots

  for (let depth = 0; level.length; depth += 1) {
    const next: string[] = []

    await mapLimit(level, MAX_CONCURRENCY, dir => visit(dir, depth, next))
    level = next
  }

  return [...found.values()]
}
