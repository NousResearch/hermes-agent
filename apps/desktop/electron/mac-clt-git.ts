import { execFile } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'
import { promisify } from 'node:util'

const execFileAsync = promisify(execFile)

export const APPLE_GIT_STUB = '/usr/bin/git'
export const XCODE_SELECT_PATH = '/usr/bin/xcode-select'
export const XCODE_SELECT_TIMEOUT_MS = 2_000
export const NEGATIVE_CACHE_TTL_MS = 5_000

export interface CltGitCache {
  check: (probe: () => Promise<boolean>, opts?: { nowMs?: () => number }) => Promise<boolean>
}

export interface MacGitCheckOptions {
  platform?: NodeJS.Platform
  env?: NodeJS.ProcessEnv
  appleStubPath?: string
  developerDirProbe?: (env: NodeJS.ProcessEnv) => Promise<string>
  cache?: CltGitCache
  nowMs?: () => number
  realpath?: (filePath: string) => string
  isExecutableFile?: (filePath: string) => boolean
}

export interface PosixGitResolveOptions extends MacGitCheckOptions {
  candidates: string[]
  // Tried after `candidates`. A Finder/Dock launch whose login-shell PATH merge failed sees only
  // /usr/bin:/bin:/usr/sbin:/sbin, while gh's env and the backend's PATH still reach Homebrew git.
  fallbackDirs?: readonly string[]
  /** The app's own copy, used only when none of the computer's runs. */
  bundled?: null | string
  fileExists: (filePath: string) => boolean
  binaryRuns: (filePath: string) => Promise<boolean>
}

export function createCltGitCache(negativeTtlMs: number = NEGATIVE_CACHE_TTL_MS): CltGitCache {
  let usable: boolean | null = null
  let expiresAt: number | null = null

  const readCached = (now: number): boolean | null => {
    if (usable === null) {
      return null
    }

    if (expiresAt === null || now < expiresAt) {
      return usable
    }

    usable = null
    expiresAt = null

    return null
  }

  return {
    async check(probe, opts = {}) {
      const nowMs = opts.nowMs ?? Date.now
      const hit = readCached(nowMs())

      if (hit !== null) {
        return hit
      }

      const result = await probe()

      usable = result
      expiresAt = result ? null : nowMs() + negativeTtlMs

      return result
    }
  }
}

const defaultCltCache = createCltGitCache()

function defaultRealpath(filePath: string): string {
  try {
    return fs.realpathSync(filePath)
  } catch {
    return path.resolve(filePath)
  }
}

function defaultIsExecutableFile(filePath: string): boolean {
  try {
    if (!fs.statSync(filePath).isFile()) {
      return false
    }

    fs.accessSync(filePath, fs.constants.X_OK)

    return true
  } catch {
    return false
  }
}

export function hasDeveloperGit(
  devDir: string,
  isExecutableFile: (filePath: string) => boolean = defaultIsExecutableFile
): boolean {
  const trimmed = devDir.trim()

  if (!trimmed) {
    return false
  }

  // xcode-select(1): DEVELOPER_DIR may name either the Developer dir or Xcode.app.
  for (const root of [trimmed, path.join(trimmed, 'Contents', 'Developer')]) {
    if (isExecutableFile(path.join(root, 'usr', 'bin', 'git'))) {
      return true
    }
  }

  return false
}

export async function probeXcodeSelectDeveloperDir(
  env: NodeJS.ProcessEnv = process.env,
  opts: { xcodeSelect?: string; timeoutMs?: number } = {}
): Promise<string> {
  try {
    const { stdout } = await execFileAsync(opts.xcodeSelect ?? XCODE_SELECT_PATH, ['-p'], {
      encoding: 'utf8',
      env,
      windowsHide: true,
      timeout: opts.timeoutMs ?? XCODE_SELECT_TIMEOUT_MS
    })

    return stdout.trim()
  } catch {
    return ''
  }
}

export async function isUsableMacGitCandidate(candidate: string, opts: MacGitCheckOptions = {}): Promise<boolean> {
  if (!candidate) {
    return false
  }

  const platform = opts.platform ?? process.platform

  if (platform !== 'darwin') {
    return true
  }

  const realpath = opts.realpath ?? defaultRealpath
  const appleStubPath = opts.appleStubPath ?? APPLE_GIT_STUB

  if (realpath(candidate) !== realpath(appleStubPath)) {
    return true
  }

  const env = opts.env ?? process.env
  const isExecutableFile = opts.isExecutableFile ?? defaultIsExecutableFile
  const devDir = String(env.DEVELOPER_DIR || '').trim()

  if (devDir) {
    return hasDeveloperGit(devDir, isExecutableFile)
  }

  const probe = opts.developerDirProbe ?? probeXcodeSelectDeveloperDir
  const cache = opts.cache ?? defaultCltCache

  return cache.check(async () => hasDeveloperGit(await probe(env), isExecutableFile), { nowMs: opts.nowMs })
}

export async function resolvePosixGitBinary(opts: PosixGitResolveOptions): Promise<string | null> {
  const fallbacks = (opts.fallbackDirs ?? []).map(dir => path.join(dir, 'git'))
  const existing = [...new Set([...opts.candidates, ...fallbacks])].filter(opts.fileExists)
  let firstNonStub: string | null = null
  let blockedCltStub = false

  for (const candidate of existing) {
    if (!(await isUsableMacGitCandidate(candidate, opts))) {
      blockedCltStub = true

      continue
    }

    firstNonStub ??= candidate

    if (await opts.binaryRuns(candidate)) {
      return candidate
    }
  }

  if (opts.bundled) {
    return opts.bundled
  }

  if (firstNonStub) {
    return firstNonStub
  }

  if (blockedCltStub) {
    return null
  }

  const platform = opts.platform ?? process.platform
  const env = opts.env ?? process.env
  const appleStubPath = opts.appleStubPath ?? APPLE_GIT_STUB

  // POSIX execvp falls back to /usr/bin:/bin when PATH is unset, which reaches the stub.
  if (
    platform === 'darwin' &&
    env.PATH === undefined &&
    opts.fileExists(appleStubPath) &&
    !(await isUsableMacGitCandidate(appleStubPath, opts))
  ) {
    return null
  }

  return 'git'
}

export function runOptionalGit<TResult extends { code: number | null; stdout: string; stderr: string }, TOptions>(
  gitBin: string | null,
  args: string[],
  options: TOptions,
  runGit: (git: string, args: string[], options: TOptions) => Promise<TResult>
): Promise<TResult | { code: number; stdout: string; stderr: string }> {
  return gitBin
    ? runGit(gitBin, args, options)
    : Promise.resolve({ code: 1, stdout: '', stderr: 'git is not available' })
}
