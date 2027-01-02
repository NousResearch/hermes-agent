// Git ops backing the coding rail + Codex-style review pane. Built on `simple-git`
// (a maintained wrapper around the system git binary — same git the rest of the
// app shells to, no native build) so we read structured status()/diffSummary()
// results instead of hand-parsing porcelain. Reads degrade to null/empty on a
// non-repo / remote backend; mutations reject so the renderer can toast.

import { execFile } from 'node:child_process'
import fs from 'node:fs/promises'
import path from 'node:path'

import { isGitEnvKey } from '@simple-git/argv-parser'
import { type SimpleGit, simpleGit } from 'simple-git'

import {
  NO_DRIVER_DIFF_FLAGS,
  READ_GIT_UNSAFE,
  READ_ONLY_GIT_CONFIG,
  REPO_PROGRAM_GIT_CONFIG,
  REPO_PROGRAM_GIT_CONFIG_UNSAFE,
  repoProgramEnv
} from './git-repo-programs'
import { resolveRequestedPathForIpc } from './hardening'
import { execGit, noConsoleGitEnv, simpleGitBinary, windowsGitHost } from './no-console-git'

const COMMIT_CONTEXT_DIFF_MAX_CHARS = 120_000
const COMMIT_CONTEXT_UNTRACKED_MAX = 80
const REVIEW_FILE_CAP = 2_000
const UNTRACKED_LINE_COUNT_CONCURRENCY = 16
const UNTRACKED_LINE_COUNT_MAX_BYTES = 1024 * 1024

// simple-git validates a custom binary path against an ASCII whitelist
// (`/^([a-z]:)?([a-z0-9/.\_~-]+)$/i`). Everything outside it is "restricted": a
// space in the default `C:\Program Files\Git\...`, the parentheses in
// `Program Files (x86)`, the accented user name in `C:\Users\João\...`. Without
// `unsafe.allowUnsafeCustomBinary` simple-git THROWS on such a path.

// simple-git 4 strips every guarded variable (any `GIT_*`, plus EDITOR, VISUAL,
// PAGER, PREFIX, SSH_ASKPASS) from the environment git runs with, and rejects
// the task when one is passed explicitly through `.env()`. These are the ones
// the Review pane keeps forwarding from the user's own environment: the SSH
// transport and askpass helpers `git push` authenticates with, and
// GIT_TERMINAL_PROMPT, which stops a credential prompt from blocking a git
// process that has no terminal.
export const SIMPLE_GIT_ALLOWED_ENV = ['GIT_SSH_COMMAND', 'GIT_SSH', 'GIT_ASKPASS', 'SSH_ASKPASS', 'GIT_TERMINAL_PROMPT']

// simple-git's vulnerability check additionally rejects GIT_SSH/GIT_SSH_COMMAND
// and GIT_ASKPASS/SSH_ASKPASS in an explicit `.env()` (the Windows host path
// below) unless these categories are enabled. The values come from the user's
// environment, never from the renderer.
const SIMPLE_GIT_ALLOWED_ENV_UNSAFE = { allowUnsafeAskPass: true, allowUnsafeSshCommand: true }

// The Review pane parses diff text: a repo's `color.ui`/`color.diff = always` wraps every line in
// ANSI codes (no `@@` hunk is found, so the pane shows nothing) and `diff.suppressBlankEmpty` drops
// the ' ' marker on blank context lines. `-c` outranks the repo's own config. Mirrors
// hermes_cli/_subprocess_compat.py::_GIT_CONFIG_OVERRIDES for the Python review routes.
export const PLAIN_OUTPUT_GIT_CONFIG = ['color.ui=false', 'color.diff=false', 'diff.suppressBlankEmpty=false']

const GIT_CONFIG = [...REPO_PROGRAM_GIT_CONFIG, ...PLAIN_OUTPUT_GIT_CONFIG]

const READ_GIT_CONFIG = [...READ_ONLY_GIT_CONFIG, ...GIT_CONFIG]

const readGitArgs = (args: string[]) => [...READ_GIT_CONFIG.flatMap(entry => ['-c', entry]), ...args]

const ALLOWED_ENV_KEYS = new Set(SIMPLE_GIT_ALLOWED_ENV.map(key => key.toLowerCase()))

// Same test simple-git's environment guard applies, so the explicit env never
// carries a key the guard would reject.
function isGuardedGitEnvKey(key: string): boolean {
  const lower = key.toLowerCase().trim()

  return lower.startsWith('git_') || isGitEnvKey(lower)
}

// Explicit env for the Windows no-console host tuple: the host script needs
// HERMES_GIT_ARGV0, and simple-git replaces the inherited env with whatever
// `.env()` receives, so the rest of the environment is forwarded minus the
// guarded keys that are not allow-listed.
export function simpleGitHostEnv(base: NodeJS.ProcessEnv | undefined, gitBin: string): NodeJS.ProcessEnv {
  const env = noConsoleGitEnv(base, gitBin)

  for (const key of Object.keys(env)) {
    if (isGuardedGitEnvKey(key) && !ALLOWED_ENV_KEYS.has(key.toLowerCase().trim())) {
      delete env[key]
    }
  }

  return env
}

// GUI-launched Electron apps on macOS inherit only a minimal PATH (no
// /opt/homebrew/bin or /usr/local/bin), so `gh` — and the `git` gh shells out
// to — aren't found. Augment PATH with the resolved gh dir + the common
// package-manager bins so gh runs the same way it does in a terminal.
function ghEnv(ghBin) {
  const extra = [ghBin ? path.dirname(ghBin) : '', '/opt/homebrew/bin', '/usr/local/bin', '/usr/bin'].filter(
    dir => dir && dir !== '.'
  )

  return { ...process.env, PATH: [...extra, process.env.PATH].filter(Boolean).join(path.delimiter) }
}

// Run the `gh` CLI in a repo. Resolves { ok, stdout, stderr } so callers branch
// on availability/auth without a throw. gh missing/unauthed → ok:false.
function runGh(args, cwd, ghBin): Promise<{ ok: boolean; stdout: string; stderr: string }> {
  return new Promise(resolve => {
    execFile(
      ghBin || 'gh',
      args,
      { cwd, env: ghEnv(ghBin), windowsHide: true, timeout: 30_000, maxBuffer: 8 * 1024 * 1024 },
      (err, stdout, stderr) =>
        resolve({ ok: !err, stdout: String(stdout || ''), stderr: String(err?.stderr ?? stderr ?? '') })
    )
  })
}

function requireGit(gitBin: string | null | undefined): string | undefined {
  if (gitBin === null) {
    throw new Error('git is not available')
  }

  return gitBin
}

// User-clicked git (stage, commit, push, revert) and inert ref lookups; the repository's hooks run.
// A review row names one exact file. Git reads a bare path as a glob, so a row
// named `a[1].txt` would also stage, unstage, show or DISCARD `a1.txt`.
function literalPathspec(filePath) {
  return `:(literal)${filePath}`
}

function gitFor(cwd, gitBin) {
  return simpleGitFor(cwd, gitBin, GIT_CONFIG)
}

// Git for an automatic read (status, diff, log of whatever project is open), with the repository's
// filter drivers, configured hooks and hooks directory pinned off. Null when the repository's program
// names cannot be discovered: the caller treats that like a folder git cannot read.
async function readGitFor(cwd, gitBin) {
  const env = await repoProgramEnv(cwd, gitBin || 'git', simpleGitHostEnv(process.env, gitBin || 'git'), READ_GIT_CONFIG)

  if (!env) {
    return null
  }

  const pinned = Object.keys(env).filter(isGuardedGitEnvKey)

  return { env, git: simpleGitFor(cwd, gitBin, READ_GIT_CONFIG, { env, pinned }) }
}

// simple-git warns about each setting outside its known-safe list, and will refuse it in its next major
// version. Name exactly the ones this app sets: its `-c` flags and the pins repoProgramEnv adds for the
// checkout. A `*` there is a wildcard, and a repository picks its own filter and hook names.
function ownConfigKeys(config: string[], env: NodeJS.ProcessEnv = {}): string[] {
  const flags = config.map(entry => entry.slice(0, entry.indexOf('=')))
  const pins = Array.from({ length: Number(env.GIT_CONFIG_COUNT ?? 0) }, (_, i) => env[`GIT_CONFIG_KEY_${i}`] ?? '')

  return [...flags, ...pins].filter(key => key && !key.includes('*'))
}

function simpleGitFor(cwd, gitBin, config: string[], read?: { env: NodeJS.ProcessEnv; pinned: string[] }) {
  // `gitBin` is resolved inside the Electron main process from known install
  // locations or PATH — never renderer/user input, and the Windows tuple below is
  // built there too: `gitBin` is the resolved install/path and the python host is
  // this process's own interpreter. simple-git's ASCII whitelist accepts
  // backslashes but rejects every character outside it — the space in the default
  // `C:\Program Files\Git\cmd\git.exe`, the parentheses in `Program Files (x86)`,
  // the accent in `C:\Users\João\...` — and without the escape hatch it THROWS
  // inside the factory, silently breaking the Review pane. Key the hatch on "we
  // resolved this binary ourselves", not on a `/\s/` guess, which still throws for
  // every other restricted character. Falling back to PATH instead is not an
  // option (often absent in GUI-launched apps, and a PATH lookup could resolve a
  // repo-local git.exe).
  // On Windows the binary tuple is [python.exe, host script]. simple-git has no
  // creationFlags slot; the script spawns the real git with CREATE_NO_WINDOW and
  // forwards argv unchanged.
  const host = windowsGitHost(gitBin)
  const binary = simpleGitBinary(gitBin, host)
  const unsafeBinary = Boolean(gitBin) || Array.isArray(binary)

  const git = simpleGit({
    allowConfig: ownConfigKeys(config, read?.env),
    allowEnvironment: [...SIMPLE_GIT_ALLOWED_ENV, ...(read?.pinned ?? [])],
    baseDir: cwd,
    binary,
    config,
    maxConcurrentProcesses: 4,
    trimmed: false,
    unsafe: {
      ...SIMPLE_GIT_ALLOWED_ENV_UNSAFE,
      ...REPO_PROGRAM_GIT_CONFIG_UNSAFE,
      ...(read ? READ_GIT_UNSAFE : {}),
      ...(unsafeBinary ? { allowUnsafeCustomBinary: true } : {})
    }
  })

  if (read) {
    return git.env(read.env)
  }

  return Array.isArray(binary) ? git.env(simpleGitHostEnv(process.env, gitBin || 'git')) : git
}

// simple-git reports renames as `old => new` (and `dir/{old => new}/f`); resolve
// to the NEW path so the row addresses the real file for diff/stage.
function resolveRenamePath(raw) {
  const path = String(raw || '').trim()

  if (!path.includes(' => ')) {
    return path
  }

  const brace = path.match(/^(.*)\{(.*) => (.*)\}(.*)$/)

  if (brace) {
    const [, prefix, , to, suffix] = brace

    return `${prefix}${to}${suffix}`.replace(/\/{2,}/g, '/')
  }

  return (path.split(' => ').pop() ?? '').trim()
}

// DiffResult.files → Map<path, {added, removed}> (binary files carry no line
// delta).
function countsByPath(summary) {
  const map = new Map()

  for (const file of summary.files) {
    map.set(resolveRenamePath(file.file), {
      added: file.binary ? 0 : file.insertions,
      removed: file.binary ? 0 : file.deletions
    })
  }

  return map
}

// Untracked files don't appear in diffSummary(); count insertions from disk so
// the review tree can show +N for new files (matches an all-add diff view).
// Insertions = line count: newline bytes, plus one for a final unterminated
// line. Binary (NUL byte) → 0, mirroring git numstat's "-".
async function untrackedInsertions(cwd, relPath) {
  try {
    const fullPath = path.join(cwd, relPath)
    const stat = await fs.stat(fullPath)

    if (!stat.isFile() || stat.size > UNTRACKED_LINE_COUNT_MAX_BYTES) {
      return 0
    }

    const buf = await fs.readFile(fullPath)

    if (buf.includes(0)) {
      return 0
    }

    let lines = 0

    for (const byte of buf) {
      if (byte === 10) {
        lines++
      }
    }

    return buf.length > 0 && buf[buf.length - 1] !== 10 ? lines + 1 : lines
  } catch {
    return 0
  }
}

function capText(text, maxChars, label = 'truncated') {
  const value = String(text || '')

  if (value.length <= maxChars) {
    return value
  }

  return `${value.slice(0, maxChars)}\n# ${label}: ${value.length - maxChars} chars omitted\n`
}

async function fillUntrackedCounts(cwd, files) {
  const pending = files.filter(file => file.status === '?' && file.added === 0 && file.removed === 0)

  for (let i = 0; i < pending.length; i += UNTRACKED_LINE_COUNT_CONCURRENCY) {
    await Promise.all(
      pending.slice(i, i + UNTRACKED_LINE_COUNT_CONCURRENCY).map(async file => {
        file.added = await untrackedInsertions(cwd, file.path)
      })
    )
  }
}

// Resolve the base ref for "all branch changes": merge-base with the remote
// default branch (origin/HEAD), falling back to common trunk names.
async function branchBase(git) {
  const candidates: string[] = []

  try {
    const head = (await git.revparse(['--abbrev-ref', 'origin/HEAD'])).trim()

    if (head) {
      candidates.push(head)
    }
  } catch {
    // No origin/HEAD configured.
  }

  candidates.push('origin/main', 'origin/master', 'main', 'master')

  for (const ref of candidates) {
    try {
      const base = (await git.raw(['merge-base', 'HEAD', ref])).trim()

      if (base) {
        return base
      }
    } catch {
      // Ref doesn't exist; try the next candidate.
    }
  }

  return null
}

// Resolve the repo's default branch NAME ("main" / "master" / …), preferring
// the remote's HEAD, then common local trunk names. Null when none is found
// (e.g. a fresh repo with only a feature branch). Used to offer "branch off the
// trunk" regardless of which branch you're currently on.
async function defaultBranchName(git) {
  try {
    const head = (await git.revparse(['--abbrev-ref', 'origin/HEAD'])).trim()

    // "origin/main" → "main"; skip the bare "origin/HEAD" placeholder.
    if (head && head !== 'origin/HEAD') {
      return head.replace(/^origin\//, '')
    }
  } catch {
    // No origin/HEAD configured.
  }

  // Prefer a local trunk, then a remote-only one (returns the clean name either
  // way) so "branch off main" works even before main is checked out locally.
  for (const ref of [
    'refs/heads/main',
    'refs/heads/master',
    'refs/remotes/origin/main',
    'refs/remotes/origin/master'
  ]) {
    try {
      await git.raw(['rev-parse', '--verify', '--quiet', ref])

      return ref.replace(/^refs\/(?:heads|remotes\/origin)\//, '')
    } catch {
      // Ref doesn't exist; try the next candidate.
    }
  }

  return null
}

// A status file's single-letter classification, preferring the staged (index)
// code over the worktree code; untracked wins (simple-git marks both '?').
function statusLetter(file) {
  if (file.index === '?' || file.working_dir === '?') {
    return '?'
  }

  const code = file.index && file.index !== ' ' ? file.index : file.working_dir

  return (code || 'M').toUpperCase()
}

const isStaged = file => Boolean(file.index && file.index !== ' ' && file.index !== '?')

async function reviewList(repoPath, scope, baseRef, gitBin) {
  if (gitBin === null) {
    return { files: [], base: null }
  }

  let cwd

  try {
    cwd = resolveRequestedPathForIpc(repoPath, { purpose: 'Review list' })
  } catch {
    return { files: [], base: null }
  }

  const read = await readGitFor(cwd, gitBin)

  if (!read) {
    return { files: [], base: null }
  }

  const { git } = read

  try {
    if (scope === 'branch' || scope === 'lastTurn') {
      const base = scope === 'branch' ? await branchBase(git) : baseRef

      if (!base) {
        return { files: [], base: null }
      }

      const range = scope === 'branch' ? `${base}...HEAD` : base
      const summary = await git.diffSummary([range])

      const files = summary.files.slice(0, REVIEW_FILE_CAP).map(file => ({
        path: resolveRenamePath(file.file),
        added: 'insertions' in file ? file.insertions : 0,
        removed: 'deletions' in file ? file.deletions : 0,
        status: 'M',
        staged: false
      }))

      // "Last turn" also surfaces files created since the baseline (untracked).
      if (scope === 'lastTurn' && files.length < REVIEW_FILE_CAP) {
        // Keep untracked directories compact. A recursive status can produce
        // hundreds of thousands of rows for browser profiles, generated
        // artifacts, or dependency trees before the response reaches the
        // renderer.
        const status = await git.status(['--untracked-files=normal'])
        const knownPaths = new Set(files.map(file => file.path))

        for (const path of status.not_added) {
          if (files.length >= REVIEW_FILE_CAP) {
            break
          }

          if (!knownPaths.has(path)) {
            files.push({ path, added: 0, removed: 0, status: '?', staged: false })
            knownPaths.add(path)
          }
        }
      }

      files.sort((a, b) => a.path.localeCompare(b.path))
      await fillUntrackedCounts(cwd, files)

      return { files, base }
    }

    // Default: uncommitted (staged + unstaged + untracked), one row per path.
    const [status, staged, unstaged] = await Promise.all([
      // `normal` reports an untracked directory as one row instead of walking
      // every descendant. The result is also capped before per-file stat/read
      // work and before crossing the Electron IPC boundary.
      git.status(['--untracked-files=normal']),
      git.diffSummary(['--cached']),
      git.diffSummary([])
    ])

    const stagedCounts = countsByPath(staged)
    const unstagedCounts = countsByPath(unstaged)

    const files = status.files.slice(0, REVIEW_FILE_CAP).map(file => {
      const filePath = resolveRenamePath(file.path)
      const sc = stagedCounts.get(filePath) || { added: 0, removed: 0 }
      const uc = unstagedCounts.get(filePath) || { added: 0, removed: 0 }

      return {
        path: filePath,
        added: sc.added + uc.added,
        removed: sc.removed + uc.removed,
        status: statusLetter(file),
        staged: isStaged(file)
      }
    })

    files.sort((a, b) => a.path.localeCompare(b.path))
    await fillUntrackedCounts(cwd, files)

    // The pane's bulk actions reach the changes past the cap too, so it says how many there are, and
    // how many are whole new folders (one row each, with a trailing slash).
    const newFolders = status.files.filter(file => file.path.endsWith('/')).length

    return { files, base: null, total: status.files.length, newFolders }
  } catch {
    return { files: [], base: null }
  }
}

async function reviewDiff(repoPath, filePath, scope, baseRef, staged, gitBin) {
  if (gitBin === null) {
    return ''
  }

  let cwd

  try {
    cwd = resolveRequestedPathForIpc(repoPath, { purpose: 'Review diff' })
  } catch {
    return ''
  }

  const read = await readGitFor(cwd, gitBin)

  if (!read) {
    return ''
  }

  const { env, git } = read
  const safe = args => git.diff([...NO_DRIVER_DIFF_FLAGS, ...args]).catch(() => '')

  if (scope === 'branch') {
    const base = await branchBase(git)

    return base ? safe([`${base}...HEAD`, '--', literalPathspec(filePath)]) : ''
  }

  if (scope === 'lastTurn') {
    return baseRef ? safe([baseRef, '--', literalPathspec(filePath)]) : ''
  }

  if (staged) {
    return safe(['--cached', '--', literalPathspec(filePath)])
  }

  const worktree = await safe(['--', literalPathspec(filePath)])

  if (worktree.trim()) {
    return worktree
  }

  // Untracked file: no worktree diff exists, so synthesize an all-add diff via
  // --no-index (exits non-zero by design when files differ, so go around
  // simple-git's reject-on-nonzero with a raw execFile).
  return execGit(gitBin || 'git', readGitArgs(['diff', ...NO_DRIVER_DIFF_FLAGS, '--no-index', '--', '/dev/null', filePath]), {
    cwd,
    env,
    timeoutMs: 30_000
  }).then(
    result => result.stdout,
    () => ''
  )
}

// Working-tree-vs-HEAD diff for ONE file — the "what changed since the last
// commit" view used by the file preview. Unlike reviewDiff this never synthesizes
// a full-add for a clean tracked file (so a pristine file shows no diff); it only
// all-adds a genuinely untracked file.
async function fileDiffVsHead(repoPath, filePath, gitBin) {
  if (gitBin === null) {
    return ''
  }

  let cwd

  try {
    cwd = resolveRequestedPathForIpc(repoPath, { purpose: 'File diff' })
  } catch {
    return ''
  }

  const read = await readGitFor(cwd, gitBin)

  if (!read) {
    return ''
  }

  const { env, git } = read
  const head = await git.diff([...NO_DRIVER_DIFF_FLAGS, 'HEAD', '--', literalPathspec(filePath)]).catch(() => '')

  if (head.trim()) {
    return head
  }

  // No tracked changes vs HEAD. Only synthesize an all-add diff for a file git
  // doesn't know yet; a clean tracked file must return empty.
  const status = await git.raw(['status', '--porcelain', '--', literalPathspec(filePath)]).catch(() => '')

  if (!status.trim().startsWith('??')) {
    return ''
  }

  return execGit(gitBin || 'git', readGitArgs(['diff', ...NO_DRIVER_DIFF_FLAGS, '--no-index', '--', '/dev/null', filePath]), {
    cwd,
    env,
    timeoutMs: 30_000
  }).then(
    result => result.stdout,
    () => ''
  )
}

async function reviewStage(repoPath, filePath, gitBin) {
  const cwd = resolveRequestedPathForIpc(repoPath, { purpose: 'Review stage' })

  await gitFor(cwd, requireGit(gitBin)).raw(filePath ? ['add', '--', literalPathspec(filePath)] : ['add', '-A'])

  return { ok: true }
}

async function reviewUnstage(repoPath, filePath, gitBin) {
  const cwd = resolveRequestedPathForIpc(repoPath, { purpose: 'Review unstage' })

  await gitFor(cwd, requireGit(gitBin)).raw(filePath ? ['reset', '-q', 'HEAD', '--', literalPathspec(filePath)] : ['reset', '-q', 'HEAD'])

  return { ok: true }
}

const GIT_IN_PROGRESS_MARKERS = ['MERGE_HEAD', 'CHERRY_PICK_HEAD', 'REVERT_HEAD', 'rebase-merge', 'rebase-apply', 'sequencer']
const CLEAN_BATCH_MAX_CHARS = 8_000

const topLiteralPathspec = (filePath: string) => `:(top,literal)${filePath}`

function batchPathspecs(pathspecs: string[], maxChars = CLEAN_BATCH_MAX_CHARS): string[][] {
  const batches: string[][] = []
  let current: string[] = []
  let chars = 0

  for (const spec of pathspecs) {
    if (current.length > 0 && chars + spec.length + 1 > maxChars) {
      batches.push(current)
      current = []
      chars = 0
    }

    current.push(spec)
    chars += spec.length + 1
  }

  if (current.length > 0) {
    batches.push(current)
  }

  return batches
}

async function assertNoGitOperationInProgress(cwd: string, git: SimpleGit): Promise<void> {
  for (const marker of GIT_IN_PROGRESS_MARKERS) {
    const raw = (await git.raw(['rev-parse', '--git-path', marker])).trim()

    if (!raw) {
      continue
    }

    const full = path.isAbsolute(raw) ? raw : path.resolve(cwd, raw)

    try {
      await fs.access(full)
      throw new Error('Cannot revert all changes while a git merge, rebase, cherry-pick, or revert is in progress')
    } catch (error) {
      if ((error as NodeJS.ErrnoException)?.code !== 'ENOENT') {
        throw error
      }
    }
  }
}

function parseDiffCachedRenames(raw: string): Array<{ dest: string; src: string }> {
  const records = raw.split('\0')
  const pairs: Array<{ dest: string; src: string }> = []

  for (let i = 0; i < records.length; ) {
    const status = records[i++]

    if (!status) {
      continue
    }

    if (status.startsWith('R') || status.startsWith('C')) {
      const src = records[i++] ?? ''
      const dest = records[i++] ?? ''

      if (status.startsWith('R') && src && dest) {
        pairs.push({ dest, src })
      }
    } else {
      i += 1
    }
  }

  return pairs
}

async function resolveStagedRenameSourcesForRevert(
  git: SimpleGit,
  filePath: null | string,
  stagedBeforeSet: ReadonlySet<string>
): Promise<string[]> {
  // Index-only diff avoids running unrelated working-tree clean filters.
  let raw = ''

  try {
    raw = await git.raw(['diff', '--cached', '--no-relative', '--name-status', '-M', '-z'])
  } catch {
    // Unborn HEAD has no commits to diff against (and therefore no renames from HEAD).
    return []
  }

  return parseDiffCachedRenames(raw)
    .filter(({ dest }) => (filePath ? dest === filePath : stagedBeforeSet.has(dest)))
    .map(({ src }) => src)
}

async function assertRenameSourcesUnobstructed(
  top: string,
  sources: string[],
  selected: ReadonlySet<string>
): Promise<void> {
  for (const src of sources) {
    const parts = src.split('/')

    for (let i = 1; i < parts.length; i += 1) {
      const parent = parts.slice(0, i).join('/')

      if (selected.has(parent)) {
        break // The staged destination itself will be removed.
      }

      try {
        if (!(await fs.lstat(path.join(top, parent))).isDirectory()) {
          throw new Error(`Cannot restore renamed source "${src}": path parent is obstructed`)
        }
      } catch (error) {
        if ((error as NodeJS.ErrnoException)?.code === 'ENOENT') {
          break
        }
        throw error
      }
    }
  }
}

async function entryExistsOnDisk(fullPath: string): Promise<boolean> {
  try {
    await fs.lstat(fullPath)

    return true
  } catch (error) {
    if ((error as NodeJS.ErrnoException)?.code === 'ENOENT') {
      return false
    }

    throw error
  }
}

// `git clean -n` prints `Would remove <path>` per entry; with core.quotePath on, a
// path with a quote, backslash, control or non-ASCII byte comes back C-quoted in ASCII.
function unquoteGitPath(raw: string): string {
  if (!raw.startsWith('"') || !raw.endsWith('"')) {
    return raw
  }

  const escapes: Record<string, number> = { a: 7, b: 8, f: 12, n: 10, r: 13, t: 9, v: 11, '"': 34, '\\': 92 }
  const bytes: number[] = []
  const body = raw.slice(1, -1)

  for (let i = 0; i < body.length; i++) {
    const ch = body[i]

    if (ch !== '\\') {
      bytes.push(...Buffer.from(ch, 'utf8'))
    } else if (/[0-7]{3}/.test(body.slice(i + 1, i + 4))) {
      bytes.push(parseInt(body.slice(i + 1, i + 4), 8))
      i += 3
    } else {
      bytes.push(escapes[body[i + 1]] ?? body.charCodeAt(i + 1))
      i += 1
    }
  }

  return Buffer.from(bytes).toString('utf8')
}

// Move what `git clean -fd` would delete to the OS Trash, so a Discard of new
// files can be undone from Finder/Explorer/Files. Inspired by Claude Cowork
// (desktop v18.57950.1, 2026-12-08: "Changed Discard ... to move new files to
// the Trash instead of deleting them").
//
// Only listed entries are ever touched. A second full clean would rescan the
// tree: trashing an untracked .gitignore exposes the files it hid, and an agent
// may still be writing. An entry the Trash refuses (no trash on this volume,
// permissions) is deleted on the spot, by its literal path. Without a complete
// listing nothing is removed. Nested repositories are never listed by -n.
async function trashUntracked(
  git: SimpleGit,
  gitBin: string,
  cwd: string,
  flags: string[],
  pathspecs: string[],
  trashItem: (target: string) => Promise<void>
): Promise<string[]> {
  const config = [...GIT_CONFIG, 'core.quotePath=true'].flatMap(entry => ['-c', entry])
  // Git translates `Would remove`, so the listing runs in the C locale.
  const options = { cwd, env: { ...simpleGitHostEnv(process.env, gitBin), LC_ALL: 'C' } }
  const listing = await execGit(gitBin, [...config, 'clean', '-n', ...flags, ...pathspecs], options)

  if (listing.code !== 0) {
    throw new Error(`Could not list the new files, so none were removed. ${listing.stderr.trim()}`.trim())
  }

  const trashed: string[] = []

  for (const line of listing.stdout.split('\n')) {
    if (!line.startsWith('Would remove ')) {
      continue
    }

    const rel = unquoteGitPath(line.slice('Would remove '.length)).replace(/\/$/, '')

    try {
      await trashItem(path.join(cwd, rel))
      trashed.push(rel)
    } catch {
      await git.raw(['clean', '-f', ...flags, '--', literalPathspec(rel)])
    }
  }

  return trashed
}

// Discard changes back to the committed state. Destructive — the renderer
// confirms first. Restores tracked files; untracked ones go to the Trash when
// the caller passes one (Electron's shell.trashItem), else are deleted.
async function reviewRevert(repoPath, filePath, gitBin, deps: { trashItem?: (target: string) => Promise<void> } = {}) {
  const cwd = resolveRequestedPathForIpc(repoPath, { purpose: 'Review revert' })
  const bin = requireGit(gitBin)
  const git = gitFor(cwd, bin)

  if (!filePath) {
    await assertNoGitOperationInProgress(cwd, git)
  }

  const target = ['--', filePath ? topLiteralPathspec(filePath) : '.']
  const stagedBefore = (await git.raw(['ls-files', '--full-name', '-z', ...target])).split('\0').filter(Boolean)
  const renameSources = await resolveStagedRenameSourcesForRevert(git, filePath, new Set(stagedBefore))
  const top = renameSources.length > 0 || stagedBefore.length > 0
    ? (await git.raw(['rev-parse', '--show-toplevel'])).replace(/\r?\n$/, '') || cwd
    : cwd

  if (renameSources.length > 0) {
    await assertRenameSourcesUnobstructed(top, renameSources, new Set(stagedBefore))
  }

  // Unstage first: `checkout` cannot restore a staged new file (it is not in
  // HEAD) and `clean` skips whatever the index holds, so reverting one did
  // nothing. A repository without commits just ends with an empty index.
  await git.raw(['reset', '-q', ...target])

  // Only paths the index now holds (i.e. HEAD has) can be restored; a new file
  // is left for `clean` to remove. Every failure rejects so the pane can toast.
  const trackedAfter = (await git.raw(['ls-files', '--full-name', '-z', ...target])).split('\0').filter(Boolean)

  if (trackedAfter.length > 0) {
    await git.raw(['checkout', 'HEAD', ...target])
  }

  const removeNew = async (flags: string[], pathspecs: string[]): Promise<string[]> => {
    if (deps.trashItem) {
      return trashUntracked(git, bin || 'git', cwd, flags, pathspecs, deps.trashItem)
    }

    await git.raw(['clean', '-f', ...flags, ...pathspecs])

    return []
  }

  // After the checkout: restoring an edited .gitignore changes what the clean removes.
  const trashed = await removeNew(['-d'], target)

  // A force-added (`git add -f`) staged new file matches `.gitignore`, so plain
  // `clean -fd` leaves it on disk after reset. Remove only those exact staged
  // additions without touching unrelated ignored files.
  const trackedSet = new Set(trackedAfter)
  const stagedAdditions = stagedBefore.filter(entry => !trackedSet.has(entry))

  // Only pass remaining non-directory files/symlinks to `clean -fdx` so a
  // replacement directory at a previously staged file path never loses ignored
  // children inside it.
  const remainingAdditions: string[] = []

  for (const entry of stagedAdditions) {
    try {
      if (!(await fs.lstat(path.join(top, entry))).isDirectory()) {
        remainingAdditions.push(topLiteralPathspec(entry))
      }
    } catch (error) {
      if (!['ENOENT', 'ENOTDIR'].includes((error as NodeJS.ErrnoException)?.code ?? '')) {
        throw error
      }
    }
  }

  for (const batch of batchPathspecs(remainingAdditions)) {
    trashed.push(...(await removeNew(['-d', '-x'], ['--', ...batch])))
  }

  // Restore the source end of any staged rename pair so reverting the renamed
  // destination never leaves the original staged as deleted. Checking existence
  // AFTER `clean` removed the destination handles case-only renames on both
  // case-insensitive and case-sensitive filesystems, as well as recreated files,
  // hardlinks, and symlinks: any distinct entry still on disk is preserved.
  for (const src of renameSources) {
    const srcSpec = topLiteralPathspec(src)

    await git.raw(['reset', '-q', 'HEAD', '--', srcSpec])

    if (!(await entryExistsOnDisk(path.join(top, src)))) {
      await git.raw(['checkout', 'HEAD', '--', srcSpec])
    }
  }

  return { ok: true, trashed }
}

// Resolve a ref to a commit sha (captures the turn baseline for "Last turn").
async function reviewRevParse(repoPath, ref, gitBin) {
  if (gitBin === null) {
    return null
  }

  let cwd

  try {
    cwd = resolveRequestedPathForIpc(repoPath, { purpose: 'Review rev-parse' })
  } catch {
    return null
  }

  try {
    return (await gitFor(cwd, gitBin).revparse([ref || 'HEAD'])).trim() || null
  } catch {
    return null
  }
}

// Commit the working tree. Mirrors VS Code: if nothing is staged, stage
// everything first ("commit all"), then commit. Optionally push afterward,
// setting upstream on the first push.
async function reviewCommit(repoPath, message, push, gitBin) {
  const cwd = resolveRequestedPathForIpc(repoPath, { purpose: 'Review commit' })
  const git = gitFor(cwd, requireGit(gitBin))
  const status = await git.status()

  if (status.staged.length === 0) {
    await git.raw(['add', '-A'])
  }

  await git.commit(message)

  if (push) {
    const fresh = await git.status()

    if (fresh.tracking) {
      await git.push()
    } else if (fresh.current) {
      await git.raw(['push', '-u', 'origin', fresh.current])
    }
  }

  return { ok: true }
}

// Gather the context the model needs to draft a commit message: the diff of
// what *will* be committed (staged when anything is staged, else everything
// vs HEAD — mirroring reviewCommit's "stage all when nothing staged" rule),
// the names of untracked files (which carry no diff), and recent commit
// subjects for style. Diff is capped so the payload stays bounded. Reads only.
async function reviewCommitContext(repoPath, gitBin) {
  if (gitBin === null) {
    return { diff: '', recent: '' }
  }

  let cwd

  try {
    cwd = resolveRequestedPathForIpc(repoPath, { purpose: 'Review commit context' })
  } catch {
    return { diff: '', recent: '' }
  }

  const read = await readGitFor(cwd, gitBin)

  if (!read) {
    return { diff: '', recent: '' }
  }

  const { git } = read
  const safe = args => git.diff([...NO_DRIVER_DIFF_FLAGS, ...args]).catch(() => '')

  let status

  try {
    status = await git.status()
  } catch {
    return { diff: '', recent: '' }
  }

  // What will land: staged changes if any, otherwise all tracked changes vs HEAD.
  let diff = capText(
    status.staged.length > 0 ? await safe(['--cached']) : await safe(['HEAD']),
    COMMIT_CONTEXT_DIFF_MAX_CHARS,
    'diff truncated for commit-message generation'
  )

  // Untracked files have no diff — list them so new files aren't invisible.
  const untracked = status.not_added || []

  if (untracked.length > 0) {
    const visible = untracked.slice(0, COMMIT_CONTEXT_UNTRACKED_MAX)
    const omitted = untracked.length - visible.length

    const note =
      `\n# New (untracked) files:\n${visible.map(p => `#   ${p}`).join('\n')}\n` +
      (omitted > 0 ? `#   ... ${omitted} more omitted\n` : '')

    diff = diff ? `${diff}${note}` : note
  }

  // log.showSignature would verify each signed commit with the repository's gpg.program.
  const recent = await git.raw(['log', '--no-show-signature', '-n', '10', '--pretty=format:%s']).catch(() => '')

  return { diff: diff || '', recent: String(recent || '').trim() }
}

async function reviewPush(repoPath, gitBin) {
  const cwd = resolveRequestedPathForIpc(repoPath, { purpose: 'Review push' })
  const git = gitFor(cwd, requireGit(gitBin))
  const status = await git.status()

  if (status.tracking) {
    await git.push()
  } else if (status.current) {
    await git.raw(['push', '-u', 'origin', status.current])
  }

  return { ok: true }
}

// gh availability + auth + whether this branch already has a PR. Reads only;
// drives the PR button's enabled/label state. `ghReady` is false when gh is
// missing OR not authenticated — either way the PR action can't run.
async function reviewShipInfo(repoPath, ghBin, gitBin?: string | null) {
  if (gitBin === null) {
    return { ghReady: false, pr: null }
  }

  let cwd

  try {
    cwd = resolveRequestedPathForIpc(repoPath, { purpose: 'Review ship info' })
  } catch {
    return { ghReady: false, pr: null }
  }

  // `auth status` exits 1 when ANY stored account or host is stale; `repo view`
  // then asks whether the login gh uses for THIS repository works.
  const ready =
    (await runGh(['auth', 'status'], cwd, ghBin)).ok || (await runGh(['repo', 'view', '--json', 'url'], cwd, ghBin)).ok

  if (!ready) {
    return { ghReady: false, pr: null }
  }

  const view = await runGh(['pr', 'view', '--json', 'url,state,number'], cwd, ghBin)

  if (!view.ok) {
    // gh exits non-zero when no PR exists for the branch — that's not an error.
    return { ghReady: true, pr: null }
  }

  try {
    const pr = JSON.parse(view.stdout)

    return { ghReady: true, pr: pr && pr.url ? { url: pr.url, state: pr.state, number: pr.number } : null }
  } catch {
    return { ghReady: true, pr: null }
  }
}

// GraphQL asks per branch, so the answer can't be crowded out the way a
// `gh pr list` page can. Aliases let one request carry many branches; 50 keeps
// the document well inside GitHub's node budget.
const PR_QUERY_BRANCH_CHUNK = 50
const PR_QUERY_BRANCH_CAP = 300

const PR_NODE_FIELDS = 'number state isDraft isCrossRepository title url headRefName'

function prQueryFor(owner, name, branches, numbers) {
  const fields = [
    ...branches.map(
      (branch, i) =>
        `b${i}: pullRequests(headRefName: ${JSON.stringify(branch)}, first: 5, ` +
        `orderBy: {field: CREATED_AT, direction: DESC}) ` +
        `{ nodes { ${PR_NODE_FIELDS} } }`
    ),
    // A PR recovered from a transcript is known by number, and asking for it
    // directly also tells us its branch — so it lands in the same by-branch map
    // as everything else.
    ...numbers.map((number, i) => `n${i}: pullRequest(number: ${number}) { ${PR_NODE_FIELDS} }`)
  ].join('\n')

  return `query { repository(owner: ${JSON.stringify(owner)}, name: ${JSON.stringify(name)}) {\n${fields}\n} }`
}

const prPayload = pr => ({
  branch: String(pr.headRefName),
  draft: Boolean(pr.isDraft),
  number: Number(pr.number) || 0,
  state: String(pr.state || '').toLowerCase(),
  title: String(pr.title || ''),
  url: String(pr.url || '')
})

// The PR for each of the given branches, keyed by branch. Asks GitHub about the
// branches we actually have sessions on rather than listing the repo's newest
// PRs and hoping ours are in the page — on a busy repo they are not. One
// GraphQL request per 50 branches; reads only.
async function reviewPrList(repoPath, ghBin, branches, numbers, gitBin?: string | null) {
  if (gitBin === null) {
    return { ghReady: false, prs: [] }
  }

  let cwd

  try {
    cwd = resolveRequestedPathForIpc(repoPath, { purpose: 'Review PR list' })
  } catch {
    return { ghReady: false, prs: [] }
  }

  const wanted = [...new Set((branches || []).filter(Boolean).map(String))].slice(0, PR_QUERY_BRANCH_CAP)
  const byNumber = [...new Set((numbers || []).map(Number).filter(Boolean))].slice(0, PR_QUERY_BRANCH_CAP)

  if (wanted.length === 0 && byNumber.length === 0) {
    return { ghReady: false, prs: [] }
  }

  const repo = await runGh(['repo', 'view', '--json', 'nameWithOwner', '-q', '.nameWithOwner'], cwd, ghBin)
  const [owner, name] = repo.stdout.trim().split('/')

  if (!repo.ok || !owner || !name) {
    // gh missing, unauthenticated, or no GitHub remote — all "nothing to badge".
    return { ghReady: false, prs: [] }
  }

  const prs: Array<ReturnType<typeof prPayload>> = []
  const chunks: Array<[unknown[], unknown[]]> = []

  for (let start = 0; start < wanted.length; start += PR_QUERY_BRANCH_CHUNK) {
    chunks.push([wanted.slice(start, start + PR_QUERY_BRANCH_CHUNK), []])
  }

  for (let start = 0; start < byNumber.length; start += PR_QUERY_BRANCH_CHUNK) {
    chunks.push([[], byNumber.slice(start, start + PR_QUERY_BRANCH_CHUNK)])
  }

  for (const [branchChunk, numberChunk] of chunks) {
    const query = prQueryFor(owner, name, branchChunk, numberChunk)
    const res = await runGh(['api', 'graphql', '-f', `query=${query}`], cwd, ghBin)

    if (!res.ok) {
      continue
    }

    try {
      const repository = JSON.parse(res.stdout)?.data?.repository ?? {}

      for (const key of Object.keys(repository)) {
        // Asked for by number, so it's ours by construction — a fork PR can't
        // be recovered from our own transcript. Asked for by branch, it has to
        // prove it: fork PRs share our branch namespace, and a contributor's
        // `main` is how a session on trunk ends up badged with a stranger's PR.
        const pr = key.startsWith('n')
          ? repository[key]
          : (repository[key]?.nodes ?? []).find(node => node && !node.isCrossRepository)

        if (pr?.headRefName) {
          prs.push(prPayload(pr))
        }
      }
    } catch {
      // A malformed chunk drops its branches; the rest still resolve.
    }
  }

  return { ghReady: true, prs }
}

// Create a PR for the current branch (pushing first so gh has a remote ref),
// letting gh fill title/body from the commits. Returns the new PR url.
async function reviewCreatePr(repoPath, gitBin, ghBin) {
  const cwd = resolveRequestedPathForIpc(repoPath, { purpose: 'Review create PR' })
  const usableGit = requireGit(gitBin)

  await reviewPush(repoPath, usableGit).catch(() => undefined)

  const created = await runGh(['pr', 'create', '--fill'], cwd, ghBin)

  if (!created.ok) {
    // gh's own stderr says why the create failed (e.g. "no commits between
    // main and feature", missing auth, a repo in an uncreatable state). Surface
    // it instead of the generic fallback, which lied whenever gh was fine.
    const reason = created.stderr.trim() || 'is gh installed and authenticated?'

    throw new Error(`gh pr create failed: ${reason}`)
  }

  const url = created.stdout.trim().split('\n').filter(Boolean).pop() || ''

  return { url }
}

// Compact working-tree status for the composer coding rail: branch, ahead/behind,
// per-state change counts, +/- vs HEAD, and a capped changed-file list.
async function repoStatus(repoPath, gitBin) {
  if (gitBin === null) {
    return null
  }

  let cwd

  try {
    cwd = resolveRequestedPathForIpc(repoPath, { purpose: 'Repo status' })
  } catch {
    return null
  }

  // Session cwds can point at a deleted worktree for a moment (or forever in a
  // stale row). simple-git throws at construction time on a missing baseDir, so
  // fail soft and hide the coding rail instead of spamming IPC handler errors.
  try {
    const stat = await fs.stat(cwd)

    if (!stat.isDirectory()) {
      return null
    }
  } catch {
    return null
  }

  let git

  try {
    git = (await readGitFor(cwd, gitBin))?.git
  } catch {
    return null
  }

  if (!git) {
    return null
  }

  let status

  try {
    // The coding rail needs compact change truth, not every generated file.
    // `simple-git` defaults bare `-u` to recursive `all`, which can make a
    // generated workspace consume gigabytes before the 200-row UI cap is
    // applied. `normal` reports each untracked directory as one entry.
    status = await git.status(['--untracked-files=normal'])
  } catch {
    // Not a repo / git unavailable / remote backend.
    return null
  }

  const detached = typeof status.detached === 'boolean' ? status.detached : !status.current

  const files = status.files.map(file => ({
    path: file.path,
    staged: isStaged(file),
    unstaged: Boolean(file.working_dir && file.working_dir !== ' ' && file.working_dir !== '?'),
    untracked: file.index === '?' || file.working_dir === '?',
    conflicted: file.index === 'U' || file.working_dir === 'U'
  }))

  const result = {
    branch: detached ? null : status.current || null,
    defaultBranch: await defaultBranchName(git),
    detached,
    ahead: status.ahead || 0,
    behind: status.behind || 0,
    staged: files.filter(f => f.staged).length,
    unstaged: files.filter(f => f.unstaged).length,
    untracked: status.not_added.length,
    conflicted: status.conflicted.length,
    changed: files.length,
    added: 0,
    removed: 0,
    files: files.slice(0, 200)
  }

  // +/- vs HEAD (staged + unstaged tracked changes). No HEAD yet → leave 0.
  try {
    const summary = await git.diffSummary(['HEAD'])
    result.added = summary.insertions
    result.removed = summary.deletions
  } catch {
    // No commits yet.
  }

  // `git diff HEAD` ignores untracked files, so a turn that only creates new
  // files (the common case — a fresh module) showed +0 in the rail while the
  // review pane counted them. Fold top-level untracked file insertions into
  // `added`; directories reported by the compact `normal` scan intentionally
  // remain at zero rather than recursively walking their contents.
  try {
    const untracked = status.not_added.slice(0, 500)

    for (let i = 0; i < untracked.length; i += UNTRACKED_LINE_COUNT_CONCURRENCY) {
      const batch = await Promise.all(
        untracked.slice(i, i + UNTRACKED_LINE_COUNT_CONCURRENCY).map(path => untrackedInsertions(cwd, path))
      )

      result.added += batch.reduce((sum, n) => sum + n, 0)
    }
  } catch {
    // Best-effort: a probe failure just leaves untracked lines uncounted.
  }

  return result
}

export {
  branchBase,
  fileDiffVsHead,
  gitFor,
  repoStatus,
  resolveRenamePath,
  REVIEW_FILE_CAP,
  reviewCommit,
  reviewCommitContext,
  reviewCreatePr,
  reviewDiff,
  reviewList,
  reviewPrList,
  reviewPush,
  reviewRevert,
  reviewRevParse,
  reviewShipInfo,
  reviewStage,
  reviewUnstage
}
