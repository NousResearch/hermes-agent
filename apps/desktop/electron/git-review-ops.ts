// Git ops backing the coding rail + Codex-style review pane. Built on `simple-git`
// (a maintained wrapper around the system git binary — same git the rest of the
// app shells to, no native build) so we read structured status()/diffSummary()
// results instead of hand-parsing porcelain. Reads degrade to null/empty on a
// non-repo / remote backend; mutations reject so the renderer can toast.

import { execFile } from 'node:child_process'
import fs from 'node:fs/promises'
import path from 'node:path'

import { isGitEnvKey } from '@simple-git/argv-parser'
import { simpleGit } from 'simple-git'

import {
  NO_DRIVER_DIFF_FLAGS,
  READ_GIT_UNSAFE,
  READ_ONLY_GIT_CONFIG,
  REPO_PROGRAM_GIT_CONFIG,
  REPO_PROGRAM_GIT_CONFIG_UNSAFE,
  repoProgramEnv
} from './git-repo-programs'
import { boundStores, type GitRun, pathBatches, repoObjects, reviewStore, snapshotPaths, storeReadEnv } from './git-review-store'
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
function gitFor(cwd, gitBin) {
  return simpleGitFor(cwd, gitBin, GIT_CONFIG)
}

// Git for an automatic read (status, diff, log of whatever project is open), with the repository's
// filter drivers, configured hooks and hooks directory pinned off. Null when the repository's program
// names cannot be discovered: the caller treats that like a folder git cannot read.
async function readGitFor(cwd, gitBin, extra: NodeJS.ProcessEnv = {}) {
  const programs = await repoProgramEnv(cwd, gitBin || 'git', simpleGitHostEnv(process.env, gitBin || 'git'), READ_GIT_CONFIG)

  if (!programs) {
    return null
  }

  const env = { ...programs, ...extra }

  const pinned = Object.keys(env).filter(isGuardedGitEnvKey)

  return { env, git: simpleGitFor(cwd, gitBin, READ_GIT_CONFIG, { env, pinned }) }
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

// Review rows are repository-root-relative: git status and diff print them that
// way from any subfolder. A row is only ever addressed inside that root: absolute,
// drive-qualified, `..` or NUL-bearing names are refused rather than resolved.
function rowPath(filePath: unknown): string {
  const rel = String(filePath ?? '')

  if (
    !rel ||
    rel.includes('\0') ||
    path.posix.isAbsolute(rel) ||
    path.win32.isAbsolute(rel) ||
    rel.split(/[\\/]/).includes('..')
  ) {
    throw new Error('Invalid review path')
  }

  return rel
}

// One row as a root-anchored literal pathspec, so a nested working folder and
// glob or magic characters in the name (`*`, `?`, `[`, a leading `:`) select
// exactly that file.
const rowPathspec = (filePath: unknown) => `:(top,literal)${rowPath(filePath)}`

async function repoTop(git): Promise<null | string> {
  return git.revparse(['--show-toplevel']).then(
    out => String(out).trim() || null,
    () => null
  )
}

// A row's file on disk, only when it really lives under the repository root (a
// symlinked row or parent pointing elsewhere is not read). Null otherwise.
async function rowFile(root: string, relPath: unknown): Promise<null | string> {
  try {
    const [realRoot, real] = await Promise.all([fs.realpath(root), fs.realpath(path.join(root, rowPath(relPath)))])
    const inside = path.relative(realRoot, real)

    return inside && !inside.startsWith('..') && !path.isAbsolute(inside) ? real : null
  } catch {
    return null
  }
}

// Untracked files don't appear in diffSummary(); count insertions from disk so
// the review tree can show +N for new files (matches an all-add diff view).
// Insertions = line count: newline bytes, plus one for a final unterminated
// line. Binary (NUL byte) → 0, mirroring git numstat's "-". `root` is the
// repository top: row paths are relative to it, not to the working folder.
async function untrackedInsertions(root, relPath) {
  try {
    const fullPath = await rowFile(root, relPath)

    if (!fullPath) {
      return 0
    }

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

async function fillUntrackedCounts(git, files) {
  const pending = files.filter(file => file.status === '?' && file.added === 0 && file.removed === 0)
  const root = pending.length > 0 ? await repoTop(git) : null

  if (!root) {
    return
  }

  for (let i = 0; i < pending.length; i += UNTRACKED_LINE_COUNT_CONCURRENCY) {
    await Promise.all(
      pending.slice(i, i + UNTRACKED_LINE_COUNT_CONCURRENCY).map(async file => {
        file.added = await untrackedInsertions(root, file.path)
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

  // A pinned range is validated before the read: a malformed one throws rather
  // than silently listing some other comparison.
  const ends = scope === 'range' ? rangeEnds(baseRef) : null
  const read = await readGitFor(cwd, gitBin)

  // A pinned range answers missing or throws a retryable failure; never an empty list.
  if (ends) {
    return rangeList(await rangeReadGit(cwd, gitBin, read), ends)
  }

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
      await fillUntrackedCounts(git, files)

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
    await fillUntrackedCounts(git, files)

    return { files, base: null }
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

  if (scope === 'range') {
    const ends = rangeEnds(baseRef)
    const ranged = await rangeReadGit(cwd, gitBin, read)

    // Both trees can survive a pruned snapshot blob: a failed read is the range being gone once
    // git confirms it, never an empty diff.
    return rangeGit(ranged, ends, ['diff', ...NO_DRIVER_DIFF_FLAGS, ...ends, '--', rowPathspec(filePath)])
  }

  if (!read) {
    return ''
  }

  const { env, git } = read
  // `filePath` is a review row: repository-root-relative whatever folder is open.
  const spec = rowPathspec(filePath)
  const safe = args => git.diff([...NO_DRIVER_DIFF_FLAGS, ...args]).catch(() => '')

  if (scope === 'branch') {
    const base = await branchBase(git)

    return base ? safe([`${base}...HEAD`, '--', spec]) : ''
  }

  if (scope === 'lastTurn') {
    return baseRef ? safe([baseRef, '--', spec]) : ''
  }

  if (staged) {
    return safe(['--cached', '--', spec])
  }

  const worktree = await safe(['--', spec])

  if (worktree.trim()) {
    return worktree
  }

  // Untracked file: no worktree diff exists, so synthesize an all-add diff via
  // --no-index (exits non-zero by design when files differ, so go around
  // simple-git's reject-on-nonzero with a raw execFile). It reads the file from
  // disk, so only one that really lives under the repository root.
  const root = await repoTop(git)
  const file = root ? await rowFile(root, filePath) : null

  if (!root || !file) {
    return ''
  }

  return execGit(
    gitBin || 'git',
    readGitArgs(['diff', ...NO_DRIVER_DIFF_FLAGS, '--no-index', '--', '/dev/null', rowPath(filePath)]),
    {
      cwd: root,
      env,
      timeoutMs: 30_000
    }
  ).then(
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
  const head = await git.diff([...NO_DRIVER_DIFF_FLAGS, 'HEAD', '--', filePath]).catch(() => '')

  if (head.trim()) {
    return head
  }

  // No tracked changes vs HEAD. Only synthesize an all-add diff for a file git
  // doesn't know yet; a clean tracked file must return empty.
  const status = await git.raw(['status', '--porcelain', '--', filePath]).catch(() => '')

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

  await gitFor(cwd, requireGit(gitBin)).raw(filePath ? ['add', '--', filePath] : ['add', '-A'])

  return { ok: true }
}

async function reviewUnstage(repoPath, filePath, gitBin) {
  const cwd = resolveRequestedPathForIpc(repoPath, { purpose: 'Review unstage' })

  await gitFor(cwd, requireGit(gitBin)).raw(filePath ? ['reset', '-q', 'HEAD', '--', filePath] : ['reset', '-q', 'HEAD'])

  return { ok: true }
}

// Discard changes back to the committed state. Destructive — the renderer
// confirms first. Restores tracked files and removes untracked ones.
async function reviewRevert(repoPath, filePath, gitBin) {
  const cwd = resolveRequestedPathForIpc(repoPath, { purpose: 'Review revert' })
  const git = gitFor(cwd, requireGit(gitBin))

  if (filePath) {
    await git.raw(['checkout', 'HEAD', '--', filePath]).catch(() => undefined)
    await git.raw(['clean', '-fd', '--', filePath]).catch(() => undefined)
  } else {
    await git.raw(['checkout', 'HEAD', '--', '.']).catch(() => undefined)
    await git.raw(['clean', '-fd']).catch(() => undefined)
  }

  return { ok: true }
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

// ── Pinned ranges (a past turn, a chosen base) ──────────────────────────────

// A full object id (SHA-1 or SHA-256). A range names both ends by id, so a moved
// branch or a later commit can never change what a pinned comparison shows.
const OBJECT_ID = /^[0-9a-f]{40}(?:[0-9a-f]{24})?$/
const TARGET_MODES = new Set(['commit', 'mergeBase'])
let snapshotSeq = 0

/** `<id>..<id>` or `<id>..HEAD` → [base, head]; anything else throws, never guessed. */
function rangeEnds(spec: unknown): [string, string] {
  const [base = '', head = '', ...rest] = String(spec ?? '').split('..')

  if (rest.length > 0 || !OBJECT_ID.test(base) || !(head === 'HEAD' || OBJECT_ID.test(head))) {
    throw new Error('Invalid review range')
  }

  return [base, head]
}

type RangeRead = {
  cwd: string
  env: NodeJS.ProcessEnv
  git: ReturnType<typeof simpleGitFor>
  gitBin: string
  store: null | string
}

const RANGE_UNAVAILABLE = 'Review range unavailable: missing'
// A read that failed while every object is (or may be) still here: retryable, never "gone".
const RANGE_FAILED = 'Review range read failed'

// A pinned range reads its snapshot trees through the repository's private store (as an
// alternate: never written). No store → the plain read, where a snapshot id then reads as missing.
// Git that could not say where its objects live, or whose program names could not be discovered
// (`read` null), is a failed read (throws), never "no store" or an empty range: a read without the
// store would have git itself confirm a snapshot it merely could not see.
async function rangeReadGit(
  cwd: string,
  gitBin,
  read: null | { env: NodeJS.ProcessEnv; git: ReturnType<typeof simpleGitFor> }
): Promise<RangeRead> {
  if (!read) {
    throw new Error(RANGE_FAILED)
  }

  let located = false

  const run: GitRun = async (args, at) => {
    const result = await execGit(gitBin || 'git', readGitArgs(args), { cwd: at, env: read.env, timeoutMs: 30_000 })
    located = result.code === 0

    return result
  }

  const extra = await storeReadEnv(run, cwd).catch(() => null)

  if (!extra || !located) {
    throw new Error(RANGE_FAILED)
  }

  const store = extra.GIT_ALTERNATE_OBJECT_DIRECTORIES ?? null
  const ranged = store ? await readGitFor(cwd, gitBin, extra) : read

  if (!ranged) {
    throw new Error(RANGE_FAILED)
  }

  return { ...ranged, cwd, gitBin: gitBin || 'git', store }
}

/** `present`, `gone` or `unknown`. `gone` only when git itself answered that an object of the
 *  range is absent: a quiet `rev-parse --verify` exit 1 for an end's tree, or (`blobs`) a `?`
 *  line from `rev-list --missing=print` for an object the diff reads. That is every object the
 *  two trees do not share AND every blob at a changed path: a rename keeps one blob under two
 *  paths, shared by both trees yet read by the diff. A timeout, a spawn failure or any other git
 *  error is `unknown`. */
async function rangeState(
  read: Pick<RangeRead, 'cwd' | 'env' | 'gitBin'>,
  [base, head]: [string, string],
  blobs: boolean
): Promise<'gone' | 'present' | 'unknown'> {
  const run = (args: string[]) =>
    execGit(read.gitBin, readGitArgs(args), { cwd: read.cwd, env: read.env, timeoutMs: 30_000, maxOutputBytes: 32 * 1024 * 1024 }).catch(
      () => null
    )

  const trees: string[] = []

  for (const id of [base, head]) {
    const result = await run(['rev-parse', '--verify', '--quiet', `${id}^{tree}`])

    if (result?.code === 1 && !result.stdout.trim() && !result.stderr.trim()) {
      return 'gone'
    }

    const tree = result?.stdout.trim() ?? ''

    if (result?.code !== 0 || !OBJECT_ID.test(tree)) {
      return 'unknown'
    }

    trees.push(tree)
  }

  if (blobs) {
    for (const [added, other] of [
      [trees[1], trees[0]],
      [trees[0], trees[1]]
    ]) {
      const result = await run(['rev-list', '--objects', '--missing=print', added, '--not', other])

      if (result?.code !== 0) {
        return 'unknown'
      }

      if (result.stdout.split('\n').some(line => line.startsWith('?'))) {
        return 'gone'
      }
    }

    return changedBlobsState(run, trees as [string, string])
  }

  return 'present'
}

const GITLINK_MODE = '160000'
const ZERO_ID = /^0+$/

/** Whether a blob at a changed path (either side, renames included) is missing. `diff-tree` names
 *  the changed entries without reading a blob; one walk of the base tree then reports each missing
 *  object, and every changed blob not in the symmetric difference is in both trees. */
async function changedBlobsState(
  run: (args: string[]) => Promise<null | { code: null | number; stdout: string }>,
  [base, head]: [string, string]
): Promise<'gone' | 'present' | 'unknown'> {
  const changed = await run(['diff-tree', '-r', '-z', '--raw', '--no-renames', base, head])

  if (changed?.code !== 0) {
    return 'unknown'
  }

  const blobs = new Set<string>()

  for (const record of changed.stdout.split('\0')) {
    const [oldMode, newMode, oldId, newId] = record.startsWith(':') ? record.slice(1).split(' ') : []

    for (const [mode, id] of [
      [oldMode, oldId],
      [newMode, newId]
    ]) {
      if (mode && mode !== GITLINK_MODE && OBJECT_ID.test(id ?? '') && !ZERO_ID.test(id)) {
        blobs.add(id)
      }
    }
  }

  if (blobs.size === 0) {
    return 'present'
  }

  const walked = await run(['rev-list', '--objects', '--missing=print', base])

  if (walked?.code !== 0) {
    return 'unknown'
  }

  const missing = walked.stdout.split('\n').filter(line => line.startsWith('?'))

  return missing.some(line => blobs.has(line.slice(1).trim())) ? 'gone' : 'present'
}

/** stdout of a pinned range read. A failure (exit code checked here: simple-git resolves a
 *  signal-killed git as empty output) rejects as missing once git confirms an object of the range
 *  gone, else as a retryable failure; never an empty comparison. */
async function rangeGit(read: RangeRead, ends: [string, string], args: string[]): Promise<string> {
  const result = await execGit(read.gitBin, readGitArgs(args), { cwd: read.cwd, env: read.env, timeoutMs: 30_000 }).catch(
    () => null
  )

  if (result?.code === 0) {
    return result.stdout
  }

  throw new Error((await rangeState(read, ends, true)) === 'gone' ? RANGE_UNAVAILABLE : RANGE_FAILED)
}

async function rangeList(read: RangeRead, ends: [string, string]) {
  const missing = { files: [], base: null, unavailable: 'missing' as const }
  const state = await rangeState(read, ends, false)

  if (state === 'gone') {
    return missing
  }

  if (state === 'unknown') {
    throw new Error(RANGE_FAILED)
  }

  // Both trees present yet a blob pruned (a snapshot's staged draft): the read fails, and once git
  // confirms the blob gone that is the range being gone, not a turn that changed nothing.
  let numstat: string

  try {
    numstat = await rangeGit(read, ends, ['diff', ...NO_DRIVER_DIFF_FLAGS, '--numstat', ...ends, '--'])
  } catch (error) {
    if (String(error).includes(RANGE_UNAVAILABLE)) {
      return missing
    }

    throw error
  }

  const files = numstat
    .split('\n')
    .map(line => line.split('\t'))
    .filter(parts => parts.length >= 3)
    .slice(0, REVIEW_FILE_CAP)
    .map(([added, removed, ...name]) => ({
      path: resolveRenamePath(name.join('\t')),
      added: added === '-' ? 0 : Number(added) || 0,
      removed: removed === '-' ? 0 : Number(removed) || 0,
      status: 'M',
      staged: false
    }))

  files.sort((a, b) => a.path.localeCompare(b.path))
  await fillUntrackedCounts(read.git, files)

  return { files, base: ends[0] }
}

// Where an agent on this machine can read a pinned range, asked for only when the user clicks
// "Ask the agent to review". Ends the repository already holds (real commits) need nothing extra:
// `objects` stays null. A snapshot tree lives only in the private store, so its objects directory
// is named for a read-only alternate; never the contents. Absent everywhere → unavailable; a probe
// git could not answer throws instead.
async function reviewRangeAccess(
  repoPath,
  spec,
  gitBin
): Promise<{ base: string; head: string; objects: null | string } | { unavailable: 'missing' }> {
  const ends = rangeEnds(spec)
  const [base, head] = ends
  const cwd = resolveRequestedPathForIpc(repoPath, { purpose: 'Review access' })
  const read = await readGitFor(cwd, requireGit(gitBin))

  if (!read) {
    throw new Error(RANGE_FAILED)
  }

  const plain = await rangeState({ cwd, env: read.env, gitBin: gitBin || 'git' }, ends, false)

  if (plain === 'present') {
    return { base, head, objects: null }
  }

  const ranged = await rangeReadGit(cwd, gitBin, read)

  if (plain === 'unknown') {
    throw new Error(RANGE_FAILED)
  }

  if (!ranged.store) {
    return { unavailable: 'missing' }
  }

  const state = await rangeState(ranged, ends, false)

  if (state === 'unknown') {
    throw new Error(RANGE_FAILED)
  }

  return state === 'gone' ? { unavailable: 'missing' } : { base, head, objects: ranged.store }
}

// Name the working tree as it is now (tracked + untracked, .gitignore honoured)
// without touching the user's index, refs, files or object store: a private
// index copy stages the changed paths into this repository's private store
// (git-review-store.ts) and `write-tree` returns the tree id. Runs at turn edges
// (not on a user action), so it takes the automatic-read env: the repository's
// filters and hooks stay off, which is why filter-managed files are never restaged.
async function reviewSnapshot(repoPath, gitBin): Promise<null | { head: null | string; tree: string }> {
  if (gitBin === null) {
    return null
  }

  let cwd

  try {
    cwd = resolveRequestedPathForIpc(repoPath, { purpose: 'Review snapshot' })
  } catch {
    return null
  }

  const read = await readGitFor(cwd, gitBin)

  if (!read) {
    return null
  }

  const bin = gitBin || 'git'

  const run: GitRun = (args, at, extra = {}) =>
    execGit(bin, readGitArgs(args), { cwd: at, env: { ...read.env, ...extra }, timeoutMs: 30_000 })

  try {
    const root = (await run(['rev-parse', '--show-toplevel'], cwd)).stdout.trim()

    const index = root
      ? (await run(['rev-parse', '--path-format=absolute', '--git-path', 'index'], root)).stdout.trim()
      : ''

    const objects = index ? await repoObjects(run, root) : null
    const paths = objects ? await snapshotPaths(run, root) : null
    const store = objects && paths ? await reviewStore(objects, true) : null

    if (!objects || !paths || !store) {
      return null
    }

    const tag = `${process.pid}-${(snapshotSeq += 1)}`
    const scratch = path.join(store, `index-${tag}`)
    let snapshot: null | { head: null | string; tree: string } = null
    let retained = false

    const env = {
      GIT_ALTERNATE_OBJECT_DIRECTORIES: objects,
      GIT_INDEX_FILE: scratch,
      GIT_OBJECT_DIRECTORY: path.join(store, 'objects')
    }

    // A split or untracked-cache index would write its side files into the real git dir.
    const pins = ['-c', 'core.splitIndex=false', '-c', 'core.untrackedCache=false']

    try {
      await fs.copyFile(index, scratch).catch(error => {
        // An unborn repository has no index yet; the private one starts empty.
        if (error?.code !== 'ENOENT') {
          throw error
        }
      })

      // update-index takes exact file names, never recursive directory pathspecs.
      for (const batch of pathBatches(paths)) {
        const added = await run([...pins, 'update-index', '--add', '--remove', '--', ...batch], root, env)

        if (added.code !== 0) {
          return null
        }
      }

      const written = await run([...pins, 'write-tree'], root, env)
      const tree = written.stdout.trim()

      if (written.code !== 0 || !OBJECT_ID.test(tree)) {
        return null
      }

      const head = await run(['rev-parse', '--verify', '--quiet', 'HEAD'], root)

      snapshot = { head: OBJECT_ID.test(head.stdout.trim()) ? head.stdout.trim() : null, tree }
    } finally {
      await fs.rm(scratch, { force: true }).catch(() => undefined)

      retained = await boundStores(store)
    }

    return retained ? snapshot : null
  } catch {
    return null
  }
}

// Resolve a user-chosen comparison target to an immutable commit id: 'mergeBase'
// is the merge base of HEAD and the ref (a release branch's real fork point),
// 'commit' is the ref itself. A refusal is data the pane words in the user's
// language; there is never a fallback to another base.
async function reviewResolveTarget(repoPath, ref, mode, gitBin) {
  const name = String(ref ?? '').trim()

  if (!TARGET_MODES.has(mode) || !name || name.startsWith('-')) {
    return { error: 'invalid' as const }
  }

  const cwd = resolveRequestedPathForIpc(repoPath, { purpose: 'Review target' })
  const read = await readGitFor(cwd, requireGit(gitBin))

  if (!read) {
    return { error: 'unknown' as const }
  }

  const line = (args: string[]) =>
    read.git.raw(args).then(
      out => String(out).trim(),
      () => ''
    )

  const target = await line(['rev-parse', '--verify', '--quiet', '--end-of-options', `${name}^{commit}`])

  if (!target) {
    return { error: 'unknown' as const }
  }

  // One HEAD read names the tip AND feeds the merge base, so the pinned range's two ends belong
  // to the same instant even if HEAD moves while this runs.
  const head = await line(['rev-parse', '--verify', '--quiet', 'HEAD^{commit}'])
  const sha = mode === 'commit' ? target : head && (await line(['merge-base', head, target]))

  return sha && head ? { head, mode, ref: name, sha, target } : { error: 'unrelated' as const }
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

  const auth = await runGh(['auth', 'status'], cwd, ghBin)

  if (!auth.ok) {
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

  const top = await repoTop(git)

  // `git diff HEAD` ignores untracked files, so a turn that only creates new
  // files (the common case — a fresh module) showed +0 in the rail while the
  // review pane counted them. Fold top-level untracked file insertions into
  // `added`; directories reported by the compact `normal` scan intentionally
  // remain at zero rather than recursively walking their contents.
  try {
    const untracked = top ? status.not_added.slice(0, 500) : []

    for (let i = 0; i < untracked.length; i += UNTRACKED_LINE_COUNT_CONCURRENCY) {
      const batch = await Promise.all(
        untracked.slice(i, i + UNTRACKED_LINE_COUNT_CONCURRENCY).map(path => untrackedInsertions(top, path))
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
  reviewRangeAccess,
  reviewResolveTarget,
  reviewRevert,
  reviewRevParse,
  reviewShipInfo,
  reviewSnapshot,
  reviewStage,
  reviewUnstage
}
