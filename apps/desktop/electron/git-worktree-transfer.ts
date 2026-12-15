// Move a branch and its uncommitted work between two checkouts of one repo
// (a linked worktree and the main checkout), and seed a new worktree from a
// chosen subset of local edits. Both are built on one primitive: a snapshot
// tree written through a TEMPORARY index, so the source index and files are
// never touched while the snapshot is taken.
//
// A hand-off is a ladder of steps, each with its undo. Any failure unwinds the
// completed steps in reverse, and the snapshot is first saved under
// `refs/hermes/handoff/<branch>/<stamp>` so the work survives even an unwind
// that itself fails. Ignored files (build output, `.env`) never move.

import fs from 'node:fs'
import path from 'node:path'

import { resolveRequestedPathForIpc } from './hardening'
import { execGit } from './no-console-git'

const HANDOFF_REF_ROOT = 'refs/hermes/handoff'
const IDENTITY = ['-c', 'user.email=hermes@localhost', '-c', 'user.name=Hermes']
const IN_PROGRESS_MARKERS = [
  'MERGE_HEAD',
  'CHERRY_PICK_HEAD',
  'REVERT_HEAD',
  'BISECT_LOG',
  'rebase-merge',
  'rebase-apply'
]
const PATCH_FLAGS = ['--binary', '--full-index', '--no-renames', '--no-ext-diff', '--no-textconv', '--no-color']
const PREFIXES = ['--src-prefix=a/', '--dst-prefix=b/']

type GitEnv = NodeJS.ProcessEnv | undefined

export type TransferBlocker =
  | { code: 'same-checkout' | 'different-repo' | 'no-commit' }
  | { code: 'operation-in-progress' | 'locked'; side: 'destination' | 'source'; detail: string }
  | { code: 'destination-dirty'; overlapping: string[]; paths: string[] }

export interface TransferChange {
  path: string
  staged: boolean
  status: 'added' | 'deleted' | 'modified' | 'untracked'
}

export interface CheckoutSide {
  branch: null | string
  head: string
  isMain: boolean
  root: string
}

export interface HandoffPreview {
  ahead: number
  blockers: TransferBlocker[]
  changes: TransferChange[]
  from: CheckoutSide
  to: CheckoutSide
}

export interface HandoffResult {
  branch: null | string
  moved: number
  recoveryRef: string
  to: string
}

export interface HandoffTargets {
  back: null | { branch: string; path: string }
  branch: null | string
  isMain: boolean
  mainRoot: string
  root: string
}

interface Facts extends CheckoutSide {
  commonDir: string
  gitDir: string
}

interface HandoffRecord {
  branch: null | string
  destPrevious: null | string
  from: string
  to: string
}

class GitError extends Error {
  stderr: string

  constructor(stderr: string, code: null | number) {
    super(stderr.trim() || `git exited ${code}`)
    this.stderr = stderr
  }
}

/** A refused or unwound transfer: `code` keys the renderer's copy, `recoveryRef` names the saved work. */
export class TransferError extends Error {
  code: 'blocked' | 'seed-conflict' | 'unwound' | 'unwind-failed'
  preview?: HandoffPreview
  recoveryRef?: string

  constructor(code: TransferError['code'], message: string, extra: Partial<TransferError> = {}) {
    super(message)
    this.code = code
    Object.assign(this, extra)
  }
}

async function git(gitBin: string, args: string[], cwd: string, env?: GitEnv): Promise<string> {
  const result = await execGit(gitBin, args, { cwd, env, timeoutMs: 60_000 })

  if (result.code !== 0) {
    throw new GitError(result.stderr, result.code)
  }

  return result.stdout
}

async function gitOk(gitBin: string, args: string[], cwd: string): Promise<boolean> {
  return git(gitBin, args, cwd).then(
    () => true,
    () => false
  )
}

const nulList = (out: string) => out.split('\0').filter(Boolean)

async function checkoutFacts(gitBin: string, cwd: string): Promise<Facts> {
  const [root, gitDir, commonDir] = (
    await git(gitBin, ['rev-parse', '--show-toplevel', '--absolute-git-dir', '--git-common-dir'], cwd)
  )
    .split('\n')
    .map(line => line.trim())

  const head = (await git(gitBin, ['rev-parse', '--verify', '--quiet', 'HEAD'], root).catch(() => '')).trim()
  const branch = (await git(gitBin, ['symbolic-ref', '--quiet', '--short', 'HEAD'], root).catch(() => '')).trim()

  return {
    branch: branch || null,
    commonDir: path.resolve(root, commonDir),
    gitDir,
    head,
    isMain: path.resolve(gitDir) === path.resolve(root, commonDir),
    root
  }
}

function inProgressOperation(gitDir: string): null | string {
  return IN_PROGRESS_MARKERS.find(marker => fs.existsSync(path.join(gitDir, marker))) ?? null
}

// Untracked, non-ignored FILES. An entry ending in "/" is a nested repository
// (a linked worktree under `.worktrees/`): never part of anyone's work.
async function untrackedFiles(gitBin: string, root: string): Promise<string[]> {
  const out = await git(gitBin, ['ls-files', '-z', '--others', '--exclude-standard'], root)

  return nulList(out).filter(entry => !entry.endsWith('/'))
}

const STATUS_BY_CODE: Record<string, TransferChange['status']> = { A: 'added', D: 'deleted' }

// The changed paths of a checkout, read-only: tracked changes from porcelain
// status (X = staged, Y = unstaged) plus untracked files.
async function workingChanges(gitBin: string, root: string): Promise<TransferChange[]> {
  const out = await git(gitBin, ['status', '--porcelain=v1', '-z', '--no-renames', '--untracked-files=no'], root)
  const changes: TransferChange[] = nulList(out).map(entry => {
    const [x, y] = [entry[0], entry[1]]
    const code = x !== ' ' ? x : y

    return { path: entry.slice(3), staged: x !== ' ', status: STATUS_BY_CODE[code] ?? 'modified' }
  })

  for (const file of await untrackedFiles(gitBin, root)) {
    changes.push({ path: file, staged: false, status: 'untracked' })
  }

  return changes
}

function sideBlockers(facts: Facts, side: 'destination' | 'source'): TransferBlocker[] {
  const blockers: TransferBlocker[] = []
  const operation = inProgressOperation(facts.gitDir)

  if (operation) {
    blockers.push({ code: 'operation-in-progress', detail: operation, side })
  }

  if (fs.existsSync(path.join(facts.gitDir, 'index.lock'))) {
    blockers.push({ code: 'locked', detail: path.join(facts.gitDir, 'index.lock'), side })
  }

  return blockers
}

function repoBlockers(from: Facts, to: Facts): TransferBlocker[] {
  if (path.resolve(from.root) === path.resolve(to.root)) {
    return [{ code: 'same-checkout' }]
  }

  if (path.resolve(from.commonDir) !== path.resolve(to.commonDir)) {
    return [{ code: 'different-repo' }]
  }

  return from.head ? [] : [{ code: 'no-commit' }]
}

const side = ({ branch, head, isMain, root }: Facts): CheckoutSide => ({ branch, head, isMain, root })

async function inspect(gitBin: string, fromPath: string, toPath: string) {
  const from = await checkoutFacts(gitBin, resolveRequestedPathForIpc(fromPath, { purpose: 'Hand-off source' }))
  const to = await checkoutFacts(gitBin, resolveRequestedPathForIpc(toPath, { purpose: 'Hand-off destination' }))
  const blockers = repoBlockers(from, to)

  if (blockers.length) {
    return { blockers, changes: [] as TransferChange[], from, to, ahead: 0 }
  }

  const [changes, destChanges] = await Promise.all([workingChanges(gitBin, from.root), workingChanges(gitBin, to.root)])
  blockers.push(...sideBlockers(from, 'source'), ...sideBlockers(to, 'destination'))

  // The destination must be clean: its own work would otherwise ride along on
  // a later move back. Overlapping paths are named so the copy can say which.
  if (destChanges.length) {
    const moving = new Set(changes.map(change => change.path))
    const paths = destChanges.map(change => change.path)
    blockers.push({ code: 'destination-dirty', overlapping: paths.filter(p => moving.has(p)), paths })
  }

  const ahead = to.head
    ? Number((await git(gitBin, ['rev-list', '--count', `${to.head}..${from.head}`], from.root)).trim()) || 0
    : 0

  return { ahead, blockers, changes, from, to }
}

/** What a hand-off from `fromPath` to `toPath` would move, and what refuses it. Read-only. */
export async function previewHandoff(fromPath: string, toPath: string, gitBin: null | string): Promise<HandoffPreview> {
  if (!gitBin) {
    throw new Error('git is not available')
  }

  const { ahead, blockers, changes, from, to } = await inspect(gitBin, fromPath, toPath)

  return { ahead, blockers, changes, from: side(from), to: side(to) }
}

// ── snapshot ─────────────────────────────────────────────────────────────────

async function writePathspecFile(file: string, paths: string[]): Promise<void> {
  await fs.promises.writeFile(file, paths.map(p => `${p}\0`).join(''))
}

/**
 * A tree of the checkout's files, written through a temporary index so the
 * real index and files stay untouched. `paths` undefined = every tracked
 * change plus untracked files, starting from the real index (staged-only new
 * files included); otherwise only `paths`, starting from HEAD. `git add`
 * refuses ignored paths, so an ignored file can never enter a snapshot.
 */
async function snapshotTree(gitBin: string, facts: Facts, paths?: string[]): Promise<string> {
  const stamp = `${process.pid}-${Date.now().toString(36)}`
  const index = path.join(facts.gitDir, `hermes-transfer-${stamp}.index`)
  const spec = path.join(facts.gitDir, `hermes-transfer-${stamp}.paths`)
  const env = { ...process.env, GIT_INDEX_FILE: index }

  try {
    const realIndex = path.join(facts.gitDir, 'index')

    if (!paths && fs.existsSync(realIndex)) {
      await fs.promises.copyFile(realIndex, index)
    } else {
      await git(gitBin, ['read-tree', 'HEAD'], facts.root, env)
    }

    const add = paths ?? (await untrackedFiles(gitBin, facts.root))

    if (!paths) {
      await git(gitBin, ['add', '-u'], facts.root, env)
    }

    if (add.length) {
      await writePathspecFile(spec, add)
      await git(gitBin, ['add', '-A', `--pathspec-from-file=${spec}`, '--pathspec-file-nul'], facts.root, env)
    }

    return (await git(gitBin, ['write-tree'], facts.root, env)).trim()
  } finally {
    await fs.promises.rm(index, { force: true })
    await fs.promises.rm(spec, { force: true })
  }
}

async function writePatch(gitBin: string, facts: Facts, from: string, to: string, name: string): Promise<string> {
  const file = path.join(facts.gitDir, `hermes-transfer-${name}.patch`)
  await git(gitBin, ['diff', ...PATCH_FLAGS, ...PREFIXES, `--output=${file}`, from, to, '--'], facts.root)

  return file
}

const patchIsEmpty = (file: string) => fs.statSync(file).size === 0

function refSlug(branch: null | string, head: string): string {
  return branch ? branch.replace(/[^\w.-]+/g, '--') : `detached-${head.slice(0, 12)}`
}

async function saveRecord(gitBin: string, facts: Facts, tree: string, indexTree: string, record: HandoffRecord) {
  const indexCommit = (
    await git(
      gitBin,
      [...IDENTITY, 'commit-tree', indexTree, '-p', facts.head, '-m', 'Hermes hand-off index'],
      facts.root
    )
  ).trim()

  const message = `Hermes hand-off snapshot\n\n${JSON.stringify(record)}`
  const commit = (
    await git(
      gitBin,
      [...IDENTITY, 'commit-tree', tree, '-p', facts.head, '-p', indexCommit, '-m', message],
      facts.root
    )
  ).trim()

  const ref = `${HANDOFF_REF_ROOT}/${refSlug(record.branch, facts.head)}/${Date.now().toString(36)}`
  await git(gitBin, ['update-ref', ref, commit], facts.root)

  return ref
}

async function latestRecord(gitBin: string, cwd: string, branch: string): Promise<HandoffRecord | null> {
  const prefix = `${HANDOFF_REF_ROOT}/${refSlug(branch, '')}/`
  const ref = (
    await git(gitBin, ['for-each-ref', '--sort=-refname', '--count=1', '--format=%(refname)', prefix], cwd).catch(
      () => ''
    )
  ).trim()

  if (!ref) {
    return null
  }

  const body = await git(gitBin, ['log', '-1', '--format=%b', ref], cwd).catch(() => '')

  try {
    return JSON.parse(body.trim()) as HandoffRecord
  } catch {
    return null
  }
}

// ── the hand-off ladder ──────────────────────────────────────────────────────

interface Step {
  name: string
  run: () => Promise<unknown>
  undo: () => Promise<unknown>
}

async function removeFiles(root: string, files: string[]): Promise<void> {
  await Promise.all(files.map(file => fs.promises.rm(path.join(root, file), { force: true })))
}

async function branchIsFree(gitBin: string, cwd: string, branch: string): Promise<boolean> {
  if (!(await gitOk(gitBin, ['show-ref', '--verify', '--quiet', `refs/heads/${branch}`], cwd))) {
    return false
  }

  const list = await git(gitBin, ['worktree', 'list', '--porcelain'], cwd)

  return !list.split('\n').includes(`branch refs/heads/${branch}`)
}

// Where the source goes once its branch leaves: a linked worktree detaches;
// the main checkout returns to the branch it had before the work arrived
// (recorded on the way in), else to its default branch, else detaches.
async function releaseTarget(gitBin: string, from: Facts): Promise<string[]> {
  if (!from.isMain || !from.branch) {
    return ['switch', '--detach', from.head]
  }

  const record = await latestRecord(gitBin, from.root, from.branch)
  const remoteDefault = (
    await git(gitBin, ['symbolic-ref', '--quiet', '--short', 'refs/remotes/origin/HEAD'], from.root).catch(() => '')
  )
    .trim()
    .replace(/^origin\//, '')

  for (const candidate of [record?.destPrevious, remoteDefault, 'main', 'master']) {
    if (candidate && candidate !== from.branch && (await branchIsFree(gitBin, from.root, candidate))) {
      return ['switch', candidate]
    }
  }

  return ['switch', '--detach', from.head]
}

const takeArgs = (facts: CheckoutSide) => (facts.branch ? ['switch', facts.branch] : ['switch', '--detach', facts.head])

async function applyPatches(gitBin: string, root: string, indexPatch: string, restPatch: string) {
  if (!patchIsEmpty(indexPatch)) {
    await git(gitBin, ['apply', '--index', '--binary', indexPatch], root)
  }

  if (!patchIsEmpty(restPatch)) {
    await git(gitBin, ['apply', '--binary', restPatch], root)
  }
}

function handoffSteps(gitBin: string, from: Facts, to: Facts, patches: [string, string], moved: TransferChange[]) {
  const untracked = moved.filter(change => change.status === 'untracked').map(change => change.path)
  const added = moved.filter(change => change.status !== 'deleted').map(change => change.path)
  const restoreDest = takeArgs(to)
  let release: string[] = []

  const steps: Step[] = [
    {
      name: 'clear-source',
      run: async () => {
        await git(gitBin, ['reset', '--hard', '-q', 'HEAD'], from.root)
        await removeFiles(from.root, untracked)
      },
      undo: () => applyPatches(gitBin, from.root, ...patches)
    },
    {
      name: 'release-source',
      run: async () => git(gitBin, (release = await releaseTarget(gitBin, from)), from.root),
      undo: () => git(gitBin, takeArgs(from), from.root)
    },
    {
      name: 'take-destination',
      run: () => git(gitBin, takeArgs(from), to.root),
      undo: () => git(gitBin, restoreDest, to.root)
    },
    {
      name: 'apply-destination',
      run: () => applyPatches(gitBin, to.root, ...patches),
      undo: async () => {
        await git(gitBin, ['reset', '--hard', '-q', 'HEAD'], to.root)
        await removeFiles(to.root, added)
      }
    }
  ]

  return { release: () => release, steps }
}

async function unwind(done: Step[]): Promise<string[]> {
  const failures: string[] = []

  for (const step of [...done].reverse()) {
    try {
      await step.undo()
    } catch (err) {
      failures.push(`${step.name}: ${err instanceof Error ? err.message : String(err)}`)
    }
  }

  return failures
}

async function runLadder(steps: Step[], recoveryRef: string): Promise<void> {
  const done: Step[] = []

  for (const step of steps) {
    try {
      await step.run()
      done.push(step)
    } catch (err) {
      const reason = err instanceof Error ? err.message : String(err)
      const failures = await unwind(done)

      if (failures.length) {
        throw new TransferError('unwind-failed', `${reason}\n${failures.join('\n')}`, { recoveryRef })
      }

      throw new TransferError('unwound', reason, { recoveryRef })
    }
  }
}

/**
 * Move `fromPath`'s branch and uncommitted work (staged state kept) to
 * `toPath`. Refuses on any preview blocker; otherwise saves a recovery ref,
 * then clears the source, frees its branch, checks it out at the destination
 * and re-applies the work there. Any failure unwinds every completed step.
 */
export async function handoffWork(fromPath: string, toPath: string, gitBin: null | string): Promise<HandoffResult> {
  if (!gitBin) {
    throw new Error('git is not available')
  }

  const { blockers, changes, from, to, ahead } = await inspect(gitBin, fromPath, toPath)

  if (blockers.length) {
    throw new TransferError('blocked', 'The hand-off was refused before anything changed.', {
      preview: { ahead, blockers, changes, from: side(from), to: side(to) }
    })
  }

  const [indexTree, tree] = await Promise.all([
    git(gitBin, ['write-tree'], from.root).then(out => out.trim()),
    snapshotTree(gitBin, from)
  ])

  const recoveryRef = await saveRecord(gitBin, from, tree, indexTree, {
    branch: from.branch,
    destPrevious: to.branch,
    from: from.root,
    to: to.root
  })

  const patches: [string, string] = [
    await writePatch(gitBin, from, from.head, indexTree, 'index'),
    await writePatch(gitBin, from, indexTree, tree, 'rest')
  ]

  try {
    await runLadder(handoffSteps(gitBin, from, to, patches, changes).steps, recoveryRef)
  } finally {
    await Promise.all(patches.map(file => fs.promises.rm(file, { force: true })))
  }

  return { branch: from.branch, moved: changes.length, recoveryRef, to: to.root }
}

/**
 * Which hand-offs a checkout offers: a linked worktree can move to the main
 * checkout; the main checkout can move a branch BACK to the worktree it last
 * came from, while that worktree still exists and no longer holds it.
 */
export async function handoffTargets(cwd: string, gitBin: null | string): Promise<HandoffTargets | null> {
  if (!gitBin) {
    return null
  }

  let facts: Facts

  try {
    facts = await checkoutFacts(gitBin, resolveRequestedPathForIpc(cwd, { purpose: 'Hand-off targets' }))
  } catch {
    return null
  }

  const list = await git(gitBin, ['worktree', 'list', '--porcelain'], facts.root).catch(() => '')
  // The first record of `git worktree list` is the main checkout.
  const known = list
    .split('\n')
    .filter(line => line.startsWith('worktree '))
    .map(line => path.resolve(line.slice(9).trim()))

  const base = { branch: facts.branch, isMain: facts.isMain, mainRoot: known[0] ?? facts.root, root: facts.root }

  if (!facts.isMain || !facts.branch) {
    return { ...base, back: null }
  }

  const record = await latestRecord(gitBin, facts.root, facts.branch)

  const origin = record && path.resolve(record.to) === path.resolve(facts.root) ? path.resolve(record.from) : ''
  const back = origin && origin !== path.resolve(facts.root) && known.includes(origin) ? origin : ''

  return { ...base, back: back ? { branch: facts.branch, path: back } : null }
}

// ── seeding a new worktree ───────────────────────────────────────────────────

/** The source's changed files, for the "bring my edits" picker. Read-only; empty when not a repo. */
export async function seedCandidates(repoPath: string, gitBin: null | string): Promise<TransferChange[]> {
  if (!gitBin) {
    return []
  }

  try {
    const facts = await checkoutFacts(gitBin, resolveRequestedPathForIpc(repoPath, { purpose: 'Seed candidates' }))

    return facts.head ? await workingChanges(gitBin, facts.root) : []
  } catch {
    return []
  }
}

/**
 * Apply `paths`' current content from `sourcePath` onto the fresh worktree at
 * `dir`, unstaged. The source is only read. A patch that does not apply
 * cleanly (three-way) throws `seed-conflict`; the caller removes the lane.
 */
export async function seedWorktree(gitBin: string, sourcePath: string, dir: string, paths: string[]) {
  const facts = await checkoutFacts(gitBin, sourcePath)
  const tree = await snapshotTree(gitBin, facts, paths)
  const target = await checkoutFacts(gitBin, dir)
  const patch = await writePatch(gitBin, target, facts.head, tree, 'seed')

  try {
    if (patchIsEmpty(patch)) {
      return { applied: 0 }
    }

    const result = await execGit(gitBin, ['apply', '--3way', '--binary', patch], { cwd: dir, timeoutMs: 60_000 })

    // The `worktree_seed_conflict:` prefix survives IPC (only the message
    // crosses), so the renderer can show its own copy above git's detail.
    if (result.code !== 0) {
      throw new TransferError('seed-conflict', `worktree_seed_conflict: ${result.stderr.trim()}`)
    }

    await git(gitBin, ['reset', '-q'], dir)

    return { applied: paths.length }
  } finally {
    await fs.promises.rm(patch, { force: true })
  }
}
