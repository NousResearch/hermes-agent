// Move a branch and its uncommitted work between two checkouts of one repo
// (a linked worktree and the main checkout), and seed a new worktree from a
// chosen subset of local edits. Both are built on one primitive: a snapshot
// tree written through a TEMPORARY index, so the source index and files are
// never touched while the snapshot is taken.
//
// A hand-off is a ladder of steps, each with an undo that is safe from any
// partial state of its own step. Any failure unwinds the started steps
// (the failed one included) in reverse, and the snapshot is first saved under
// `refs/hermes/handoff/<branch>/<stamp>` so the work survives even an unwind
// that itself fails. Ignored files (build output, `.env`) never move, and a
// branch switch that would replace one is refused or avoided. Hand-offs in
// one repository run one at a time across windows and processes (see
// `exclusive`).

import { createHash, randomBytes } from 'node:crypto'
import fs from 'node:fs'
import net from 'node:net'
import os from 'node:os'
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
  | { code: 'same-checkout' | 'different-repo' | 'handoff-running' | 'no-commit' }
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
  // A relative `--git-common-dir` is relative to where git ran (`cwd`), not the root.
  const common = realpathOr(path.resolve(cwd, commonDir))

  return {
    branch: branch || null,
    commonDir: common,
    gitDir,
    head,
    isMain: realpathOr(gitDir) === common,
    root
  }
}

function realpathOr(file: string): string {
  try {
    return fs.realpathSync(file)
  } catch {
    return path.resolve(file)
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

function existsNoFollow(file: string): fs.Stats | null {
  try {
    return fs.lstatSync(file)
  } catch {
    return null
  }
}

/**
 * True when the folder `dir` holds only tracked files the switch deletes (or
 * files in `skip`), so replacing it with a file loses nothing. Anything else
 * in it (ignored or untracked data, symlinks, other entry types, an empty
 * folder, a path that cannot be read) fails closed.
 */
function onlyRemovedFiles(root: string, dir: string, removed: Set<string>, skip: Set<string>): boolean {
  let entries: fs.Dirent[]

  try {
    entries = fs.readdirSync(path.join(root, dir), { withFileTypes: true })
  } catch {
    return false
  }

  return (
    entries.length > 0 &&
    entries.every(entry => {
      const rel = `${dir}/${entry.name}`

      if (entry.isDirectory()) {
        return onlyRemovedFiles(root, rel, removed, skip)
      }

      return entry.isFile() && (removed.has(rel) || skip.has(rel))
    })
  )
}

/**
 * Local files under `root` that switching from `fromCommit` to `toCommit`
 * would silently replace: Git treats ignored files as expendable on a
 * checkout. A path the switch adds that already exists on disk (unless it is
 * a folder of tracked files the switch deletes), or whose parent exists as a
 * non-folder Git does not track, is a collision.
 * `skip` names files that are removed before the switch.
 */
async function ignoredCollisions(
  gitBin: string,
  root: string,
  fromCommit: string,
  toCommit: string,
  skip: Set<string> = new Set()
): Promise<string[]> {
  if (fromCommit === toCommit) {
    return []
  }

  const added: string[] = []
  const removed = new Set<string>()

  if (fromCommit) {
    const entries = nulList(
      await git(gitBin, ['diff', '--name-status', '-z', '--no-renames', fromCommit, toCommit, '--'], root)
    )

    for (let i = 0; i + 1 < entries.length; i += 2) {
      if (entries[i] === 'A') {
        added.push(entries[i + 1])
      } else if (entries[i] === 'D') {
        removed.add(entries[i + 1])
      }
    }
  } else {
    added.push(...nulList(await git(gitBin, ['ls-tree', '-r', '-z', '--name-only', toCommit], root)))
  }

  return added.filter(file => {
    if (skip.has(file)) {
      return false
    }

    const stat = existsNoFollow(path.join(root, file))

    if (stat) {
      return !(stat.isDirectory() && onlyRemovedFiles(root, file, removed, skip))
    }

    const parts = file.split('/')

    return parts.slice(0, -1).some((_part, i) => {
      const parent = parts.slice(0, i + 1).join('/')
      const stat = existsNoFollow(path.join(root, parent))

      return Boolean(stat && !stat.isDirectory() && !removed.has(parent))
    })
  })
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
  // So must its ignored files the incoming branch would replace on checkout.
  const replaced = from.head ? await ignoredCollisions(gitBin, to.root, to.head, from.head) : []

  if (destChanges.length || replaced.length) {
    const moving = new Set(changes.map(change => change.path))
    const paths = [...new Set([...destChanges.map(change => change.path), ...replaced])]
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

// Unique per call: concurrent operations never share a temporary file.
const tempName = (gitDir: string, kind: string) =>
  path.join(gitDir, `hermes-transfer-${process.pid}-${randomBytes(6).toString('hex')}.${kind}`)

interface Snapshot {
  /** Tracked files as on disk (staged state not kept). */
  tracked: string
  /** `tracked` plus untracked files. */
  tree: string
}

/**
 * A tree of the checkout's files, written through a temporary index so the
 * real index and files stay untouched. `paths` undefined = every tracked
 * change plus untracked files, starting from the real index (staged-only new
 * files included); otherwise only `paths`, starting from HEAD. Paths are
 * literal (`a*.txt` never matches `abc.txt`). `git add` refuses ignored
 * paths, so an ignored file can never enter a snapshot.
 */
async function snapshotTree(gitBin: string, facts: Facts, paths?: string[]): Promise<Snapshot> {
  const index = tempName(facts.gitDir, 'index')
  const spec = tempName(facts.gitDir, 'paths')
  const env = { ...process.env, GIT_INDEX_FILE: index, GIT_LITERAL_PATHSPECS: '1' }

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

    const tracked = (await git(gitBin, ['write-tree'], facts.root, env)).trim()

    if (!add.length) {
      return { tracked, tree: tracked }
    }

    await writePathspecFile(spec, add)
    await git(gitBin, ['add', '-A', `--pathspec-from-file=${spec}`, '--pathspec-file-nul'], facts.root, env)

    return {
      tracked,
      tree: (await git(gitBin, ['write-tree'], facts.root, env)).trim()
    }
  } finally {
    await fs.promises.rm(index, { force: true })
    await fs.promises.rm(spec, { force: true })
  }
}

async function writePatch(gitBin: string, facts: Facts, from: string, to: string): Promise<string> {
  const file = tempName(facts.gitDir, 'patch')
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
  // Create-only: never overwrite another hand-off's recovery ref.
  await git(gitBin, ['update-ref', ref, commit, ''], facts.root)

  return ref
}

async function retireRecord(gitBin: string, cwd: string, ref: string): Promise<string> {
  const retired = ref.replace(`${HANDOFF_REF_ROOT}/`, `${HANDOFF_REF_ROOT}-undone/`)

  try {
    await git(gitBin, ['update-ref', retired, ref, ''], cwd)
    await git(gitBin, ['update-ref', '-d', ref], cwd)

    return retired
  } catch {
    return ref
  }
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
  /** Must be safe after a partial or a not-yet-started `run`. */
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
// (recorded on the way in), else to its default branch, else detaches. A
// branch whose checkout would replace ignored files is skipped. Resolved
// before this hand-off writes its own record, which would shadow that one.
async function releaseTarget(gitBin: string, from: Facts, leaving: Set<string>): Promise<string[]> {
  const detach = ['switch', '--detach', from.head]

  if (!from.isMain || !from.branch) {
    return detach
  }

  const record = await latestRecord(gitBin, from.root, from.branch)
  const remoteDefault = (
    await git(gitBin, ['symbolic-ref', '--quiet', '--short', 'refs/remotes/origin/HEAD'], from.root).catch(() => '')
  )
    .trim()
    .replace(/^origin\//, '')

  for (const candidate of [record?.destPrevious, remoteDefault, 'main', 'master']) {
    if (!candidate || candidate === from.branch || !(await branchIsFree(gitBin, from.root, candidate))) {
      continue
    }

    const head = (await git(gitBin, ['rev-parse', '--verify', `refs/heads/${candidate}^{commit}`], from.root)).trim()

    if (!(await ignoredCollisions(gitBin, from.root, from.head, head, leaving)).length) {
      return ['switch', candidate]
    }
  }

  return detach
}

const takeArgs = (facts: CheckoutSide) => (facts.branch ? ['switch', facts.branch] : ['switch', '--detach', facts.head])

// Put a checkout back on `facts`' branch, discarding tracked changes. Only
// run on a checkout this hand-off cleared (source) or proved clean
// (destination), so every change it drops is this hand-off's own debris.
const retake = (gitBin: string, root: string, facts: CheckoutSide) =>
  git(gitBin, [...takeArgs(facts), '--discard-changes'], root)

async function applyPatches(gitBin: string, root: string, indexPatch: string, restPatch: string) {
  if (!patchIsEmpty(indexPatch)) {
    await git(gitBin, ['apply', '--index', '--binary', indexPatch], root)
  }

  if (!patchIsEmpty(restPatch)) {
    await git(gitBin, ['apply', '--binary', restPatch], root)
  }
}

/**
 * Put the source's work back exactly as snapshotted, from any partial clear:
 * tracked files to the snapshot, the index to its staged state, and each
 * untracked file that is gone rewritten. A file still present was never
 * removed, so it is left alone (rewriting it can fail where removing did).
 */
async function restoreSource(gitBin: string, from: Facts, snap: Snapshot, indexTree: string, untracked: string[]) {
  await git(gitBin, ['read-tree', '--reset', '-u', snap.tracked], from.root)
  await git(gitBin, ['read-tree', indexTree], from.root)
  const missing = untracked.filter(file => !existsNoFollow(path.join(from.root, file)))

  if (!missing.length) {
    return
  }

  const index = tempName(from.gitDir, 'index')
  const env = { ...process.env, GIT_INDEX_FILE: index }

  try {
    await git(gitBin, ['read-tree', snap.tree], from.root, env)

    for (let i = 0; i < missing.length; i += 200) {
      await git(gitBin, ['checkout-index', '--', ...missing.slice(i, i + 200)], from.root, env)
    }
  } finally {
    await fs.promises.rm(index, { force: true })
  }
}

interface Plan {
  from: Facts
  indexTree: string
  moved: TransferChange[]
  patches: [string, string]
  release: string[]
  snap: Snapshot
  to: Facts
}

function handoffSteps(gitBin: string, { from, indexTree, moved, patches, release, snap, to }: Plan): Step[] {
  const untracked = moved.filter(change => change.status === 'untracked').map(change => change.path)
  let created: string[] = []

  return [
    {
      name: 'clear-source',
      run: async () => {
        await git(gitBin, ['reset', '--hard', '-q', 'HEAD'], from.root)
        await removeFiles(from.root, untracked)
      },
      undo: () => restoreSource(gitBin, from, snap, indexTree, untracked)
    },
    {
      name: 'release-source',
      run: () => git(gitBin, release, from.root),
      undo: () => retake(gitBin, from.root, from)
    },
    {
      name: 'take-destination',
      run: () => git(gitBin, takeArgs(from), to.root),
      undo: () => retake(gitBin, to.root, to)
    },
    {
      name: 'apply-destination',
      run: async () => {
        // Only files this step creates are removed on undo; the rest are tracked.
        created = moved
          .filter(change => change.status !== 'deleted' && !existsNoFollow(path.join(to.root, change.path)))
          .map(change => change.path)
        await applyPatches(gitBin, to.root, ...patches)
      },
      // Tracked edits are dropped by the take-destination undo that follows.
      undo: () => removeFiles(to.root, created)
    }
  ]
}

async function unwind(started: Step[]): Promise<string[]> {
  const failures: string[] = []

  for (const step of [...started].reverse()) {
    try {
      await step.undo()
    } catch (err) {
      failures.push(`${step.name}: ${err instanceof Error ? err.message : String(err)}`)
    }
  }

  return failures
}

async function runLadder(steps: Step[], recoveryRef: string): Promise<void> {
  const started: Step[] = []

  for (const step of steps) {
    // A step that fails may already have written: it is undone too.
    started.push(step)

    try {
      await step.run()
    } catch (err) {
      const reason = err instanceof Error ? err.message : String(err)
      const failures = await unwind(started)

      if (failures.length) {
        throw new TransferError('unwind-failed', `${reason}\n${failures.join('\n')}`, { recoveryRef })
      }

      throw new TransferError('unwound', reason, { recoveryRef })
    }
  }
}

// One hand-off per repository at a time, across every window AND every
// process (a second Desktop instance, a dev build beside the installed app).
// Windows of one process queue on a promise chain; processes queue on a
// listening socket named after the repository: Linux abstract socket,
// Windows named pipe, or a socket file elsewhere. The OS frees it when the
// holder exits or crashes, so a dead holder never wedges the repository.
const repoQueues = new Map<string, Promise<unknown>>()
const LOCK_WAIT_MS = 60_000
const LOCK_POLL_MS = 100

/** The OS-held lock address for one repository (keyed on its common git dir). */
export function handoffLockAddress(commonDir: string): string {
  let key = path.resolve(commonDir)

  try {
    key = fs.realpathSync(key)
  } catch {
    // Keep the resolved path: the caller already proved it is a repository.
  }

  const name = `hermes-handoff-${createHash('sha256').update(key).digest('hex').slice(0, 24)}`

  if (process.platform === 'win32') {
    return `\\\\.\\pipe\\${name}`
  }

  return process.platform === 'linux' ? `\0${name}` : path.join(os.tmpdir(), `${name}.sock`)
}

function tryListen(address: string): Promise<net.Server | null> {
  return new Promise((resolve, reject) => {
    // Accept and drop: a peer probing liveness only needs the connect to land.
    const server = net.createServer(socket => socket.destroy())
    server.once('error', (err: NodeJS.ErrnoException) => (err.code === 'EADDRINUSE' ? resolve(null) : reject(err)))
    server.listen(address, () => {
      server.unref()
      resolve(server)
    })
  })
}

// A socket FILE outlives a crashed holder; the kernel refusing the connect
// proves nobody listens, so the file is removed and the lock retried.
function holderIsGone(address: string): Promise<boolean> {
  if (address.startsWith('\0') || address.startsWith('\\\\')) {
    return Promise.resolve(false)
  }

  return new Promise(resolve => {
    const probe = net.connect(address)
    probe.once('connect', () => (probe.destroy(), resolve(false)))
    probe.once('error', (err: NodeJS.ErrnoException) => resolve(err.code === 'ECONNREFUSED' || err.code === 'ENOENT'))
  })
}

async function acquireProcessLock(address: string, waitMs: number): Promise<net.Server | null> {
  const deadline = Date.now() + waitMs

  for (;;) {
    const server = await tryListen(address)

    if (server) {
      return server
    }

    if (await holderIsGone(address)) {
      await fs.promises.rm(address, { force: true })

      continue
    }

    if (Date.now() >= deadline) {
      return null
    }

    await new Promise(resolve => setTimeout(resolve, LOCK_POLL_MS))
  }
}

async function exclusive<T>(
  key: string,
  waitMs: number,
  task: () => Promise<T>,
  onTimeout: () => Promise<never>
): Promise<T> {
  const previous = repoQueues.get(key) ?? Promise.resolve()

  const run = previous
    .catch(() => undefined)
    .then(async () => {
      const lock = await acquireProcessLock(handoffLockAddress(key), waitMs)

      if (!lock) {
        return onTimeout()
      }

      try {
        return await task()
      } finally {
        await new Promise<void>(resolve => lock.close(() => resolve()))
      }
    })

  const tail = run.catch(() => undefined)
  repoQueues.set(key, tail)

  try {
    return await run
  } finally {
    if (repoQueues.get(key) === tail) {
      repoQueues.delete(key)
    }
  }
}

/**
 * Move `fromPath`'s branch and uncommitted work (staged state kept) to
 * `toPath`. Refuses on any preview blocker; otherwise saves a recovery ref,
 * then clears the source, frees its branch, checks it out at the destination
 * and re-applies the work there. Any failure unwinds every started step.
 */
export async function handoffWork(
  fromPath: string,
  toPath: string,
  gitBin: null | string,
  lockWaitMs = LOCK_WAIT_MS
): Promise<HandoffResult> {
  if (!gitBin) {
    throw new Error('git is not available')
  }

  const source = resolveRequestedPathForIpc(fromPath, {
    purpose: 'Hand-off source'
  })
  const { commonDir } = await checkoutFacts(gitBin, source)

  return exclusive(
    commonDir,
    lockWaitMs,
    () => handoffLocked(gitBin, fromPath, toPath),
    async () => {
      // Another process kept the repository past the wait: refuse untouched.
      const { ahead, blockers, changes, from, to } = await inspect(gitBin, fromPath, toPath)
      blockers.push({ code: 'handoff-running' })

      throw new TransferError('blocked', 'Another hand-off in this repository is still running.', {
        preview: { ahead, blockers, changes, from: side(from), to: side(to) }
      })
    }
  )
}

async function handoffLocked(gitBin: string, fromPath: string, toPath: string): Promise<HandoffResult> {
  const { blockers, changes, from, to, ahead } = await inspect(gitBin, fromPath, toPath)

  if (blockers.length) {
    throw new TransferError('blocked', 'The hand-off was refused before anything changed.', {
      preview: { ahead, blockers, changes, from: side(from), to: side(to) }
    })
  }

  const leaving = new Set(changes.filter(change => change.status === 'untracked').map(change => change.path))
  const release = await releaseTarget(gitBin, from, leaving)

  const [indexTree, snap] = await Promise.all([
    git(gitBin, ['write-tree'], from.root).then(out => out.trim()),
    snapshotTree(gitBin, from)
  ])

  const recoveryRef = await saveRecord(gitBin, from, snap.tree, indexTree, {
    branch: from.branch,
    destPrevious: to.branch,
    from: from.root,
    to: to.root
  })

  const patches: [string, string] = [
    await writePatch(gitBin, from, from.head, indexTree),
    await writePatch(gitBin, from, indexTree, snap.tree)
  ]

  try {
    await runLadder(
      handoffSteps(gitBin, {
        from,
        indexTree,
        moved: changes,
        patches,
        release,
        snap,
        to
      }),
      recoveryRef
    )
  } catch (err) {
    // Fully undone: keep the saved work, but out of the records that decide
    // where "Move work back" points, so a failed attempt keeps the way back.
    if (err instanceof TransferError && err.code === 'unwound') {
      err.recoveryRef = await retireRecord(gitBin, from.root, recoveryRef)
    }

    throw err
  } finally {
    await Promise.all(patches.map(file => fs.promises.rm(file, { force: true })))
  }

  return {
    branch: from.branch,
    moved: changes.length,
    recoveryRef,
    to: to.root
  }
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
  const { tree } = await snapshotTree(gitBin, facts, paths)
  const target = await checkoutFacts(gitBin, dir)
  const patch = await writePatch(gitBin, target, facts.head, tree)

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
