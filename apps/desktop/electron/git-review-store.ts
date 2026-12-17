// Private object store for Review snapshots. A snapshot never writes into the
// repository's own object store: what it stages (an untracked draft, an edit to
// a tracked file) lands in a per-repository object directory under a 0700
// per-user root in the temp dir, with the real store as a read-only alternate;
// pinned range reads name that directory as an alternate in turn. Same layout as
// the remote twin (hermes_cli/web_git.py, "private snapshot store"), so either
// backend on one host reads the other's snapshots.

import { createHash } from 'node:crypto'
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'

const STORE_ROOT_NAME = 'hermes-review-objects'
const STORE_MAX_BYTES = 256 * 1024 * 1024
const STORE_MAX_REPOS = 16
// Bytes one snapshot may add; past it the snapshot is skipped (that turn reads as unavailable).
const SNAPSHOT_MAX_BYTES = 64 * 1024 * 1024
// A snapshot copies untracked files into the store; past these bounds it is
// skipped rather than writing a dataset or a dependency tree.
const SNAPSHOT_UNTRACKED_CAP = 2_000
const SNAPSHOT_FILE_MAX_BYTES = 10 * 1024 * 1024
// check-attr argv batch (bytes of paths per call).
const ATTR_BATCH_BYTES = 32 * 1024

// Mirrors agent/file_safety.py::CREDENTIAL_NAME_GLOBS and HOME_CREDENTIAL_DIRS.
const CREDENTIAL_NAME_GLOBS = [
  '.env*',
  '.envrc',
  '*.pem',
  '*.key',
  '*.p12',
  '*.pfx',
  'id_rsa*',
  'id_dsa*',
  'id_ecdsa*',
  'id_ed25519*',
  '*_history',
  '.netrc',
  '_netrc',
  '.pgpass',
  '.npmrc',
  '.pypirc',
  '.git-credentials'
]

const CREDENTIAL_DIRS = ['.ssh', '.aws', '.gnupg', '.kube', '.docker', '.azure', '.config/gh', '.config/gcloud']

const CREDENTIAL_NAME = new RegExp(
  `^(?:${CREDENTIAL_NAME_GLOBS.map(glob => glob.replace(/[.+^${}()|[\]\\]/g, '\\$&').replace(/\*/g, '.*')).join('|')})$`,
  's'
)

export type GitRun = (
  args: string[],
  at: string,
  extra?: NodeJS.ProcessEnv
) => Promise<{ code: number | null; stdout: string }>

function storeRoot(): string {
  const uid = typeof process.getuid === 'function' ? process.getuid() : null

  return path.join(os.tmpdir(), uid === null ? STORE_ROOT_NAME : `${STORE_ROOT_NAME}-${uid}`)
}

/** A real directory (never a symlink) this user owns and nobody else can open; created 0700.
 *  False when it is absent or not private. Any other error (EACCES on a path that does exist)
 *  throws: "no store" would let a pinned read have git confirm a snapshot it merely could not see. */
async function privateDir(dir: string, create: boolean): Promise<boolean> {
  if (create) {
    await fs.mkdir(dir, { mode: 0o700 }).catch(error => {
      if (error?.code !== 'EEXIST') {
        throw error
      }
    })
  }

  const info = await fs.lstat(dir).catch(error => {
    if (error?.code === 'ENOENT' || error?.code === 'ENOTDIR') {
      return null
    }

    throw error
  })

  if (!info?.isDirectory()) {
    return false
  }

  return typeof process.getuid !== 'function' || (info.uid === process.getuid() && (info.mode & 0o077) === 0)
}

/** The repository's own object directory (a linked worktree's common one), or null. */
export async function repoObjects(run: GitRun, root: string): Promise<null | string> {
  const listed = await run(['rev-parse', '--path-format=absolute', '--git-path', 'objects'], root)
  const objects = listed.code === 0 ? listed.stdout.trim() : ''

  // One entry in GIT_ALTERNATE_OBJECT_DIRECTORIES; a separator inside it would split it.
  if (!objects || objects.includes(path.delimiter)) {
    return null
  }

  return fs.stat(objects).then(
    info => (info.isDirectory() ? objects : null),
    () => null
  )
}

/** This repository's private snapshot store, or null when it is absent or not private. */
export async function reviewStore(objects: string, create: boolean): Promise<null | string> {
  const root = storeRoot()
  const real = await fs.realpath(objects).catch(() => objects)
  const store = path.join(root, createHash('sha256').update(real).digest('hex').slice(0, 32))

  if (!(await privateDir(root, create)) || !(await privateDir(store, create))) {
    return null
  }

  if (create && !(await privateDir(path.join(store, 'objects'), true))) {
    return null
  }

  return (await privateDir(path.join(store, 'objects'), false)) ? store : null
}

async function treeBytes(dir: string): Promise<number> {
  let total = 0
  const entries = await fs.readdir(dir, { recursive: true, withFileTypes: true }).catch(() => [])

  for (const entry of entries) {
    if (entry.isFile()) {
      total += await fs.lstat(path.join(entry.parentPath, entry.name)).then(
        info => info.size,
        () => 0
      )
    }
  }

  return total
}

/** Keep the root to the most recently used repositories and each store under its cap; an
 *  evicted snapshot reads as unavailable, exactly like one git pruned. */
export async function boundStores(store: string): Promise<boolean> {
  const now = new Date()
  await fs.utimes(store, now, now).catch(() => undefined)

  const root = path.dirname(store)
  const entries = await fs.readdir(root, { withFileTypes: true }).catch(() => [])

  const others = await Promise.all(
    entries
      .filter(entry => entry.isDirectory() && path.join(root, entry.name) !== store)
      .map(async entry => {
        const dir = path.join(root, entry.name)

        return {
          dir,
          used: await fs.lstat(dir).then(
            info => info.mtimeMs,
            () => 0
          )
        }
      })
  )

  others.sort((a, b) => b.used - a.used)

  for (const { dir } of others.slice(STORE_MAX_REPOS - 1)) {
    await fs.rm(dir, { force: true, recursive: true }).catch(() => undefined)
  }

  const objects = path.join(store, 'objects')

  if ((await treeBytes(objects)) > STORE_MAX_BYTES) {
    await fs.rm(objects, { force: true, recursive: true }).catch(() => undefined)
    await fs.mkdir(objects, { mode: 0o700 }).catch(() => undefined)

    return false
  }

  return true
}

/** Env that lets a read also see this repository's private snapshot store (never writes it). */
export async function storeReadEnv(run: GitRun, cwd: string): Promise<NodeJS.ProcessEnv> {
  const objects = await repoObjects(run, cwd)
  const store = objects ? await reviewStore(objects, false) : null

  return store ? { GIT_ALTERNATE_OBJECT_DIRECTORIES: path.join(store, 'objects') } : {}
}

/** Credential material by name (agent/file_safety.py's globs) or under a credential directory. */
export function isSensitivePath(rel: string): boolean {
  const folded = rel.toLowerCase()

  if (CREDENTIAL_NAME.test(folded.split('/').pop() ?? '')) {
    return true
  }

  return CREDENTIAL_DIRS.some(dir => `/${folded}/`.includes(`/${dir}/`))
}

export function* pathBatches(paths: string[]) {
  let batch: string[] = []
  let size = 0

  for (const rel of paths) {
    batch.push(rel)
    size += Buffer.byteLength(rel) + 1

    if (size >= ATTR_BATCH_BYTES) {
      yield batch
      batch = []
      size = 0
    }
  }

  if (batch.length) {
    yield batch
  }
}

/** Paths whose `filter` attribute is set (git-crypt, LFS, any clean/smudge driver). A snapshot
 *  runs with drivers neutralised, so staging one would store its raw working copy (plaintext of
 *  an encrypted file). Null when the attributes cannot be read: fail closed. */
async function filteredPaths(run: GitRun, root: string, paths: string[]): Promise<null | Set<string>> {
  const filtered = new Set<string>()

  for (const batch of pathBatches(paths)) {
    const res = await run(['check-attr', '-z', 'filter', '--', ...batch], root)
    const fields = res.stdout.split('\0')

    if (res.code !== 0 || fields.length < 3 * batch.length) {
      return null
    }

    for (let i = 0; i < 3 * batch.length; i += 3) {
      if (fields[i + 2] !== 'unspecified' && fields[i + 2] !== 'unset') {
        filtered.add(fields[i])
      }
    }
  }

  return filtered
}

async function ls(run: GitRun, root: string, args: string[]): Promise<null | string[]> {
  const res = await run(['ls-files', '-z', ...args], root)

  return res.code === 0 ? res.stdout.split('\0').filter(Boolean) : null
}

/** The changed paths a snapshot stages: modified/deleted tracked files and untracked ones
 *  (.gitignore honoured), minus credential files, filter-managed files and oversized ones, which
 *  keep their index version. Null when the snapshot must be skipped: an enumeration failed, or
 *  there is more than the bounds allow. */
export async function snapshotPaths(run: GitRun, root: string): Promise<null | string[]> {
  const changed = await ls(run, root, ['--modified', '--deleted'])
  const untracked = await ls(run, root, ['--others', '--exclude-standard'])

  if (!changed || !untracked || untracked.length > SNAPSHOT_UNTRACKED_CAP) {
    return null
  }

  const candidates = [...new Set([...changed, ...untracked])]
  const filtered = await filteredPaths(run, root, candidates)

  if (!filtered) {
    return null
  }

  const keep: string[] = []
  let total = 0

  for (const rel of candidates) {
    if (filtered.has(rel) || isSensitivePath(rel)) {
      continue
    }

    const size = await fs.lstat(path.join(root, rel)).then(
      info => (info.isFile() || info.isSymbolicLink() ? info.size : -1),
      // A deletion stores nothing; any other unreadable path is left out.
      error => (error?.code === 'ENOENT' ? 0 : null)
    )

    if (size === -1) {
      return null
    }

    if (size === null || size > SNAPSHOT_FILE_MAX_BYTES) {
      continue
    }

    total += size
    keep.push(rel)
  }

  return total <= SNAPSHOT_MAX_BYTES ? keep : null
}
