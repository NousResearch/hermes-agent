// Refuse a new worktree on a nearly full disk. Same rule as the backend's
// REST path (hermes_cli/web_git.py::worktree_add): a checkout needs
// `floor + 2 x checkout size` free on the repo's disk, where the floor is the
// profile's `worktree_min_free_gb` (default 2 GB, 0 turns the check off) and
// the checkout size is the sum of the HEAD tree's blob sizes. A disk whose free
// space cannot be read passes: the check guards against a full disk, it must
// never block work on its own failure.
import fs from 'node:fs'
import path from 'node:path'

import { readLocalConfigRecord } from './local-skin'

const GB = 1024 ** 3
export const DEFAULT_WORKTREE_MIN_FREE_GB = 2

/** The refusal, field for field the REST 507 `detail`. */
export interface WorktreeLowDisk {
  code: 'worktree_low_disk'
  message: string
  path: string
  free_bytes: number
  need_bytes: number
  checkout_bytes: number
  floor_bytes: number
}

export interface WorktreeSpaceProbe {
  /** Free bytes on the disk that holds `dir`, null when unreadable. */
  freeBytes: (dir: string) => Promise<null | number>
  /** Output of `git ls-tree -r -l HEAD` in the repo. */
  lsTree: () => Promise<string>
}

/** The HEAD tree's blob bytes; 0 when git could not list it. */
export function checkoutBytesFromLsTree(out: string): number {
  let total = 0

  for (const line of out.split('\n')) {
    // "<mode> <type> <sha> <size>\t<path>"; a submodule's size is "-".
    const size = Number(line.split('\t', 1)[0].trim().split(/\s+/)[3])

    if (Number.isFinite(size)) {
      total += size
    }
  }

  return total
}

/** The refusal for these numbers, or null when the disk has room (or the check is off). */
export function worktreeSpaceShortfall(
  repoRoot: string,
  freeBytes: null | number,
  checkoutBytes: number,
  minFreeGb: number
): null | WorktreeLowDisk {
  const floorBytes = Math.max(0, minFreeGb) * GB
  const needBytes = floorBytes + 2 * checkoutBytes

  if (floorBytes <= 0 || freeBytes === null || freeBytes >= needBytes) {
    return null
  }

  return {
    code: 'worktree_low_disk',
    message: `Not enough free disk space for a new worktree in ${repoRoot}.`,
    path: repoRoot,
    free_bytes: freeBytes,
    need_bytes: needBytes,
    checkout_bytes: checkoutBytes,
    floor_bytes: floorBytes
  }
}

/** The refusal as an Error that survives `ipcRenderer.invoke`: Electron keeps
 *  only the message, so the detail rides in it as JSON after a stable head. */
export function worktreeLowDiskError(detail: WorktreeLowDisk): Error {
  return Object.assign(new Error(`worktree_low_disk: ${JSON.stringify(detail)}`), { code: detail.code })
}

export async function checkWorktreeSpace(
  repoRoot: string,
  minFreeGb: number,
  probe: WorktreeSpaceProbe
): Promise<null | WorktreeLowDisk> {
  if (minFreeGb <= 0) {
    return null
  }

  const free = await probe.freeBytes(path.join(repoRoot, '.worktrees'))
  const checkout = free === null ? 0 : checkoutBytesFromLsTree(await probe.lsTree().catch(() => ''))

  return worktreeSpaceShortfall(repoRoot, free, checkout, minFreeGb)
}

/** statfs on `dir`, or on its nearest existing parent (`.worktrees` may not exist yet). */
export async function statfsFreeBytes(dir: string): Promise<null | number> {
  let current = path.resolve(dir)

  while (!fs.existsSync(current) && path.dirname(current) !== current) {
    current = path.dirname(current)
  }

  try {
    const stats = await fs.promises.statfs(current)

    return Number(stats.bavail) * Number(stats.bsize)
  } catch {
    return null
  }
}

/** The profile's `worktree_min_free_gb`; the default when unset or not a number. */
export function readWorktreeMinFreeGb(profileHome: null | string): number {
  const value = profileHome ? readLocalConfigRecord(profileHome)?.worktree_min_free_gb : undefined
  const number = typeof value === 'string' ? Number(value) : value

  return typeof number === 'number' && Number.isFinite(number) ? number : DEFAULT_WORKTREE_MIN_FREE_GB
}
