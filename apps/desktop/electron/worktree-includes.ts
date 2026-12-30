// Ignored inputs a new worktree needs (`.worktreeinclude`), planned the same way
// as the CLI (hermes_cli/worktree_ops.py::plan_worktree_includes): files are
// copied, directories symlinked back to the main checkout, and anything that
// escapes either root, already exists in the checkout (tracked files included),
// or is absent is skipped. A leading `?` marks an entry optional; an absent
// required entry is reported as missing. Unlike the CLI, Desktop holds back
// credential-like files until the user approves them by path. File contents are
// never read here, and no repository script runs.

import fs from 'node:fs'
import path from 'node:path'

export type WorktreeIncludeAction = 'copy' | 'link' | 'missing' | 'review' | 'skip'

export interface WorktreeIncludeItem {
  action: WorktreeIncludeAction
  // Listed credential-like paths this folder or alias would reach while they are unapproved.
  exposes?: string[]
  optional: boolean
  path: string
  reason: string
  sensitive: boolean
}

// Mirrors hermes_cli/worktree_ops.py::_SENSITIVE_INCLUDE_PATTERNS; both suites
// check tests/fixtures/worktree_include_cases.json.
const SENSITIVE_PATTERNS = [
  '.env',
  '.env.*',
  '*.env',
  '.envrc',
  '*.pem',
  '*.key',
  '*.p12',
  '*.pfx',
  '*.keystore',
  'id_rsa*',
  'id_ecdsa*',
  'id_ed25519*',
  '.npmrc',
  '.pypirc',
  '.netrc',
  '.git-credentials',
  '*credential*',
  '*secret*',
  '.aws',
  '.ssh',
  '.gnupg'
]

const SENSITIVE_RES = SENSITIVE_PATTERNS.map(
  pat => new RegExp(`^${pat.replace(/[.+^${}()|[\]\\]/g, '\\$&').replace(/\*/g, '.*')}$`)
)

export function includeIsSensitive(entry: string): boolean {
  return entry
    .toLowerCase()
    .split(/[\\/]+/)
    .filter(Boolean)
    .some(part => SENSITIVE_RES.some(re => re.test(part)))
}

function includeLines(root: string): string[] {
  let text: string

  try {
    text = fs.readFileSync(path.join(root, '.worktreeinclude'), 'utf8')
  } catch {
    return []
  }

  return text
    .replace(/^\uFEFF/, '')
    .split(/\r?\n/)
    .map(line => line.trim())
    .filter(line => line && !line.startsWith('#'))
}

function realOrResolved(p: string): string {
  // Python's resolve(strict=False): resolve the longest existing prefix.
  let head = path.resolve(p)
  const tail: string[] = []

  for (;;) {
    try {
      return path.join(fs.realpathSync(head), ...tail.reverse())
    } catch {
      const parent = path.dirname(head)

      if (parent === head) {
        return path.resolve(p)
      }

      tail.push(path.basename(head))
      head = parent
    }
  }
}

function within(child: string, root: string): boolean {
  const rel = path.relative(root, child)

  return rel === '' || (!rel.startsWith('..') && !path.isAbsolute(rel))
}

// One key per listed path, like os.path.normpath: `cache`, `cache/` and
// `./cache` name the same entry.
function includeKey(entry: string): string {
  let key = path.normalize(entry)

  while (key.length > 1 && key.endsWith(path.sep)) {
    key = key.slice(0, -1)
  }

  return key
}

function lexists(p: string): fs.Stats | null {
  try {
    return fs.lstatSync(p)
  } catch {
    return null
  }
}

// Directory entries (lstat only, contents never read) one folder check may
// visit before it gives up. Mirrors worktree_ops.py::_INCLUDE_WALK_LIMIT.
export const INCLUDE_WALK_LIMIT = 20000

export function planWorktreeIncludes(
  root: string,
  dir: string,
  approveSensitive: readonly string[] = [],
  walkLimit: number = INCLUDE_WALK_LIMIT,
  trackedInBase: readonly string[] = []
) {
  const rootReal = realOrResolved(root)
  const dirReal = realOrResolved(dir)
  const approved = new Set(approveSensitive)
  const plan: WorktreeIncludeItem[] = []
  const seen = new Set<string>()
  const real = new Map<WorktreeIncludeItem, string>()
  const folders = new Set<WorktreeIncludeItem>()

  for (const raw of includeLines(root)) {
    const optional = raw.startsWith('?')
    const entry = raw.replace(/^\?+/, '').trim()

    if (!entry) {
      continue
    }

    const key = includeKey(entry)
    const duplicate = seen.has(key)
    seen.add(key)

    const item: WorktreeIncludeItem = {
      action: 'skip',
      optional,
      path: entry,
      reason: '',
      sensitive: includeIsSensitive(entry)
    }

    plan.push(item)
    const src = path.join(root, entry)
    const dst = path.join(dir, entry)

    const srcReal = realOrResolved(src)

    if (!duplicate && within(srcReal, rootReal)) {
      // An innocent-looking alias (`local.cfg -> .env`) is judged by what it resolves to.
      item.sensitive ||= includeIsSensitive(path.relative(rootReal, srcReal))
      real.set(item, srcReal)
    }

    if (duplicate) {
      item.reason = 'duplicate'
    } else if (!within(srcReal, rootReal)) {
      item.reason = 'outside-repo'
    } else if (!within(realOrResolved(dst), dirReal)) {
      item.reason = 'escapes-worktree'
    } else if (isTracked(entry, trackedInBase)) {
      // The checkout itself puts it there. Decided before any hold-back, so no
      // folder ever waits on a box the preview would not show.
      item.reason = 'tracked'
    } else if (lexists(dst)) {
      item.reason = 'exists'
    } else {
      let stat: fs.Stats | null = null

      try {
        stat = fs.statSync(src)
      } catch {
        stat = null
      }

      if (stat?.isFile() || stat?.isDirectory()) {
        item.action = stat.isFile() ? 'copy' : 'link'

        if (stat.isDirectory()) {
          folders.add(item)
        }

        if (item.sensitive && !approved.has(entry)) {
          item.action = 'review'
          item.reason = 'needs-approval'
        }
      } else if (stat || lexists(src)) {
        item.reason = 'unsupported'
      } else if (optional) {
        item.reason = 'optional-absent'
      } else {
        item.action = 'missing'
        item.reason = 'absent-in-main-checkout'
      }
    }
  }

  holdBackExposingEntries(plan, real, folders, walkLimit)
  skipEntriesInsideLinks(plan)

  return plan
}

// An entry under a folder that is itself linked (`config` + `config/app.json`)
// already arrives through that link; placing it again would fail or write
// through the link into the main checkout. Mirrors
// hermes_cli/worktree_ops.py::_skip_entries_inside_links.
function skipEntriesInsideLinks(plan: WorktreeIncludeItem[]) {
  const linked = plan.filter(item => item.action === 'link').map(item => includeKey(item.path))

  for (const item of plan) {
    const key = includeKey(item.path)

    if ((item.action === 'copy' || item.action === 'link') && linked.some(dir => dir !== key && within(key, dir))) {
      Object.assign(item, { action: 'skip', reason: 'inside-linked' })
    }
  }
}

// Real paths a linked folder reaches: itself plus every symlink target inside
// it, followed through linked folders. null = over the limit (fail closed).
// Mirrors hermes_cli/worktree_ops.py::_reachable_from.
function reachableFrom(start: string, limit: number): string[] | null {
  const reach = [start]
  const stack = [start]
  let budget = limit

  while (stack.length) {
    const dir = stack.pop()!
    let entries: fs.Dirent[]

    try {
      const handle = fs.opendirSync(dir, { bufferSize: Math.min(32, budget + 1) })

      try {
        entries = []
        // One lookahead distinguishes an exact fit from a truncated scan.
        while (entries.length <= budget) {
          const entry = handle.readSync()

          if (!entry) {
            break
          }

          entries.push(entry)
        }
      } finally {
        handle.closeSync()
      }
    } catch {
      continue
    }

    budget -= entries.length

    if (budget < 0) {
      return null
    }

    for (const entry of entries) {
      const full = path.join(dir, entry.name)

      if (entry.isSymbolicLink()) {
        let target: string

        try {
          target = fs.realpathSync(full)
        } catch {
          continue // dangling or looping link reaches nothing
        }

        if (reach.some(r => within(target, r))) {
          continue
        }

        reach.push(target)

        if (fs.statSync(target, { throwIfNoEntry: false })?.isDirectory()) {
          stack.push(target)
        }
      } else if (entry.isDirectory()) {
        stack.push(full)
      }
    }
  }

  return reach
}

// A placed folder or alias must not reach a credential-like entry left
// unapproved: linking `config` exposes `config/.env`, and so do `cfg -> config`,
// `local.cfg -> config/.env` and a symlink nested anywhere inside a linked
// folder (`assets/x -> ../config`). Such an entry waits (`review` /
// `exposes-unapproved`) naming what it would expose; approving those releases
// it. A folder too large to check is held the same way while anything stays
// unapproved. A credential-like folder still awaiting its own approval (`.aws`
// over a listed `.aws/credentials`) keeps its box and names the same
// dependency up front, so checking it alone never looks like enough.
// Mirrors hermes_cli/worktree_ops.py::_hold_back_exposing_entries.
function holdBackExposingEntries(
  plan: WorktreeIncludeItem[],
  real: Map<WorktreeIncludeItem, string>,
  folders: ReadonlySet<WorktreeIncludeItem>,
  limit: number
) {
  const held = plan.filter(item => item.reason === 'needs-approval').map(item => [real.get(item)!, item.path] as const)

  for (const item of plan) {
    const pending = item.reason === 'needs-approval'

    if (!held.length || (!pending && item.action !== 'copy' && item.action !== 'link')) {
      continue
    }

    const start = real.get(item)!
    const reach = (pending ? folders.has(item) : item.action === 'link') ? reachableFrom(start, limit) : [start]

    const exposes = held
      .filter(([target, entry]) => entry !== item.path && (reach === null || reach.some(r => within(target, r))))
      .map(([, entry]) => entry)

    if (!exposes.length) {
      continue
    }

    if (pending) {
      item.exposes = exposes
    } else {
      Object.assign(item, { action: 'review', exposes, reason: 'exposes-unapproved' })
    }
  }
}

function isTracked(entry: string, tracked: readonly string[]): boolean {
  const key = path.normalize(entry).replace(/\\/g, '/').replace(/\/+$/, '')

  return tracked.some(file => file === key || file.startsWith(`${key}/`))
}

// What a NEW worktree of `root` would receive, before it exists: one plan
// against a destination that does not exist yet, where every entry the chosen
// base tracks (an exact path, or a directory holding tracked files) is
// skipped, because the checkout itself will put it there. The NUL in the
// stand-in destination makes it a path that can never exist. Nothing is read
// or written.
export function previewWorktreeIncludes(
  root: string,
  trackedInBase: readonly string[],
  walkLimit: number = INCLUDE_WALK_LIMIT
) {
  return planWorktreeIncludes(root, path.join(root, '.worktrees', '\u0000preview'), [], walkLimit, trackedInBase)
}

// The listed paths, for asking git which of them a base tracks.
export function listedWorktreeIncludes(root: string): string[] {
  return includeLines(root)
    .map(line => line.replace(/^\?+/, '').trim())
    .filter(Boolean)
}

export function applyWorktreeIncludes(root: string, dir: string, approveSensitive: readonly string[] = []) {
  const plan = planWorktreeIncludes(root, dir, approveSensitive)

  for (const item of plan) {
    if (item.action !== 'copy' && item.action !== 'link') {
      continue
    }

    // A link written at `cache/` (trailing separator) fails, so place by key.
    const src = path.join(root, includeKey(item.path))
    const dst = path.join(dir, includeKey(item.path))

    try {
      fs.mkdirSync(path.dirname(dst), { recursive: true })

      if (item.action === 'copy') {
        fs.copyFileSync(src, dst, fs.constants.COPYFILE_EXCL)
      } else {
        try {
          fs.symlinkSync(realOrResolved(src), dst, 'junction')
        } catch (err) {
          if (process.platform !== 'win32') {
            throw err
          }

          fs.cpSync(realOrResolved(src), dst, {
            errorOnExist: true,
            force: false,
            recursive: true,
            verbatimSymlinks: true
          })
        }
      }
    } catch {
      item.action = 'skip'
      item.reason = 'failed'
    }
  }

  return plan
}
