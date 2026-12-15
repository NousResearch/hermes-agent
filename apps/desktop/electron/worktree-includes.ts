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

function lexists(p: string): fs.Stats | null {
  try {
    return fs.lstatSync(p)
  } catch {
    return null
  }
}

export function planWorktreeIncludes(root: string, dir: string, approveSensitive: readonly string[] = []) {
  const rootReal = realOrResolved(root)
  const dirReal = realOrResolved(dir)
  const approved = new Set(approveSensitive)
  const plan: WorktreeIncludeItem[] = []
  const seen = new Set<string>()
  const real = new Map<WorktreeIncludeItem, string>()

  for (const raw of includeLines(root)) {
    const optional = raw.startsWith('?')
    const entry = raw.replace(/^\?+/, '').trim()

    if (!entry) {
      continue
    }

    const key = path.normalize(entry)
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

  holdBackExposingEntries(plan, real)

  return plan
}

// A placed folder or alias must not reach a credential-like entry left
// unapproved: linking `config` exposes `config/.env`, and so do `cfg -> config`
// and `local.cfg -> config/.env`. Such an entry waits (`review` /
// `exposes-unapproved`) naming what it would expose; approving those releases
// it. Mirrors hermes_cli/worktree_ops.py::_hold_back_exposing_entries.
function holdBackExposingEntries(plan: WorktreeIncludeItem[], real: Map<WorktreeIncludeItem, string>) {
  const held = plan.filter(item => item.reason === 'needs-approval').map(item => [real.get(item)!, item.path] as const)

  for (const item of plan) {
    if (!held.length || (item.action !== 'copy' && item.action !== 'link')) {
      continue
    }

    const exposes = held.filter(([target]) => within(target, real.get(item)!)).map(([, entry]) => entry)

    if (exposes.length) {
      Object.assign(item, { action: 'review', exposes, reason: 'exposes-unapproved' })
    }
  }
}

// What a NEW worktree of `root` would receive, before it exists: one plan
// against a destination that does not exist yet, where every entry the chosen
// base tracks (an exact path, or a directory holding tracked files) is
// skipped, because the checkout itself will put it there. The NUL in the
// stand-in destination makes it a path that can never exist. Nothing is read
// or written.
export function previewWorktreeIncludes(root: string, trackedInBase: readonly string[]) {
  const plan = planWorktreeIncludes(root, path.join(root, '.worktrees', '\u0000preview'))

  for (const item of plan) {
    const key = path.normalize(item.path).replace(/\\/g, '/').replace(/\/+$/, '')

    if (
      item.reason !== 'duplicate' &&
      item.action !== 'skip' &&
      trackedInBase.some(file => file === key || file.startsWith(`${key}/`))
    ) {
      Object.assign(item, { action: 'skip', exposes: undefined, reason: 'tracked' })
    }
  }

  return plan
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

    const src = path.join(root, item.path)
    const dst = path.join(dir, item.path)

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
