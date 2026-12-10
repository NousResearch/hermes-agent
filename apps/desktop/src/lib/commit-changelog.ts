/**
 * Tiny user-facing changelog builder. Takes a list of raw commit summaries,
 * parses the Conventional Commits 1.0 header (`type(scope)!: subject`),
 * filters internal noise (chore/ci/docs/...), and groups the rest into
 * friendly buckets for end users (What's new, Fixed, Faster, Improved).
 *
 * Inlined (rather than depending on `conventional-commits-parser`) because
 * that package's index re-exports a Node `stream` helper which won't load
 * in the sandboxed Electron renderer, and its actual parse logic for the
 * header is a small regex.
 */

import { capitalize } from '@/lib/text'

export type CommitGroupId = 'new' | 'fixed' | 'faster' | 'improved' | 'other'

export interface CommitGroup {
  id: CommitGroupId
  label: string
  items: string[]
}

export interface ParsedCommit {
  type: null | string
  scope: null | string
  breaking: boolean
  subject: string
}

export interface CommitChangelogInput {
  summary?: string
}

interface BuildOptions {
  maxGroups?: number
  maxPerGroup?: number
  maxTotal?: number
  /** Per-group display labels (e.g. localized). A group without an entry
   *  keeps its English default. */
  labels?: Partial<Record<CommitGroupId, string>>
  /** Label + item for the empty-state fallback group. */
  fallback?: { label: string; item: string }
}

const GROUP_META: Record<CommitGroupId, { label: string; order: number }> = {
  new: { label: "What's new", order: 0 },
  fixed: { label: 'Fixed', order: 1 },
  faster: { label: 'Faster', order: 2 },
  improved: { label: 'Improved', order: 3 },
  other: { label: 'Other improvements', order: 4 }
}

const TYPE_TO_GROUP: Record<string, CommitGroupId> = {
  feat: 'new',
  feature: 'new',
  fix: 'fixed',
  bugfix: 'fixed',
  hotfix: 'fixed',
  revert: 'fixed',
  perf: 'faster',
  performance: 'faster',
  refactor: 'improved',
  a11y: 'improved',
  ui: 'improved',
  ux: 'improved'
}

const HIDDEN_TYPES = new Set([
  'build',
  'chore',
  'ci',
  'dep',
  'deps',
  'doc',
  'docs',
  'lint',
  'release',
  'style',
  'test',
  'tests',
  'wip'
])

export const PLAIN_FALLBACK_ITEM = 'Improvements and fixes'

const FALLBACK_GROUP: CommitGroup = { id: 'other', items: [PLAIN_FALLBACK_ITEM], label: 'In this update' }

/**
 * Plain-language rules for titles shown to non-technical users.
 *
 * Raw commit/PR titles routinely describe internal chores that mean nothing
 * outside the repo: dependency version pins (`Override css-what to 8.1.0`),
 * merge commits (`Merge commit 'abc…' into HEAD`), and CI/security-scanner
 * upkeep (`Align win32 azure/login pin …`). Showing those verbatim is the bug
 * this fixes — the modal must either say something a user understands or say
 * nothing for that row. Detection stays generic (merge/pin/version/proxy
 * shape) rather than naming individual packages: a future dependency bump
 * still carries a version number, and a user-facing fix that merely mentions
 * a platform token (win32, sidecar) must not be hidden.
 */
const INTERNAL_TITLE_PATTERNS: RegExp[] = [
  /^merge\b/i,
  /\bcodeql\b/i,
  /\b(action|login|workflow|ci|runner)\b[^.]*\bpin/i,
  /\bpin\b[^.]*(\bv?\d|action|login|workflow|\bsha\b)/i,
  /\b(bump|upgrade|update|override|pin)\b[^.]*\b(to\s+)?v?\d+\.\d+(\.\d+)?\b/i,
  /\bproxy\b[^.]*\b(guard|path)\b/i
]

function isInternalTitle(subject: string): boolean {
  return INTERNAL_TITLE_PATTERNS.some(pattern => pattern.test(subject))
}

/**
 * Benefit rewrites for titles that DO matter to users but are phrased in
 * developer language. Matched on the tidied subject; the result is a plain
 * benefit sentence, never the raw title.
 */
const BENEFIT_REWRITES: { pattern: RegExp; benefit: string }[] = [
  {
    pattern: /error box|error message|error display/i,
    benefit: 'Update error messages are clearer when something goes wrong'
  },
  {
    pattern: /\braw\b[^.]*\bhtml\b[^.]*\b(error|leak\w*|fill\w*)\b/i,
    benefit: 'Update errors no longer show confusing technical text'
  }
]

/**
 * Turn a raw commit/PR title into something a non-technical user understands.
 * Returns null for internal-only churn (merge commits, dependency pins,
 * CI/scanner upkeep) that should not be shown at all.
 */
export function plainUserTitle(rawSubject: string): string | null {
  // No capitalization here: commit subjects are capitalized by their caller
  // (tidySubject), but PR titles from GitHub keep their author's casing.
  const cleaned = rawSubject
    .replace(/\s*\(#\d+\)\s*[.;,]*$/, '')
    .replace(/\s+/g, ' ')
    .replace(/[.;,\s]+$/, '')
    .trim()

  if (!cleaned) {
    return null
  }

  // Benefit rewrites first: a user-facing fix phrased in dev language (raw
  // proxy HTML filling the error box) must be rewritten, not hidden — even
  // though it mentions internal plumbing.
  const rewrite = BENEFIT_REWRITES.find(entry => entry.pattern.test(cleaned))

  if (rewrite) {
    return rewrite.benefit
  }

  return isInternalTitle(cleaned) ? null : cleaned
}

const CONVENTIONAL_HEADER = /^(?<type>[a-zA-Z][a-zA-Z0-9_-]*)(?:\((?<scope>[^)]+)\))?(?<bang>!)?:\s+(?<subject>.+)$/

/** Parse a single commit header line per Conventional Commits 1.0. */
export function parseCommitHeader(raw: string): ParsedCommit {
  const header = (raw ?? '').split(/\r?\n/, 1)[0].trim()

  if (!header) {
    return { breaking: false, scope: null, subject: '', type: null }
  }

  const match = CONVENTIONAL_HEADER.exec(header)

  if (!match?.groups) {
    return { breaking: false, scope: null, subject: header, type: null }
  }

  return {
    breaking: Boolean(match.groups.bang),
    scope: match.groups.scope ?? null,
    subject: match.groups.subject.trim(),
    type: match.groups.type.toLowerCase()
  }
}

function tidySubject(subject: string): string {
  const cleaned = subject
    .replace(/\s+/g, ' ')
    .replace(/[.;,\s]+$/, '')
    .trim()

  if (!cleaned) {
    return cleaned
  }

  return capitalize(cleaned)
}

/**
 * Build a small grouped changelog from a list of raw commits.
 * Always returns at least one group; falls back to a neutral placeholder
 * when every commit was filtered or unparseable.
 */
export function buildCommitChangelog(
  commits: readonly CommitChangelogInput[] | undefined,
  options: BuildOptions = {}
): CommitGroup[] {
  const { maxGroups = 3, maxPerGroup = 4, maxTotal = 6 } = options
  const groups = new Map<CommitGroupId, string[]>()
  const seen = new Set<string>()
  let total = 0

  for (const commit of commits ?? []) {
    if (total >= maxTotal) {
      break
    }

    const parsed = parseCommitHeader(commit.summary ?? '')

    if (parsed.type && HIDDEN_TYPES.has(parsed.type)) {
      continue
    }

    const groupId: CommitGroupId = parsed.type ? (TYPE_TO_GROUP[parsed.type] ?? 'other') : 'other'
    const plain = plainUserTitle(parsed.subject)
    const subject = plain ? capitalize(plain) : null

    if (!subject) {
      continue
    }

    const dedupeKey = subject.toLowerCase()

    if (seen.has(dedupeKey)) {
      continue
    }

    const bucket = groups.get(groupId) ?? []

    if (bucket.length >= maxPerGroup) {
      continue
    }

    bucket.push(subject)
    groups.set(groupId, bucket)
    seen.add(dedupeKey)
    total += 1
  }

  const result = Array.from(groups.entries())
    .map(([id, items]) => ({ id, items, label: GROUP_META[id].label, order: GROUP_META[id].order }))
    .sort((a, b) => a.order - b.order)
    .slice(0, maxGroups)
    .map(({ id, items, label }): CommitGroup => ({ id, items, label: options.labels?.[id] ?? label }))

  if (result.length === 0) {
    const fallback = options.fallback

    return [
      {
        ...FALLBACK_GROUP,
        label: fallback?.label ?? FALLBACK_GROUP.label,
        items: [fallback?.item ?? FALLBACK_GROUP.items[0]]
      }
    ]
  }

  return result
}

/** Format a full changelog text for clipboard copy.
 *
 *  Header: `=== Hermes Update Changelog ===`
 *  Behind header: `Behind by N commits on branch X`
 *  Each commit: `type(scope)!: subject — author`
 *  Breaking commits use canonical `type(scope)!:` not `type!(scope):`.
 */
export function formatFullChangelogText(
  commits: readonly { sha?: string; summary?: string; author?: string }[],
  behind: number,
  branch?: string
): string {
  const lines: string[] = ['=== Hermes Update Changelog ===']

  if (behind > 0) {
    lines.push(`Behind by ${behind} commit${behind === 1 ? '' : 's'}${branch ? ` on branch ${branch}` : ''}`)
  }

  lines.push('')

  for (const c of commits) {
    const parsed = parseCommitHeader(c.summary ?? '')
    const type = parsed.type ?? ''
    const scope = parsed.scope ? `(${parsed.scope})` : ''
    const bang = parsed.breaking ? '!' : ''
    const tag = type + scope + bang
    const subject = parsed.subject || c.summary || ''
    const line = tag ? `${tag}: ${subject} — ${c.author ?? ''}` : `${subject} — ${c.author ?? ''}`
    lines.push(line)
  }

  return lines.join('\n')
}
