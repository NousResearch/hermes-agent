import type { ReviewSide } from '@/lib/review-comment-anchors'

// Reviewer findings as records the review pane can trust. A reviewer (the
// requesting-code-review skill, a /review run, any agent) reports findings in
// its reply as a fenced `review-findings` JSON block:
//
//   ```review-findings
//   {"findings": [{"severity": "major", "title": "...", "explanation": "...",
//                  "path": "src/app.ts", "line": 12, "endLine": 14, "side": "new"}]}
//   ```
//
// Each entry is validated here; location is checked later against the
// file's current diff (store/review-findings.ts). Entries without a usable
// location are kept: they are shown as unlocated, never dropped.

export const REVIEW_FINDING_SEVERITIES = ['critical', 'major', 'minor', 'info'] as const

export type ReviewFindingSeverity = (typeof REVIEW_FINDING_SEVERITIES)[number]

export interface ParsedReviewFinding {
  endLine?: number
  explanation: string
  line?: number
  path?: string
  severity: ReviewFindingSeverity
  side: ReviewSide
  title: string
}

const FENCE = /```review-findings[ \t]*\r?\n([\s\S]*?)\r?\n```/g
const MAX_FINDINGS = 200
const MAX_TEXT = 4000

function text(value: unknown): string {
  return typeof value === 'string' ? value.trim().slice(0, MAX_TEXT) : ''
}

function lineNo(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isInteger(value) && value > 0 ? value : undefined
}

function severityOf(value: unknown): ReviewFindingSeverity {
  const lowered = typeof value === 'string' ? value.trim().toLowerCase() : ''

  return (REVIEW_FINDING_SEVERITIES as readonly string[]).includes(lowered)
    ? (lowered as ReviewFindingSeverity)
    : 'info'
}

// A repo-relative path only: absolute, parent-escaping or empty paths cannot
// name a file in this review and leave the finding unlocated.
function repoPath(value: unknown): string | undefined {
  const path = text(value).replace(/\\/g, '/').replace(/^\.\//, '')

  if (!path || path.startsWith('/') || /^[a-z]:/i.test(path) || path.split('/').includes('..')) {
    return undefined
  }

  return path
}

function validate(entry: unknown): null | ParsedReviewFinding {
  if (!entry || typeof entry !== 'object' || Array.isArray(entry)) {
    return null
  }

  const raw = entry as Record<string, unknown>
  const title = text(raw.title)
  const explanation = text(raw.explanation ?? raw.body ?? raw.message)

  if (!title && !explanation) {
    return null
  }

  const path = repoPath(raw.path ?? raw.file)
  const line = path ? lineNo(raw.line) : undefined
  const end = line ? lineNo(raw.endLine ?? raw.end_line) : undefined

  return {
    ...(end && end > line! ? { endLine: end } : {}),
    explanation,
    ...(line ? { line } : {}),
    ...(path ? { path } : {}),
    severity: severityOf(raw.severity),
    side: raw.side === 'old' ? 'old' : 'new',
    title: title || explanation.split('\n')[0].slice(0, 120)
  }
}

export interface ParsedReviewFindings {
  findings: ParsedReviewFinding[]
  /** Entries that were not findings (no title or explanation, wrong type). */
  rejected: number
}

/** The LAST `review-findings` block in `reply` (a re-review supersedes the
 *  earlier one in the same reply), validated. Null when the reply has no
 *  block or the block is not JSON. */
export function parseReviewFindings(reply: string): null | ParsedReviewFindings {
  const blocks = [...reply.matchAll(FENCE)]
  const body = blocks.at(-1)?.[1]

  if (body == null) {
    return null
  }

  let data: unknown

  try {
    data = JSON.parse(body)
  } catch {
    return null
  }

  const entries = Array.isArray(data) ? data : (data as { findings?: unknown } | null)?.findings

  if (!Array.isArray(entries)) {
    return null
  }

  const findings: ParsedReviewFinding[] = []
  let rejected = 0

  for (const entry of entries.slice(0, MAX_FINDINGS)) {
    const finding = validate(entry)

    if (finding) {
      findings.push(finding)
    } else {
      rejected += 1
    }
  }

  return { findings, rejected: rejected + Math.max(0, entries.length - MAX_FINDINGS) }
}
