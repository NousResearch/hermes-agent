import { atom } from 'nanostores'

import type { ClientSessionState } from '@/app/types'
import type { ChatMessage } from '@/lib/chat-messages'
import { chatMessageText } from '@/lib/chat-messages/parts'
import { anchorFor, reanchor, type ReviewAnchor, selectionDiffRows } from '@/lib/review-comment-anchors'
import { type ParsedReviewFinding, parseReviewFindings } from '@/lib/review-findings'

import { type ReviewCommentOwner, type ReviewCommentReader, sameReviewCommentOwner } from './review-comments'

// Reviewer findings in the review pane: read from the owning chat's latest
// `review-findings` block, checked against the current diff, shown beside
// the lines they name. Loading them is read-only: nothing is sent, posted or
// queued. A fix goes to the agent only when the user picks one finding and
// asks for it (prepareReviewFindingFix), through the same owner-bound
// re-check the line comments use.

export interface ReviewFinding extends ParsedReviewFinding {
  /** Revision + context of the changed lines it names; absent = unlocated
   *  (no path/line, a file outside this review, or lines not in its diff). */
  anchor?: ReviewAnchor
  /** The marked diff rows it names, as found when it was located. */
  diffRows?: string[]
  id: string
  /** The code it names changed since it was located. */
  stale?: boolean
}

export interface ReviewFindingSet {
  findings: ReviewFinding[]
  owner: ReviewCommentOwner
  rejected: number
  /** The reply the findings came from (message id). */
  source: string
}

export const $reviewFindings = atom<null | ReviewFindingSet>(null)
export const $reviewFindingSelected = atom<null | string>(null)

/** The owning chat's latest reply that carries a findings block: the main
 *  chat's messages for 'main', the tile's own session state otherwise. */
export function latestFindingsReply(
  target: string,
  mainMessages: readonly ChatMessage[],
  states: Record<string, ClientSessionState>
): null | { id: string; text: string } {
  const stored = target.startsWith('tile:') ? target.slice('tile:'.length) : null
  const messages = stored ? Object.values(states).find(state => state.storedSessionId === stored)?.messages : mainMessages

  for (const message of [...(messages ?? [])].reverse()) {
    if (message.role !== 'assistant' || message.pending) {
      continue
    }

    const text = chatMessageText(message)

    if (text.includes('```review-findings')) {
      return { id: message.id, text }
    }
  }

  return null
}

function locate(finding: ParsedReviewFinding, diff: null | string): Pick<ReviewFinding, 'anchor' | 'diffRows'> {
  if (!finding.path || !finding.line || !diff) {
    return {}
  }

  const end = finding.endLine ?? finding.line
  const anchor = anchorFor(diff, finding.side, finding.line, end)

  return anchor ? { anchor, diffRows: selectionDiffRows(diff, finding.side, finding.line, end) } : {}
}

/** Validate the reply's findings and locate each against its file's current
 *  diff. A result that returns after the review moved to another owner is
 *  dropped. Read-only: nothing leaves the pane. */
export async function loadReviewFindings(
  reader: ReviewCommentReader,
  reply: { id: string; text: string } | null
): Promise<void> {
  const owner = reader.owner()
  const parsed = reply ? parseReviewFindings(reply.text) : null

  if (!reply || !parsed) {
    $reviewFindings.set(null)
    $reviewFindingSelected.set(null)

    return
  }

  const paths = [...new Set(parsed.findings.flatMap(finding => (finding.path && finding.line ? [finding.path] : [])))]
  const diffs = new Map(await Promise.all(paths.map(async path => [path, await reader.read(path)] as const)))

  if (!sameReviewCommentOwner(reader.owner(), owner)) {
    return
  }

  const findings = parsed.findings.map((finding, index) => ({
    ...finding,
    ...locate(finding, finding.path ? (diffs.get(finding.path) ?? null) : null),
    id: `${reply.id}:${index}`
  }))

  const previous = $reviewFindingSelected.get()

  $reviewFindings.set({ findings, owner, rejected: parsed.rejected, source: reply.id })

  if (previous && !findings.some(finding => finding.id === previous)) {
    $reviewFindingSelected.set(null)
  }
}

/** The findings on screen when they belong to `owner`, else none. */
export function reviewFindingsFor(set: null | ReviewFindingSet, owner: ReviewCommentOwner): ReviewFinding[] {
  return set && sameReviewCommentOwner(set.owner, owner) ? set.findings : []
}

export function selectReviewFinding(id: null | string): void {
  $reviewFindingSelected.set($reviewFindingSelected.get() === id ? null : id)
}

function findingLocation(finding: ReviewFinding): string {
  if (!finding.anchor || !finding.path) {
    return finding.path
      ? `${finding.path} (not on a changed line in the current diff)`
      : 'not tied to a changed line'
  }

  const { endLine, line, side } = finding.anchor
  const range = endLine !== line ? `${line}-${endLine}` : String(line)

  return `${finding.path}:${range} (${side} ${endLine !== line ? 'lines' : 'line'}${
    finding.stale ? ', outdated: this code changed after the finding was reported' : ''
  })`
}

/** The prompt that asks the agent to fix exactly one finding. */
export function formatReviewFindingFixPrompt(finding: ReviewFinding): string {
  const code = finding.diffRows?.length ? ['  code:', ...finding.diffRows.map(row => `    ${row}`)] : []

  return [
    'Please fix this one review finding. Leave the other review findings alone.',
    '',
    `- [${finding.severity}] ${finding.title}`,
    `  location: ${findingLocation(finding)}`,
    ...code,
    ...(finding.explanation ? [`  explanation: ${finding.explanation}`] : []),
    '',
    'Make the change, then briefly summarize what you changed.'
  ].join('\n')
}

export interface ReviewFindingFix {
  prompt: string
  target: string
}

/** The selected finding, re-checked against its file's current diff, as one
 *  fix request for the chat the review belongs to. Null when nothing is
 *  selected or the review moved to another owner (at the click or during
 *  the re-check). `unreadable` when its file could not be re-read: its old
 *  code would otherwise be quoted as current. */
export async function prepareReviewFindingFix(
  reader: ReviewCommentReader
): Promise<null | ReviewFindingFix | { unreadable: string }> {
  const owner = reader.owner()
  const id = $reviewFindingSelected.get()
  const finding = reviewFindingsFor($reviewFindings.get(), owner).find(item => item.id === id)

  if (!finding) {
    return null
  }

  let checked = finding

  if (finding.anchor && finding.path) {
    const diff = await reader.read(finding.path)

    if (diff === null) {
      return { unreadable: finding.path }
    }

    const next = reanchor(finding.anchor, diff)

    checked = next
      ? { ...finding, anchor: next, stale: false }
      : { ...finding, stale: true }
  }

  if (!sameReviewCommentOwner(reader.owner(), owner)) {
    return null
  }

  const set = $reviewFindings.get()

  if (set && checked !== finding) {
    $reviewFindings.set({ ...set, findings: set.findings.map(item => (item.id === checked.id ? checked : item)) })
  }

  return { prompt: formatReviewFindingFixPrompt(checked), target: reader.target }
}

export function resetReviewFindings(): void {
  $reviewFindings.set(null)
  $reviewFindingSelected.set(null)
}
