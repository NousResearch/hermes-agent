// Pure derivation for the assistant message's "N files changed" card: fold a
// turn's file-edit tool parts into one row per file. No React/DOM.

import {
  countDiffLineStats,
  fileEditBasename,
  fileEditDiskPath,
  fileEditPath,
  inlineDiffFromResult,
  isFileEditTool,
  parseMaybeObject
} from '@/components/assistant-ui/tool/fallback-model'
import { stripDiffFileHeaders } from '@/lib/diff-headers'
import { type ToolResultMetadata, toolResultRecord } from '@/lib/tool-result-metadata'

export interface ChangedFile {
  added: number
  /** Full path on the machine the tool ran on. */
  diskPath: string
  /** Ordered unified diff chunks collected across edits to this file in the turn. */
  diffs: string[]
  /** Basename, for the row label. */
  name: string
  /** Path exactly as the tool reported it (absolute or repo-relative). */
  path: string
  /** An edit ran on another machine (`device`), so the path is not the chat's own file. */
  elsewhere?: true
  removed: number
}

interface ChangedFilePart {
  toolResultMetadata?: ToolResultMetadata
  args?: unknown
  result?: unknown
  toolName?: unknown
  type?: unknown
}

/**
 * Join multiple unified diff chunks for the same file into one renderable diff.
 * Keeps the first chunk intact and strips leading file-header preambles from
 * subsequent chunks so `FileDiffPanel`'s hunk parser does not mistake later
 * `---`/`+++` headers for context lines inside an open hunk.
 */
export function combineChangedFileDiffs(diffs: readonly string[]): string {
  const nonEmpty = diffs.map(chunk => chunk.trimEnd()).filter(chunk => chunk.trim().length > 0)

  if (nonEmpty.length === 0) {
    return ''
  }

  if (nonEmpty.length === 1) {
    return nonEmpty[0]
  }

  const [first, ...rest] = nonEmpty
  const bodies = rest.map(chunk => stripDiffFileHeaders(chunk).trimEnd()).filter(chunk => chunk.trim().length > 0)

  return [first, ...bodies].join('\n')
}

/**
 * One row per file the turn edited, in first-touched order, with the +/- of
 * every edit to that file summed and its unified diff chunks preserved in order.
 * Only landed edits with a diff count: a call still running has no result, and a
 * failed one changed nothing.
 */
export function deriveChangedFiles(parts: readonly unknown[]): ChangedFile[] {
  const byPath = new Map<string, ChangedFile>()

  for (const raw of parts) {
    const part = (raw ?? {}) as ChangedFilePart

    if (part.type !== 'tool-call' || typeof part.toolName !== 'string' || !isFileEditTool(part.toolName)) {
      continue
    }

    const result = toolResultRecord(part)
    const diff = inlineDiffFromResult(result)

    if (!diff) {
      continue
    }

    const args = parseMaybeObject(part.args)
    const path = fileEditPath(args, result)

    if (!path) {
      continue
    }

    const stats = countDiffLineStats(diff)
    const elsewhere = typeof args.device === 'string' && args.device !== '' && args.device !== 'agent'
    const existing = byPath.get(path)

    if (existing) {
      existing.added += stats.added
      existing.removed += stats.removed
      existing.diffs.push(diff)
      if (elsewhere) {
        existing.elsewhere = true
      }
    } else {
      byPath.set(path, {
        added: stats.added,
        diskPath: fileEditDiskPath(args, result),
        diffs: [diff],
        ...(elsewhere && { elsewhere: true }),
        name: fileEditBasename(path),
        path,
        removed: stats.removed
      })
    }
  }

  return [...byPath.values()]
}
