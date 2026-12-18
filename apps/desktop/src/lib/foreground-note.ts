import type { ComposerAttachment } from '@/store/composer'

export interface ForegroundNoteExcerpt {
  after: string
  before: string
  selection: string
  source: string
  truncated: boolean
}

export type ForegroundNoteFailure =
  | 'ambiguous'
  | 'changed'
  | 'locked'
  | 'no-selection'
  | 'not-notes'
  | 'unavailable'
  | 'unsupported'

/** A fence longer than any backtick run inside the text, so note content cannot close it. */
function fenceFor(text: string): string {
  const longest = Math.max(0, ...(text.match(/`+/g) ?? []).map(run => run.length))

  return '`'.repeat(Math.max(3, longest + 1))
}

/**
 * The exact text that travels with the message: the source label, then the
 * reviewed excerpt with the selection marked. Built once, when the user
 * attaches it, from the frozen excerpt — never re-read at send time.
 */
export function noteExcerptPromptText(excerpt: ForegroundNoteExcerpt): string {
  const body = [
    excerpt.before ? `${excerpt.truncated ? '\u2026' : ''}${excerpt.before}` : '',
    '<<<selected>>>',
    excerpt.selection,
    '<<<end selected>>>',
    excerpt.after ? `${excerpt.after}${excerpt.truncated ? '\u2026' : ''}` : ''
  ]
    .filter(Boolean)
    .join('\n')

  const fence = fenceFor(body)

  return `Selected text from ${excerpt.source} (read-only excerpt; nearby text included for context):\n${fence}note\n${body}\n${fence}`
}

function shortHash(text: string): string {
  let hash = 2166136261

  for (let i = 0; i < text.length; i += 1) {
    hash ^= text.charCodeAt(i)
    hash = Math.imul(hash, 16777619)
  }

  return (hash >>> 0).toString(36)
}

export function noteAttachmentFromExcerpt(excerpt: ForegroundNoteExcerpt): ComposerAttachment {
  const refText = noteExcerptPromptText(excerpt)
  const preview = excerpt.selection.replace(/\s+/g, ' ').trim()

  return {
    detail: preview.length > 80 ? `${preview.slice(0, 79)}\u2026` : preview,
    id: `note:${shortHash(refText)}`,
    kind: 'note',
    label: excerpt.source,
    refText
  }
}
