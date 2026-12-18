import type { ReactNode } from 'react'

import type { SessionInfo, SessionSearchMatch } from '@/hermes'

import { sessionOwnerKey } from './simplified-session-identity'

/** Splits a message excerpt into plain-text runs and `<mark>` runs. Everything stays a React text
 *  node, so literal markers or HTML inside a message are shown as written, never parsed. Spans are
 *  sorted and an overlapping or out-of-range one is skipped. */
export function excerptParts(text: string, spans: readonly (readonly [number, number])[]): ReactNode[] {
  const parts: ReactNode[] = []
  let at = 0

  for (const [start, end] of [...spans].sort((a, b) => a[0] - b[0])) {
    if (start < at || end > text.length || start >= end) {
      continue
    }

    if (start > at) {
      parts.push(text.slice(at, start))
    }

    parts.push(<mark key={start}>{text.slice(start, end)}</mark>)
    at = end
  }

  if (at < text.length) {
    parts.push(text.slice(at))
  }

  return parts
}

// Why a row matched comes from the current search only: a loaded row that replaces its hit takes the
// hit's match (keyed like the row merge, so `local` and an untagged hit are one chat), and a cached row
// (a pin write, the loaded list) never keeps one from an earlier query.
export function withSearchMatch(
  row: SessionInfo,
  matches: ReadonlyMap<string, SessionSearchMatch>,
  ambientOwner: string | undefined
): SessionInfo {
  const match = matches.get(sessionOwnerKey(row, row.id, ambientOwner))

  if (match) {
    return row.search_match === match ? row : { ...row, search_match: match }
  }

  return row.search_match ? { ...row, search_match: undefined } : row
}

/** Only a search list explains why a chat matched, and only a message hit needs an excerpt. */
export function searchExcerptMatch(searching: boolean, row: SessionInfo): SessionSearchMatch | undefined {
  const match = row.search_match

  return searching && match?.kind === 'message' && match.text?.trim() ? match : undefined
}

/** The row button's description: the excerpt when the row shows one. */
export function excerptDescribedBy(match: SessionSearchMatch | undefined, id: string): string | undefined {
  return match ? id : undefined
}

/** The words a message-only search hit matched, under its title. Title and id hits need no line:
 *  the title already shows what matched. */
export function SearchMatchExcerpt({ id, match }: { id: string; match?: SessionSearchMatch }) {
  if (match?.kind !== 'message' || !match.text?.trim()) {
    return null
  }

  return (
    <p className="portal-session-excerpt" data-slot="session-search-excerpt" id={id}>
      {excerptParts(match.text, match.spans ?? [])}
    </p>
  )
}
