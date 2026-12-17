import type { SessionInfo } from '@/hermes'
import { normalizeSessionSource, sessionSourceLabel } from '@/lib/session-source'
import { messagingTotalsKey } from '@/store/profile'

/** One platform's sidebar section: its unpinned chats and what the backend says the platform holds. */
export interface MessagingSection {
  sourceId: string
  label: string
  sessions: SessionInfo[]
  total: number
  hasMore: boolean
}

/** Split the separately-fetched messaging slice by platform, newest platform first, rows within a
 *  platform by recency. Per-platform totals (once a Load more resolved them) drive the count and
 *  whether more remain on disk; pinned chats are discounted because the Pinned section shows them. */
export function buildMessagingSections(params: {
  sessions: readonly SessionInfo[]
  totals: Readonly<Record<string, number>>
  scope: string
  truncated: boolean
  isPinned: (row: SessionInfo) => boolean
}): MessagingSection[] {
  if (!params.sessions.length) {
    return []
  }

  const bySource = new Map<string, SessionInfo[]>()
  // Rows this platform owns that the Pinned section is showing instead. The
  // backend's per-platform total counts them, so discount it or "load more"
  // promises rows that will never appear.
  const pinnedBySource = new Map<string, number>()

  for (const session of params.sessions) {
    const sourceId = normalizeSessionSource(session.source)

    if (!sourceId) {
      continue
    }

    if (params.isPinned(session)) {
      pinnedBySource.set(sourceId, (pinnedBySource.get(sourceId) ?? 0) + 1)

      continue
    }

    const list = bySource.get(sourceId) ?? []
    list.push(session)
    bySource.set(sourceId, list)
  }

  return [...bySource.entries()]
    .map(([sourceId, list]) => {
      const ordered = [...list].sort(
        (a, b) => (b.last_active ?? b.started_at ?? 0) - (a.last_active ?? a.started_at ?? 0)
      )
      const known = params.totals[messagingTotalsKey(params.scope, sourceId)]
      const unpinnedKnown = known == null ? null : Math.max(0, known - (pinnedBySource.get(sourceId) ?? 0))
      const total = Math.max(ordered.length, unpinnedKnown ?? 0)

      return {
        // Known exact total → more exist iff total exceeds loaded; otherwise
        // the seed fetch was capped, so assume more until a per-platform load
        // resolves the count.
        hasMore: unpinnedKnown != null ? unpinnedKnown > ordered.length : params.truncated,
        label: sessionSourceLabel(sourceId) ?? sourceId,
        sessions: ordered,
        sourceId,
        total
      }
    })
    .sort(
      (a, b) =>
        (b.sessions[0].last_active ?? b.sessions[0].started_at ?? 0) -
        (a.sessions[0].last_active ?? a.sessions[0].started_at ?? 0)
    )
}
