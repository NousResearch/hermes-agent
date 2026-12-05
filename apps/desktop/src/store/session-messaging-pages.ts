import { normalizeSessionSource } from '@/lib/session-source'
import type { SessionInfo } from '@/types/hermes'

import { normalizeProfileKey } from './profile'

const recency = (session: SessionInfo): number => session.last_active || session.started_at || 0

/** The oldest recency a capped messaging page still speaks for, or `null` when
 *  the page came back under `limit` and is the whole list.
 *
 *  Taken from the raw page as fetched, never from rows merged in afterwards:
 *  the backend appends pinned chats the page missed (older than its window),
 *  and the refresh carries rows forward from profiles whose read failed, so
 *  the oldest row on the published list can sit far below the real window and
 *  would make every paged-in row look "inside" it. The `limit`-th most recent
 *  row is the window's edge whatever is appended past it. */
export function messagingWindowEdge(page: readonly SessionInfo[] | undefined, limit: number): number | null {
  if (!page || page.length < limit) {
    return null
  }

  return page.map(recency).sort((a, b) => b - a)[limit - 1]
}

/** Reconcile the background messaging seed with rows the user paged in.
 *
 * Every refresh re-reads ONE recency page across all messaging platforms,
 * while "Load more" pages a single platform deeper. A seed that hit its cap
 * is therefore not authoritative for any one platform: a row older than the
 * window's edge (see {@link messagingWindowEdge}) was simply past the page,
 * so its absence proves nothing and it stays (up to that platform's
 * previously loaded count, so displaced rows never grow a section). A missing
 * row newer than the edge really left (deleted, archived, moved elsewhere),
 * so it goes. A `null` edge means the seed was under the cap: it is
 * exhaustive and replaces everything.
 *
 * `scopeProfile` is the profile the seed was fetched for (`'all'` for the
 * unified view): rows of another profile left over from before a profile
 * switch are never carried into this one. Rows match by profile-qualified id
 * and lineage root, since two profiles can hold the same session id. */
export function reconcileMessagingRefresh(
  previous: SessionInfo[],
  incoming: SessionInfo[],
  windowEdge: number | null,
  scopeProfile = 'all'
): SessionInfo[] {
  if (windowEdge === null) {
    return incoming
  }

  const inScope = (session: SessionInfo) =>
    scopeProfile === 'all' || normalizeProfileKey(session.profile) === scopeProfile

  const key = (session: SessionInfo, id: string) => `${normalizeProfileKey(session.profile)}::${id}`
  const preserveSlots = new Map<string | null, number>()
  const incomingIds = new Set(incoming.map(session => key(session, session.id)))
  const incomingLineages = new Set(incoming.map(session => key(session, session._lineage_root_id ?? session.id)))
  const paged: SessionInfo[] = []

  for (const session of previous) {
    if (inScope(session)) {
      const source = normalizeSessionSource(session.source)
      preserveSlots.set(source, (preserveSlots.get(source) ?? 0) + 1)
    }
  }

  for (const session of incoming) {
    const source = normalizeSessionSource(session.source)
    preserveSlots.set(source, Math.max(0, (preserveSlots.get(source) ?? 0) - 1))
  }

  for (const session of previous) {
    if (
      recency(session) > windowEdge ||
      !inScope(session) ||
      incomingIds.has(key(session, session.id)) ||
      incomingLineages.has(key(session, session._lineage_root_id ?? session.id))
    ) {
      continue
    }

    const source = normalizeSessionSource(session.source)
    const slots = preserveSlots.get(source) ?? 0

    if (slots > 0) {
      paged.push(session)
      preserveSlots.set(source, slots - 1)
    }
  }

  return paged.length ? [...incoming, ...paged] : incoming
}
