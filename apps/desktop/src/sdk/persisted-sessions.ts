import { getApiRequestConnection } from '@/api/client'
import { mutateSessionFenced } from '@/api/sessions'
import { hermesApi } from '@/hermes'
import type { PaginatedSessions } from '@/types/hermes'

import type { SessionMutationSnapshot } from '../../../shared/src/session-http-mutations'

import type { PluginProfileRoute } from './profile-request'
import { sessionsHost } from './sessions'

// The plugin SDK's stored-session doors: read and edit sessions in a profile's
// state.db through the owning source's primary REST backend, so neither call
// dials or starts that profile's gateway and neither needs the session open in
// this window. The Chats sidebar follows a write through the sessions.changed
// delta every state.db write already sends, the same path a change made on
// another device takes.

type PersistedArchivedFilter = 'exclude' | 'include' | 'only'

const ARCHIVED_FILTERS: ReadonlySet<string> = new Set<PersistedArchivedFilter>(['exclude', 'include', 'only'])

function assertRoute(route: PluginProfileRoute | null): void {
  if (route && (!route.connectionId.trim() || !route.profile.trim() || !route.targetProfile.trim())) {
    throw new Error('Profile route must include connectionId, profile, and targetProfile')
  }
}

/** One fenced PATCH of a stored session's flags. Keeping the owner profile in
 *  the body (not request.profile) prevents Electron from starting a profile
 *  backend merely to reconcile persisted state. */
async function patchPersistedSession<T>(
  route: PluginProfileRoute | null,
  sessionId: string,
  rawProfile: string,
  flags: Record<string, boolean>
): Promise<T> {
  assertRoute(route)

  const profile = rawProfile.trim()

  if (!profile || !sessionId.trim()) {
    throw new Error('Persisted session updates require a profile and session id')
  }

  // Null keeps the window's v1 route (a remote primary stays remote).
  const scope = { connectionId: route?.connectionId || getApiRequestConnection() }
  const path = `/api/sessions/${encodeURIComponent(sessionId)}`
  const payload = { ...flags, profile }

  return mutateSessionFenced(
    JSON.stringify([scope, sessionId, payload]),
    () =>
      hermesApi<SessionMutationSnapshot>({
        ...scope,
        path: `${path}/mutation-snapshot?profile=${encodeURIComponent(profile)}`
      }),
    identity =>
      hermesApi<T>({
        ...scope,
        path,
        method: 'PATCH',
        body: { ...payload, ...identity }
      })
  )
}

export const persistedSessionsHost = {
  /** Read persisted sessions from a profile's owning source without dialing
   *  that profile's gateway. The source primary opens state.db directly.
   *  `archived` defaults to 'exclude'; 'only' returns archived rows only (the
   *  list endpoint's pinned back-fill is dropped), 'include' returns both. */
  listPersistedSessions: async (
    route: PluginProfileRoute | null,
    options: { archived?: PersistedArchivedFilter; profile: string; limit?: number }
  ): Promise<PaginatedSessions> => {
    assertRoute(route)

    const profile = options.profile.trim()

    if (!profile) {
      throw new Error('Persisted session reads require a profile')
    }

    const archived = options.archived ?? 'exclude'

    if (!ARCHIVED_FILTERS.has(archived)) {
      throw new Error("Persisted session reads accept archived 'exclude', 'include' or 'only'")
    }

    const limit = Math.min(500, Math.max(0, options.limit ?? 200))

    const query = new URLSearchParams({
      limit: String(limit),
      offset: '0',
      min_messages: '0',
      archived,
      order: 'created',
      profile
    })

    const page = await hermesApi<PaginatedSessions>({
      ...(route ? { connectionId: route.connectionId } : {}),
      ...(route?.mode === 'remote' ? { passive: true } : {}),
      path: `/api/profiles/sessions?${query.toString()}`,
      timeoutMs: 60_000
    })

    // The endpoint back-fills pinned live chats past an archived-only page for
    // the sidebar; `total` already counts archived rows only.
    return archived === 'only' ? { ...page, sessions: page.sessions.filter(session => session.archived) } : page
  },

  /** Archive or restore a stored session, the same write as the sidebar's own
   *  Archive: archiving also unpins it. Works for sessions this window never
   *  opened. */
  setPersistedSessionArchived: async (
    route: PluginProfileRoute | null,
    options: { sessionId: string; profile: string; archived: boolean }
  ): Promise<{ ok: boolean }> => {
    const flags: Record<string, boolean> = options.archived ? { archived: true, pinned: false } : { archived: false }
    const result = await patchPersistedSession<{ ok: boolean }>(route, options.sessionId, options.profile, flags)

    if (options.archived) {
      // Pin sync only reads rows it can see, so a local pin left on a chat that
      // is no longer listed would pin it again on restore (archive-actions.ts
      // drops it for the same reason).
      sessionsHost.pin(options.sessionId, false)
    }

    return result
  },

  /** Mutate the durable hidden flag through the source primary. */
  setPersistedSessionHidden: async (
    route: PluginProfileRoute | null,
    options: { sessionId: string; profile: string; hidden: boolean }
  ): Promise<{ ok: boolean; hidden: boolean }> =>
    patchPersistedSession(route, options.sessionId, options.profile, { hidden: options.hidden })
}
