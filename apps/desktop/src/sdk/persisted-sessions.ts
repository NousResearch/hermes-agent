import { getApiRequestConnection } from '@/api/client'
import { mutateSessionFenced } from '@/api/sessions'
import { hermesApi } from '@/hermes'
import { $pinnedSessionIds } from '@/store/layout'
import { readPinIntents, withoutPinIntent } from '@/store/pinned-sessions'
import { requestFreshSession } from '@/store/profile'
import { $selectedStoredSessionId, ownerLookupSessionRows, sessionMatchesStoredId, sessionPinId } from '@/store/session'
import { capturePinEdits, forgetPinSyncState } from '@/store/session-pin-sync'
import { $sessionTiles, closeSessionTile } from '@/store/session-states'
import type { PaginatedSessions, SessionInfo } from '@/types/hermes'

import type { SessionMutationSnapshot } from '../../../shared/src/session-http-mutations'

import type { PluginProfileRoute } from './profile-request'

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
   *  Archive: archiving also unpins it and closes it in this window (its tile,
   *  or the main chat drops to a fresh draft). Works for sessions this window
   *  never opened. */
  setPersistedSessionArchived: async (
    route: PluginProfileRoute | null,
    options: { sessionId: string; profile: string; archived: boolean }
  ): Promise<{ ok: boolean }> => {
    if (!options.archived) {
      return patchPersistedSession<{ ok: boolean }>(route, options.sessionId, options.profile, { archived: false })
    }

    const sessionId = options.sessionId.trim()
    const row = ownerLookupSessionRows().find(session => sessionMatchesStoredId(session, sessionId))
    // Pins are keyed on the lineage-root id; the stored id may be the live tip.
    const ids = [...new Set([sessionId, row?.id, row?._lineage_root_id, row && sessionPinId(row)])].filter(
      (id): id is string => Boolean(id)
    )

    // Captured before the write, like archive-actions.ts: only a pin edit that
    // was already journaled then is this archive's to settle.
    const pinEdits = capturePinEdits({
      ...row,
      connection_id: route?.connectionId ?? row?.connection_id,
      id: sessionId,
      profile: options.profile.trim() || row?.profile
    } as SessionInfo)

    const result = await patchPersistedSession<{ ok: boolean }>(route, options.sessionId, options.profile, {
      archived: true,
      pinned: false
    })

    // The write carried pinned=false, so the server already agrees: drop the
    // local pin without journaling an unpin. Pin sync only reads rows it can
    // see, so a pin left on a chat that is no longer listed would pin it again
    // on restore.
    withoutPinIntent(() => $pinnedSessionIds.set($pinnedSessionIds.get().filter(id => !ids.includes(id))))
    // An older pin still journaled for this chat is settled too, or its PATCH
    // could land after the archive and bring the chat back pinned on restore.
    // A newer edit, or a same-id chat of another profile, keeps its own.
    const journaled = readPinIntents()
    ids
      .filter(id => {
        const edit = journaled[id]

        return !edit || (edit.rev === pinEdits.intents[id]?.rev && pinEdits.matches(edit))
      })
      .forEach(id => forgetPinSyncState(id, pinEdits))

    // The sidebar follows through sessions.changed, but that never closes a
    // chat on screen: close its tile, and drop the main chat to a fresh draft
    // when it was the one archived (archive-actions.ts does both).
    const tiled = new Set($sessionTiles.get().map(tile => tile.storedSessionId))
    ids.filter(id => tiled.has(id)).forEach(id => closeSessionTile(id))

    const selected = $selectedStoredSessionId.get()

    if (selected && ids.includes(selected)) {
      requestFreshSession()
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
