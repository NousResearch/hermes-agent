import { useStore } from '@nanostores/react'
import { computed } from 'nanostores'
import { createContext, useContext, useMemo } from 'react'

import { PRIMARY_SESSION_VIEW } from '@/app/chat/session-view'
import { $provisionalTranscript } from '@/app/session/hooks/use-session-actions/provisional-transcript'
import type { ClientSessionState } from '@/app/types'
import type { ChatMessage } from '@/lib/chat-messages/types'
import { $rotatedSessionIds, latestSessionId } from '@/store/preview-ownership'
import { $activeSessionId, $selectedStoredSessionId } from '@/store/session'
import { $focusedSessionIsTile, $focusedStoredSessionId } from '@/store/session-focus'
import {
  profileScopeForSessionOwner,
  sessionOwnerMatchesRoute,
  type SessionOwnerRoute,
  type SessionOwnerScope
} from '@/store/session-request-router'
import { $sessionStates, $sessionTiles, type SessionTile } from '@/store/session-states'
import { $transcriptTailBySessionId, type TranscriptTailState } from '@/store/transcript-tail'

/** The owning chat's loaded transcript. `complete` is false while it is empty
 *  (loading, released), shown from the display-only tail cache, or its tail
 *  page left older rows unloaded, so a source missing from it may still have
 *  been read. */
export interface OwnerTranscript {
  complete: boolean
  messages: readonly ChatMessage[]
}

/** True inside a pinned preview tab: it renders in every chat, so its reads
 *  belong to the focused chat, not the one it was opened in. */
export const ReportOwnerFollowsFocus = createContext(false)

/** The exact owner of the preview tab a report renders in (its stamped
 *  connection and profile). `null`: a chat's tab that recorded no owner route
 *  it can vouch for, whose evidence is therefore unknown. Undefined outside a
 *  preview tab. */
export const ReportOwnerRoute = createContext<null | SessionOwnerRoute | undefined>(undefined)

type Rotated = Parameters<typeof latestSessionId>[1]

/** `[connectionId, profile, storedId]` a tail-paging key names; a bare (unscoped) key names no owner. */
function tailKeyParts(key: string): [connection: null | string, profile: null | string, stored: string] {
  if (key.startsWith('[')) {
    try {
      const parsed = JSON.parse(key)

      if (Array.isArray(parsed) && typeof parsed[2] === 'string') {
        return [String(parsed[0] ?? ''), String(parsed[1] ?? ''), parsed[2]]
      }
    } catch {
      // fall through: an unparseable key is treated as unscoped
    }
  }

  return [null, null, key]
}

/** Could this tail key belong to `scope`? Unknown scopes and unscoped keys
 *  match (unknown stays partial, never "none"); a known owner only its own. */
function tailKeyOwnedBy(connection: null | string, profile: null | string, scope: SessionOwnerScope): boolean {
  const owner = profileScopeForSessionOwner(scope)

  if (!owner || connection === null) {
    return true
  }

  if (typeof owner === 'string') {
    return profile === owner
  }

  return connection === (owner.connectionId ?? '') && profile === (owner.profile || 'default')
}

function olderRowsUnloaded(
  tails: Record<string, TranscriptTailState>,
  owner: string,
  scope: SessionOwnerScope,
  rotated: Rotated
): boolean {
  return Object.entries(tails).some(([key, tail]) => {
    const [connection, profile, stored] = tailKeyParts(key)

    return (
      tail.possiblyTruncated &&
      latestSessionId(stored, rotated) === owner &&
      tailKeyOwnedBy(connection, profile, scope)
    )
  })
}

const scopeKey = (scope: SessionOwnerScope) => JSON.stringify(profileScopeForSessionOwner(scope) ?? null)

type States = Record<string, ClientSessionState | undefined>

function holding(owner: string, states: States, rotated: Rotated): ClientSessionState[] {
  return Object.values(states).filter((state): state is ClientSessionState =>
    Boolean(state && latestSessionId(state.storedSessionId, rotated) === owner)
  )
}

/** The runtime slice holding a non-primary chat. An exact owner route (the
 *  tab's own) admits only runtimes positively on that backend; a tile names its
 *  exact runtime (else its owner route); otherwise every runtime holding the id
 *  must agree on one backend, since the same stored id on two gateways is two
 *  chats. */
function ownerRuntime(
  owner: string,
  states: States,
  tiles: readonly SessionTile[],
  rotated: Rotated,
  route: SessionOwnerRoute | undefined
): null | { scope: SessionOwnerScope; state: ClientSessionState } {
  const tile = tiles.find(candidate => latestSessionId(candidate.storedSessionId, rotated) === owner)
  const bound = tile?.runtimeId ? states[tile.runtimeId] : undefined
  const tileScope: SessionOwnerScope = tile?.ownerRoute ?? tile?.ownerProfile

  if (bound && (!route || sessionOwnerMatchesRoute(bound.owner, route))) {
    return { scope: bound.owner ?? tileScope, state: bound }
  }

  let held = holding(owner, states, rotated)

  if (route) {
    held = held.filter(state => sessionOwnerMatchesRoute(state.owner, route))
  } else if (tileScope) {
    held = held.filter(state => scopeKey(state.owner) === scopeKey(tileScope))
  } else if (new Set(held.map(state => scopeKey(state.owner))).size > 1) {
    return null
  }

  // Two runtimes can hold one chat on one backend (a cold resume beside a tile): the fuller transcript wins.
  const best = held.reduce<ClientSessionState | null>(
    (fullest, state) => (!fullest || state.messages.length > fullest.messages.length ? state : fullest),
    null
  )

  return best && { scope: best.owner ?? tileScope, state: best }
}

/** The transcript of the chat that owns a preview tab, or `null` when that
 *  chat's transcript is not loaded here (its reads are unknown, not none).
 *  A loaded one is `complete` only when non-empty, authoritative (not a cache
 *  paint) and fully paged in on its own backend.
 *
 *  Preview panes sit beside chat tiles, outside any tile's session view, so the
 *  owner is the tab's stored session id; a tab with none (opened on a fresh
 *  draft) or a pinned one belongs to the drawer showing it: the focused chat.
 *  Both follow compression rotations as they land. The primary chat is read
 *  through its view (which covers an unsent draft); a tile through its exact
 *  runtime; any other chat through its live runtime slice.
 *
 *  A stored id names a chat only on one backend: two gateways or profiles can
 *  each hold a chat with the same id. `ownerRoute`, the tab's exact owner,
 *  admits only a transcript positively on that backend (an unknown owner never
 *  matches). Without it, a tab's id held on more than one backend is
 *  ambiguous, so its reads are unknown rather than another chat's. A `null`
 *  route (a tab with no owner route it can vouch for) reads nothing at all: no
 *  loaded transcript can be shown to be its chat's. */
export function useOwnerMessages(sessionId?: string, ownerRoute?: null | SessionOwnerRoute): null | OwnerTranscript {
  const followsFocus = useContext(ReportOwnerFollowsFocus)
  const tabOwner = followsFocus ? undefined : sessionId
  const unrouted = tabOwner !== undefined && ownerRoute === null
  // Held as plain values so a new route object naming the same owner keeps the store.
  const routeConnection = tabOwner ? ownerRoute?.connectionId : undefined
  const routeProfile = ownerRoute ? (ownerRoute.targetProfile ?? ownerRoute.profile) : ''

  const $owned = useMemo(
    () =>
      computed(
        [
          $sessionStates,
          PRIMARY_SESSION_VIEW.$messages,
          $selectedStoredSessionId,
          $focusedStoredSessionId,
          $rotatedSessionIds,
          $transcriptTailBySessionId,
          $sessionTiles,
          $focusedSessionIsTile,
          $activeSessionId,
          $provisionalTranscript
        ],
        (
          states,
          primary,
          selected,
          focused,
          rotated,
          tails,
          tiles,
          focusIsTile,
          activeRuntime,
          provisional
        ): null | OwnerTranscript => {
          if (unrouted) {
            return null
          }

          const owner = latestSessionId(tabOwner ?? focused, rotated)
          const route =
            routeConnection === undefined ? undefined : { connectionId: routeConnection, profile: routeProfile }

          const loaded = (messages: readonly ChatMessage[], scope: SessionOwnerScope): OwnerTranscript => ({
            complete:
              messages.length > 0 &&
              messages !== provisional &&
              !(owner && olderRowsUnloaded(tails, owner, scope, rotated)),
            messages
          })

          const tileFocused = focusIsTile && owner === latestSessionId(focused, rotated)

          if (!owner || (!tileFocused && owner === latestSessionId(selected, rotated))) {
            const primaryOwner = activeRuntime ? states[activeRuntime]?.owner : undefined

            if (!tabOwner || !owner) {
              return loaded(primary, primaryOwner)
            }

            if (route) {
              if (sessionOwnerMatchesRoute(primaryOwner, route)) {
                return loaded(primary, primaryOwner)
              }
            } else {
              const backends = new Set(
                [primaryOwner, ...holding(owner, states, rotated).map(state => state.owner)].map(scopeKey)
              )

              return backends.size > 1 ? null : loaded(primary, primaryOwner)
            }
          }

          const runtime = ownerRuntime(owner, states, tiles, rotated, route)

          return runtime && loaded(runtime.state.messages, runtime.scope)
        }
      ),
    [routeConnection, routeProfile, tabOwner, unrouted]
  )

  return useStore($owned)
}
