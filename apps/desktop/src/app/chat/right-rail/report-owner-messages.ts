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
import { profileScopeForSessionOwner, type SessionOwnerScope } from '@/store/session-request-router'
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

/** The runtime slice holding a non-primary chat. A tile names its exact runtime
 *  (else its owner route); otherwise every runtime holding the id must agree on
 *  one backend, since the same stored id on two gateways is two chats. */
function ownerRuntime(
  owner: string,
  states: Record<string, ClientSessionState | undefined>,
  tiles: readonly SessionTile[],
  rotated: Rotated
): null | { scope: SessionOwnerScope; state: ClientSessionState } {
  const tile = tiles.find(candidate => latestSessionId(candidate.storedSessionId, rotated) === owner)
  const bound = tile?.runtimeId ? states[tile.runtimeId] : undefined
  const tileScope: SessionOwnerScope = tile?.ownerRoute ?? tile?.ownerProfile

  if (bound) {
    return { scope: bound.owner ?? tileScope, state: bound }
  }

  let held = Object.values(states).filter(
    (state): state is ClientSessionState => Boolean(state && latestSessionId(state.storedSessionId, rotated) === owner)
  )

  if (tileScope) {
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
 *  runtime; any other chat through its live runtime slice. */
export function useOwnerMessages(sessionId?: string): null | OwnerTranscript {
  const followsFocus = useContext(ReportOwnerFollowsFocus)
  const tabOwner = followsFocus ? undefined : sessionId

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
          const owner = latestSessionId(tabOwner ?? focused, rotated)

          const loaded = (messages: readonly ChatMessage[], scope: SessionOwnerScope): OwnerTranscript => ({
            complete:
              messages.length > 0 &&
              messages !== provisional &&
              !(owner && olderRowsUnloaded(tails, owner, scope, rotated)),
            messages
          })

          const tileFocused = focusIsTile && owner === latestSessionId(focused, rotated)

          if (!owner || (!tileFocused && owner === latestSessionId(selected, rotated))) {
            return loaded(primary, activeRuntime ? states[activeRuntime]?.owner : undefined)
          }

          const runtime = ownerRuntime(owner, states, tiles, rotated)

          return runtime && loaded(runtime.state.messages, runtime.scope)
        }
      ),
    [tabOwner]
  )

  return useStore($owned)
}
