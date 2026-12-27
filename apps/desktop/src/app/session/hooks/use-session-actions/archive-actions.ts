import { useCallback } from 'react'

import { getApiRequestProfile } from '@/api/client'
import { mutateSessionHttp } from '@/api/sessions'
import { archiveEnabled } from '@/app/chat/sidebar/sidebar-actions'
import type { SessionInfo } from '@/hermes'
import { setSessionArchived } from '@/hermes'
import { translateNow, useI18n } from '@/i18n'
import { connectionScopeSuffix } from '@/lib/connection-scoped'
import { type ArchiveUndoEntry, forgetArchivedSession, rememberArchivedSession, undoArchiveEntry } from '@/store/archive-undo'
import { currentGatewaySwitchToken, isCurrentGatewaySwitch } from '@/store/gateway-switch'
import { $pinnedSessionIds, pinSession } from '@/store/layout'
import { clearNotifications, notify, notifyError } from '@/store/notifications'
import { readPinIntents, restoreInactivePin, withoutPinIntent } from '@/store/pinned-sessions'
import { $profiles, resolveActiveSourceOwnerRoute } from '@/store/profile'
import { $connection, sessionPinId } from '@/store/session'
import { capturePinEdits, forgetPinSyncState } from '@/store/session-pin-sync'
import {
  beginSessionMutation,
  endSessionMutation,
  releaseOwnedTombstones,
  tombstoneSessions,
  untombstoneSessions
} from '@/store/session-removal'
import { sessionOwnerRouteFromRow } from '@/store/session-request-router'
import { closeSessionTile, dropSessionState } from '@/store/session-states'
import { forgetSessionUnread } from '@/store/session-unread'
import { $archivedSessions, reloadOpenArchivedView } from '@/store/sidebar-archive'

import type { FreshSessionDraftOptions } from './fresh-draft-options'
import type { SessionActionsOptions } from './options'
import {
  dropListedSession,
  findListedSession,
  type ListedSessionSlice,
  resolveSessionProfile,
  resolveStoredSession,
  restoreListedSession,
  sessionMatchesStoredId
} from './utils'

type ArchiveActionOptions = Pick<
  SessionActionsOptions,
  'runtimeIdByStoredSessionIdRef' | 'selectedStoredSessionIdRef' | 'sessionStateByRuntimeIdRef'
> & {
  /** Drop to a fresh draft when the archived session was the one on screen. */
  startFreshSessionDraft: (options?: boolean | FreshSessionDraftOptions) => void
}

interface ArchiveTarget {
  archived: SessionInfo | undefined
  profile: string | undefined
  stampedProfile: string | undefined
}

/** A row whose stamped profile already names its backend needs no lookup:
 *  archive synchronously so the sidebar and the in-flight mutation claim update
 *  before any backend round-trip. */
function stampedArchiveTarget(known: SessionInfo): ArchiveTarget | undefined {
  const stampedProfile = known.profile?.trim()

  return stampedProfile ? { archived: known, profile: stampedProfile, stampedProfile } : undefined
}

/** Resolve the row and owning profile an archive should route by. An id-only
 *  archive can resolve outside Recents; keep that row for Undo, but never
 *  surface a hidden session or an internal child in the sidebar. */
async function resolveArchiveTarget(storedSessionId: string, known: SessionInfo | undefined): Promise<ArchiveTarget> {
  const stampedProfile = known?.profile?.trim()
  const resolved = stampedProfile ? undefined : await resolveStoredSession(storedSessionId)
  const profile = stampedProfile || resolved?.profile?.trim() || undefined
  const archived = known ?? (resolved?.hidden || resolved?.is_internal_child ? undefined : resolved)

  return { archived, profile, stampedProfile }
}

/** Ambiguous profile rows cannot be routed: refuse rather than guess a backend. */
function archiveOwnerIsAmbiguous(
  listed: { session: SessionInfo; slice: ListedSessionSlice } | undefined,
  stampedProfile: string | undefined,
  profile: string | undefined
): boolean {
  return Boolean(
    listed && !stampedProfile && !profile?.trim() && $profiles.get().filter(item => item.name.trim()).length > 1
  )
}

/** Where Undo puts the pin back, when a plugin opted into it. The view may have moved on by then. */
function undoPin(
  archived: SessionInfo | undefined,
  id: string,
  index: number,
  profile: string | undefined
): ArchiveUndoEntry['pin'] {
  if (!archiveEnabled('undo') || (index < 0 && !archived?.pinned)) {
    return undefined
  }

  return {
    id,
    index,
    scope: connectionScopeSuffix($connection.get(), false),
    owner: sessionOwnerRouteFromRow(archived) ?? resolveActiveSourceOwnerRoute(profile || 'default') ?? profile
  }
}

/** Undo the optimistic hide when the archive RPC failed (or was superseded). */
function rollbackArchivedLocally(
  archived: SessionInfo | undefined,
  listed: { session: SessionInfo; slice: ListedSessionSlice } | undefined,
  archivedIds: Array<null | string | undefined>,
  previousPinned: string[],
  profile: string | undefined
): void {
  if (archived) {
    restoreListedSession(archived, listed?.slice)
  }

  untombstoneSessions(archivedIds, archived ?? profile)
  withoutPinIntent(() => $pinnedSessionIds.set(previousPinned))
}

// Archive + restore live together because both sides of the undo toast share
// the same row/owner plumbing, and both are called from more than one surface
// (row menu, hotkey, Archived view).
export function useArchiveActions({
  runtimeIdByStoredSessionIdRef,
  selectedStoredSessionIdRef,
  sessionStateByRuntimeIdRef,
  startFreshSessionDraft
}: ArchiveActionOptions) {
  const { t } = useI18n()
  const copy = t.desktop

  // Archived rows (Archived view, search hits) dispatch here through the row
  // menu's archive verb (#98813); `row` stands in for a cold archive cache.
  // Like Settings → Archived Chats: flip the flag off, drop the archived-view
  // row, and resurface the session in the sidebar without a full refresh.
  const unarchiveSession = useCallback(
    async (storedSessionId: string, ownerRow?: SessionInfo, pin?: ArchiveUndoEntry['pin']) => {
      const switchToken = currentGatewaySwitchToken()
      const archived = ownerRow ?? $archivedSessions.get().find(s => sessionMatchesStoredId(s, storedSessionId))
      const profile = archived?.profile?.trim() || (await resolveSessionProfile(storedSessionId))

      // The lookup above can outlive a Settings gateway switch; a restore for
      // the outgoing backend must not ride the new connection.
      if (!isCurrentGatewaySwitch(switchToken)) {
        return false
      }

      try {
        if (pin) {
          // Archive unpins on the server. Restore both fields before publishing the row to pin sync.
          await mutateSessionHttp(storedSessionId, 'PATCH', { archived: false, pinned: true }, pin.owner)
          if (pin.scope !== connectionScopeSuffix($connection.get(), false)) {
            if (pin.index >= 0) {
              restoreInactivePin(pin.scope, pin.id, pin.index)
            }
            return true
          }
        } else {
          await setSessionArchived(storedSessionId, false, sessionOwnerRouteFromRow(archived) ?? profile)
        }

        if (!isCurrentGatewaySwitch(switchToken)) {
          return false
        }

        // Restored, however it was asked for: a stale undo entry for this chat
        // must not fire a second restore later. Only the matching gateway/
        // profile copy is retired — another backend can hold the same id.
        forgetArchivedSession(storedSessionId, archived)

        // Drop the archived-view row first so the view reflects the restore
        // even when the session cannot be re-listed below (e.g. it belongs to
        // a profile the current query does not cover).
        $archivedSessions.set(
          $archivedSessions.get().filter(session => !sessionMatchesStoredId(session, storedSessionId))
        )

        if (archived) {
          // Lift any optimistic eviction so the grouped tree shows it again,
          // and re-list through the slice router so a messaging/cron row lands
          // back in its own list, not the sessions one.
          untombstoneSessions([storedSessionId, archived.id, archived._lineage_root_id], archived)
          restoreListedSession({ ...archived, archived: false, ...(pin && { pinned: true }), ...(profile ? { profile } : {}) })
        }
        if (pin && pin.index >= 0) {
          withoutPinIntent(() => pinSession(pin.id, pin.index))
        }

        // Clear the archive toast only once the restore landed: a temporary
        // failure keeps it (and the undo entry) available for a retry.
        clearNotifications()
        notify({ durationMs: 2_000, kind: 'success', message: copy.restored })

        return true
      } catch (err) {
        if (!isCurrentGatewaySwitch(switchToken)) {
          return false
        }

        notifyError(err, copy.unarchiveFailed)

        return false
      }
    },
    [copy]
  )

  const archiveSession = useCallback(
    async (storedSessionId: string, ownerRow?: SessionInfo) => {
      const switchToken = currentGatewaySwitchToken()
      clearNotifications()

      const listed = findListedSession(storedSessionId)
      const known = ownerRow ?? listed?.session
      const { archived, profile, stampedProfile } =
        (known && stampedArchiveTarget(known)) ?? (await resolveArchiveTarget(storedSessionId, known))

      // The lookup above can straddle a Settings gateway switch: the row it
      // resolved belongs to the outgoing backend, so a late continuation must
      // not touch the new gateway's lists or publish its Undo toast.
      if (!isCurrentGatewaySwitch(switchToken)) {
        return
      }

      if (archiveOwnerIsAmbiguous(listed, stampedProfile, profile)) {
        notifyError(new Error('Session ownership could not be resolved'), copy.archiveFailed)

        return
      }

      const wasSelected = selectedStoredSessionIdRef.current === storedSessionId
      const previousPinned = $pinnedSessionIds.get()
      // Pins are keyed on the durable lineage-root id; the stored id may be the
      // live tip after compression. Drop both so the pin can't linger.
      const archivedPinId = archived ? sessionPinId(archived) : storedSessionId
      const pinIndex = previousPinned.findIndex(id => id === archivedPinId || id === storedSessionId)
      const pin = undoPin(archived, archivedPinId, pinIndex, profile)
      const archivedIds = [storedSessionId, archived?.id, archived?._lineage_root_id]

      const archiveRoute = sessionOwnerRouteFromRow(archived)
      const archivePinEdits = capturePinEdits({
        ...archived,
        connection_id: archiveRoute?.connectionId ?? archived?.connection_id,
        id: storedSessionId,
        profile: archiveRoute?.profile ?? (profile || getApiRequestProfile() || undefined)
      } as SessionInfo)

      // Soft-hide: drop from every sidebar slice immediately, keep the data.
      dropListedSession(storedSessionId)
      tombstoneSessions(archivedIds, archived ?? profile)
      const mutationLease = beginSessionMutation(archivedIds)
      withoutPinIntent(() =>
        $pinnedSessionIds.set(previousPinned.filter(id => id !== storedSessionId && id !== archivedPinId))
      )

      if (wasSelected) {
        startFreshSessionDraft(true)
      }

      try {
        await setSessionArchived(storedSessionId, true, archiveRoute ?? profile)

        // A gateway switch during the RPC already wiped every binding to the
        // outgoing backend; this archive's continuation stays silent on the
        // new one rather than re-seeding Undo with an unrouteable entry.
        if (!isCurrentGatewaySwitch(switchToken)) {
          return
        }

        reloadOpenArchivedView()
        // The archive carried pinned=false: an older pin still journaled for this chat is settled.
        // A newer edit or a same-id chat of another profile keeps its own.
        const journaled = readPinIntents()
        archivedIds
          .filter((id): id is string => Boolean(id))
          .filter(id => {
            const edit = journaled[id]

            return !edit || (edit.rev === archivePinEdits.intents[id]?.rev && archivePinEdits.matches(edit))
          })
          .forEach(id => forgetPinSyncState(id, archivePinEdits))
        // Archived rows never reach the sidebar, so their persisted unread can
        // only rot. Dropped after the RPC so a failed archive keeps it.
        forgetSessionUnread(archivedIds, profile)
        // An archived session is hidden from the sidebar; its tile must go too.
        const tiledRuntimeId = runtimeIdByStoredSessionIdRef.current.get(storedSessionId)
        closeSessionTile(storedSessionId)

        if (tiledRuntimeId) {
          runtimeIdByStoredSessionIdRef.current.delete(storedSessionId)
          sessionStateByRuntimeIdRef.current.delete(tiledRuntimeId)
          dropSessionState(tiledRuntimeId)
        }

        // Keep the archived chat restoreable for a beat: the toast's Undo and
        // ⌘Z both pop this entry and run the ordinary unarchive path. The
        // handle pins the toast to this exact archive request, so a later
        // same-id archive on another connection cannot hijack it.
        const handle = rememberArchivedSession({ row: archived, sessionId: storedSessionId, pin })

        notify({
          action: {
            label: translateNow('notifications.actions.undoArchive'),
            onClick: () => {
              // One operation for both entry points: a failed restore keeps
              // the entry (and this toast) available for a retry.
              void undoArchiveEntry(handle, unarchiveSession)
            }
          },
          durationMs: 5_000,
          kind: 'success',
          message: copy.archived
        })
      } catch (err) {
        if (!isCurrentGatewaySwitch(switchToken)) {
          // A gateway switch already wiped every binding to the outgoing
          // backend, so the rollback's list and pin repaint would land on the
          // new one. The removal markers this request armed are still its own:
          // leaving them hides a chat the backend never archived once the user
          // returns to that gateway.
          releaseOwnedTombstones(archivedIds, mutationLease, archived ?? profile)

          return
        }

        rollbackArchivedLocally(archived, listed, archivedIds, previousPinned, profile)
        notifyError(err, copy.archiveFailed)
      } finally {
        // Ownership-scoped: a same-id archive started on the next gateway after
        // a switch keeps its own in-flight claim.
        endSessionMutation(archivedIds, mutationLease)
      }
    },
    [
      copy,
      runtimeIdByStoredSessionIdRef,
      selectedStoredSessionIdRef,
      sessionStateByRuntimeIdRef,
      startFreshSessionDraft,
      unarchiveSession
    ]
  )

  return { archiveSession, unarchiveSession }
}
