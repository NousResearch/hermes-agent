import { useCallback } from 'react'

import type { SessionInfo } from '@/hermes'
import { setSessionArchived } from '@/hermes'
import { translateNow, useI18n } from '@/i18n'
import { forgetArchivedSession, rememberArchivedSession, undoArchiveEntry } from '@/store/archive-undo'
import { $pinnedSessionIds } from '@/store/layout'
import { clearNotifications, notify, notifyError } from '@/store/notifications'
import { $profiles } from '@/store/profile'
import { sessionPinId } from '@/store/session'
import {
  beginSessionMutation,
  endSessionMutation,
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
    async (storedSessionId: string, ownerRow?: SessionInfo) => {
      const archived = ownerRow ?? $archivedSessions.get().find(s => sessionMatchesStoredId(s, storedSessionId))
      const profile = archived?.profile?.trim() || (await resolveSessionProfile(storedSessionId))

      try {
        await setSessionArchived(storedSessionId, false, sessionOwnerRouteFromRow(archived) ?? profile)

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
          untombstoneSessions([storedSessionId, archived.id, archived._lineage_root_id])
          restoreListedSession({ ...archived, archived: false, ...(profile ? { profile } : {}) })
        }

        // Clear the archive toast only once the restore landed: a temporary
        // failure keeps it (and the undo entry) available for a retry.
        clearNotifications()
        notify({ durationMs: 2_000, kind: 'success', message: copy.restored })

        return true
      } catch (err) {
        notifyError(err, copy.unarchiveFailed)

        return false
      }
    },
    [copy]
  )

  const archiveSession = useCallback(
    async (storedSessionId: string, ownerRow?: SessionInfo) => {
      clearNotifications()

      const listed = findListedSession(storedSessionId)
      const known = ownerRow ?? listed?.session
      const stampedProfile = known?.profile?.trim()
      const resolved = stampedProfile ? undefined : await resolveStoredSession(storedSessionId)
      const profile = stampedProfile || resolved?.profile?.trim() || undefined
      // An id-only archive can resolve outside Recents. Keep that row for Undo,
      // but never surface a hidden session or an internal child in the sidebar.
      const archived = known ?? (resolved?.hidden || resolved?.is_internal_child ? undefined : resolved)

      if (
        listed &&
        !stampedProfile &&
        !profile?.trim() &&
        $profiles.get().filter(item => item.name.trim()).length > 1
      ) {
        notifyError(new Error('Session ownership could not be resolved'), copy.archiveFailed)

        return
      }

      const wasSelected = selectedStoredSessionIdRef.current === storedSessionId
      const previousPinned = $pinnedSessionIds.get()
      // Pins are keyed on the durable lineage-root id; the stored id may be the
      // live tip after compression. Drop both so the pin can't linger.
      const archivedPinId = archived ? sessionPinId(archived) : storedSessionId
      const archivedIds = [storedSessionId, archived?.id, archived?._lineage_root_id]

      // Soft-hide: drop from every sidebar slice immediately, keep the data.
      dropListedSession(storedSessionId)
      tombstoneSessions(archivedIds, archived ?? profile)
      beginSessionMutation(archivedIds)
      $pinnedSessionIds.set(previousPinned.filter(id => id !== storedSessionId && id !== archivedPinId))

      if (wasSelected) {
        startFreshSessionDraft(true)
      }

      try {
        await setSessionArchived(storedSessionId, true, sessionOwnerRouteFromRow(archived) ?? profile)
        reloadOpenArchivedView()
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
        // ⌘Z both pop this entry and run the ordinary unarchive path.
        rememberArchivedSession({ row: archived, sessionId: storedSessionId })

        notify({
          action: {
            label: translateNow('notifications.actions.undoArchive'),
            onClick: () => {
              // One operation for both entry points: a failed restore keeps
              // the entry (and this toast) available for a retry.
              void undoArchiveEntry(storedSessionId, unarchiveSession)
            }
          },
          durationMs: 5_000,
          kind: 'success',
          message: copy.archived
        })
      } catch (err) {
        if (archived) {
          restoreListedSession(archived, listed?.slice)
        }

        untombstoneSessions(archivedIds)
        $pinnedSessionIds.set(previousPinned)
        notifyError(err, copy.archiveFailed)
      } finally {
        endSessionMutation(archivedIds)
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
