import { useCallback } from 'react'

import { getApiRequestProfile } from '@/api/client'
import { $workspaceIsPage } from '@/app/routes'
import type { SessionInfo } from '@/hermes'
import { setSessionArchived } from '@/hermes'
import { translateNow, useI18n } from '@/i18n'
import { forgetArchivedSession, rememberArchivedSession, undoArchiveEntry } from '@/store/archive-undo'
import { retireArchivedOwnerRow } from '@/store/archived-owner-rows'
import { currentGatewaySwitchToken, isCurrentGatewaySwitch } from '@/store/gateway-switch'
import { $pinnedSessionIds } from '@/store/layout'
import { clearNotifications, notify, notifyError } from '@/store/notifications'
import { MAIN_TAB_PANE, tabShowsOtherCopy } from '@/store/open-tab-chat'
import { readPinIntents, withoutPinIntent } from '@/store/pinned-sessions'
import { $profiles } from '@/store/profile'
import { forgetRemovedChat } from '@/store/removed-chat-copies'
import { sessionPinId } from '@/store/session'
import { TILE_PANE_PREFIX } from '@/store/session-focus'
import { capturePinEdits, forgetPinSyncState } from '@/store/session-pin-sync'
import {
  beginSessionMutation,
  endSessionMutation,
  releaseOwnedTombstones,
  tombstoneSessions,
  untombstoneSessions
} from '@/store/session-removal'
import { sessionOwnerRouteFromRow } from '@/store/session-request-router'
import { closeSessionTile, closeTileInOtherWindows, dropSessionState } from '@/store/session-states'
import { forgetSessionUnread } from '@/store/session-unread'
import { $archivedSessions, chatIsArchived, reloadOpenArchivedView } from '@/store/sidebar-archive'

import type { FreshSessionDraftOptions } from './fresh-draft-options'
import {
  dropListedSession,
  findListedSession,
  isRowOfChat,
  type ListedSessionSlice,
  restoreListedSession
} from './listed-rows'
import type { SessionActionsOptions } from './options'
import { resolveSessionProfile, resolveStoredSession, sessionMatchesStoredId } from './utils'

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

/** Another machine's copy of this chat can be open under the same id: that tab stays. */
function tabsOfOtherCopy(storedSessionId: string, archived: SessionInfo | undefined): { main: boolean; tile: boolean } {
  return {
    main: tabShowsOtherCopy(storedSessionId, MAIN_TAB_PANE, archived),
    tile: tabShowsOtherCopy(storedSessionId, `${TILE_PANE_PREFIX}${storedSessionId}`, archived)
  }
}

function closeArchivedTile(
  storedSessionId: string,
  kept: { main: boolean; tile: boolean },
  runtimeByStoredId: Map<string, string>,
  statesByRuntimeId: Map<string, unknown>
): void {
  const tiledRuntimeId = runtimeByStoredId.get(storedSessionId)

  if (!kept.tile) {
    closeSessionTile(storedSessionId)
  }

  // Both copies share the id-keyed runtime: a tab that stays still needs it.
  if (tiledRuntimeId && !kept.main && !kept.tile) {
    runtimeByStoredId.delete(storedSessionId)
    statesByRuntimeId.delete(tiledRuntimeId)
    dropSessionState(tiledRuntimeId)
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
    async (storedSessionId: string, ownerRow?: SessionInfo) => {
      const switchToken = currentGatewaySwitchToken()
      const archived = ownerRow ?? $archivedSessions.get().find(s => sessionMatchesStoredId(s, storedSessionId))
      const profile = archived?.profile?.trim() || (await resolveSessionProfile(storedSessionId))

      // The lookup above can outlive a Settings gateway switch; a restore for
      // the outgoing backend must not ride the new connection.
      if (!isCurrentGatewaySwitch(switchToken)) {
        return false
      }

      try {
        await setSessionArchived(storedSessionId, false, sessionOwnerRouteFromRow(archived) ?? profile)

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
          $archivedSessions.get().filter(session => !isRowOfChat(storedSessionId, archived)(session))
        )

        // Its open tab reads the parked archived copy; a listed row takes over from here.
        retireArchivedOwnerRow(storedSessionId, archived)

        if (archived) {
          // Lift any optimistic eviction so the grouped tree shows it again,
          // and re-list through the slice router so a messaging/cron row lands
          // back in its own list, not the sessions one.
          untombstoneSessions([storedSessionId, archived.id, archived._lineage_root_id], archived)
          restoreListedSession({ ...archived, archived: false, ...(profile ? { profile } : {}) })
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

      const listed = findListedSession(storedSessionId, ownerRow)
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

      const kept = tabsOfOtherCopy(storedSessionId, archived)
      const wasSelected = selectedStoredSessionIdRef.current === storedSessionId && !kept.main
      const previousPinned = $pinnedSessionIds.get()
      // Pins are keyed on the durable lineage-root id; the stored id may be the
      // live tip after compression. Drop both so the pin can't linger.
      const archivedPinId = archived ? sessionPinId(archived) : storedSessionId
      const archivedIds = [storedSessionId, archived?.id, archived?._lineage_root_id]

      const owner = archived ?? profile
      const archiveRoute = sessionOwnerRouteFromRow(archived)
      const archivePinEdits = capturePinEdits({
        ...archived,
        connection_id: archiveRoute?.connectionId ?? archived?.connection_id,
        id: storedSessionId,
        profile: archiveRoute?.profile ?? (profile || getApiRequestProfile() || undefined)
      } as SessionInfo)

      // Soft-hide: drop from every sidebar slice immediately, keep the data.
      dropListedSession(storedSessionId, archived)
      tombstoneSessions(archivedIds, owner)
      const mutationLease = beginSessionMutation(archivedIds)
      withoutPinIntent(() =>
        $pinnedSessionIds.set(previousPinned.filter(id => id !== storedSessionId && id !== archivedPinId))
      )

      if (wasSelected) {
        // Behind a page (the Inbox), only the chat goes: the page the user is on stays.
        startFreshSessionDraft({ preserveRoute: $workspaceIsPage.get(), replaceRoute: true })
      }

      try {
        await setSessionArchived(storedSessionId, true, archiveRoute ?? profile)
        forgetRemovedChat(owner, archivedIds)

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
        closeArchivedTile(
          storedSessionId,
          kept,
          runtimeIdByStoredSessionIdRef.current,
          sessionStateByRuntimeIdRef.current
        )
        closeTileInOtherWindows(storedSessionId, archiveRoute ?? profile)

        // Keep the archived chat restoreable for a beat: the toast's Undo and
        // ⌘Z both pop this entry and run the ordinary unarchive path. The
        // handle pins the toast to this exact archive request, so a later
        // same-id archive on another connection cannot hijack it.
        const handle = rememberArchivedSession({ row: archived, sessionId: storedSessionId })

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
          releaseOwnedTombstones(archivedIds, mutationLease, owner)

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

  // The row and tab menus reuse one verb on archived chats too, so it restores there (#98813).
  // The row also carries the owner, so either verb reaches the machine that owns it.
  const archiveOrRestoreSession = useCallback(
    (sessionId: string, row?: SessionInfo): Promise<unknown> =>
      chatIsArchived(sessionId, row) ? unarchiveSession(sessionId, row) : archiveSession(sessionId, row),
    [archiveSession, unarchiveSession]
  )

  return { archiveOrRestoreSession, archiveSession, unarchiveSession }
}
