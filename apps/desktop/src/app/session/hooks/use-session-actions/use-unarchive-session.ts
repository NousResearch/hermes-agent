import { useCallback } from 'react'

import { mutateSessionHttp } from '@/api/sessions'
import { type SessionInfo, setSessionArchived } from '@/hermes'
import { useI18n } from '@/i18n'
import { connectionScopeSuffix } from '@/lib/connection-scoped'
import { pinSession } from '@/store/layout'
import { clearNotifications, notify, notifyError } from '@/store/notifications'
import { restoreInactivePin } from '@/store/pinned-sessions'
import { $connection } from '@/store/session'
import { untombstoneSessions } from '@/store/session-removal'
import { sessionOwnerRouteFromRow, type SessionOwnerScope } from '@/store/session-request-router'
import { $archivedSessions } from '@/store/sidebar-archive'

import { resolveSessionProfile, restoreListedSession, sessionMatchesStoredId } from './utils'

interface ArchiveUndo {
  owner: SessionOwnerScope
  pinId: string
  pinIndex: number
  pinScope: string
}

async function restoreOnOwner(storedSessionId: string, owner: SessionOwnerScope, undo?: ArchiveUndo, archived?: SessionInfo) {
  // One fenced write: the pin mirror treats a published row as server truth.
  const repin = Boolean(undo && (undo.pinIndex >= 0 || archived?.pinned))
  if (repin) {
    await mutateSessionHttp(storedSessionId, 'PATCH', { archived: false, pinned: true }, owner)
  } else {
    await setSessionArchived(storedSessionId, false, owner)
  }
  return repin
}

/** Undo and the Archived view share the same restore. Undo knows the exact route even
 *  if the archived list is cold or another chat has taken focus since the write. */
export function useUnarchiveSession() {
  const { t } = useI18n()
  const copy = t.desktop

  return useCallback(
    async (storedSessionId: string, ownerRow?: SessionInfo, undo?: ArchiveUndo) => {
      clearNotifications()
      const archived = ownerRow ?? $archivedSessions.get().find(s => sessionMatchesStoredId(s, storedSessionId))
      const profile = undo
        ? typeof undo.owner === 'string'
          ? undo.owner
          : undo.owner?.profile
        : archived?.profile?.trim() || (await resolveSessionProfile(storedSessionId))
      const owner = undo ? undo.owner : (sessionOwnerRouteFromRow(archived) ?? profile)

      try {
        const repin = await restoreOnOwner(storedSessionId, owner, undo, archived)
        const active = !undo || undo.pinScope === connectionScopeSuffix($connection.get(), false)
        if (active) {
          $archivedSessions.set(
            $archivedSessions.get().filter(session => !sessionMatchesStoredId(session, storedSessionId))
          )
        }
        if (undo || archived) {
          untombstoneSessions([storedSessionId, archived?.id, archived?._lineage_root_id])
        }
        if (active && archived) {
          // The slice router puts messaging and cron rows back in their own lists.
          restoreListedSession({
            ...archived,
            archived: false,
            ...(repin ? { pinned: true } : {}),
            ...(profile ? { profile } : {})
          })
        }
        if (undo && undo.pinIndex >= 0) {
          if (active) {
            pinSession(undo.pinId, undo.pinIndex)
          } else {
            restoreInactivePin(undo.pinScope, undo.pinId, undo.pinIndex)
          }
        }

        notify({ durationMs: 2_000, kind: 'success', message: copy.restored })
      } catch (err) {
        notifyError(err, copy.unarchiveFailed)
      }
    },
    [copy]
  )
}
