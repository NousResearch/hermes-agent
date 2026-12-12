import { useCallback, useState } from 'react'

import { restoreListedSession } from '@/app/session/hooks/use-session-actions/utils'
import { Button } from '@/components/ui/button'
import { setSessionArchived } from '@/hermes'
import { useI18n } from '@/i18n'
import { triggerHaptic } from '@/lib/haptics'
import { Archive } from '@/lib/icons'
import { useStoresSelector } from '@/lib/use-session-slice'
import { notify, notifyError } from '@/store/notifications'
import {
  ARCHIVED_ROW_STORES,
  archivedRowForStoredSession,
  forgetOpenedArchivedSession
} from '@/store/opened-archived-sessions'
import { sessionMatchesStoredId } from '@/store/session'
import { untombstoneSessions } from '@/store/session-removal'
import { sessionOwnerRouteFromRow } from '@/store/session-request-router'
import { $sessionStates } from '@/store/session-states'
import { $archivedSessions } from '@/store/sidebar-archive'

const BAR_STORES = [$sessionStates, ...ARCHIVED_ROW_STORES] as const

/**
 * «Archived · Unarchive» above the composer of a chat that is archived (opened
 * from ⌘K or the sidebar's Archived view). Sending in it does not bring a
 * deliberately archived chat back to the sidebar, so this is the one place
 * that says so and offers the way back. Unarchive is the same write as
 * Settings › Sessions; the restored row re-enters the lists, which hides the bar.
 */
export function ArchivedChatBar({ sessionId }: { sessionId?: null | string }) {
  const { t } = useI18n()
  const [busy, setBusy] = useState(false)

  const row = useStoresSelector(BAR_STORES, () => {
    const storedSessionId = sessionId ? ($sessionStates.get()[sessionId]?.storedSessionId ?? sessionId) : null

    return archivedRowForStoredSession(storedSessionId)
  })

  const unarchive = useCallback(async () => {
    if (!row) {
      return
    }

    setBusy(true)

    try {
      await setSessionArchived(row.id, false, sessionOwnerRouteFromRow(row) ?? row.profile)
      forgetOpenedArchivedSession(row.id)
      $archivedSessions.set($archivedSessions.get().filter(session => !sessionMatchesStoredId(session, row.id)))
      untombstoneSessions([row.id, row._lineage_root_id])
      restoreListedSession({ ...row, archived: false })
      triggerHaptic('selection')
      notify({ durationMs: 2_000, kind: 'success', message: t.desktop.restored })
    } catch (err) {
      notifyError(err, t.desktop.unarchiveFailed)
    } finally {
      setBusy(false)
    }
  }, [row, t])

  if (!row) {
    return null
  }

  return (
    <div
      className="flex items-center justify-between gap-2 rounded-lg border border-border/60 bg-muted/40 px-2 py-1"
      data-slot="archived-chat-bar"
      role="status"
    >
      <div className="flex min-w-0 items-center gap-1.5 text-[0.7rem] text-muted-foreground">
        <Archive aria-hidden className="size-3.5 shrink-0" />
        <span className="truncate">{t.desktop.archivedChatNotice}</span>
      </div>
      <Button
        className="h-6 shrink-0 rounded-md px-2 text-[0.68rem]"
        disabled={busy}
        onClick={() => void unarchive()}
        type="button"
        variant="ghost"
      >
        {t.desktop.unarchiveChat}
      </Button>
    </div>
  )
}
