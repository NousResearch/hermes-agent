/**
 * The Inbox's doors, shared by the page (table and classic sidebar layout) and the Portal chat
 * sidebar, so a result opens, and is marked read, the same way wherever it is clicked.
 */
import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router'

import { useI18n } from '@/i18n'
import { MINUTE } from '@/lib/time'
import { $activeConnectionId } from '@/store/connections'
import { type InboxItem, markInboxItemRead } from '@/store/inbox'
import { notifyError } from '@/store/notifications'
import { $activeGatewayProfile } from '@/store/profile'
import { forgetSessionOwnerHintsForSession, requestSessionResume, sessionOwnerRouteFromRow } from '@/store/session'
import { canOpenSessionOwner } from '@/store/session-owner-open'
import type { SessionInfo } from '@/types/hermes'

import { openCronRun } from '../cron/open-cron-run'
import { openSession } from '../open-session'

type InboxRun = Pick<SessionInfo, 'ended_at' | 'id' | 'last_active' | 'profile' | 'scheduler_owned' | 'source'>

/** The SessionInfo-shaped row `openCronRun` judges. A finished item is closed
 *  (writable: the first reply continues it). A running item is open and NOT
 *  scheduler-owned, which `isResumableCronRun` reads as view-only: the server
 *  converts only a finished item, so a live composer would just fail on send. */
export function inboxRun(item: InboxItem, profile: string): InboxRun {
  return {
    ended_at: item.running ? null : item.delivered_at,
    id: item.session_id,
    last_active: item.delivered_at,
    profile,
    scheduler_owned: false,
    source: 'cron'
  }
}

/** Open a result in its real chat on the (connection, profile) that listed it: an explicit resume,
 *  then focus it wherever it already is or load it into main; an unread result is marked read. A
 *  same-id chat open for another owner refuses the open before any of that. Returns whether it opened. */
export function useOpenInboxItem(): (item: InboxItem) => boolean {
  const { t } = useI18n()
  const navigate = useNavigate()
  const profile = useStore($activeGatewayProfile)
  const connectionId = useStore($activeConnectionId)

  return item => {
    const ownerRoute = sessionOwnerRouteFromRow({ connection_id: connectionId ?? '', profile })

    if (!canOpenSessionOwner(item.session_id, ownerRoute)) {
      return false
    }

    openCronRun(inboxRun(item, profile), id => {
      if (ownerRoute) {
        requestSessionResume(id, ownerRoute)
      } else {
        forgetSessionOwnerHintsForSession(id)
        requestSessionResume(id)
      }

      openSession(id, navigate, 'in-place', { ownerRoute, workspaceMode: 'sessions' })
    })

    if (item.unread) {
      markInboxItemRead(item.session_id).catch(error => notifyError(error, t.inbox.markReadFailed))
    }

    return true
  }
}

/** Now, ticking once a minute: enough for the rows' relative times. */
export function useMinuteClock(): number {
  const [now, setNow] = useState(() => Date.now())

  useEffect(() => {
    const id = window.setInterval(() => setNow(Date.now()), MINUTE)

    return () => window.clearInterval(id)
  }, [])

  return now
}
