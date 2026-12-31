import { useEffect } from 'react'
import { useLocation } from 'react-router'

import { translateNow } from '@/i18n'
import { $frontedChat, frontPane } from '@/store/fronted-chat'
import { findInboxResult, inboxAlertId, inboxResultFromSearch, type InboxRow, markInboxItemRead } from '@/store/inbox'
import { dismissNotification, notify, notifyError } from '@/store/notifications'
import { forgetSessionOwnerHintsForSession, requestSessionResume } from '@/store/session'
import { currentUserSessionOpen } from '@/store/session-open-intent'
import { canOpenSessionOwner } from '@/store/session-owner-open'
import { sessionOwnerRouteFromRow } from '@/store/session-request-router'
import type { SessionInfo } from '@/types/hermes'

import { openCronRun } from '../cron/open-cron-run'
import { openSession, type OpenSessionIntent, type OpenSessionNavigate } from '../open-session'
import { INBOX_ROUTE } from '../routes'

type InboxRun = Pick<
  SessionInfo,
  'connection_id' | 'ended_at' | 'id' | 'last_active' | 'profile' | 'scheduler_owned' | 'source'
>

/** The SessionInfo-shaped row `openCronRun` judges. A finished item is closed
 *  (writable: the first reply continues it). A running item is open and NOT
 *  scheduler-owned, which `isResumableCronRun` reads as view-only: the server
 *  converts only a finished item, so a live composer would just fail on send. */
export function inboxRun(item: InboxRow): InboxRun {
  return {
    connection_id: item.connectionId ?? undefined,
    ended_at: item.running ? null : item.delivered_at,
    id: item.session_id,
    last_active: item.delivered_at,
    profile: item.profile,
    scheduler_owned: false,
    source: 'cron'
  }
}

/** Open one result as its own agent's chat and mark it read: a row click and an alert click alike. */
export function openInboxItem(
  item: InboxRow,
  navigate: OpenSessionNavigate,
  intent: OpenSessionIntent = 'in-place'
): void {
  const run = inboxRun(item)
  const ownerRoute = sessionOwnerRouteFromRow(run)

  // Reject an already-open twin before changing its write gate, resume hint or watermark.
  if (!canOpenSessionOwner(run.id, ownerRoute)) {
    return
  }

  openCronRun(run, id => {
    if (!ownerRoute) {
      forgetSessionOwnerHintsForSession(id)
    }

    const fronted = $frontedChat.get()

    // Only the main chat consumes this. Left pending by a tab or window, it would answer for a later chat.
    if (intent === 'in-place') {
      requestSessionResume(id, ownerRoute)
    }

    openSession(id, navigate, intent, { ownerRoute, workspaceMode: 'sessions' })

    // An open tab took the keyboard as it came to the front. A result that loads into the main chat
    // has to be given it, or what is typed next goes to the chat beside it.
    if (intent === 'in-place' && $frontedChat.get() === fronted) {
      frontPane('workspace')
    }
  })

  if (item.unread) {
    markInboxItemRead(item).catch(error => notifyError(error, translateNow('inbox.markReadFailed')))
  }
}

// Only the newest alert click may act: an older one can still be waiting for its agent's answer.
let alertClicks = 0

/** An alert about one result lands on the Inbox with that result named in the address. Its agent is
 *  asked for it first, so a result deleted meanwhile leaves the person on the list with a notice. */
export function useInboxAlertTarget(navigate: OpenSessionNavigate): void {
  const { pathname, search } = useLocation()

  useEffect(() => {
    const target = pathname === INBOX_ROUTE ? inboxResultFromSearch(search) : null

    if (!target) {
      return
    }

    const click = (alertClicks += 1)
    const opens = currentUserSessionOpen()
    const superseded = () => click !== alertClicks || opens !== currentUserSessionOpen()

    // Going back or reloading must not open it again.
    navigate(INBOX_ROUTE, { replace: true })
    // The system notification was clicked: its card has nothing left to say, and would cover a notice.
    dismissNotification(inboxAlertId(target))

    findInboxResult(target).then(
      item => {
        if (superseded()) {
          return
        }

        if (item) {
          openInboxItem(item, navigate)
        } else {
          notify({ icon: 'inbox', kind: 'info', message: translateNow('inbox.resultGone') })
        }
      },
      error => {
        if (!superseded()) {
          notifyError(error, translateNow('inbox.loadFailed'))
        }
      }
    )
  }, [navigate, pathname, search])
}
