import { useEffect, useRef } from 'react'
import { useLocation } from 'react-router'

import { translateNow } from '@/i18n'
import { $activeConnectionId } from '@/store/connections'
import { $frontedChat, frontPane, watchOpen } from '@/store/fronted-chat'
import {
  findInboxResult,
  inboxAlertId,
  inboxResultFromSearch,
  inboxResultPath,
  type InboxRow,
  markInboxItemRead
} from '@/store/inbox'
import { dismissNotification, notify, notifyError } from '@/store/notifications'
import { $activeGatewayProfile } from '@/store/profile'
import { requestRoute } from '@/store/recovery-requests'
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

// Marks the hook's own cleanup of the address, the one arrival at the Inbox that is not a person moving on.
const ADDRESS_READ = 'inboxAlertRead'

/** An alert about one result lands on the Inbox with that result named in the address. Its agent is
 *  asked for it first, so a result deleted meanwhile leaves the person on the list with a notice. Once
 *  they have moved on (another page, alert, agent, machine or chat), a late answer does nothing. */
export function useInboxAlertTarget(navigate: OpenSessionNavigate): void {
  const { key, pathname, search, state } = useLocation()
  const lookup = useRef(new AbortController())

  useEffect(() => () => lookup.current.abort(), [])

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- the lookup under way, not an atom mirror
  useEffect(() => {
    if (state === ADDRESS_READ) {
      return
    }

    lookup.current.abort()
    const target = pathname === INBOX_ROUTE ? inboxResultFromSearch(search) : null

    if (!target) {
      return
    }

    const { signal } = (lookup.current = new AbortController())
    const watch = watchOpen()
    const opens = currentUserSessionOpen()
    const agent = () => `${$activeConnectionId.get()} ${$activeGatewayProfile.get()}`
    // Still connecting after a reload: the first agent to appear is not the person switching.
    const from = $activeConnectionId.get() ? agent() : null

    const movedOn = () =>
      signal.aborted ||
      opens !== currentUserSessionOpen() ||
      (from !== null && from !== agent()) ||
      (watch.movedOn && Boolean(window.document.activeElement?.closest('[data-slot="composer-rich-input"]')))

    // Going back or reloading must not open it again.
    navigate(INBOX_ROUTE, { replace: true, state: ADDRESS_READ })
    // The system notification was clicked: its card has nothing left to say, and would cover a notice.
    dismissNotification(inboxAlertId(target))

    findInboxResult(target).then(
      item => {
        if (movedOn()) {
          return
        }

        if (item) {
          openInboxItem(item, navigate)
        } else {
          notify({ icon: 'inbox', kind: 'info', message: translateNow('inbox.resultGone') })
        }
      },
      error => {
        if (!movedOn()) {
          notifyError(error, translateNow('inbox.loadFailed'), {
            action: { label: translateNow('common.retry'), onClick: () => requestRoute(inboxResultPath(target)) }
          })
        }
      }
    )
  }, [key, navigate, pathname, search, state])
}
