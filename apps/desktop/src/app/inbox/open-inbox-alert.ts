import { translateNow } from '@/i18n'
import { $activeConnectionId } from '@/store/connections'
import {
  type InboxAlertResolution,
  type InboxItem,
  markInboxItemReadOnceDisplayed,
  resolveInboxAlert
} from '@/store/inbox'
import { offerInboxReceipt } from '@/store/inbox-receipt-handoff'
import { notify, notifyError } from '@/store/notifications'
import { $activeGatewayProfile } from '@/store/profile'
import { $selectedStoredSessionId, forgetSessionOwnerHintsForSession, requestSessionResume } from '@/store/session'
import { currentUserSessionOpen } from '@/store/session-open-intent'
import type { SessionInfo } from '@/types/hermes'

import { openCronRun } from '../cron/open-cron-run'
import { type OpenSessionNavigate } from '../open-session'
import { INBOX_ROUTE } from '../routes'
import { resolveNotificationFocusAction, runNotificationFocusAction } from '../session-owner-focus'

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

/** The agent whose Inbox lists a result: the (connection, profile) on screen. */
export interface InboxOwner {
  connectionId: null | string
  profile: string
}

export function currentInboxOwner(): InboxOwner {
  return { connectionId: $activeConnectionId.get() ?? null, profile: $activeGatewayProfile.get() }
}

const sameOwner = (a: InboxOwner, b: InboxOwner) => a.connectionId === b.connectionId && a.profile === b.profile

/** The Inbox's door for one result of the active profile: an explicit resume
 *  pinned to the owner whose Inbox listed it, then focus it where it already
 *  is as THAT owner's chat, or load it beside what is loaded. `openSession`
 *  records the deliberate open, so a click counts exactly like a row click.
 *
 *  The owner is captured when the click was made: a switch to another agent
 *  since then opens nothing (no receipt, no resume). A tile or main holding the
 *  same id for another machine is never revealed in its place: the result pops
 *  out in its own window as its owner, and this window arms no receipt for it.
 *  An overlay (Settings, …) over the workspace is closed so the result shows.
 *  The read receipt is armed BEFORE the open and waits for the transcript: an
 *  open that never shows it (a dropped connection, a profile switch) leaves the
 *  result unread. */
export function openInboxItem(
  item: InboxItem,
  profile: string,
  navigate: OpenSessionNavigate,
  from: { owner?: InboxOwner; pathname?: string } = {}
): void {
  const owner = from.owner ?? { connectionId: $activeConnectionId.get() ?? null, profile }

  if (owner.profile !== profile || !sameOwner(owner, currentInboxOwner())) {
    return
  }

  const action = resolveNotificationFocusAction(item.session_id, owner, profile)
  const ownerRoute = owner.connectionId ? { connectionId: owner.connectionId, profile: owner.profile } : undefined

  if (action.kind === 'open' && item.unread) {
    markInboxItemReadOnceDisplayed(
      item.session_id,
      error => notifyError(error, translateNow('inbox.markReadFailed')),
      item.read_revision === undefined ? undefined : { seen: item.read_revision }
    )
  }

  openCronRun(inboxRun(item, profile), id => {
    if (action.kind === 'popout') {
      // The receiving window writes the receipt, at the revision opened here (never a later one).
      if (item.unread && typeof item.read_revision === 'number') {
        offerInboxReceipt(owner, id, item.read_revision)
      }

      runNotificationFocusAction(id, action, navigate, from.pathname ?? INBOX_ROUTE)

      return
    }

    forgetSessionOwnerHintsForSession(id)
    requestSessionResume(id, ownerRoute)
    runNotificationFocusAction(
      id,
      { ...action, queueMainResumeOwner: undefined },
      navigate,
      from.pathname ?? INBOX_ROUTE,
      'in-place'
    )
  })
}

const REASON_KEYS: Record<Extract<InboxAlertResolution, { kind: 'inbox' }>['reason'], string> = {
  otherOwner: 'inbox.alertOtherOwner',
  removed: 'inbox.alertResultRemoved',
  unavailable: 'inbox.alertUnavailable'
}

// Bumped by every notification click, single-result or batch: only the newest click may act.
let alertClicks = 0

/** A notification click that is not a single-result Inbox alert (a batch alert, any other alert):
 *  it is the newest intent, so a single-result click still waiting for its lookup stands down. */
export function supersedeInboxAlertOpens(): void {
  alertClicks += 1
}

/** What the person had chosen when the click's lookup began: the newest click, the chat on screen,
 *  every deliberate open (the same chat opened again counts) and the agent on screen. Any of these
 *  moving while the gateway answers means a newer choice, which the late answer must not replace. */
function intentSnapshot(): () => boolean {
  const click = (alertClicks += 1)
  const opens = currentUserSessionOpen()
  const selected = $selectedStoredSessionId.get()
  const connection = $activeConnectionId.get() ?? null
  const profile = $activeGatewayProfile.get()

  return () =>
    click === alertClicks &&
    opens === currentUserSessionOpen() &&
    selected === $selectedStoredSessionId.get() &&
    connection === ($activeConnectionId.get() ?? null) &&
    profile === $activeGatewayProfile.get()
}

/** A click on a native Inbox alert. A single-result alert opens its exact run
 *  (or the run's compressed continuation); when that run is gone, belongs to
 *  an agent not on screen, or cannot be checked, the Inbox opens with a toast
 *  saying why. False when the id names no Inbox alert (the caller keeps its
 *  own navigation, e.g. a batch alert's Inbox route). An answer arriving after
 *  a newer choice (another click, a chat opened or selected, an agent switch)
 *  is dropped whole: it neither opens the result nor lands on the Inbox. */
export async function openInboxAlert(
  notifyId: string | undefined,
  navigate: OpenSessionNavigate,
  pathname: string = INBOX_ROUTE
): Promise<boolean> {
  const owner = currentInboxOwner()
  const current = intentSnapshot()
  let resolution: InboxAlertResolution | null

  try {
    resolution = await resolveInboxAlert(notifyId)
  } catch {
    resolution = notifyId ? { kind: 'inbox', profile: $activeGatewayProfile.get(), reason: 'unavailable' } : null
  }

  if (!resolution) {
    return false
  }

  if (!current()) {
    return true
  }

  if (resolution.kind === 'open') {
    openInboxItem(resolution.item, resolution.profile, navigate, { owner, pathname })

    return true
  }

  navigate(INBOX_ROUTE)
  notify({
    icon: 'inbox',
    kind: 'info',
    message: translateNow(REASON_KEYS[resolution.reason], resolution.profile),
    title: translateNow('inbox.alertNotOpenedTitle')
  })

  return true
}