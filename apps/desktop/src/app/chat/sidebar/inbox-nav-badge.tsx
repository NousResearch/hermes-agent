import { useStore } from '@nanostores/react'

import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'
import { $inboxUnreadCount, $inboxWaiting } from '@/store/inbox'

import { INBOX_ROUTE } from '../../routes'
import type { SidebarNavItem } from '../../types'

// Every tier: scheduled-job results are for anyone who scheduled a job, and
// the row hides itself on a backend without `inbox.list`.
export const INBOX_NAV_ITEM: SidebarNavItem = {
  id: 'inbox',
  label: '',
  icon: props => <Codicon name="inbox" {...props} />,
  route: INBOX_ROUTE
}

const MAX_SHOWN = 99

/** Nav filter: the Inbox row shows only once the backend answered `inbox.list`. */
export const inboxNavShown =
  (available: boolean) =>
  (item: SidebarNavItem): boolean =>
    available || item.id !== INBOX_NAV_ITEM.id

/** The count on the Inbox row, and what it is made of. */
export function useInboxCount(): { count: number; description: string } {
  const { t } = useI18n()
  const unread = useStore($inboxUnreadCount)
  const waiting = useStore($inboxWaiting).length

  return {
    count: unread + waiting,
    description: [waiting > 0 && t.inbox.waiting.count(waiting), unread > 0 && t.inbox.unreadCount(unread)]
      .filter(Boolean)
      .join(', ')
  }
}

/** What waits for an answer plus the unread results, on the Inbox nav row; nothing at zero. */
export function InboxNavBadge() {
  const { count, description } = useInboxCount()

  if (count <= 0) {
    return null
  }

  return (
    <span
      aria-label={description}
      className="ml-auto min-w-4 shrink-0 rounded-full bg-(--ui-control-active-background) px-1.5 text-center text-[0.625rem] font-semibold leading-4 text-foreground tabular-nums"
      data-slot="inbox-nav-badge"
      role="status"
    >
      {count > MAX_SHOWN ? `${MAX_SHOWN}+` : count}
    </span>
  )
}
