import { useStore } from '@nanostores/react'

import { Button } from '@/components/ui/button'
import { EmptyState } from '@/components/ui/empty-state'
import { useI18n } from '@/i18n'
import { $inboxUnreadCount } from '@/store/inbox'

import { PageTabs } from '../redesign/page-header'

import { $inboxUnreadOnly } from './use-inbox-filter'

/** The All / Unread switch, as the page's tab row. */
export function InboxFilterTabs() {
  const { t } = useI18n()
  const unreadOnly = useStore($inboxUnreadOnly)
  const unread = useStore($inboxUnreadCount)

  return (
    <PageTabs
      label={t.inbox.title}
      onChange={id => $inboxUnreadOnly.set(id === 'unread')}
      tabs={[
        { id: 'all', label: t.inbox.all },
        { id: 'unread', label: t.inbox.unread, meta: unread }
      ]}
      value={unreadOnly ? 'unread' : 'all'}
    />
  )
}

/** Unread with nothing left in it. */
export function InboxCaughtUp() {
  const { t } = useI18n()

  return (
    <div className="grid h-full place-items-center px-6" data-page-surface="">
      <EmptyState
        action={
          <Button onClick={() => $inboxUnreadOnly.set(false)} size="sm" variant="outline">
            {t.inbox.showAll}
          </Button>
        }
        title={t.inbox.caughtUp}
      />
    </div>
  )
}
