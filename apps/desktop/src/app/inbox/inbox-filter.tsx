import { useStore } from '@nanostores/react'

import { PageLoader } from '@/components/page-loader'
import { Button } from '@/components/ui/button'
import { EmptyState } from '@/components/ui/empty-state'
import { ErrorState } from '@/components/ui/error-state'
import { useI18n } from '@/i18n'
import { $inboxUnreadCount } from '@/store/inbox'

import { PageTabs } from '../redesign/page-header'

import { $inboxCoverage, $inboxUnreadOnly } from './use-inbox-filter'

/** The All / Unread switch, as the page's tab row. No "0" while an agent has not answered. */
export function InboxFilterTabs() {
  const { t } = useI18n()
  const unreadOnly = useStore($inboxUnreadOnly)
  const unread = useStore($inboxUnreadCount)
  const known = useStore($inboxCoverage) === 'complete' || unread > 0

  return (
    <PageTabs
      label={t.inbox.title}
      onChange={id => $inboxUnreadOnly.set(id === 'unread')}
      tabs={[
        { id: 'all', label: t.inbox.all },
        { id: 'unread', label: t.inbox.unread, meta: known ? unread : undefined }
      ]}
      value={unreadOnly ? 'unread' : 'all'}
    />
  )
}

interface InboxNoUnreadProps {
  onRetry: () => void
  retrying: boolean
}

/** Unread with no row to list: caught up only once every visible agent has answered. */
export function InboxNoUnread({ onRetry, retrying }: InboxNoUnreadProps) {
  const { t } = useI18n()
  const coverage = useStore($inboxCoverage)

  if (coverage === 'pending') {
    return <PageLoader label={t.inbox.loading} />
  }

  if (coverage === 'failed') {
    return (
      <div className="grid h-full place-items-center px-6">
        <ErrorState title={t.inbox.loadFailed}>
          <Button disabled={retrying} onClick={onRetry} size="sm" variant="outline">
            {t.common.retry}
          </Button>
        </ErrorState>
      </div>
    )
  }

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
