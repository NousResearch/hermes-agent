import './inbox.css'

import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { EmptyState } from '@/components/ui/empty-state'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { $inboxItems, $inboxLoaded, $inboxLoadError, refreshInbox } from '@/store/inbox'

import { CRON_ROUTE, INBOX_ROUTE } from '../routes'

import { useMinuteClock, useOpenInboxItem } from './inbox-actions'
import { leaveInboxSidebar, setInboxLayout } from './inbox-layout'
import { InboxResultList } from './inbox-sidebar'

interface HeadActionProps {
  busy?: boolean
  disabled?: boolean
  icon: string
  label: string
  onClick: () => void
}

function HeadAction({ busy, disabled, icon, label, onClick }: HeadActionProps) {
  return (
    <Tip label={label}>
      <Button
        aria-busy={busy || undefined}
        aria-label={label}
        className="portal-sidebar-search-toggle"
        disabled={disabled}
        onClick={onClick}
        size="icon"
        variant="ghost"
      >
        <Codicon aria-hidden name={busy ? 'loading' : icon} size="1rem" spinning={busy} />
      </Button>
    </Tip>
  )
}

/** The Portal chat sidebar's Inbox body (the default sidebar layout, from the rail or the table's
 *  layout switch): the active profile's Inbox
 *  results in place of the chat list, beside whatever chat the stage shows. One click opens a result
 *  through the Inbox's own door, so the list stays put while its chat loads beside it. */
export function PortalInboxSidebar() {
  const { t } = useI18n()
  const copy = t.inbox
  const navigate = useNavigate()
  const items = useStore($inboxItems)
  const loaded = useStore($inboxLoaded)
  const loadError = useStore($inboxLoadError)
  const open = useOpenInboxItem()
  const now = useMinuteClock()
  const [refreshing, setRefreshing] = useState(false)

  const refresh = async () => {
    setRefreshing(true)

    try {
      await refreshInbox()
    } finally {
      setRefreshing(false)
    }
  }

  useEffect(() => {
    void refreshInbox()
  }, [])

  const body =
    !loaded && loadError ? (
      <div className="flex flex-col items-start gap-2 px-4 py-3" role="alert">
        <p className="portal-sidebar-empty">{copy.loadFailed}</p>
        <Button disabled={refreshing} onClick={() => void refresh()} size="sm" variant="outline">
          {t.common.retry}
        </Button>
      </div>
    ) : !loaded ? (
      <p className="portal-sidebar-empty" role="status">
        {copy.loading}
      </p>
    ) : items.length === 0 ? (
      <div className="px-2 py-6">
        <EmptyState
          action={
            <Button onClick={() => navigate(CRON_ROUTE)} size="sm" variant="outline">
              {t.sidebar.nav.cron}
            </Button>
          }
          description={copy.emptyDesc}
          title={copy.emptyTitle}
        />
      </div>
    ) : (
      <InboxResultList items={items} now={now} onPick={open} />
    )

  return (
    <div className="portal-inbox-sidebar" data-slot="portal-inbox-sidebar">
      <div className="portal-sidebar-head" data-window-drag="">
        <div className="portal-sidebar-brand">
          <span className="portal-sidebar-wordmark">{copy.title}</span>
        </div>
        <div className="flex shrink-0 items-center gap-1 [-webkit-app-region:no-drag]">
          <HeadAction
            busy={refreshing}
            disabled={refreshing}
            icon="refresh"
            label={refreshing ? copy.refreshing : copy.refresh}
            onClick={() => void refresh()}
          />
          <HeadAction
            icon="list-flat"
            label={copy.openTable}
            onClick={() => {
              setInboxLayout('table')
              leaveInboxSidebar()
              void navigate(INBOX_ROUTE)
            }}
          />
        </div>
      </div>
      <Button className="portal-inbox-sidebar-back" onClick={leaveInboxSidebar} size="sm" variant="ghost">
        <Codicon aria-hidden name="arrow-left" size="0.875rem" />
        {copy.backToChats}
      </Button>
      {body}
    </div>
  )
}
