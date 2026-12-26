import './inbox.css'

import { useStore } from '@nanostores/react'
import type * as React from 'react'
import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router'

import { TitlebarIcon } from '@/app/shell/titlebar-icon'
import { PageLoader } from '@/components/page-loader'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { EmptyState } from '@/components/ui/empty-state'
import { ErrorState } from '@/components/ui/error-state'
import { RowButton } from '@/components/ui/row-button'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { relativeTime } from '@/lib/time'
import { cn } from '@/lib/utils'
import { $inboxItems, $inboxLoaded, $inboxLoadError, refreshInbox } from '@/store/inbox'
import { $selectedStoredSessionId } from '@/store/session'
import { usePortalShell } from '@/store/shell-variant'

import { useRefreshHotkey } from '../hooks/use-refresh-hotkey'
import { PageSearchShell } from '../page-search-shell'
import { PageHeader } from '../redesign/page-header'
import { CRON_ROUTE, NEW_CHAT_ROUTE, sessionRoute } from '../routes'

import { useMinuteClock, useOpenInboxItem } from './inbox-actions'
import { $inboxLayout, openInboxSidebar, setInboxLayout } from './inbox-layout'
import { InboxSidebar } from './inbox-sidebar'

type InboxViewProps = React.ComponentProps<'section'>

export function InboxView(props: InboxViewProps) {
  const { locale, t } = useI18n()
  const navigate = useNavigate()
  const copy = t.inbox
  const items = useStore($inboxItems)
  const loaded = useStore($inboxLoaded)
  const loadError = useStore($inboxLoadError)
  const now = useMinuteClock()
  const layout = useStore($inboxLayout)
  const sidebar = layout === 'sidebar'
  const [refreshing, setRefreshing] = useState(false)

  const refresh = async () => {
    setRefreshing(true)

    try {
      await refreshInbox()
    } finally {
      setRefreshing(false)
    }
  }

  useRefreshHotkey(() => void refresh())

  useEffect(() => {
    void refreshInbox()
  }, [])

  const open = useOpenInboxItem()
  const portal = usePortalShell()
  const selectedSessionId = useStore($selectedStoredSessionId)
  // Portal shows the sidebar layout in the real chat sidebar, beside the chat stage: turning it on
  // leaves this page for the chat it came from (or a new one), and the page itself stays a table.
  const inPageSidebar = sidebar && !portal

  const toggleLayout = () => {
    setInboxLayout(sidebar ? 'table' : 'sidebar')

    if (portal && !sidebar) {
      const chatRoute = selectedSessionId ? sessionRoute(selectedSessionId) : NEW_CHAT_ROUTE
      openInboxSidebar(chatRoute)
      void navigate(chatRoute)
    }
  }

  const refreshControl = (
    <Tip label={refreshing ? copy.refreshing : copy.refresh}>
      <Button
        aria-label={refreshing ? copy.refreshing : copy.refresh}
        className="text-(--ui-text-tertiary) hover:bg-(--chrome-action-hover) hover:text-foreground"
        disabled={refreshing}
        onClick={() => void refresh()}
        size="icon-titlebar"
        variant="ghost"
      >
        {refreshing ? <TitlebarIcon name="loading" spinning /> : <TitlebarIcon name="refresh" />}
      </Button>
    </Tip>
  )

  const layoutControl = (
    <Tip label={copy.sidebarLayout}>
      <Button
        aria-label={copy.sidebarLayout}
        aria-pressed={sidebar}
        className="text-(--ui-text-tertiary) hover:bg-(--chrome-action-hover) hover:text-foreground aria-pressed:text-foreground"
        onClick={toggleLayout}
        size="icon-titlebar"
        variant="ghost"
      >
        <TitlebarIcon name={sidebar ? 'list-flat' : 'layout-sidebar-left'} />
      </Button>
    </Tip>
  )

  const headerActions = (
    <>
      {layoutControl}
      {refreshControl}
    </>
  )

  const body =
    !loaded && loadError ? (
      <div className="grid h-full place-items-center px-6">
        <ErrorState title={copy.loadFailed}>
          <Button disabled={refreshing} onClick={() => void refresh()} size="sm" variant="outline">
            {t.common.retry}
          </Button>
        </ErrorState>
      </div>
    ) : !loaded ? (
      <PageLoader label={copy.loading} />
    ) : items.length === 0 ? (
      // A page surface, like the sibling pages' empty states: the redesign caps the line width there.
      <div className="grid h-full place-items-center px-6" data-page-surface="">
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
    ) : inPageSidebar ? (
      <InboxSidebar items={items} now={now} onOpen={open} />
    ) : (
      <div className="h-full overflow-y-auto [scrollbar-gutter:stable]">
        <ul className="mx-auto flex max-w-3xl flex-col gap-2 px-3 pt-1 pb-3">
          {items.map(item => (
            <li key={item.session_id}>
              <RowButton
                className="flex w-full items-start gap-2.5 rounded-(--portal-radius-settings-card,var(--radius-xl)) bg-(--ui-bg-card) px-4 py-3 text-left hover:bg-[image:linear-gradient(var(--portal-surface-row-hover,var(--chrome-action-hover)),var(--portal-surface-row-hover,var(--chrome-action-hover)))] focus-visible:bg-[image:linear-gradient(var(--portal-surface-row-hover,var(--chrome-action-hover)),var(--portal-surface-row-hover,var(--chrome-action-hover)))] focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring/40"
                onClick={() => open(item)}
              >
                <span
                  aria-label={item.unread ? copy.unread : undefined}
                  className={cn(
                    'mt-1.5 size-1.5 shrink-0 rounded-full',
                    item.unread ? 'bg-(--ui-success)' : 'bg-transparent'
                  )}
                  role={item.unread ? 'status' : undefined}
                />
                <span className="flex min-w-0 flex-1 flex-col gap-0.5">
                  <span className="flex min-w-0 items-center gap-2">
                    <span
                      className={cn(
                        'min-w-0 truncate text-[0.8125rem]',
                        item.unread ? 'font-semibold text-foreground' : 'font-medium text-(--ui-text-secondary)'
                      )}
                    >
                      {item.job_name}
                    </span>
                    {item.running && (
                      <Badge size="xs" variant="warn">
                        {copy.running}
                      </Badge>
                    )}
                    <span className="ml-auto shrink-0 text-[0.6875rem] text-(--ui-text-tertiary) tabular-nums">
                      {relativeTime(item.delivered_at * 1000, now, locale)}
                    </span>
                  </span>
                  <span className="line-clamp-2 text-xs leading-relaxed text-(--ui-text-tertiary)">
                    {item.preview || copy.noPreview}
                  </span>
                </span>
              </RowButton>
            </li>
          ))}
        </ul>
      </div>
    )

  // The redesign's routed page: the same H1, description and rows as Library and Routines. Classic
  // keeps the shared search shell (and its compact top strip) exactly as it was.
  if (portal) {
    return (
      <section {...props} aria-label={copy.title} className={cn('inbox-page', props.className)} data-page-surface="">
        <div className="inbox-stage page-stage">
          <PageHeader
            actions={headerActions}
            description={items.length === 0 ? undefined : copy.emptyDesc}
            title={copy.title}
          />
          <div className="inbox-body">{body}</div>
        </div>
      </section>
    )
  }

  return (
    <PageSearchShell
      {...props}
      searchHidden={items.length === 0}
      searchTrailingAction={headerActions}
      tabs={[{ id: 'all', label: copy.title, meta: loaded ? items.length : null }]}
    >
      {body}
    </PageSearchShell>
  )
}
