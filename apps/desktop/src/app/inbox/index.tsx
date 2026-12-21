import './inbox.css'

import { useStore } from '@nanostores/react'
import type * as React from 'react'
import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router'

import { TitlebarIcon } from '@/app/shell/titlebar-icon'
import { PageLoader } from '@/components/page-loader'
import { AgentOrb } from '@/components/ui/agent-orb'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { EmptyState } from '@/components/ui/empty-state'
import { ErrorState } from '@/components/ui/error-state'
import { RowButton } from '@/components/ui/row-button'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { MINUTE, relativeTime } from '@/lib/time'
import { cn } from '@/lib/utils'
import {
  $inboxItems,
  $inboxLoaded,
  $inboxLoadError,
  type InboxItem,
  inboxItemKey,
  markInboxItemRead,
  refreshInbox
} from '@/store/inbox'
import { notify, notifyError } from '@/store/notifications'
import { $activeGatewayProfile, $profiles, defaultAgentDisplayName, profileLabel } from '@/store/profile'
import { forgetSessionOwnerHintsForSession, requestSessionResume } from '@/store/session'
import { usePortalShell } from '@/store/shell-variant'
import type { SessionInfo } from '@/types/hermes'

import { openCronRun } from '../cron/open-cron-run'
import { useRefreshHotkey } from '../hooks/use-refresh-hotkey'
import { openSession } from '../open-session'
import { PageSearchShell } from '../page-search-shell'
import { PageHeader } from '../redesign/page-header'
import { CRON_ROUTE } from '../routes'

import { InboxChatGoneError, openInboxMessage } from './open-message'

type InboxRun = Pick<SessionInfo, 'ended_at' | 'id' | 'last_active' | 'profile' | 'scheduler_owned' | 'source'>

type InboxViewProps = React.ComponentProps<'section'>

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

function useMinuteClock(): number {
  const [now, setNow] = useState(() => Date.now())

  useEffect(() => {
    const id = window.setInterval(() => setNow(Date.now()), MINUTE)

    return () => window.clearInterval(id)
  }, [])

  return now
}

export function InboxView(props: InboxViewProps) {
  const { locale, t } = useI18n()
  const navigate = useNavigate()
  const copy = t.inbox
  const items = useStore($inboxItems)
  const loaded = useStore($inboxLoaded)
  const loadError = useStore($inboxLoadError)
  const profile = useStore($activeGatewayProfile)
  const profiles = useStore($profiles)
  const now = useMinuteClock()

  const senderName = (name: string) => {
    const info = profiles.find(candidate => candidate.name === name)

    // The chat identity's rung: the Bot Mode title, then the profile's label.
    return info ? (info.bot_title || '').trim() || profileLabel(info) : defaultAgentDisplayName(name)
  }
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

  // The sidebar's door for an untagged (active-profile) row: an explicit
  // resume, then focus it wherever it already is or load it into main.
  const open = (item: InboxItem) => {
    if (item.kind === 'message') {
      // A message in an ongoing chat: that chat, at that message. Read once it opened.
      openInboxMessage(item, navigate)
        .then(opened => {
          if (opened && item.unread) {
            return markInboxItemRead(item)
          }
        })
        .catch(error => {
          if (!(error instanceof InboxChatGoneError)) {
            // A failed open (a transport blip, a refused open) leaves the row as it was.
            notifyError(error, copy.openFailed)

            return
          }

          // Its chat is confirmed deleted: nothing opened (no replacement). Say so, and read the row:
          // no chat will ever show the message, so it would otherwise stay unread forever.
          notify({ kind: 'info', message: copy.messageGone })

          if (item.unread) {
            markInboxItemRead(item).catch(readError => notifyError(readError, copy.markReadFailed))
          }
        })

      return
    }

    openCronRun(inboxRun(item, profile), id => {
      forgetSessionOwnerHintsForSession(id)
      requestSessionResume(id)
      openSession(id, navigate)
    })

    if (item.unread) {
      markInboxItemRead(item.session_id).catch(error => notifyError(error, copy.markReadFailed))
    }
  }

  const portal = usePortalShell()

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
    ) : (
      <div className="h-full overflow-y-auto [scrollbar-gutter:stable]">
        <ul className="mx-auto flex max-w-3xl flex-col gap-2 px-3 pt-1 pb-3">
          {items.map(item => (
            <li key={inboxItemKey(item)}>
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
                <AgentOrb className="mt-0.5 size-7 shrink-0" profile={item.profile || profile} />
                <span className="flex min-w-0 flex-1 flex-col gap-0.5">
                  <span className="min-w-0 truncate text-[0.6875rem] font-medium text-(--ui-text-secondary)">
                    {senderName(item.profile || profile)}
                  </span>
                  <span className="flex min-w-0 items-center gap-2">
                    <span
                      className={cn(
                        'min-w-0 truncate text-[0.8125rem]',
                        item.unread ? 'font-semibold text-foreground' : 'font-medium text-(--ui-text-secondary)'
                      )}
                    >
                      {item.headline || item.job_name}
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
                    {item.kind === 'message' ? item.source || copy.fromChat : item.preview || copy.noPreview}
                  </span>
                  {item.kind === 'message' && item.reason ? (
                    <span
                      className="line-clamp-1 text-[0.6875rem] text-(--ui-text-tertiary) italic"
                      data-slot="inbox-row-reason"
                    >
                      {item.reason}
                    </span>
                  ) : null}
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
            actions={refreshControl}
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
      searchTrailingAction={refreshControl}
      tabs={[{ id: 'all', label: copy.title, meta: loaded ? items.length : null }]}
    >
      {body}
    </PageSearchShell>
  )
}
