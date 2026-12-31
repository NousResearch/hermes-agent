import './inbox.css'

import { useStore } from '@nanostores/react'
import type * as React from 'react'
import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router'

import { TitlebarIcon } from '@/app/shell/titlebar-icon'
import { PageLoader } from '@/components/page-loader'
import { Button } from '@/components/ui/button'
import { EmptyState } from '@/components/ui/empty-state'
import { ErrorState } from '@/components/ui/error-state'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { MINUTE } from '@/lib/time'
import { cn } from '@/lib/utils'
import { $onlyAgent } from '@/store/ask-hermes'
import {
  $inboxItems,
  $inboxLoaded,
  $inboxLoadError,
  $inboxUnsupported,
  type InboxRow,
  markInboxItemRead,
  refreshInbox
} from '@/store/inbox'
import { notifyError } from '@/store/notifications'
import { $profiles, profileLabel } from '@/store/profile'
import { forgetSessionOwnerHintsForSession, requestSessionResume } from '@/store/session'
import { canOpenSessionOwner } from '@/store/session-owner-open'
import { sessionOwnerRouteFromRow } from '@/store/session-request-router'
import { sessionTileDelegate } from '@/store/session-states'
import { usePortalShell } from '@/store/shell-variant'
import type { SessionInfo } from '@/types/hermes'

import { openCronRun } from '../cron/open-cron-run'
import { useRefreshHotkey } from '../hooks/use-refresh-hotkey'
import { openSession, type OpenSessionIntent } from '../open-session'
import { PageSearchShell } from '../page-search-shell'
import { PageHeader } from '../redesign/page-header'
import { CRON_ROUTE } from '../routes'
import { resolveStoredSession } from '../session/hooks/use-session-actions/utils'

import { InboxFilterTabs, InboxNoUnread } from './inbox-filter'
import { InboxGroupCard } from './inbox-group'
import { groupInboxResults } from './inbox-groups'
import { InboxList } from './inbox-list'
import { InboxScroller } from './inbox-scroller'
import { MarkAllReadButton } from './mark-all-read-button'
import { useInboxFilter } from './use-inbox-filter'

type InboxRun = Pick<
  SessionInfo,
  'connection_id' | 'ended_at' | 'id' | 'last_active' | 'profile' | 'scheduler_owned' | 'source'
>

type InboxViewProps = React.ComponentProps<'section'>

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

function useMinuteClock(): number {
  const [now, setNow] = useState(() => Date.now())

  useEffect(() => {
    const id = window.setInterval(() => setNow(Date.now()), MINUTE)

    return () => window.clearInterval(id)
  }, [])

  return now
}

export function InboxView(props: InboxViewProps) {
  const { t } = useI18n()
  const navigate = useNavigate()
  const copy = t.inbox
  const items = useStore($inboxItems)
  const loaded = useStore($inboxLoaded)
  const loadError = useStore($inboxLoadError)
  const unsupported = useStore($inboxUnsupported)
  const onlyAgent = useStore($onlyAgent)
  const labels = new Map(useStore($profiles).map(profile => [profile.name, profileLabel(profile)]))
  const now = useMinuteClock()
  const [refreshing, setRefreshing] = useState(false)

  // Not `try/finally`: the React Compiler skips a component that has one, and every row redraws with it.
  const refresh = () => {
    setRefreshing(true)

    return refreshInbox().finally(() => setRefreshing(false))
  }

  useRefreshHotkey(() => void refresh())

  useEffect(() => {
    void refreshInbox()
  }, [])

  const open = ({ key }: InboxRow, intent: OpenSessionIntent) => {
    // By key: a menu can hold the row as it was when it opened.
    const item = $inboxItems.get().find(row => row.key === key)

    if (!item) {
      return
    }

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

      // Only the main chat consumes this. Left pending by a tab or window, it would answer for a later chat.
      if (intent === 'in-place') {
        requestSessionResume(id, ownerRoute)
      }

      openSession(id, navigate, intent, { ownerRoute, workspaceMode: 'sessions' })
    })

    if (item.unread) {
      markInboxItemRead(item).catch(error => notifyError(error, copy.markReadFailed))
    }
  }

  /** The sidebar's own archive, on the whole stored row, so Undo and the archived list have all of it. */
  const archive = async (item: InboxRow) => {
    const session = await resolveStoredSession(item.session_id, sessionOwnerRouteFromRow(inboxRun(item)))

    if (!session) {
      notifyError(new Error(item.job_name), t.desktop.archiveFailed)

      return
    }

    // The idle sweep may have archived it already: that verb restores a row that says so.
    await sessionTileDelegate()?.archiveSession(item.session_id, { ...session, archived: false })
  }

  const portal = usePortalShell()
  // The name says nothing once it is known to be the only agent on any machine. Classic always keeps it.
  const showAgent = !portal || !onlyAgent
  const filtered = useInboxFilter(items)
  // Classic keeps the whole flat list. A fold holds only what the filter kept, and counts that.
  const groups = portal ? groupInboxResults(filtered) : items.map(item => ({ key: item.key, results: [item] }))
  const agentLabel = (profile: string) => labels.get(profile) ?? profileLabel({ name: profile })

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
    unsupported || (loadError && items.length === 0) ? (
      <div className="grid h-full place-items-center px-6">
        <ErrorState description={unsupported ? copy.unsupported : undefined} title={copy.loadFailed}>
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
    ) : groups.length === 0 ? (
      <InboxNoUnread onRetry={() => void refresh()} retrying={refreshing} />
    ) : (
      <InboxScroller>
        <InboxList>
          {groups.map(group => (
            <li key={group.key}>
              <InboxGroupCard
                agentLabel={showAgent ? agentLabel(group.results[0].profile) : undefined}
                group={group}
                now={now}
                onArchive={archive}
                onOpen={open}
              />
            </li>
          ))}
        </InboxList>
      </InboxScroller>
    )

  // The redesign's routed page: the same H1, description and rows as Library and Routines. Classic
  // keeps the shared search shell (and its compact top strip) exactly as it was.
  if (portal) {
    return (
      <section {...props} aria-label={copy.title} className={cn('inbox-page', props.className)} data-page-surface="">
        <div className="inbox-stage page-stage">
          <PageHeader
            actions={
              <>
                <MarkAllReadButton />
                {refreshControl}
              </>
            }
            description={items.length === 0 ? undefined : t.pageDescriptions.inbox}
            tabs={items.length === 0 ? undefined : <InboxFilterTabs />}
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
      tabs={[{ id: 'all', label: copy.title, meta: loaded && !loadError ? items.length : null }]}
    >
      {body}
    </PageSearchShell>
  )
}
