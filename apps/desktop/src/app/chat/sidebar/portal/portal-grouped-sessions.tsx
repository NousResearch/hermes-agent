import { type ComponentProps, useMemo, useState } from 'react'

import { sessionDotClassName } from '@/app/chat/session-status-dot'
import { RowButton } from '@/components/ui/row-button'
import type { SessionInfo } from '@/hermes'
import { useI18n } from '@/i18n'
import { ChevronDown } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { hasLiveTurn, type SessionDotState, type SessionStatusBucket } from '@/store/session-dot-state'

import { type SessionListCap, SimplifiedSessionList } from '../simplified-session-list'

import { capAgentChats, liftsFoldedUnread, MAX_FOLDED_UNREAD_KEEP } from './agent-chat-cap'
import { groupPortalBranches, type PortalBranchCluster } from './portal-branch-groups'
import { groupPortalSessionsByDate, groupPortalSessionsByStatus } from './portal-session-groups'

type SharedListProps = Omit<ComponentProps<typeof SimplifiedSessionList>, 'cap' | 'onReorder' | 'sessions'>

interface PortalGroupedSessionsProps extends SharedListProps {
  cap?: SessionListCap
  dotStates: Readonly<Record<string, SessionDotState>>
  grouping: 'date' | 'status'
  sessions: SessionInfo[]
}

function clusterRows(cluster: PortalBranchCluster): SessionInfo[] {
  return cluster.branches.length > 0 ? [cluster.parent, ...cluster.branches] : [cluster.parent]
}

/**
 * Render one agent's sessions partitioned into collapsible Date or Status groups.
 *
 * Folding (`cap`) runs on the agent's top-level clusters before bucketing so the resting height cap,
 * Show more / Load more, and Show fewer work the same way as the flat and project views.
 */
export function PortalGroupedSessions({
  cap,
  dotStates,
  grouping,
  searching,
  sessions,
  ...listProps
}: PortalGroupedSessionsProps) {
  const { t } = useI18n()
  const [collapsed, setCollapsed] = useState<Record<string, boolean>>({})
  const now = Date.now()

  const fold = useMemo(() => {
    const clusters = groupPortalBranches(sessions, { preserveOrder: true })

    if (!cap || searching) {
      return {
        collapsible: false,
        foldable: false,
        hiddenCount: 0,
        isExpanded: false,
        visibleSessions: sessions
      }
    }

    const isSelected = (row: SessionInfo) => Boolean(listProps.activeSessionId && row.id === listProps.activeSessionId)
    const keepCluster = (cluster: PortalBranchCluster) =>
      clusterRows(cluster).some(row => row.provisional || isSelected(row) || hasLiveTurn(dotStates[row.id] ?? 'idle'))
    const softKeepCluster = (cluster: PortalBranchCluster) =>
      clusterRows(cluster).some(
        row =>
          (row.unread === true || (dotStates[row.id] ?? 'idle') === 'unread') &&
          liftsFoldedUnread(row.last_active || row.started_at, now)
      )
    const isProvisional = (cluster: PortalBranchCluster) => Boolean(cluster.parent.provisional)
    const extra = cap.extra ?? 0
    const folded = capAgentChats(clusters, cap.limit + extra, keepCluster, {
      maxSoftKeep: MAX_FOLDED_UNREAD_KEEP,
      softKeep: softKeepCluster,
      uncounted: isProvisional
    })
    const baseFolded = capAgentChats(clusters, cap.limit, keepCluster, {
      maxSoftKeep: MAX_FOLDED_UNREAD_KEEP,
      softKeep: softKeepCluster,
      uncounted: isProvisional
    })
    const shown = cap.showAll ? clusters : folded
    const hiddenCount = Math.max(0, clusters.length - shown.length)
    const isExpanded = cap.showAll || extra > 0
    const collapsible = isExpanded && baseFolded.length < clusters.length
    const foldable = hiddenCount > 0 || Boolean(cap.loadMore) || collapsible

    return {
      collapsible,
      foldable,
      hiddenCount,
      isExpanded,
      visibleSessions: shown.flatMap(clusterRows)
    }
  }, [cap, dotStates, listProps.activeSessionId, now, searching, sessions])

  const statusLabels: Record<SessionStatusBucket, string> = useMemo(
    () => ({
      draft: t.sidebar.filter.draft,
      idle: t.sidebar.filter.idle,
      'needs-input': t.sidebar.filter.needsInput,
      unread: t.sidebar.filter.unread,
      working: t.sidebar.filter.working
    }),
    [t.sidebar.filter]
  )

  const groups = useMemo(
    () =>
      grouping === 'date'
        ? groupPortalSessionsByDate(fold.visibleSessions, t.sidebar.dateDivider, now)
        : groupPortalSessionsByStatus(fold.visibleSessions, dotStates, statusLabels),
    [dotStates, fold.visibleSessions, grouping, now, statusLabels, t.sidebar.dateDivider]
  )

  return (
    <div className="portal-grouped-sessions" data-grouping={grouping} data-slot="portal-grouped-sessions">
      {groups.map(group => {
        const open = !collapsed[group.key]

        return (
          <section
            className="portal-session-group"
            data-group-key={group.key}
            data-slot="portal-session-group"
            key={group.key}
          >
            <RowButton
              aria-expanded={open}
              className="portal-session-group-header"
              data-open={open ? 'true' : 'false'}
              data-slot="portal-session-group-header"
              onClick={() => setCollapsed(current => ({ ...current, [group.key]: !current[group.key] }))}
            >
              <ChevronDown aria-hidden className="portal-session-group-chevron" />
              {group.status ? (
                <span
                  aria-hidden
                  className={cn(
                    'shrink-0',
                    group.status === 'idle'
                      ? cn(sessionDotClassName('idle'), 'bg-muted-foreground')
                      : sessionDotClassName(group.status)
                  )}
                />
              ) : null}
              <span className="portal-session-group-label">{group.label}</span>
              <span aria-hidden className="portal-session-group-count">
                {group.count}
              </span>
            </RowButton>
            {open ? <SimplifiedSessionList {...listProps} searching={searching} sessions={group.sessions} /> : null}
          </section>
        )
      })}
      {fold.foldable && cap ? (
        <div
          className="portal-session-more-row"
          data-expanded={fold.isExpanded ? 'true' : undefined}
          data-slot="portal-session-more-row"
        >
          {fold.hiddenCount > 0 ? (
            <RowButton
              aria-expanded={fold.isExpanded}
              className="portal-session-more"
              onClick={cap.onShowMore ?? cap.onToggle}
            >
              {t.simplifiedAgents.showMoreChats}
            </RowButton>
          ) : (
            cap.loadMore && (
              <RowButton
                aria-busy={cap.loadMore.loading || undefined}
                className="portal-session-more"
                data-load-more=""
                disabled={cap.loadMore.loading}
                onClick={cap.loadMore.onLoad}
              >
                {cap.loadMore.loading ? t.sidebar.loading : t.sidebar.loadMore}
              </RowButton>
            )
          )}
          {fold.collapsible ? (
            <RowButton
              aria-expanded={true}
              className="portal-session-more portal-session-less"
              onClick={event => {
                const group = event.currentTarget.closest('[data-slot="agent-group"]')
                ;(cap.onShowLess ?? cap.onToggle)()
                requestAnimationFrame(() => group?.scrollIntoView?.({ block: 'nearest' }))
              }}
            >
              {t.simplifiedAgents.showFewerChats}
            </RowButton>
          ) : null}
        </div>
      ) : null}
    </div>
  )
}
