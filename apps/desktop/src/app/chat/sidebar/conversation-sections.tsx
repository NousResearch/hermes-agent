import { useStore } from '@nanostores/react'
import { type ComponentProps, useState } from 'react'

import { PlatformAvatar } from '@/app/messaging/platform-icon'
import type { DesktopConnectionsRegistry } from '@/global'
import { normalizeSessionSource, sessionSourceLabel } from '@/lib/session-source'
import { cn } from '@/lib/utils'
import { $sidebarCronOpen, setSidebarCronOpen } from '@/store/layout'
import { messagingTotalsKey } from '@/store/profile'
import type { SessionInfo } from '@/types/hermes'

import { SidebarCronJobsSection } from './cron-jobs-section'
import { buildGatewaySessionGroups, scopeGatewaySessionGroups } from './gateway-group-model'
import { SidebarLoadMoreRow } from './load-more-row'
import { sessionRecency as sessionTime } from './projects'
import { SidebarSessionsSection } from './sessions-section'

export interface MessagingSection {
  sourceId: string
  label: string
  sessions: SessionInfo[]
  total: number
  hasMore: boolean
}

type ConversationActions = Pick<ComponentProps<typeof SidebarSessionsSection>,
  'onArchiveSession' | 'onDeleteSession' | 'onResumeSession' | 'onTogglePin' | 'onToggleUnread'>

interface ConversationSectionsProps {
  activeSessionId: string | null
  actions: ConversationActions
  workflows: SessionInfo[]
  workflowsLabel: string
  showAllProfiles: boolean
  visible: boolean
  cron: Pick<ComponentProps<typeof SidebarCronJobsSection>, 'jobs' | 'label' | 'onManageJob' | 'onTriggerJob'>
  messaging: {
    groups: MessagingSection[]
    visibleRows: Record<string, number>
    pending: Record<string, boolean>
    openIds: string[]
    contentClassName: string
    initialRows: number
    loadStep: number
    toggle: (id: string) => void
    reveal: (id: string, count: number, hasMore: boolean) => void
    owners?: { registry: DesktopConnectionsRegistry | null; colors: Record<string, string> }
  }
}

/** Render the independent workflow-chat and messaging sections with normal session row actions. */
export function SidebarConversationSections({ activeSessionId, actions, workflows, workflowsLabel,
  showAllProfiles, visible, messaging, cron }: ConversationSectionsProps) {
  const [workflowsOpen, setWorkflowsOpen] = useState(true)
  const cronOpen = useStore($sidebarCronOpen)
  if (!visible) {
    return null
  }
  const contentClassName = cn('flex max-h-56 flex-col gap-px pb-1.75', messaging.contentClassName)
  return <>
    {messaging.groups.map(group => {
      const shown = messaging.visibleRows[group.sourceId] ?? messaging.initialRows
      const sessions = group.sessions.slice(0, shown)
      const showMore = shown < group.sessions.length || group.hasMore
      const owners = messaging.owners && scopeGatewaySessionGroups(
        buildGatewaySessionGroups(sessions, messaging.owners.registry, messaging.owners.colors),
        `messaging:${group.sourceId}`
      )
      return <SidebarSessionsSection key={group.sourceId} {...actions}
        activeSessionId={activeSessionId} contentClassName={contentClassName} embeddedGroups
        emptyState={null} footer={showMore ? <SidebarLoadMoreRow loading={Boolean(messaging.pending[group.sourceId])}
          onClick={() => messaging.reveal(group.sourceId, group.sessions.length, group.hasMore)}
          step={Math.min(messaging.loadStep, Math.max(0, group.total - sessions.length))} /> : null} groups={owners}
        label={group.label}
        labelIcon={<PlatformAvatar className="size-4 rounded-[4px] text-[0.5625rem] [&_svg]:size-3"
          platformId={group.sourceId} platformName={group.label} />}
        onToggle={() => messaging.toggle(group.sourceId)} open={messaging.openIds.includes(group.sourceId)}
        pinned={false} rootClassName="shrink-0 p-0" sessions={sessions}
        showProfileTags={showAllProfiles && !messaging.owners} />
    })}
    {workflows.length > 0 && <SidebarSessionsSection {...actions}
      activeSessionId={activeSessionId} contentClassName={contentClassName} emptyState={null} label={workflowsLabel}
      onToggle={() => setWorkflowsOpen(!workflowsOpen)} open={workflowsOpen} pinned={false}
      rootClassName="shrink-0 p-0" sessions={workflows} showProfileTags={showAllProfiles} />}
    {cron.jobs.length > 0 && <SidebarCronJobsSection {...cron} onOpenRun={actions.onResumeSession}
      onToggle={() => setSidebarCronOpen(!cronOpen)} open={cronOpen} />}
  </>
}

/** Build recency-ordered platform groups and discount rows shown in Pinned. */
export function summarizeMessagingSections(visibleMessagingSessions: SessionInfo[],
  messagingPlatformTotals: Record<string, number>, messagingTruncated: boolean,
  isPinnedSession: (session: SessionInfo) => boolean, messagingProfile: string): MessagingSection[] {
  if (!visibleMessagingSessions.length) {
    return []
  }

  const bySource = new Map<string, SessionInfo[]>()
  // Rows this platform owns that the Pinned section is showing instead. The
  // backend's per-platform total counts them, so discount it or "load more"
  // promises rows that will never appear.
  const pinnedBySource = new Map<string, number>()

  for (const session of visibleMessagingSessions) {
    const sourceId = normalizeSessionSource(session.source)

    if (!sourceId) {
      continue
    }

    if (isPinnedSession(session)) {
      pinnedBySource.set(sourceId, (pinnedBySource.get(sourceId) ?? 0) + 1)

      continue
    }

    const list = bySource.get(sourceId) ?? []
    list.push(session)
    bySource.set(sourceId, list)
  }

  return [...bySource.entries()]
    .map(([sourceId, list]) => {
      const ordered = [...list].sort((a, b) => sessionTime(b) - sessionTime(a))
      const known = messagingPlatformTotals[messagingTotalsKey(messagingProfile, sourceId)]
      const unpinnedKnown = known == null ? null : Math.max(0, known - (pinnedBySource.get(sourceId) ?? 0))
      const total = Math.max(ordered.length, unpinnedKnown ?? 0)

      return {
        // Known exact total → more exist iff total exceeds loaded; otherwise
        // the seed fetch was capped, so assume more until a per-platform load
        // resolves the count.
        hasMore: unpinnedKnown != null ? unpinnedKnown > ordered.length : messagingTruncated,
        label: sessionSourceLabel(sourceId) ?? sourceId,
        sessions: ordered,
        sourceId,
        total
      }
    })
    .sort((a, b) => sessionTime(b.sessions[0]) - sessionTime(a.sessions[0]))
}
