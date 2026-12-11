import type { SessionInfo } from '@/hermes'
import {
  calendarBucket,
  localeWeekStartDay,
  SECOND,
  type SessionBucket,
  sessionBucketLabel,
  type SessionBucketLabels
} from '@/lib/time'
import { type SessionDotState, sessionStatusBucket, type SessionStatusBucket } from '@/store/session-dot-state'

import { groupPortalBranches, type PortalBranchCluster } from './portal-branch-groups'
import { effectivePortalDotState } from './portal-session-filter'

export interface PortalSessionGroup {
  /** Number of top-level conversations (clusters) in this group. */
  count: number
  key: string
  label: string
  sessions: SessionInfo[]
  status?: SessionStatusBucket
}

export const PORTAL_STATUS_GROUP_ORDER: readonly SessionStatusBucket[] = [
  'needs-input',
  'working',
  'unread',
  'draft',
  'idle'
]

function clusterSessions(cluster: PortalBranchCluster): SessionInfo[] {
  return cluster.branches.length > 0 ? [cluster.parent, ...cluster.branches] : [cluster.parent]
}

function clusterActivitySeconds(cluster: PortalBranchCluster, nowMs: number): number {
  const parent = cluster.parent

  return parent.last_active || parent.started_at || nowMs / SECOND
}

/**
 * Group an agent's sessions into coarse calendar buckets (Today, Yesterday, Earlier this week, …).
 *
 * Grouping runs on branch clusters so user branches stay nested under their parent conversation
 * instead of splitting across date dividers. Buckets are ordered newest-first even when rows inside
 * each bucket are sorted by tokens, cost, or status.
 */
export function groupPortalSessionsByDate(
  sessions: readonly SessionInfo[],
  labels: SessionBucketLabels,
  nowMs = Date.now(),
  weekStartsOn = localeWeekStartDay()
): PortalSessionGroup[] {
  if (sessions.length === 0) {
    return []
  }

  const clusters = groupPortalBranches(sessions, { preserveOrder: true })
  const byKey = new Map<string, { bucket: SessionBucket; count: number; sessions: SessionInfo[] }>()

  for (const cluster of clusters) {
    const bucket = calendarBucket(clusterActivitySeconds(cluster, nowMs), nowMs, weekStartsOn)
    let entry = byKey.get(bucket.key)

    if (!entry) {
      entry = { bucket, count: 0, sessions: [] }
      byKey.set(bucket.key, entry)
    }

    entry.count += 1
    entry.sessions.push(...clusterSessions(cluster))
  }

  return [...byKey.values()]
    .sort((a, b) => b.bucket.at - a.bucket.at)
    .map(({ bucket, count, sessions: grouped }) => ({
      count,
      key: `date:${bucket.key}`,
      label: sessionBucketLabel(bucket, labels),
      sessions: grouped
    }))
}

/**
 * Group an agent's sessions by live status bucket (Needs input → Working → Unread → Draft → Idle).
 *
 * Branch children ride with their parent cluster, matching Classic's status grouping. Empty buckets
 * are omitted.
 */
export function groupPortalSessionsByStatus(
  sessions: readonly SessionInfo[],
  dotStates: Readonly<Record<string, SessionDotState>>,
  labels: Readonly<Record<SessionStatusBucket, string>>
): PortalSessionGroup[] {
  if (sessions.length === 0) {
    return []
  }

  const clusters = groupPortalBranches(sessions, { preserveOrder: true })
  const byStatus = new Map<SessionStatusBucket, { count: number; sessions: SessionInfo[] }>()

  for (const cluster of clusters) {
    const status = cluster.parent.provisional
      ? 'draft'
      : sessionStatusBucket(effectivePortalDotState(cluster.parent, dotStates))
    let entry = byStatus.get(status)

    if (!entry) {
      entry = { count: 0, sessions: [] }
      byStatus.set(status, entry)
    }

    entry.count += 1
    entry.sessions.push(...clusterSessions(cluster))
  }

  const groups: PortalSessionGroup[] = []

  for (const status of PORTAL_STATUS_GROUP_ORDER) {
    const entry = byStatus.get(status)

    if (!entry || entry.count === 0) {
      continue
    }

    groups.push({
      count: entry.count,
      key: `status:${status}`,
      label: labels[status],
      sessions: entry.sessions,
      status
    })
  }

  return groups
}
