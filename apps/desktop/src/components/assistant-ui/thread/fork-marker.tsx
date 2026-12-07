import { useAuiState } from '@assistant-ui/react'
import { type MouseEvent, type ReactElement, useContext, useMemo } from 'react'

import { usePortalBranchCopy } from '@/app/chat/sidebar/portal/portal-branch-copy'
import { openSession, openSessionIntentFromModifiers } from '@/app/open-session'
import { StableNavigateContext } from '@/app/stable-navigate'
import { sessionTitle } from '@/lib/chat-runtime'
import { forkParentId } from '@/lib/session-branch-tree'
import { useStoresSelector } from '@/lib/use-session-slice'
import {
  $cronSessions,
  $messagingSessions,
  $sessions,
  requestSessionResume,
  sessionMatchesStoredId
} from '@/store/session'
import { type SessionOwnerRoute, sessionOwnerRouteFromRow } from '@/store/session-request-router'
import type { SessionInfo } from '@/types/hermes'

import type { MessageGroup } from './list'

export interface BranchForkInfo {
  forkMessageCount: number | null
  ownerRoute: SessionOwnerRoute | undefined
  parentId: string
  parentTitle: string
  startedAt: number
}

function sameOwner(left: SessionInfo, right: SessionInfo): boolean {
  return (
    (left.connection_id?.trim() || '') === (right.connection_id?.trim() || '') &&
    ((left.profile ?? '').trim() || 'default') === ((right.profile ?? '').trim() || 'default')
  )
}

function findSessionInPool(pool: readonly SessionInfo[], id: string): SessionInfo | undefined {
  return pool.find(row => sessionMatchesStoredId(row, id))
}

function findParentInPool(pool: readonly SessionInfo[], parentId: string, child: SessionInfo): SessionInfo | undefined {
  return (
    pool.find(row => sameOwner(row, child) && sessionMatchesStoredId(row, parentId)) ??
    pool.find(row => sessionMatchesStoredId(row, parentId))
  )
}

/**
 * Compute the group index where the single branch fork divider belongs:
 * - Returns an index in `0..groups.length` meaning "render immediately before `groups[index]`"
 *   (or after the last group when equal to `groups.length`).
 * - Prefers exact `forkMessageCount` when known (desktop-created branches).
 * - Otherwise compares each group's opening message timestamp against `startedAt`
 *   (cloned parent rows keep their pre-fork timestamps; new branch rows are `>= startedAt`).
 * - Falls back cleanly to `0` (top of branch) when no inherited messages are loaded.
 */
export function resolveBranchForkIndex(
  groups: readonly MessageGroup[],
  messageTimestamps: readonly (number | undefined)[],
  forkInfo: Pick<BranchForkInfo, 'forkMessageCount' | 'startedAt'>
): number {
  if (groups.length === 0) {
    return 0
  }

  if (forkInfo.forkMessageCount !== null && forkInfo.forkMessageCount >= 0) {
    if (forkInfo.forkMessageCount === 0) {
      return 0
    }

    for (let groupIndex = 0; groupIndex < groups.length; groupIndex += 1) {
      const group = groups[groupIndex]
      const firstIndex = group.kind === 'turn' ? group.indices[0] : group.index

      if (firstIndex >= forkInfo.forkMessageCount) {
        return groupIndex
      }
    }

    return groups.length
  }

  if (forkInfo.startedAt > 0) {
    let sawInheritedTimestamp = false

    for (let groupIndex = 0; groupIndex < groups.length; groupIndex += 1) {
      const group = groups[groupIndex]
      const firstIndex = group.kind === 'turn' ? group.indices[0] : group.index
      const ts = messageTimestamps[firstIndex]

      if (typeof ts !== 'number' || !Number.isFinite(ts) || ts <= 0) {
        continue
      }

      if (ts >= forkInfo.startedAt - 0.001) {
        return groupIndex
      }

      sawInheritedTimestamp = true
    }

    return sawInheritedTimestamp ? groups.length : 0
  }

  return 0
}

/**
 * Subscribe to the current session's branch provenance without re-rendering the transcript
 * when unrelated sessions update in the sidebar stores.
 */
export function useBranchForkInfo(
  sessionId: string | null | undefined,
  sessionKey: string | null | undefined,
  enabled: boolean
): BranchForkInfo | null {
  const serialized = useStoresSelector([$sessions, $messagingSessions, $cronSessions], () => {
    if (!enabled) {
      return ''
    }

    const lookupId = (sessionKey || sessionId || '').trim()

    if (!lookupId) {
      return ''
    }

    const pool = [...$sessions.get(), ...$messagingSessions.get(), ...$cronSessions.get()]
    const current = findSessionInPool(pool, lookupId) ?? (sessionId ? findSessionInPool(pool, sessionId) : undefined)

    if (!current) {
      return ''
    }

    const parentId = forkParentId(current)

    if (!parentId) {
      return ''
    }

    const parent = findParentInPool(pool, parentId, current)
    const parentTitle = parent ? sessionTitle(parent) : ''
    const owner = sessionOwnerRouteFromRow(parent ?? current)
    const forkCount =
      typeof current.fork_message_count === 'number' && Number.isFinite(current.fork_message_count)
        ? current.fork_message_count
        : null

    return JSON.stringify({
      forkMessageCount: forkCount,
      ownerRoute: owner,
      parentId: parent?.id ?? parentId,
      parentTitle,
      startedAt: current.started_at || 0
    } satisfies BranchForkInfo)
  })

  return useMemo(() => (serialized ? (JSON.parse(serialized) as BranchForkInfo) : null), [serialized])
}

/**
 * Single centered fork boundary divider inside a Portal branched conversation transcript
 * (Figma 3159:10935): two 16px × 1px hairlines framing "Branched from <Parent Title>".
 */
export function BranchForkMarker({ fork, visible = true }: { fork: BranchForkInfo | null; visible?: boolean }) {
  const copy = usePortalBranchCopy()
  const navigate = useContext(StableNavigateContext)

  if (!fork || !visible) {
    return null
  }

  const parentTitle = fork.parentTitle.trim() || copy.untitledChat
  const handleOpenParent = (event: MouseEvent<HTMLButtonElement>) => {
    requestSessionResume(fork.parentId)
    openSession(
      fork.parentId,
      navigate ?? (() => {}),
      openSessionIntentFromModifiers(event, 'in-place'),
      {
        ownerRoute: fork.ownerRoute,
        workspaceMode: 'sessions'
      }
    )
  }

  return (
    <div className="portal-branch-fork-marker" data-slot="branch-fork-marker" role="separator">
      <span aria-hidden="true" className="portal-branch-fork-rule" />
      <span className="portal-branch-fork-label">
        {copy.branchedFrom.before}
        <button
          aria-label={copy.openParentChat(parentTitle)}
          className="portal-branch-fork-link"
          data-slot="branch-fork-parent-link"
          onClick={handleOpenParent}
          type="button"
        >
          {parentTitle}
        </button>
        {copy.branchedFrom.after}
      </span>
      <span aria-hidden="true" className="portal-branch-fork-rule" />
    </div>
  )
}
/** Resolve both the current branch provenance and the visible group index for the single fork marker. */
export function useThreadBranchFork(
  sessionId: string | null | undefined,
  sessionKey: string | null | undefined,
  enabled: boolean,
  groups: readonly MessageGroup[],
  hiddenCount: number
): { fork: BranchForkInfo | null; visibleIndex: number | null } {
  const fork = useBranchForkInfo(sessionId, sessionKey, enabled)
  const timestampsSig = useAuiState(s =>
    fork
      ? s.thread.messages
          .map(message => {
            const custom = message.metadata?.custom as { timelineTimestamp?: number } | undefined

            if (typeof custom?.timelineTimestamp === 'number' && Number.isFinite(custom.timelineTimestamp)) {
              return String(custom.timelineTimestamp)
            }

            return message.createdAt ? String(message.createdAt.getTime() / 1000) : ''
          })
          .join(',')
      : ''
  )

  const visibleIndex = useMemo(() => {
    if (!fork) {
      return null
    }

    if (groups.length === 0) {
      return 0
    }

    const timestamps = timestampsSig ? timestampsSig.split(',').map(v => (v ? Number(v) : undefined)) : []
    const absolute = resolveBranchForkIndex(groups, timestamps, fork)

    return absolute < hiddenCount ? null : absolute - hiddenCount
  }, [fork, groups, hiddenCount, timestampsSig])

  return { fork, visibleIndex }
}

/** Insert the single fork divider at `visibleIndex` inside the rendered turn rows. */
export function spliceBranchForkMarker(
  rendered: ReactElement[],
  fork: BranchForkInfo | null,
  visibleIndex: number | null
): ReactElement[] {
  if (!fork || visibleIndex === null) {
    return rendered
  }

  const index = Math.max(0, Math.min(visibleIndex, rendered.length))

  return [...rendered.slice(0, index), <BranchForkMarker fork={fork} key="branch-fork-marker" />, ...rendered.slice(index)]
}

