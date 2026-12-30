import { useAuiState } from '@assistant-ui/react'
import { cloneElement, type MouseEvent, type ReactElement, useContext, useMemo } from 'react'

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
import { canOpenSessionOwner } from '@/store/session-owner-open'
import { type SessionOwnerRoute, sessionOwnerRouteFromRow } from '@/store/session-request-router'
import type { SessionInfo } from '@/types/hermes'

import type { MessageGroup } from './list'

export interface BranchForkInfo {
  /** Durable SQLite message row id of the last inherited message copied into this branch (0 if empty). */
  forkAfterRowId: number | null
  /** Optimistic projected message count before the branch is hydrated with durable row ids. */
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
  // Never cross-match a same-ID conversation owned by another profile or remote connection.
  return pool.find(row => sameOwner(row, child) && sessionMatchesStoredId(row, parentId))
}

function groupDurableRowId(group: MessageGroup, messageRowIds: readonly (number | undefined)[]): number | undefined {
  if (group.kind === 'standalone') {
    return messageRowIds[group.index]
  }

  for (const index of group.indices) {
    const id = messageRowIds[index]

    if (typeof id === 'number' && Number.isFinite(id)) {
      return id
    }
  }

  return undefined
}

/**
 * True when `index` sits exactly on a durable fork boundary: the group before it is the last
 * inherited row and the group at it is the first post-fork row. Such a boundary is real even
 * between two standalone (widget) groups, so it must not be snapped past.
 */
function isExactDurableForkBoundary(
  groups: readonly MessageGroup[],
  messageRowIds: readonly (number | undefined)[],
  index: number,
  forkAfterRowId: number
): boolean {
  if (index <= 0 || index >= groups.length) {
    return false
  }

  const prevRowId = groupDurableRowId(groups[index - 1], messageRowIds)
  const nextRowId = groupDurableRowId(groups[index], messageRowIds)

  // Folded `role='tool'` rows and empty closing rows can put the previous visible row below
  // `forkAfterRowId` even when the boundary is exact; only a synthetic row with no durable id
  // (or a next row that is still inherited) disqualifies it.
  return (
    typeof prevRowId === 'number' &&
    prevRowId <= forkAfterRowId &&
    typeof nextRowId === 'number' &&
    nextRowId > forkAfterRowId
  )
}

function resolveIndexByRowId(
  groups: readonly MessageGroup[],
  messageRowIds: readonly (number | undefined)[],
  forkAfterRowId: number
): number | null {
  if (forkAfterRowId === 0) {
    return 0
  }

  let lastInheritedIndex = -1
  let firstPostForkIndex = -1

  for (let groupIndex = 0; groupIndex < groups.length; groupIndex += 1) {
    const rowId = groupDurableRowId(groups[groupIndex], messageRowIds)

    if (typeof rowId !== 'number' || !Number.isFinite(rowId)) {
      continue
    }

    if (rowId <= forkAfterRowId) {
      lastInheritedIndex = groupIndex
    } else if (firstPostForkIndex === -1) {
      firstPostForkIndex = groupIndex
    }
  }

  if (lastInheritedIndex >= 0) {
    // Everything up through `lastInheritedIndex` is inherited (ignoring synthetic/unpersisted
    // rows with no durable rowId that sit inside inherited history). If an unpersisted
    // optimistic user turn follows `lastInheritedIndex`, place the divider before it.
    if (firstPostForkIndex > lastInheritedIndex) {
      for (let idx = lastInheritedIndex + 1; idx < firstPostForkIndex; idx += 1) {
        if (groups[idx].kind === 'turn') {
          return idx
        }
      }

      return firstPostForkIndex
    }

    return lastInheritedIndex + 1
  }

  return firstPostForkIndex >= 0 ? 0 : null
}

/**
 * Never splice a branch divider between two consecutive standalone (non-user / tool-call) groups,
 * except before a reply that starts a new turn after a hidden prompt (e.g. an inline widget action).
 */
function snapOutOfStandaloneRun(
  groups: readonly MessageGroup[],
  index: number,
  afterHiddenPromptFlags: readonly boolean[] = []
): number {
  let cursor = index

  while (cursor > 0 && cursor < groups.length && groups[cursor - 1].kind === 'standalone') {
    const current = groups[cursor]

    if (current.kind !== 'standalone' || afterHiddenPromptFlags[current.index] === true) {
      break
    }

    cursor += 1
  }

  return cursor
}

/**
 * Compute the group index where the single branch fork divider belongs:
 * - Returns an index in `0..groups.length` meaning "render immediately before `groups[index]`"
 *   (or after the last group when equal to `groups.length`).
 * - Anchors first to durable `forkAfterRowId` matched against each group's message `rowId` so
 *   folded `role='tool'` rows never skew boundary placement.
 * - Falls back to projected `forkMessageCount` for optimistic pre-reload branches, then
 *   `startedAt` timestamps for legacy pre-marker rows.
 * - Never splices mid-run between consecutive standalone assistant/tool-call groups, unless the
 *   next group starts a turn after a hidden prompt.
 */
export function resolveBranchForkIndex(
  groups: readonly MessageGroup[],
  messageTimestamps: readonly (number | undefined)[],
  forkInfo: Pick<BranchForkInfo, 'forkAfterRowId' | 'forkMessageCount' | 'startedAt'>,
  messageRowIds: readonly (number | undefined)[] = [],
  afterHiddenPromptFlags: readonly boolean[] = []
): number {
  if (groups.length === 0) {
    return 0
  }

  if (forkInfo.forkAfterRowId !== null && forkInfo.forkAfterRowId >= 0) {
    const byRowId = resolveIndexByRowId(groups, messageRowIds, forkInfo.forkAfterRowId)

    if (byRowId !== null) {
      // A boundary that lands exactly between the last inherited durable row and the next
      // durable row is a real fork point even when both sides are standalone (widget) rows;
      // only slide past runs whose boundary has no durable row of its own.
      if (isExactDurableForkBoundary(groups, messageRowIds, byRowId, forkInfo.forkAfterRowId)) {
        return byRowId
      }

      return snapOutOfStandaloneRun(groups, byRowId, afterHiddenPromptFlags)
    }
  }

  if (forkInfo.forkMessageCount !== null && forkInfo.forkMessageCount >= 0) {
    if (forkInfo.forkMessageCount === 0) {
      return 0
    }

    for (let groupIndex = 0; groupIndex < groups.length; groupIndex += 1) {
      const group = groups[groupIndex]
      const firstIndex = group.kind === 'turn' ? group.indices[0] : group.index

      if (firstIndex >= forkInfo.forkMessageCount) {
        return snapOutOfStandaloneRun(groups, groupIndex, afterHiddenPromptFlags)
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
        return snapOutOfStandaloneRun(groups, groupIndex, afterHiddenPromptFlags)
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
    const forkAfterRowId =
      typeof current.fork_after_row_id === 'number' &&
      Number.isFinite(current.fork_after_row_id) &&
      current.fork_after_row_id >= 0
        ? current.fork_after_row_id
        : null
    const forkCount =
      typeof current.fork_message_count === 'number' && Number.isFinite(current.fork_message_count)
        ? current.fork_message_count
        : null

    return JSON.stringify({
      forkAfterRowId,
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
    const intent = openSessionIntentFromModifiers(event, 'in-place')

    if (!canOpenSessionOwner(fork.parentId, fork.ownerRoute)) {
      return
    }

    if (intent === 'in-place') {
      requestSessionResume(fork.parentId, fork.ownerRoute)
    }

    openSession(fork.parentId, navigate ?? (() => {}), intent, {
      ownerRoute: fork.ownerRoute,
      workspaceMode: 'sessions'
    })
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
  hiddenCount: number,
  olderAvailable = false
): { fork: BranchForkInfo | null; visibleIndex: number | null } {
  const fork = useBranchForkInfo(sessionId, sessionKey, enabled)
  const anchorsSig = useAuiState(s =>
    fork
      ? s.thread.messages
          .map((message, index, all) => {
            const custom = message.metadata?.custom as
              | { afterHiddenPrompt?: boolean; compactionBoundary?: boolean; rowId?: number; timelineTimestamp?: number }
              | undefined
            const ownRowId = typeof custom?.rowId === 'number' && Number.isFinite(custom.rowId) ? custom.rowId : undefined
            const carrierRowId =
              ownRowId === undefined && custom?.compactionBoundary === true
                ? (all[index + 1]?.metadata?.custom as { rowId?: number } | undefined)?.rowId
                : undefined
            const resolvedRowId =
              ownRowId ?? (typeof carrierRowId === 'number' && Number.isFinite(carrierRowId) ? carrierRowId : undefined)
            const rowId = resolvedRowId !== undefined ? String(resolvedRowId) : ''
            const ts =
              typeof custom?.timelineTimestamp === 'number' && Number.isFinite(custom.timelineTimestamp)
                ? String(custom.timelineTimestamp)
                : message.createdAt
                  ? String(message.createdAt.getTime() / 1000)
                  : ''
            const afterHiddenPrompt = custom?.afterHiddenPrompt === true ? '1' : '0'

            return `${rowId}:${ts}:${afterHiddenPrompt}`
          })
          .join(',')
      : ''
  )

  const visibleIndex = useMemo(() => {
    if (!fork) {
      return null
    }

    if (groups.length === 0) {
      return olderAvailable ? null : 0
    }

    const pairs = anchorsSig ? anchorsSig.split(',') : []
    const fields = pairs.map(pair => pair.split(':'))
    const rowIds = fields.map(([rawId]) => (rawId ? Number(rawId) : undefined))
    const timestamps = fields.map(([, rawTs]) => (rawTs ? Number(rawTs) : undefined))
    const afterHiddenPromptFlags = fields.map(([, , rawFlag]) => rawFlag === '1')
    const absolute = resolveBranchForkIndex(groups, timestamps, fork, rowIds, afterHiddenPromptFlags)

    // In a windowed tail (olderAvailable === true), if every loaded turn is post-fork (absolute === 0),
    // the actual fork boundary lives above "Show earlier" — do not paint a false divider mid-branch.
    if (olderAvailable && absolute === 0) {
      return null
    }

    return absolute < hiddenCount ? null : absolute - hiddenCount
  }, [anchorsSig, fork, groups, hiddenCount, olderAvailable])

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

  // The row above the divider drops its own bottom gap (redesign.css).
  const above = rendered
    .slice(0, index)
    .map((row, at) => (at === index - 1 ? cloneElement(row as ReactElement<{ beforeFork?: boolean }>, { beforeFork: true }) : row))

  return [...above, <BranchForkMarker fork={fork} key="branch-fork-marker" />, ...rendered.slice(index)]
}
