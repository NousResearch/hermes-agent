import type { SessionInfo } from '@/hermes'
import { type ChatMessage, chatMessageText } from '@/lib/chat-messages'
import { sessionTitle } from '@/lib/chat-runtime'
import { forkParentId } from '@/lib/session-branch-tree'

/** Number of nested branches shown under a parent before collapsing the remainder behind "N more branches". */
export const VISIBLE_BRANCHES_COLLAPSED = 2

/** Where one branch sits in its cluster: the row it was branched from and how deep that is. */
export interface PortalBranchNesting {
  /** 1 for a branch of the top-level parent, 2 for a branch of that branch, and so on. */
  depth: number
  /** The branch's own parent row (the cluster parent, or another branch of the cluster). */
  parent: SessionInfo
}

export interface PortalBranchCluster {
  /** Top-level parent conversation row. */
  parent: SessionInfo
  /** User-created branches nested under this parent, depth-first: each branch is followed by its own
   *  branches, so a branch of a branch renders under its own parent, as the classic list does. */
  branches: SessionInfo[]
  /** Each branch's own parent and depth, keyed by branch id. */
  nesting: ReadonlyMap<string, PortalBranchNesting>
  /** True when the parent row was pulled in solely to give context to a search-matched branch. */
  searchContextParent?: boolean
}

export interface GroupPortalBranchesOptions {
  /** Full non-archived session pool used to recover parent context when only a branch matches search. */
  contextSessions?: readonly SessionInfo[]
  /** Keep the caller's exact root order instead of floating parents to their freshest branch. */
  preserveOrder?: boolean
  /** True while sidebar search is active. */
  searching?: boolean
}

const DRAFT_BRANCH_TITLE_RE =
  /^(?:draft:\s*|entwurf:\s*|brouillon\s*:\s*|borrador:\s*|черновик:\s*|下書き:\s*|草稿[：:]\s*|مسودة:\s*)/i

const GENERIC_BRANCH_TITLE_RE = /^branch(?:\s*#\d+)?$/i

/** Delegated subagent chats never appear as top-level chats or nested user branches. */
export function isDelegatedSubagent(session: Pick<SessionInfo, 'is_internal_child' | 'source'>): boolean {
  return session.source === 'subagent' || session.is_internal_child === true
}

function ownerBucketOf(session: Pick<SessionInfo, 'connection_id' | 'profile'>): string {
  return `${session.connection_id?.trim() || ''}::${(session.profile ?? '').trim() || 'default'}`
}

/** One row's identity across owners: the same session id can be live under two profiles or gateways. */
function rowKeyOf(session: Pick<SessionInfo, 'connection_id' | 'id' | 'profile'>): string {
  return `${ownerBucketOf(session)}::${session.id}`
}

function lineageKeyOf(session: Pick<SessionInfo, '_lineage_root_id' | 'connection_id' | 'id' | 'profile'>): string {
  return `${ownerBucketOf(session)}::${session._lineage_root_id?.trim() || session.id}`
}

function indexSessionsByOwnerId(sessions: readonly SessionInfo[]): Map<string, SessionInfo> {
  const index = new Map<string, SessionInfo>()

  for (const session of sessions) {
    if (isDelegatedSubagent(session)) {
      continue
    }

    const owner = ownerBucketOf(session)
    index.set(`${owner}::${session.id}`, session)

    const rootId = session._lineage_root_id?.trim()

    if (rootId && !index.has(`${owner}::${rootId}`)) {
      index.set(`${owner}::${rootId}`, session)
    }

    for (const aliasId of session._lineage_ids ?? []) {
      const trimmed = aliasId.trim()

      if (trimmed && !index.has(`${owner}::${trimmed}`)) {
        index.set(`${owner}::${trimmed}`, session)
      }
    }
  }

  return index
}

function findRootParent(
  session: SessionInfo,
  byOwnerId: ReadonlyMap<string, SessionInfo>,
  fallbackByOwnerId?: ReadonlyMap<string, SessionInfo>
): { direct: SessionInfo; fromFallback: boolean; parent: SessionInfo } | null {
  const owner = ownerBucketOf(session)
  const visited = new Set<string>([session.id])
  let current: SessionInfo = session
  let ownParent: SessionInfo | null = null
  let resolved: SessionInfo | null = null
  let fromFallback = false

  for (let depth = 0; depth < 32; depth += 1) {
    const parentId = forkParentId(current)

    if (!parentId) {
      break
    }

    const key = `${owner}::${parentId}`
    const direct = byOwnerId.get(key)
    const candidate = direct ?? fallbackByOwnerId?.get(key)

    if (!candidate || visited.has(candidate.id) || lineageKeyOf(candidate) === lineageKeyOf(current)) {
      break
    }

    visited.add(candidate.id)
    ownParent ??= candidate
    resolved = candidate
    fromFallback = !direct
    current = candidate
  }

  return resolved && ownParent ? { direct: ownParent, fromFallback, parent: resolved } : null
}

/** Order a cluster's branches depth-first under their own parents, keeping the caller's order among
 *  siblings. A branch whose own parent is not in the cluster (a search context row) hangs off the
 *  top-level parent. */
function nestDepthFirst(
  parent: SessionInfo,
  branches: readonly SessionInfo[],
  directParentByKey: ReadonlyMap<string, SessionInfo>
): Pick<PortalBranchCluster, 'branches' | 'nesting'> {
  const inCluster = new Set(branches.map(branch => branch.id))
  const childrenOf = new Map<string, SessionInfo[]>()

  for (const branch of branches) {
    const direct = directParentByKey.get(rowKeyOf(branch))
    const key = direct && inCluster.has(direct.id) ? direct.id : parent.id
    childrenOf.set(key, [...(childrenOf.get(key) ?? []), branch])
  }

  const ordered: SessionInfo[] = []
  const nesting = new Map<string, PortalBranchNesting>()

  const walk = (row: SessionInfo, depth: number) => {
    for (const child of childrenOf.get(row.id) ?? []) {
      if (!nesting.has(child.id)) {
        nesting.set(child.id, { depth, parent: row })
        ordered.push(child)
        walk(child, depth + 1)
      }
    }
  }

  walk(parent, 1)

  return { branches: ordered, nesting }
}

/**
 * Group user-created branches under their parent conversation without connector stems.
 *
 * - Delegated subagents are always excluded.
 * - Branches whose parent is present in `sessions` join their root parent's cluster, depth-first under
 *   their own parent (`nesting`), so a branch of a branch never renders as its parent's sibling.
 * - When `searching` is true and a branch matched while its parent did not, `contextSessions`
 *   supplies the parent row so the user sees which conversation the matched branch came from.
 */
export function groupPortalBranches(
  input: readonly SessionInfo[],
  options: GroupPortalBranchesOptions = {}
): PortalBranchCluster[] {
  const sessions = input.filter(session => !isDelegatedSubagent(session))

  if (sessions.length === 0) {
    return []
  }

  const byOwnerId = indexSessionsByOwnerId(sessions)
  const contextIndex =
    options.searching && options.contextSessions?.length ? indexSessionsByOwnerId(options.contextSessions) : undefined

  const clustersByParentId = new Map<string, { cluster: PortalBranchCluster; orderIndex: number }>()
  const nestedIds = new Set<string>()
  const directParentByKey = new Map<string, SessionInfo>()
  const positionById = new Map<string, number>()

  sessions.forEach((session, index) => {
    positionById.set(session.id, index)
  })

  // First pass: attach every branch whose parent exists (or is recovered via search context).
  for (let index = 0; index < sessions.length; index += 1) {
    const session = sessions[index]
    const found = findRootParent(session, byOwnerId, contextIndex)

    if (!found) {
      continue
    }

    nestedIds.add(session.id)
    directParentByKey.set(rowKeyOf(session), found.direct)
    const parentKey = `${ownerBucketOf(found.parent)}::${found.parent.id}`
    const existing = clustersByParentId.get(parentKey)

    if (existing) {
      existing.cluster.branches.push(session)

      if (!options.preserveOrder) {
        existing.orderIndex = Math.min(existing.orderIndex, index)
      }
    } else {
      const parentPos = positionById.get(found.parent.id)
      const orderIndex =
        parentPos !== undefined ? (options.preserveOrder ? parentPos : Math.min(parentPos, index)) : index

      clustersByParentId.set(parentKey, {
        cluster: {
          branches: [session],
          nesting: new Map(),
          parent: found.parent,
          ...(found.fromFallback ? { searchContextParent: true } : {})
        },
        orderIndex
      })
    }
  }

  // Second pass: add standalone top-level chats that have no branches in this list.
  for (let index = 0; index < sessions.length; index += 1) {
    const session = sessions[index]

    if (nestedIds.has(session.id)) {
      continue
    }

    const parentKey = `${ownerBucketOf(session)}::${session.id}`

    if (!clustersByParentId.has(parentKey)) {
      clustersByParentId.set(parentKey, {
        cluster: { branches: [], nesting: new Map(), parent: session },
        orderIndex: index
      })
    }
  }

  return [...clustersByParentId.values()]
    .sort((a, b) => a.orderIndex - b.orderIndex)
    .map(({ cluster }) =>
      cluster.branches.length
        ? { ...cluster, ...nestDepthFirst(cluster.parent, cluster.branches, directParentByKey) }
        : cluster
    )
}

/** Count top-level parent clusters for agent-list row budgeting. */
export function countPortalTopLevelClusters(sessions: readonly SessionInfo[]): number {
  return groupPortalBranches(sessions, { preserveOrder: true }).length
}

/**
 * Determine which branches of a parent are visible initially and how many remain hidden.
 * Shows the first 2 branches by default, always keeping an active branch visible so the
 * open conversation is never hidden behind the overflow button, together with the branches it
 * descends from, so its indent never reads as belonging to an unrelated row.
 */
export function visibleBranchesForCluster(
  branches: readonly SessionInfo[],
  expanded: boolean,
  isSelected: (row: SessionInfo) => boolean,
  nesting: ReadonlyMap<string, PortalBranchNesting> = new Map(),
  limit = VISIBLE_BRANCHES_COLLAPSED
): { hiddenCount: number; visible: SessionInfo[] } {
  if (expanded || branches.length <= limit) {
    return { hiddenCount: 0, visible: [...branches] }
  }

  const shown = new Set(branches.slice(0, limit).map(branch => branch.id))

  for (const active of branches.slice(limit).filter(isSelected)) {
    for (let row: SessionInfo | undefined = active; row && !shown.has(row.id); row = nesting.get(row.id)?.parent) {
      shown.add(row.id)
    }
  }

  const visible = branches.filter(branch => shown.has(branch.id))

  return { hiddenCount: branches.length - visible.length, visible }
}

function isAutoDerivedBranchTitle(title: string, parent?: SessionInfo | null): boolean {
  const trimmed = title.trim()

  if (!trimmed || DRAFT_BRANCH_TITLE_RE.test(trimmed) || GENERIC_BRANCH_TITLE_RE.test(trimmed)) {
    return true
  }

  const parentTitle = parent?.title?.trim()

  if (!parentTitle) {
    return false
  }

  const lower = trimmed.toLowerCase()
  const parentLower = parentTitle.toLowerCase()

  if (lower === parentLower || lower === `${parentLower} fork`) {
    return true
  }

  if (lower.startsWith(parentLower)) {
    const suffix = trimmed.slice(parentTitle.length)

    if (/^\s+#\d+$/.test(suffix)) {
      return true
    }
  }

  return false
}
function isMessageAfterFork(
  message: ChatMessage,
  index: number,
  bounds: { forkAfterRowId: number | null; sawInheritedRow: boolean; startIndex: number | null; startedAt: number }
): { after: boolean; inherited: boolean } {
  if (bounds.forkAfterRowId !== null) {
    if (typeof message.rowId === 'number' && Number.isFinite(message.rowId)) {
      return message.rowId > bounds.forkAfterRowId
        ? { after: true, inherited: false }
        : { after: false, inherited: true }
    }

    return { after: bounds.sawInheritedRow || bounds.forkAfterRowId === 0, inherited: false }
  }

  if (bounds.startIndex !== null) {
    return { after: index >= bounds.startIndex, inherited: false }
  }

  const after =
    typeof message.timestamp === 'number' &&
    Number.isFinite(message.timestamp) &&
    bounds.startedAt > 0 &&
    message.timestamp >= bounds.startedAt - 0.001

  return { after, inherited: false }
}

export function firstNewUserMessageText(branch: SessionInfo, liveMessages?: readonly ChatMessage[]): string | null {
  if (!liveMessages?.length) {
    return null
  }

  const forkAfterRowId =
    typeof branch.fork_after_row_id === 'number' &&
    Number.isFinite(branch.fork_after_row_id) &&
    branch.fork_after_row_id >= 0
      ? branch.fork_after_row_id
      : null
  const startIndex =
    forkAfterRowId === null && typeof branch.fork_message_count === 'number' && branch.fork_message_count >= 0
      ? branch.fork_message_count
      : null
  let sawInheritedRow = false

  for (let i = 0; i < liveMessages.length; i += 1) {
    const message = liveMessages[i]

    if (message.hidden) {
      continue
    }

    const step = isMessageAfterFork(message, i, {
      forkAfterRowId,
      sawInheritedRow,
      startIndex,
      startedAt: branch.started_at
    })
    sawInheritedRow = sawInheritedRow || step.inherited

    if (!step.after || message.role !== 'user') {
      continue
    }

    const text = chatMessageText(message).trim()

    if (text) {
      return text
    }
  }

  return null
}
/**
 * Display title for a branched chat row:
 * - An explicit user rename (`title_source === 'user'` or custom non-derived title) always wins.
 * - Otherwise, name the branch by its first new user message when available.
 * - Falls back cleanly to `sessionTitle(branch)` when no new user message exists yet.
 */
export function branchDisplayTitle(
  branch: SessionInfo,
  parent?: SessionInfo | null,
  liveMessages?: readonly ChatMessage[]
): string {
  const rawTitle = branch.title?.trim() ?? ''

  if (branch.title_source === 'user' && rawTitle) {
    return rawTitle
  }

  const parentPreview = parent?.preview?.trim() ?? ''
  const branchPreview = branch.preview?.trim() ?? ''
  const distinctPreview = branchPreview && branchPreview !== parentPreview ? branchPreview : null
  const firstNewMessage =
    branch.first_branch_message?.trim() || firstNewUserMessageText(branch, liveMessages) || distinctPreview

  if (
    firstNewMessage &&
    (!rawTitle || branch.title_source === 'derived' || isAutoDerivedBranchTitle(rawTitle, parent))
  ) {
    return firstNewMessage
  }

  return sessionTitle(branch)
}
