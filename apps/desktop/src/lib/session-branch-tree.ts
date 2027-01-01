import type { SessionInfo } from '@/types/hermes'

export interface SidebarSessionEntry {
  branchStem?: string
  session: SessionInfo
}

export interface FlattenSessionsOptions {
  /**
   * Keep the input root order instead of re-sorting by group recency.
   * Use for hand-ordered surfaces (pinned ids, manual recents drag) so a
   * turn completing can't float a row. Branch children still nest under
   * their parent; sibling branches stay ordered by their own recency.
   */
  preserveOrder?: boolean
}

const recency = (session: SessionInfo): number => session.last_active || session.started_at || 0

/**
 * True when `parentId` is the segment this chat was compacted from. A listed row names its whole
 * chain, and its parent is the chain root's own (a real fork when outside the chain). A row read
 * by id has no chain, only `continuation_kind` (or a carried root on older gateways).
 */
function continuesFrom(session: SessionInfo, parentId: string): boolean {
  if (session._lineage_ids?.length) {
    return session._lineage_ids.includes(parentId)
  }

  const rootId = session._lineage_root_id?.trim()

  return session.continuation_kind === 'compression' || Boolean(rootId && rootId !== session.id)
}

/**
 * Parent id to nest under, or undefined for a top-level sibling.
 *
 * `/new` and idle/daily rotation keep `parent_session_id` for durable lineage
 * but stamp `_reset_from`. Those are new conversations, not nested forks.
 * Genuine `/branch` writes `_branched_from`. Optimistic desktop branch rows
 * (and legacy forks minted before the marker) only have `parent_session_id`.
 * A compaction continues the same chat in a new row with the same field; that is never a fork.
 */
export function forkParentId(session: SessionInfo): string | undefined {
  if (session.source === 'subagent' || session.is_internal_child) {
    return undefined
  }

  if (session._reset_from?.trim()) {
    return undefined
  }

  const branchedFrom = session._branched_from?.trim()

  if (branchedFrom) {
    return branchedFrom
  }

  const parentId = session.parent_session_id?.trim()

  return parentId && !continuesFrom(session, parentId) ? parentId : undefined
}

/** Preserve client-captured branch metadata across session page refreshes. */
export function carrySessionBranchMeta(
  session: SessionInfo,
  prev: SessionInfo | undefined,
  updates: { connection_id?: string; last_active: number; title: null | string }
): SessionInfo {
  const first_branch_message = session.first_branch_message ?? prev?.first_branch_message
  const fork_after_row_id = session.fork_after_row_id ?? prev?.fork_after_row_id
  const fork_message_count =
    fork_after_row_id != null ? undefined : (session.fork_message_count ?? prev?.fork_message_count)

  if (
    updates.last_active === session.last_active &&
    updates.title === session.title &&
    updates.connection_id === session.connection_id &&
    first_branch_message === session.first_branch_message &&
    fork_after_row_id === session.fork_after_row_id &&
    fork_message_count === session.fork_message_count
  ) {
    return session
  }

  return {
    ...session,
    last_active: updates.last_active,
    title: updates.title,
    ...(updates.connection_id ? { connection_id: updates.connection_id } : {}),
    ...(first_branch_message !== undefined ? { first_branch_message } : {}),
    ...(fork_after_row_id !== undefined ? { fork_after_row_id } : {}),
    ...(fork_message_count !== undefined ? { fork_message_count } : {})
  }
}

/** Stamp a branch's first new user message once, without overwriting it on later turns. */
export function touchBranchSessionPreview(
  session: SessionInfo,
  last_active: number,
  preview: string | undefined
): SessionInfo | null {
  const firstBranchMessage =
    preview && !session.first_branch_message && forkParentId(session) ? preview : session.first_branch_message

  if (
    last_active === session.last_active &&
    (!preview || preview === session.preview) &&
    firstBranchMessage === session.first_branch_message
  ) {
    return null
  }

  return {
    ...session,
    last_active,
    ...(preview ? { preview } : {}),
    ...(firstBranchMessage !== undefined ? { first_branch_message: firstBranchMessage } : {})
  }
}

// Scope lineage and parent lookups to the connection and profile, as in mergeSessionPage. The
// backend's `_lineage_root_id` follows compression edges only; /branch and /new children get
// their own root, so rows sharing a key are one conversation, never a fork.
const sessionKey = (session: SessionInfo, id: string): string =>
  JSON.stringify([session.connection_id?.trim() || 'local', session.profile?.trim() || 'default', id])

const lineageKey = (session: SessionInfo): string => sessionKey(session, session._lineage_root_id?.trim() || session.id)

/**
 * One row per compression lineage. A stale tip can outlive its rotation in the store (#82290);
 * keep the row nothing in its lineage continues from, then the freshest by mergeSessionPage's
 * recency rule (first in input on a tie).
 */
function collapseCompressionLineages(sessions: readonly SessionInfo[]): readonly SessionInfo[] {
  const groups = new Map<string, SessionInfo[]>()

  for (const session of sessions) {
    const key = lineageKey(session)
    const group = groups.get(key)

    if (group) {
      group.push(session)
    } else {
      groups.set(key, [session])
    }
  }

  if (groups.size === sessions.length) {
    return sessions
  }

  const winners = new Set<SessionInfo>()

  for (const group of groups.values()) {
    const continuedIds = new Set(group.map(session => session.parent_session_id?.trim()))

    const score = (session: SessionInfo) =>
      continuedIds.has(session.id) ? -Infinity : Math.max(session.last_active || 0, session.started_at || 0)

    winners.add(group.reduce((best, session) => (score(session) > score(best) ? session : best)))
  }

  return sessions.filter(session => winners.has(session))
}

/** Flat list with branch/fork sessions nested visually under their parent. */
export function flattenSessionsWithBranches(
  input: readonly SessionInfo[],
  options: FlattenSessionsOptions = {}
): SidebarSessionEntry[] {
  const sessions = collapseCompressionLineages(input)

  if (sessions.length < 2) {
    return sessions.map(session => ({ session }))
  }

  const survivorByLineage = new Map(sessions.map(session => [lineageKey(session), session]))
  const byVisibleId = new Map(survivorByLineage)

  // A collapsed stale tip still names its conversation: its /branch children nest under the survivor.
  for (const session of input) {
    const survivor = survivorByLineage.get(lineageKey(session))

    if (survivor) {
      byVisibleId.set(sessionKey(session, session.id), survivor)
    }
  }

  // A fork can name a segment no longer listed as a row. Prefer explicit rows and roots over aliases.
  for (const session of sessions) {
    for (const id of session._lineage_ids ?? []) {
      const key = sessionKey(session, id)

      if (!byVisibleId.has(key)) {
        byVisibleId.set(key, session)
      }
    }
  }

  // After collapse each conversation has one row. Raw session IDs can repeat across profiles.
  const childrenByParent = new Map<SessionInfo, SessionInfo[]>()
  const nested = new Set<SessionInfo>()

  for (const session of sessions) {
    const parentId = forkParentId(session)

    if (!parentId) {
      continue
    }

    const parent = byVisibleId.get(sessionKey(session, parentId))

    // Compression ancestry is not a branch: never nest a row under its own lineage.
    if (!parent || parent === session) {
      continue
    }

    nested.add(session)
    const siblings = childrenByParent.get(parent) ?? []
    siblings.push(session)
    childrenByParent.set(parent, siblings)
  }

  for (const siblings of childrenByParent.values()) {
    siblings.sort((left, right) => recency(right) - recency(left))
  }

  // A group sorts by its freshest member, so activity on any branch lifts the
  // whole parent→branches cluster together instead of stranding the parent at
  // its own stale timestamp. Memoized — each subtree is folded at most once.
  // Skipped when preserveOrder is set: the caller already chose positions.
  const groupRecencyMemo = new Map<SessionInfo, number>()

  const groupRecency = (session: SessionInfo): number => {
    const cached = groupRecencyMemo.get(session)

    if (cached !== undefined) {
      return cached
    }

    groupRecencyMemo.set(session, recency(session)) // cycle guard

    const max = (childrenByParent.get(session) ?? []).reduce(
      (acc, child) => Math.max(acc, groupRecency(child)),
      recency(session)
    )

    groupRecencyMemo.set(session, max)

    return max
  }

  // Depth-first so a branch-of-a-branch still renders under its own parent. The
  // `seen` set guards against pathological parent cycles, and the trailing sweep
  // emits anything the walk somehow missed — nothing past the lineage collapse is dropped.
  const out: SidebarSessionEntry[] = []
  const seen = new Set<SessionInfo>()

  const emit = (session: SessionInfo, branchStem?: string) => {
    if (seen.has(session)) {
      return
    }

    seen.add(session)
    out.push(branchStem ? { branchStem, session } : { session })

    const children = childrenByParent.get(session)
    children?.forEach((child, index) => emit(child, index === children.length - 1 ? '└─ ' : '├─ '))
  }

  const roots = sessions.filter(session => !nested.has(session)).map((session, index) => ({ index, session }))

  if (!options.preserveOrder) {
    roots.sort((a, b) => groupRecency(b.session) - groupRecency(a.session) || a.index - b.index)
  }

  roots.forEach(({ session }) => emit(session))

  for (const session of sessions) {
    if (!seen.has(session)) {
      out.push({ session })
    }
  }

  return out
}
