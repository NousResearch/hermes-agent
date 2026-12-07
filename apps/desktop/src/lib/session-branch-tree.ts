import type { SessionInfo } from '@/types/hermes'

export interface SidebarBranchTreeInfo {
  /** Durable key for this parent's collapse state (profile + lineage root). */
  key: string
  /** Sessions nested under this one, transitively. */
  count: number
  /** False when the subtree is folded. */
  open: boolean
}

export interface SidebarSessionEntry {
  branchStem?: string
  /** Present only when the caller asked for branch-collapse support and this row has children. */
  branch?: SidebarBranchTreeInfo
  session: SessionInfo
}

export interface FlattenSessionsOptions {
  /**
   * Durable parent keys whose children are folded. Supplying this (even an
   * empty set) also asks for `branch` info on every parent row, which is what
   * the sidebar's collapse control renders from.
   */
  collapsedBranches?: ReadonlySet<string>
  /**
   * Session ids that must stay on screen even inside a folded subtree — the
   * selected chat and open tiles. Their ancestor chain renders open, so a
   * manual fold can never hide the conversation the user is working in
   * (#146838 review).
   */
  keepOpenFor?: ReadonlySet<string>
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
 * Parent id to nest under, or undefined for a top-level sibling.
 *
 * `/new` and idle/daily rotation keep `parent_session_id` for durable lineage
 * but stamp `_reset_from`. Those are new conversations, not nested forks.
 * Genuine `/branch` writes `_branched_from`. Optimistic desktop branch rows
 * (and legacy forks minted before the marker) only have `parent_session_id`.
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

  return session.parent_session_id?.trim() || undefined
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

/** Profile a sidebar row belongs to; legacy rows without one are `default`. */
const normalizeBranchProfile = (profile: null | string | undefined): string => profile?.trim() || 'default'

export function branchProfileOf(session: Pick<SessionInfo, 'profile'>): string {
  return normalizeBranchProfile(session.profile)
}

// Profile-qualified compression lineage, same key as mergeSessionPage (store/session.ts). The
// backend's `_lineage_root_id` follows compression edges only; /branch and /new children get
// their own root, so rows sharing a key are one conversation, never a fork.
const lineageKey = (session: SessionInfo): string =>
  `${branchProfileOf(session)}::${session._lineage_root_id?.trim() || session.id}`

/** Durable identity of one sidebar row's branch subtree. Profile-qualified so the
 *  same stored id in two profiles (twins, #92454) never shares a collapsed state,
 *  and rooted at the lineage root so compression's id rotation does not lose it. */
export function branchTreeKey(session: Pick<SessionInfo, '_lineage_root_id' | 'id' | 'profile'>): string {
  return `${branchProfileOf(session)}::${session._lineage_root_id?.trim() || session.id}`
}

/** Id a pin is stored under: the compression lineage root when the row has one, else the live id.
 *  Same value as `sessionPinId` in store/session.ts, which the pin set is keyed by. */
const durablePinId = (session: SessionInfo): string => session._lineage_root_id ?? session.id

/** One id namespace per profile: twins can spell the same row, durable and alias
 *  ids in two profiles (#92454), so bare ids are never keys for the walk. */
const profileIdKey = (profile: string, id: string): string => `${profile}::${id}`

/** Profile of the conversation `parentId` names when the caller did not pass one.
 *  A twin in another profile makes the bare id ambiguous, and guessing a profile
 *  is exactly how the cascade crossed into the wrong subtree — return undefined
 *  instead so the caller can pass the clicked row's profile. */
function inferParentProfile(sessions: readonly SessionInfo[], parentId: string): string | undefined {
  let profile: string | undefined

  for (const session of sessions) {
    const matches =
      session.id === parentId || durablePinId(session) === parentId || Boolean(session._lineage_ids?.includes(parentId))

    if (!matches) {
      continue
    }

    const candidate = branchProfileOf(session)

    if (profile === undefined) {
      profile = candidate
    } else if (profile !== candidate) {
      return undefined
    }
  }

  return profile
}

/**
 * Durable pin ids of every fork descendant of `parentId`, transitively.
 *
 * Walks the same fork edges as the sidebar tree (`forkParentId`), so a child
 * that names a compressed-away ancestor resolves through the lineage root and
 * a `/reset` row is not a descendant. `parentProfile` scopes the whole walk:
 * every session and alias key is qualified by profile, so a twin in another
 * profile never joins it and never overwrites the clicked row's id mapping
 * (#92454). Pass the clicked row's profile; omitting it resolves only when the
 * bare id names exactly one profile, and returns no descendants when twins
 * make it ambiguous. The order is drill-down — each child before its own
 * children — so pinning appends a stable subtree. A pathological parent cycle
 * is walked once.
 */
export function branchDescendantIds(
  sessions: readonly SessionInfo[],
  parentId: string,
  parentProfile?: string
): string[] {
  if (!parentId || sessions.length < 2) {
    return []
  }

  const profile = parentProfile?.trim() ? normalizeBranchProfile(parentProfile) : inferParentProfile(sessions, parentId)

  if (!profile) {
    return []
  }

  // Any id a child may name for a conversation in THIS profile -> that
  // conversation's durable id.
  const conversationByAnyId = new Map<string, string>()

  const indexId = (id: null | string | undefined, durable: string) => {
    const trimmed = id?.trim()

    if (trimmed) {
      conversationByAnyId.set(profileIdKey(profile, trimmed), durable)
    }
  }

  for (const session of sessions) {
    if (branchProfileOf(session) !== profile) {
      continue
    }

    const durable = durablePinId(session)
    indexId(session.id, durable)
    indexId(durable, durable)

    for (const alias of session._lineage_ids ?? []) {
      indexId(alias, durable)
    }
  }

  const parentConversation = conversationByAnyId.get(profileIdKey(profile, parentId))

  if (!parentConversation) {
    return []
  }

  const childrenByConversation = new Map<string, SessionInfo[]>()

  for (const session of sessions) {
    if (branchProfileOf(session) !== profile) {
      continue
    }

    const durable = durablePinId(session)
    const forkParent = forkParentId(session)
    const parent = forkParent ? conversationByAnyId.get(profileIdKey(profile, forkParent)) : undefined

    // A row's own compression lineage is not a branch.
    if (!parent || parent === durable) {
      continue
    }

    const siblings = childrenByConversation.get(parent) ?? []
    siblings.push(session)
    childrenByConversation.set(parent, siblings)
  }

  const out: string[] = []
  const seen = new Set<string>([parentConversation])
  const queue = [parentConversation]

  while (queue.length > 0) {
    const current = queue.shift() as string

    for (const child of childrenByConversation.get(current) ?? []) {
      const durable = durablePinId(child)

      if (seen.has(durable)) {
        continue
      }

      seen.add(durable)
      out.push(durable)
      queue.push(durable)
    }
  }

  return out
}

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

  const byVisibleId = new Map<string, SessionInfo>()

  for (const session of sessions) {
    byVisibleId.set(session.id, session)
    const rootId = session._lineage_root_id?.trim()

    if (rootId) {
      byVisibleId.set(rootId, session)
    }
  }

  // A collapsed stale tip still names its conversation: its /branch children nest under the survivor.
  const survivorByLineage = new Map(sessions.map(session => [lineageKey(session), session]))

  for (const session of input) {
    const survivor = survivorByLineage.get(lineageKey(session))

    if (survivor && !byVisibleId.has(session.id)) {
      byVisibleId.set(session.id, survivor)
    }
  }

  const childrenByParent = new Map<string, SessionInfo[]>()
  const nestedIds = new Set<string>()

  for (const session of sessions) {
    const parentId = forkParentId(session)

    if (!parentId) {
      continue
    }

    const parent = byVisibleId.get(parentId)

    // Compression ancestry is not a branch: never nest a row under its own lineage.
    if (!parent || lineageKey(parent) === lineageKey(session)) {
      continue
    }

    nestedIds.add(session.id)
    const siblings = childrenByParent.get(parent.id) ?? []
    siblings.push(session)
    childrenByParent.set(parent.id, siblings)
  }

  for (const siblings of childrenByParent.values()) {
    siblings.sort((left, right) => recency(right) - recency(left))
  }

  // A group sorts by its freshest member, so activity on any branch lifts the
  // whole parent→branches cluster together instead of stranding the parent at
  // its own stale timestamp. Memoized — each subtree is folded at most once.
  // Skipped when preserveOrder is set: the caller already chose positions.
  const groupRecencyMemo = new Map<string, number>()

  const groupRecency = (session: SessionInfo): number => {
    const cached = groupRecencyMemo.get(session.id)

    if (cached !== undefined) {
      return cached
    }

    groupRecencyMemo.set(session.id, recency(session)) // cycle guard

    const max = (childrenByParent.get(session.id) ?? []).reduce(
      (acc, child) => Math.max(acc, groupRecency(child)),
      recency(session)
    )

    groupRecencyMemo.set(session.id, max)

    return max
  }

  // A branch subtree's size is what the parent's toggle reports: every session
  // this row folds away, not only its direct children. Memoized; the cycle
  // guard keeps a pathological parent loop finite.
  const trackBranches = options.collapsedBranches !== undefined
  const subtreeSizeMemo = new Map<string, number>()
  const keepOpenMemo = new Map<string, boolean>()

  // A selected chat (or an open tile) can sit inside a folded subtree; its
  // ancestor chain must render open, or the fold hides the conversation the
  // user is working in (#146838 review).
  const mustKeepOpen = (session: SessionInfo): boolean => {
    const cached = keepOpenMemo.get(session.id)

    if (cached !== undefined) {
      return cached
    }

    keepOpenMemo.set(session.id, false) // cycle guard

    const keep =
      options.keepOpenFor?.has(session.id) === true ||
      (childrenByParent.get(session.id) ?? []).some(child => mustKeepOpen(child))

    keepOpenMemo.set(session.id, keep)

    return keep
  }

  const subtreeSize = (session: SessionInfo): number => {
    const cached = subtreeSizeMemo.get(session.id)

    if (cached !== undefined) {
      return cached
    }

    subtreeSizeMemo.set(session.id, 0) // cycle guard

    const size = (childrenByParent.get(session.id) ?? []).reduce((total, child) => total + 1 + subtreeSize(child), 0)

    subtreeSizeMemo.set(session.id, size)

    return size
  }

  // Depth-first so a branch-of-a-branch still renders under its own parent. The
  // `seen` set guards against pathological parent cycles, and the trailing sweep
  // emits anything the walk somehow missed — nothing past the lineage collapse is dropped.
  const out: SidebarSessionEntry[] = []
  const seen = new Set<string>()

  // A folded parent hides its whole subtree. Mark the descendants seen without
  // emitting them, so the trailing sweep cannot surface them again as roots.
  const markSubtreeSeen = (session: SessionInfo) => {
    for (const child of childrenByParent.get(session.id) ?? []) {
      if (seen.has(child.id)) {
        continue
      }

      seen.add(child.id)
      markSubtreeSeen(child)
    }
  }

  const emit = (session: SessionInfo, branchStem?: string) => {
    if (seen.has(session.id)) {
      return
    }

    seen.add(session.id)
    const children = childrenByParent.get(session.id)
    const key = trackBranches && children?.length ? branchTreeKey(session) : null

    const branch = key
      ? {
          key,
          count: subtreeSize(session),
          open: !options.collapsedBranches?.has(key) || mustKeepOpen(session)
        }
      : undefined

    out.push({
      ...(branchStem ? { branchStem } : {}),
      ...(branch ? { branch } : {}),
      session
    })

    if (branch && !branch.open) {
      markSubtreeSeen(session)

      return
    }

    children?.forEach((child, index) => emit(child, index === children.length - 1 ? '└─ ' : '├─ '))
  }

  const roots = sessions.filter(session => !nestedIds.has(session.id)).map((session, index) => ({ index, session }))

  if (!options.preserveOrder) {
    roots.sort((a, b) => groupRecency(b.session) - groupRecency(a.session) || a.index - b.index)
  }

  roots.forEach(({ session }) => emit(session))

  for (const session of sessions) {
    if (!seen.has(session.id)) {
      out.push({ session })
    }
  }

  return out
}
