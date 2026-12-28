import type { SidebarSessionsResponse } from '@/api/sessions'
import { listAllProfileSessions, type SessionInfo } from '@/hermes'
import { $agentSessionsLimits, SIDEBAR_SESSIONS_MAX_WINDOW, SIDEBAR_SESSIONS_PAGE_SIZE } from '@/store/layout'

import { ownerScopedProfileErrors } from './session-list-refresh-coverage'

const recency = (row: SessionInfo) => Math.max(row.last_active || 0, row.started_at || 0)
const profileOf = (row: SessionInfo) => row.profile?.trim() || 'default'
const connectionOf = (row: SessionInfo) => row.connection_id?.trim() || 'local'
const identity = (row: SessionInfo) => JSON.stringify([connectionOf(row), profileOf(row), row.id])

export interface AgentPagesRequest {
  excludeSources: string[]
  /** The connection the list was read from. */
  owner: null | string
  /** The profile the list was read for; only `'all'` shares one window between agents. */
  scope: string
}

/** The chats the serving connection's `profile` has in `rows`. */
function agentChatCount(rows: readonly SessionInfo[], profile: string, owner: null | string): number {
  return rows.filter(row => connectionOf(row) === (owner?.trim() || 'local') && profileOf(row) === profile).length
}

/** Open one agent a page past the chats it lists now. */
export function deepenAgent(profile: string, listed: readonly SessionInfo[], owner: null | string): void {
  const limits = $agentSessionsLimits.get()
  const reached = Math.max(limits[profile] ?? 0, agentChatCount(listed, profile, owner))

  $agentSessionsLimits.set({ ...limits, [profile]: reached + SIDEBAR_SESSIONS_PAGE_SIZE })
}

/** One agent's newest `depth` chats, plus the older pins the backend always adds. */
async function readAgent(profile: string, depth: number, excludeSources: string[]) {
  const rows = new Map<string, SessionInfo>()
  let read = 0
  let total = 0

  do {
    const limit = Math.min(SIDEBAR_SESSIONS_MAX_WINDOW, depth - read)

    const page = await listAllProfileSessions(
      limit,
      1,
      'exclude',
      'recent',
      profile,
      { excludeSources, perConnection: true },
      read
    )

    if (page.errors?.length) {
      throw new Error(page.errors[0].error)
    }

    page.sessions.forEach(row => rows.set(identity(row), row))
    read += limit
    total = page.total
  } while (read < Math.min(depth, total))

  return { more: read < total && rows.size < total, profile, rows: [...rows.values()] }
}

/**
 * Complete an all-agents answer with the chats its shared window cut off.
 *
 * One recency window is shared by every agent, so busy agents push a quiet one's chats out of it, and
 * past the backend's ceiling a larger window cannot bring them back (#169998). An agent the user paged
 * is therefore read on its own, as deep as they opened it. It is read again with every refresh instead
 * of carried over, so a chat archived, restored or unpinned anywhere needs no bookkeeping here.
 */
export async function withAgentPages(
  answer: SidebarSessionsResponse,
  { excludeSources, owner, scope }: AgentPagesRequest
): Promise<SidebarSessionsResponse> {
  const { recents } = answer

  if (scope !== 'all' || !recents.sessions) {
    return answer
  }

  const truncated = { ...recents.profiles_truncated }

  // The backend flags a profile by its own page, before the shared window cuts it.
  for (const [profile, { sessions: total }] of Object.entries(recents.profiles_usage ?? {})) {
    if (total !== undefined) {
      truncated[profile] = agentChatCount(recents.sessions, profile, owner) < total
    }
  }

  const errors = recents.errors ?? answer.errors ?? []
  const failed = new Set(ownerScopedProfileErrors(errors, owner)?.map(error => error.profile))

  const paged = Object.entries($agentSessionsLimits.get()).filter(
    ([profile]) => truncated[profile] && !failed.has(profile)
  )

  const listed = new Set(recents.sessions.map(identity))
  const older: SessionInfo[] = []
  const readErrors: typeof errors = []

  const reads = await Promise.allSettled(paged.map(([profile, depth]) => readAgent(profile, depth, excludeSources)))

  reads.forEach((read, index) => {
    const [profile] = paged[index]

    if (read.status === 'rejected') {
      // Reported like a failed scan of that profile, which keeps the rows it already had.
      const error = read.reason instanceof Error ? read.reason.message : String(read.reason)
      readErrors.push({ ...(owner ? { connection_id: owner } : {}), error, profile })
    } else {
      truncated[profile] = read.value.more
      older.push(...read.value.rows.filter(row => !listed.has(identity(row))))
    }
  })

  return {
    ...answer,
    recents: {
      ...recents,
      ...(readErrors.length ? { errors: [...errors, ...readErrors] } : {}),
      profiles_truncated: truncated,
      sessions: older.length
        ? [...recents.sessions, ...older].sort((a, b) => recency(b) - recency(a))
        : recents.sessions
    }
  }
}
