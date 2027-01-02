import type { SessionSourceFilter, SidebarSessionSlice, SidebarSessionsResponse } from '@/api/sessions'
import { listAllProfileSessions, type SessionInfo } from '@/hermes'
import { allMessagingSessionSourceIds, AUTOMATION_SESSION_SOURCE_IDS, isMessagingSource } from '@/lib/session-source'
import {
  $agentChatDepths,
  $agentChatPages,
  type AgentChatPage,
  agentChatPage,
  agentChatPageKey,
  isOwnAgent
} from '@/store/agent-chat-pages'
import { withAgentRead } from '@/store/agent-reads'
import {
  $portalAgentChatExpansion,
  agentSidebarKey,
  type AgentSidebarOwner,
  setAgentChatExpansion
} from '@/store/agent-sidebar-preferences'
import { SIDEBAR_SESSIONS_PAGE_SIZE } from '@/store/layout'
import { $sidebarEffectiveHideMessaging } from '@/store/sidebar-messaging'

/** The most rows one list read returns (`hermes_cli/web_routers/profiles.py`). */
const MAX_PAGE = 500

type AgentPages = Record<string, AgentChatPage>

const recency = (row: SessionInfo) => Math.max(row.last_active || 0, row.started_at || 0)
const pageKey = (row: SessionInfo) => agentChatPageKey(row.connection_id, row.profile)
const identity = (row: SessionInfo) => JSON.stringify([pageKey(row), row.id])

/** Every agent's own chat count in one slice, by `agentChatPageKey`. */
function sliceTotals(slice: SidebarSessionSlice, owner: null | string): Map<string, number> {
  const totals = new Map<string, number>()

  const add = (connectionId: null | string, counts: Record<string, number | undefined> = {}) => {
    for (const [profile, count] of Object.entries(counts)) {
      if (typeof count === 'number') {
        totals.set(agentChatPageKey(connectionId, profile), count)
      }
    }
  }

  if (slice.agent_totals) {
    for (const [connectionId, counts] of Object.entries(slice.agent_totals)) {
      add(connectionId || owner, counts)
    }

    return totals
  }

  add(owner, slice.profile_totals)
  add(owner, Object.fromEntries(Object.entries(slice.profiles_usage ?? {}).map(([name, use]) => [name, use.sessions])))

  return totals
}

function countByAgent(rows: readonly SessionInfo[] = []): Map<string, number> {
  const counts = new Map<string, number>()

  for (const row of rows) {
    counts.set(pageKey(row), (counts.get(pageKey(row)) ?? 0) + 1)
  }

  return counts
}

/** What one answer says about each agent's chats, before any agent is read on its own. */
function agentPages({ messaging, recents }: SidebarSessionsResponse, owner: null | string): AgentPages {
  const listed = countByAgent(recents.sessions)
  const chats = countByAgent(messaging.sessions?.filter(row => isMessagingSource(row.source)))
  const totals = sliceTotals(recents, owner)
  const chatTotals = sliceTotals(messaging, owner)
  const pages: AgentPages = {}

  for (const key of new Set([...totals.keys(), ...listed.keys(), ...chats.keys()])) {
    const total = totals.get(key)
    const chatTotal = chatTotals.get(key)
    const loadedChats = chats.get(key) ?? 0
    const page: AgentChatPage = { loaded: (listed.get(key) ?? 0) + loadedChats }

    if (total !== undefined) {
      page.recents = (listed.get(key) ?? 0) < total
      page.total = total + (chatTotal ?? loadedChats)
    }

    if (chatTotal !== undefined) {
      page.messaging = loadedChats < chatTotal
    }

    pages[key] = page
  }

  return pages
}

/** Open one agent a page past the chats it lists now. */
export function deepenAgent(agent: AgentSidebarOwner, owner: null | string): void {
  const key = agentSidebarKey(agent)
  const loaded = agentChatPage($agentChatPages.get(), agent, owner)?.loaded ?? 0
  const depths = $agentChatDepths.get()

  $agentChatDepths.set({ ...depths, [key]: Math.max(depths[key] ?? 0, loaded) + SIDEBAR_SESSIONS_PAGE_SIZE })
}

/** Take back the page a failed click added: the chats opened before it stay open. */
export function restoreAgentDepth(agent: AgentSidebarOwner, depth: number | undefined): void {
  if (depth === undefined) {
    forgetAgentDepth(agent)
  } else {
    $agentChatDepths.set({ ...$agentChatDepths.get(), [agentSidebarKey(agent)]: depth })
  }
}

/** The machine answered that it cannot list one agent; a timeout or a dropped connection says nothing. */
export const refusesAgentRead = (error: string): boolean => /\b(?:400|404|405|422):/.test(error)

export function forgetAgentDepth(agent: AgentSidebarOwner): void {
  const key = agentSidebarKey(agent)
  const { [key]: _dropped, ...rest } = $agentChatDepths.get()
  const saved = $portalAgentChatExpansion.get()[key]
  $agentChatDepths.set(rest)

  if (saved) {
    setAgentChatExpansion(key, saved.extra, saved.window)
  }
}

interface AgentRead {
  /** The saved machine to ask; absent for the window's own. */
  connectionId?: string
  depth: number
  pageKey: string
  profile: string
  sync?: SessionSourceFilter['sync']
}

/** One agent's newest `depth` chats, local and messaging alike, plus the older pins the backend
 *  always adds. */
async function readAgent({ connectionId, depth, profile, sync }: AgentRead) {
  const localOnly = $sidebarEffectiveHideMessaging.get()
  const excludeSources = [...AUTOMATION_SESSION_SOURCE_IDS, ...(localOnly ? allMessagingSessionSourceIds() : [])]

  const rows = new Map<string, SessionInfo>()
  let read = 0
  let total = 0

  do {
    const limit = Math.min(MAX_PAGE, depth - read)

    const page = await listAllProfileSessions(
      limit,
      1,
      'exclude',
      'recent',
      profile,
      { connectionId, excludeSources, perConnection: true, sync },
      read
    )

    if (page.errors?.length) {
      throw new Error(page.errors[0].error)
    }

    page.sessions.forEach(row => rows.set(identity(row), row))
    read += limit
    total = page.total
  } while (read < Math.min(depth, total))

  return { localOnly, more: read < total && rows.size < total, rows: [...rows.values()], total }
}

type ScanErrors = NonNullable<SidebarSessionSlice['errors']>

/** The agents the user opened past the shared page that this answer does not already complete. */
function pendingReads(pages: AgentPages, errors: ScanErrors, uncovered: readonly string[], request: AgentPagesRequest) {
  const { owner, scope } = request
  const answered = new Set(Object.keys(pages).map(at => (JSON.parse(at) as [null | string, string])[0]))

  return Object.entries($agentChatDepths.get()).flatMap(([key, depth]): AgentRead[] => {
    const [machine, profile] = JSON.parse(key) as [null | string, string]
    const own = isOwnAgent({ connectionId: machine, profile }, owner)
    const connectionId = own ? undefined : (machine ?? 'local')
    const at = own ? agentChatPageKey(owner, profile) : key
    const page = pages[at]
    // Another machine is asked only while this answer covers it: it is connected. One that does not
    // count its agents' chats may list none of this agent's, only its busier neighbours'.
    const reachable = own
      ? scope === 'all' || scope === profile
      : scope === 'all' && answered.has(machine) && !uncovered.includes(connectionId!)
    const failed = errors.some(
      error => error.profile === profile && isOwnAgent({ connectionId: error.connection_id ?? owner, profile }, connectionId ?? owner)
    )

    return !reachable || failed || (page?.recents === false && page.messaging === false)
      ? []
      : [{ connectionId, depth, pageKey: at, profile, sync: request.sync }]
  })
}

/** `slice` with the older rows its shared page cut off, and the reads that failed. */
function completeSlice(slice: SidebarSessionSlice, rows: SessionInfo[], errors: ScanErrors): SidebarSessionSlice {
  const listed = new Set(slice.sessions?.map(identity))
  const older = rows.filter(row => !listed.has(identity(row)))

  return {
    ...slice,
    ...(errors.length ? { errors } : {}),
    ...(older.length
      ? { sessions: [...(slice.sessions ?? []), ...older].sort((a, b) => recency(b) - recency(a)) }
      : {})
  }
}

export interface AgentPagesRequest {
  /** The connection the list was read from. */
  owner: null | string
  /** The profile the list was read for, or `'all'`. */
  scope: string
  sync?: SessionSourceFilter['sync']
}

/**
 * Complete a sidebar answer with the chats its shared pages cut off, and say what is left of each
 * agent's.
 *
 * One page is shared by every agent, so busy agents push a quiet one's chats out of it, and past the
 * backend's ceiling a larger page cannot bring them back (#169998). An agent the user paged is
 * therefore read on its own, as deep as they opened it, on the machine it lives on. It is asked for again
 * with every refresh; the transport answers from the window it holds for that machine and reads only what
 * changed and the next page (`electron/session-list-sync`), so no bookkeeping is needed here.
 */
export async function withAgentPages(
  answer: SidebarSessionsResponse,
  request: AgentPagesRequest
): Promise<{ answer: SidebarSessionsResponse; pages: AgentPages }> {
  let { messaging, recents } = answer
  const { owner } = request
  const pages = agentPages(answer, owner)

  if (!recents.sessions) {
    return { answer, pages }
  }

  const errors = recents.errors ?? answer.errors ?? []
  const pending = pendingReads(pages, errors, recents.uncovered_connections ?? [], request)
  const reads = await Promise.allSettled(pending.map(readAgent))
  const older: SessionInfo[] = []
  const readErrors: ScanErrors = []

  reads.forEach((read, index) => {
    const { connectionId = owner, pageKey: at, profile } = pending[index]

    if (read.status === 'fulfilled') {
      const { localOnly, more, rows, total } = read.value
      older.push(...rows)
      recents = withAgentRead(recents, connectionId, profile)
      messaging = localOnly ? messaging : withAgentRead(messaging, connectionId, profile)
      // A read without the hidden messaging chats says nothing about them: the shared answer's word stays.
      pages[at] = localOnly
        ? { total, ...pages[at], loaded: rows.length, recents: more }
        : { loaded: rows.length, messaging: more, recents: more, total }
    } else {
      // Reported like a failed scan of that profile, which keeps the rows it already had.
      const error = read.reason instanceof Error ? read.reason.message : String(read.reason)
      readErrors.push({ ...(connectionId ? { connection_id: connectionId } : {}), error, profile })
      pages[at] = { ...(pages[at] ?? { loaded: 0 }), error }
    }
  })

  // The backend's own flag can predate the shared page's cut; the counts cannot.
  const truncated = { ...recents.profiles_truncated }

  for (const [key, page] of Object.entries(pages)) {
    const profile = (JSON.parse(key) as [null | string, string])[1]

    if (page.recents !== undefined && key === agentChatPageKey(owner, profile)) {
      truncated[profile] = page.recents
    }
  }

  const [chats, local] = [older.filter(row => isMessagingSource(row.source)), older.filter(row => !isMessagingSource(row.source))]
  const failures = (slice: SidebarSessionSlice) =>
    readErrors.length ? [...(slice.errors ?? answer.errors ?? []), ...readErrors] : []

  return {
    answer: {
      ...answer,
      messaging: completeSlice(messaging, chats, failures(messaging)),
      recents: { ...completeSlice(recents, local, failures(recents)), profiles_truncated: truncated }
    },
    pages
  }
}
