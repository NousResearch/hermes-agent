import { useStore } from '@nanostores/react'
import { computed } from 'nanostores'
import { useMemo } from 'react'

import { jobDeliveryFailed, jobLastRunFailed } from '@/app/cron/job-state'
import { jobRunInFlight } from '@/app/cron/run-control'
import { $routineJobs } from '@/app/routines/routine-dismissal'
import type { ClientSessionState } from '@/app/types'
import type { CronJob, SessionInfo } from '@/hermes'
import { stableRecord } from '@/lib/stable-array'
import { agentSidebarKey } from '@/store/agent-sidebar-preferences'
import { $clarifyRequests } from '@/store/clarify'
import { getCronJobsSnapshotScope } from '@/store/cron'
import {
  $approvalRequests,
  $browserHandoffRequests,
  $secretRequests,
  $sudoRequests,
  $vaultCodeRequests,
  $vaultSaveLoginRequests,
  $vaultUnlockRequests,
  type ApprovalRequest
} from '@/store/prompts'
import { $cronSessions, $messagingSessions, $unlistedSessionOwnerRows } from '@/store/session'
import { $sessionDotStateById, type SessionDotState, showsRunningArc } from '@/store/session-dot-state'
import { $sessionStates, knownOwnerForSession, runtimeSessionOwner } from '@/store/session-states'
import { $unreadFinishedMarkers, splitUnreadMarkers } from '@/store/session-unread'
import { $unreadWriteGuard, guardedUnread } from '@/store/session-unread-remote'

import { agentKey, sessionAgentKey, type SimplifiedAgent, useSimplifiedOwner } from './use-simplified-agents'

export interface AgentSidebarAttention {
  kind: 'approval' | 'input' | 'failed' | 'running' | 'unread'
  since?: number
  session?: SessionInfo
}

type ClaimAttention = (owner: string, attention: AgentSidebarAttention) => void

/** The part of a runtime's state sidebar attention and ordering read. */
interface RuntimeSignal {
  storedSessionId: string | null
  needsInput: boolean
  running: boolean
  turnStartedAt: number | null
  admissionId: string | null
  sendActivity: number | null
  failed: boolean
  failedSince: number | undefined
}

interface SessionAttentionSources {
  connectionId: string | null
  rows: SessionInfo[]
  ownersById: Map<string, Set<string>>
  /** Each row by every owner-scoped alias it answers to, first row winning — replaces a scan per claim. */
  rowsByOwnerAndId: Map<string, SessionInfo>
  signals: Readonly<Record<string, RuntimeSignal>>
  dots: Readonly<Record<string, SessionDotState>>
  approvals: Record<string, ApprovalRequest>
  inputs: Map<string, number | undefined>
}

/** Most urgent first: the order an agent's signals win in, and hidden agents sort in. */
export const ATTENTION_PRIORITY: Record<AgentSidebarAttention['kind'], number> = {
  approval: 0,
  input: 1,
  failed: 2,
  running: 3,
  unread: 4
}

/** An agent's place in an attention-ordered list: by its most urgent signal, quiet agents last. */
export function attentionRank(attention: AgentSidebarAttention | undefined): number {
  return attention ? ATTENTION_PRIORITY[attention.kind] : Object.keys(ATTENTION_PRIORITY).length
}

const $pendingInputs = computed(
  [
    $clarifyRequests,
    $sudoRequests,
    $secretRequests,
    $vaultUnlockRequests,
    $vaultSaveLoginRequests,
    $vaultCodeRequests,
    $browserHandoffRequests
  ],
  (clarify, ...requests) => {
    // Clarify records actual receipt time in seconds. Other prompt kinds do
    // not expose a timestamp; do not present their render time as wait duration.
    const inputs = new Map(
      Object.entries(clarify).map(
        ([id, request]) => [id, request.receivedAt === undefined ? undefined : request.receivedAt * 1000] as const
      )
    )

    for (const items of requests) {
      for (const id of Object.keys(items)) {
        if (id && !inputs.has(id)) {
          inputs.set(id, undefined)
        }
      }
    }

    return inputs
  }
)

function sessionAliases(row: SessionInfo): string[] {
  return [row.id, row._lineage_root_id, ...(row._lineage_ids ?? [])].filter((id): id is string => Boolean(id))
}

function noteOwner(ownersById: Map<string, Set<string>>, id: string, key: string): void {
  const owners = ownersById.get(id) ?? new Set<string>()
  owners.add(key)
  ownersById.set(id, owners)
}

export function indexSidebarSessions(rows: SessionInfo[], connectionId: string | null) {
  const ownersById = new Map<string, Set<string>>()
  const rowsByOwnerAndId = new Map<string, SessionInfo>()

  for (const row of rows) {
    const key = sessionAgentKey(row, connectionId)

    for (const id of sessionAliases(row)) {
      noteOwner(ownersById, id, key)
      const ownedId = `${key}\u0000${id}`

      // The loaded row wins over any shelf copy or unlisted owner stub.
      if (!rowsByOwnerAndId.has(ownedId)) {
        rowsByOwnerAndId.set(ownedId, row)
      }
    }
  }

  return { rows, ownersById, rowsByOwnerAndId }
}

export function runtimeOwnerKey(
  id: string,
  storedId: string,
  sources: Pick<SessionAttentionSources, 'ownersById' | 'rows'>
): string | undefined {
  const eventOwner = runtimeSessionOwner(id)
  const candidates = sources.ownersById.get(storedId)
  const owner = eventOwner ?? (candidates && candidates.size > 1 ? undefined : knownOwnerForSession(id, sources.rows))

  if (owner && typeof owner === 'object') {
    return agentSidebarKey({ connectionId: owner.connectionId ?? null, profile: owner.targetProfile || owner.profile })
  }

  if (typeof owner === 'string' && (eventOwner || candidates?.size !== 1)) {
    return agentSidebarKey({ connectionId: null, profile: owner })
  }

  return candidates?.size === 1 ? [...candidates][0] : undefined
}

function failedTurnAttention(state: ClientSessionState): AgentSidebarAttention | undefined {
  if (state.busy || state.turnLive) {
    return
  }

  const last = state.messages.findLast(
    message => !message.hidden && (message.role === 'assistant' || message.role === 'user')
  )

  if (last?.role !== 'assistant' || last.pending || !last.error) {
    return
  }

  const since = last.completedAt ?? last.timestamp

  return { kind: 'failed', ...(since === undefined ? {} : { since: since * 1000 }) }
}

function sendActivity(state: ClientSessionState) {
  // Messaging and project-only rows don't get the optimistic recents touch.
  // A restored elapsed clock alone is not evidence of a new send.
  if (typeof state.submittedTurnAt === 'number' && state.submittedTurnAt === state.turnStartedAt) {
    return state.submittedTurnAt / 1000
  }

  const start = state.serverTurnStart

  return state.turnLive && start && start.admissionId === state.turnAdmissionId ? start.at : null
}

function runtimeSignal(state: ClientSessionState): RuntimeSignal {
  const failed = failedTurnAttention(state)

  return {
    storedSessionId: state.storedSessionId,
    needsInput: state.needsInput,
    running: state.busy || state.turnLive,
    turnStartedAt: state.turnStartedAt,
    admissionId: state.turnAdmissionId ?? null,
    sendActivity: sendActivity(state),
    failed: Boolean(failed),
    failedSince: failed?.since
  }
}

const sameSignal = (left: RuntimeSignal, right: RuntimeSignal) =>
  (Object.keys(left) as (keyof RuntimeSignal)[]).every(key => left[key] === right[key])

let signals: Readonly<Record<string, RuntimeSignal>> = {}

// `$sessionStates` is republished on every streamed delta. Attention reads only these edges, so the
// projection keeps its reference until one moves and the sidebar does not re-render per token.
export const $runtimeSignals = computed($sessionStates, states => {
  const next: Record<string, RuntimeSignal> = {}

  for (const [id, state] of Object.entries(states)) {
    const signal = runtimeSignal(state)
    const previous = signals[id]
    next[id] = previous && sameSignal(previous, signal) ? previous : signal
  }

  return (signals = stableRecord(signals, next))
})

function runtimeAttention(
  signal: RuntimeSignal | undefined,
  dot: SessionDotState | undefined,
  approval: boolean,
  input: boolean,
  inputSince: number | undefined
): AgentSidebarAttention | undefined {
  if (approval) {
    return { kind: 'approval' }
  }

  if (input || signal?.needsInput || dot === 'needs-input') {
    return { kind: 'input', ...(inputSince === undefined ? {} : { since: inputSince }) }
  }

  if (signal?.failed) {
    return { kind: 'failed', ...(signal.failedSince === undefined ? {} : { since: signal.failedSince }) }
  }

  if (signal?.running || showsRunningArc(dot ?? 'idle')) {
    return { kind: 'running', ...(signal?.turnStartedAt ? { since: signal.turnStartedAt } : {}) }
  }

  if (dot === 'unread') {
    return { kind: 'unread' }
  }
}

function collectRuntimeAttention(sources: SessionAttentionSources, claim: ClaimAttention): void {
  const { signals, approvals, inputs, dots, ownersById, rowsByOwnerAndId } = sources

  const ids = new Set([
    ...Object.keys(signals),
    ...Object.keys(approvals),
    ...inputs.keys(),
    ...Object.keys(dots).filter(id => !ownersById.has(id))
  ])

  const owned: Array<{ id: string; storedId: string; key: string }> = []

  // Establish every runtime's owner before consulting bare-id dot signals.
  for (const id of ids) {
    if (!id) {
      continue
    }

    const storedId = signals[id]?.storedSessionId || id
    const key = runtimeOwnerKey(id, storedId, sources)

    if (key) {
      noteOwner(ownersById, storedId, key)
      owned.push({ id, storedId, key })
    }
  }

  for (const { id, storedId, key } of owned) {
    const dot = ownersById.get(storedId)?.size === 1 ? dots[storedId] : undefined
    const attention = runtimeAttention(signals[id], dot, Boolean(approvals[id]), inputs.has(id), inputs.get(id))

    if (attention) {
      const session = rowsByOwnerAndId.get(`${key}\u0000${storedId}`)
      claim(key, { ...attention, session })
    }
  }
}

function rowAttention(
  row: SessionInfo,
  sources: SessionAttentionSources,
  unreadGuard: ReadonlyMap<string, { at: number; value: boolean }>
): AgentSidebarAttention | undefined {
  const ids = sessionAliases(row)
  // Bare-id dot signals cannot cross colliding owners; row-local server truth can.
  const unambiguous = ids.every(id => sources.ownersById.get(id)?.size === 1)
  const dots = unambiguous ? ids.map(id => sources.dots[id]) : []
  const guard = unambiguous ? unreadGuard.get(row.id) : undefined
  const unread = guardedUnread(row, guard)

  if (dots.includes('needs-input')) {
    return { kind: 'input', session: row }
  }

  if (dots.some(showsRunningArc) || row.scheduler_owned === true) {
    return { kind: 'running', session: row }
  }

  if (dots.includes('unread') || unread) {
    return { kind: 'unread', session: row }
  }
}

function collectUnreadAttention(
  agents: SimplifiedAgent[],
  rows: SessionInfo[],
  markers: Record<string, string[]>,
  claim: ClaimAttention
): void {
  const keysByProfile = new Map<string, Set<string>>()

  for (const agent of agents) {
    const profile = agent.targetProfile || agent.profile
    const keys = keysByProfile.get(profile) ?? new Set<string>()
    keys.add(agentKey(agent))
    keysByProfile.set(profile, keys)
  }

  const storedIds = new Set<string>()

  for (const row of rows) {
    for (const id of sessionAliases(row)) {
      storedIds.add(id)
    }
  }

  for (const [profile, ids] of Object.entries(markers)) {
    const { bare, connections } = splitUnreadMarkers(profile, ids)
    for (const connectionId of connections) {
      claim(agentSidebarKey({ connectionId, profile }), { kind: 'unread' })
    }

    // Profile-only legacy markers are attributable only to a single machine.
    const owners = keysByProfile.get(profile)
    if (owners?.size === 1 && bare.some(id => !storedIds.has(id))) {
      claim([...owners][0], { kind: 'unread' })
    }
  }
}

function collectScheduleAttention(jobs: CronJob[], claim: ClaimAttention): void {
  // Untagged snapshots cannot establish ownership. Fleet roster has no job status.
  const scope = getCronJobsSnapshotScope()

  if (!scope) {
    return
  }

  const [snapshotConnection, snapshotProfile] = scope.split('\u0000')

  for (const job of jobs) {
    const profile = snapshotProfile === 'all' ? job.profile : snapshotProfile

    if (!profile) {
      continue
    }

    const owner = agentSidebarKey({ connectionId: snapshotConnection || null, profile })

    // A new run supersedes the previous result, as it does for chat turns.
    if (jobRunInFlight(job)) {
      const since = Date.parse((job.live_execution ?? job.latest_execution)?.claimed_at ?? '')
      claim(owner, { kind: 'running', ...(Number.isFinite(since) ? { since } : {}) })

      continue
    }

    if (!job.failure_dismissed && (jobLastRunFailed(job) || jobDeliveryFailed(job))) {
      const since = job.last_run_at ? Date.parse(job.last_run_at) : NaN
      claim(owner, { kind: 'failed', ...(Number.isFinite(since) ? { since } : {}) })
    }
  }
}

/** Read existing event/snapshot stores only. Hiding never changes subscriptions or backend state. */
export function useAgentSidebarAttention(
  agents: SimplifiedAgent[],
  sessions: SessionInfo[]
): Map<string, AgentSidebarAttention> {
  const connectionId = useSimplifiedOwner()
  const cron = useStore($cronSessions)
  const messaging = useStore($messagingSessions)
  const unlisted = useStore($unlistedSessionOwnerRows)
  const signals = useStore($runtimeSignals)
  const dots = useStore($sessionDotStateById)
  const approvals = useStore($approvalRequests)
  const inputs = useStore($pendingInputs)
  const jobs = useStore($routineJobs)
  const markers = useStore($unreadFinishedMarkers)
  const unreadGuard = useStore($unreadWriteGuard)

  // Rebuilt only when a store it reads or the roster moves: a sidebar re-render alone must not
  // rescan every row for every claimed runtime.
  return useMemo(() => {
    const result = new Map<string, AgentSidebarAttention>()
    const agentsByOwner = new Map<string, SimplifiedAgent[]>()

    for (const agent of agents) {
      const key = agentKey(agent)
      const entries = agentsByOwner.get(key) ?? []
      entries.push(agent)
      agentsByOwner.set(key, entries)
    }

    const rows = [...sessions, ...messaging, ...cron, ...unlisted]
    const { ownersById, rowsByOwnerAndId } = indexSidebarSessions(rows, connectionId)

    const claim: ClaimAttention = (key, attention) => {
      for (const agent of agentsByOwner.get(key) ?? []) {
        const previous = result.get(agent.id)

        if (
          !previous ||
          ATTENTION_PRIORITY[attention.kind] < ATTENTION_PRIORITY[previous.kind] ||
          (attention.kind === previous.kind && !previous.session && attention.session)
        ) {
          result.set(agent.id, attention)
        }
      }
    }

    const sources = { connectionId, rows, ownersById, rowsByOwnerAndId, signals, dots, approvals, inputs }
    collectRuntimeAttention(sources, claim)

    for (const row of rows) {
      const attention = rowAttention(row, sources, unreadGuard)

      if (attention) {
        claim(sessionAgentKey(row, connectionId), attention)
      }
    }

    collectUnreadAttention(agents, rows, markers, claim)
    collectScheduleAttention(jobs, claim)

    return result
  }, [
    agents,
    approvals,
    connectionId,
    cron,
    dots,
    inputs,
    jobs,
    markers,
    messaging,
    sessions,
    signals,
    unlisted,
    unreadGuard
  ])
}
