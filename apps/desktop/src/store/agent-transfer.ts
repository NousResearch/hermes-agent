import { randomUuid } from '@hermes/shared'
import { computed, map } from 'nanostores'

import { ambientOwnerConnectionId } from '@/api/client'
import type { DesktopCloudAgent, DesktopRegistryConnection } from '@/global'
import {
  cloudEndpoint,
  pollUndo,
  RestoreUnknown,
  type TransferEndpoint,
  type TransferProgress,
  type TransferRequestFn,
  TransferTargetChanged
} from '@/lib/agent-transfer'
import {
  type AgentChoice,
  type AgentsResult,
  type PackedAgent,
  RunEnded,
  runIdFor,
  transferAgents,
  undoAgentsTransfer
} from '@/lib/agent-transfer-profiles'
import { connectCloudAgent, transferRequest } from '@/lib/hermes-cloud-agents'

import { transferDestination as reservationUrl, sshTransferSource } from '../../electron/transfer-destination'

// Capture identity separately: sending a 'local' pin would bypass per-profile routing.
export const transferOwner = (source: TransferEndpoint): TransferEndpoint => ({
  connectionId: source.connectionId ?? ambientOwnerConnectionId() ?? null,
  profile: source.profile
})

export const transferKey = (source: TransferEndpoint) => JSON.stringify([source.connectionId, source.profile])

/** Every copy run sent to one cloud machine in this session: Undo removes the agents of each. */
export interface RunsPoint {
  /** The first accepted run's id ('' while only a start is pending). */
  archive: string
  /** A start whose reply never came: a retry resends this key, so the machine answers with that run. */
  pendingKey?: string
  /** The pending start's pack (sign-ins left behind), shown when its run is resumed. */
  pendingPacked?: PackedAgent[]
  runs: string[]
  target: TransferEndpoint
}

/** The copy runs per cloud machine. Each run (a retry is a new one) is kept, never only the first:
 *  a run's Undo removes only the agents that run added. */
export function createRunLedger() {
  const points = new Map<string, RunsPoint>()

  return {
    get: (agentId: string): RunsPoint | undefined => points.get(agentId),
    /** A start sent and not answered yet: its key, which a retry resends and Undo resolves. */
    pending(agentId: string, requestKey: string, target: TransferEndpoint, packed: PackedAgent[] = []) {
      points.set(agentId, {
        archive: '',
        runs: [],
        ...points.get(agentId),
        pendingKey: requestKey,
        pendingPacked: packed,
        target
      })
    },
    /** A run the machine accepted. Its key stays resumable until the run's end is known
     *  (:func:`settle`): a Retry after lost polls follows this run, never packs it again. */
    record(agentId: string, runId: string, target: TransferEndpoint) {
      const point = points.get(agentId) ?? { archive: runId, runs: [], target }
      if (!point.runs.includes(runId)) {
        point.runs.push(runId)
      }
      points.set(agentId, { ...point, archive: point.runs[0] })
    },
    /** The run's end is known (finished, or ended as a whole): a Retry starts a new copy. */
    settle(agentId: string) {
      const point = points.get(agentId)
      if (point) {
        points.set(agentId, { ...point, pendingKey: undefined, pendingPacked: undefined })
      }
    }
  }
}

export type RunLedger = ReturnType<typeof createRunLedger>

interface Flow {
  agent: DesktopCloudAgent
  /** The local agents to copy and their names on the cloud machine. */
  choices: AgentChoice[]
  owner: TransferEndpoint
  org?: string
  source: TransferEndpoint
  sourceDial?: SourceDial
  target?: TransferEndpoint
  points: RunLedger
}

export type TransferStatus =
  | { kind: 'unknown'; error: RestoreUnknown }
  | { kind: 'confirm' }
  | { kind: 'working'; progress: TransferProgress }
  | { kind: 'done'; result: AgentsResult; target: TransferEndpoint }
  | { kind: 'undoing'; line?: string }
  | { kind: 'failed'; error: unknown; action: 'transfer' | 'undo' }

interface Operation extends Flow {
  controller: AbortController
  polling: AbortController
  status: TransferStatus
  previous?: TransferStatus
}

export const $agentTransfers = map<Record<string, Operation>>()

// Portal can reassign a dashboard URL, and distinct URLs can resolve to one saved gateway.
function sameDestination(other: Flow, agent: DesktopCloudAgent, target?: TransferEndpoint) {
  const url = reservationUrl(agent.dashboardUrl)
  return (
    other.agent.id === agent.id ||
    (url && url === reservationUrl(other.agent.dashboardUrl)) ||
    (target && other.target && transferKey(target) === transferKey(other.target))
  )
}

// The target has one shared import action. Derive reservations from the current attempts
// so connection setup counts, and a stale completion has no separate lock to release.
export const $busyTransferTargets = computed($agentTransfers, transfers => {
  const active = Object.values(transfers).filter(
    ({ status }) => status.kind === 'working' || status.kind === 'unknown' || status.kind === 'undoing'
  )
  return {
    unknown(agent: DesktopCloudAgent, target?: TransferEndpoint) {
      return active.find(other => other.status.kind === 'unknown' && sameDestination(other, agent, target))
    },
    orphan(agent: DesktopCloudAgent, target?: TransferEndpoint) {
      return Object.entries(transfers).find(([key, other]) =>
        key !== transferKey(other.owner) && sameDestination(other, agent, target)
      )
    },
    activity(agent: DesktopCloudAgent, target?: TransferEndpoint, self?: AbortController) {
      const match = active.find(other => other.controller !== self && sameDestination(other, agent, target))
      if (match?.status.kind === 'unknown') {
        return 'restore'
      }
      if (match) {
        return match.status.kind === 'working' ? match.status.progress.phase : 'undoing'
      }
    }
  }
})

export function updateTransferOwner(source: TransferEndpoint, renamed?: string) {
  const key = transferKey(source)
  const { [key]: operation, ...remaining } = $agentTransfers.get()
  if (!operation || source.profile === 'default') {
    return
  }
  if (renamed) {
    const owner = { ...source, profile: renamed }
    remaining[transferKey(owner)] = { ...operation, owner, source: { ...operation.source, profile: renamed } }
  } else {
    const { status } = operation
    if (
      status.kind === 'unknown' ||
      status.kind === 'undoing' ||
      (status.kind === 'working' && status.progress.phase === 'restore')
    ) {
      // The import is already running. Keep its reservation, never its old profile key.
      remaining[randomUuid()] = operation
    } else {
      operation.controller.abort()
    }
  }
  $agentTransfers.set(remaining)
}

// A profile rename moves the key, but not the attempt's generation token.
function currentAttempt(controller: AbortController) {
  return Object.entries($agentTransfers.get()).find(([, current]) => current.controller === controller)
}

function publish(operation: Operation, status: TransferStatus) {
  const attempt = currentAttempt(operation.controller)
  if (!attempt || attempt[1].status.kind !== operation.status.kind) {
    return
  }
  const [key, { owner, source }] = attempt
  const finished = status.kind !== 'unknown' && status.kind !== 'working' && status.kind !== 'undoing'
  $agentTransfers.setKey(
    key,
    finished && key !== transferKey(owner) ? undefined : { ...operation, owner, source, status }
  )
}

export class TransferSourceChanged extends TransferTargetChanged {}

interface SourceDial {
  identity: string
  url?: string
}

function sourceDial(row?: DesktopRegistryConnection): SourceDial {
  const ssh = sshTransferSource(row)
  if (ssh) {
    return { identity: ssh }
  }
  const url = reservationUrl(row?.url)
  if (!url) {
    throw new TransferSourceChanged()
  }
  return { identity: url, url }
}

async function savedSource(id: string) {
  const registry = await window.hermesDesktop?.connections?.list()
  return sourceDial(registry?.connections.find(row => row.id === id))
}

function transferRouteChanged(error: unknown) {
  return (
    error instanceof TransferTargetChanged ||
    (error && typeof error === 'object' && 'hermesIpc' in error && error.hermesIpc === 'transfer-target-changed')
  )
}

async function validateDestination(target: TransferEndpoint, expected: string) {
  const registry = await window.hermesDesktop?.connections?.list()
  const row = registry?.connections.find(connection => connection.id === target.connectionId)
  const supported = row?.kind === 'cloud' || (row?.kind === 'remote' && row.authMode === 'oauth')
  if (!expected || !supported || reservationUrl(row.url) !== expected) {
    throw new TransferTargetChanged()
  }
}

// With no saved connection, main resolves the profile's route itself, and checks it again at dispatch.
async function routedSource(profile?: null | string): Promise<SourceDial | undefined> {
  const identity = await window.hermesDesktop?.transferSource?.(profile ?? null)
  return identity === undefined ? undefined : { identity }
}

async function validateSource(id: null | string, profile: null | string | undefined, expected?: SourceDial) {
  const current = id ? await savedSource(id) : await routedSource(profile)
  if (expected && current?.identity !== expected.identity) {
    throw new TransferSourceChanged()
  }
  return current
}

function pinnedRequest(request: Parameters<TransferRequestFn>[1], url?: string, source?: SourceDial) {
  if (url) {
    return { ...request, expectedTransferUrl: url }
  }
  return source && !source.url ? { ...request, expectedTransferSource: source.identity } : request
}

// An ambient local owner is not an explicit request for this computer.
function sourceConnection({ owner, source }: Flow) {
  return owner.connectionId === 'local' ? source.connectionId : owner.connectionId
}

// Editing a saved address keeps its ID. Recheck even between upload, restore and polling.
function boundRequest(operation: Operation, target: TransferEndpoint): TransferRequestFn {
  const destination = reservationUrl(operation.agent.dashboardUrl)
  const id = sourceConnection(operation)
  return async (owner, request) => {
    const expected = owner === target ? destination : operation.sourceDial?.url
    if (owner === target) {
      await validateDestination(target, destination)
    } else if (operation.sourceDial && id) {
      await validateSource(id, operation.owner.profile, operation.sourceDial)
    }
    operation.controller.signal.throwIfAborted()
    const source = currentAttempt(operation.controller)![1].source
    const endpoint =
      owner === target
        ? target
        : operation.sourceDial
          ? { ...source, connectionId: id }
          : source
    try {
      return await transferRequest(endpoint, pinnedRequest(request, expected, owner === target ? undefined : operation.sourceDial))
    } catch (error) {
      if (transferRouteChanged(error)) {
        throw owner === target ? new TransferTargetChanged() : new TransferSourceChanged()
      }
      throw error
    }
  }
}

async function run(flow: Flow, previous?: TransferStatus) {
  if ($busyTransferTargets.get().activity(flow.agent, flow.target)) {
    return
  }
  const controller = new AbortController()
  let operation: Operation = {
    ...flow,
    controller,
    polling: new AbortController(),
    previous,
    status: { kind: 'working', progress: { phase: 'backup' } }
  }
  const { agent, org, source, points } = flow
  $agentTransfers.setKey(transferKey(flow.owner), operation)

  try {
    const id = sourceConnection(flow)
    if (id !== 'local') {
      const current = await validateSource(id, flow.owner.profile, flow.sourceDial)
      controller.signal.throwIfAborted()
      operation = { ...operation, sourceDial: current }
      publish(operation, operation.status)
    }
    const target = flow.target ?? cloudEndpoint(await connectCloudAgent(agent, org))
    controller.signal.throwIfAborted()
    operation = { ...operation, target }
    // Claim the resolved route synchronously, before transferAgent's first request.
    if ($busyTransferTargets.get().activity(agent, target, controller)) {
      publish(operation, { kind: 'confirm' })
      return
    }
    publish(operation, operation.status)
    const active = () => !controller.signal.aborted && currentAttempt(controller)?.[1].status.kind === 'working'
    const record = (runId: string) => {
      if (active()) {
        points.record(agent.id, runId, target)
      }
    }
    // Each copy's undo point is its run id, known before the start is sent (the key is minted here):
    // Undo removes exactly the agents of every run, a lost reply's and a retry's included. Other
    // copies to this machine replace nothing, so their own recovery is kept.
    const result = await transferAgents(
      boundRequest(operation, target),
      source,
      target,
      flow.choices,
      progress => publish(operation, { kind: 'working', progress }),
      {
        onAccepted: actionId => record(actionId),
        onPending: (requestKey, packed) => active() && points.pending(agent.id, requestKey, target, packed),
        packed: points.get(agent.id)?.pendingPacked,
        requestKey: points.get(agent.id)?.pendingKey,
        signal: controller.signal
      }
    )
    record(result.actionId)
    points.settle(agent.id)
    publish(operation, { kind: 'done', result, target })
  } catch (error) {
    if (error instanceof RunEnded) {
      points.settle(agent.id)
    }
    restoreFailure(operation, error)
  }
}

function restoreFailure(operation: Operation, error: unknown) {
  publish(
    operation,
    error instanceof RestoreUnknown ? { kind: 'unknown', error } : { action: 'transfer', error, kind: 'failed' }
  )
}

export function pauseRestore(key: string) {
  const operation = $agentTransfers.get()[key]
  if (operation?.status.kind === 'working') {
    operation.polling.abort()
  }
}

export async function checkRestore(selected: Operation) {
  // A deleted source's import lives under a detached key until its outcome is known.
  const key = currentAttempt(selected.controller)?.[0]
  const { status, target, points, agent } = selected
  if (!key || !target || status.kind !== 'unknown' || $agentTransfers.get()[key] !== selected) {
    return
  }
  if (status.error.undo) {
    const undoTarget = points.get(agent.id)?.target ?? target
    const undo: Operation = {
      ...selected,
      controller: new AbortController(),
      polling: new AbortController(),
      status: { kind: 'undoing' }
    }
    $agentTransfers.setKey(key, undo)
    return settleUndo(undo, pollUndo(boundRequest(undo, undoTarget), undoTarget, status.error.action, line =>
      publish(undo, { kind: 'undoing', line }), undo.polling.signal
    ))
  }
  // A copy of agents reports its outcome or an error, never an unknown restore: only an Undo is.
  restoreFailure(selected, status.error.cause ?? status.error)
}

export function startTransfer(source: TransferEndpoint, agent: DesktopCloudAgent, choices: AgentChoice[], org?: string) {
  const owner = transferOwner(source)
  if (!$agentTransfers.get()[transferKey(owner)] && choices.length) {
    void run({ agent, choices, org, owner, points: createRunLedger(), source })
  }
}

export function requiresConfirmation(operation: Operation) {
  const id = operation.owner.connectionId
  return (
    operation.status.kind === 'failed' &&
    (operation.status.error instanceof TransferSourceChanged || Boolean(id && id !== 'local' && !operation.sourceDial))
  )
}

/** Run `operation` again; `choices` replaces the agents and names it copies (the pick step's). */
export function retryTransfer(operation: Operation, choices?: AgentChoice[]) {
  if (
    $agentTransfers.get()[transferKey(operation.owner)] === operation &&
    (operation.status.kind === 'failed' || operation.status.kind === 'confirm') &&
    !requiresConfirmation(operation)
  ) {
    const flow = choices?.length ? { ...operation, choices } : operation
    void run(flow, operation.points.get(operation.agent.id) ? operation.status : undefined)
  }
}

export function dismissTransfer(selected: Operation) {
  const key = transferKey(selected.owner)
  const operation = $agentTransfers.get()[key]
  if (operation?.controller !== selected.controller || operation.status.kind !== selected.status.kind) {
    return
  }
  const { status } = operation
  if (
    status.kind === 'unknown' ||
    status.kind === 'undoing' ||
    (status.kind === 'working' && status.progress.phase === 'restore')
  ) {
    return
  }

  // Canceling a retry must not lose recovery for the earlier, partially applied restore.
  $agentTransfers.setKey(
    key,
    status.kind === 'working' && operation.previous ? { ...operation, status: operation.previous } : undefined
  )
  operation.controller.abort()
}

export async function undoAgentTransfer(operation: Operation) {
  const { agent, points, owner } = operation
  const point = points.get(agent.id)
  const key = transferKey(owner)
  if (!point || $agentTransfers.get()[key] !== operation || $busyTransferTargets.get().activity(agent, point.target)) {
    return
  }

  const undo: Operation = {
    ...operation,
    controller: new AbortController(),
    polling: new AbortController(),
    status: { kind: 'undoing' }
  }
  $agentTransfers.setKey(key, undo)
  const request = boundRequest(undo, point.target)
  await settleUndo(
    undo,
    (async () => {
      // A start never answered is undone by the id its key gets (nothing, if it never arrived).
      const pending = point.pendingKey ? [await runIdFor(point.pendingKey)] : []
      for (const runId of new Set([...point.runs, ...pending])) {
        await undoAgentsTransfer(request, point.target, runId)
      }
    })()
  )
}

// An accepted Undo keeps the agent reserved until its outcome is known.
async function settleUndo(undo: Operation, running: Promise<void>) {
  try {
    await running
    const attempt = currentAttempt(undo.controller)
    if (attempt) {
      $agentTransfers.setKey(attempt[0], undefined)
    }
  } catch (error) {
    publish(undo, error instanceof RestoreUnknown ? { kind: 'unknown', error } : { action: 'undo', error, kind: 'failed' })
  }
}
