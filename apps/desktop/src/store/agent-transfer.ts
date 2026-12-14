import { computed, map } from 'nanostores'

import type { DesktopCloudAgent } from '@/global'
import {
  cloudDashboardKey,
  cloudEndpoint,
  createUndoLedger,
  transferAgent,
  type TransferEndpoint,
  type TransferProgress,
  type TransferRequestFn,
  type TransferResult,
  TransferTargetChanged,
  type UndoLedger,
  undoTransfer
} from '@/lib/agent-transfer'
import { connectCloudAgent, transferRequest } from '@/lib/hermes-cloud-agents'

// One selected target per source; recovery belongs to the latest flow to replace it.
export const transferKey = (source: TransferEndpoint) => JSON.stringify([source.connectionId, source.profile])

interface Flow {
  agent: DesktopCloudAgent
  org?: string
  source: TransferEndpoint
  target?: TransferEndpoint
  points: UndoLedger
}

export type TransferStatus =
  | { kind: 'confirm' }
  | { kind: 'working'; progress: TransferProgress }
  | { kind: 'done'; result: TransferResult; target: TransferEndpoint }
  | { kind: 'undoing'; line?: string }
  | { kind: 'failed'; error: unknown; action: 'transfer' | 'undo' }

interface Operation extends Flow {
  controller: AbortController
  status: TransferStatus
  previous?: TransferStatus
}

export const $agentTransfers = map<Record<string, Operation>>()

function reservationUrl(value?: string | null) {
  try {
    const url = new URL(value ?? '')
    url.search = ''
    url.hash = ''
    url.pathname = url.pathname.replace(/\/+$/, '')
    return url.href
  } catch {
    return cloudDashboardKey(value)
  }
}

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
  const active = Object.values(transfers).filter(({ status }) => status.kind === 'working' || status.kind === 'undoing')
  return {
    activity(agent: DesktopCloudAgent, target?: TransferEndpoint, self?: AbortController) {
      const match = active.find(other => other.controller !== self && sameDestination(other, agent, target))
      if (match) {
        return match.status.kind === 'working' ? match.status.progress.phase : 'undoing'
      }
    }
  }
})

// Each attempt's controller doubles as its generation token, including after cancellation.
function publish(operation: Operation, status: TransferStatus) {
  const key = transferKey(operation.source)
  const current = $agentTransfers.get()[key]
  if (current?.controller === operation.controller && current.status.kind === operation.status.kind) {
    $agentTransfers.setKey(key, { ...operation, status })
  }
}

// Editing a saved address keeps its ID. Recheck even between upload, restore and polling.
function boundRequest(operation: Operation, target: TransferEndpoint): TransferRequestFn {
  const expected = reservationUrl(operation.agent.dashboardUrl)
  return async (owner, request) => {
    if (owner === target) {
      const registry = await window.hermesDesktop?.connections?.list()
      const row = registry?.connections.find(connection => connection.id === target.connectionId)
      if (!expected || row?.kind !== 'cloud' || reservationUrl(row.url) !== expected) {
        throw new TransferTargetChanged()
      }
    }
    operation.controller.signal.throwIfAborted()
    return transferRequest(owner, request)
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
    previous,
    status: { kind: 'working', progress: { phase: 'backup' } }
  }
  const { agent, org, source, points } = flow
  $agentTransfers.setKey(transferKey(source), operation)

  try {
    const target = flow.target ?? cloudEndpoint(await connectCloudAgent(agent, org))
    controller.signal.throwIfAborted()
    operation = { ...operation, target }
    // Claim the resolved route synchronously, before transferAgent's first request.
    if ($busyTransferTargets.get().activity(agent, target, controller)) {
      publish(operation, { kind: 'confirm' })
      return
    }
    publish(operation, operation.status)
    const record = (archive: string) => {
      if (
        points.get(agent.id) ||
        controller.signal.aborted ||
        $agentTransfers.get()[transferKey(source)]?.controller !== controller
      ) {
        return
      }
      points.record(agent.id, { archive, target })
      // Older snapshots would also roll back this replacement. A backup alone doesn't supersede them.
      for (const [key, other] of Object.entries($agentTransfers.get())) {
        if (
          (other.status.kind === 'done' || other.status.kind === 'failed') &&
          other.points.get(other.agent.id) &&
          sameDestination(other, agent, target)
        ) {
          $agentTransfers.setKey(key, undefined)
        }
      }
    }
    const result = await transferAgent(
      boundRequest(operation, target),
      source,
      target,
      progress => publish(operation, { kind: 'working', progress }),
      { onUndoArchive: record, signal: controller.signal }
    )
    record(result.undoArchive)
    publish(operation, { kind: 'done', result, target })
  } catch (error) {
    publish(operation, { action: 'transfer', error, kind: 'failed' })
  }
}

export function startTransfer(source: TransferEndpoint, agent: DesktopCloudAgent, org?: string) {
  if (!$agentTransfers.get()[transferKey(source)]) {
    void run({ agent, org, points: createUndoLedger(), source })
  }
}

export function retryTransfer(operation: Operation) {
  if (
    $agentTransfers.get()[transferKey(operation.source)] === operation &&
    (operation.status.kind === 'failed' || operation.status.kind === 'confirm')
  ) {
    void run(operation, operation.points.get(operation.agent.id) ? operation.status : undefined)
  }
}

export function dismissTransfer(selected: Operation) {
  const key = transferKey(selected.source)
  const operation = $agentTransfers.get()[key]
  if (operation?.controller !== selected.controller || operation.status.kind !== selected.status.kind) {
    return
  }
  const { status } = operation
  if (status.kind === 'undoing' || (status.kind === 'working' && status.progress.phase === 'restore')) {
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
  const { agent, points, source } = operation
  const point = points.get(agent.id)
  const key = transferKey(source)
  if (!point || $agentTransfers.get()[key] !== operation || $busyTransferTargets.get().activity(agent, point.target)) {
    return
  }

  const undo: Operation = { ...operation, controller: new AbortController(), status: { kind: 'undoing' } }
  $agentTransfers.setKey(key, undo)
  try {
    await undoTransfer(boundRequest(undo, point.target), point.target, point.archive, line =>
      publish(undo, { kind: 'undoing', line })
    )
    if ($agentTransfers.get()[key]?.controller !== undo.controller) {
      return
    }
    $agentTransfers.setKey(key, undefined)
  } catch (error) {
    publish(undo, { action: 'undo', error, kind: 'failed' })
  }
}
