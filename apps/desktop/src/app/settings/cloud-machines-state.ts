import { useCallback, useEffect, useState } from 'react'

import type { DesktopRegistryConnection } from '@/global'
import { NO_GATEWAY_CODE, toLocalGateway } from '@/lib/cloud-gateway-route'
import { createCloudMachinesClient, ROUTE_MISSING_CODE } from '@/lib/cloud-machines-client'
import { hostHas } from '@/lib/host-capabilities'

import type {
  CloudAccountSnapshot,
  CloudMachine,
  CloudMachineActionError,
  CloudMachinesBridge,
  CloudMachinesSnapshot
} from '../../../electron/cloud-machines-types'

import type { CloudMachinesCopy } from './cloud-machines-copy'

let native: null | { api: Window['hermesDesktop']['api']; bridge: CloudMachinesBridge } = null

/**
 * The one Hermes Cloud machines bridge: the renderer's REST client over the attached gateway.
 * The Webapp's browser bridge builds it over the serving gateway (`cloud.machines`); native
 * Desktop builds it here over its api transport, to the local gateway only (it holds the install's
 * Nous login; `toLocalGateway`).
 */
export function cloudMachinesBridge(): CloudMachinesBridge | undefined {
  const desktop = window.hermesDesktop

  if (!hostHas('gatewayManagement')) {
    return desktop?.cloud?.machines
  }

  if (!desktop?.api) {
    return undefined
  }

  if (native?.api !== desktop.api) {
    native = { api: desktop.api, bridge: createCloudMachinesClient({ api: toLocalGateway(desktop.api) }) }
  }

  return native.bridge
}

/** What the serving gateway answers on a Hermes Cloud machine (`/api/cloud/machines`, 409). */
export const CLOUD_MACHINE_CODE = 'hermes_cloud_machine'

/**
 * Whether the gateway behind `bridge` is a Hermes Cloud machine, read once from its machines
 * snapshot: such a machine cannot list or open its owner's other machines, so the Webapp hides the
 * Hermes Cloud mode there. False until the read answers.
 */
export function useOnHermesCloudMachine(bridge: CloudMachinesBridge | undefined): boolean {
  const [onCloudMachine, setOnCloudMachine] = useState(false)

  useEffect(() => {
    if (!bridge) {
      return
    }

    let live = true
    bridge.snapshot().then(
      () => undefined,
      (error: unknown) => live && setOnCloudMachine(actionErrorCode(error) === CLOUD_MACHINE_CODE)
    )

    return () => void (live = false)
  }, [bridge])

  return onCloudMachine
}

export type CloudMachinesLoad =
  | { state: 'error' }
  | { state: 'tooOld' }
  | { state: 'unreachable' }
  | { state: 'loading' }
  | { snapshot: CloudMachinesSnapshot; state: 'ready' }

/** A failed first read, by code: no gateway at all, or one too old to have `/api/cloud/machines`
 *  (Desktop and its Hermes update separately; a Retry cannot add the route). */
const FAILED_STATES: Record<string, Exclude<CloudMachinesLoad['state'], 'loading' | 'ready'>> = {
  [NO_GATEWAY_CODE]: 'unreachable',
  [ROUTE_MISSING_CODE]: 'tooOld'
}

/**
 * The signed-in Hermes Cloud account and its machines. The first read is the main process's
 * snapshot (never the network); after that `onChanged` replaces it in place, without a spinner.
 */
export function useCloudMachines(bridge: CloudMachinesBridge | undefined) {
  const [load, setLoad] = useState<CloudMachinesLoad>({ state: 'loading' })

  const read = useCallback(() => {
    if (!bridge) {
      return () => undefined
    }

    let live = true
    setLoad(current => (current.state === 'ready' ? current : { state: 'loading' }))
    bridge
      .snapshot()
      .then(snapshot => live && setLoad({ snapshot, state: 'ready' }))
      .catch((error: unknown) => {
        const failed: CloudMachinesLoad = { state: FAILED_STATES[actionErrorCode(error) ?? ''] ?? 'error' }
        live && setLoad(current => (current.state === 'ready' ? current : failed))
      })

    return () => void (live = false)
  }, [bridge])

  useEffect(() => read(), [read])

  useEffect(() => bridge?.onChanged(snapshot => setLoad({ snapshot, state: 'ready' })), [bridge])

  const publish = useCallback((snapshot: CloudMachinesSnapshot) => setLoad({ snapshot, state: 'ready' }), [])

  return { load, publish, retry: read }
}

export type MachineStatusKind = 'error' | 'running' | 'sleeping' | 'starting' | 'stopped' | 'unknown'

const STATUS_KINDS: Record<string, MachineStatusKind> = {
  CREATING: 'starting',
  ERROR: 'error',
  FAILED: 'error',
  PENDING: 'starting',
  PROVISIONING: 'starting',
  RUNNING: 'running',
  STARTING: 'starting',
  STOPPED: 'stopped',
  STOPPING: 'stopped'
}

export function machineStatusKind(machine: Pick<CloudMachine, 'isSleeping' | 'status'>): MachineStatusKind {
  const kind = STATUS_KINDS[machine.status.toUpperCase()] ?? 'unknown'

  return kind === 'running' && machine.isSleeping ? 'sleeping' : kind
}

export const STATUS_TONE: Record<MachineStatusKind, 'destructive' | 'muted' | 'success' | 'warn'> = {
  error: 'destructive',
  running: 'success',
  sleeping: 'muted',
  starting: 'warn',
  stopped: 'muted',
  unknown: 'muted'
}

export function machineStatusLabel(
  machine: Pick<CloudMachine, 'isSleeping' | 'status'>,
  copy: CloudMachinesCopy
): string {
  const kind = machineStatusKind(machine)

  return kind === 'unknown' ? machine.status : copy.status[kind]
}

/** DEGRADED / UNHEALTHY as a warning label; healthy and unknown say nothing. */
export function machineHealthLabel(machine: Pick<CloudMachine, 'health'>, copy: CloudMachinesCopy): null | string {
  const health = machine.health.toUpperCase()

  return health === 'DEGRADED' ? copy.health.degraded : health === 'UNHEALTHY' ? copy.health.unhealthy : null
}

/** The team an account belongs to, as its header names it. */
export function accountTeamName(account: CloudAccountSnapshot['account']): string {
  return account.org.name || account.org.slug || account.org.id
}

/** The machine this gateway runs on ("This device"), by the listing's flag or the snapshot's id. */
export function isSelfMachine(
  machine: Pick<CloudMachine, 'id' | 'self'>,
  snapshot: Pick<CloudMachinesSnapshot, 'self'>
): boolean {
  return machine.self || (snapshot.self.machineId !== null && machine.id === snapshot.self.machineId)
}

/** Which account and machine a saved connection came from, when Hermes saved it automatically. */
export interface CloudConnectionOrigin {
  account: CloudAccountSnapshot['account']
  machine: CloudMachine
}

export const normalizedUrl = (url: null | string | undefined) => (url ?? '').trim().replace(/\/+$/, '').toLowerCase()

/**
 * The snapshot with every machine's `connectionId` read from THIS window's registry, the one
 * `selectConnection` searches: the row saved for that account and machine, else the row at its
 * dashboard URL, else none. The answering gateway's own ids are never used: on native Desktop it
 * may be the active remote's gateway, whose ids name rows of its registry, not this one.
 */
export function withOwnConnectionIds(
  snapshot: CloudMachinesSnapshot,
  connections: DesktopRegistryConnection[]
): CloudMachinesSnapshot {
  const own = (accountId: string, machine: CloudMachine): null | string => {
    const url = normalizedUrl(machine.dashboardUrl)

    const row =
      connections.find(c => c.cloudAccountId === accountId && c.cloudMachineId === machine.id) ??
      (url ? connections.find(c => c.kind !== 'local' && normalizedUrl(c.url) === url) : undefined)

    return row?.id ?? null
  }

  return {
    ...snapshot,
    accounts: snapshot.accounts.map(entry => ({
      ...entry,
      machines: entry.machines.map(machine => {
        const connectionId = isSelfMachine(machine, snapshot) ? null : own(entry.account.id, machine)

        return {
          ...machine,
          connectionId,
          disconnected: connectionId ? false : Boolean(machine.disconnected)
        }
      })
    }))
  }
}

export function cloudConnectionOrigins(snapshot: CloudMachinesSnapshot | null): Map<string, CloudConnectionOrigin> {
  const origins = new Map<string, CloudConnectionOrigin>()

  for (const { account, machines } of snapshot?.accounts ?? []) {
    for (const machine of machines) {
      if (machine.connectionId) {
        origins.set(machine.connectionId, { account, machine })
      }
    }
  }

  return origins
}

function isActionError(error: unknown): error is CloudMachineActionError {
  return typeof error === 'object' && error !== null && typeof (error as { code?: unknown }).code === 'string'
}

/** The portal's refusal code a failed machine verb carried, or null when it carried none. IPC
 *  rejections arrive as an Error whose message may carry the JSON payload, so both shapes are read. */
export function actionErrorCode(error: unknown): null | string {
  return (isActionError(error) ? error : parseActionError(error))?.code ?? null
}

type StartErrorCode = Exclude<keyof CloudMachinesCopy['errors'], 'insufficient_balance'>

/** Plain copy for a refused start, by its code: what to do about it, never a bare retry. */
export function actionErrorMessage(error: unknown, copy: CloudMachinesCopy): string {
  const parsed = isActionError(error) ? error : parseActionError(error)
  const { errors } = copy

  if (parsed?.code === NO_GATEWAY_CODE) {
    return copy.noGateway
  }

  if (parsed?.code === ROUTE_MISSING_CODE) {
    return copy.tooOld
  }

  if (parsed?.code === 'insufficient_balance') {
    return errors.insufficient_balance(parsed.minBalanceUsd ?? null)
  }

  const known = parsed && Object.hasOwn(errors, parsed.code) ? errors[parsed.code as StartErrorCode] : undefined

  return typeof known === 'string' ? known : errors.unknown
}

function parseActionError(error: unknown): CloudMachineActionError | null {
  const message = error instanceof Error ? error.message : typeof error === 'string' ? error : ''
  const start = message.indexOf('{')

  if (start < 0) {
    return null
  }

  try {
    const value: unknown = JSON.parse(message.slice(start))

    return isActionError(value) ? value : null
  } catch {
    return null
  }
}
