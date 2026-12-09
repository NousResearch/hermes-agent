import type { HermesApiRequest } from '@/global'

import type {
  CloudAccount,
  CloudAccountSnapshot,
  CloudMachine,
  CloudMachineActionError,
  CloudMachinesBridge,
  CloudMachinesSnapshot
} from '../../electron/cloud-machines-types'

type Api = <T>(request: HermesApiRequest) => Promise<T>

interface CloudMachinesClientOptions {
  api: Api
  /** Electron pins `'local'` (the install's own gateway holds the account); the Webapp omits it. */
  connectionId?: string
  /** How often an open Machines page re-reads the snapshot (the gateway re-lists when stale). */
  pollMs?: number
}

/** A refused `/api/cloud/*` call, carrying the gateway's `{detail: {code, message}}`. */
export class CloudRestError extends Error implements CloudMachineActionError {
  readonly code: string
  readonly minBalanceUsd?: number
  readonly status: number

  constructor(code: string, message: string, status: number, minBalanceUsd?: number) {
    super(message)
    this.name = 'CloudRestError'
    this.code = code
    this.status = status

    if (minBalanceUsd !== undefined) {
      this.minBalanceUsd = minBalanceUsd
    }
  }
}

export const CLOUD_SNAPSHOT_POLL_MS = 30_000

/** A 404 that names no error code: the gateway has no such route (it predates `/api/cloud/*`),
 *  unlike a 404 the route itself answers (`unknown_account`, `agent_not_found`). */
export const ROUTE_MISSING_CODE = 'route_missing'

const text = (value: unknown, fallback: string): string => (typeof value === 'string' && value ? value : fallback)
const record = (value: unknown): Record<string, any> =>
  value && typeof value === 'object' ? (value as Record<string, any>) : {}

/** `"409: {...}"` from either transport (an IPC hop may prefix it) → status and JSON body. */
function readFailure(error: unknown): { body: Record<string, any>; status: number } {
  const message = error instanceof Error ? error.message : typeof error === 'string' ? error : ''
  const statusMatch = /(?:^|\s)(\d{3}):/.exec(message)
  const start = message.indexOf('{')
  let body: Record<string, any> = {}

  if (start >= 0) {
    try {
      body = record(JSON.parse(message.slice(start)))
    } catch {
      body = {}
    }
  }

  const ownStatus = record(error).status

  return { body, status: typeof ownStatus === 'number' ? ownStatus : statusMatch ? Number(statusMatch[1]) : NaN }
}

export function cloudRestError(error: unknown): CloudRestError {
  if (error instanceof CloudRestError) {
    return error
  }

  const { body, status } = readFailure(error)
  const detail = record(body.detail ?? body)
  const named = typeof (detail.code ?? detail.error) === 'string'

  const fallback =
    status === 404 && !named
      ? ROUTE_MISSING_CODE
      : status >= 500
        ? 'temporarily_unavailable'
        : Number.isFinite(status)
          ? 'refused'
          : 'internal_error'
  const code = text(detail.code ?? detail.error, fallback)
  const message = text(detail.message, error instanceof Error ? error.message : String(error))
  const min = detail.minBalanceUsd ?? detail.min_balance_usd

  return new CloudRestError(code, message, status, typeof min === 'number' ? min : undefined)
}

function trimAccount(raw: unknown): CloudAccount {
  const account = record(raw)
  const org = record(account.org)

  return {
    canConnect: account.canConnect !== false,
    canCreate: Boolean(account.canCreate),
    id: text(account.id, ''),
    label: typeof account.label === 'string' && account.label ? account.label : null,
    org: {
      id: text(org.id, ''),
      isPersonal: Boolean(org.isPersonal),
      name: text(org.name, ''),
      role: text(org.role, 'MEMBER'),
      slug: typeof org.slug === 'string' ? org.slug : null
    },
    source: 'install',
    userId: text(account.userId, '')
  }
}

export function trimMachine(raw: unknown, accountId = ''): CloudMachine {
  const outer = record(raw)
  const row = outer.agent && typeof outer.agent === 'object' ? record(outer.agent) : outer

  return {
    accountId: text(row.accountId, accountId),
    connectionId: typeof row.connectionId === 'string' && row.connectionId ? row.connectionId : null,
    dashboardGatewayState: text(row.dashboardGatewayState, 'unknown'),
    dashboardUrl: typeof row.dashboardUrl === 'string' && row.dashboardUrl ? row.dashboardUrl : null,
    disconnected: Boolean(row.disconnected),
    health: text(row.health, 'UNKNOWN'),
    id: text(row.id, ''),
    isSleeping: typeof row.isSleeping === 'boolean' ? row.isSleeping : null,
    missing: Boolean(row.missing),
    name: text(row.name, text(row.id, '')),
    self: Boolean(row.self),
    status: text(row.status, 'UNKNOWN')
  }
}

const ACCOUNT_STATES = new Set<CloudAccountSnapshot['state']>(['error', 'idle', 'loading', 'ready'])

function trimAccountSnapshot(raw: unknown): CloudAccountSnapshot {
  const entry = record(raw)
  const account = trimAccount(entry.account)
  const machines = Array.isArray(entry.machines) ? entry.machines : []

  return {
    account,
    error: typeof entry.error === 'string' ? entry.error : null,
    errorCode: typeof entry.errorCode === 'string' && entry.errorCode ? entry.errorCode : null,
    listedAt: typeof entry.listedAt === 'number' ? entry.listedAt : null,
    machines: machines.map(machine => trimMachine(machine, account.id)).filter(machine => machine.id),
    state: ACCOUNT_STATES.has(entry.state) ? entry.state : 'idle'
  }
}

export function trimSnapshot(raw: unknown): CloudMachinesSnapshot {
  const body = record(raw)
  const self = record(body.self)

  return {
    accounts: (Array.isArray(body.accounts) ? body.accounts : []).map(trimAccountSnapshot).filter(e => e.account.id),
    canDisconnect: body.canDisconnect === true,
    portalBaseUrl: text(body.portalBaseUrl, ''),
    self: { machineId: typeof self.machineId === 'string' && self.machineId ? self.machineId : null }
  }
}

/**
 * The one CloudMachinesBridge, over the attached gateway's `/api/cloud/*` routes. Native Desktop
 * calls its local gateway through `window.hermesDesktop.api` (pinned to `local`); the Webapp
 * calls the gateway serving it. The gateway holds the account and saves the machines, so this
 * only reads, asks, and tells subscribers when a snapshot it read differs from the last one.
 */
export function createCloudMachinesClient(options: CloudMachinesClientOptions): CloudMachinesBridge {
  const pollMs = options.pollMs ?? CLOUD_SNAPSHOT_POLL_MS
  const listeners = new Set<(snapshot: CloudMachinesSnapshot) => void>()
  let last = ''
  let timer: null | ReturnType<typeof setInterval> = null
  // Reads are numbered as they start; one that started before the newest published read is
  // stale (it may predate a refresh or a start) and answers with that newer snapshot instead.
  let issued = 0
  let publishedSeq = 0
  let latest: CloudMachinesSnapshot | null = null

  const call = async <T>(request: HermesApiRequest): Promise<T> => {
    try {
      return await options.api<T>(options.connectionId ? { ...request, connectionId: options.connectionId } : request)
    } catch (error) {
      throw cloudRestError(error)
    }
  }

  const accountQuery = (accountId: string) => `account=${encodeURIComponent(accountId)}`

  const publish = (seq: number, snapshot: CloudMachinesSnapshot): CloudMachinesSnapshot => {
    if (latest && seq < publishedSeq) {
      return latest
    }

    publishedSeq = seq
    latest = snapshot
    const key = JSON.stringify(snapshot)

    if (key !== last) {
      last = key
      listeners.forEach(listener => listener(snapshot))
    }

    return snapshot
  }

  const read = async (request: HermesApiRequest) => {
    const seq = ++issued

    return publish(seq, trimSnapshot(await call(request)))
  }

  const snapshot = () => read({ path: '/api/cloud/machines', timeoutMs: 15_000 })

  const refresh = (accountId?: string) =>
    read({
      body: accountId ? { accountId } : {},
      method: 'POST',
      path: '/api/cloud/machines/refresh',
      timeoutMs: 30_000
    })

  const poll = () => {
    if (typeof document === 'undefined' || document.visibilityState !== 'hidden') {
      void snapshot().catch(() => undefined)
    }
  }

  return {
    connectMachine: (accountId, machineId) =>
      read({
        body: {},
        method: 'POST',
        path: `/api/cloud/agents/${encodeURIComponent(machineId)}/connect?${accountQuery(accountId)}`,
        timeoutMs: 30_000
      }),
    onChanged: callback => {
      listeners.add(callback)
      timer ??= setInterval(poll, pollMs)

      return () => {
        listeners.delete(callback)

        if (listeners.size === 0 && timer !== null) {
          clearInterval(timer)
          timer = null
        }
      }
    },
    refresh,
    snapshot,
    startMachine: async (accountId, machineId) =>
      trimMachine(
        await call({
          body: {},
          method: 'POST',
          path: `/api/cloud/agents/${encodeURIComponent(machineId)}/start?${accountQuery(accountId)}`
        }),
        accountId
      )
  }
}
