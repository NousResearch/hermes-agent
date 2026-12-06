import { randomUuid } from '@hermes/shared'

import type { HermesApiRequest } from '@/global'

import type {
  CloudAccount,
  CloudAccountSnapshot,
  CloudCreateMachineInput,
  CloudMachine,
  CloudMachineActionError,
  CloudMachineEligibility,
  CloudMachinesBridge,
  CloudMachinesSnapshot,
  CloudSignInStart,
  CloudSignInStatus
} from '../../electron/cloud-machines-types'

type Api = <T>(request: HermesApiRequest) => Promise<T>

interface CloudMachinesClientOptions {
  api: Api
  /** Electron pins `'local'` (the install's own gateway holds the accounts); the Webapp omits it. */
  connectionId?: string
  /** How often an open Machines page re-reads the snapshot (the gateway re-lists when stale). */
  pollMs?: number
  newKey?: () => string
  sleep?: (ms: number) => Promise<void>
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
const CREATE_TIMEOUT_MS = 180_000
const CREATE_ATTEMPTS = 3
const CREATE_RETRY_DELAY_MS = 2_000

const text = (value: unknown, fallback: string): string => (typeof value === 'string' && value ? value : fallback)
const finite = (value: unknown, fallback: number) =>
  typeof value === 'number' && Number.isFinite(value) ? value : fallback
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
  const fallback =
    status >= 500 ? 'temporarily_unavailable' : Number.isFinite(status) ? 'create_refused' : 'internal_error'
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
    source: account.source === 'added' ? 'added' : 'install',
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
    portalBaseUrl: text(body.portalBaseUrl, ''),
    self: { machineId: typeof self.machineId === 'string' && self.machineId ? self.machineId : null }
  }
}

const BLOCKED = new Set(['insufficient_balance', 'rollout_capacity'])

const blocked = (value: unknown) =>
  BLOCKED.has(String(value)) ? (value as 'insufficient_balance' | 'rollout_capacity') : null

function trimSize(raw: unknown) {
  const size = record(raw)
  const price = record(size.priceUsdPerDay)

  return {
    available: size.available !== false,
    description: text(size.description, ''),
    diskGb: finite(size.diskGb, 0),
    includedInPlan: Boolean(size.includedInPlan),
    isDefault: Boolean(size.isDefault),
    label: text(size.label, text(size.value, '')),
    priceUsdPerDay: { running: finite(price.running, 0), stopped: finite(price.stopped, 0) },
    ramGb: finite(size.ramGb, 0),
    unavailableReason: blocked(size.unavailableReason),
    value: text(size.value, ''),
    vcpu: finite(size.vcpu, 0)
  }
}

export function trimEligibility(raw: unknown): CloudMachineEligibility {
  const body = record(raw)
  const value = record(body.eligibility ?? body)
  const options = value.options && typeof value.options === 'object' ? record(value.options) : null
  const list = (items: unknown) => (Array.isArray(items) ? items : [])

  return {
    blockedReason: blocked(value.blockedReason),
    canCreate: Boolean(value.canCreate),
    capacityReached: Boolean(value.capacityReached),
    minBalanceUsd: typeof value.minBalanceUsd === 'number' ? value.minBalanceUsd : null,
    options: options
      ? {
          models: list(options.models)
            .map(model => record(model))
            .map(model => ({
              isDefault: Boolean(model.isDefault),
              label: text(model.label, text(model.value, '')),
              value: text(model.value, '')
            }))
            .filter(model => model.value),
          sizes: list(options.sizes)
            .map(trimSize)
            .filter(size => size.value)
        }
      : null,
    waitlisted: Boolean(value.waitlisted)
  }
}

function trimSignInStart(raw: unknown): CloudSignInStart {
  const body = record(raw)

  return {
    expiresIn: finite(body.expiresIn, 900),
    flowId: text(body.flowId, ''),
    interval: Math.max(1, finite(body.interval, 5)),
    userCode: text(body.userCode, ''),
    verificationUri: text(body.verificationUri, ''),
    verificationUriComplete:
      typeof body.verificationUriComplete === 'string' && body.verificationUriComplete
        ? body.verificationUriComplete
        : null
  }
}

const SIGN_IN_STATES = new Set<CloudSignInStatus['status']>(['denied', 'done', 'error', 'expired', 'pending'])

function trimSignInStatus(raw: unknown): CloudSignInStatus {
  const body = record(raw)
  const status = SIGN_IN_STATES.has(body.status) ? (body.status as CloudSignInStatus['status']) : 'error'

  return {
    status,
    ...(body.account ? { account: trimAccount(body.account) } : {}),
    ...(typeof body.message === 'string' && body.message ? { message: body.message } : {})
  }
}

/** A create whose outcome is unknown: the portal may have provisioned it before the answer was lost. */
const isUncertainCreate = (error: CloudRestError) =>
  error.code === 'create_in_progress' || error.code === 'portal_unreachable' || !Number.isFinite(error.status)

/**
 * The one CloudMachinesBridge, over the attached gateway's `/api/cloud/*` routes. Native Desktop
 * calls its local gateway through `window.hermesDesktop.api` (pinned to `local`); the Webapp
 * calls the gateway serving it. The gateway holds the accounts and saves the machines, so this
 * only reads, asks, and tells subscribers when a snapshot it read differs from the last one.
 */
export function createCloudMachinesClient(options: CloudMachinesClientOptions): CloudMachinesBridge {
  const pollMs = options.pollMs ?? CLOUD_SNAPSHOT_POLL_MS
  const newKey = options.newKey ?? randomUuid
  const sleep = options.sleep ?? ((ms: number) => new Promise<void>(resolve => setTimeout(resolve, ms)))
  const listeners = new Set<(snapshot: CloudMachinesSnapshot) => void>()
  let last = ''
  let timer: null | ReturnType<typeof setInterval> = null

  const call = async <T>(request: HermesApiRequest): Promise<T> => {
    try {
      return await options.api<T>(options.connectionId ? { ...request, connectionId: options.connectionId } : request)
    } catch (error) {
      throw cloudRestError(error)
    }
  }

  const accountQuery = (accountId: string) => `account=${encodeURIComponent(accountId)}`

  const publish = (snapshot: CloudMachinesSnapshot): CloudMachinesSnapshot => {
    const key = JSON.stringify(snapshot)

    if (key !== last) {
      last = key
      listeners.forEach(listener => listener(snapshot))
    }

    return snapshot
  }

  const snapshot = async () => publish(trimSnapshot(await call({ path: '/api/cloud/machines', timeoutMs: 15_000 })))

  const refresh = async (accountId?: string) =>
    publish(
      trimSnapshot(
        await call({
          body: accountId ? { accountId } : {},
          method: 'POST',
          path: '/api/cloud/machines/refresh',
          timeoutMs: 30_000
        })
      )
    )

  const poll = () => {
    if (typeof document === 'undefined' || document.visibilityState !== 'hidden') {
      void snapshot().catch(() => undefined)
    }
  }

  // The key of a create whose outcome is still unknown, by what it asked for: submitting the same
  // create again (the dialog's Create after a timeout) reuses it, so the portal answers with the
  // machine it may already have made instead of provisioning a second one.
  const uncertainKeys = new Map<string, string>()

  const createMachine = async ({ accountId, ...input }: CloudCreateMachineInput): Promise<CloudMachine> => {
    // One key per create, reused by its own retries: the portal provisions before it answers, so
    // a dropped answer may still have created the machine. The renderer transport carries no
    // headers, so the key rides in the body beside the route's Idempotency-Key header contract.
    const asked = JSON.stringify([accountId, input.name, input.size ?? null, input.model ?? null])
    const idempotencyKey = uncertainKeys.get(asked) ?? newKey()

    uncertainKeys.set(asked, idempotencyKey)

    for (let attempt = 1; ; attempt += 1) {
      try {
        const body = await call({
          body: { ...input, idempotencyKey },
          method: 'POST',
          path: `/api/cloud/agents?${accountQuery(accountId)}`,
          timeoutMs: CREATE_TIMEOUT_MS
        })

        uncertainKeys.delete(asked)
        void refresh(accountId).catch(() => undefined)

        return trimMachine(body, accountId)
      } catch (error) {
        const refused = cloudRestError(error)

        if (!isUncertainCreate(refused)) {
          uncertainKeys.delete(asked)

          throw refused
        }

        if (attempt >= CREATE_ATTEMPTS) {
          throw refused
        }

        await sleep(CREATE_RETRY_DELAY_MS)
      }
    }
  }

  return {
    cancelSignIn: async flowId => {
      await call({ method: 'DELETE', path: `/api/cloud/accounts/sign-in/${encodeURIComponent(flowId)}` })
    },
    createMachine,
    eligibility: async accountId =>
      trimEligibility(
        await call({ path: `/api/cloud/agents/eligibility?${accountQuery(accountId)}`, timeoutMs: 20_000 })
      ),
    getMachine: async (accountId, machineId) =>
      trimMachine(
        await call({ path: `/api/cloud/agents/${encodeURIComponent(machineId)}?${accountQuery(accountId)}` }),
        accountId
      ),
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
    pollSignIn: async flowId =>
      trimSignInStatus(await call({ path: `/api/cloud/accounts/sign-in/${encodeURIComponent(flowId)}` })),
    refresh,
    removeAccount: async accountId => {
      await call({ method: 'DELETE', path: `/api/cloud/accounts/${encodeURIComponent(accountId)}` })

      return snapshot()
    },
    snapshot,
    startMachine: async (accountId, machineId) =>
      trimMachine(
        await call({
          body: {},
          method: 'POST',
          path: `/api/cloud/agents/${encodeURIComponent(machineId)}/start?${accountQuery(accountId)}`
        }),
        accountId
      ),
    startSignIn: async () =>
      trimSignInStart(await call({ body: {}, method: 'POST', path: '/api/cloud/accounts/sign-in', timeoutMs: 20_000 }))
  }
}
