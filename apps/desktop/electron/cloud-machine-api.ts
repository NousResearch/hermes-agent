/**
 * cloud-machine-api.ts
 *
 * The machine verbs both account kinds share (eligibility, create, get, start) and the wire
 * projections behind them. A `desktop` account calls the portal's `/api/agents*` with its own
 * bearer; the `provider` account calls the local gateway's `/api/cloud/agents*` (the install's
 * own Nous login). Both answer the portal's shapes, so one projection serves both.
 *
 * createMachineWithRetries owns the create contract: ONE Idempotency-Key per call, reused for
 * its own retries of `409 create_in_progress` and of network failures (the portal provisions
 * before answering, so a dropped socket may still have created the machine).
 */

import { readJsonErrorBody, readStatusCode } from './api-transport'
import type { CloudMachineActionError, CloudMachineEligibility } from './cloud-machines-types'

/** A portal machine row as listings and the machine verbs return it. */
export interface CloudMachineRow {
  id: string
  name: string
  status: string
  dashboardUrl: null | string
  dashboardGatewayState: string
  isSleeping: boolean | null
  health: string
}

export interface CloudCreateBody {
  name: string
  size?: string
  model?: string
}

/** One account's machine verbs; each resolves with the raw JSON body or throws an httpStatusError. */
export interface CloudMachineApi {
  eligibility: () => Promise<any>
  create: (body: CloudCreateBody, idempotencyKey: string) => Promise<any>
  get: (machineId: string) => Promise<any>
  start: (machineId: string) => Promise<any>
}

/** Portal create provisions before it answers. */
export const CLOUD_CREATE_TIMEOUT_MS = 180_000

const text = (value: unknown, fallback: string): string => (typeof value === 'string' && value ? value : fallback)

export function trimMachineRow(raw: any): CloudMachineRow | null {
  const row = raw && typeof raw === 'object' && raw.agent && typeof raw.agent === 'object' ? raw.agent : raw

  if (!row || typeof row !== 'object' || typeof row.id !== 'string' || !row.id) {
    return null
  }

  return {
    id: row.id,
    name: text(row.name, row.id),
    status: text(row.status, 'UNKNOWN'),
    dashboardUrl: typeof row.dashboardUrl === 'string' && row.dashboardUrl ? row.dashboardUrl : null,
    dashboardGatewayState: text(row.dashboardGatewayState, 'unknown'),
    isSleeping: typeof row.isSleeping === 'boolean' ? row.isSleeping : null,
    health: text(row.health, 'UNKNOWN')
  }
}

export function trimMachineRows(body: any): CloudMachineRow[] {
  const rows = Array.isArray(body?.agents) ? body.agents : []

  return rows.map(trimMachineRow).filter((row: CloudMachineRow | null): row is CloudMachineRow => row !== null)
}

const BLOCKED_REASONS = new Set(['insufficient_balance', 'rollout_capacity'])

const blockedReason = (value: unknown) =>
  BLOCKED_REASONS.has(String(value)) ? (value as 'insufficient_balance' | 'rollout_capacity') : null

const finiteOr = (value: unknown, fallback: number) => (typeof value === 'number' && Number.isFinite(value) ? value : fallback)

function trimSize(raw: any) {
  return {
    value: text(raw?.value, ''),
    label: text(raw?.label, text(raw?.value, '')),
    description: text(raw?.description, ''),
    vcpu: finiteOr(raw?.vcpu, 0),
    ramGb: finiteOr(raw?.ramGb, 0),
    diskGb: finiteOr(raw?.diskGb, 0),
    priceUsdPerDay: {
      running: finiteOr(raw?.priceUsdPerDay?.running, 0),
      stopped: finiteOr(raw?.priceUsdPerDay?.stopped, 0)
    },
    includedInPlan: Boolean(raw?.includedInPlan),
    isDefault: Boolean(raw?.isDefault),
    available: raw?.available !== false,
    unavailableReason: blockedReason(raw?.unavailableReason)
  }
}

/** `{eligibility: {...}}` (or the bare object) → the contract shape. */
export function trimEligibility(body: any): CloudMachineEligibility {
  const raw = body && typeof body === 'object' && body.eligibility ? body.eligibility : (body ?? {})
  const options = raw.options && typeof raw.options === 'object' ? raw.options : null

  return {
    canCreate: Boolean(raw.canCreate),
    blockedReason: blockedReason(raw.blockedReason),
    minBalanceUsd: typeof raw.minBalanceUsd === 'number' ? raw.minBalanceUsd : null,
    waitlisted: Boolean(raw.waitlisted),
    capacityReached: Boolean(raw.capacityReached),
    options: options
      ? {
          sizes: (Array.isArray(options.sizes) ? options.sizes : []).map(trimSize).filter((s: { value: string }) => s.value),
          models: (Array.isArray(options.models) ? options.models : [])
            .map((m: any) => ({ value: text(m?.value, ''), label: text(m?.label, text(m?.value, '')), isDefault: Boolean(m?.isDefault) }))
            .filter((m: { value: string }) => m.value)
        }
      : null
  }
}

/** A refusal body: the local gateway nests it under FastAPI's `detail`; the portal sends it flat. */
function refusalBody(error: unknown): any {
  const body = readJsonErrorBody(error)
  const detail = body?.detail

  return detail && typeof detail === 'object' && !Array.isArray(detail) ? detail : body
}

/** The refusal code an error carries: the gateway's `code`, else the portal's `error`. */
export function cloudErrorCode(error: unknown): null | string {
  const body = refusalBody(error)
  const code = body?.code ?? body?.error

  return typeof code === 'string' && code ? code : null
}

/** A refused machine verb → the contract error the renderer explains. */
export function machineActionError(error: unknown): CloudMachineActionError {
  const body = refusalBody(error)
  const status = readStatusCode(error)
  const code = cloudErrorCode(error) ?? (status >= 500 ? 'temporarily_unavailable' : Number.isFinite(status) ? 'create_refused' : 'internal_error')
  const rawMessage = body?.message ?? body?.error_description
  const message = typeof rawMessage === 'string' && rawMessage ? rawMessage : error instanceof Error ? error.message : String(error)
  const minBalanceUsd = body?.minBalanceUsd

  return { code, message, ...(typeof minBalanceUsd === 'number' ? { minBalanceUsd } : {}) }
}

/** A failure that never got an HTTP answer (reset, timeout): the create may have landed. */
const isNetworkFailure = (error: unknown) => !Number.isFinite(readStatusCode(error))

export interface CreateRetryOptions {
  randomUUID: () => string
  sleep?: (ms: number) => Promise<void>
  maxAttempts?: number
  retryDelayMs?: number
}

/** POST create with one Idempotency-Key for this call and every retry it makes. */
export async function createMachineWithRetries(
  api: CloudMachineApi,
  body: CloudCreateBody,
  options: CreateRetryOptions
): Promise<CloudMachineRow> {
  const key = options.randomUUID()
  const sleep = options.sleep ?? (ms => new Promise<void>(resolve => setTimeout(resolve, ms)))
  const maxAttempts = options.maxAttempts ?? 4

  for (let attempt = 1; ; attempt++) {
    try {
      const row = trimMachineRow(await api.create(body, key))

      if (!row) {
        throw Object.assign(new Error('Hermes Cloud did not return the new machine.'), { code: 'internal_error' })
      }

      return row
    } catch (error) {
      const retryable = cloudErrorCode(error) === 'create_in_progress' || isNetworkFailure(error)

      if (!retryable || attempt >= maxAttempts) {
        throw error
      }

      await sleep((options.retryDelayMs ?? 5_000) * attempt)
    }
  }
}
