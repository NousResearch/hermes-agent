import { randomUuid } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { createContext, type ReactNode, useContext, useMemo } from 'react'

import { useGatewayRequest } from '@/app/gateway/hooks/use-gateway-request'
import { $activeConnectionId } from '@/store/connections'
import { gatewayRouteState, requestGatewayForAgent, retainGatewayForAgent } from '@/store/gateway'
import { $settingsRequestProfile, $settingsScopeOverride } from '@/store/settings-scope'

import { useSettingsOwner } from '../profile-scope'

import type {
  BillingChargeResponse,
  BillingChargeStatusResponse,
  BillingErrorPayload,
  BillingMutationResponse,
  BillingRefusalCode,
  BillingStateResponse,
  SubscriptionPreviewResponse,
  SubscriptionStateResponse
} from './types'

export type BillingErrorKind = BillingRefusalCode

export interface BillingRefusal {
  actor?: string
  code?: string
  kind: BillingErrorKind | 'timeout' | 'transport'
  message: string
  payload?: BillingErrorPayload
  portalUrl?: string
  raw?: unknown
  recovery?: string
  retryAfter?: number
}

export type BillingResult<T> = { data: T; ok: true } | { ok: false; refusal: BillingRefusal }

export type BillingChargeResult = BillingResult<BillingChargeResponse> & { idempotencyKey: string }

export interface UpdateAutoReloadInput {
  enabled: boolean
  reload_to_usd?: string
  threshold_usd?: string
}

export type BillingRequestGateway = <T>(
  method: string,
  params?: Record<string, unknown>,
  timeoutMs?: number,
  signal?: AbortSignal
) => Promise<T>

/** Subscribe to `billing.step_up.verification` on the socket serving the billing scope. */
export type BillingVerificationListener = (payload: unknown) => void
export type BillingVerificationSubscription = (
  listener: BillingVerificationListener
) => (() => void) | Promise<() => void>

export interface BillingApi {
  charge: (amountUsd: string, idempotencyKey?: string) => Promise<BillingChargeResult>
  chargeStatus: (chargeId: string) => Promise<BillingResult<BillingChargeStatusResponse>>
  fetchBillingState: () => Promise<BillingResult<BillingStateResponse>>
  fetchSubscriptionState: () => Promise<BillingResult<SubscriptionStateResponse>>
  /** Chargeless quote for a plan change (POST /subscription/preview). */
  previewSubscriptionChange: (tierId: string) => Promise<BillingResult<SubscriptionPreviewResponse>>
  /** Clear a scheduled downgrade / cancellation — the undo (DELETE pending-change). */
  resumeSubscription: () => Promise<BillingResult<BillingMutationResponse>>
  /** Schedule a chargeless downgrade at period end (PUT pending-change). */
  scheduleSubscriptionChange: (tierId: string) => Promise<BillingResult<BillingMutationResponse>>
  stepUp: (sessionId?: string) => Promise<BillingResult<BillingMutationResponse>>
  /**
   * The step-up device flow's verification events, delivered from the same socket `stepUp` rides
   * (a secondary/remote route, not the window's active primary). Absent on the simulated api.
   */
  subscribeVerification?: BillingVerificationSubscription
  updateAutoReload: (input: UpdateAutoReloadInput) => Promise<BillingResult<BillingMutationResponse>>
  /** Window plans: "Keep going on credits" (billing.keep_going_on_credits). */
  updateKeepGoingOnCredits: (enabled: boolean) => Promise<BillingResult<BillingMutationResponse>>
}

interface RefusalRecord {
  actor?: unknown
  code?: unknown
  error?: unknown
  kind?: unknown
  message?: unknown
  payload?: unknown
  portal_url?: unknown
  recovery?: unknown
  retry_after?: unknown
}

const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === 'object' && value !== null

const asOptionalString = (value: unknown): string | undefined =>
  typeof value === 'string' && value.length > 0 ? value : undefined

const asOptionalNumber = (value: unknown): number | undefined => (typeof value === 'number' ? value : undefined)

const asPayload = (value: unknown): BillingErrorPayload | undefined =>
  isRecord(value) ? (value as BillingErrorPayload) : undefined

const getMessage = (value: unknown): string => {
  if (value instanceof Error && value.message) {
    return value.message
  }

  if (typeof value === 'string' && value.length > 0) {
    return value
  }

  return String(value || 'Billing request failed.')
}

const normalizeRefusal = (raw: Record<string, unknown>): BillingRefusal => {
  const rawError = raw.error
  const error = isRecord(rawError) ? (rawError as RefusalRecord) : undefined
  const kind = asOptionalString(error?.kind) ?? asOptionalString(error?.error) ?? asOptionalString(rawError) ?? 'error'
  const message = asOptionalString(error?.message) ?? asOptionalString(raw.message) ?? kind

  return {
    actor: asOptionalString(error?.actor) ?? asOptionalString(raw.actor),
    code: asOptionalString(error?.code) ?? asOptionalString(raw.code),
    kind,
    message,
    payload: asPayload(error?.payload) ?? asPayload(raw.payload),
    portalUrl: asOptionalString(error?.portal_url) ?? asOptionalString(raw.portal_url),
    raw,
    recovery: asOptionalString(error?.recovery) ?? asOptionalString(raw.recovery),
    retryAfter: asOptionalNumber(error?.retry_after) ?? asOptionalNumber(raw.retry_after)
  }
}

const normalizeThrown = (error: unknown): BillingRefusal => {
  const message = getMessage(error)
  const name = error instanceof Error ? error.name : ''

  return {
    kind: name === 'TimeoutError' || /timed?\s*out|timeout/i.test(message) ? 'timeout' : 'transport',
    message,
    raw: error
  }
}

const normalizeRpcResult = <T,>(response: T): BillingResult<T> => {
  if (isRecord(response) && response.ok === false) {
    return { ok: false, refusal: normalizeRefusal(response) }
  }

  return { data: response, ok: true }
}

const callBilling = async <T,>(
  requestGateway: BillingRequestGateway,
  method: string,
  params: Record<string, unknown> = {}
): Promise<BillingResult<T>> => {
  try {
    return normalizeRpcResult(await requestGateway<T>(method, params))
  } catch (error) {
    return { ok: false, refusal: normalizeThrown(error) }
  }
}

export const createBillingApi = (
  requestGateway: BillingRequestGateway,
  profile?: null | string,
  subscribeVerification?: BillingVerificationSubscription
): BillingApi => {
  const scopedProfile = profile?.trim()
  // `custom` is a HERMES_HOME outside profiles/ the backend cannot resolve by name, so its
  // ambient route already is that home — naming it would retarget a correct request (#130714).
  const profileParam = scopedProfile && scopedProfile !== 'custom' ? scopedProfile : undefined
  const scopedGateway: BillingRequestGateway = profileParam
    ? (method, params = {}, timeoutMs, signal) =>
        timeoutMs === undefined && signal === undefined
          ? requestGateway(method, { ...params, profile: profileParam })
          : requestGateway(method, { ...params, profile: profileParam }, timeoutMs, signal)
    : requestGateway

  return {
    charge: async (amountUsd, idempotencyKey = randomUuid()) => {
      const result = await callBilling<BillingChargeResponse>(scopedGateway, 'billing.charge', {
        amount_usd: amountUsd,
        idempotency_key: idempotencyKey
      })

      return { ...result, idempotencyKey }
    },
    chargeStatus: chargeId =>
      callBilling<BillingChargeStatusResponse>(scopedGateway, 'billing.charge_status', { charge_id: chargeId }),
    fetchBillingState: () => callBilling<BillingStateResponse>(scopedGateway, 'billing.state'),
    fetchSubscriptionState: () => callBilling<SubscriptionStateResponse>(scopedGateway, 'subscription.state'),
    previewSubscriptionChange: tierId =>
      callBilling<SubscriptionPreviewResponse>(scopedGateway, 'subscription.preview', {
        subscription_type_id: tierId
      }),
    resumeSubscription: () => callBilling<BillingMutationResponse>(scopedGateway, 'subscription.resume', {}),
    scheduleSubscriptionChange: tierId =>
      callBilling<BillingMutationResponse>(scopedGateway, 'subscription.change', {
        subscription_type_id: tierId
      }),
    stepUp: sessionId =>
      callBilling<BillingMutationResponse>(scopedGateway, 'billing.step_up', {
        ...(sessionId !== undefined ? { session_id: sessionId } : {})
      }),
    ...(subscribeVerification ? { subscribeVerification } : {}),
    updateAutoReload: input =>
      callBilling<BillingMutationResponse>(scopedGateway, 'billing.auto_reload', {
        enabled: input.enabled,
        ...(input.threshold_usd !== undefined ? { threshold: input.threshold_usd } : {}),
        ...(input.reload_to_usd !== undefined ? { top_up_amount: input.reload_to_usd } : {})
      }),
    updateKeepGoingOnCredits: enabled =>
      callBilling<BillingMutationResponse>(scopedGateway, 'billing.keep_going_on_credits', { enabled })
  }
}

/** The (connection, profile) the billing page reads and writes. `local` is the local pool. */
export interface BillingScope {
  connectionId: string
  profile: string
  /** Query-key identity: both halves, so two sources' same-named profiles never share a cache entry. */
  scopeKey: string
}

// An override for the gateway-backed api — DEV fixtures provide a simulated
// implementation here so every consumer (hooks, rows) transparently runs against it
// with no fixture awareness of their own. `null` (the default) = the real gateway api.
const BillingApiContext = createContext<BillingApi | null>(null)

export const BillingApiProvider = BillingApiContext.Provider

const BillingScopeContext = createContext<BillingScope | null>(null)

/**
 * The scope this page targets: an embedded agent editor pins its own (connection, profile);
 * otherwise the profile the page was asked to edit, on the window's active source. `custom`
 * names a home the backend cannot resolve by profile, so it keeps the ambient route.
 */
export function useBillingScope(): BillingScope {
  const pinned = useContext(BillingScopeContext)
  const owner = useSettingsOwner()
  const requestProfile = useStore($settingsRequestProfile)
  const activeConnectionId = useStore($activeConnectionId)

  const derived = useMemo<BillingScope>(() => {
    const connectionId = owner?.connectionId ?? activeConnectionId ?? 'local'
    const profile = owner?.profile ?? requestProfile ?? 'custom'

    return { connectionId, profile, scopeKey: `${connectionId}::${profile}` }
  }, [activeConnectionId, owner, requestProfile])

  return pinned ?? derived
}

/** Query-key identity for the billing caches (connection AND profile). */
export function useBillingScopeKey(): string {
  return useBillingScope().scopeKey
}

async function subscribeBillingVerification(
  scope: BillingScope,
  listener: BillingVerificationListener
): Promise<() => void> {
  const connectionId = scope.connectionId === 'local' ? null : scope.connectionId
  const release = await retainGatewayForAgent(connectionId, scope.profile, { spawnPriority: 'foreground' })
  const gateway = gatewayRouteState(connectionId, scope.profile).gateway

  if (!gateway) {
    release()

    return () => undefined
  }

  const unsubscribe = gateway.on('billing.step_up.verification', event => listener(event.payload))

  return () => {
    unsubscribe()
    release()
  }
}

/**
 * Scope the billing API to the page's (connection, profile): an owner-pinned agent page keeps
 * its remote socket, a settings profile override routes there without activating it, and the
 * unchanged default rides the window's active gateway exactly as before. Bare `useBillingApi`
 * stays ambient on purpose — chat's "Use credits" action must talk to its own chat gateway.
 */
export function BillingSettingsScopeProvider({ children }: { children: ReactNode }) {
  const inherited = useContext(BillingApiContext)
  const scope = useBillingScope()
  const owner = useSettingsOwner()
  const explicitOverride = useStore($settingsScopeOverride)
  const { requestGateway } = useGatewayRequest()

  const api = useMemo<BillingApi>(() => {
    // DEV fixtures (and every test override) supply a complete api; scope keys still apply.
    if (inherited) {
      return inherited
    }

    const ambient = (!owner && explicitOverride === null) || scope.profile === 'custom'
    const request: BillingRequestGateway = ambient
      ? requestGateway
      : <T,>(method: string, params?: Record<string, unknown>, timeoutMs?: number, signal?: AbortSignal) =>
          requestGatewayForAgent<T>(
            scope.connectionId === 'local' ? null : scope.connectionId,
            scope.profile,
            method,
            params,
            timeoutMs,
            signal,
            { spawnPriority: 'foreground' }
          )
    const subscribe =
      scope.profile === 'custom'
        ? undefined
        : (listener: BillingVerificationListener) => subscribeBillingVerification(scope, listener)

    return createBillingApi(request, scope.profile, subscribe)
  }, [explicitOverride, inherited, owner, requestGateway, scope])

  return (
    <BillingScopeContext.Provider value={scope}>
      <BillingApiProvider value={api}>{children}</BillingApiProvider>
    </BillingScopeContext.Provider>
  )
}

export function useBillingApi(): BillingApi {
  const override = useContext(BillingApiContext)
  const { requestGateway } = useGatewayRequest()
  const real = useMemo(() => createBillingApi(requestGateway), [requestGateway])

  return override ?? real
}
